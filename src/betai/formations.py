"""Formações táticas: recolha no placar da ESPN e rendimento de cada equipa contra cada tipo de formação.

A ESPN publica, para cada jogo terminado, a formação inicial das duas equipas ("4-2-3-1"). Formações exatas dão
amostras demasiado pequenas; por isso agrupam-se em tipos: linha defensiva (a 3 ou a 4) e número de jogadores na
frente (1 ou 2+). Para cada equipa mede-se quantos pontos fez por jogo contra cada tipo, comparados com os que o
modelo esperaria nesses jogos.

O teste com jogos passados (scripts/backtest_formations.py) não encontrou valor para prever: o rendimento contra um
tipo de formação não antecipa o jogo seguinte. Por isso a análise e o relatório só recebem as formações habituais
(um facto); o rendimento por tipo (record) fica para voltar a testar quando houver mais jogos.
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import requests

from .http import DEFAULT_TIMEOUT
from .model import FittedModel

log = logging.getLogger(__name__)


def shape(formation: str | None) -> str | None:
    """Tipo de formação: "defesa a 4 · 1 na frente", "defesa a 3 · 2+ na frente"… (None se não for reconhecida).

    Uma linha de 5 (5-3-2) conta como defesa a 3: são 3 centrais com dois alas.
    """
    parts = [int(p) for p in (formation or "").split("-") if p.isdigit()]
    if len(parts) < 3 or sum(parts) != 10 or parts[0] not in (3, 4, 5):
        return None
    back = "defesa a 4" if parts[0] == 4 else "defesa a 3"
    return f"{back} · {'1' if parts[-1] == 1 else '2+'} na frente"


def season_months(today: date) -> list[str]:
    """Meses ("2025-08") desde o início da época anterior (julho) até ao mês atual."""
    start_year = (today.year if today.month >= 7 else today.year - 1) - 1
    months, year, month = [], start_year, 7
    while (year, month) <= (today.year, today.month):
        months.append(f"{year}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


@dataclass(frozen=True)
class ShapedGame:
    """Um jogo terminado com as formações (nomes da ESPN).

    Attributes:
        day: Dia do jogo.
        home: Equipa da casa.
        away: Equipa de fora.
        home_goals: Golos da casa.
        away_goals: Golos de fora.
        home_formation: Formação inicial da casa ("4-2-3-1"; None se a ESPN não a deu).
        away_formation: Formação inicial de fora.
    """

    day: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    home_formation: str | None
    away_formation: str | None


class FormationStore:
    """Ficheiro JSON com as formações recolhidas, por liga da ESPN.

    Formato: {"eng.1": {"complete_months": ["2025-08", …], "games": {"<id ESPN>": [dia, casa, fora, golos casa,
    golos fora, formação casa, formação fora]}}}.
    """

    def __init__(self, path: Path) -> None:
        """Lê o ficheiro (vazio se não existir)."""
        self.path = path
        self.data: dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def league(self, espn_league: str) -> dict:
        """Dados de uma liga (criados se não existirem)."""
        return self.data.setdefault(espn_league, {"complete_months": [], "games": {}})

    def games(self, espn_league: str) -> list[ShapedGame]:
        """Jogos guardados de uma liga, por ordem de data."""
        rows = self.data.get(espn_league, {}).get("games", {}).values()
        games = [ShapedGame(date.fromisoformat(r[0]), r[1], r[2], r[3], r[4], r[5], r[6]) for r in rows]
        return sorted(games, key=lambda g: g.day)

    def save(self) -> None:
        """Grava o ficheiro (compacto: pode ter milhares de jogos)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


class EspnFormations:
    """Recolhe as formações dos jogos terminados, mês a mês, com um limite de pedidos por execução."""

    SCOREBOARD = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard"
    SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary"

    def __init__(self, session: requests.Session, store: FormationStore, budget: int = 600) -> None:
        """Cria o recolhedor.

        Args:
            session: Sessão HTTP partilhada.
            store: Onde guardar as formações.
            budget: Máximo de pedidos de jogos por execução (a recolha inicial reparte-se por várias execuções).
        """
        self.session = session
        self.store = store
        self.budget = budget

    def collect(self, leagues: list[str], today: date) -> int:
        """Recolhe o que falta nas ligas indicadas; devolve quantos jogos novos guardou. Nunca lança exceção."""
        added = 0
        for month in reversed(season_months(today)):  # os meses recentes primeiro: são os que mais contam
            for league in leagues:
                if self.budget <= 0:
                    return added
                data = self.store.league(league)
                if month not in data["complete_months"]:
                    added += self._month(league, month, today, data)
        return added

    def _get(self, url: str, params: dict) -> dict | None:
        """Pedido à ESPN (None em caso de erro)."""
        try:
            response = self.session.get(url, params=params, timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            log.warning("ESPN indisponível (%s): %s", url.rsplit("/", 1)[-1], exc)
            return None

    def _month(self, league: str, month: str, today: date, data: dict) -> int:
        """Formações dos jogos terminados de um mês; marca o mês como completo quando não falta nenhum."""
        board = self._get(self.SCOREBOARD.format(league=league), {"dates": month.replace("-", ""), "limit": 500})
        if board is None:
            return 0
        added, missing = 0, 0
        for event in board.get("events") or []:
            competition = (event.get("competitions") or [{}])[0]
            if not competition.get("status", {}).get("type", {}).get("completed") or event.get("id") in data["games"]:
                continue
            if self.budget <= 0:
                missing += 1
                continue
            self.budget -= 1
            row = self._game(league, event, competition)
            if row is None:
                missing += 1
                continue
            data["games"][event["id"]] = row
            added += 1
        if not missing and month < f"{today:%Y-%m}":
            data["complete_months"].append(month)
        return added

    def _game(self, league: str, event: dict, competition: dict) -> list | None:
        """Linha guardada de um jogo (as formações podem faltar: ficam None e o jogo não volta a ser pedido)."""
        try:
            sides = {c["homeAway"]: c for c in competition["competitors"]}
            row = [str(event["date"])[:10], sides["home"]["team"]["displayName"],
                   sides["away"]["team"]["displayName"], int(sides["home"]["score"]), int(sides["away"]["score"])]
        except (KeyError, TypeError, ValueError):
            return None
        summary = self._get(self.SUMMARY.format(league=league), {"event": event["id"]})
        if summary is None:
            return None
        formations = {r.get("homeAway"): r.get("formation") for r in summary.get("rosters") or []}
        return row + [formations.get("home"), formations.get("away")]


@dataclass(frozen=True)
class ShapeRecord:
    """Rendimento de uma equipa contra um tipo de formação.

    Attributes:
        shape: Tipo de formação do adversário.
        games: Jogos.
        points_per_game: Pontos por jogo.
        vs_expected_per_game: Pontos por jogo acima (+) ou abaixo (−) do que o modelo esperaria.
    """

    shape: str
    games: int
    points_per_game: float
    vs_expected_per_game: float

    def notable(self, min_games: int, min_gap: float) -> bool:
        """Se há jogos suficientes e a diferença para o esperado é grande o bastante para a mencionar."""
        return self.games >= min_games and abs(self.vs_expected_per_game) >= min_gap


class FormationAnalyzer:
    """Rendimento de cada equipa contra cada tipo de formação e formação habitual (nomes dos dados de resultados)."""

    def __init__(self, games: list[ShapedGame], names: dict[str, str], model: FittedModel, min_games: int = 6,
                 min_gap: float = 0.3) -> None:
        """Cria o analisador.

        Args:
            games: Jogos com formações (nomes da ESPN).
            names: Tradução dos nomes da ESPN para os dos dados de resultados (os que faltam são ignorados).
            model: Modelo ajustado (pontos esperados em cada jogo).
            min_games: Jogos mínimos contra um tipo de formação para o mencionar.
            min_gap: Diferença mínima (pontos por jogo) para o esperado para o mencionar.
        """
        self.model = model
        self.min_games = min_games
        self.min_gap = min_gap
        self.games = [g for g in games if g.home in names and g.away in names
                      and model.knows(names[g.home]) and model.knows(names[g.away])]
        self.names = names

    def usual(self, team: str, last: int = 5) -> str | None:
        """Formação mais usada pela equipa nos últimos jogos (a mais recente desempata)."""
        used = [f for g in self.games for side, f in ((g.home, g.home_formation), (g.away, g.away_formation))
                if self.names[side] == team and shape(f)][-last:]
        if not used:
            return None
        counts = Counter(used)
        return max(reversed(used), key=lambda f: counts[f])

    def record(self, team: str, opponent_shape: str) -> ShapeRecord | None:
        """Rendimento da equipa contra um tipo de formação (None sem jogos)."""
        points, expected = [], []
        for g in self.games:
            home, away = self.names[g.home], self.names[g.away]
            if team not in (home, away):
                continue
            at_home = home == team
            if shape(g.away_formation if at_home else g.home_formation) != opponent_shape:
                continue
            gf, ga = (g.home_goals, g.away_goals) if at_home else (g.away_goals, g.home_goals)
            p = self.model.predict(home, away)
            win, loss = (p.home, p.away) if at_home else (p.away, p.home)
            points.append(3 if gf > ga else 1 if gf == ga else 0)
            expected.append(3 * win + (1 - win - loss))
        if not points:
            return None
        n = len(points)
        return ShapeRecord(opponent_shape, n, sum(points) / n, (sum(points) - sum(expected)) / n)

    def matchup(self, home: str, away: str) -> dict:
        """Formações habituais das duas equipas (vazio se não houver nenhuma)."""
        formations = {"home_usual_formation": self.usual(home), "away_usual_formation": self.usual(away)}
        return formations if any(formations.values()) else {}
