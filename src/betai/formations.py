"""Formações táticas: recolha no placar da ESPN e rendimento de cada equipa contra cada tipo de formação.

A ESPN publica, para cada jogo terminado, a formação inicial das duas equipas ("4-2-3-1"). Formações exatas dão
amostras demasiado pequenas; por isso agrupam-se em tipos: linha defensiva (a 3 ou a 4) e número de jogadores na
frente (1 ou 2+). Para cada equipa mede-se quantos pontos fez por jogo contra cada tipo, comparados com os que o
modelo esperaria nesses jogos.

O teste com jogos passados (scripts/backtest_formations.py) não encontrou valor para prever: o rendimento contra um
tipo de formação não antecipa o jogo seguinte. FormationAnalyzer fica para esse teste; a análise e o relatório usam
tactics.py (perfis e, no máximo, um registo por equipa com a etiqueta de confiança, sempre como contexto).

Na mesma passagem guardam-se, sem pedidos novos no dia a dia, as estatísticas de equipa de cada jogo (posse e cantos
do placar mensal; passes e bolas longas do resumo), usadas pelos perfis táticos (tactics.py), e as folhas de jogo
(minutos de cada jogador, fatigue.parse_summary), usadas no contexto de cansaço (fatigue.py). Os jogos já guardados
antes disto recebem esses dados aos poucos (`EspnFormations.backfill`, com um limite de pedidos por execução).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import requests

from .espn import EspnClient
from .fatigue import parse_summary
from .fatigue_source import SheetStore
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


# Estatísticas de equipa guardadas: posse e cantos (placar mensal e resumo), passes e bolas longas (só no resumo).
BOARD_STATS = ("possessionPct", "wonCorners")
SUMMARY_STATS = ("possessionPct", "wonCorners", "totalPasses", "totalLongBalls")


def _number(value: object) -> int | float | None:
    """Número de um "displayValue" da ESPN ("62.8", "54%", "4"): inteiro quando é inteiro; None se não for número."""
    try:
        number = float(str(value).replace("%", "").strip())
    except ValueError:
        return None
    return int(number) if number.is_integer() else number


def _team_stats(entries: list[dict] | None, keep: tuple[str, ...]) -> dict[str, int | float]:
    """Estatísticas `keep` de uma lista [{"name": …, "displayValue": …}] da ESPN (as inválidas ficam de fora)."""
    stats = {}
    for entry in entries or []:
        if entry.get("name") in keep and (value := _number(entry.get("displayValue"))) is not None:
            stats[entry["name"]] = value
    return stats


def scoreboard_stats(event: dict) -> dict[str, dict]:
    """Posse e cantos de cada equipa num jogo do placar mensal ({"home": {...}, "away": {...}}; vazio sem dados)."""
    competition = (event.get("competitions") or [{}])[0]
    return {c["homeAway"]: _team_stats(c.get("statistics"), BOARD_STATS)
            for c in competition.get("competitors") or [] if c.get("homeAway") in ("home", "away")}


def summary_stats(summary: dict) -> dict[str, dict]:
    """Posse, cantos, passes e bolas longas de cada equipa no resumo de um jogo (o "boxscore")."""
    return {t["homeAway"]: _team_stats(t.get("statistics"), SUMMARY_STATS)
            for t in (summary.get("boxscore") or {}).get("teams") or [] if t.get("homeAway") in ("home", "away")}


def merge_stats(old: dict | None, new: dict[str, dict]) -> dict:
    """Junta estatísticas novas às guardadas, equipa a equipa (as novas prevalecem); mantém as outras chaves."""
    merged = dict(old or {})
    for side, stats in new.items():
        merged[side] = {**merged.get(side, {}), **stats}
    return merged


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
        stats: Estatísticas de equipa ({"home": {"possessionPct": 62.8, …}, "away": {…}, "summary": True}); None
            nos jogos guardados antes de haver estatísticas.
    """

    day: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    home_formation: str | None
    away_formation: str | None
    stats: dict | None = None


class FormationStore:
    """Ficheiro JSON com as formações recolhidas, por liga da ESPN.

    Formato: {"eng.1": {"complete_months": ["2025-08", …], "games": {"<id ESPN>": [dia, casa, fora, golos casa,
    golos fora, formação casa, formação fora, estatísticas]}}}. O 8.º elemento é opcional (as linhas de 7 elementos
    dos ficheiros antigos continuam válidas): {"home": {...}, "away": {...}} com as estatísticas de cada equipa e
    "summary": true quando o resumo do jogo já foi lido (passes e bolas longas).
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
        games = [ShapedGame(date.fromisoformat(r[0]), r[1], r[2], r[3], r[4], r[5], r[6], r[7] if len(r) > 7 else None)
                 for r in rows]
        return sorted(games, key=lambda g: g.day)

    def save(self) -> None:
        """Grava o ficheiro (compacto: pode ter milhares de jogos)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


class EspnFormations:
    """Recolhe as formações (e estatísticas e folhas) dos jogos terminados, mês a mês, com limites de pedidos."""

    def __init__(self, session: requests.Session, store: FormationStore, budget: int = 600,
                 sheets: SheetStore | None = None, backfill_budget: int = 0, client: EspnClient | None = None,
                 backfill_days: int = 120, sheet_days: int = 70) -> None:
        """Cria o recolhedor.

        Args:
            session: Sessão HTTP partilhada.
            store: Onde guardar as formações.
            budget: Máximo de pedidos de jogos novos por execução (a recolha inicial reparte-se por várias).
            sheets: Onde guardar as folhas de jogo da liga (None = não guarda; ver fatigue_source.SheetStore).
            backfill_budget: Máximo de pedidos extra por execução para completar os jogos já guardados
                (estatísticas e folhas); 0 = não completa.
            client: Cliente da ESPN (por omissão, um novo com a sessão e 0,3 s entre pedidos).
            backfill_days: Só os jogos destes últimos dias recebem o resumo na recuperação (passes, bolas longas e
                folhas); a posse e os cantos vêm do placar mensal para todos.
            sheet_days: Só se guardam folhas de jogos destes últimos dias (o núcleo usa ~50 dias).
        """
        self.client = client or EspnClient(session)
        self.store = store
        self.budget = budget
        self.sheets = sheets
        self.backfill_budget = backfill_budget
        self.backfill_days = backfill_days
        self.sheet_days = sheet_days

    def collect(self, leagues: list[str], today: date) -> int:
        """Recolhe o que falta nas ligas indicadas; devolve quantos jogos novos guardou. Nunca lança exceção."""
        added = 0
        for month in reversed(season_months(today)):  # os meses recentes primeiro: são os que mais contam
            for league in leagues:
                if self.budget <= 0 or self.client.blocked:
                    return added
                data = self.store.league(league)
                if month not in data["complete_months"]:
                    added += self._month(league, month, today, data)
        return added

    def backfill(self, leagues: list[str], today: date) -> int:
        """Completa os jogos já guardados, até `backfill_budget` pedidos; devolve quantos jogos completou.

        Primeiro a posse e os cantos de todos (1 pedido do placar por liga e mês, ~100 no total), depois o resumo
        dos jogos dos últimos `backfill_days` dias, do mais recente para o mais antigo (passes, bolas longas e as
        folhas de jogo para o contexto de cansaço). Um jogo completo não volta a ser pedido.
        """
        done = 0
        for league in leagues:
            games = self.store.league(league)["games"]
            for month in sorted({row[0][:7] for row in games.values() if len(row) < 8}, reverse=True):
                if not self._spend_backfill():
                    return done
                board = self.client.get(league, "scoreboard", {"dates": month.replace("-", ""), "limit": 500})
                if board is not None:
                    done += self._board_stats(board, month, games)
        since = (today - timedelta(days=self.backfill_days)).isoformat()
        pending = sorted(((row[0], league, event_id) for league in leagues
                          for event_id, row in self.store.league(league)["games"].items()
                          if row[0] >= since and not (len(row) > 7 and row[7].get("summary"))), reverse=True)
        for day, league, event_id in pending:
            if not self._spend_backfill():
                break
            summary = self.client.get(league, "summary", {"event": event_id})
            if summary is None:
                continue
            row = self.store.league(league)["games"][event_id]
            stats = merge_stats(row[7] if len(row) > 7 else None, summary_stats(summary)) | {"summary": True}
            row[7:] = [stats]
            self._keep_sheets(summary, league, date.fromisoformat(day), today)
            done += 1
        return done

    def _spend_backfill(self) -> bool:
        """Gasta um pedido da recuperação; False se já não há pedidos ou se a ESPN está bloqueada."""
        if self.backfill_budget <= 0 or self.client.blocked:
            return False
        self.backfill_budget -= 1
        return True

    @staticmethod
    def _board_stats(board: dict, month: str, games: dict) -> int:
        """Posse e cantos do placar mensal nos jogos guardados desse mês sem estatísticas; devolve quantos mudaram.

        Um jogo do mês que o placar não traga fica com estatísticas vazias (para não voltar a pedir o mês).
        """
        events = {str(e.get("id")): e for e in board.get("events") or []}
        changed = 0
        for event_id, row in games.items():
            if len(row) < 8 and row[0][:7] == month:
                row.append(scoreboard_stats(events[event_id]) if event_id in events else {})
                changed += 1
        return changed

    def _month(self, league: str, month: str, today: date, data: dict) -> int:
        """Formações dos jogos terminados de um mês; marca o mês como completo quando não falta nenhum."""
        board = self.client.get(league, "scoreboard", {"dates": month.replace("-", ""), "limit": 500})
        if board is None:
            return 0
        added, missing = 0, 0
        for event in board.get("events") or []:
            competition = (event.get("competitions") or [{}])[0]
            if not competition.get("status", {}).get("type", {}).get("completed"):
                continue
            if (known := data["games"].get(event.get("id"))) is not None:
                if len(known) < 8:  # jogo guardado antes das estatísticas: o placar já está aqui, sem custo
                    known.append(scoreboard_stats(event))
                continue
            if self.budget <= 0 or self.client.blocked:
                missing += 1
                continue
            self.budget -= 1
            row = self._game(league, event, competition, today)
            if row is None:
                missing += 1
                continue
            data["games"][event["id"]] = row
            added += 1
        if not missing and month < f"{today:%Y-%m}":
            data["complete_months"].append(month)
        return added

    def _game(self, league: str, event: dict, competition: dict, today: date) -> list | None:
        """Linha guardada de um jogo (as formações podem faltar: ficam None e o jogo não volta a ser pedido)."""
        try:
            sides = {c["homeAway"]: c for c in competition["competitors"]}
            row = [str(event["date"])[:10], sides["home"]["team"]["displayName"],
                   sides["away"]["team"]["displayName"], int(sides["home"]["score"]), int(sides["away"]["score"])]
        except (KeyError, TypeError, ValueError):
            return None
        summary = self.client.get(league, "summary", {"event": event["id"]})
        if summary is None:
            return None
        formations = {r.get("homeAway"): r.get("formation") for r in summary.get("rosters") or []}
        stats = merge_stats(scoreboard_stats(event), summary_stats(summary)) | {"summary": True}
        self._keep_sheets(summary, league, date.fromisoformat(row[0]), today)
        return row + [formations.get("home"), formations.get("away"), stats]

    def _keep_sheets(self, summary: dict, league: str, day: date, today: date) -> None:
        """Guarda as folhas de jogo do resumo (só de jogos recentes: o resto seria apagado ao gravar)."""
        if self.sheets is not None and day >= today - timedelta(days=self.sheet_days):
            self.sheets.add(parse_summary(summary, league))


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
