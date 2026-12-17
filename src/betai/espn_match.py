"""Contexto de um jogo lido só na ESPN: forma, golos, tabela, confrontos, tática e calendário das duas equipas.

Serve qualquer jogo sem histórico nos nossos dados (taças, competições europeias, ligas sem modelo, equipas que o
football-data não traz): sem isto, a explicação dessas apostas só podia falar do preço. Lê-se a pedido, apenas para as
apostas que vão ser analisadas, e cada resposta é reutilizada na mesma execução:
  * o placar do dia da competição (para encontrar o jogo e as equipas);
  * o resumo do jogo (tabela e últimos confrontos);
  * o calendário de cada equipa em todas as competições (sem particulares);
  * o resumo dos últimos `style_games` jogos de cada equipa (formação inicial e posse).

Os blocos têm as chaves descritas em payload.py. É só explicação: nada disto entra nas probabilidades, no valor, nas
stakes ou na decisão (o preço da Pinnacle já o conta).
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime

from .espn import EspnClient
from .fatigue import PRICE_NOTE
from .formations import summary_stats
from .names import similarity
from .style import side_game, style_block
from .tactics import TacticsAnalyzer, TeamGame

log = logging.getLogger(__name__)

FRIENDLY = "friendly"
CONTEXT_LABEL = "só contexto"


@dataclass(frozen=True)
class Fixture:
    """O jogo a analisar, como a ESPN o identifica (`season` é o ano da época: 2026 em 2026/27)."""

    event_id: str
    home_id: str
    away_id: str
    home: str
    away: str
    season: int | None = None


@dataclass(frozen=True)
class PlayedGame:
    """Um jogo terminado do calendário de uma equipa, do ponto de vista dela.

    Attributes:
        event_id: Id do jogo na ESPN.
        slug: Competição na ESPN ("esp.1").
        competition: Nome da competição.
        kickoff: Início (UTC).
        at_home: Se jogou em casa.
        opponent: Adversário.
        goals_for: Golos marcados.
        goals_against: Golos sofridos.
    """

    event_id: str
    slug: str
    competition: str
    kickoff: datetime
    at_home: bool
    opponent: str
    goals_for: int
    goals_against: int

    @property
    def letter(self) -> str:
        """V, E ou D (um jogo decidido nos penáltis conta como empate)."""
        return "V" if self.goals_for > self.goals_against else "E" if self.goals_for == self.goals_against else "D"

    def as_text(self, team: str) -> str:
        """ "13/12 Spanish LALIGA: Real Madrid 5-0 Osasuna"."""
        score = f"{team} {self.goals_for}-{self.goals_against} {self.opponent}" if self.at_home \
            else f"{self.opponent} {self.goals_against}-{self.goals_for} {team}"
        return f"{self.kickoff:%d/%m} {self.competition}: {score}"


def _time(value: object) -> datetime:
    """Data da ESPN ("2026-12-17T16:00Z") em UTC."""
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(UTC)


def _sides(event: dict) -> dict[str, dict]:
    """Equipas de um jogo da ESPN por lado ("home"/"away")."""
    competition = (event.get("competitions") or [event])[0]
    return {c["homeAway"]: c for c in competition.get("competitors") or [] if c.get("homeAway")}


def _goals(side: dict) -> int:
    """Golos de um lado: número, texto ou {"value": 2.0}, conforme o pedido."""
    score = side.get("score")
    return int(float(score["value"] if isinstance(score, dict) else score))


def parse_schedule(data: dict, team_id: str, before: datetime) -> list[PlayedGame]:
    """Jogos oficiais terminados de uma equipa antes de `before`, do mais antigo para o mais recente."""
    games = []
    for event in data.get("events") or []:
        try:
            competition, league = event["competitions"][0], event.get("league") or {}
            kickoff, sides = _time(event["date"]), _sides(event)
            if FRIENDLY in str(league.get("slug")) or not competition["status"]["type"].get("completed") \
                    or kickoff >= before:
                continue
            at_home = str(sides["home"]["team"]["id"]) == team_id
            own, other = (sides["home"], sides["away"]) if at_home else (sides["away"], sides["home"])
            games.append(PlayedGame(str(event["id"]), str(league.get("slug") or "all"), str(league.get("name") or ""),
                                    kickoff, at_home, other["team"]["displayName"], _goals(own), _goals(other)))
        except (KeyError, IndexError, TypeError, ValueError):  # jogo sem resultado ou incompleto
            continue
    return sorted(games, key=lambda g: g.kickoff)


def scope_text(games: list[PlayedGame]) -> str:
    """Que jogos contam ("só os jogos que a ESPN tem desta época, sem particulares: Spanish LALIGA (16)…").

    De algumas equipas a ESPN só tem as competições europeias: dizê-lo evita ler esses jogos como a época inteira.
    """
    counts = Counter(g.competition for g in games)
    return ("só os jogos que a ESPN tem desta época, sem particulares: "
            + ", ".join(f"{name} ({count})" for name, count in counts.most_common()))


def team_block(team: str, games: list[PlayedGame], venue: str, form_size: int = 6) -> dict:
    """Forma, golos e registo em casa/fora de uma equipa (chaves de patterns.TeamPattern.as_dict; vazio sem jogos)."""
    if not games:
        return {}
    n = len(games)
    letters = [g.letter for g in games if g.at_home == (venue == "home")]

    def share(count: int) -> int:
        return round(100 * count / n)

    block = {
        "team": team, "games": n, "scope": scope_text(games),
        "form_last_6": "".join(g.letter for g in games[-form_size:]),
        f"record_{venue}": f"{letters.count('V')}V {letters.count('E')}E {letters.count('D')}D",
        "goals_for_per_game": round(sum(g.goals_for for g in games) / n, 2),
        "goals_against_per_game": round(sum(g.goals_against for g in games) / n, 2),
        "over25_pct": share(sum(g.goals_for + g.goals_against > 2 for g in games)),
        "btts_pct": share(sum(g.goals_for > 0 and g.goals_against > 0 for g in games)),
        "failed_to_score_pct": share(sum(g.goals_for == 0 for g in games)),
        "clean_sheet_pct": share(sum(g.goals_against == 0 for g in games)),
        "last_games": [g.as_text(team) for g in reversed(games[-form_size:])],
    }
    if n < form_size:
        block["sample_label"] = f"amostra pequena: só há dados de {n} jogo{'s' if n != 1 else ''}"
    return block


class EspnMatchContext:
    """Monta o contexto de um jogo a partir da ESPN. Nunca lança exceção: sem dados, faltam os blocos."""

    MAX_KICKOFF_GAP = 3 * 3600
    MIN_SIMILARITY = 0.6
    MIN_LEAD = 0.15

    def __init__(self, client: EspnClient, style_games: int = 5, budget: int = 400) -> None:
        """Cria o contexto.

        Args:
            client: Cliente da ESPN (partilhado com as outras recolhas).
            style_games: Jogos de cada equipa lidos para a formação habitual e a posse.
            budget: Máximo de pedidos por execução (~14 por jogo; num dia de taças analisam-se mais de 20 apostas).
        """
        self.client = client
        self.style_games = style_games
        self.budget = budget
        self._cache: dict[tuple, dict] = {}

    def _get(self, competition: str, kind: str, **params: str | int) -> dict:
        """Pedido com memória e limite ({} sem resposta)."""
        key = (competition, kind, *sorted(params.items()))
        if key not in self._cache:
            if self.budget <= 0:
                return {}
            self.budget -= 1
            if not self.budget:
                log.warning("Contexto da ESPN: limite de pedidos atingido, as próximas apostas ficam sem ele")
            self._cache[key] = self.client.get(competition, kind, params) or {}
        return self._cache[key]

    def find(self, competition: str, kickoff: datetime, homes: list[str], aways: list[str]) -> Fixture | None:
        """O jogo no placar da ESPN, pela hora e pela semelhança dos nomes.

        Args:
            competition: Competição na ESPN ("esp.copa_del_rey").
            kickoff: Início do jogo (UTC).
            homes: Nomes conhecidos da equipa da casa (o da casa de apostas e o dos dados).
            aways: Nomes conhecidos da equipa de fora.

        Returns:
            O jogo, ou None se nenhum for parecido o bastante ou se dois forem igualmente parecidos.
        """
        ranked: list[tuple[float, str, Fixture]] = []
        try:
            for event in self._get(competition, "scoreboard", dates=f"{kickoff:%Y%m%d}", limit=200).get("events") or []:
                if abs((_time(event["date"]) - kickoff).total_seconds()) > self.MAX_KICKOFF_GAP:
                    continue
                home, away = (_sides(event)[side]["team"] for side in ("home", "away"))
                score = (max(similarity(n, home["displayName"]) for n in homes)
                         + max(similarity(n, away["displayName"]) for n in aways)) / 2
                ranked.append((score, str(event["id"]), Fixture(str(event["id"]), str(home["id"]), str(away["id"]),
                                                               home["displayName"], away["displayName"],
                                                               (event.get("season") or {}).get("year"))))
        except (KeyError, TypeError, ValueError):
            log.warning("Placar da ESPN com formato inesperado (%s)", competition, exc_info=True)
        ranked.sort(key=lambda item: item[:2], reverse=True)
        if not ranked or ranked[0][0] < self.MIN_SIMILARITY:
            return None
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < self.MIN_LEAD:
            return None
        return ranked[0][2]

    def blocks(self, competition: str, fixture: Fixture, kickoff: datetime, home: str, away: str) -> dict:
        """Blocos do contexto com dados: "home_team", "away_team", "head_to_head", "tactics" e "midweek".

        Args:
            competition: Competição na ESPN.
            fixture: O jogo (ver find).
            kickoff: Início do jogo (UTC).
            home: Nome da casa a escrever (o da casa de apostas).
            away: Nome de fora a escrever.
        """
        try:
            return self._blocks(competition, fixture, kickoff, home, away)
        except Exception:  # contexto apenas: nunca impede a análise da aposta
            log.warning("Contexto da ESPN indisponível para %s – %s", home, away, exc_info=True)
            return {}

    def _blocks(self, competition: str, fixture: Fixture, kickoff: datetime, home: str, away: str) -> dict:
        """Blocos do jogo (ver blocks)."""
        ids = {"home": fixture.home_id, "away": fixture.away_id}
        labels = {"home": home, "away": away}
        played = {side: self._schedule(team_id, fixture.season, kickoff) for side, team_id in ids.items()}
        summary = self._get(competition, "summary", event=fixture.event_id)
        table = self._table(summary, ids)
        out: dict = {}
        for side, games in played.items():
            if block := team_block(labels[side], games, side):
                out[f"{side}_team"] = block | table.get(side, {})
        if meetings := self._meetings(summary, ids, labels, kickoff):
            out["head_to_head"] = meetings
        if tactics := self._tactics(played, labels, kickoff):
            out["tactics"] = tactics
        if calendar := {side: self._last_game(labels[side], games[-1], kickoff)
                        for side, games in played.items() if games}:
            out["midweek"] = calendar | {"note": PRICE_NOTE}
        return out

    def style(self, fixture: Fixture, kickoff: datetime, home: str, away: str) -> dict:
        """Estilo medido das duas equipas nos últimos jogos ({"home", "away"}, só as que têm dados; ver style.py).

        Usa os mesmos resumos do bloco "tactics" (guardados em memória): nos jogos sem histórico não gasta mais pedidos.
        """
        out = {}
        try:
            for side, team_id, label in (("home", fixture.home_id, home), ("away", fixture.away_id, away)):
                history = self._schedule(team_id, fixture.season, kickoff)[-self.style_games:]
                games = [side_game(self._get(g.slug, "summary", event=g.event_id), team_id) for g in history]
                if block := style_block(label, [g for g in games if g]):
                    out[side] = block
        except Exception:  # contexto apenas: nunca impede a análise
            log.warning("Estilo de jogo indisponível para %s – %s", home, away, exc_info=True)
        return out

    def _schedule(self, team_id: str, season: int | None, kickoff: datetime) -> list[PlayedGame]:
        """Jogos terminados da equipa antes deste.

        Sem época no pedido, a ESPN devolve vazio o calendário de algumas equipas (Ajax, Midtjylland…): repete-se com a
        época do jogo a analisar (a que vem na resposta vazia pode ser a anterior).
        """
        path = f"teams/{team_id}/schedule"
        games = parse_schedule(self._get("all", path), team_id, kickoff)
        if not games and season:
            games = parse_schedule(self._get("all", path, season=season), team_id, kickoff)
        return games

    @staticmethod
    def _table(summary: dict, ids: dict[str, str]) -> dict[str, dict]:
        """Lugar e pontos das duas equipas, só quando estão na mesma tabela (lugares de ligas diferentes enganam)."""
        for group in (summary.get("standings") or {}).get("groups") or []:
            rows = {str(e.get("id")): {s.get("name"): s.get("value") for s in e.get("stats") or []}
                    for e in (group.get("standings") or {}).get("entries") or []}
            found = {side: rows[i] for side, i in ids.items() if i in rows}
            if len(found) == 2 and all(r.get("rank") and r.get("points") is not None for r in found.values()):
                return {side: {"position": int(r["rank"]), "points": int(r["points"]), "teams_in_table": len(rows)}
                        for side, r in found.items()}
        return {}

    @staticmethod
    def _meetings(summary: dict, ids: dict[str, str], labels: dict[str, str], before: datetime,
                  limit: int = 4) -> list[str]:
        """Últimos confrontos diretos, do mais recente para o mais antigo ("21/12/2023 A 7-0 B (em casa: A)")."""
        names = {ids[side]: labels[side] for side in ids}
        games = {}
        for series in summary.get("seasonseries") or []:
            for event in series.get("events") or []:
                try:
                    when, sides = _time(event["date"]), _sides(event)
                    if when >= before or not event["statusType"].get("completed"):
                        continue
                    home, away = sides["home"], sides["away"]
                    host, guest = names[str(home["team"]["id"])], names[str(away["team"]["id"])]
                    games[when] = f"{when:%d/%m/%Y} {host} {_goals(home)}-{_goals(away)} {guest} (em casa: {host})"
                except (KeyError, TypeError, ValueError):
                    continue
        return [games[when] for when in sorted(games, reverse=True)[:limit]]

    def _tactics(self, played: dict[str, list[PlayedGame]], labels: dict[str, str], kickoff: datetime) -> dict:
        """Formação habitual e estilo das duas equipas nos últimos jogos (sem registos contra perfis: faltam jogos)."""
        games = []
        for side, history in played.items():
            for game in history[-self.style_games:]:
                summary = self._get(game.slug, "summary", event=game.event_id)
                formations = {r.get("homeAway"): r.get("formation") for r in summary.get("rosters") or []}
                own, other = ("home", "away") if game.at_home else ("away", "home")
                stats = summary_stats(summary).get(own, {})
                passes, long_balls = stats.get("totalPasses"), stats.get("totalLongBalls")
                games.append(TeamGame(
                    game.kickoff.date(), labels[side], game.opponent, game.at_home, game.goals_for, game.goals_against,
                    formations.get(own), formations.get(other), stats.get("possessionPct"),
                    long_balls / passes if passes and long_balls is not None else None))
        return TacticsAnalyzer(games).matchup(labels["home"], labels["away"], kickoff.date()) if games else {}

    @staticmethod
    def _last_game(team: str, game: PlayedGame, kickoff: datetime) -> dict:
        """Último jogo oficial da equipa e há quantos dias foi."""
        days = (kickoff.date() - game.kickoff.date()).days
        where = "em casa" if game.at_home else "fora"
        return {"team": team, "competition": game.competition, "days_ago": days, "confidence_label": CONTEXT_LABEL,
                "facts": [f"{team} jogou a {game.kickoff:%d/%m} {where} ({game.competition}), há {days} "
                          f"dia{'s' if days != 1 else ''}."]}
