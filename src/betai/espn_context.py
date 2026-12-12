"""Contexto da ESPN para cada jogo a analisar: táticas e jogos a meio da semana (só contexto).

Junta as peças de uma liga: os jogos guardados com formações e estatísticas (formations.FormationStore), os pontos
esperados pelo preço de fecho (results.MatchResult.closing), as folhas de jogo (fatigue_source.SheetStore) e a
tradução dos nomes da ESPN para os dos dados de resultados (names.TeamMatcher, como nas formações). Cada jogo recebe,
quando há dados:
- context["tactics"] = {"home_profile", "away_profile", "records": [{"sentence", "sample_label", …}], "note"};
- context["midweek"] = {"home": {"team", "facts", "confidence_label", …}, "away": {…}, "note"}, só com as equipas
  que têm factos (último jogo fora da liga há ≤ 4,5 dias).
Nada disto entra nas probabilidades, no valor, nas stakes ou na decisão.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date, datetime

from .fatigue import PRICE_NOTE, FatigueAnalyzer
from .fatigue_source import EspnSheetSource, SheetStore
from .formations import FormationStore
from .names import TeamMatcher
from .results import MatchResult
from .tactics import ClosingPrices, TacticsAnalyzer, team_games


class EspnLeagueContext:
    """Táticas e cansaço dos jogos de uma liga (equipas com os nomes dos dados de resultados)."""

    def __init__(self, tactics: TacticsAnalyzer | None, team_ids: dict[str, str], sheets: SheetStore | None,
                 source: EspnSheetSource | None = None, fatigue: FatigueAnalyzer | None = None) -> None:
        """Cria o contexto.

        Args:
            tactics: Analisador tático da liga (None sem jogos guardados).
            team_ids: Nome dos dados → id da equipa na ESPN (para as folhas de jogo).
            sheets: Folhas de jogo guardadas (None = sem contexto de cansaço).
            source: Recolha dos jogos fora da liga dos últimos dias (None = só o que já está guardado).
            fatigue: Regras do contexto de cansaço (por omissão, as do teste com jogos passados).
        """
        self.tactics = tactics
        self.team_ids = team_ids
        self.sheets = sheets
        self.source = source
        self.fatigue = fatigue or FatigueAnalyzer()

    @classmethod
    def build(cls, espn_league: str, league_code: str, teams: list[str], results: list[MatchResult],
              matcher: TeamMatcher, formations: FormationStore | None, sheets: SheetStore | None,
              source: EspnSheetSource | None = None) -> EspnLeagueContext:
        """Monta o contexto de uma liga a partir do que está guardado (sem pedidos à ESPN).

        Args:
            espn_league: Liga na ESPN ("por.1").
            league_code: Liga nos dados de resultados ("P1"; chave das traduções de nomes).
            teams: Equipas da liga nos dados (as do modelo).
            results: Jogos terminados com as odds de fecho.
            matcher: Tradutor de nomes (o mesmo das casas de apostas; as traduções ficam guardadas).
            formations: Jogos guardados com formações e estatísticas (None = sem táticas).
            sheets: Folhas de jogo (None = sem contexto de cansaço).
            source: Recolha dos jogos fora da liga.
        """
        games = formations.games(espn_league) if formations else []
        espn_ids = sheets.team_ids(espn_league) if sheets else {}
        espn_names = sorted({n for g in games for n in (g.home, g.away)} | set(espn_ids))
        names = matcher.resolve(league_code, espn_names, teams) if espn_names else {}
        tactics = TacticsAnalyzer(team_games(games, names, ClosingPrices(results).expected_points)) if games else None
        team_ids = {names[name]: team_id for name, team_id in espn_ids.items() if name in names}
        return cls(tactics, team_ids, sheets, source)

    def refresh(self, teams: Iterable[str], today: date) -> int:
        """Lê na ESPN os jogos fora da liga dos últimos dias destas equipas (nomes dos dados); devolve quantos."""
        ids = {self.team_ids[t] for t in teams if t in self.team_ids}
        return self.source.refresh(ids, today) if self.source and ids else 0

    def blocks(self, home: str, away: str, home_label: str, away_label: str, kickoff: datetime) -> dict:
        """Blocos de contexto de um jogo: "tactics" e "midweek", só os que têm dados.

        Args:
            home: Equipa da casa (nome dos dados).
            away: Equipa de fora.
            home_label: Nome da casa a escrever nas frases (o da casa de apostas).
            away_label: Nome de fora a escrever nas frases.
            kickoff: Início do jogo (UTC).
        """
        out: dict = {}
        if self.tactics and (matchup := self.tactics.matchup(home, away, kickoff.date(), (home_label, away_label))):
            out["tactics"] = matchup
        if midweek := self.midweek(home, away, home_label, away_label, kickoff):
            out["midweek"] = midweek
        return out

    def midweek(self, home: str, away: str, home_label: str, away_label: str, kickoff: datetime) -> dict:
        """Factos do último jogo de cada equipa quando foi fora da liga há poucos dias ({} sem nenhum)."""
        if self.sheets is None:
            return {}
        out: dict = {}
        for side, team, label in (("home", home, home_label), ("away", away, away_label)):
            if (team_id := self.team_ids.get(team)) is None:
                continue
            report = self.fatigue.report(team_id, label, kickoff, self.sheets.team(team_id, kickoff))
            if report.facts:
                out[side] = report.as_dict()
        return out | {"note": PRICE_NOTE} if out else {}
