"""Padrões de resultados de cada equipa: forma, rendimento em casa/fora, golos, tabela e confrontos diretos."""

from __future__ import annotations

from dataclasses import dataclass

from .results import MatchResult


@dataclass(frozen=True)
class TeamPattern:
    """Resumo do rendimento de uma equipa na época atual.

    Attributes:
        team: Nome da equipa.
        position: Lugar na tabela (calculado pelos resultados).
        played: Jogos disputados.
        points: Pontos.
        form: Últimos resultados, do mais antigo para o mais recente ("V", "E", "D").
        venue_record: Vitórias, empates e derrotas em casa (ou fora), conforme o jogo a analisar.
        goals_for: Média de golos marcados por jogo.
        goals_against: Média de golos sofridos por jogo.
        over25_rate: Fração de jogos com mais de 2,5 golos.
        btts_rate: Fração de jogos em que ambas marcaram.
        blank_rate: Fração de jogos em que a equipa não marcou.
        clean_sheet_rate: Fração de jogos em que a equipa não sofreu.
    """

    team: str
    position: int
    played: int
    points: int
    form: str
    venue_record: tuple[int, int, int]
    goals_for: float
    goals_against: float
    over25_rate: float
    btts_rate: float
    blank_rate: float = 0.0
    clean_sheet_rate: float = 0.0

    def as_dict(self, venue: str) -> dict:
        """Versão para o LLM e para o relatório."""
        wins, draws, losses = self.venue_record
        return {"team": self.team, "position": self.position, "played": self.played, "points": self.points,
                "form_last_6": self.form, f"record_{venue}": f"{wins}V {draws}E {losses}D",
                "goals_for_per_game": round(self.goals_for, 2), "goals_against_per_game": round(self.goals_against, 2),
                "over25_pct": round(100 * self.over25_rate), "btts_pct": round(100 * self.btts_rate),
                "failed_to_score_pct": round(100 * self.blank_rate),
                "clean_sheet_pct": round(100 * self.clean_sheet_rate)}


def _letter(goals_for: int, goals_against: int) -> str:
    """V/E/D do ponto de vista da equipa."""
    return "V" if goals_for > goals_against else "E" if goals_for == goals_against else "D"


class PatternAnalyzer:
    """Calcula os padrões de uma liga a partir dos resultados."""

    def __init__(self, season: list[MatchResult], history: list[MatchResult] | None = None, form_size: int = 6) -> None:
        """Cria o analisador.

        Args:
            season: Jogos da época atual (forma, tabela, médias).
            history: Todos os jogos disponíveis (confrontos diretos); por omissão, os da época.
            form_size: Quantos jogos entram na forma.
        """
        self.season = sorted(season, key=lambda r: r.day)
        self.history = sorted(history or season, key=lambda r: r.day)
        self.form_size = form_size
        self._positions = self._table()

    def _table(self) -> dict[str, tuple[int, int, int]]:
        """Lugar, jogos e pontos de cada equipa (desempate por diferença de golos e golos marcados)."""
        stats: dict[str, list[int]] = {}
        for r in self.season:
            for team, gf, ga in ((r.home, r.home_goals, r.away_goals), (r.away, r.away_goals, r.home_goals)):
                row = stats.setdefault(team, [0, 0, 0, 0])  # pontos, jogos, diferença, marcados
                row[0] += 3 if gf > ga else 1 if gf == ga else 0
                row[1] += 1
                row[2] += gf - ga
                row[3] += gf
        ranked = sorted(stats.items(), key=lambda kv: (kv[1][0], kv[1][2], kv[1][3]), reverse=True)
        return {team: (pos, row[1], row[0]) for pos, (team, row) in enumerate(ranked, start=1)}

    def team(self, team: str, venue: str) -> TeamPattern | None:
        """Padrão de uma equipa; venue = "home" ou "away" (para o registo em casa/fora). None se não houver jogos."""
        games = [r for r in self.season if team in (r.home, r.away)]
        if not games:
            return None
        perspective = [(r.home_goals, r.away_goals, True) if r.home == team else (r.away_goals, r.home_goals, False)
                       for r in games]
        at_venue = [(gf, ga) for gf, ga, at_home in perspective if at_home == (venue == "home")]
        letters = [_letter(gf, ga) for gf, ga in at_venue]
        position, played, points = self._positions[team]
        return TeamPattern(
            team=team, position=position, played=played, points=points,
            form="".join(_letter(gf, ga) for gf, ga, _ in perspective[-self.form_size:]),
            venue_record=(letters.count("V"), letters.count("E"), letters.count("D")),
            goals_for=sum(gf for gf, _, _ in perspective) / len(games),
            goals_against=sum(ga for _, ga, _ in perspective) / len(games),
            over25_rate=sum(gf + ga > 2 for gf, ga, _ in perspective) / len(games),
            btts_rate=sum(gf > 0 and ga > 0 for gf, ga, _ in perspective) / len(games),
            blank_rate=sum(gf == 0 for gf, _, _ in perspective) / len(games),
            clean_sheet_rate=sum(ga == 0 for _, ga, _ in perspective) / len(games),
        )

    def head_to_head(self, home: str, away: str, limit: int = 4) -> list[str]:
        """Últimos confrontos, do mais recente para o mais antigo ("12/04/2026 Porto 2-1 Benfica (em casa: Porto)")."""
        games = [r for r in self.history if {r.home, r.away} == {home, away}]
        return [f"{r.day:%d/%m/%Y} {r.home} {r.home_goals}-{r.away_goals} {r.away} (em casa: {r.home})"
                for r in reversed(games[-limit:])]
