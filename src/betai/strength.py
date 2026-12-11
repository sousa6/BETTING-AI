"""Nível dos adversários: contra quem cada equipa fez os últimos jogos e se rendeu acima ou abaixo do esperado.

A forma ("VVEVDV") não diz contra quem foi: 3 vitórias contra os últimos da tabela valem menos do que 3 empates
contra os primeiros. Aqui cada adversário é classificado pela força que o modelo lhe dá (ataque ÷ defesa, já ajustada
ao calendário), em três níveis com o mesmo número de equipas, e cada jogo é comparado com os pontos que o modelo
esperaria nesse jogo (3 × P(vitória) + P(empate)), com as forças de hoje.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import FittedModel
from .results import MatchResult

LEVELS = ("forte", "médio", "fraco")


@dataclass(frozen=True)
class GameVsLevel:
    """Um jogo recente visto pelo lado de uma equipa.

    Attributes:
        opponent: Adversário.
        at_home: Se a equipa jogou em casa.
        level: Nível do adversário ("forte", "médio" ou "fraco").
        result: "V", "E" ou "D".
        score: Resultado do ponto de vista da equipa ("2-1").
        points: Pontos ganhos.
        expected_points: Pontos que o modelo esperaria nesse jogo.
    """

    opponent: str
    at_home: bool
    level: str
    result: str
    score: str
    points: int
    expected_points: float


@dataclass(frozen=True)
class ScheduleSummary:
    """Resumo do calendário recente de uma equipa.

    Attributes:
        games: Últimos jogos, do mais antigo para o mais recente.
        level_counts: Quantos adversários de cada nível.
        points_vs_expected: Pontos ganhos menos pontos esperados (positivo = acima do esperado).
    """

    games: list[GameVsLevel]
    level_counts: dict[str, int]
    points_vs_expected: float

    def as_dict(self, venue: str) -> dict:
        """Versão para o LLM: cada jogo, os níveis, o saldo e o registo no campo do jogo a analisar por nível."""
        at_venue: dict[str, list[str]] = {}
        for g in self.games:
            if g.at_home == (venue == "home"):
                at_venue.setdefault(g.level, []).append(g.result)
        return {
            "last_games_vs_opponent_level": [
                f"{g.result} {g.score} vs {g.opponent} ({'casa' if g.at_home else 'fora'}, adversário {g.level})"
                for g in self.games],
            "opponent_levels": self.level_counts,
            "points_vs_expected": round(self.points_vs_expected, 1),
            f"{venue}_record_by_opponent_level": {
                level: f"{r.count('V')}V {r.count('E')}E {r.count('D')}D" for level, r in at_venue.items()},
        }


class ScheduleAnalyzer:
    """Classifica os adversários por nível e compara o rendimento recente com o esperado."""

    def __init__(self, season: list[MatchResult], model: FittedModel, last: int = 6) -> None:
        """Cria o analisador.

        Args:
            season: Jogos da época atual.
            model: Modelo ajustado (forças das equipas e probabilidades de cada jogo).
            last: Quantos jogos recentes entram no resumo.
        """
        self.season = sorted(season, key=lambda r: r.day)
        self.model = model
        self.last = last
        self.levels = self._levels()

    def _levels(self) -> dict[str, str]:
        """Nível de cada equipa da época: terços pela força (ataque ÷ defesa)."""
        teams = sorted({t for r in self.season for t in (r.home, r.away) if self.model.knows(t)},
                       key=lambda t: self.model.attack[t] / self.model.defence[t], reverse=True)
        size = len(teams)
        return {t: LEVELS[min(2, 3 * i // size)] for i, t in enumerate(teams)} if size else {}

    def level(self, team: str) -> str | None:
        """Nível de uma equipa (None se o modelo não a conhecer)."""
        return self.levels.get(team)

    def summary(self, team: str) -> ScheduleSummary | None:
        """Resumo dos últimos jogos de uma equipa (None se não houver jogos com adversários conhecidos)."""
        games = []
        for r in self.season:
            if team not in (r.home, r.away):
                continue
            at_home = r.home == team
            opponent = r.away if at_home else r.home
            if opponent not in self.levels or not self.model.knows(team):
                continue
            gf, ga = (r.home_goals, r.away_goals) if at_home else (r.away_goals, r.home_goals)
            p = self.model.predict(r.home, r.away)
            win, loss = (p.home, p.away) if at_home else (p.away, p.home)
            result = "V" if gf > ga else "E" if gf == ga else "D"
            games.append(GameVsLevel(opponent, at_home, self.levels[opponent], result, f"{gf}-{ga}",
                                     {"V": 3, "E": 1, "D": 0}[result], 3 * win + (1 - win - loss)))
        games = games[-self.last:]
        if not games:
            return None
        counts = {level: sum(g.level == level for g in games) for level in LEVELS}
        balance = sum(g.points - g.expected_points for g in games)
        return ScheduleSummary(games, {k: v for k, v in counts.items() if v}, balance)
