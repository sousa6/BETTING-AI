"""Modelo de golos: Poisson com força de ataque/defesa por equipa, ponderada no tempo, e correção Dixon-Coles.

Golos esperados num jogo:
    casa = base × vantagem_casa × ataque[casa] × defesa[fora]
    fora = base × ataque[fora] × defesa[casa]
(defesa > 1 = defesa pior do que a média). Os parâmetros são estimados por escalonamento iterativo, com:
- jogos recentes a pesar mais (meia-vida em dias);
- "golos efetivos" = mistura de golos reais e xG, quando o ficheiro tem xG (menos ruído);
- uma prioridade para a média (prior_matches jogos fictícios na média), que evita forças extremas com poucos jogos.
A correção de Dixon-Coles (rho) ajusta os resultados com poucos golos (0-0, 1-0, 0-1, 1-1), que o Poisson
independente subestima ou sobrestima.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

from .results import MatchResult


@dataclass(frozen=True)
class Probabilities:
    """Probabilidades de um jogo segundo o modelo.

    Attributes:
        home: Vitória da casa ("1").
        draw: Empate ("X").
        away: Vitória de fora ("2").
        over25: Mais de 2,5 golos.
        btts: Ambas marcam.
        expected_home: Golos esperados da casa.
        expected_away: Golos esperados de fora.
    """

    home: float
    draw: float
    away: float
    over25: float
    btts: float
    expected_home: float
    expected_away: float

    def outcome(self, selection: str) -> float:
        """Probabilidade de "1", "X" ou "2"."""
        return {"1": self.home, "X": self.draw, "2": self.away}[selection]


class FittedModel:
    """Forças estimadas de uma liga, prontas a prever jogos."""

    def __init__(self, attack: dict[str, float], defence: dict[str, float], base: float, home_advantage: float,
                 rho: float, max_goals: int = 10) -> None:
        """Guarda os parâmetros estimados (ver PoissonModel.fit)."""
        self.attack = attack
        self.defence = defence
        self.base = base
        self.home_advantage = home_advantage
        self.rho = rho
        self.max_goals = max_goals

    @property
    def teams(self) -> list[str]:
        """Equipas conhecidas pelo modelo."""
        return sorted(self.attack)

    def knows(self, team: str) -> bool:
        """Indica se a equipa tem jogos nos dados."""
        return team in self.attack

    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        """Golos esperados (casa, fora)."""
        home_xg = self.base * self.home_advantage * self.attack[home] * self.defence[away]
        away_xg = self.base * self.attack[away] * self.defence[home]
        return home_xg, away_xg

    def predict(self, home: str, away: str) -> Probabilities:
        """Probabilidades do jogo a partir da matriz de resultados.

        Raises:
            KeyError: se alguma equipa não for conhecida.
        """
        lam, mu = self.expected_goals(home, away)
        home_p = [_poisson(lam, k) for k in range(self.max_goals + 1)]
        away_p = [_poisson(mu, k) for k in range(self.max_goals + 1)]
        cells: dict[tuple[int, int], float] = {}
        for i, ph in enumerate(home_p):
            for j, pa in enumerate(away_p):
                cells[(i, j)] = ph * pa * _tau(i, j, lam, mu, self.rho)
        total = sum(cells.values())
        p = {k: v / total for k, v in cells.items()}
        return Probabilities(
            home=sum(v for (i, j), v in p.items() if i > j), draw=sum(v for (i, j), v in p.items() if i == j),
            away=sum(v for (i, j), v in p.items() if i < j), over25=sum(v for (i, j), v in p.items() if i + j > 2),
            btts=sum(v for (i, j), v in p.items() if i > 0 and j > 0), expected_home=lam, expected_away=mu,
        )


def _poisson(lam: float, k: int) -> float:
    """P(X = k) numa Poisson de média lam."""
    return math.exp(-lam) * lam**k / math.factorial(k)


def _tau(i: int, j: int, lam: float, mu: float, rho: float) -> float:
    """Correção de Dixon-Coles para os resultados com 0 ou 1 golos de cada lado (nunca negativa)."""
    factor = {(0, 0): 1 - lam * mu * rho, (0, 1): 1 + lam * rho, (1, 0): 1 + mu * rho, (1, 1): 1 - rho}.get((i, j), 1)
    return max(factor, 0.0)


MIN_RATING = 0.05  # força mínima: uma equipa sem golos nos dados não fica com força 0 (dividiria por zero)


def _ratio(observed: float, expected: float) -> float:
    """Força observado/esperado, com o mínimo MIN_RATING (e sem dividir por zero)."""
    return max(observed / expected, MIN_RATING) if expected > 0 else 1.0


class PoissonModel:
    """Estima as forças das equipas a partir dos resultados."""

    def __init__(self, half_life_days: float = 120.0, xg_weight: float = 0.4, prior_matches: float = 4.0,
                 rho: float = -0.08, iterations: int = 60) -> None:
        """Cria o modelo.

        Args:
            half_life_days: Um jogo com esta idade pesa metade de um jogo de hoje.
            xg_weight: Peso do xG nos golos efetivos (0 = só golos reais).
            prior_matches: Jogos fictícios na média da liga somados a cada equipa (encolhe forças extremas).
            rho: Correção de Dixon-Coles (negativa = mais empates com poucos golos).
            iterations: Iterações do escalonamento.
        """
        self.half_life_days = half_life_days
        self.xg_weight = xg_weight
        self.prior_matches = prior_matches
        self.rho = rho
        self.iterations = iterations

    def _goals(self, goals: int, xg: float | None) -> float:
        """Golos efetivos: mistura de golos reais e xG (só golos se não houver xG)."""
        return goals if xg is None else (1 - self.xg_weight) * goals + self.xg_weight * xg

    def fit(self, results: list[MatchResult], today: date) -> FittedModel:
        """Estima as forças com os jogos até hoje.

        Raises:
            ValueError: se não houver jogos.
        """
        games = [r for r in results if r.day <= today]
        if not games:
            raise ValueError("Sem jogos para estimar o modelo")
        rows = [(r.home, r.away, self._goals(r.home_goals, r.home_xg), self._goals(r.away_goals, r.away_xg),
                 0.5 ** ((today - r.day).days / self.half_life_days)) for r in games]
        total_w = sum(w for *_, w in rows)
        home_mean = sum(hg * w for _, _, hg, _, w in rows) / total_w
        away_mean = sum(ag * w for _, _, _, ag, w in rows) / total_w
        base, home_adv = away_mean, home_mean / away_mean if away_mean else 1.0
        teams = sorted({r.home for r in games} | {r.away for r in games})
        attack = dict.fromkeys(teams, 1.0)
        defence = dict.fromkeys(teams, 1.0)
        prior = self.prior_matches * base
        for _ in range(self.iterations):
            scored, scored_exp = defaultdict(float), defaultdict(float)
            for home, away, hg, ag, w in rows:
                scored[home] += w * hg
                scored_exp[home] += w * base * home_adv * defence[away]
                scored[away] += w * ag
                scored_exp[away] += w * base * defence[home]
            attack = {t: _ratio(scored[t] + prior, scored_exp[t] + prior) for t in teams}
            conceded, conceded_exp = defaultdict(float), defaultdict(float)
            for home, away, hg, ag, w in rows:
                conceded[home] += w * ag
                conceded_exp[home] += w * base * attack[away]
                conceded[away] += w * hg
                conceded_exp[away] += w * base * home_adv * attack[home]
            defence = {t: _ratio(conceded[t] + prior, conceded_exp[t] + prior) for t in teams}
            mean_attack = sum(attack.values()) / len(teams)
            mean_defence = sum(defence.values()) / len(teams)
            attack = {t: a / mean_attack for t, a in attack.items()}
            defence = {t: d / mean_defence for t, d in defence.items()}
            home_goals = sum(w * hg for _, _, hg, _, w in rows)
            home_exp = sum(w * base * attack[h] * defence[a] for h, a, _, _, w in rows)
            home_adv = home_goals / home_exp if home_exp else home_adv
        return FittedModel(attack, defence, base, home_adv, self.rho)
