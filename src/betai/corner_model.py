"""Modelo de cantos: distribuição dos cantos da casa, de fora e do total de um jogo (Python puro, sem numpy).

Dois andares, ambos multiplicativos sobre a média de cantos de cada equipa:

1. Mercado (fixo): a média de cantos depende do preço justo do jogo (Pinnacle sem margem; sem ela, o modelo de golos
   do bot). O favorito ganha mais cantos e os jogos desequilibrados têm menos cantos no total do que a soma linear
   daria (quem ganha recua). Covariáveis:
       s = ln(P(casa) / P(fora)),  |s|,  o = logit(P(mais de 2,5 golos))
       ln E[cantos casa] = a_casa[liga] + b1·s + b2·|s| + b3·o
       ln E[cantos fora] = a_fora[liga] + c1·s + c2·|s| + c3·o
   Coeficientes de uma regressão de Poisson nas épocas 2019/20–2023/24 das 6 ligas (MARKET_EFFECT).
2. Equipas (rolante): por liga, uma base da casa e uma de fora (deriva da liga) e, por equipa, um rácio de cantos
   ganhos (ataque) e de cantos concedidos (defesa), ajustados por máxima verosimilhança de Poisson sobre os jogos
   anteriores ao dia (janela de window_days, peso 0,5^(idade/half_life_days)), com a média do andar 1 como offset e
   uma priori Gamma(prior_strength, prior_strength) em cada rácio (puxa para 1 as equipas com poucos jogos:
   promovidas). Atualização de ponto fixo (algoritmo MM), que converge em poucas iterações.

Distribuição (escolhida por verosimilhança nas épocas de seleção): total ~ binomial negativa com média
m_casa + m_fora e tamanho total_size (variância m + m²/total_size); cantos da casa | total ~ beta-binomial com
proporção m_casa / (m_casa + m_fora) e precisão split_precision (None = binomial). Daí sai a matriz conjunta
P(cantos casa = h, cantos fora = a), de onde se leem todos os mercados de cantos (chaves de markets.py).

Validação (épocas de teste 2024/25–2026/27, 4 888 jogos): bem calibrado e melhor do que as frequências da liga em
todos os mercados (perda logarítmica −1,6% no total, −5% a −10% nos cantos de cada equipa, no "mais cantos" e no
handicap). Mesmo assim, o erro típico é de vários pontos percentuais: com as margens das casas portuguesas nos cantos
(Betclic ~18%, Betano ~25%) estas probabilidades, sozinhas, não chegam para afirmar que uma odd tem valor. Servem de
informação e para escolher os jogos em que vale a pena pedir o preço de cantos da Pinnacle (ver corner_screen.py).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

from .results import MatchResult


@dataclass(frozen=True)
class CornerGame:
    """Um jogo terminado, com os cantos e o preço justo antes do jogo (a linha de ajuste do modelo).

    Attributes:
        league: Código da liga (football-data: "P1", "E0", …).
        day: Data do jogo.
        home: Equipa da casa.
        away: Equipa de fora.
        home_corners: Cantos da casa (HC).
        away_corners: Cantos de fora (AC).
        p_home: Probabilidade justa da vitória da casa (odds de fecho sem margem).
        p_away: Probabilidade justa da vitória de fora.
        p_over25: Probabilidade justa de mais de 2,5 golos.
    """

    league: str
    day: date
    home: str
    away: str
    home_corners: int
    away_corners: int
    p_home: float
    p_away: float
    p_over25: float

    @classmethod
    def from_result(cls, result: MatchResult) -> CornerGame | None:
        """Jogo de ajuste a partir de um resultado do football-data.

        Precisa dos cantos e das odds de fecho de referência do resultado final e da linha de 2,5 golos
        (MatchResult.closing: Pinnacle, senão Betfair Exchange); sem eles devolve None (o preço do jogo, que é o
        ponto de partida da média de cantos, ficaria desconhecido).
        """
        corners = result.corners
        one_x_two, totals = result.closing.get("1x2"), result.closing.get("totals")
        if corners is None or not one_x_two or not totals or "O2.5" not in totals:
            return None
        return cls(result.league, result.day, result.home, result.away, corners[0], corners[1], one_x_two["1"],
                   one_x_two["2"], totals["O2.5"])


@dataclass(frozen=True)
class MarketEffect:
    """Coeficientes do andar de mercado (ver o topo do módulo).

    Attributes:
        intercept: Liga → (a_casa, a_fora), em escala log.
        home: (b1, b2, b3) da média de cantos da casa para (s, |s|, o).
        away: (c1, c2, c3) da média de cantos de fora.
    """

    intercept: dict[str, tuple[float, float]]
    home: tuple[float, float, float]
    away: tuple[float, float, float]

    def means(self, league: str | None, p_home: float, p_away: float, p_over25: float) -> tuple[float, float]:
        """Médias de cantos (casa, fora) só pelo preço do jogo (sem as equipas).

        Uma liga desconhecida usa a média das interceções conhecidas.
        """
        p_home = min(max(p_home, 0.005), 0.995)
        p_away = min(max(p_away, 0.005), 0.995)
        p_over25 = min(max(p_over25, 0.02), 0.98)
        s = math.log(p_home / p_away)
        o = math.log(p_over25 / (1 - p_over25))
        if league in self.intercept:
            a_home, a_away = self.intercept[league]  # type: ignore[index]
        else:
            a_home = sum(v[0] for v in self.intercept.values()) / len(self.intercept)
            a_away = sum(v[1] for v in self.intercept.values()) / len(self.intercept)
        b1, b2, b3 = self.home
        c1, c2, c3 = self.away
        return math.exp(a_home + b1 * s + b2 * abs(s) + b3 * o), math.exp(a_away + c1 * s + c2 * abs(s) + c3 * o)


# Regressão de Poisson nas épocas 2019/20–2023/24 das 6 ligas (9 254 jogos; odds de fecho Pinnacle, senão Betfair
# Exchange, senão a média do mercado, sem margem pelo método da potência).
MARKET_EFFECT = MarketEffect(
    intercept={"P1": (1.6845, 1.6296), "E0": (1.7126, 1.6240), "SP1": (1.6118, 1.5449), "I1": (1.6427, 1.5711),
               "D1": (1.5979, 1.5440), "F1": (1.6226, 1.5525)},
    home=(0.1673, -0.0638, 0.1056),
    away=(-0.1572, -0.0515, 0.0965),
)

# Parâmetros escolhidos nas épocas de seleção (previsões 2020/21–2023/24) e mantidos nas de teste:
HALF_LIFE_DAYS = 180.0      # meia-vida do peso dos jogos (grelha 90/180/365/730)
PRIOR_STRENGTH = 200.0      # priori dos rácios, em cantos esperados ponderados (≈ 40 jogos; grelha 2…1600)
WINDOW_DAYS = 730
TOTAL_SIZE = 75.13          # binomial negativa do total: variância = m + m²/75 (≈ 1,13 × m com m = 10)
SPLIT_PRECISION = 13.82     # beta-binomial da divisão casa/fora (correlação residual casa–fora ≈ −0,19)


def _nb_pmf(mean: float, size: float | None, top: int) -> list[float]:
    """P(0..top) de uma binomial negativa (média, tamanho); size None = Poisson."""
    if mean <= 0:
        return [1.0] + [0.0] * top
    if size is None:
        logs = [k * math.log(mean) - mean - math.lgamma(k + 1) for k in range(top + 1)]
    else:
        base = size * math.log(size / (size + mean)) - math.lgamma(size)
        step = math.log(mean / (size + mean))
        logs = [math.lgamma(k + size) - math.lgamma(k + 1) + base + k * step for k in range(top + 1)]
    return [math.exp(v) for v in logs]


def _split_pmf(total: int, share: float, precision: float | None) -> list[float]:
    """P(cantos da casa = 0..total | total): beta-binomial (proporção share, precisão); None = binomial."""
    share = min(max(share, 1e-6), 1 - 1e-6)
    if precision is None:
        logs = [math.lgamma(total + 1) - math.lgamma(h + 1) - math.lgamma(total - h + 1)
                + h * math.log(share) + (total - h) * math.log(1 - share) for h in range(total + 1)]
    else:
        a, b = share * precision, (1 - share) * precision
        lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        logs = [math.lgamma(total + 1) - math.lgamma(h + 1) - math.lgamma(total - h + 1)
                + math.lgamma(h + a) + math.lgamma(total - h + b) - math.lgamma(total + a + b) - lbeta
                for h in range(total + 1)]
    return [math.exp(v) for v in logs]


def _settle(win: float, lose: float) -> float:
    """Probabilidade equivalente de uma aposta com reembolso possível (ganhos / (ganhos + perdas))."""
    return win / (win + lose) if win + lose > 0 else 0.0


def _parts(line: float) -> list[float]:
    """Linha de quarto (9,25) → [9,0; 9,5]; outras linhas → [linha]."""
    return [line] if (line * 4) % 2 == 0 else [line - 0.25, line + 0.25]


@dataclass
class CornerForecast:
    """Distribuição dos cantos de um jogo.

    Attributes:
        expected_home: Cantos esperados da casa.
        expected_away: Cantos esperados de fora.
        joint: joint[h][a] = P(cantos casa = h, cantos fora = a), h + a ≤ len(joint) − 1.
    """

    expected_home: float
    expected_away: float
    joint: list[list[float]] = field(repr=False)
    _marginals: dict[str, dict[int, float]] = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def expected_total(self) -> float:
        """Cantos esperados no total."""
        return self.expected_home + self.expected_away

    def distribution(self, count: str) -> dict[int, float]:
        """Distribuição de uma contagem: "total", "home", "away" ou "diff" (casa − fora); calculada uma vez.

        Raises:
            ValueError: contagem desconhecida.
        """
        if count not in ("total", "home", "away", "diff"):
            raise ValueError(f"contagem de cantos desconhecida: {count}")
        if count not in self._marginals:
            out: dict[int, float] = {}
            for h, row in enumerate(self.joint):
                for a, p in enumerate(row):
                    if p:
                        key = {"total": h + a, "home": h, "away": a, "diff": h - a}[count]
                        out[key] = out.get(key, 0.0) + p
            self._marginals[count] = out
        return self._marginals[count]

    def probability(self, market: str, key: str) -> float:
        """Probabilidade (equivalente, com reembolso nas linhas inteiras e de quarto) de uma seleção de cantos.

        Args:
            market: Mercado de cantos ("corners_total", "corners_home", "corners_away", "corners_1x2",
                "corners_handicap"; ver markets.py).
            key: Seleção ("O9.5", "U4.5", "1"/"X"/"2", "-1.5|1"…).

        Raises:
            ValueError: mercado ou seleção desconhecidos.
        """
        if market == "corners_1x2":
            rule = {"1": lambda d: d > 0, "X": lambda d: d == 0, "2": lambda d: d < 0}.get(key)
            if rule is None:
                raise ValueError(f"seleção inválida no mais cantos: {key}")
            return sum(p for d, p in self.distribution("diff").items() if rule(d))
        if market in ("corners_total", "corners_home", "corners_away"):
            return self._over_under(market.removeprefix("corners_"), key)
        if market == "corners_handicap":
            return self._handicap(key)
        raise ValueError(f"mercado de cantos desconhecido: {market}")

    def _over_under(self, count: str, key: str) -> float:
        """Mais/menos de uma linha ("O9.5", "U4.5") numa contagem ("total", "home", "away")."""
        side, line = key[:1], self._line(key[1:])
        if side not in ("O", "U"):
            raise ValueError(f"seleção inválida: {key}")
        dist = self.distribution(count)
        win = lose = 0.0
        for part in _parts(line):
            above = sum(p for k, p in dist.items() if k > part)
            below = sum(p for k, p in dist.items() if k < part)
            win, lose = (win + above, lose + below) if side == "O" else (win + below, lose + above)
        return _settle(win, lose)

    def _handicap(self, key: str) -> float:
        """Handicap com a linha da casa ("-1.5|1": casa ganha se cantos casa − 1,5 > cantos fora)."""
        text, _, side = key.partition("|")
        line = self._line(text)
        if side not in ("1", "2"):
            raise ValueError(f"seleção inválida no handicap de cantos: {key}")
        diff = self.distribution("diff")
        win = lose = 0.0
        for part in _parts(line):
            home_wins = sum(p for d, p in diff.items() if d + part > 0)
            away_wins = sum(p for d, p in diff.items() if d + part < 0)
            win, lose = (win + home_wins, lose + away_wins) if side == "1" else (win + away_wins, lose + home_wins)
        return _settle(win, lose)

    @staticmethod
    def _line(text: str) -> float:
        """Linha de uma seleção ("9.5", "-1.5")."""
        try:
            return float(text)
        except ValueError as exc:
            raise ValueError(f"linha de cantos inválida: {text}") from exc

    def fair_odds(self, market: str, key: str) -> float:
        """Odd justa (1 / probabilidade) de uma seleção (infinita se a probabilidade for 0)."""
        p = self.probability(market, key)
        return 1 / p if p > 0 else float("inf")


def forecast(m_home: float, m_away: float, total_size: float | None, split_precision: float | None,
             max_corners: int = 40) -> CornerForecast:
    """Distribuição conjunta a partir das médias (total binomial negativo × divisão beta-binomial)."""
    totals = _nb_pmf(m_home + m_away, total_size, max_corners)
    norm = sum(totals)
    share = m_home / (m_home + m_away)
    joint = [[0.0] * (max_corners + 1) for _ in range(max_corners + 1)]
    for t, pt in enumerate(totals):
        if pt < 1e-15:
            continue
        for h, ph in enumerate(_split_pmf(t, share, split_precision)):
            joint[h][t - h] = pt * ph / norm
    return CornerForecast(m_home, m_away, joint)


@dataclass
class LeagueRatios:
    """Bases e rácios de uma liga ajustados num dia (ver CornerModel.fit).

    Attributes:
        base_home: Correção da liga aos cantos da casa (deriva desde o andar de mercado).
        base_away: Correção aos cantos de fora.
        attack: Equipa → rácio de cantos ganhos (1 = média para o preço do jogo).
        defence: Equipa → rácio de cantos concedidos.
        games: Jogos usados.
    """

    base_home: float = 1.0
    base_away: float = 1.0
    attack: dict[str, float] = field(default_factory=dict)
    defence: dict[str, float] = field(default_factory=dict)
    games: int = 0


class FittedCorners:
    """Modelo de cantos ajustado num dia, pronto a prever jogos."""

    def __init__(self, ratios: dict[str, LeagueRatios], effect: MarketEffect, total_size: float | None,
                 split_precision: float | None, max_corners: int) -> None:
        """Guarda os rácios por liga e os parâmetros da distribuição (ver CornerModel)."""
        self.ratios = ratios
        self.effect = effect
        self.total_size = total_size
        self.split_precision = split_precision
        self.max_corners = max_corners

    @property
    def games(self) -> int:
        """Jogos usados no ajuste (todas as ligas)."""
        return sum(r.games for r in self.ratios.values())

    def league_of(self, home: str, away: str) -> str | None:
        """Liga das equipas (a que as conhece; com uma só liga ajustada, essa); None se não se souber."""
        found = next((code for code, r in self.ratios.items() if home in r.attack or away in r.attack), None)
        if found is None and len(self.ratios) == 1:
            found = next(iter(self.ratios))
        return found

    def knows(self, team: str, league: str | None = None) -> bool:
        """Se a equipa teve jogos na janela de ajuste (da liga dada, ou de qualquer uma)."""
        leagues = [self.ratios[league]] if league in self.ratios else list(self.ratios.values())
        return any(team in r.attack for r in leagues)

    def expected(self, home: str, away: str, p_home: float, p_away: float, p_over25: float,
                 league: str | None = None) -> tuple[float, float]:
        """Cantos esperados (casa, fora). Equipas sem jogos na janela (promovidas) ficam com rácio 1."""
        league = league or self.league_of(home, away)
        m_home, m_away = self.effect.means(league, p_home, p_away, p_over25)
        r = self.ratios.get(league, LeagueRatios()) if league else LeagueRatios()
        m_home *= r.base_home * r.attack.get(home, 1.0) * r.defence.get(away, 1.0)
        m_away *= r.base_away * r.attack.get(away, 1.0) * r.defence.get(home, 1.0)
        return m_home, m_away

    def predict(self, home: str, away: str, p_home: float, p_away: float, p_over25: float,
                league: str | None = None) -> CornerForecast:
        """Distribuição dos cantos do jogo.

        Args:
            home: Equipa da casa (nome dos dados do ajuste).
            away: Equipa de fora.
            p_home: Probabilidade justa da vitória da casa (Pinnacle sem margem; sem ela, a do modelo de golos).
            p_away: Probabilidade justa da vitória de fora.
            p_over25: Probabilidade justa de mais de 2,5 golos.
            league: Código da liga; por omissão, a das equipas (ver league_of).
        """
        m_home, m_away = self.expected(home, away, p_home, p_away, p_over25, league)
        return forecast(m_home, m_away, self.total_size, self.split_precision, self.max_corners)


class CornerModel:
    """Ajusta os rácios de cantos das equipas (andar 2) sobre o andar de mercado (andar 1)."""

    def __init__(self, effect: MarketEffect = MARKET_EFFECT, half_life_days: float = HALF_LIFE_DAYS,
                 prior_strength: float = PRIOR_STRENGTH, window_days: int = WINDOW_DAYS, iterations: int = 30,
                 total_size: float | None = TOTAL_SIZE, split_precision: float | None = SPLIT_PRECISION,
                 max_corners: int = 40) -> None:
        """Cria o modelo.

        Args:
            effect: Coeficientes do andar de mercado.
            half_life_days: Meia-vida do peso dos jogos passados.
            prior_strength: Força da priori Gamma(k, k) que puxa os rácios para 1, em cantos esperados ponderados
                (200 ≈ 40 jogos: a priori pesa tanto como ~40 jogos de dados; o sinal das equipas é fraco).
            window_days: Só entram jogos com menos desta idade.
            iterations: Iterações do ajuste de ponto fixo.
            total_size: Tamanho da binomial negativa do total (None = Poisson).
            split_precision: Precisão da beta-binomial da divisão casa/fora (None = binomial).
            max_corners: Cantos máximos no total da matriz.
        """
        self.effect = effect
        self.half_life_days = half_life_days
        self.prior_strength = prior_strength
        self.window_days = window_days
        self.iterations = iterations
        self.total_size = total_size
        self.split_precision = split_precision
        self.max_corners = max_corners

    def fit(self, results: Iterable[MatchResult], day: date) -> FittedCorners:
        """Rácios por liga com os jogos anteriores a `day` que têm cantos e odds de fecho (ver
        CornerGame.from_result); os do próprio dia e posteriores são ignorados. Sem jogos, nenhuma liga."""
        return self.fit_games((g for r in results if (g := CornerGame.from_result(r)) is not None), day)

    def fit_games(self, games: Iterable[CornerGame], day: date) -> FittedCorners:
        """Como fit, mas a partir de jogos de ajuste já preparados."""
        by_league: dict[str, list[CornerGame]] = {}
        for g in games:
            if g.day < day and (day - g.day).days <= self.window_days:
                by_league.setdefault(g.league, []).append(g)
        ratios = {league: self._fit_league(items, day) for league, items in by_league.items()}
        return FittedCorners(ratios, self.effect, self.total_size, self.split_precision, self.max_corners)

    def _fit_league(self, games: list[CornerGame], day: date) -> LeagueRatios:
        """Ajuste de ponto fixo de uma liga (ver o topo do módulo)."""
        k = self.prior_strength
        rows = []
        for g in games:
            weight = 0.5 ** ((day - g.day).days / self.half_life_days)
            m_home, m_away = self.effect.means(g.league, g.p_home, g.p_away, g.p_over25)
            rows.append((g.home, g.away, g.home_corners, g.away_corners, m_home, m_away, weight))
        teams = {t for r in rows for t in r[:2]}
        attack = dict.fromkeys(teams, 1.0)
        defence = dict.fromkeys(teams, 1.0)
        base_home = base_away = 1.0
        for _ in range(self.iterations):
            num = dict.fromkeys(teams, k)
            den = dict.fromkeys(teams, k)
            for home, away, yh, ya, mh, ma, w in rows:
                num[home] += w * yh
                num[away] += w * ya
                den[home] += w * mh * base_home * defence[away]
                den[away] += w * ma * base_away * defence[home]
            attack = {t: num[t] / den[t] for t in teams}
            num = dict.fromkeys(teams, k)
            den = dict.fromkeys(teams, k)
            for home, away, yh, ya, mh, ma, w in rows:
                num[home] += w * ya
                num[away] += w * yh
                den[home] += w * ma * base_away * attack[away]
                den[away] += w * mh * base_home * attack[home]
            defence = {t: num[t] / den[t] for t in teams}
            obs_h = sum(w * yh for _, _, yh, _, _, _, w in rows)
            obs_a = sum(w * ya for _, _, _, ya, _, _, w in rows)
            exp_h = sum(w * mh * attack[h] * defence[a] for h, a, _, _, mh, _, w in rows)
            exp_a = sum(w * ma * attack[a] * defence[h] for h, a, _, _, _, ma, w in rows)
            base_home = obs_h / exp_h if exp_h > 0 else 1.0
            base_away = obs_a / exp_a if exp_a > 0 else 1.0
        return LeagueRatios(base_home, base_away, attack, defence, len(rows))
