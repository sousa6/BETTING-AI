"""Referência de preço justo: as odds da Pinnacle, sem a margem.

A Pinnacle aceita apostadores profissionais e não os limita, por isso as suas odds são as mais afinadas do mercado.
O backtest (scripts/backtest_sharp.py: 14 601 jogos, 7 épocas, 6 ligas) mostra que a probabilidade da Pinnacle sem
margem bate certo com a realidade (66,9% de acertos contra 66,0% esperados nos favoritos) e que o nosso modelo de
golos não lhe acrescenta nada. Por isso, quando há odds da Pinnacle, o valor de uma aposta mede-se contra elas:
    valor esperado = odd oferecida × probabilidade justa da Pinnacle − 1

A Pinnacle (pela The Odds API) dá o resultado final e a linha principal de golos. Para os outros mercados
(handicap, intervalo, ambas marcam) ajustam-se os golos esperados das duas equipas até o Poisson com Dixon-Coles
reproduzir esses preços, e lê-se a probabilidade na matriz de resultados que daí sai.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime

import requests

from .fair import devig_power
from .http import DEFAULT_TIMEOUT
from .model import Probabilities, score_matrix

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SharpLine:
    """Preços justos de um jogo na casa de referência.

    Attributes:
        kickoff: Hora de início (UTC).
        home: Equipa da casa (nome da fonte).
        away: Equipa de fora.
        result: Probabilidades sem margem de "1", "X" e "2".
        totals: Linha de golos → probabilidades sem margem de "O" (mais) e "U" (menos).
    """

    kickoff: datetime
    home: str
    away: str
    result: dict[str, float]
    totals: dict[float, dict[str, float]] = field(default_factory=dict)


class PinnacleOdds:
    """Odds da Pinnacle pela The Odds API (região EU): resultado final e linha principal de golos.

    Custo: 1 crédito por mercado e por liga em cada pedido (2 por liga). Nunca lança exceção: sem resposta, a liga
    fica sem referência e o relatório avisa.
    """

    URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
    BOOKMAKER = "pinnacle"
    DRAW = "Draw"

    def __init__(self, session: requests.Session, api_key: str) -> None:
        """Cria a fonte com a sessão HTTP partilhada e a chave (nunca vai para o log)."""
        self.session = session
        self.api_key = api_key

    def fetch(self, sport: str) -> list[SharpLine]:
        """Preços justos dos próximos jogos da liga (lista vazia se falhar)."""
        params = {"apiKey": self.api_key, "regions": "eu", "markets": "h2h,totals", "oddsFormat": "decimal",
                  "bookmakers": self.BOOKMAKER}
        try:
            response = self.session.get(self.URL.format(sport=sport), params=params, timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as exc:
            log.warning("Pinnacle: falha de rede em %s (%s)", sport, type(exc).__name__)
            return []
        if response.status_code != 200:
            log.warning("Pinnacle: %s recusado (%s) %s", sport, response.status_code, response.text[:150])
            return []
        log.info("Pinnacle %s: %s créditos restantes", sport, response.headers.get("x-requests-remaining", "?"))
        return self.parse(response.json())

    def parse(self, events: list[dict]) -> list[SharpLine]:
        """Jogos com o resultado final da Pinnacle (e a linha de golos, se houver)."""
        lines = []
        for event in events if isinstance(events, list) else []:
            home, away = str(event.get("home_team", "")), str(event.get("away_team", ""))
            book = next((b for b in event.get("bookmakers") or [] if b.get("key") == self.BOOKMAKER), None)
            found = {m.get("key"): m.get("outcomes") or [] for m in (book or {}).get("markets") or []}
            prices = {str(o.get("name")): o.get("price") for o in found.get("h2h", [])}
            try:
                odds = {"1": float(prices[home]), "X": float(prices[self.DRAW]), "2": float(prices[away])}
                kickoff = datetime.fromisoformat(str(event["commence_time"]).replace("Z", "+00:00"))
            except (KeyError, TypeError, ValueError):
                continue
            if any(o <= 1 for o in odds.values()):
                continue
            lines.append(SharpLine(kickoff, home, away, devig_power(odds), self._totals(found.get("totals", []))))
        return sorted(lines, key=lambda line: line.kickoff)

    @staticmethod
    def _totals(outcomes: list[dict]) -> dict[float, dict[str, float]]:
        """Linhas de golos completas (mais e menos) → probabilidades sem margem."""
        by_line: dict[float, dict[str, float]] = {}
        for outcome in outcomes:
            try:
                point, price = float(outcome["point"]), float(outcome["price"])
            except (KeyError, TypeError, ValueError):
                continue
            side = {"Over": "O", "Under": "U"}.get(str(outcome.get("name")))
            if side and price > 1:
                by_line.setdefault(point, {})[side] = price
        return {point: devig_power(odds) for point, odds in by_line.items() if set(odds) == {"O", "U"}}


class ImpliedGoals:
    """Converte os preços justos de um jogo em probabilidades de todos os mercados.

    Ajusta os golos esperados (casa, fora) para que o Poisson com Dixon-Coles reproduza o resultado final e as linhas
    de golos de meio (2,5, 3,5…) da referência. O resultado final e essas linhas ficam exatamente os da referência;
    o resto (handicap, intervalo, ambas marcam) sai da matriz ajustada.
    """

    def __init__(self, rho: float, half_time_share: tuple[float, float], max_goals: int = 10) -> None:
        """Usa a correção de Dixon-Coles e a fração de golos na 1.ª parte do modelo da liga."""
        self.rho = rho
        self.half_time_share = half_time_share
        self.max_goals = max_goals

    def _error(self, lam: float, mu: float, line: SharpLine) -> float:
        """Soma dos quadrados das diferenças para os preços da referência."""
        matrix = score_matrix(lam, mu, self.rho, self.max_goals)
        home = sum(v for (i, j), v in matrix.items() if i > j)
        draw = sum(v for (i, j), v in matrix.items() if i == j)
        error = (home - line.result["1"]) ** 2 + (draw - line.result["X"]) ** 2 + \
            (1 - home - draw - line.result["2"]) ** 2
        for point, probs in line.totals.items():
            if point % 1 == 0.5:
                over = sum(v for (i, j), v in matrix.items() if i + j > point)
                error += (over - probs["O"]) ** 2
        return error

    def fit(self, line: SharpLine, start: tuple[float, float] = (1.4, 1.1)) -> tuple[float, float]:
        """Golos esperados (casa, fora) que melhor reproduzem os preços (descida por coordenadas em escala log)."""
        point = [math.log(start[0]), math.log(start[1])]
        best = self._error(math.exp(point[0]), math.exp(point[1]), line)
        step = 0.4
        while step > 0.002:
            improved = False
            for axis in (0, 1):
                for direction in (1, -1):
                    trial = point.copy()
                    trial[axis] += direction * step
                    if not -2.5 < trial[axis] < 1.8:  # entre 0,08 e 6 golos
                        continue
                    error = self._error(math.exp(trial[0]), math.exp(trial[1]), line)
                    if error < best:
                        point, best, improved = trial, error, True
            if not improved:
                step /= 2
        return math.exp(point[0]), math.exp(point[1])

    def probabilities(self, line: SharpLine, start: tuple[float, float] = (1.4, 1.1)) -> Probabilities:
        """Probabilidades do jogo segundo a referência (ver a classe)."""
        lam, mu = self.fit(line, start)
        matrix = score_matrix(lam, mu, self.rho, self.max_goals)
        home_share, away_share = self.half_time_share
        exact = {("1x2", key): p for key, p in line.result.items()}
        for point, probs in line.totals.items():
            if point % 1 == 0.5:
                exact[("totals", f"O{point:g}")] = probs["O"]
                exact[("totals", f"U{point:g}")] = probs["U"]
        over25 = exact.get(("totals", "O2.5"), sum(v for (i, j), v in matrix.items() if i + j > 2))
        return Probabilities(
            home=line.result["1"], draw=line.result["X"], away=line.result["2"], over25=over25,
            btts=sum(v for (i, j), v in matrix.items() if i > 0 and j > 0), expected_home=lam, expected_away=mu,
            full_time=matrix, half_time=score_matrix(lam * home_share, mu * away_share, 0.0, self.max_goals),
            exact=exact,
        )
