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

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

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

    Custo: 1 crédito por mercado e por liga em cada pedido (2 por liga). Para poupar créditos, cada resposta fica
    guardada em disco durante `max_age` (uma segunda corrida pouco depois não paga outra vez) e `remaining` diz
    quantos créditos sobram depois do último pedido. Nunca lança exceção: sem resposta, a liga fica sem referência
    e o relatório avisa.
    """

    URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
    BOOKMAKER = "pinnacle"
    DRAW = "Draw"

    def __init__(self, session: requests.Session, api_key: str, cache_path: Path | None = None,
                 max_age: timedelta = timedelta(hours=2)) -> None:
        """Cria a fonte.

        Args:
            session: Sessão HTTP partilhada.
            api_key: Chave da The Odds API (nunca vai para o log).
            cache_path: Ficheiro das respostas guardadas (None = sem cache).
            max_age: Idade máxima de uma resposta guardada.
        """
        self.session = session
        self.api_key = api_key
        self.cache_path = cache_path
        self.max_age = max_age
        self.remaining: int | None = None

    def _cache(self) -> dict:
        """Respostas guardadas ({desporto: {"fetched": ISO, "events": [...]}}); vazio se não houver ou falhar."""
        if not self.cache_path or not self.cache_path.exists():
            return {}
        try:
            return json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _cached(self, sport: str, now: datetime) -> list[dict] | None:
        """Resposta guardada da liga, se ainda for recente."""
        entry = self._cache().get(sport)
        try:
            fresh = now - datetime.fromisoformat(entry["fetched"]) <= self.max_age if entry else False
        except (KeyError, TypeError, ValueError):
            fresh = False
        return entry["events"] if fresh else None

    def _store(self, sport: str, events: list[dict], now: datetime) -> None:
        """Guarda a resposta da liga (sem guardar nada se o ficheiro não puder ser escrito)."""
        if not self.cache_path:
            return
        cache = self._cache()
        cache[sport] = {"fetched": now.isoformat(), "events": events}
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            log.warning("Pinnacle: não foi possível guardar a cache (%s)", exc)

    def fetch(self, sport: str, now: datetime | None = None) -> list[SharpLine]:
        """Preços justos dos próximos jogos da liga (da cache se forem recentes; lista vazia se falhar)."""
        now = now or datetime.now(UTC)
        if (cached := self._cached(sport, now)) is not None:
            log.info("Pinnacle %s: da cache (sem gastar créditos)", sport)
            return self.parse(cached)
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
        remaining = response.headers.get("x-requests-remaining", "")
        self.remaining = int(float(remaining)) if remaining.replace(".", "", 1).isdigit() else self.remaining
        log.info("Pinnacle %s: %s créditos restantes", sport, remaining or "?")
        events = response.json()
        self._store(sport, events, now)
        return self.parse(events)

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


def total_goals(matrix: dict[tuple[int, int], float]) -> dict[int, float]:
    """Distribuição do total de golos a partir da matriz de resultados."""
    totals: dict[int, float] = {}
    for (i, j), v in matrix.items():
        totals[i + j] = totals.get(i + j, 0.0) + v
    return totals


def over_probability(totals: dict[int, float], point: float) -> float:
    """Probabilidade justa de "mais de `point` golos", como a casa a mostra (sem margem), em qualquer linha.

    Linhas de meio golo (2,5): P(total > linha). Linhas inteiras (3,0) devolvem a aposta no empate da linha, e as de
    quarto (3,25 = metade em 3,0 e metade em 3,5) dividem a aposta: a odd justa é a que dá valor esperado zero, ou
    seja, probabilidade equivalente = ganhos / (ganhos + perdas), somados nas partes da linha.
    """
    parts = [point] if (point * 4) % 2 == 0 else [point - 0.25, point + 0.25]
    wins = sum(sum(v for t, v in totals.items() if t > part) for part in parts)
    losses = sum(sum(v for t, v in totals.items() if t < part) for part in parts)
    return wins / (wins + losses) if wins + losses else 0.0


class ImpliedGoals:
    """Converte os preços justos de um jogo em probabilidades de todos os mercados.

    Ajusta os golos esperados (casa, fora) para que o Poisson com Dixon-Coles reproduza o resultado final e todas as
    linhas de golos da referência (de meio golo, inteiras ou de quarto, ver over_probability). O resultado final e
    as linhas de meio golo ficam exatamente os da referência; o resto (outras linhas, handicap, intervalo, ambas
    marcam) sai da matriz ajustada.

    Sem nenhuma linha de golos, o resultado final não diz quantos golos haverá (um 70% de vitória tanto dá 1-0 como
    4-2): nesse caso só o resultado final tem referência, e os outros mercados ficam sem ela (ver value.py).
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
        totals = total_goals(matrix)
        for point, probs in line.totals.items():
            error += (over_probability(totals, point) - probs["O"]) ** 2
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
        with_goals = bool(line.totals)
        return Probabilities(
            home=line.result["1"], draw=line.result["X"], away=line.result["2"], over25=over25,
            btts=sum(v for (i, j), v in matrix.items() if i > 0 and j > 0), expected_home=lam, expected_away=mu,
            full_time=matrix if with_goals else None,
            half_time=score_matrix(lam * home_share, mu * away_share, 0.0, self.max_goals) if with_goals else None,
            exact=exact,
        )
