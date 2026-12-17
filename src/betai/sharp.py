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

import bisect
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests

from .fair import devig_power
from .http import DEFAULT_TIMEOUT
from .model import Probabilities, dixon_coles, score_matrix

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
        event_id: Identificador do jogo na The Odds API (campo "id"), para pedir os mercados do jogo (ex.: os
            cantos, ver corner_reference.py); None se a resposta não o tiver.
    """

    kickoff: datetime
    home: str
    away: str
    result: dict[str, float]
    totals: dict[float, dict[str, float]] = field(default_factory=dict)
    event_id: str | None = None


class OddsApiSource:
    """Base das fontes da The Odds API: sessão, chave, respostas guardadas em disco e créditos restantes.

    Cada resposta fica guardada em disco durante `max_age` (uma segunda corrida pouco depois não paga outra vez),
    numa entrada por chave ({chave: {"fetched": ISO, "events": resposta}}); várias fontes podem partilhar o
    ficheiro, com chaves diferentes. As entradas com mais de KEEP são apagadas quando o ficheiro é escrito.
    `remaining` diz quantos créditos sobram depois do último pedido (None se não houve pedido).
    """

    BOOKMAKER = "pinnacle"
    KEEP = timedelta(days=2)

    def __init__(self, session: requests.Session, api_key: str, cache_path: Path | None = None,
                 max_age: timedelta = timedelta(minutes=15)) -> None:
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
        """Respostas guardadas ({chave: {"fetched": ISO, "events": ...}}); vazio se não houver ou falhar."""
        if not self.cache_path or not self.cache_path.exists():
            return {}
        try:
            cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return cache if isinstance(cache, dict) else {}

    @staticmethod
    def _age(entry: object, now: datetime) -> timedelta | None:
        """Idade de uma entrada guardada (None se estiver estragada)."""
        try:
            return now - datetime.fromisoformat(entry["fetched"])  # type: ignore[index]
        except (KeyError, TypeError, ValueError):
            return None

    def _cached(self, key: str, now: datetime) -> object | None:
        """Resposta guardada com esta chave, se ainda for recente."""
        entry = self._cache().get(key)
        if not isinstance(entry, dict) or "events" not in entry:
            return None  # entrada estragada: pede de novo
        age = self._age(entry, now)
        # uma entrada "do futuro" (relógio trocado) não é recente: pede de novo
        return entry["events"] if age is not None and timedelta(0) <= age <= self.max_age else None

    def _store(self, key: str, payload: object, now: datetime) -> None:
        """Guarda a resposta (sem guardar nada se o ficheiro não puder ser escrito) e apaga as entradas velhas."""
        if not self.cache_path:
            return
        cache = {k: v for k, v in self._cache().items() if (age := self._age(v, now)) is not None and age <= self.KEEP}
        cache[key] = {"fetched": now.isoformat(), "events": payload}
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        except OSError as exc:
            log.warning("The Odds API: não foi possível guardar a cache (%s)", exc)

    def _track_credits(self, response: requests.Response) -> str:
        """Guarda os créditos restantes indicados na resposta; devolve o texto do cabeçalho (vazio se faltar)."""
        remaining = response.headers.get("x-requests-remaining", "")
        self.remaining = int(float(remaining)) if remaining.replace(".", "", 1).isdigit() else self.remaining
        return remaining


class PinnacleOdds(OddsApiSource):
    """Odds da Pinnacle pela The Odds API (região EU): resultado final e linha principal de golos.

    Custo: 1 crédito por mercado e por liga em cada pedido (2 por liga). Cada resposta fica guardada em disco
    durante `max_age` (ver OddsApiSource). Nunca lança exceção: sem resposta, a liga fica sem referência e o
    relatório avisa.
    """

    URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
    EVENTS_URL = "https://api.the-odds-api.com/v4/sports/{sport}/events"
    DRAW = "Draw"

    def fetch(self, sport: str, now: datetime | None = None) -> list[SharpLine]:
        """Preços justos dos próximos jogos da liga (da cache se forem recentes; lista vazia se falhar)."""
        now = now or datetime.now(UTC)
        if (cached := self._cached(sport, now)) is not None:
            log.info("Pinnacle %s: da cache (sem gastar créditos)", sport)
            return self.parse(cached)  # type: ignore[arg-type]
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
        remaining = self._track_credits(response)
        log.info("Pinnacle %s: %s créditos restantes", sport, remaining or "?")
        events = response.json()
        self._store(sport, events, now)
        return self.parse(events)

    def has_games(self, sport: str, start: datetime, end: datetime) -> bool:
        """Se a competição tem jogos que começam entre `start` e `end` (pedido grátis: não gasta créditos).

        Evita pagar odds das taças, que têm jogos em poucos dias. Se o pedido falhar, devolve True (segue-se como
        se houvesse jogos).
        """
        stamp = "%Y-%m-%dT%H:%M:%SZ"
        params = {"apiKey": self.api_key, "commenceTimeFrom": start.astimezone(UTC).strftime(stamp),
                  "commenceTimeTo": end.astimezone(UTC).strftime(stamp)}
        try:
            response = self.session.get(self.EVENTS_URL.format(sport=sport), params=params, timeout=DEFAULT_TIMEOUT)
            if response.status_code != 200:
                log.warning("The Odds API: jogos de %s recusados (%s)", sport, response.status_code)
                return True
            return bool(response.json())
        except (requests.RequestException, ValueError) as exc:
            log.warning("The Odds API: jogos de %s indisponíveis (%s)", sport, type(exc).__name__)
            return True

    def parse(self, events: list[dict]) -> list[SharpLine]:
        """Jogos com o resultado final da Pinnacle (e a linha de golos e o identificador, se houver)."""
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
            event_id = str(event["id"]) if event.get("id") else None
            lines.append(SharpLine(kickoff, home, away, devig_power(odds), self._totals(found.get("totals", [])),
                                   event_id))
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


class ComPoisson:
    """Distribuição de Conway-Maxwell-Poisson dos golos de uma equipa, dada a média.

    P(k) ∝ taxa^k / (k!)^nu: com nu = 1 é a Poisson; com nu > 1 os golos variam menos à volta da média. Nas odds de
    fecho da Pinnacle (13 241 jogos, 2019/20–2025/26) a Poisson exagerava as goleadas do favorito (vence por 3 ou
    mais: 0,88 do previsto), as ambas marcam e os jogos com 5 ou mais golos; com nu = 1,15 (e rho = −0,04) esses
    desvios quase desaparecem nas épocas de teste e a perda logarítmica dos mercados derivados baixa.

    A taxa que dá cada média é interpolada numa tabela calculada uma vez (em escala log).
    """

    def __init__(self, nu: float, max_goals: int, points: int = 600) -> None:
        """Prepara a tabela taxa → média para goals de 0 a max_goals (a cauda é somada até max_goals + 15)."""
        self.nu = nu
        self.max_goals = max_goals
        self._log_fact = [math.lgamma(k + 1) for k in range(max_goals + 16)]
        low, high = math.log(0.01), math.log(40.0)
        self._log_rates = [low + i * (high - low) / (points - 1) for i in range(points)]
        self._log_means = [math.log(self._mean(r)) for r in self._log_rates]

    def _weights(self, log_rate: float) -> list[float]:
        """Probabilidades de 0, 1, 2… golos (com a cauda), para a taxa dada."""
        logs = [k * log_rate - self.nu * f for k, f in enumerate(self._log_fact)]
        top = max(logs)
        weights = [math.exp(v - top) for v in logs]
        total = sum(weights)
        return [w / total for w in weights]

    def _mean(self, log_rate: float) -> float:
        """Média de golos para a taxa dada."""
        return sum(k * w for k, w in enumerate(self._weights(log_rate)))

    def pmf(self, mean: float) -> list[float]:
        """P(0), …, P(max_goals) para a média dada (interpolação linear em log)."""
        target = math.log(min(max(mean, 0.011), 35.0))
        index = min(max(bisect.bisect_left(self._log_means, target), 1), len(self._log_means) - 1)
        x0, x1 = self._log_means[index - 1], self._log_means[index]
        y0, y1 = self._log_rates[index - 1], self._log_rates[index]
        log_rate = y0 + (y1 - y0) * (target - x0) / (x1 - x0)
        return self._weights(log_rate)[: self.max_goals + 1]


class ImpliedGoals:
    """Converte os preços justos de um jogo em probabilidades de todos os mercados.

    Ajusta os golos esperados (casa, fora) para que a distribuição de golos (Conway-Maxwell-Poisson com Dixon-Coles,
    ver ComPoisson) reproduza o resultado final e todas as linhas de golos da referência (de meio golo, inteiras ou
    de quarto, ver over_probability). O resultado final e as linhas de meio golo ficam exatamente os da referência;
    o resto (outras linhas, handicap, intervalo, ambas marcam) sai da matriz ajustada.

    Sem nenhuma linha de golos, o resultado final não diz quantos golos haverá (um 70% de vitória tanto dá 1-0 como
    4-2): nesse caso só o resultado final tem referência, e os outros mercados ficam sem ela (ver value.py).
    """

    RHO = -0.04  # correção de Dixon-Coles medida com nu = 1,15 (ver ComPoisson)
    NU = 1.15

    def __init__(self, rho: float, half_time_share: tuple[float, float], max_goals: int = 10,
                 nu: float = NU) -> None:
        """Cria o ajuste.

        Args:
            rho: Correção de Dixon-Coles (ImpliedGoals.RHO é a medida nas odds da Pinnacle).
            half_time_share: Fração dos golos marcados na 1.ª parte (do modelo da liga).
            max_goals: Golos máximos de cada equipa na matriz.
            nu: Dispersão dos golos (1 = Poisson; ver ComPoisson).
        """
        self.rho = rho
        self.half_time_share = half_time_share
        self.max_goals = max_goals
        self.goals = ComPoisson(nu, max_goals)

    def matrix(self, lam: float, mu: float) -> dict[tuple[int, int], float]:
        """Matriz de resultados finais para os golos esperados (casa, fora), normalizada."""
        home_p, away_p = self.goals.pmf(lam), self.goals.pmf(mu)
        cells = {(i, j): ph * pa * dixon_coles(i, j, lam, mu, self.rho)
                 for i, ph in enumerate(home_p) for j, pa in enumerate(away_p)}
        total = sum(cells.values())
        return {k: v / total for k, v in cells.items()}

    def _error(self, lam: float, mu: float, line: SharpLine) -> float:
        """Soma dos quadrados das diferenças para os preços da referência."""
        matrix = self.matrix(lam, mu)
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
        matrix = self.matrix(lam, mu)
        home_share, away_share = self.half_time_share
        exact = {("1x2", key): p for key, p in line.result.items()}
        result = line.result  # a hipótese dupla é a soma de dois preços da referência: também é um preço dela
        exact |= {("dc", "1X"): result["1"] + result["X"], ("dc", "12"): result["1"] + result["2"],
                  ("dc", "X2"): result["X"] + result["2"]}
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
            exact=exact, goal_lines=tuple(sorted(line.totals)),
        )
