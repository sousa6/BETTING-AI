"""Preço justo dos cantos: as linhas de cantos da Pinnacle (The Odds API, mercados do jogo), sem a margem.

A Pinnacle dá cantos pelo pedido de um jogo (não pelo da liga):
    GET /v4/sports/{sport}/events/{event_id}/odds?regions=eu&bookmakers=pinnacle&markets=<mercados>&oddsFormat=decimal
com os mercados "alternate_totals_corners" (total de cantos), "alternate_team_totals_corners" (cantos de cada
equipa: o campo "description" diz a equipa) e "alternate_spreads_corners" (handicap de cantos: "name" = equipa,
"point" = linha dessa equipa). A resposta é o JSON de odds de um jogo: bookmakers[].markets[].outcomes[] com
"name" ("Over"/"Under" ou a equipa), "price" e "point".

Custo: 1 crédito por mercado devolvido em cada jogo (um mercado sem odds não custa). O plano grátis dá 500 créditos
por mês e o resultado final e os golos já gastam ~200: por isso só se pedem os cantos de poucos jogos por execução
(os de maior valor aparente, ver corner_screen.py) e nunca com poucos créditos. Cada resposta fica guardada em disco
durante `max_age` (no mesmo ficheiro das odds da liga, ver sharp.OddsApiSource).

Cada linha completa (os dois lados) perde a margem pelo método da potência (fair.devig_power), como o resultado
final. Só entram meias-linhas (as linhas inteiras e de quarto têm reembolso e não existem nos cantos da Betclic), com
as chaves de corner_markets.py, para cair nas mesmas seleções das odds da Betclic.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime

import requests

from .corner_markets import handicap_key, total_key
from .fair import devig_power
from .http import DEFAULT_TIMEOUT
from .sharp import OddsApiSource

log = logging.getLogger(__name__)


def _half_line(value: float) -> bool:
    """Se é uma meia-linha (x,5)."""
    return abs(value % 1 - 0.5) < 1e-9


class PinnacleCorners(OddsApiSource):
    """Preços justos de cantos da Pinnacle para um jogo: {(mercado, seleção): probabilidade sem margem}.

    Nunca lança exceção: sem resposta (rede, recusa, jogo sem cantos), o jogo fica sem preço de cantos e as suas
    seleções de cantos ficam só como informação (ver value.py).
    """

    URL = "https://api.the-odds-api.com/v4/sports/{sport}/events/{event_id}/odds"
    # Mercado da The Odds API → mercados nossos que ele preça.
    MARKETS = {
        "alternate_totals_corners": ("corners_total",),
        "alternate_team_totals_corners": ("corners_home", "corners_away"),
        "alternate_spreads_corners": ("corners_handicap",),
    }
    PREFIX = "corners|"

    @classmethod
    def priced(cls, markets: Iterable[str]) -> set[str]:
        """Os nossos mercados de cantos que estes mercados da The Odds API dão (os desconhecidos são ignorados)."""
        return {ours for market in markets for ours in cls.MARKETS.get(market, ())}

    def fetch(self, sport: str, event_id: str, markets: Iterable[str],
              now: datetime | None = None) -> dict[tuple[str, str], float]:
        """Probabilidades sem margem das linhas de cantos do jogo (da cache se forem recentes; vazio se falhar).

        Args:
            sport: Liga na The Odds API ("soccer_epl").
            event_id: Identificador do jogo na The Odds API (SharpLine.event_id).
            markets: Mercados a pedir (chaves de MARKETS; cada um custa 1 crédito se vier com odds).
            now: Momento atual (para a idade da cache).
        """
        now = now or datetime.now(UTC)
        wanted = [m for m in dict.fromkeys(markets) if m in self.MARKETS]
        if not wanted or not event_id:
            return {}
        key = f"{self.PREFIX}{sport}|{event_id}|{','.join(wanted)}"
        if (cached := self._cached(key, now)) is not None:
            log.info("Pinnacle cantos %s: da cache (sem gastar créditos)", event_id)
            return self.parse(cached)
        params = {"apiKey": self.api_key, "regions": "eu", "markets": ",".join(wanted), "oddsFormat": "decimal",
                  "bookmakers": self.BOOKMAKER}
        try:
            response = self.session.get(self.URL.format(sport=sport, event_id=event_id), params=params,
                                        timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as exc:
            log.warning("Pinnacle cantos: falha de rede em %s (%s)", event_id, type(exc).__name__)
            return {}
        if response.status_code != 200:
            log.warning("Pinnacle cantos: %s recusado (%s) %s", event_id, response.status_code, response.text[:150])
            return {}
        remaining = self._track_credits(response)
        log.info("Pinnacle cantos %s: %s créditos restantes", event_id, remaining or "?")
        try:
            payload = response.json()
        except ValueError:
            log.warning("Pinnacle cantos: resposta de %s sem JSON", event_id)
            return {}
        self._store(key, payload, now)
        return self.parse(payload)

    def parse(self, event: object) -> dict[tuple[str, str], float]:
        """Probabilidades sem margem de todas as meias-linhas completas de cantos do jogo (vazio se faltarem)."""
        if not isinstance(event, dict):
            return {}
        home, away = str(event.get("home_team", "")), str(event.get("away_team", ""))
        book = next((b for b in event.get("bookmakers") or [] if isinstance(b, dict)
                     and b.get("key") == self.BOOKMAKER), None)
        fair: dict[tuple[str, str], float] = {}
        for market in (book or {}).get("markets") or []:
            if not isinstance(market, dict):
                continue
            outcomes = [o for o in market.get("outcomes") or [] if isinstance(o, dict)]
            for ours, odds in self._lines(str(market.get("key")), outcomes, home, away).items():
                fair |= {(ours[0], k): p for k, p in devig_power(odds).items()}
        return fair

    @staticmethod
    def _lines(market: str, outcomes: list[dict], home: str,
               away: str) -> dict[tuple[str, float], dict[str, float]]:
        """Linhas completas de um mercado: (nosso mercado, linha) → {seleção: odd} (só meias-linhas)."""
        lines: dict[tuple[str, float], dict[str, float]] = {}
        for outcome in outcomes:
            try:
                point, price = float(outcome["point"]), float(outcome["price"])
            except (KeyError, TypeError, ValueError):
                continue
            name = str(outcome.get("name"))
            if price <= 1 or not _half_line(point):
                continue
            side = {"Over": "O", "Under": "U"}.get(name)
            if market == "alternate_totals_corners" and side:
                lines.setdefault(("corners_total", point), {})[total_key(side, point)] = price
            elif market == "alternate_team_totals_corners" and side:
                team = str(outcome.get("description"))
                ours = "corners_home" if team == home else "corners_away" if team == away else None
                if ours:
                    lines.setdefault((ours, point), {})[total_key(side, point)] = price
            elif market == "alternate_spreads_corners" and name in (home, away):
                line = point if name == home else -point  # a linha fica sempre do lado da casa
                lines.setdefault(("corners_handicap", line), {})[
                    handicap_key(line, "1" if name == home else "2")] = price
        return {k: odds for k, odds in lines.items() if len(odds) == 2}
