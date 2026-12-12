"""Pedidos à API pública da ESPN (placares e resumos de jogos), com cortesia e paragem quando recusa.

Todos os pedidos da recolha (formações, estatísticas, folhas de jogo) passam por aqui: há uma pausa mínima entre
pedidos, conta-se quantos se fizeram e, se a ESPN recusar (403/429) ou falhar várias vezes seguidas, deixa de se
pedir nesta execução. Nunca lança exceção: sem resposta, quem pede fica sem esses dados (sem táticas ou sem contexto
de cansaço), e o relatório sai na mesma.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

import requests

from .http import DEFAULT_TIMEOUT

log = logging.getLogger(__name__)


class EspnClient:
    """Cliente da API pública da ESPN para futebol.

    Attributes:
        calls: Pedidos feitos nesta execução.
        blocked: True depois de uma recusa (403/429) ou de `max_errors` falhas seguidas: não pede mais nada.
    """

    URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{competition}/{kind}"
    REFUSED = (403, 429)

    def __init__(self, session: requests.Session, interval: float = 0.3, max_errors: int = 5,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        """Cria o cliente.

        Args:
            session: Sessão HTTP partilhada.
            interval: Segundos mínimos entre dois pedidos (cortesia com a ESPN).
            max_errors: Falhas seguidas (rede, resposta inválida) a partir das quais deixa de pedir.
            sleep: Função de espera (substituível nos testes).
            clock: Relógio monotónico em segundos (substituível nos testes).
        """
        self.session = session
        self.interval = interval
        self.max_errors = max_errors
        self.sleep = sleep
        self.clock = clock
        self.calls = 0
        self.blocked = False
        self._errors = 0
        self._last: float | None = None

    def get(self, competition: str, kind: str, params: dict) -> dict | None:
        """Pede `kind` ("scoreboard" ou "summary") de uma competição ("eng.1", "uefa.champions"…).

        Returns:
            O JSON da resposta, ou None se falhar ou se o cliente estiver bloqueado.
        """
        if self.blocked:
            return None
        self._wait()
        self.calls += 1
        try:
            response = self.session.get(self.URL.format(competition=competition, kind=kind), params=params,
                                        timeout=DEFAULT_TIMEOUT)
            status = getattr(response, "status_code", 200)
            if status in self.REFUSED:
                self.blocked = True
                log.warning("ESPN recusou o pedido (%s): sem mais pedidos nesta execução", status)
                return None
            response.raise_for_status()
            data = response.json()
        except (requests.RequestException, ValueError) as exc:
            self._failed(f"{competition}/{kind}", exc)
            return None
        if not isinstance(data, dict):
            self._failed(f"{competition}/{kind}", ValueError("resposta sem objeto JSON"))
            return None
        self._errors = 0
        return data

    def _wait(self) -> None:
        """Espera o que faltar para cumprir o intervalo mínimo desde o último pedido."""
        now = self.clock()
        if self._last is not None and (missing := self.interval - (now - self._last)) > 0:
            self.sleep(missing)
            now = self.clock()
        self._last = now

    def _failed(self, what: str, exc: Exception) -> None:
        """Regista uma falha; ao fim de `max_errors` seguidas, bloqueia o cliente."""
        self._errors += 1
        log.warning("ESPN indisponível (%s): %s", what, exc)
        if self._errors >= self.max_errors:
            self.blocked = True
            log.warning("ESPN: %d falhas seguidas, sem mais pedidos nesta execução", self._errors)
