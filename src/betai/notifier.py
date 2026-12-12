"""Envio do relatório: Telegram (normal) ou consola (--dry-run)."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable

import requests

from .http import DEFAULT_TIMEOUT
from .report import plain

log = logging.getLogger(__name__)


class Notifier(ABC):
    """Canal de envio das mensagens."""

    @abstractmethod
    def send(self, messages: list[str]) -> bool:
        """Envia as mensagens pela ordem.

        Returns:
            True se a primeira (o resumo do relatório) seguiu: a partir daí o relatório conta como enviado (as
            apostas ficam registadas e uma nova execução não o repete), mesmo que alguma das seguintes falhe.
        """


class ConsoleNotifier(Notifier):
    """Escreve as mensagens na consola (testes e --dry-run)."""

    def send(self, messages: list[str]) -> bool:
        """Imprime as mensagens."""
        for text in messages:
            print(f"{plain(text)}\n{'═' * 40}")
        return True


class TelegramNotifier(Notifier):
    """Envia as mensagens por um bot do Telegram (formatação HTML, sem pré-visualização dos links).

    O relatório sai em várias mensagens seguidas: uma pausa entre elas (o Telegram limita ~1 mensagem por segundo
    num chat), só a primeira faz soar o telemóvel, um 429 ("Too Many Requests") espera o retry_after pedido e tenta
    de novo, e uma mensagem cujo HTML o Telegram recuse segue outra vez como texto simples (nunca se perde).
    """

    API = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self, token: str, chat_id: str, session: requests.Session, pause: float = 1.0, retries: int = 3,
                 max_wait: float = 60.0, sleep: Callable[[float], None] = time.sleep) -> None:
        """Cria o canal.

        Args:
            token: Token do bot (só vai no URL; nunca para o log).
            chat_id: Chat de destino.
            session: Sessão HTTP.
            pause: Segundos entre mensagens.
            retries: Tentativas extra depois de um 429.
            max_wait: Espera máxima depois de um 429 (segundos).
            sleep: Função de espera (substituível nos testes).
        """
        self.url = self.API.format(token=token)
        self.chat_id = chat_id
        self.session = session
        self.pause = pause
        self.retries = retries
        self.max_wait = max_wait
        self.sleep = sleep

    def send(self, messages: list[str]) -> bool:
        """Envia cada mensagem (pausa entre elas; só a primeira com som).

        Se a primeira falhar, pára (nada chegou: uma nova execução pode repetir o relatório inteiro). Uma falha
        numa das seguintes fica no log e as outras seguem na mesma: o resumo já chegou, e repetir o relatório
        enviaria tudo outra vez.
        """
        failed = 0
        for i, text in enumerate(messages):
            if i:
                self.sleep(self.pause)
            if self._deliver(text, silent=i > 0):
                continue
            if i == 0:
                return False
            failed += 1
        if failed:
            log.error("Telegram: %d de %d mensagens não seguiram", failed, len(messages))
        return bool(messages)

    def _post(self, payload: dict) -> requests.Response | None:
        """Envia o pedido; devolve a resposta (também nos erros HTTP) ou None numa falha de rede."""
        try:
            return self.session.post(self.url, timeout=DEFAULT_TIMEOUT, json=payload)
        except requests.RequestException as exc:  # o URL tem o token: nunca vai para o log
            if exc.response is not None:
                return exc.response
            log.error("Telegram inacessível (%s)", type(exc).__name__)
            return None

    @staticmethod
    def _description(response: requests.Response) -> str:
        """Motivo da recusa dado pelo Telegram (curto)."""
        try:
            return str(response.json().get("description", ""))[:200]
        except ValueError:
            return (response.text or "")[:200]

    @staticmethod
    def _retry_after(response: requests.Response) -> float:
        """Segundos pedidos pelo Telegram num 429 (parameters.retry_after ou o cabeçalho Retry-After; 1 s se não)."""
        try:
            return float(response.json()["parameters"]["retry_after"])
        except (ValueError, KeyError, TypeError):
            pass
        try:
            return float(response.headers.get("Retry-After", 1))
        except (TypeError, ValueError):
            return 1.0

    def _deliver(self, text: str, silent: bool) -> bool:
        """Envia uma mensagem: repete depois de um 429 e reenvia sem formatação se o HTML for recusado."""
        payload = {"chat_id": self.chat_id, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True,
                   "disable_notification": silent}
        waits = 0
        while (response := self._post(payload)) is not None:
            status = response.status_code
            if 200 <= status < 300:
                return True
            detail = self._description(response)
            if status == 429 and waits < self.retries:
                waits += 1
                wait = min(max(self._retry_after(response), 0.0), self.max_wait)
                log.warning("Telegram: demasiados pedidos; nova tentativa daqui a %.0f s", wait)
                self.sleep(wait)
                continue
            if status == 400 and "parse_mode" in payload and "parse entities" in detail.lower():
                log.warning("Telegram recusou o HTML (%s): a reenviar como texto simples", detail)
                payload = {k: v for k, v in payload.items() if k != "parse_mode"} | {"text": plain(text)}
                continue
            log.error("Telegram recusou a mensagem (%s) %s", status, detail)
            return False
        return False
