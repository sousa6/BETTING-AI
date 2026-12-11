"""Envio do relatório: Telegram (normal) ou consola (--dry-run)."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import requests

from .http import DEFAULT_TIMEOUT
from .report import plain

log = logging.getLogger(__name__)


class Notifier(ABC):
    """Canal de envio das mensagens."""

    @abstractmethod
    def send(self, messages: list[str]) -> bool:
        """Envia as mensagens pela ordem; True se todas seguiram."""


class ConsoleNotifier(Notifier):
    """Escreve as mensagens na consola (testes e --dry-run)."""

    def send(self, messages: list[str]) -> bool:
        """Imprime as mensagens."""
        for text in messages:
            print(f"{plain(text)}\n{'═' * 40}")
        return True


class TelegramNotifier(Notifier):
    """Envia as mensagens por um bot do Telegram (formatação HTML, sem pré-visualização dos links)."""

    API = "https://api.telegram.org/bot{token}/sendMessage"

    def __init__(self, token: str, chat_id: str, session: requests.Session) -> None:
        """Cria o canal com o token do bot e o chat de destino."""
        self.url = self.API.format(token=token)
        self.chat_id = chat_id
        self.session = session

    def send(self, messages: list[str]) -> bool:
        """Envia cada mensagem; pára no primeiro erro."""
        for text in messages:
            try:
                response = self.session.post(self.url, timeout=DEFAULT_TIMEOUT, json={
                    "chat_id": self.chat_id, "text": text, "parse_mode": "HTML",
                    "disable_web_page_preview": True})
                response.raise_for_status()
            except requests.RequestException as exc:  # o URL tem o token: nunca vai para o log
                status = exc.response.status_code if exc.response is not None else type(exc).__name__
                detail = exc.response.text[:200] if exc.response is not None else ""
                log.error("Telegram recusou a mensagem (%s) %s", status, detail)
                return False
        return True
