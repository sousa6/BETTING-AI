"""Testes do envio para o Telegram com uma sessão falsa: pausas, som só na 1.ª, 429 e HTML recusado. Sem rede."""

from __future__ import annotations

import json
import logging

import requests

from betai.notifier import TelegramNotifier


def response(status: int, body: dict | None = None, headers: dict | None = None) -> requests.Response:
    """Resposta HTTP falsa no formato do Telegram."""
    r = requests.Response()
    r.status_code = status
    r._content = json.dumps(body or {"ok": 200 <= status < 300}).encode()
    r.headers.update(headers or {})
    return r


class FakeSession:
    """Sessão falsa: devolve as respostas pela ordem e guarda os pedidos."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.posts = []

    def post(self, url, timeout=None, json=None):
        self.posts.append(dict(json))
        item = self.responses.pop(0) if self.responses else response(200)
        if isinstance(item, Exception):
            raise item
        return item


def notifier(session, waits):
    return TelegramNotifier("SECRET-TOKEN", "42", session, pause=1.0, sleep=waits.append)


def test_messages_are_paced_and_only_the_first_one_makes_a_sound():
    session, waits = FakeSession(), []
    assert notifier(session, waits).send(["<b>um</b>", "dois", "três"]) is True
    assert [p["disable_notification"] for p in session.posts] == [False, True, True]
    assert all(p["parse_mode"] == "HTML" for p in session.posts) and waits == [1.0, 1.0]


def test_too_many_requests_waits_what_telegram_asks_then_retries(caplog):
    caplog.set_level(logging.WARNING)
    limited = response(429, {"ok": False, "description": "Too Many Requests: retry after 7",
                             "parameters": {"retry_after": 7}})
    session, waits = FakeSession(limited, response(200), response(429, headers={"Retry-After": "3"}), response(200)), []
    assert notifier(session, waits).send(["a", "b"]) is True
    assert waits == [7.0, 1.0, 3.0] and [p["text"] for p in session.posts] == ["a", "a", "b", "b"]
    assert "SECRET-TOKEN" not in caplog.text


def test_repeated_429_gives_up_after_the_retries():
    session, waits = FakeSession(*[response(429, {"parameters": {"retry_after": 120}})] * 5), []
    assert notifier(session, waits).send(["a"]) is False
    assert waits == [60.0, 60.0, 60.0] and len(session.posts) == 4  # espera no máximo 60 s; 3 novas tentativas


def test_rejected_html_is_sent_again_as_plain_text(caplog):
    caplog.set_level(logging.WARNING)
    rejected = response(400, {"ok": False, "description": "Bad Request: can't parse entities: Can't find end tag"})
    session, waits = FakeSession(rejected, response(200)), []
    assert notifier(session, waits).send(["<b>Há valor</b> &amp; <i>forte</i>"]) is True
    retry = session.posts[1]
    assert "parse_mode" not in retry and retry["text"] == "Há valor & forte" and retry["disable_notification"] is False
    assert "a reenviar como texto simples" in caplog.text


def test_a_429_then_rejected_html_still_delivers():
    session, waits = FakeSession(response(429, {"parameters": {"retry_after": 2}}),
                                 response(400, {"description": "Bad Request: can't parse entities"}), response(200)), []
    assert notifier(session, waits).send(["<b>x</b>"]) is True
    assert waits == [2.0] and session.posts[-1]["text"] == "x" and "parse_mode" not in session.posts[-1]


def test_other_errors_stop_without_logging_the_token(caplog):
    caplog.set_level(logging.ERROR)
    session, waits = FakeSession(response(400, {"description": "Bad Request: chat not found"})), []
    assert notifier(session, waits).send(["a", "b"]) is False
    assert len(session.posts) == 1 and "chat not found" in caplog.text and "SECRET-TOKEN" not in caplog.text
    offline = FakeSession(requests.ConnectionError("https://api.telegram.org/botSECRET-TOKEN/sendMessage"))
    assert notifier(offline, []).send(["a"]) is False
    assert "SECRET-TOKEN" not in caplog.text and "ConnectionError" in caplog.text


def test_a_failed_message_after_the_summary_does_not_stop_the_others(caplog):
    caplog.set_level(logging.ERROR)
    session, waits = FakeSession(response(200), response(500, {"description": "Internal"}), response(200)), []
    assert notifier(session, waits).send(["resumo", "aposta 1", "aposta 2"]) is True
    assert [p["text"] for p in session.posts] == ["resumo", "aposta 1", "aposta 2"]
    assert "1 de 3 mensagens" in caplog.text


def test_a_failed_summary_stops_so_the_report_can_be_sent_again():
    session = FakeSession(response(500), response(200))
    assert notifier(session, []).send(["resumo", "aposta 1"]) is False and len(session.posts) == 1
