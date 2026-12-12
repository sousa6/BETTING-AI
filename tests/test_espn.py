"""Testes do cliente da ESPN: pausa entre pedidos, falhas e paragem após recusa."""

from __future__ import annotations

import requests

from betai.espn import EspnClient


class Response:
    def __init__(self, data=None, status=200, bad_json=False):
        self.data, self.status_code, self.bad_json = data, status, bad_json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def json(self):
        if self.bad_json:
            raise ValueError("not json")
        return self.data


class Session:
    """Sessão falsa: devolve as respostas pela ordem (ou lança a exceção dada)."""

    def __init__(self, *responses):
        self.responses, self.urls = list(responses), []

    def get(self, url, params=None, timeout=None):
        self.urls.append((url, params))
        item = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(item, Exception):
            raise item
        return item


class Clock:
    """Relógio falso: o tempo só avança com as esperas."""

    def __init__(self):
        self.now, self.waits = 100.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(round(seconds, 3))
        self.now += seconds


def test_get_builds_the_url_and_waits_between_requests():
    clock = Clock()
    session = Session(Response({"events": []}))
    client = EspnClient(session, interval=0.3, sleep=clock.sleep, clock=clock)
    assert client.get("eng.1", "scoreboard", {"dates": "202612"}) == {"events": []}
    clock.now += 0.1
    assert client.get("uefa.champions", "summary", {"event": "1"}) == {"events": []}
    assert clock.waits == [0.2] and client.calls == 2
    assert session.urls[0] == ("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard",
                               {"dates": "202612"})
    assert session.urls[1][0].endswith("/uefa.champions/summary")


def test_refusal_blocks_the_client_for_the_rest_of_the_run():
    session = Session(Response(status=429), Response({"ok": 1}))
    client = EspnClient(session, interval=0)
    assert client.get("eng.1", "scoreboard", {}) is None and client.blocked
    assert client.get("eng.1", "scoreboard", {}) is None and len(session.urls) == 1


def test_errors_return_none_and_block_after_several_in_a_row():
    session = Session(requests.ConnectionError("down"), Response(bad_json=True), Response(["list"]),
                      Response(status=500), Response({"ok": 1}))
    client = EspnClient(session, interval=0, max_errors=3)
    assert [client.get("eng.1", "summary", {}) for _ in range(3)] == [None, None, None]
    assert client.blocked and client.get("eng.1", "summary", {}) is None
    ok = EspnClient(Session(Response(status=500), Response({"ok": 1})), interval=0, max_errors=2)
    assert ok.get("eng.1", "summary", {}) is None and ok.get("eng.1", "summary", {}) == {"ok": 1}
    assert not ok.blocked  # as falhas contam só seguidas
