"""Testes da leitura dos cantos da Betclic: gRPC-web (grpcweb.py), livros de cantos (corner_markets.py) e o pedido
educado por jogo (Betclic.corner_markets). Fixtures: resposta real gravada (SL Benfica – SC Braga, 14/12/2026) e
uma resposta sem a categoria "Estatísticas". Sem rede."""

from __future__ import annotations

import json
import logging
import struct
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path

import pytest
import requests

from betai import grpcweb
from betai.bookmakers import Betano, Betclic, FallbackBookmaker, OddsEvent, TheOddsApi
from betai.corner_markets import (
    BetclicCorners,
    handicap_key,
    main_line,
    one_x_two_book,
    over_under_book,
    overround,
    total_key,
)
from betai.markets import MarketBook, Selection

FIXTURES = Path(__file__).parent / "fixtures"
CORNERS_BIN = (FIXTURES / "betclic_grpc_corners.bin").read_bytes()


def books_by(books, market):
    return {" ".join(s.key for s in b.selections): b for b in books if b.market == market}


# ---------- gRPC-web ----------

def test_request_is_a_grpc_web_frame_with_match_language_and_category():
    body = grpcweb.encode_get_match_request(1301520676040704, "ca_ftb_prp")
    assert body[0] == 0 and struct.unpack(">I", body[1:5])[0] == len(body) - 5
    msg = body[5:]
    assert msg.startswith(b"\x08") and b"\x12\x02pt" in msg and msg.endswith(b"\x1a\x0aca_ftb_prp")
    assert b"\x1a" not in grpcweb.encode_get_match_request(5, None)[5:]  # sem categoria: o separador por omissão


def test_frames_stop_at_an_incomplete_frame():
    assert [flag for flag, _ in grpcweb.frames(CORNERS_BIN)] == [0, 0x80]
    assert grpcweb.first_data_frame_complete(CORNERS_BIN)
    assert not grpcweb.first_data_frame_complete(CORNERS_BIN[:100]) and grpcweb.frames(CORNERS_BIN[:100]) == []


def test_decoded_fixture_has_the_ng_state_shape():
    payload = grpcweb.decode_response(CORNERS_BIN)
    assert payload == json.loads((FIXTURES / "betclic_grpc_corners.json").read_text())
    match = payload["match"]
    assert match["name"] == "SL Benfica - SC Braga"
    assert [c["name"] for c in match["contestants"]] == ["SL Benfica", "SC Braga"]
    cell = match["subCategories"][0]["markets"][0]["selectionMatrix"][0]["selections"][0]
    assert cell["selectionOneof"]["oneofKind"] == "selection" and cell["selectionOneof"]["selection"]["odds"] > 1
    assert grpcweb.decode_response(b"") is None


def test_corrupted_messages_are_value_errors():
    payload = grpcweb.frames(CORNERS_BIN)[0][1]
    with pytest.raises(ValueError):
        grpcweb.decode(payload[:-7], "GetMatchResponse")
    with pytest.raises(ValueError):
        grpcweb.decode(b"\x0b", "Match")  # tipo de fio 3 (grupos) não suportado
    assert grpcweb.decode(b"\x12\x01\x41", "SubCategory") == {"name": "A"}
    with pytest.raises(ValueError):
        grpcweb.decode(b"\x10\x05", "SubCategory")  # o mesmo campo de texto a chegar como número


# ---------- chaves e textos ----------

def test_keys_are_the_same_for_every_source():
    assert total_key("O", 9.5) == "O9.5" and total_key("U", 10.5) == "U10.5"
    assert handicap_key(-1.5, "1") == "-1.5|1" and handicap_key(0.5, "2") == "+0.5|2"


def test_labels_in_plain_portuguese():
    total = over_under_book("corners_total", 9.5, 1.7, 1.69)
    assert [s.label for s in total.selections] == ["Mais de 9,5 cantos", "Menos de 9,5 cantos"]
    team = over_under_book("corners_home", 4.5, 1.8, 1.8, "Benfica")
    assert [s.label for s in team.selections] == ["Benfica: mais de 4,5 cantos", "Benfica: menos de 4,5 cantos"]
    assert [s.label for s in one_x_two_book("Benfica", "Braga", (1.3, 8.0, 3.1)).selections] == [
        "Mais cantos: Benfica", "Mais cantos: empate", "Mais cantos: Braga"]


# ---------- Betclic ----------

@pytest.fixture(scope="module")
def betclic_books():
    return BetclicCorners().parse(grpcweb.decode_response(CORNERS_BIN))


def test_betclic_totals_lines_and_suspended_selection(betclic_books):
    totals = books_by(betclic_books, "corners_total")
    assert set(totals) == {"O7.5 U7.5", "O8.5 U8.5", "O9.5 U9.5", "O10.5 U10.5"}  # 11,5 tem um lado suspenso
    book = totals["O9.5 U9.5"]
    assert [s.odds for s in book.selections] == [1.7, 1.69] and book.selections[0].label == "Mais de 9,5 cantos"


def test_betclic_team_totals_use_the_contestant_names(betclic_books):
    home, away = books_by(betclic_books, "corners_home"), books_by(betclic_books, "corners_away")
    assert list(home) == ["O5.5 U5.5"] and list(away) == ["O3.5 U3.5"]
    assert home["O5.5 U5.5"].selections[0].label == "SL Benfica: mais de 5,5 cantos"
    assert away["O3.5 U3.5"].selections[1].label == "SC Braga: menos de 3,5 cantos"


def test_betclic_most_corners_is_one_three_way_book(betclic_books):
    (book,) = [b for b in betclic_books if b.market == "corners_1x2"]
    assert [(s.key, s.odds) for s in book.selections] == [("1", 1.33), ("X", 8.0), ("2", 3.13)]
    assert book.selections[0].label == "Mais cantos: SL Benfica"


def test_betclic_handicap_reads_both_decimal_separators(betclic_books):
    handicaps = books_by(betclic_books, "corners_handicap")
    assert set(handicaps) == {"-3.5|1 -3.5|2", "-2.5|1 -2.5|2", "-1.5|1 -1.5|2"}
    book = handicaps["-2.5|1 -2.5|2"]
    assert [s.odds for s in book.selections] == [1.82, 1.59]
    assert [s.label for s in book.selections] == ["Cantos: SL Benfica -2,5", "Cantos: SC Braga +2,5"]


def test_betclic_leaves_out_first_half_bands_and_odd_even(betclic_books):
    assert {b.market for b in betclic_books} == {"corners_total", "corners_home", "corners_away", "corners_1x2",
                                                  "corners_handicap"}
    assert all(len(b.selections) in (2, 3) for b in betclic_books)


def test_betclic_without_stats_category_gives_nothing():
    payload = grpcweb.decode_response((FIXTURES / "betclic_grpc_top_only.bin").read_bytes())
    assert payload["match"]["subCategories"][0].get("id") is None
    assert BetclicCorners().parse(payload) == []


def test_betclic_other_team_names_give_only_the_total():
    payload = json.loads((FIXTURES / "betclic_grpc_corners.json").read_text())
    books = BetclicCorners("Benfica", "Braga").parse(payload)
    assert {b.market for b in books} == {"corners_total"}


@pytest.mark.parametrize("payload", [None, {}, {"match": None}, {"match": {"contestants": []}}, [1, 2],
                                     {"match": {"contestants": [{"name": "A"}, {"name": "B"}],
                                                "subCategories": [None, {"markets": [None, {"name": 3}]}]}}])
def test_betclic_malformed_payload_gives_nothing(payload):
    assert BetclicCorners().parse(payload) == []


def _cell(name, odds, status=1):
    return {"selectionOneof": {"oneofKind": "selection", "selection": {"name": name, "odds": odds, "status": status}}}


def test_betclic_pairs_misaligned_grid_rows_by_line():
    """Grelha real (Estoril – Santa Clara): a coluna "Abaixo" começa uma linha abaixo e a última "Acima" falta."""
    overs = [("Acima de 3,5", 1.25), ("Acima de 4,5", 1.67), ("Acima de 5,5", 2.2), ("Acima de 6,5", 3.2)]
    unders = [("Abaixo de 2,5", 4.25), ("Abaixo de 3,5", 2.55), ("Abaixo de 4,5", 1.72), ("Abaixo de 5,5", 1.35),
              ("Abaixo de 6,5", 1.15)]
    rows = [{"selections": [_cell(*o), _cell(*u)]} for o, u in zip(overs, unders, strict=False)]
    rows.append({"selections": [{"selectionOneof": {"oneofKind": None}}, _cell(*unders[-1])]})
    hcp = [{"selections": [_cell("Estoril Praia (-1,5)", 2.1), _cell("Santa Clara (+1.5)", 1.6, status=2)]},
           {"selections": [_cell("Estoril Praia (-0,5)", 1.6), _cell("Santa Clara (+0.5)", 2.1)]}]
    payload = {"match": {"contestants": [{"name": "Estoril Praia"}, {"name": "Santa Clara"}], "subCategories": [
        {"markets": [{"name": "Total de Cantos - Estoril Praia", "selectionMatrix": rows},
                     {"name": "Total de Cantos - Handicap", "selectionMatrix": hcp}]}]}}
    books = BetclicCorners().parse(payload)
    home = books_by(books, "corners_home")
    assert set(home) == {"O3.5 U3.5", "O4.5 U4.5", "O5.5 U5.5", "O6.5 U6.5"}
    assert [s.odds for s in home["O4.5 U4.5"].selections] == [1.67, 1.72]
    assert set(books_by(books, "corners_handicap")) == {"-0.5|1 -0.5|2"}  # a linha -1,5 tem um lado suspenso


def test_overround_and_main_line(betclic_books):
    even = MarketBook("corners_total", (Selection("corners_total", "O9.5", "", 2.0),
                                        Selection("corners_total", "U9.5", "", 2.0)))
    assert overround(even) == pytest.approx(0.0)
    assert overround(main_line(betclic_books, "corners_total")) == pytest.approx(1 / 1.7 + 1 / 1.69 - 1)
    assert main_line(betclic_books, "corners_total").selections[0].key == "O9.5"
    assert main_line(betclic_books, "corners_1x2").market == "corners_1x2"
    assert main_line(betclic_books, "corners_home").selections[0].key == "O5.5"
    assert main_line([], "corners_total") is None


# ---------- pedido por jogo (educado) ----------

class FakeStream:
    def __init__(self, status=200, body=CORNERS_BIN, chunk=300, error=None):
        self.status_code, self.body, self.chunk, self.error = status, body, chunk, error
        self.headers = {"grpc-status": "0"}
        self.read, self.closed = 0, False

    def iter_content(self, chunk_size=None):
        for start in range(0, len(self.body), self.chunk):
            if self.error:
                raise self.error
            self.read = start + self.chunk
            yield self.body[start:start + self.chunk]

    def close(self):
        self.closed = True


class FakeSession:
    def __init__(self, *responses, error=None):
        self.responses, self.error, self.posts = list(responses), error, []

    def post(self, url, data=None, headers=None, timeout=None, stream=False):
        self.posts.append((url, data, headers, stream))
        if self.error:
            raise self.error
        return self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]


class Clock:
    """Relógio falso: avança só quando se dorme (e um pouco em cada leitura)."""

    def __init__(self):
        self.now, self.sleeps = 100.0, []

    def __call__(self):
        self.now += 0.1
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def betclic_event(match_id="1301520676040704", home="SL Benfica", away="SC Braga", bookmaker="Betclic"):
    return OddsEvent(bookmaker, datetime(2026, 12, 14, 20, 15, tzinfo=UTC), home, away, {"1": 1.5, "X": 4, "2": 6},
                     f"https://www.betclic.pt/futebol-s1/sl-benfica-sc-braga-m{match_id}")


def test_corner_markets_asks_once_per_game_and_waits_between_calls():
    clock, sent = Clock(), []

    class TimedSession(FakeSession):
        def post(self, *args, **kwargs):
            sent.append(clock.now)
            return super().post(*args, **kwargs)

    session = TimedSession(FakeStream(), FakeStream(), FakeStream())
    betclic = Betclic(session, sleep=clock.sleep, clock=clock)
    first = betclic.corner_markets(betclic_event())
    assert {b.market for b in first} >= {"corners_total", "corners_1x2"}
    assert betclic.corner_markets(betclic_event()) is first  # o mesmo jogo: sem novo pedido
    betclic.corner_markets(betclic_event("2"))
    betclic.corner_markets(betclic_event("3"))
    assert len(session.posts) == 3 and len(clock.sleeps) == 2
    assert all(later - earlier >= 2.5 for earlier, later in pairwise(sent))  # 2,5 s entre pedidos
    url, data, headers, stream = session.posts[0]
    assert url == grpcweb.URL and data == grpcweb.encode_get_match_request(1301520676040704) and stream
    assert headers["X-Grpc-Web"] == "1" and "Cookie" not in headers


def test_corner_markets_closes_the_stream_after_the_first_data_frame():
    endless = FakeStream(body=CORNERS_BIN + b"\x00\x00\x00\x10\x00" + b"x" * 5000)  # notificações a seguir
    betclic = Betclic(FakeSession(endless), sleep=lambda s: None)
    assert betclic.corner_markets(betclic_event())
    assert endless.closed and endless.read < len(endless.body)


@pytest.mark.parametrize("response", [FakeStream(body=CORNERS_BIN[:-40]), FakeStream(body=b"\x00\x00\x00\x00"),
                                      FakeStream(status=500), FakeStream(error=requests.ConnectionError("cut"))])
def test_corner_markets_never_raises(response, caplog):
    caplog.set_level(logging.WARNING)
    assert Betclic(FakeSession(response), sleep=lambda s: None).corner_markets(betclic_event()) == []
    assert Betclic(FakeSession(error=requests.Timeout()), sleep=lambda s: None).corner_markets(betclic_event()) == []


def test_a_refusal_stops_the_corner_requests_for_the_run():
    session = FakeSession(FakeStream(status=403))
    betclic = Betclic(session, sleep=lambda s: None)
    assert betclic.corner_markets(betclic_event("1")) == [] and betclic.corner_markets(betclic_event("2")) == []
    assert len(session.posts) == 1


def test_only_betclic_games_with_a_match_number_are_asked():
    session = FakeSession(FakeStream())
    betclic = Betclic(session, sleep=lambda s: None)
    no_id = OddsEvent("Betclic", datetime(2026, 12, 14, tzinfo=UTC), "A", "B", {}, "https://www.betclic.pt/x")
    assert betclic.corner_markets(no_id) == [] and betclic.corner_markets(betclic_event(bookmaker="Betano")) == []
    assert session.posts == []
    assert Betano(None, {}).corner_markets(betclic_event()) == []


def test_fallback_asks_the_source_of_the_game():
    session = FakeSession(FakeStream())
    chain = FallbackBookmaker([Betclic(session, sleep=lambda s: None), TheOddsApi(None, "k", {})])
    assert chain.corner_markets(betclic_event())
    assert chain.corner_markets(betclic_event(bookmaker="Betclic FR")) == []  # The Odds API: sem cantos


def test_corner_markets_gives_up_on_a_stream_that_never_completes():
    class Clock:
        def __init__(self):
            self.now = 0.0

        def __call__(self):
            self.now += 3.0  # cada leitura do relógio passa 3 s
            return self.now

    slow = FakeStream(body=b"\x00\x00\x00\x10\x00" + b"x" * 3000, chunk=10)  # trama de dados que nunca acaba
    assert Betclic(FakeSession(slow), sleep=lambda s: None, clock=Clock()).corner_markets(betclic_event()) == []
    assert slow.closed and slow.read < 200
