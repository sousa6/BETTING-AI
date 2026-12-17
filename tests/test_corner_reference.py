"""Testes do preço de cantos da Pinnacle (corner_reference.py) e do identificador do jogo na The Odds API
(SharpLine.event_id). A fixture segue o formato documentado das odds de um jogo na The Odds API. Sem rede."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
import requests
from test_decisions import NOW
from test_sharp import FakeResponse, FakeSession, odds_api_event

from betai.corner_reference import PinnacleCorners
from betai.fair import devig_power
from betai.sharp import PinnacleOdds

FIXTURES = Path(__file__).parent / "fixtures"
EVENT = json.loads((FIXTURES / "pinnacle_corners_event.json").read_text())
EVENT_ID = EVENT["id"]


# ---------- identificador do jogo ----------

def test_sharp_lines_carry_the_odds_api_event_id_also_from_the_cache(tmp_path):
    with_id = {**odds_api_event(), "id": "abc123"}
    lines = PinnacleOdds(None, "k").parse([with_id, odds_api_event("C", "D")])
    assert [line.event_id for line in lines] == ["abc123", None]
    session = FakeSession(FakeResponse(200, [with_id]))
    PinnacleOdds(session, "k", tmp_path / "cache.json").fetch("soccer_epl", NOW)
    cached = PinnacleOdds(session, "k", tmp_path / "cache.json").fetch("soccer_epl", NOW + timedelta(minutes=10))
    assert cached[0].event_id == "abc123" and len(session.calls) == 1


# ---------- leitura ----------

def test_parse_devigs_every_complete_half_line_of_the_three_markets():
    fair = PinnacleCorners(None, "k").parse(EVENT)
    totals = {k for m, k in fair if m == "corners_total"}
    assert totals == {f"{s}{line}" for s in "OU" for line in (8.5, 9.5, 10.5, 11.5)}  # sem 10,0 nem o 12,5 coxo
    assert fair[("corners_total", "O9.5")] == pytest.approx(devig_power({"O": 1.71, "U": 2.15})["O"])
    assert fair[("corners_total", "O9.5")] + fair[("corners_total", "U9.5")] == pytest.approx(1.0)
    assert {k for m, k in fair if m == "corners_home"} == {"O5.5", "U5.5"}
    assert {k for m, k in fair if m == "corners_away"} == {"O3.5", "U3.5", "O4.5", "U4.5"}
    assert fair[("corners_away", "O3.5")] == pytest.approx(devig_power({"O": 1.85, "U": 1.95})["O"])
    handicaps = {k for m, k in fair if m == "corners_handicap"}
    assert handicaps == {"-1.5|1", "-1.5|2", "-2.5|1", "-2.5|2"}  # a linha inteira (-2,0) fica de fora
    assert fair[("corners_handicap", "-1.5|1")] == pytest.approx(devig_power({"1": 1.66, "2": 2.25})["1"])


def test_parse_ignores_other_bookmakers_and_broken_payloads():
    only_betclic = {**EVENT, "bookmakers": EVENT["bookmakers"][:1]}
    assert PinnacleCorners(None, "k").parse(only_betclic) == {}
    for broken in (None, [], {}, {"bookmakers": [None, {"key": "pinnacle", "markets": [None, {"key": "x"}]}]},
                   {"home_team": "A", "bookmakers": [{"key": "pinnacle", "markets": [
                       {"key": "alternate_totals_corners", "outcomes": [{"name": "Over", "price": "x", "point": 9.5},
                                                                        {"name": "Under", "price": 1.9}]}]}]}):
        assert PinnacleCorners(None, "k").parse(broken) == {}


def test_priced_markets_map_to_our_corner_markets():
    assert PinnacleCorners.priced(["alternate_totals_corners"]) == {"corners_total"}
    assert PinnacleCorners.priced(["alternate_team_totals_corners", "alternate_spreads_corners", "btts"]) == {
        "corners_home", "corners_away", "corners_handicap"}


# ---------- pedido, cache e créditos ----------

def test_fetch_asks_the_event_endpoint_for_pinnacle_only_and_tracks_credits(tmp_path):
    session = FakeSession(FakeResponse(200, EVENT, remaining="287"))
    source = PinnacleCorners(session, "k", tmp_path / "odds_cache.json")
    fair = source.fetch("soccer_portugal_primeira_liga", EVENT_ID, ["alternate_totals_corners"], NOW)
    assert fair[("corners_total", "O9.5")] > 0.5 and source.remaining == 287
    url, params = session.calls[0]
    assert url.endswith(f"/sports/soccer_portugal_primeira_liga/events/{EVENT_ID}/odds")
    assert params == {"apiKey": "k", "regions": "eu", "markets": "alternate_totals_corners",
                      "oddsFormat": "decimal", "bookmakers": "pinnacle"}


def test_fetch_answers_are_cached_for_fifteen_minutes_per_event_and_markets(tmp_path):
    cache = tmp_path / "odds_cache.json"
    session = FakeSession(FakeResponse(200, EVENT, remaining="300"))
    PinnacleCorners(session, "k", cache).fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW)
    again = PinnacleCorners(session, "k", cache)
    assert again.fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW + timedelta(minutes=14))
    assert len(session.calls) == 1 and again.remaining is None  # da cache: não gastou
    again.fetch("s", EVENT_ID, ["alternate_totals_corners", "alternate_spreads_corners"], NOW)  # outros mercados
    again.fetch("s", "other", ["alternate_totals_corners"], NOW)  # outro jogo
    again.fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW + timedelta(minutes=16))  # já velha
    assert len(session.calls) == 4


def test_the_cache_file_is_shared_with_the_league_odds_and_old_entries_are_dropped(tmp_path):
    cache = tmp_path / "odds_cache.json"
    league = FakeSession(FakeResponse(200, [odds_api_event()]))
    PinnacleOdds(league, "k", cache).fetch("soccer_epl", NOW)
    corners = FakeSession(FakeResponse(200, EVENT))
    PinnacleCorners(corners, "k", cache).fetch("soccer_epl", EVENT_ID, ["alternate_totals_corners"], NOW)
    assert PinnacleOdds(league, "k", cache).fetch("soccer_epl", NOW + timedelta(minutes=10))
    assert len(league.calls) == 1  # a entrada da liga sobreviveu à escrita dos cantos
    PinnacleCorners(corners, "k", cache).fetch("soccer_epl", "later", ["alternate_totals_corners"],
                                               NOW + timedelta(days=3))
    assert set(json.loads(cache.read_text())) == {"corners|soccer_epl|later|alternate_totals_corners"}


@pytest.mark.parametrize("session", [
    FakeSession(FakeResponse(401, {})), FakeSession(FakeResponse(404, {"message": "Event not found"})),
    FakeSession(FakeResponse(200, ["not", "an", "event"])),
])
def test_fetch_never_raises(session):
    assert PinnacleCorners(session, "k").fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW) == {}


def test_fetch_survives_network_errors_and_answers_without_json():
    class Failing:
        def get(self, url, params=None, timeout=None):
            raise requests.ConnectionError("down")

    class NotJson(FakeResponse):
        def json(self):
            raise ValueError("not json")

    assert PinnacleCorners(Failing(), "k").fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW) == {}
    source = PinnacleCorners(FakeSession(NotJson(200, None, remaining="12")), "k")
    assert source.fetch("s", EVENT_ID, ["alternate_totals_corners"], NOW) == {} and source.remaining == 12


def test_nothing_is_asked_without_an_event_id_or_a_known_market():
    session = FakeSession(FakeResponse(200, EVENT))
    source = PinnacleCorners(session, "k")
    assert source.fetch("s", "", ["alternate_totals_corners"], NOW) == {}
    assert source.fetch("s", EVENT_ID, ["btts", "h2h"], NOW) == {}
    assert session.calls == []
