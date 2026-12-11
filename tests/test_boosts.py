"""Testes das odds aumentadas (boosts) da Betclic e da Betano."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest
import requests
from test_decisions import NOW
from test_sharp import Book, multi_analysis, named

from betai.boosts import BetanoBoosts, BetclicBoosts, Boost, apply_boosts
from betai.report import plain
from betai.sharp import SharpLine

KICKOFF = NOW + timedelta(hours=10)


def betclic_item(selection="SL Benfica", market="Resultado (Tempo Regulamentar)", odds=2.10, previous=1.62,
                 live=False, match_id="1301520676040704") -> dict:
    """Um elemento "boostedOdds" no formato do estado da Betclic."""
    return {"matchId": match_id, "matchName": "SL Benfica - SC Braga",
            "matchDateUtc": KICKOFF.strftime("%Y-%m-%dT%H:%M:%S.0000000Z"), "title": "Super Boost",
            "marketName": market, "selectionName": selection, "isOutright": False, "isLive": live, "odds": odds,
            "previousOdds": previous, "maxStake": 25.0, "isSingleOnly": True,
            "contestants": [{"name": "SL Benfica"}, {"name": "SC Braga"}]}


def betclic_page(*lists) -> str:
    """Página inicial da Betclic com listas "boostedOdds" em vários pontos do estado."""
    state = {"grpc:abc": {"payload": {"boostedOdds": list(lists[0]) if lists else []}},
             "grpc:def": {"payload": {"match": {"boostedOdds": list(lists[1]) if len(lists) > 1 else []}}}}
    return f'<html><script id="ng-state" type="application/json">{json.dumps(state)}</script></html>'


def betano_banner(sport="FOOT", mega=False, enhanced=True, market="Resultado Final", price=2.4, original=1.95,
                  name="Sporting CP") -> dict:
    """Um banner "betsofday" no formato do estado da Betano."""
    return {"eventId": "96752570", "sportId": sport, "isLiveNow": False,
            "participants": [{"name": "SPORTING CP"}, {"name": "FC PORTO"}],
            "market": {"name": f" {market}", "selections": [{"fullName": name, "price": price,
                                                                "originalPrice": original}]},
            "startTime": int(KICKOFF.timestamp() * 1000),
            "marketAttributes": {"isEnhancedOdds": enhanced, "isSuperEnhancedOdds": False, "isMegaOdds": mega}}


def betano_page(*banners) -> str:
    state = {"structureComponents": {"betsofday": {"banners": list(banners)}}}
    return f'<html><script>window["initial_state"] = {json.dumps(state)}</script></html>'


class PageSession:
    def __init__(self, text=None, error=None):
        self.text, self.error, self.calls = text, error, 0

    def get(self, url, timeout=None):
        self.calls += 1
        if self.error:
            raise self.error
        page = self.text

        class Response:
            text = page

            @staticmethod
            def raise_for_status():
                return None
        return Response()


def test_betclic_boosts_keep_only_pre_match_result_boosts_without_repeats():
    page = betclic_page([betclic_item(), betclic_item("Empate", odds=4.5, previous=3.9),
                         betclic_item("Mais de 2,5 golos", market="Total de golos"), betclic_item(live=True)],
                        [betclic_item()])  # a mesma odd noutra lista da página
    boosts = BetclicBoosts(None).parse(page)
    assert sorted((b.selection, b.odds, b.previous_odds) for b in boosts) == [("1", 2.1, 1.62), ("X", 4.5, 3.9)]
    first = next(b for b in boosts if b.selection == "1")
    assert first.max_stake == 25.0 and first.kickoff == KICKOFF.replace(microsecond=0) and first.home == "SL Benfica"


def test_betclic_without_boosts_or_state_gives_none_and_a_failed_page_never_raises():
    assert BetclicBoosts(None).parse(betclic_page()) == []
    with pytest.raises(ValueError):
        BetclicBoosts(None).parse("<html></html>")
    session = PageSession(error=requests.ConnectionError("recusado"))
    source = BetclicBoosts(session)
    assert source.fetch() == [] and source.fetch() == [] and session.calls == 1  # lê uma vez por corrida


def test_betano_boosts_skip_welcome_mega_odds_other_sports_and_plain_prices():
    page = betano_page(betano_banner(), betano_banner(mega=True, enhanced=False, price=20, original=1.17),
                       betano_banner(sport="BASK"), betano_banner(enhanced=False, original=0),
                       betano_banner(market="Total de Golos"))
    boosts = BetanoBoosts(PageSession(page)).fetch()
    assert [(b.bookmaker, b.selection, b.odds, b.previous_odds, b.event_id) for b in boosts] == \
        [("Betano", "1", 2.4, 1.95, "96752570")]


def test_a_boost_becomes_a_copy_of_the_same_bookmaker_game_with_the_higher_price():
    betclic = named("Betclic", "SL Benfica", "SC Braga", (1.62, 4.0, 5.5))
    betano = named("Betano", "Benfica", "Braga", (1.65, 4.0, 5.3))
    by_names = Boost("Betclic", "999", "SL Benfica", "SC Braga", betclic.kickoff, "1", 2.10, 1.62, 25.0)
    copies = apply_boosts([betclic, betano], [by_names])
    assert len(copies) == 1 and copies[0].bookmaker == "Betclic"
    assert copies[0].odds == {"1": 2.10, "X": 4.0, "2": 5.5} and copies[0].boosted == {"1": 1.62}
    by_id = Boost("Betano", "96752570", "OUTRO NOME", "X", betano.kickoff, "2", 6.0, 5.3)
    with_id = named("Betano", "Benfica", "Braga", (1.65, 4.0, 5.3))
    with_id = type(with_id)(**{**with_id.__dict__, "url": "https://www.betano.pt/odds/benfica-braga/96752570/"})
    assert apply_boosts([with_id], [by_id])[0].odds["2"] == 6.0
    elsewhere = Boost("Betclic", "1", "Sporting CP", "FC Porto", betclic.kickoff, "1", 3.0, 2.5)
    assert apply_boosts([betclic], [elsewhere]) == []


class FakeBoosts:
    def __init__(self, boosts):
        self.boosts = boosts

    def fetch(self):
        return self.boosts


def test_a_boost_that_beats_pinnacle_is_suggested_and_shown_as_a_boost(tmp_path):
    line = SharpLine(KICKOFF, "Porto", "Tondela", {"1": 0.55, "X": 0.25, "2": 0.20})
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (1.70, 3.5, 4.4))]}),
             Book("Betano", {32: [named("Betano", "Porto", "Tondela", (1.75, 3.6, 4.5))]})]
    daily, notifier, store = multi_analysis(tmp_path, books, {"soccer_portugal_primeira_liga": [line]})
    daily.boosts = [FakeBoosts([Boost("Betclic", "", "FC Porto", "CD Tondela", KICKOFF, "1", 2.05, 1.70, 10.0)])]
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    assert "odd 2,05" in text and "Boost da Betclic (odd normal 1,70) · aposta máxima 10,00 €" in text
    pick = store.picks[0]
    assert pick["odds"] == 2.05 and pick["boosted_from"] == 1.70
    assert pick["edge"] == pytest.approx(0.55 * 2.05 - 1, abs=1e-4)


def test_a_boost_without_the_pinnacle_price_is_ignored_and_never_leaks_into_other_prices(tmp_path):
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (1.70, 3.5, 4.4))]}),
             Book("Betano", {32: [named("Betano", "Porto", "Tondela", (1.75, 3.6, 4.5))]})]
    boost = Boost("Betclic", "", "FC Porto", "CD Tondela", KICKOFF, "1", 3.50, 1.70)
    daily, notifier, store = multi_analysis(tmp_path, books, {})
    daily.boosts = [FakeBoosts([boost])]
    daily.run(NOW)
    assert all(p["odds"] != 3.50 for p in store.picks)
    line = SharpLine(KICKOFF, "Porto", "Tondela", {"1": 0.40, "X": 0.20, "2": 0.40})
    daily, notifier, store = multi_analysis(tmp_path / "b", books, {"soccer_portugal_primeira_liga": [line]})
    daily.boosts = [FakeBoosts([Boost("Betclic", "", "FC Porto", "CD Tondela", KICKOFF, "X", 3.6, 3.5)])]
    daily.run(NOW)
    away = [p for p in store.picks if p["selection"] == "2"]
    assert away and away[0]["bookmaker"] == "Betano" and away[0]["boosted_from"] is None
    assert "na Betclic 4,40" in plain("\n".join(notifier.sent[0]))  # a odd normal, não a cópia do boost
