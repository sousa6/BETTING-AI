"""Testes dos mercados além do 1X2: leitura na Betano e na Betclic, probabilidade, valor e liquidação. Sem rede."""

from __future__ import annotations

from pathlib import Path

import pytest
from test_decisions import event, probs
from test_sharp import named

from betai.betano_page import BetanoMatchPage
from betai.bookmakers import Betano
from betai.config import StakeSettings
from betai.markets import BetclicMatchPage, MarketBook, Selection, probability, settle
from betai.sharp import ImpliedGoals, SharpLine
from betai.value import ValueFinder, fair_book

FIXTURES = Path(__file__).parent / "fixtures"
BETANO = (FIXTURES / "betano_match.html").read_text(encoding="utf-8")
LINE = SharpLine(event().kickoff, "A", "B", {"1": 0.50, "X": 0.27, "2": 0.23}, {2.5: {"O": 0.52, "U": 0.48}})


def odds(books):
    return {(b.market, s.key): s.odds for b in books for s in b.selections}


def test_betano_match_page_gives_all_the_followed_markets():
    found = odds(BetanoMatchPage("Nápoles", "Fiorentina").parse(BETANO))
    assert {m for m, _ in found} == {"totals", "home_totals", "away_totals", "ht_totals", "dc", "btts", "ht",
                                     "result_totals", "btts_totals", "handicap"}
    assert found[("totals", "O2.5")] == 1.52 and found[("totals", "U2.5")] == 2.07
    assert found[("home_totals", "O1.5")] == 1.55 and found[("away_totals", "U0.5")] == 2.5
    assert found[("ht_totals", "U1.5")] == 1.5 and found[("ht", "X")] == 2.32
    assert (found[("dc", "1X")], found[("dc", "12")], found[("dc", "X2")]) == (1.21, 1.18, 2.05)
    assert found[("result_totals", "1&O2.5")] == 2.32 and found[("btts_totals", "Y&O2.5")] == 1.87
    assert found[("handicap", "-1|1")] == 2.6 and found[("handicap", "-1|2")] == 2.05


def test_betano_page_with_another_format_or_other_names_gives_nothing_wrong():
    assert BetanoMatchPage("A", "B").parse("<html></html>") == []
    assert not {"dc", "ht", "result_totals", "handicap"} & {m for m, _ in odds(BetanoMatchPage("A", "B").parse(BETANO))}


def test_betano_reads_the_match_page_only_for_its_own_games():
    class Session:
        urls = []

        def get(self, url, timeout=None):
            self.urls.append(url)
            return type("R", (), {"text": BETANO, "raise_for_status": lambda s: None})()

    house = Betano(Session(), {})
    assert house.markets(named("Betclic", "Nápoles", "Fiorentina", (1.7, 4, 4))) == [] and Session.urls == []
    assert house.markets(named("Betano", "Nápoles", "Fiorentina", (1.7, 4, 4))) and len(Session.urls) == 1


def test_betclic_match_page_gives_double_chance_and_team_goals():
    page = BetclicMatchPage("Arsenal", "Bournemouth")
    found = odds(page.parse((FIXTURES / "betclic_match.html").read_text()))
    assert {("dc", "1X"), ("dc", "12"), ("dc", "X2")} <= set(found)


@pytest.mark.parametrize(("market", "key", "full", "half", "won"), [
    ("dc", "1X", (1, 1), None, True), ("dc", "12", (1, 1), None, False), ("dc", "X2", (0, 1), None, True),
    ("home_totals", "O1.5", (2, 3), None, True), ("away_totals", "U1.5", (2, 3), None, False),
    ("ht_totals", "O0.5", (3, 0), (0, 0), False), ("ht_totals", "O0.5", (3, 0), None, None),
    ("result_totals", "1&O2.5", (2, 1), None, True), ("result_totals", "1&O2.5", (1, 0), None, False),
    ("result_totals", "X&U2.5", (1, 1), None, True), ("btts_totals", "Y&O2.5", (3, 0), None, False),
    ("btts_totals", "N&U2.5", (2, 0), None, True)])
def test_new_markets_settle(market, key, full, half, won):
    assert settle(market, key, full, half) is won


def test_every_line_covers_all_the_results_once_and_double_chance_twice():
    matrix = ImpliedGoals(ImpliedGoals.RHO, (0.45, 0.45)).matrix(1.5, 1.1)
    for book in BetanoMatchPage("Nápoles", "Fiorentina").parse(BETANO):
        total = sum(probability(book.market, s.key, matrix) for s in book.selections)
        assert total == pytest.approx(2 if book.market == "dc" else 1), book.market
        assert sum(fair_book(book).values()) == pytest.approx(total)


def test_double_chance_is_a_direct_pinnacle_price_and_combos_need_more_value():
    reference = ImpliedGoals(ImpliedGoals.RHO, (0.45, 0.45)).probabilities(LINE)
    assert reference.probability("dc", "X2") == pytest.approx(0.50)
    finder = ValueFinder(StakeSettings())

    def best(market, key, other, price):
        book = MarketBook(market, (Selection(market, key, "x", price), Selection(market, other, "y", 1.01)))
        return finder.best_bet("L", "P1", event(odds=(1.5, 3, 3)), "A", "B", probs(0.5, 0.27, 0.23), books=[book],
                               reference=reference)

    assert best("dc", "X2", "12", 2.06).required_edge == 0.02
    for market, key, other, required in (("home_totals", "O1.5", "U1.5", 0.05),
                                         ("result_totals", "1&O2.5", "1&U2.5", 0.08)):
        fair = 1 / reference.probability(market, key)
        assert best(market, key, other, fair * (1 + required - 0.01)) is None
        assert best(market, key, other, fair * (1 + required + 0.01)).required_edge == required
