"""Testes dos mercados: regras, probabilidades pela matriz, página do jogo na Betclic, valor e liquidação."""

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from test_decisions import event

from betai.config import StakeSettings
from betai.markets import BetclicMatchPage, MarketBook, Selection, handicap_label, probability, settle, wins
from betai.model import FittedModel, PoissonModel, score_matrix
from betai.results import MatchResult, parse_results
from betai.tracker import PickHistory
from betai.value import ValueFinder

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.mark.parametrize(("market", "key", "score", "expected"), [
    ("1x2", "1", (2, 1), True), ("1x2", "X", (1, 1), True), ("1x2", "2", (2, 1), False),
    ("handicap", "-1|1", (2, 0), True), ("handicap", "-1|1", (1, 0), False), ("handicap", "-1|X", (1, 0), True),
    ("handicap", "-1|2", (1, 1), True), ("handicap", "+1|1", (0, 0), True), ("handicap", "+1|X", (0, 1), True),
    ("handicap", "+2|2", (0, 3), True), ("handicap", "+2|2", (0, 2), False),
    ("totals", "O2.5", (2, 1), True), ("totals", "O2.5", (1, 1), False), ("totals", "U1.5", (1, 0), True),
    ("btts", "Y", (1, 1), True), ("btts", "Y", (2, 0), False), ("btts", "N", (0, 0), True),
])
def test_rules_for_every_market(market, key, score, expected):
    assert wins(market, key, *score) is expected


def test_unknown_market_is_an_error():
    with pytest.raises(ValueError):
        wins("corners", "O9.5", 1, 0)


def test_each_book_of_the_model_sums_to_one():
    matrix = score_matrix(1.6, 1.1, -0.08, 10)
    for keys, market in ((("-1|1", "-1|X", "-1|2"), "handicap"), (("+2|1", "+2|X", "+2|2"), "handicap"),
                         (("O2.5", "U2.5"), "totals"), (("Y", "N"), "btts"), (("1", "X", "2"), "1x2")):
        assert sum(probability(market, k, matrix) for k in keys) == pytest.approx(1.0)


def test_half_time_settlement_needs_the_half_time_score():
    assert settle("ht", "X", (2, 1), (0, 0)) is True
    assert settle("ht", "X", (2, 1), None) is None
    assert settle("totals", "O2.5", (2, 1), None) is True


def test_handicap_labels_in_plain_words():
    assert handicap_label("Porto", "Braga", -1, "1") == "Porto vence por 2 ou mais (handicap Porto -1)"
    assert handicap_label("Porto", "Braga", -1, "X") == "Porto vence por exatamente 1 (handicap Porto -1)"
    assert handicap_label("Porto", "Braga", -1, "2") == "Braga não perde (handicap Porto -1)"
    assert handicap_label("Porto", "Braga", 1, "1") == "Porto não perde (handicap Porto +1)"
    assert handicap_label("Porto", "Braga", 2, "2") == "Braga vence por 3 ou mais (handicap Porto +2)"


def test_betclic_match_page_gives_handicap_half_time_goals_and_btts():
    books = BetclicMatchPage("Arsenal", "Bournemouth").parse((FIXTURES / "betclic_match.html").read_text())
    by_market: dict[str, list[MarketBook]] = {}
    for book in books:
        by_market.setdefault(book.market, []).append(book)
    assert {m: len(b) for m, b in by_market.items()} == {"totals": 5, "btts": 1, "handicap": 5, "ht": 1, "dc": 1}
    hcp = {s.key: s.odds for s in by_market["handicap"][2].selections}
    assert hcp == {"-1|1": 2.32, "-1|X": 3.53, "-1|2": 2.13}
    assert [(s.key, s.odds) for s in by_market["ht"][0].selections] == [("1", 1.9), ("X", 2.27), ("2", 4.45)]
    assert [s.label for s in by_market["totals"][2].selections] == ["Mais de 2,5 golos", "Menos de 2,5 golos"]
    assert BetclicMatchPage("Arsenal", "Bournemouth").parse("<html>sem estado</html>") == []
    assert all(b.market != "ht" for b in BetclicMatchPage("Outro", "Nome").parse(
        (FIXTURES / "betclic_match.html").read_text()))  # nomes que não batem: o intervalo não é lido


def test_best_bet_searches_every_market_and_keeps_its_label():
    model = FittedModel({"A": 1.6, "B": 0.9}, {"A": 0.8, "B": 1.3}, base=1.3, home_advantage=1.2, rho=-0.05)
    prediction = model.predict("A", "B")
    over = probability("totals", "O2.5", prediction.full_time)
    fair_odds = 1 / over
    books = [MarketBook("totals", (Selection("totals", "O2.5", "Mais de 2,5 golos", round(fair_odds * 1.25, 2)),
                                   Selection("totals", "U2.5", "Menos de 2,5 golos", 4.0)))]
    finder = ValueFinder(StakeSettings(max_disagreement=0.5))
    ev = event("A", "B", (1 / prediction.home * 0.95, 1 / prediction.draw * 0.95, 1 / prediction.away * 0.95))
    bet = finder.best_bet("Liga", "X1", ev, "A", "B", prediction, books=books)
    assert bet.market == "totals" and bet.selection == "O2.5" and bet.selection_label == "Mais de 2,5 golos"
    assert finder.best_bet("Liga", "X1", ev, "A", "B", prediction) is None  # só o 1X2, sem valor


def test_half_time_share_comes_from_the_data():
    games = [MatchResult("X1", date(2026, 9, d), "A", "B", 2, 2, home_ht=1, away_ht=0) for d in range(1, 5)]
    fitted = PoissonModel().fit(games, date(2026, 10, 1))
    assert fitted.half_time_share == pytest.approx((0.5, 0.0))
    assert PoissonModel().fit([MatchResult("X1", date(2026, 9, 1), "A", "B", 1, 0)], date(2026, 10, 1)) \
        .half_time_share == (0.45, 0.45)


def test_results_csv_has_the_half_time_score():
    results = parse_results((FIXTURES / "P1_head.csv").read_text(encoding="utf-8"), "P1")
    assert all(r.home_ht is not None and r.home_ht <= r.home_goals for r in results)


class FakeScores:
    def __init__(self, score, half):
        self.score, self.half, self.half_calls = score, half, 0

    def find(self, league, kickoff, homes, aways):
        return self.score

    def half_time(self, league, score):
        self.half_calls += 1
        return self.half


def pick(market, selection):
    return {"date": "2026-12-12", "league": "E0", "home": "A", "away": "B", "match": "A - B", "market": market,
            "selection": selection, "odds": 2.0, "stake": 0.01, "kickoff": "2026-12-12T15:00:00+00:00",
            "status": "pending", "profit": 0.0}


def test_live_settlement_asks_the_half_time_only_for_half_time_bets():
    from betai.scores import FinalScore
    score = FinalScore(datetime(2026, 12, 12, 15, tzinfo=UTC), "A", "B", 2, 1, True, "99")
    now = datetime(2026, 12, 12, 18, tzinfo=UTC)
    picks = [pick("totals", "O2.5"), pick("ht", "X"), pick("ht", "1")]
    scores = FakeScores(score, (0, 0))
    assert PickHistory(picks).settle_live(scores, {"E0": "eng.1"}, now) == 3
    assert [p["status"] for p in picks] == ["won", "won", "lost"] and scores.half_calls == 2
    assert picks[1]["half_time"] == "0-0"
    waiting = [pick("ht", "X")]
    assert PickHistory(waiting).settle_live(FakeScores(score, None), {"E0": "eng.1"}, now) == 0
    assert waiting[0]["status"] == "pending"  # sem o intervalo, fica para a próxima


def test_football_data_settlement_uses_the_half_time_columns():
    picks = [pick("ht", "1"), {**pick("1x2", "1"), "market": None}]
    picks[1].pop("market")  # apostas antigas, sem mercado = resultado final
    result = MatchResult("E0", date(2026, 12, 12), "A", "B", 1, 1, home_ht=1, away_ht=0)
    assert PickHistory(picks).settle([result]) == 2
    assert [p["status"] for p in picks] == ["won", "lost"]


def test_match_page_with_other_games_picks_the_right_match():
    import json
    import re
    html = (FIXTURES / "betclic_match.html").read_text()
    state = json.loads(re.search(r'json">(.*?)</script>', html, re.S).group(1))
    match = state["grpc:1"]["response"]["payload"]["match"]
    others = [{"matchId": "1", "subCategories": []}, {"matchId": "2", "subCategories": match["subCategories"]}]
    state["grpc:0"] = {"response": {"payload": {"matches": others}}}
    page = f'<script id="ng-state" type="application/json">{json.dumps(state)}</script>'
    assert len(BetclicMatchPage("Arsenal", "Bournemouth", str(match["matchId"])).parse(page)) == 13
    assert BetclicMatchPage("Arsenal", "Bournemouth", "999").parse(page) == []
