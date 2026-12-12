"""Testes dos cantos nos dados e na liquidação: colunas HC/AC do football-data, regras de cada mercado de cantos e
liquidação das apostas (pelo football-data; o placar da ESPN não tem cantos). Sem rede."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from betai import markets
from betai.results import MatchResult, parse_results
from betai.scores import EspnScores, FinalScore
from betai.tracker import PickHistory

FIXTURES = Path(__file__).parent / "fixtures"


def test_results_csv_has_the_corners():
    results = parse_results((FIXTURES / "P1_head.csv").read_text(encoding="utf-8-sig"), "P1")
    assert results and all(r.corners is not None for r in results)
    first = next(r for r in results if (r.home, r.away) == ("Estoril", "Famalicao"))  # 1.ª linha
    assert (first.home_corners, first.away_corners) == (7, 6) and first.corners == (7, 6)


def test_missing_corner_columns_give_none():
    rows = parse_results("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HC,AC\nE0,13/12/2026,A,B,1,0,,\n"
                         "E0,13/12/2026,C,D,1,0,5,x\n", "E0")
    assert [(r.home_corners, r.away_corners, r.corners) for r in rows] == [(None, None, None), (5, None, None)]
    assert MatchResult("E0", date(2026, 12, 13), "A", "B", 1, 0).corners is None


@pytest.mark.parametrize(("market", "key", "corners", "expected"), [
    ("corners_total", "O9.5", (6, 4), True), ("corners_total", "O9.5", (5, 4), False),
    ("corners_total", "U9.5", (5, 4), True), ("corners_total", "U9.5", (6, 4), False),
    ("corners_home", "O5.5", (6, 9), True), ("corners_home", "U5.5", (6, 0), False),
    ("corners_away", "O3.5", (9, 3), False), ("corners_away", "U3.5", (9, 3), True),
    ("corners_1x2", "1", (7, 3), True), ("corners_1x2", "X", (4, 4), True), ("corners_1x2", "2", (4, 4), False),
    ("corners_1x2", "2", (3, 8), True),
    ("corners_handicap", "-2.5|1", (7, 4), True), ("corners_handicap", "-2.5|1", (6, 4), False),
    ("corners_handicap", "-2.5|2", (6, 4), True), ("corners_handicap", "+1.5|1", (3, 4), True),
    ("corners_handicap", "+1.5|2", (2, 4), True), ("corners_handicap", "+1.5|2", (3, 4), False),
])
def test_rules_for_every_corner_market(market, key, corners, expected):
    assert markets.wins(market, key, *corners) is expected
    assert markets.settle(market, key, (0, 0), None, corners) is expected  # os golos não contam


def test_every_corner_book_sums_to_one_under_any_corner_matrix():
    matrix = {(i, j): 1 / 400 for i in range(20) for j in range(20)}
    for market in ("corners_total", "corners_home", "corners_away"):
        assert sum(markets.probability(market, k, matrix) for k in ("O4.5", "U4.5")) == pytest.approx(1.0)
    assert sum(markets.probability("corners_1x2", k, matrix) for k in "1X2") == pytest.approx(1.0)
    assert sum(markets.probability("corners_handicap", k, matrix) for k in ("-1.5|1", "-1.5|2")) == pytest.approx(1)


def test_corner_markets_are_named_and_recognised():
    assert all(markets.is_corner(m) and markets.MARKET_NAMES[m] for m in markets.CORNER_MARKETS)
    assert markets.MARKET_NAMES["corners_total"] == "Cantos"
    assert not markets.is_corner("totals") and not markets.is_corner(None)


def test_corner_settlement_needs_the_corners_and_never_uses_the_goals():
    assert markets.settle("corners_total", "O9.5", (5, 5), None) is None
    assert markets.settle("totals", "O9.5", (5, 5), None, (0, 0)) is True  # os golos continuam a liquidar os golos


def pick(market, selection, league="E0"):
    return {"date": "2026-12-12", "league": league, "home": "A", "away": "B", "match": "A - B", "market": market,
            "selection": selection, "odds": 2.0, "stake": 0.01, "kickoff": "2026-12-12T15:00:00+00:00",
            "status": "pending", "profit": 0.0}


def test_football_data_settles_corner_picks_with_the_hc_ac_columns():
    picks = [pick("corners_total", "O9.5"), pick("corners_home", "U4.5"), pick("1x2", "1")]
    result = MatchResult("E0", date(2026, 12, 12), "A", "B", 2, 1, home_corners=7, away_corners=4)
    assert PickHistory(picks).settle([result]) == 3
    assert [p["status"] for p in picks] == ["won", "lost", "won"]
    assert picks[0]["corners"] == "7-4" and picks[0]["score"] == "2-1" and "corners" not in picks[2]
    assert picks[0]["profit"] == pytest.approx(0.01) and picks[1]["profit"] == pytest.approx(-0.01)


def test_corner_picks_wait_for_the_corners():
    picks = [pick("corners_1x2", "1")]
    result = MatchResult("E0", date(2026, 12, 12), "A", "B", 2, 1)  # o ficheiro ainda não tem os cantos
    history = PickHistory(picks)
    assert history.settle([result]) == 0 and picks[0]["status"] == "pending"
    later = MatchResult("E0", date(2026, 12, 12), "A", "B", 2, 1, home_corners=3, away_corners=3)
    assert history.settle([later]) == 1 and picks[0]["status"] == "lost"


class CountingScores:
    """Placar falso que conta as procuras."""

    def __init__(self, score):
        self.score, self.calls = score, 0

    def find(self, league, kickoff, homes, aways):
        self.calls += 1
        return self.score

    def half_time(self, league, score):
        return None


def test_live_settlement_without_corners_in_the_scoreboard_leaves_corner_picks_pending():
    score = FinalScore(datetime(2026, 12, 12, 15, tzinfo=UTC), "A", "B", 2, 1, True, "99")
    picks = [pick("corners_total", "O9.5"), pick("totals", "O2.5"), pick("corners_handicap", "-1.5|1")]
    scores = CountingScores(score)
    assert PickHistory(picks).settle_live(scores, {"E0": "eng.1"}, datetime(2026, 12, 12, 18, tzinfo=UTC)) == 1
    assert [p["status"] for p in picks] == ["pending", "won", "pending"]


def test_live_settlement_uses_the_scoreboard_corners_the_same_evening():
    score = FinalScore(datetime(2026, 12, 12, 15, tzinfo=UTC), "A", "B", 2, 1, True, "99", corners=(7, 4))
    picks = [pick("corners_total", "O9.5"), pick("corners_handicap", "-1.5|1"), pick("1x2", "1")]
    assert PickHistory(picks).settle_live(CountingScores(score), {"E0": "eng.1"},
                                          datetime(2026, 12, 12, 18, tzinfo=UTC)) == 3
    assert [p["status"] for p in picks] == ["won", "won", "won"]
    assert picks[0]["corners"] == "7-4" and "corners" not in picks[2]


def test_scoreboard_parse_reads_won_corners_and_tolerates_their_absence():
    def side(where, name, goals, stats):
        return {"homeAway": where, "score": str(goals), "team": {"displayName": name}, "statistics": stats}

    def event(stats_home, stats_away):
        return {"date": "2026-12-12T15:00Z", "id": "1", "competitions": [{
            "status": {"type": {"completed": True}},
            "competitors": [side("home", "A", 2, stats_home), side("away", "B", 1, stats_away)]}]}

    corners = [{"name": "wonCorners", "displayValue": "6"}, {"name": "possessionPct", "displayValue": "55.1"}]
    bad = [{"name": "wonCorners", "displayValue": "x"}]
    parsed = EspnScores.parse({"events": [event(corners, [{"name": "wonCorners", "displayValue": "3"}]),
                                          event(corners, []), event([], bad)]})
    assert [g.corners for g in parsed] == [(6, 3), None, None]
