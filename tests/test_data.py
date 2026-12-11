"""Testes dos dados: resultados (football-data), odds (Betclic), modelo de golos e padrões. Sem rede."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from betai.bookmakers import Betclic, BookmakerUnavailable
from betai.model import PoissonModel
from betai.patterns import PatternAnalyzer
from betai.results import MatchResult, parse_results, season_code

FIXTURES = Path(__file__).parent / "fixtures"
TODAY = date(2026, 12, 11)


# ---------- resultados ----------

@pytest.mark.parametrize(("day", "back", "expected"), [
    (date(2026, 12, 11), 0, "2627"), (date(2026, 12, 11), 1, "2526"), (date(2027, 3, 1), 0, "2627"),
    (date(2026, 7, 1), 0, "2627"), (date(2026, 6, 30), 0, "2526"), (date(2099, 9, 1), 0, "9900"),
])
def test_season_code(day, back, expected):
    assert season_code(day, back) == expected


def test_parse_real_football_data_csv():
    results = parse_results((FIXTURES / "P1_head.csv").read_text(encoding="utf-8-sig"), "P1")
    assert len(results) >= 30
    first = results[0]
    assert first.league == "P1" and isinstance(first.day, date) and first.home and first.away
    assert results == sorted(results, key=lambda r: r.day)
    assert all(r.home_xg is not None for r in results)  # a época atual traz xG


def test_parse_skips_incomplete_rows_and_reads_short_dates():
    text = ("Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nE0,01/09/26,A,B,2,1\nE0,02/09/2026,C,D,,\n"
            "E0,bad,E,F,1,1\n")
    results = parse_results(text, "E0")
    assert results == [MatchResult("E0", date(2026, 9, 1), "A", "B", 2, 1)]
    assert results[0].outcome == "1"


# ---------- Betclic ----------

def test_betclic_parses_the_real_competition_page():
    events = Betclic(session=None).parse((FIXTURES / "betclic_liga.html").read_text(encoding="utf-8"))
    assert len(events) >= 5
    viseu = next(e for e in events if e.home == "Académico Viseu")
    assert viseu.away == "FC Arouca" and viseu.odds == {"1": 2.83, "X": 3.37, "2": 2.5}
    assert viseu.kickoff == datetime(2026, 12, 11, 20, 15, tzinfo=UTC)
    assert viseu.url.endswith("-m1299020806914048") and viseu.bookmaker == "Betclic"
    assert events == sorted(events, key=lambda e: e.kickoff)


def _page(games: list[dict]) -> str:
    import json
    return f'<script id="ng-state" type="application/json">{json.dumps({"a": {"matches": games}})}</script>'


def _game(**over) -> dict:
    game = {"matchId": "1", "matchDateUtc": "2026-12-12T18:00:00.0000000Z", "isLive": False,
            "contestants": [{"name": "Porto"}, {"name": "Benfica"}],
            "market": {"mainSelections": [{"name": "Porto", "odds": 2.1}, {"name": "Empate", "odds": 3.3},
                                          {"name": "Benfica", "odds": 3.4}]}}
    game.update(over)
    return game


@pytest.mark.parametrize(("over", "kept"), [
    ({}, True),
    ({"isLive": True}, False),                                             # em direto
    ({"contestants": [{"name": "Benfica"}, {"name": "Porto"}]}, False),    # odds noutra ordem
    ({"market": {"mainSelections": [{"name": "Porto", "odds": 1.5}]}}, False),  # outro mercado
    ({"matchDateUtc": None}, False),
])
def test_betclic_keeps_only_complete_pre_match_1x2(over, kept):
    events = Betclic(session=None).parse(_page([_game(**over)]))
    assert bool(events) is kept


def test_betclic_page_without_state_is_unavailable():
    with pytest.raises(BookmakerUnavailable):
        Betclic(session=None).parse("<html>captcha</html>")


# ---------- modelo ----------

def league(days: int = 200) -> list[MatchResult]:
    """Liga sintética: Strong marca muito e sofre pouco; Weak o contrário; Mid e Avg no meio."""
    profile = {"Strong": (2.4, 0.6), "Mid": (1.4, 1.2), "Avg": (1.2, 1.3), "Weak": (0.6, 2.2)}
    teams, out, day = list(profile), [], TODAY - timedelta(days=days)
    for rnd in range(12):
        for i, home in enumerate(teams):
            for away in teams[i + 1:] if rnd % 2 == 0 else teams[:i]:
                hg = round((profile[home][0] + profile[away][1]) / 2 + 0.3)
                ag = round((profile[away][0] + profile[home][1]) / 2)
                out.append(MatchResult("T", day, home, away, hg, ag))
        day += timedelta(days=7)
    return out


def test_model_ranks_teams_and_probabilities_sum_to_one():
    fitted = PoissonModel().fit(league(), TODAY)
    strong_home = fitted.predict("Strong", "Weak")
    weak_home = fitted.predict("Weak", "Strong")
    for p in (strong_home, weak_home):
        assert p.home + p.draw + p.away == pytest.approx(1.0)
        assert 0 < p.over25 < 1 and 0 < p.btts < 1
    assert strong_home.home > 0.6 and weak_home.away > weak_home.home
    assert fitted.attack["Strong"] > fitted.attack["Weak"] and fitted.defence["Strong"] < fitted.defence["Weak"]
    assert fitted.home_advantage > 1


def test_dixon_coles_adds_draws_with_negative_rho():
    results = league()
    plain = PoissonModel(rho=0).fit(results, TODAY).predict("Mid", "Avg")
    corrected = PoissonModel(rho=-0.1).fit(results, TODAY).predict("Mid", "Avg")
    assert corrected.draw > plain.draw


def test_prior_shrinks_teams_with_few_games():
    few = [MatchResult("T", TODAY - timedelta(days=3), "New", "Old", 5, 0)] + league()
    loose = PoissonModel(prior_matches=0).fit(few, TODAY)
    shrunk = PoissonModel(prior_matches=6).fit(few, TODAY)
    assert 1 < shrunk.attack["New"] < loose.attack["New"]


def test_recent_games_weigh_more():
    old_good = [MatchResult("T", TODAY - timedelta(days=400), "A", "B", 4, 0)] * 5
    recent_bad = [MatchResult("T", TODAY - timedelta(days=5), "A", "B", 0, 2)] * 5
    fitted = PoissonModel(half_life_days=60).fit(old_good + recent_bad, TODAY)
    assert fitted.predict("A", "B").away > fitted.predict("A", "B").home


def test_model_ignores_future_games_and_needs_data():
    with pytest.raises(ValueError):
        PoissonModel().fit([MatchResult("T", TODAY + timedelta(days=1), "A", "B", 1, 0)], TODAY)


# ---------- padrões ----------

def test_patterns_table_form_venue_and_h2h():
    games = [
        MatchResult("P1", date(2026, 9, 1), "Porto", "Benfica", 2, 1),
        MatchResult("P1", date(2026, 9, 8), "Benfica", "Braga", 3, 3),
        MatchResult("P1", date(2026, 9, 15), "Braga", "Porto", 0, 1),
        MatchResult("P1", date(2026, 9, 22), "Benfica", "Porto", 0, 0),
    ]
    old = [MatchResult("P1", date(2026, 3, 1), "Benfica", "Porto", 1, 0)]
    analyzer = PatternAnalyzer(games, old + games)
    porto = analyzer.team("Porto", "home")
    assert porto.position == 1 and porto.points == 7 and porto.played == 3
    assert porto.form == "VVE" and porto.venue_record == (1, 0, 0)
    benfica_away = analyzer.team("Benfica", "away")
    assert benfica_away.venue_record == (0, 0, 1) and benfica_away.over25_rate == pytest.approx(2 / 3)
    assert benfica_away.btts_rate == pytest.approx(2 / 3)
    assert analyzer.head_to_head("Porto", "Benfica") == [
        "22/09/2026 Benfica 0-0 Porto", "01/09/2026 Porto 2-1 Benfica", "01/03/2026 Benfica 1-0 Porto"]
    assert analyzer.team("Nobody", "home") is None
    assert porto.as_dict("home")["record_home"] == "1V 0E 0D"
