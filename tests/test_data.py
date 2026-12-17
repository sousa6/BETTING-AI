"""Testes dos dados: resultados (football-data), odds (Betclic), modelo de golos e padrões. Sem rede."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from betai.bookmakers import Betclic, BookmakerUnavailable, FallbackBookmaker, TheOddsApi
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
        "22/09/2026 Benfica 0-0 Porto (em casa: Benfica)", "01/09/2026 Porto 2-1 Benfica (em casa: Porto)",
        "01/03/2026 Benfica 1-0 Porto (em casa: Benfica)"]
    assert analyzer.team("Nobody", "home") is None
    assert porto.as_dict("home")["record_home"] == "1V 0E 0D"


# ---------- The Odds API e troca de fonte ----------

ODDS_API_EVENTS = [
    {"id": "1", "sport_key": "soccer_epl", "commence_time": "2026-12-12T15:00:00Z", "home_team": "Liverpool",
     "away_team": "Leeds United", "bookmakers": [
         {"key": "other", "markets": [{"key": "h2h", "outcomes": [{"name": "Liverpool", "price": 9.0}]}]},
         {"key": "betclic_fr", "title": "Betclic (FR)", "markets": [{"key": "h2h", "outcomes": [
             {"name": "Leeds United", "price": 4.6}, {"name": "Draw", "price": 4.0},
             {"name": "Liverpool", "price": 1.72}]}]}]},
    {"id": "2", "commence_time": "2026-12-12T17:30:00Z", "home_team": "A", "away_team": "B",
     "bookmakers": [{"key": "betclic_fr", "markets": [{"key": "h2h", "outcomes": [{"name": "A", "price": 2.0}]}]}]},
    {"id": "3", "commence_time": "2026-12-12T17:30:00Z", "home_team": "C", "away_team": "D", "bookmakers": []},
]


def test_the_odds_api_reads_the_betclic_1x2_by_team_name():
    events = TheOddsApi(None, "k", {3: "soccer_epl"}).parse(ODDS_API_EVENTS, "https://www.betclic.pt/x-c3")
    assert len(events) == 1
    assert events[0].odds == {"1": 1.72, "X": 4.0, "2": 4.6} and events[0].home == "Liverpool"
    assert events[0].kickoff == datetime(2026, 12, 12, 15, 0, tzinfo=UTC) and events[0].bookmaker == "Betclic FR"


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self._payload, self.text, self.headers = status, payload, "erro", {}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.response


def test_the_odds_api_request_and_refusal_without_leaking_the_key(caplog):
    session = FakeSession(FakeResponse(200, ODDS_API_EVENTS))
    api = TheOddsApi(session, "SECRET", {3: "soccer_epl"})
    assert len(api.fetch(3)) == 1
    url, params = session.calls[0]
    assert url.endswith("/v4/sports/soccer_epl/odds") and params["bookmakers"] == "betclic_fr"
    assert params["regions"] == "fr" and params["markets"] == "h2h"
    with pytest.raises(BookmakerUnavailable) as refused:
        TheOddsApi(FakeSession(FakeResponse(401)), "SECRET", {3: "soccer_epl"}).fetch(3)
    assert "SECRET" not in str(refused.value)
    with pytest.raises(BookmakerUnavailable):
        api.fetch(99)  # liga sem chave no config


class Source:
    def __init__(self, name, events=None):
        self.name, self.events, self.calls = name, events, 0

    def fetch(self, competition_id):
        self.calls += 1
        if self.events is None:
            raise BookmakerUnavailable(f"{self.name} recusou")
        return self.events


def test_fallback_uses_the_first_source_that_answers():
    blocked, api, unused = Source("Betclic"), Source("Betclic FR", ["e"]), Source("Outra", ["x"])
    assert FallbackBookmaker([blocked, api, unused]).fetch(3) == ["e"]
    assert (blocked.calls, api.calls, unused.calls) == (1, 1, 0)
    with pytest.raises(BookmakerUnavailable) as both:
        FallbackBookmaker([Source("Betclic"), Source("Betclic FR")]).fetch(3)
    assert "Betclic recusou" in str(both.value) and "Betclic FR recusou" in str(both.value)
