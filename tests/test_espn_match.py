"""Testes do contexto de um jogo lido só na ESPN, da pesquisa de notícias e do aviso de análise incompleta. Sem rede."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
from test_cups import GIRONA, KICKOFF, KING, cup_analysis
from test_decisions import NOW

from betai.espn_match import EspnMatchContext, parse_schedule, team_block
from betai.explanation import available_topics, coverage
from betai.news import NewsItem, NewsSearch
from betai.report import DayReport, ReportBuilder, plain

TEAMS = {"1": "Girona", "2": "Alavés", "3": "Sevilla", "4": "Getafe"}


def game(event_id, day, home, away, score, slug="esp.1", completed=True):
    """Jogo como vem no calendário de uma equipa da ESPN."""
    sides = [{"homeAway": side, "team": {"id": i, "displayName": TEAMS[i]}, "score": {"value": float(goals)}}
             for side, i, goals in zip(("home", "away"), (home, away), score, strict=True)]
    return {"id": event_id, "date": f"{day}T18:00Z", "league": {"slug": slug, "name": slug},
            "competitions": [{"competitors": sides, "status": {"type": {"completed": completed}}}]}


SCHEDULES = {
    "1": [game("12", "2026-12-08", "1", "3", (2, 0)), game("11", "2026-12-01", "4", "1", (1, 1), "esp.copa_del_rey"),
          game("10", "2026-08-01", "1", "4", (5, 0), "club.friendly"),
          game("99", "2026-12-20", "1", "3", (0, 0), completed=False)],
    "2": [game("21", "2026-12-07", "2", "4", (0, 1))],
}


class FakeEspn:
    """Cliente falso da ESPN: placar, calendários e resumos fixos."""

    def __init__(self, kickoff=KICKOFF, names=("Girona", "Alavés")):
        self.calls = []
        self.event = {"id": "500", "date": f"{kickoff:%Y-%m-%dT%H:%MZ}", "competitions": [{"competitors": [
            {"homeAway": "home", "team": {"id": "1", "displayName": names[0]}},
            {"homeAway": "away", "team": {"id": "2", "displayName": names[1]}}]}]}

    def get(self, competition, kind, params):
        self.calls.append((competition, kind, dict(params)))
        if kind == "scoreboard":
            return {"events": [self.event]}
        if kind.startswith("teams/"):
            return {"events": SCHEDULES[kind.split("/")[1]]}
        if params["event"] == "500":
            meeting = {"date": "2025-03-02T20:00Z", "statusType": {"completed": True}, "competitors": [
                {"homeAway": "home", "team": {"id": "2"}, "score": "1"},
                {"homeAway": "away", "team": {"id": "1"}, "score": "3"}]}
            entries = [{"id": i, "stats": [{"name": "rank", "value": r}, {"name": "points", "value": p}]}
                       for i, r, p in (("1", 5.0, 27.0), ("2", 14.0, 15.0))]
            return {"seasonseries": [{"events": [meeting]}], "standings": {"groups": [{"standings": {
                "entries": entries}}]}}
        return {"rosters": [{"homeAway": "home", "formation": "4-3-3"}, {"homeAway": "away", "formation": "5-3-2"}],
                "boxscore": {"teams": [{"homeAway": "home", "statistics": [{"name": "possessionPct",
                                                                         "displayValue": "60"}]}]}}


def build(client):
    """Contexto do Girona – Alavés com os nomes da casa de apostas."""
    context = EspnMatchContext(client)
    fixture = context.find("esp.copa_del_rey", KICKOFF, ["Girona FC"], ["Deportivo Alavés"])
    return context, context.blocks("esp.copa_del_rey", fixture, KICKOFF, "Girona FC", "Deportivo Alavés")


def test_blocks_cover_form_table_meetings_tactics_and_calendar():
    _, blocks = build(FakeEspn())
    home, away = blocks["home_team"], blocks["away_team"]
    assert home["form_last_6"] == "EV" and home["games"] == 2  # sem o particular nem o jogo por disputar
    assert home["last_games"][0] == "08/12 esp.1: Girona FC 2-0 Sevilla"
    assert home["last_games"][1] == "01/12 esp.copa_del_rey: Getafe 1-1 Girona FC"
    assert (home["position"], away["position"], away["failed_to_score_pct"]) == (5, 14, 100)
    assert "só há dados de 1 jogo" in away["sample_label"]
    assert blocks["head_to_head"] == ["02/03/2025 Deportivo Alavés 1-3 Girona FC (em casa: Deportivo Alavés)"]
    assert blocks["tactics"]["home_profile"]["usual_formation"] in ("4-3-3", "5-3-2")
    assert blocks["midweek"]["away"]["facts"][0].startswith("Deportivo Alavés jogou a 07/12 em casa")
    assert available_topics(blocks | {"news": ["x"]}) >= {"reading", "form", "h2h", "tactics", "fatigue", "news"}


def test_requests_are_reused_and_limited():
    client = FakeEspn()
    context, first = build(client)
    count = len(client.calls)
    fixture = context.find("esp.copa_del_rey", KICKOFF, ["Girona FC"], ["Deportivo Alavés"])
    assert context.blocks("esp.copa_del_rey", fixture, KICKOFF, "Girona FC", "Deportivo Alavés") == first
    assert len(client.calls) == count
    assert EspnMatchContext(FakeEspn(), budget=0).find("esp.1", KICKOFF, ["Girona"], ["Alavés"]) is None


@pytest.mark.parametrize("client", [FakeEspn(names=("Osasuna", "Valencia")),
                                    FakeEspn(kickoff=KICKOFF + timedelta(hours=5))])
def test_another_game_is_never_taken_for_this_one(client):
    assert EspnMatchContext(client).find("esp.1", KICKOFF, ["Girona"], ["Alavés"]) is None


def test_table_position_only_when_both_teams_share_the_table():
    summary = {"standings": {"groups": [{"standings": {"entries": [
        {"id": "1", "stats": [{"name": "rank", "value": 1.0}, {"name": "points", "value": 40.0}]}]}}]}}
    assert EspnMatchContext._table(summary, {"home": "1", "away": "2"}) == {}


def test_schedule_ignores_games_from_the_kickoff_on():
    assert parse_schedule({"events": SCHEDULES["2"]}, "2", datetime(2026, 12, 7, 18, tzinfo=UTC)) == []
    assert team_block("X", [], "home") == {}


def test_cup_bet_gets_the_match_context_in_the_prompt_and_the_report(tmp_path):
    daily, notifier, _ = cup_analysis(tmp_path, (KING,), {KING.betclic_id: [GIRONA]})
    daily.match_context = EspnMatchContext(FakeEspn())
    assert daily.run(NOW)
    prompt = daily.analyst.llm.prompts[-1][1]
    assert '"home_team"' in prompt and '"tactics"' in prompt and '"cup"' in prompt
    assert daily.news.calls[0][:2] == ("Girona", "Alavés")  # nomes da ESPN, os que a imprensa usa
    text = plain("\n".join(notifier.sent[0]))
    assert "Analisado: preço, forma e golos, confrontos diretos, tática, calendário. Sem dados: notícias." in text
    assert "Análise incompleta" not in text


def test_incomplete_analysis_is_said_when_only_the_result_market_was_read(tmp_path):
    events = {KING.betclic_id: [replace(GIRONA, result_only=True)]}
    daily, notifier, _ = cup_analysis(tmp_path, (KING,), events)
    assert daily.run(NOW)
    assert "Análise incompleta" in plain(notifier.sent[0][0])
    quiet = DayReport(date(2026, 12, 17), [], 21, 0, result_only=True)
    assert "Análise incompleta" in plain(ReportBuilder().build(quiet)[0])


@pytest.mark.parametrize(("team", "missing"), [("1", "home"), ("2", "away")])
def test_an_empty_schedule_is_asked_again_with_the_season_of_the_game(team, missing):
    class EmptyWithoutSeason(FakeEspn):
        def get(self, competition, kind, params):
            data = super().get(competition, kind, params)
            return {"events": []} if kind == f"teams/{team}/schedule" and "season" not in params else data

    client = EmptyWithoutSeason()
    assert f"{missing}_team" not in build(client)[1]  # sem a época no placar, não se adivinha
    client.event["season"] = {"year": 2026}
    assert build(client)[1][f"{missing}_team"]["games"] >= 1
    assert ("all", f"teams/{team}/schedule", {"season": 2026}) in client.calls


def test_scope_names_the_competitions_with_games():
    games = parse_schedule({"events": SCHEDULES["1"]}, "1", KICKOFF)
    assert team_block("Girona", games, "home")["scope"].endswith(": esp.copa_del_rey (1), esp.1 (1)")


def test_coverage_says_when_only_one_team_has_data():
    both = {"home_team": {"x": 1}, "away_team": {"x": 1}, "tactics": {"home_profile": {}, "away_profile": {"x": 1}}}
    assert "forma e golos, tática (só de uma equipa)" in coverage(both)
    assert "só de uma equipa" not in coverage(both | {"tactics": {"home_profile": {"x": 1}, "away_profile": {"x": 1}}})


def test_coverage_lists_sources_and_gaps():
    payload = {"home_team": {"x": 1}, "news": ["a", "b"]}
    assert coverage(payload, ["Marca", "Marca"]) == (
        "Analisado: preço, forma e golos (só de uma equipa), 2 notícias (Marca). "
        "Sem dados: confrontos diretos, tática, calendário.")
    assert available_topics({"news": ["(no recent news found)"]}) == {"price", "verdict"}


def test_news_adds_the_absences_of_each_team_and_drops_other_teams(monkeypatch):
    def item(title):
        return NewsItem(title, "", "Marca", NOW)

    answers = {'"Girona" "Alavés"': [item("Girona - Alavés: onces")],
               '"Girona" lesión': [item("Baja en el Girona"), item("Lesión en el Betis"),
                                    item("Girona - Alavés: onces")],
               '"Alavés" lesión': []}
    search, asked = NewsSearch(None), []
    monkeypatch.setattr(search, "_search", lambda query, market, now: asked.append(query) or answers[query])
    assert [i.title for i in search.for_match("Girona", "Alavés", "es-ES", NOW)] == [
        "Girona - Alavés: onces", "Baja en el Girona"]
    assert asked == list(answers)
