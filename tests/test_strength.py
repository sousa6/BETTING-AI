"""Testes do nível dos adversários (strength.py) e da linha "Contra quem" do relatório."""

from datetime import date, timedelta

from betai.model import FittedModel
from betai.report import ReportBuilder, plain
from betai.results import MatchResult
from betai.strength import ScheduleAnalyzer

# Seis equipas: dois fortes, dois médios e dois fracos
ATTACK = {"Top1": 1.8, "Top2": 1.6, "Mid1": 1.0, "Mid2": 0.95, "Low1": 0.6, "Low2": 0.5}
DEFENCE = {"Top1": 0.6, "Top2": 0.7, "Mid1": 1.0, "Mid2": 1.05, "Low1": 1.5, "Low2": 1.6}
MODEL = FittedModel(ATTACK, DEFENCE, base=1.3, home_advantage=1.2, rho=-0.05)
START = date(2026, 9, 1)


def game(i: int, home: str, away: str, hg: int, ag: int) -> MatchResult:
    return MatchResult("X1", START + timedelta(days=7 * i), home, away, hg, ag)


def test_levels_split_the_league_in_thirds_by_model_strength():
    season = [game(0, "Top1", "Low1", 2, 0), game(0, "Top2", "Mid1", 1, 1), game(0, "Mid2", "Low2", 1, 0)]
    analyzer = ScheduleAnalyzer(season, MODEL)
    assert [analyzer.level(t) for t in ("Top1", "Top2", "Mid1", "Mid2", "Low1", "Low2")] == \
        ["forte", "forte", "médio", "médio", "fraco", "fraco"]
    assert analyzer.level("Unknown") is None


def test_wins_against_strong_sides_are_above_expected_and_against_weak_sides_are_not():
    hard = [game(0, "Top1", "Mid1", 0, 1), game(1, "Mid1", "Top2", 1, 0), game(2, "Low1", "Low2", 0, 0)]
    easy = [game(0, "Mid2", "Low1", 1, 0), game(1, "Low2", "Mid2", 0, 1), game(2, "Top1", "Top2", 0, 0),
            game(2, "Mid1", "Low1", 1, 1)]
    mid1 = ScheduleAnalyzer(hard, MODEL).summary("Mid1")
    mid2 = ScheduleAnalyzer(easy, MODEL).summary("Mid2")
    assert mid1.level_counts == {"forte": 2} and mid2.level_counts == {"fraco": 2}
    assert mid1.points_vs_expected > 3 > mid2.points_vs_expected > 0  # as mesmas 2 vitórias valem mais contra fortes
    as_dict = mid1.as_dict("away")
    assert as_dict["last_games_vs_opponent_level"][0] == "V 1-0 vs Top1 (fora, adversário forte)"
    assert as_dict["away_record_by_opponent_level"] == {"forte": "1V 0E 0D"}


def test_summary_keeps_only_the_last_games_and_none_without_games():
    season = [game(i, "Top1", opponent, 1, 0) for i, opponent in enumerate(["Low1", "Low2", "Mid1"] * 3)]
    analyzer = ScheduleAnalyzer(season, MODEL, last=6)
    assert len(analyzer.summary("Top1").games) == 6
    assert analyzer.summary("Top2") is None


def test_report_line_shows_opponent_levels_and_balance():
    text = plain(ReportBuilder.opponents("A & B", {"opponent_levels": {"forte": 3, "médio": 2, "fraco": 1},
                                                  "points_vs_expected": -1.25}))
    assert text == "A & B: 3 fortes · 2 médios · 1 fraco → −1,2 pts abaixo do esperado"
    assert ReportBuilder.opponents("A", {}) == ""
