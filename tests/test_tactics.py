"""Testes das táticas: classificação, perfis, registos contra perfis, frases e entradas a partir dos dados do bot."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from betai import tactics as tc
from betai.formations import ShapedGame
from betai.results import MatchResult

FIXTURES = Path(__file__).parent / "fixtures"


def game(day: date, team: str, opp: str, gf: int, ga: int, opp_form: str | None = None, form: str | None = None,
         poss: float | None = None, xp: float | None = 1.5, long_share: float | None = None) -> tc.TeamGame:
    """Jogo sintético do ponto de vista de `team`."""
    return tc.TeamGame(day, team, opp, True, gf, ga, form, opp_form, poss, long_share, xp)


# ---------- classificação ----------

@pytest.mark.parametrize(("formation", "back", "front"), [
    ("4-2-3-1", tc.BACK_FOUR, tc.ONE_STRIKER), ("4-3-3", tc.BACK_FOUR, tc.ONE_STRIKER),
    ("4-4-2", tc.BACK_FOUR, tc.TWO_STRIKERS), ("3-5-2", tc.BACK_THREE, tc.TWO_STRIKERS),
    ("5-4-1", tc.BACK_THREE, tc.ONE_STRIKER), ("3-4-2-1", tc.BACK_THREE, tc.ONE_STRIKER),
    ("4-1-2-1-2", tc.BACK_FOUR, tc.TWO_STRIKERS), ("3-4-3", tc.BACK_THREE, tc.ONE_STRIKER),
    ("3-4-3-d", tc.BACK_THREE, tc.ONE_STRIKER),  # losango da ESPN: o sufixo é ignorado
])
def test_back_line_and_strikers_of_common_formations(formation, back, front):
    assert tc.back_line(formation) == back
    assert tc.strikers(formation) == front


@pytest.mark.parametrize("bad", [None, "", "4-4", "4-4-3", "2-4-4"])
def test_unknown_formations_have_no_back_line(bad):
    assert tc.back_line(bad) is None
    if bad != "2-4-4":  # 2-4-4 soma 10: tem pontas de lança, mas não uma linha defensiva conhecida
        assert tc.strikers(bad) is None


def test_possession_and_play_style_limits():
    assert tc.possession_style(None) is None
    assert tc.possession_style(55.0) == tc.DOMINANT
    assert tc.possession_style(45.0) == tc.LOW_BLOCK
    assert tc.possession_style(50.0) == tc.BALANCED
    assert tc.play_style(None) is None
    assert tc.play_style(tc.DIRECT_MIN) == tc.DIRECT
    assert tc.play_style(tc.BUILD_UP_MAX) == tc.BUILD_UP
    assert tc.play_style((tc.DIRECT_MIN + tc.BUILD_UP_MAX) / 2) == tc.MIXED


def test_decimal_in_portuguese_without_negative_zero():
    assert tc.decimal(1.234) == "1,2"
    assert tc.decimal(-0.44) == "−0,4"
    assert tc.decimal(-0.01) == "0,0"
    assert tc.decimal(2.25, digits=2) == "2,25"


def test_label_rules():
    assert tc.label_for(tc.SMALL_SAMPLE - 1, -0.9) == tc.LABEL_SMALL
    assert tc.label_for(tc.SMALL_SAMPLE, -tc.HINT_SHRUNK) == tc.LABEL_HINT
    assert tc.label_for(40, 0.05) == tc.LABEL_NONE
    assert tc.label_for(20, -20 / (20 + tc.SHRINK_GAMES)) == tc.LABEL_NONE  # 20 jogos a −1,0: encolhido −0,12


# ---------- perfis ----------

def test_team_game_points():
    assert game(date(2026, 1, 1), "A", "B", 2, 1).points == 3
    assert game(date(2026, 1, 1), "A", "B", 1, 1).points == 1
    assert game(date(2026, 1, 1), "A", "B", 0, 1).points == 0


def test_profile_uses_only_previous_games():
    games = [game(date(2026, 1, d), "A", "B", 1, 0, form="3-5-2", poss=40.0) for d in range(1, 6)]
    games.append(game(date(2026, 1, 10), "A", "B", 1, 0, form="4-4-2", poss=70.0))
    analyzer = tc.TacticsAnalyzer(games)
    p = analyzer.profile("A", date(2026, 1, 10))
    assert p.formation == "3-5-2" and p.back == tc.BACK_THREE and p.front == tc.TWO_STRIKERS
    assert p.possession == pytest.approx(40.0) and p.possession_style == tc.LOW_BLOCK
    assert analyzer.profile("A", date(2026, 1, 1)).formation is None
    assert p.as_dict() == {"usual_formation": "3-5-2", "back_line": tc.BACK_THREE, "strikers": tc.TWO_STRIKERS,
                           "possession_pct": 40, "possession_style": tc.LOW_BLOCK}
    assert p.value("back") == tc.BACK_THREE and p.value("style") is None


def test_usual_formation_tie_goes_to_the_most_recent():
    forms = ["4-4-2", "3-5-2", "4-4-2", "3-5-2"]
    games = [game(date(2026, 2, i + 1), "A", "B", 0, 0, form=f) for i, f in enumerate(forms)]
    assert tc.TacticsAnalyzer(games).profile("A", date(2026, 3, 1)).formation == "3-5-2"


def test_style_needs_three_games_and_long_balls_give_the_play_style():
    games = [game(date(2026, 1, d), "A", "B", 0, 0, poss=60.0, long_share=0.2) for d in (1, 2)]
    p = tc.TacticsAnalyzer(games).profile("A", date(2026, 2, 1))
    assert p.possession is None and p.possession_style is None and p.play_style is None
    games.append(game(date(2026, 1, 3), "A", "B", 0, 0, poss=60.0, long_share=0.2))
    p = tc.TacticsAnalyzer(games).profile("A", date(2026, 2, 1))
    assert p.possession_style == tc.DOMINANT and p.play_style == tc.DIRECT


# ---------- registos ----------

def test_record_counts_the_opponent_real_formation_inside_the_window():
    games = [game(date(2026, 1, d), "A", "B", 0, 1, opp_form="5-3-2", xp=2.0) for d in range(1, 9)]
    games += [game(date(2026, 2, d), "A", "C", 3, 0, opp_form="4-3-3", xp=2.0) for d in range(1, 9)]
    games.append(game(date(2023, 1, 1), "A", "B", 0, 3, opp_form="3-4-3", xp=2.0))  # fora dos 730 dias
    rec = tc.TacticsAnalyzer(games).record("A", "back", tc.BACK_THREE, date(2026, 3, 1))
    assert rec is not None and rec.games == 8
    assert rec.points_per_game == 0 and rec.expected_points_per_game == 2.0 and rec.raw_points == -2.0
    assert rec.shrunk_points == pytest.approx(-16 / (8 + tc.SHRINK_GAMES))
    assert rec.label == tc.LABEL_SMALL and rec.shown and rec.strength == pytest.approx(2.0 * 8 ** 0.5)


def test_record_needs_minimum_games_with_closing_prices():
    games = [game(date(2026, 1, d), "A", "B", 0, 1, opp_form="5-3-2") for d in range(1, tc.MIN_GAMES)]
    games += [game(date(2026, 1, 20 + d), "A", "B", 0, 1, opp_form="5-3-2", xp=None) for d in range(5)]
    assert tc.TacticsAnalyzer(games).record("A", "back", tc.BACK_THREE, date(2026, 3, 1)) is None


def test_record_against_a_style_uses_the_opponent_profile_before_each_game():
    games = [game(date(2026, 1, d), "B", "C", 1, 1, poss=70.0) for d in range(1, 9)]  # B domina a posse
    games += [game(date(2026, 1, d), "A", "B", 0, 0, xp=1.0, poss=30.0) for d in range(10, 20)]
    rec = tc.TacticsAnalyzer(games).record("A", "possession", tc.DOMINANT, date(2026, 2, 1))
    assert rec is not None and rec.games == 10 and rec.points_per_game == 1.0


def test_sentence_has_a_fixed_format_and_never_claims_an_effect():
    rec = tc.SplitRecord("Sp Lisbon", "back", tc.BACK_THREE, 8, 1.1667, 2.1, -0.04, tc.LABEL_SMALL)
    assert rec.sentence() == ("Sp Lisbon fez 1,2 pts/jogo contra defesas a 3/5 (esperado 2,1), 8 jogos — "
                              "amostra pequena, não muda a probabilidade")
    assert rec.sentence("Sporting CP").startswith("Sporting CP fez 1,2 pts/jogo")
    data = rec.as_dict("home", "Sporting CP")
    assert data == {"side": "home", "team": "Sporting CP", "opponent_profile": tc.BACK_THREE, "games": 8,
                    "points_per_game": 1.17, "expected_points_per_game": 2.1, "sample_label": tc.LABEL_SMALL,
                    "sentence": rec.sentence("Sporting CP")}
    poss = tc.SplitRecord("Rio Ave", "possession", tc.DOMINANT, 12, 0.5, 0.6, -0.01, tc.LABEL_SMALL)
    assert "contra equipas que dominam a posse" in poss.sentence() and not poss.shown
    for text in (rec.sentence(), poss.sentence()):
        assert "vulnerável" not in text and "dificuldade" not in text


def test_matchup_gives_profiles_at_most_one_record_per_team_and_the_note():
    games = []
    for d in range(1, 12):
        games.append(game(date(2026, 1, d), "A", "X", 1, 0, form="3-5-2", opp_form="4-4-2", poss=40.0))
        games.append(game(date(2026, 1, d), "B", "Y", 0, 1, form="4-3-3", opp_form="3-5-2", poss=60.0))
    out = tc.TacticsAnalyzer(games).matchup("A", "B", date(2026, 2, 1), ("Alpha", "Beta"))
    assert out["home_profile"]["back_line"] == tc.BACK_THREE
    assert out["away_profile"]["possession_style"] == tc.DOMINANT
    assert out["note"] == tc.NOTE
    # B perdeu os 11 jogos contra defesas a 3/5 (esperado 1,5); A ganhou contra 2 pontas, mas B joga com 1
    assert [r["side"] for r in out["records"]] == ["away"]
    record = out["records"][0]
    assert record["opponent_profile"] == tc.BACK_THREE and record["games"] == 11
    assert record["sentence"].startswith("Beta fez 0,0 pts/jogo contra defesas a 3/5 (esperado 1,5), 11 jogos")
    assert tc.TacticsAnalyzer([]).matchup("A", "B", date(2026, 2, 1)) == {}


def test_matchup_orders_records_by_strength():
    games = []
    for d in range(1, 21):  # A perde 20 contra 2 pontas; B perde 9 contra defesas a 3/5
        games.append(game(date(2026, 1, d), "A", "X", 0, 1, form="3-5-2", opp_form="4-4-2"))
    for d in range(1, 10):
        games.append(game(date(2026, 1, d), "B", "Y", 0, 1, form="4-4-2", opp_form="3-5-2"))
    out = tc.TacticsAnalyzer(games).matchup("A", "B", date(2026, 3, 1))
    assert [r["side"] for r in out["records"]] == ["home", "away"]
    assert out["records"][0]["sample_label"] == tc.LABEL_HINT  # 20 jogos a −1,5: encolhido −30/170 = −0,18
    assert out["records"][1]["sample_label"] == tc.LABEL_SMALL


# ---------- entradas ----------

def result(day: date, home: str, away: str, p1: float, px: float) -> MatchResult:
    return MatchResult("P1", day, home, away, 1, 0, closing={"1x2": {"1": p1, "X": px, "2": 1 - p1 - px}})


def test_closing_prices_give_expected_points_within_a_day():
    prices = tc.ClosingPrices([result(date(2026, 1, 10), "A", "B", 0.5, 0.3),
                               MatchResult("P1", date(2026, 1, 17), "B", "A", 0, 0)])  # sem odds de fecho
    home, away = prices.expected_points(date(2026, 1, 11), "A", "B")
    assert home == pytest.approx(1.8) and away == pytest.approx(0.9)
    assert prices.expected_points(date(2026, 1, 13), "A", "B") is None
    assert prices.expected_points(date(2026, 1, 17), "B", "A") is None


def test_team_games_translate_names_stats_and_expected_points():
    shaped = [ShapedGame(date(2026, 1, 10), "Alpha FC", "Beta FC", 2, 1, "4-3-3", "5-3-2",
                         {"home": {"possessionPct": 61, "totalPasses": 500, "totalLongBalls": 50},
                          "away": {"possessionPct": 39}, "summary": True}),
              ShapedGame(date(2026, 1, 17), "Beta FC", "Unknown", 0, 0, None, None)]
    rows = tc.team_games(shaped, {"Alpha FC": "A", "Beta FC": "B"}, lambda d, h, a: (2.0, 0.8))
    assert len(rows) == 2  # o jogo com uma equipa sem tradução fica de fora
    home, away = rows
    assert (home.team, home.opponent, home.home, home.goals_for, home.points) == ("A", "B", True, 2, 3)
    assert home.possession == 61 and home.long_ball_share == pytest.approx(0.1) and home.expected_points == 2.0
    assert (away.team, away.formation, away.opponent_formation) == ("B", "5-3-2", "4-3-3")
    assert away.long_ball_share is None and away.expected_points == 0.8
    old = tc.team_games([ShapedGame(date(2026, 1, 10), "Alpha FC", "Beta FC", 0, 0, "4-3-3", None)],
                        {"Alpha FC": "A", "Beta FC": "B"}, lambda d, h, a: None)
    assert old[0].possession is None and old[0].expected_points is None  # jogo antigo, sem estatísticas


def test_real_league_fixture_gives_profiles_and_records():
    rows = json.loads((FIXTURES / "p1_tactics_games.json").read_text())
    shaped = [ShapedGame(date.fromisoformat(r[0]), *r[1:8]) for r in rows]
    expected = {(r[0], r[1], r[2]): r[8] for r in rows}
    names = {n: n for r in rows for n in r[1:3]}
    games = tc.team_games(shaped, names, lambda d, h, a: expected.get((d.isoformat(), h, a)))
    assert len(games) == 2 * len(rows)
    analyzer = tc.TacticsAnalyzer(games)
    teams = sorted({g.team for g in games})
    last_day = max(g.day for g in games)
    profiles = [analyzer.profile(t, last_day) for t in teams]
    assert sum(p.formation is not None for p in profiles) >= len(teams) - 3
    assert any(p.possession_style == tc.DOMINANT for p in profiles)
    assert any(p.play_style is not None for p in profiles)
    records = [r for t in teams if (r := analyzer.record(t, "back", tc.BACK_THREE, last_day))]
    assert records and all(r.games >= tc.MIN_GAMES for r in records)
    assert all(abs(r.shrunk_points) <= abs(r.raw_points) + 1e-9 for r in records)
    for home, away in zip(teams[::2], teams[1::2], strict=False):
        out = analyzer.matchup(home, away, last_day)
        assert len(out.get("records", [])) <= 2
        assert all(r["sentence"].endswith(tc.NO_CHANGE) for r in out.get("records", []))
