"""Testes do modelo de cantos (corner_model.py): distribuições, mercados, ajuste das equipas e paridade com o
protótipo da investigação (tests/fixtures/corner_model_parity.json, calculado pelo protótipo sobre P1_head.csv)."""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

import pytest

from betai.corner_model import (
    MARKET_EFFECT,
    CornerGame,
    CornerModel,
    MarketEffect,
    _nb_pmf,
    _split_pmf,
    forecast,
)
from betai.results import MatchResult, parse_results

FIXTURES = Path(__file__).parent / "fixtures"
FLAT = MarketEffect(intercept={"X1": (math.log(5.0), math.log(4.0))}, home=(0.0, 0.0, 0.0), away=(0.0, 0.0, 0.0))


# ---------- distribuições ----------

def test_nb_pmf_sums_to_one_and_has_the_mean():
    for size in (None, 5.0, 40.0):
        pmf = _nb_pmf(9.7, size, 80)
        assert sum(pmf) == pytest.approx(1.0, abs=1e-9)
        assert sum(k * p for k, p in enumerate(pmf)) == pytest.approx(9.7, rel=1e-6)
    assert _nb_pmf(0.0, 5.0, 3) == [1.0, 0.0, 0.0, 0.0]


def test_nb_variance_is_m_plus_m2_over_size():
    pmf = _nb_pmf(10.0, 20.0, 120)
    mean = sum(k * p for k, p in enumerate(pmf))
    var = sum((k - mean) ** 2 * p for k, p in enumerate(pmf))
    assert var == pytest.approx(10.0 + 100.0 / 20.0, rel=1e-6)


def test_split_pmf_binomial_and_beta_binomial():
    for precision in (None, 30.0):
        pmf = _split_pmf(10, 0.6, precision)
        assert sum(pmf) == pytest.approx(1.0)
        assert sum(h * p for h, p in enumerate(pmf)) == pytest.approx(6.0)
    var_bin = sum((h - 6) ** 2 * p for h, p in enumerate(_split_pmf(10, 0.6, None)))
    var_bb = sum((h - 6) ** 2 * p for h, p in enumerate(_split_pmf(10, 0.6, 30.0)))
    assert var_bin == pytest.approx(2.4) and var_bb > var_bin


# ---------- mercados (chaves de markets.py) ----------

def test_forecast_means_and_complements_with_the_market_keys():
    f = forecast(5.5, 4.2, total_size=30.0, split_precision=40.0)
    total = f.distribution("total")
    assert sum(total.values()) == pytest.approx(1.0)
    assert sum(k * p for k, p in total.items()) == pytest.approx(9.7, rel=1e-4) and f.expected_total == 9.7
    assert sum(k * p for k, p in f.distribution("home").items()) == pytest.approx(5.5, rel=1e-4)
    for market in ("corners_total", "corners_home", "corners_away"):
        for line in (3.5, 9.5, 12.5):
            assert f.probability(market, f"O{line}") + f.probability(market, f"U{line}") == pytest.approx(1.0)
    assert sum(f.probability("corners_1x2", s) for s in "1X2") == pytest.approx(1.0)
    assert f.probability("corners_handicap", "-0.5|1") == pytest.approx(f.probability("corners_1x2", "1"))
    assert f.probability("corners_handicap", "+1.5|1") + f.probability("corners_handicap", "+1.5|2") \
        == pytest.approx(1.0)
    assert f.fair_odds("corners_total", "O9.5") == pytest.approx(1 / f.probability("corners_total", "O9.5"))


def test_more_corners_expected_means_a_higher_over():
    low, high = forecast(4.0, 4.0, 75.0, 14.0), forecast(6.0, 5.0, 75.0, 14.0)
    assert high.probability("corners_total", "O9.5") > low.probability("corners_total", "O9.5")
    assert high.probability("corners_home", "O4.5") > low.probability("corners_home", "O4.5")


def test_integer_and_quarter_lines_refund():
    f = forecast(5.0, 5.0, total_size=None, split_precision=None)
    total = f.distribution("total")
    over, under = sum(p for t, p in total.items() if t > 10), sum(p for t, p in total.items() if t < 10)
    assert f.probability("corners_total", "O10") == pytest.approx(over / (over + under))
    quarter = f.probability("corners_total", "O10.25")
    assert f.probability("corners_total", "O10.5") < quarter < f.probability("corners_total", "O10")
    assert f.probability("corners_handicap", "0|1") == pytest.approx(0.5, abs=1e-9)  # simétrico: 50%


def test_poisson_independent_when_no_dispersion():
    f = forecast(4.0, 3.0, total_size=None, split_precision=None)
    p_h, p_a = _nb_pmf(4.0, None, 40), _nb_pmf(3.0, None, 40)
    assert f.joint[3][2] == pytest.approx(p_h[3] * p_a[2], rel=1e-6)


@pytest.mark.parametrize(("market", "key"), [
    ("cards", "O4.5"), ("corners_total", "1"), ("corners_total", "Oabc"), ("corners_1x2", "O9.5"),
    ("corners_handicap", "-1.5|X"), ("corners_handicap", "x|1"),
])
def test_invalid_market_or_key_is_an_error(market, key):
    with pytest.raises(ValueError):
        forecast(5.0, 4.0, None, None).probability(market, key)
    with pytest.raises(ValueError):
        forecast(5.0, 4.0, None, None).distribution("cards")


# ---------- andar de mercado ----------

def test_market_effect_favourite_gets_more_corners_and_unknown_league_uses_the_average():
    eff = MarketEffect(intercept={"X1": (1.6, 1.45)}, home=(0.17, -0.06, 0.11), away=(-0.16, -0.05, 0.10))
    strong_home = eff.means("X1", 0.75, 0.10, 0.6)
    strong_away = eff.means("X1", 0.10, 0.75, 0.6)
    assert strong_home[0] > strong_away[0] and strong_home[1] < strong_away[1]
    assert eff.means("ZZ", 0.4, 0.3, 0.5) == eff.means("X1", 0.4, 0.3, 0.5) == eff.means(None, 0.4, 0.3, 0.5)
    assert set(MARKET_EFFECT.intercept) == {"P1", "E0", "SP1", "I1", "D1", "F1"}


# ---------- ajuste das equipas ----------

def _poisson(rng, mean):
    """Amostra de Poisson (método de Knuth)."""
    limit, k, p = math.exp(-mean), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def _results(seed=1, n_rounds=40, league="X1"):
    """Liga sintética (MatchResult com cantos e fecho): a equipa A ganha o dobro dos cantos; B concede o dobro."""
    rng = random.Random(seed)
    teams = ["A", "B", "C", "D", "E", "F"]
    attack = {"A": 2.0, "B": 1.0, "C": 1.0, "D": 1.0, "E": 1.0, "F": 1.0}
    defence = {"A": 1.0, "B": 2.0, "C": 1.0, "D": 1.0, "E": 1.0, "F": 1.0}
    closing = {"1x2": {"1": 0.4, "X": 0.3, "2": 0.3}, "totals": {"O2.5": 0.5, "U2.5": 0.5}}
    out, start = [], date(2024, 8, 1)
    for r in range(n_rounds):
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                home, away = (h, a) if r % 2 else (a, h)
                mh, ma = 5.0 * attack[home] * defence[away], 4.0 * attack[away] * defence[home]
                out.append(MatchResult(league, start + timedelta(days=7 * r), home, away, 1, 1, closing=closing,
                                       home_corners=_poisson(rng, mh), away_corners=_poisson(rng, ma)))
    return out


def test_fit_recovers_team_ratios_from_match_results():
    fitted = CornerModel(effect=FLAT, half_life_days=10_000, prior_strength=2.0).fit(_results(), date(2026, 1, 1))
    r = fitted.ratios["X1"]
    assert r.attack["A"] / r.attack["C"] == pytest.approx(2.0, rel=0.12)
    assert r.defence["B"] / r.defence["C"] == pytest.approx(2.0, rel=0.12)
    mh, ma = fitted.expected("C", "D", 0.4, 0.3, 0.5)
    assert mh == pytest.approx(5.0, rel=0.15) and ma == pytest.approx(4.0, rel=0.15)
    strong = fitted.predict("A", "B", 0.4, 0.3, 0.5)  # A ataca o dobro e B concede o dobro
    assert strong.expected_home > 3 * mh
    assert strong.probability("corners_home", "O9.5") > fitted.predict("C", "D", 0.4, 0.3, 0.5).probability(
        "corners_home", "O9.5")


def test_fit_ignores_games_on_or_after_the_day_and_unknown_team_is_neutral():
    results = _results(n_rounds=4)
    day = results[len(results) // 2].day
    fitted = CornerModel(effect=FLAT).fit(results, day)
    assert fitted.ratios["X1"].games == sum(1 for r in results if r.day < day) == fitted.games
    assert not fitted.knows("Promoted") and fitted.knows("A") and fitted.knows("A", "X1")
    mh, ma = fitted.expected("Promoted", "Other", 0.4, 0.3, 0.5)
    r = fitted.ratios["X1"]
    assert mh == pytest.approx(5.0 * r.base_home) and ma == pytest.approx(4.0 * r.base_away)


def test_games_without_corners_or_closing_prices_are_left_out():
    complete = _results(n_rounds=2)
    without = [MatchResult("X1", date(2025, 1, 1), "A", "B", 1, 0, closing=complete[0].closing),
               MatchResult("X1", date(2025, 1, 1), "A", "B", 1, 0, home_corners=5, away_corners=4),
               MatchResult("X1", date(2025, 1, 1), "A", "B", 1, 0, closing={"1x2": {"1": 0.5, "X": 0.3, "2": 0.2}},
                           home_corners=5, away_corners=4)]
    assert all(CornerGame.from_result(r) is None for r in without)
    fitted = CornerModel(effect=FLAT).fit(complete + without, date(2026, 1, 1))
    assert fitted.games == len(complete)
    assert CornerModel().fit(without, date(2026, 1, 1)).games == 0


def test_prior_shrinks_ratios_towards_one():
    results = _results(n_rounds=2)
    loose = CornerModel(effect=FLAT, prior_strength=0.5).fit(results, date(2026, 1, 1)).ratios["X1"]
    tight = CornerModel(effect=FLAT, prior_strength=500.0).fit(results, date(2026, 1, 1)).ratios["X1"]
    assert abs(math.log(tight.attack["A"])) < abs(math.log(loose.attack["A"]))


def test_league_is_found_from_the_teams():
    fitted = CornerModel(effect=FLAT).fit(_results(n_rounds=2) + _results(n_rounds=2, league="X2"), date(2026, 1, 1))
    assert fitted.league_of("A", "B") in ("X1", "X2") and fitted.league_of("Nobody", "Else") is None
    single = CornerModel(effect=FLAT).fit(_results(n_rounds=2), date(2026, 1, 1))
    assert single.league_of("Nobody", "Else") == "X1"


# ---------- paridade com o protótipo ----------

def test_port_matches_the_research_prototype_on_real_games():
    parity = json.loads((FIXTURES / "corner_model_parity.json").read_text())
    results = parse_results((FIXTURES / "P1_head.csv").read_text(encoding="utf-8-sig"), "P1")
    assert sum(CornerGame.from_result(r) is not None for r in results) == parity["games"]
    for case in parity["cases"]:
        fitted = CornerModel(prior_strength=case["prior_strength"]).fit(results, date(2026, 9, 10))
        assert fitted.ratios["P1"].base_home == pytest.approx(case["base_home"], rel=1e-9)
        f = fitted.predict(case["home"], case["away"], case["p_home"], case["p_away"], case["p_over25"])
        assert f.expected_home == pytest.approx(case["expected_home"], rel=1e-9)
        assert f.expected_away == pytest.approx(case["expected_away"], rel=1e-9)
        for name, expected in case["probabilities"].items():
            market, _, key = name.partition("|")
            assert f.probability(market, key) == pytest.approx(expected, abs=1e-9), name
