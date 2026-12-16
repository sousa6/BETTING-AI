"""Testes das regras de valor dos cantos (value.py) e da previsão de cantos nas probabilidades do jogo
(Probabilities.corners): sem o preço de cantos da Pinnacle, uma seleção de cantos nunca é aposta. Sem rede."""

from __future__ import annotations

import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from test_decisions import event, probs

from betai.config import StakeSettings, load_settings
from betai.corner_markets import handicap_book, one_x_two_book, over_under_book
from betai.corner_model import forecast
from betai.model import Probabilities, score_matrix
from betai.value import ValueFinder

FORECAST = forecast(5.4, 4.3, 75.13, 13.82)
TOTALS = [over_under_book("corners_total", 8.5, 1.45, 2.55), over_under_book("corners_total", 9.5, 2.0, 1.70),
          over_under_book("corners_total", 10.5, 2.5, 1.45)]
BOOKS = TOTALS + [over_under_book("corners_home", 4.5, 1.6, 2.1, "FC Porto"),
                  one_x_two_book("FC Porto", "CD Tondela", (1.6, 9.0, 2.6)),
                  handicap_book("FC Porto", "CD Tondela", -1.5, 2.2, 1.6)]


def with_corners(prediction: Probabilities) -> Probabilities:
    return replace(prediction, corners=FORECAST)


def pinnacle_reference(fair: dict | None = None) -> Probabilities:
    """Referência da Pinnacle com o 1X2 e, se dados, os preços de cantos em `exact`."""
    exact = {("1x2", "1"): 0.45, ("1x2", "X"): 0.28, ("1x2", "2"): 0.27, **(fair or {})}
    return replace(probs(0.45, 0.28, 0.27), exact=exact)


# ---------- probabilidades ----------

def test_corner_markets_never_use_the_goals_matrix():
    goals = Probabilities(0.5, 0.3, 0.2, 0.6, 0.5, 1.6, 1.0, full_time=score_matrix(1.6, 1.0, -0.08, 10))
    assert goals.probability("corners_total", "O9.5") is None
    assert with_corners(goals).probability("corners_total", "O9.5") == FORECAST.probability("corners_total", "O9.5")
    priced = replace(goals, exact={("corners_total", "O9.5"): 0.61})
    assert with_corners(priced).probability("corners_total", "O9.5") == 0.61  # o preço da Pinnacle prevalece


# ---------- regras de valor ----------

def corner_bet(finder, fair=None, books=None, relaxed=False, odds=(1.01, 30, 50)):
    return finder.best_bet("Liga", "P1", event(odds=odds), "A", "B", with_corners(probs(0.45, 0.28, 0.27)), relaxed,
                           books or TOTALS, pinnacle_reference(fair))


def test_without_the_pinnacle_corner_price_a_corner_selection_is_never_a_bet():
    finder = ValueFinder(StakeSettings(min_probability=0.0, max_odds=10, high_probability=0.5,
                                       high_probability_min_odds=1.01))
    generous = [over_under_book("corners_total", 9.5, 3.5, 3.5)]  # o modelo daria +60% de valor aparente
    assert corner_bet(finder, books=generous) is None
    assert corner_bet(finder, books=generous, relaxed=True) is None  # nem como complemento
    assert finder.high_probability("Liga", "P1", event(odds=(1.01, 30, 50)), "A", "B",
                                   with_corners(probs(0.45, 0.28, 0.27)), generous, pinnacle_reference()) is None
    assert finder.best_bet("Liga", "P1", event(odds=(1.01, 30, 50)), "A", "B", with_corners(probs(0.45, 0.28, 0.27)),
                           False, generous, None) is None  # nem sem referência nenhuma


def test_with_the_pinnacle_corner_price_the_value_is_measured_against_it():
    finder = ValueFinder(StakeSettings(min_probability=0.0))
    fair = {("corners_total", "O9.5"): 0.54, ("corners_total", "U9.5"): 0.46}
    bet = corner_bet(finder, fair)
    assert bet is not None and (bet.market, bet.selection) == ("corners_total", "O9.5")
    assert bet.probability == bet.reference_probability == 0.54 and bet.edge == pytest.approx(0.08)
    assert bet.required_edge == 0.03 and bet.label == "Mais de 9,5 cantos"
    assert bet.model_probability == pytest.approx(FORECAST.probability("corners_total", "O9.5"))
    assert not finder.derived(TOTALS[1].selections[0], pinnacle_reference(fair))


@pytest.mark.parametrize(("probability", "has_bet"), [
    (0.51, False),   # +2%: chegava no resultado final, não nos cantos (mínimo 3%)
    (0.52, True),    # +4%
    (0.575, True),   # +15%
    (0.58, False),   # +16%: valor grande demais (linha mal emparelhada ou preço velho)
])
def test_corner_value_needs_the_corner_minimum_and_refuses_too_good_values(probability, has_bet):
    finder = ValueFinder(StakeSettings(min_probability=0.0, min_edge=0.02))
    bet = corner_bet(finder, {("corners_total", "O9.5"): probability, ("corners_total", "U9.5"): 1 - probability})
    assert (bet is not None and bet.market == "corners_total") is has_bet


def test_priced_corner_selections_can_complete_the_day_and_enter_the_high_probability_list():
    finder = ValueFinder(StakeSettings(min_probability=0.0))
    fair = {("corners_total", "O8.5"): 0.70, ("corners_total", "U8.5"): 0.30}  # 1,45 × 0,70: +1,5%
    filler = corner_bet(finder, fair, relaxed=True)
    assert filler is not None and filler.filler and filler.market == "corners_total"
    likely = finder.high_probability("Liga", "P1", event(odds=(1.01, 30, 50)), "A", "B",
                                     with_corners(probs(0.45, 0.28, 0.27)), TOTALS, pinnacle_reference(fair))
    assert likely is not None and likely.selection == "O8.5" and likely.probability == 0.70


# ---------- configuração ----------

def test_corner_settings_are_read_from_the_config_file_with_safe_defaults(tmp_path):
    shutil.copy(Path(__file__).parent.parent / "config.yaml", tmp_path / "config.yaml")
    cfg = load_settings(tmp_path)
    assert cfg.corners_enabled is True and cfg.corners_reference_games == 3
    assert cfg.corners_reference_markets == ("alternate_totals_corners",) and cfg.corners_screen_edge == 0.0
    assert cfg.stake.corners_min_edge == 0.03 and cfg.odds_api_low_credits == 60
    (tmp_path / "config.yaml").write_text("corners_enabled: false\ncorners_reference_games: 1\n"
                                          "corners_reference_markets: [alternate_totals_corners, "
                                          "alternate_spreads_corners]\ncorners_screen_edge: -0.02\n"
                                          "stake: {corners_min_edge: 0.05}\n", encoding="utf-8")
    custom = load_settings(tmp_path)
    assert (custom.corners_enabled, custom.corners_reference_games, custom.corners_screen_edge) == (False, 1, -0.02)
    assert custom.corners_reference_markets == ("alternate_totals_corners", "alternate_spreads_corners")
    assert custom.stake.corners_min_edge == 0.05
    (tmp_path / "config.yaml").write_text("corners_reference_markets: []\n", encoding="utf-8")
    assert load_settings(tmp_path).corners_reference_markets == ()  # nenhum mercado: nunca pede a Pinnacle
