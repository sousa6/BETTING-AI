"""Ligas sem histórico (market_leagues): apostas só contra a Pinnacle, sem regras de taça. Sem rede."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from test_cups import GIRONA, KING, LINES, SPAIN, CupReference, cup_analysis
from test_decisions import NOW
from test_evening import FakeScores, score

from betai.config import League, load_settings
from betai.payload import build_payload

LIGA = League("Liga X", "X1", 47, odds_api_sport=SPAIN, history=False)
KICKOFF = datetime(2026, 12, 16, 16, tzinfo=UTC)


def test_the_config_has_the_saudi_league_without_model():
    settings = load_settings(Path(__file__).parents[1])
    (saudi,) = [c for c in settings.competitions if c.code == "SA1"]
    assert not saudi.has_model and not saudi.cup and saudi.odds_api_sport and saudi.betano_path
    assert settings.espn_leagues["SA1"] == "ksa.1"
    assert all(c.has_model for c in settings.leagues) and not any(c.has_model for c in settings.cups)
    assert not KING.has_model


def test_a_league_without_history_bets_against_pinnacle_and_is_not_called_a_cup(tmp_path):
    daily, notifier, _ = cup_analysis(tmp_path, (LIGA,), {47: [GIRONA]}, CupReference(LINES))
    (bet,) = daily._scan_market(LIGA, (NOW, NOW + timedelta(hours=24))).candidates
    payload = build_payload(bet, [], {})
    assert "cup" not in payload and "Pinnacle" in payload["no_model"]["note"]
    assert "model_probability_pct" not in payload
    daily.run(NOW, force=True, persist=False, mode="morning")
    text = "\n".join(notifier.sent[0])
    assert "Girona" in text and "90 minutos" not in text


@pytest.mark.parametrize(("bet", "other"), [
    (("Al-Fayha FC", "Al-Nassr FC"), ("Al Fateh", "Al Kholood")),
    (("Real Sociedad", "Real Betis"), ("Real Madrid", "Real Oviedo"))])
def test_a_finished_game_with_similar_names_does_not_settle_a_running_one(bet, other):
    names = [n.replace("-", " ").removesuffix(" FC") for n in bet]
    running, finished = score(*names, 0, 0, KICKOFF, completed=False), score(*other, 2, 1, KICKOFF)
    scores = FakeScores({("l", KICKOFF.date()): [finished, running]})
    assert scores.find("l", KICKOFF, [bet[0]], [bet[1]]) is None
    done = FakeScores({("l", KICKOFF.date()): [finished, score(*names, 1, 3, KICKOFF)]})
    assert done.find("l", KICKOFF, [bet[0]], [bet[1]]).away_goals == 3
