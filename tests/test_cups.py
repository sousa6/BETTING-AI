"""Testes das taças: apostas só contra a Pinnacle, jogos sem preço, créditos e liquidação aos 90 minutos. Sem rede."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest
from test_decisions import NOW, FakeNews, FakeResults, Recorder, ScriptedLLM
from test_evening import FakeScores, espn_event
from test_sharp import Book, FakeReference, named

from betai.analyst import BetAnalyst
from betai.config import League, ModelSettings, Settings, StakeSettings, load_settings
from betai.markets import MarketBook, Selection
from betai.model import PoissonModel
from betai.names import TeamMatcher
from betai.payload import build_payload
from betai.pipeline import DailyAnalysis
from betai.report import plain
from betai.scores import EspnScores, FinalScore
from betai.sharp import PinnacleOdds, SharpLine
from betai.tracker import PickHistory, StateStore
from betai.value import ValueFinder

KICKOFF = NOW + timedelta(hours=10)
SPAIN = "soccer_spain_copa_del_rey"
KING = League("Taça do Rei", "ES-TACA", 47, "es-ES", odds_api_sport=SPAIN, espn_league="esp.copa_del_rey", cup=True)
PORTUGAL = League("Taça de Portugal", "PT-TACA", 138, "pt-PT", espn_league="por.taca.portugal", cup=True)
LINES = {SPAIN: [SharpLine(KICKOFF, "Girona", "Alavés", {"1": 0.40, "X": 0.29, "2": 0.31}, {2.5: {"O": 0.5, "U": 0.5}}),
                 SharpLine(KICKOFF, "Mirandés", "Deportivo La Coruña", {"1": 0.25, "X": 0.27, "2": 0.48})]}
GIRONA = named("Betano", "Girona FC", "Deportivo Alavés", (2.70, 3.2, 2.9))      # o 1 vale +8%
MIRANDES = named("Betano", "CD Mirandés", "Deportivo La Coruña", (3.6, 3.4, 1.9))  # tudo negativo
VIANENSE = named("Betano", "SC Vianense", "Mafra", (2.45, 2.9, 2.3))


class CupReference(FakeReference):
    """Referência falsa que também diz se a competição tem jogos na janela."""

    def __init__(self, lines, games=True):
        super().__init__(lines)
        self.games = games

    def has_games(self, sport, start, end):
        return self.games


def cup_analysis(tmp_path, cups, events, reference=None, books=()):
    """Execução diária só com taças (sem campeonatos)."""
    settings = Settings(leagues=(), cups=cups, model=ModelSettings(), stake=StakeSettings(), bankroll_eur=100,
                        state_path=tmp_path / "state.json")
    store, notifier, house = StateStore(settings.state_path), Recorder(), Book("Betano", events)
    house.markets = lambda event: list(books)
    house.corner_markets = lambda event: []
    llm = ScriptedLLM({"verdict": "confirm", "summary": "ok", "risks": []})
    daily = DailyAnalysis(settings, FakeResults([]), [house],
                          TeamMatcher(store.team_names, ScriptedLLM({"mapping": {"Deportivo Alavés": "Alavés"}})),
                          PoissonModel(), ValueFinder(settings.stake), FakeNews(), BetAnalyst(llm), notifier, store,
                          reference=reference or CupReference(LINES))
    return daily, notifier, store


def test_a_cup_bet_comes_from_the_pinnacle_price_without_any_model(tmp_path):
    daily, notifier, store = cup_analysis(tmp_path, (KING,), {47: [GIRONA, MIRANDES]})
    assert daily.run(NOW) is True
    (pick,) = store.picks  # o Mirandés não tem valor: nem como complemento
    assert (pick["league"], pick["home"], pick["away"], pick["selection"]) == ("ES-TACA", "Girona", "Alavés", "1")
    assert pick["edge"] == pytest.approx(0.40 * 2.70 - 1) and pick["reference_probability"] == 0.40
    text = plain("\n".join(notifier.sent[0]))
    assert "🏆 Taça do Rei" in text and "conta o resultado aos 90 minutos" in text and "2 jogos analisados" in text


def test_cup_games_already_picked_are_not_repeated(tmp_path):
    daily, _, store = cup_analysis(tmp_path, (KING,), {47: [GIRONA]})
    assert daily.run(NOW) is True and daily.run(NOW + timedelta(hours=1), force=True) is True
    assert len(store.picks) == 1


def test_cups_use_the_markets_derived_from_the_pinnacle_price(tmp_path):
    book = MarketBook("home_totals", (Selection("home_totals", "O1.5", "Girona FC: mais de 1,5 golos", 2.70),
                                      Selection("home_totals", "U1.5", "Girona FC: menos de 1,5 golos", 1.4)))
    daily, _, store = cup_analysis(tmp_path, (KING,), {47: [GIRONA]}, books=(book,))
    assert daily.run(NOW) is True
    assert [(p["market"], p["selection"]) for p in store.picks] == [("home_totals", "O1.5")]  # mais valor do que o 1


def test_cup_games_without_a_pinnacle_price_are_counted_but_never_bet(tmp_path):
    daily, notifier, store = cup_analysis(tmp_path, (PORTUGAL,), {138: [VIANENSE]})
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    assert store.picks == [] and "Só há jogos de taça sem preço da Pinnacle" in text
    assert "Taça de Portugal: 1 jogo(s) sem preço da Pinnacle" in text and "Não há jogos das competições" not in text


def test_a_cup_without_games_costs_no_odds_request(tmp_path):
    reference = CupReference(LINES, games=False)
    daily, _, store = cup_analysis(tmp_path, (KING,), {47: [GIRONA]}, reference)
    assert daily.run(NOW) is True
    assert reference.calls == [] and store.picks == []


@pytest.mark.parametrize(("status", "payload", "expected"), [(200, [], False), (200, [{"id": "1"}], True),
                                                              (500, None, True)])
def test_has_games_asks_the_free_endpoint_and_assumes_games_on_failure(status, payload, expected):
    class Session:
        def get(self, url, params=None, timeout=None):
            self.url, self.params = url, params
            return type("R", (), {"status_code": status, "json": lambda s: payload})()

    session = Session()
    assert PinnacleOdds(session, "k").has_games(SPAIN, NOW, NOW + timedelta(hours=24)) is expected
    assert session.url.endswith(f"/{SPAIN}/events") and session.params["commenceTimeFrom"].endswith("Z")


def test_the_llm_gets_the_cup_note_and_no_model_numbers(tmp_path):
    daily, _, _ = cup_analysis(tmp_path, (KING,), {47: [GIRONA]})
    (bet,) = daily._scan_cup(KING, (NOW, NOW + timedelta(hours=24))).candidates
    payload = build_payload(bet, [], {})
    assert "90 minutos" in payload["cup"]["note"] and payload["probability_source"] == "pinnacle"
    assert "model_probability_pct" not in payload and "model_expected_goals" not in payload


# ---------- liquidação ----------

class PeriodSession:
    """Resumo da ESPN com os golos por parte (Cartagena 4-3 Elche: 3-3 aos 90 minutos, 4-3 no prolongamento)."""

    def __init__(self, home=(1, 2, 0, 1), away=(3, 0, 0, 0)):
        self.sides = [{"homeAway": side, "linescores": [{"displayValue": str(g)} for g in goals]}
                      for side, goals in (("home", home), ("away", away))]

    def get(self, url, params=None, timeout=None):
        data = {"header": {"competitions": [{"competitors": self.sides}]}}
        return type("R", (), {"raise_for_status": lambda s: None, "json": lambda s: data})()


def cup_pick(market="1x2", selection="X"):
    return {"date": "2026-12-11", "league": "ES-TACA", "home": "Cartagena", "away": "Elche",
            "match": "Cartagena - Elche", "market": market, "selection": selection, "odds": 3.0, "stake": 0.01,
            "status": "pending", "profit": 0.0, "kickoff": "2026-12-11T20:00:00+00:00"}


def settle(picks, session):
    kickoff = datetime(2026, 12, 11, 20, tzinfo=UTC)
    final = FinalScore(kickoff, "Cartagena", "Elche", 4, 3, True, "1", extra_time=True)
    scores = FakeScores({("esp.copa_del_rey", date(2026, 12, 11)): [final]})
    scores.session = session
    return PickHistory(picks).settle_live(scores, {"ES-TACA": "esp.copa_del_rey"}, kickoff + timedelta(hours=3))


def test_a_game_with_extra_time_is_settled_with_the_score_after_90_minutes():
    picks = [cup_pick("1x2", "X"), cup_pick("1x2", "1"), cup_pick("totals", "O6.5")]
    assert settle(picks, PeriodSession()) == 3
    assert [p["status"] for p in picks] == ["won", "lost", "lost"] and picks[0]["score"] == "3-3"


def test_without_the_goals_by_period_the_bet_waits():
    picks = [cup_pick()]
    assert settle(picks, PeriodSession(home=(1,), away=(3,))) == 0 and picks[0]["status"] == "pending"


@pytest.mark.parametrize(("name", "extra"), [("STATUS_FULL_TIME", False), ("STATUS_FINAL_AET", True),
                                             ("STATUS_FINAL_PEN", True)])
def test_the_scoreboard_marks_games_decided_after_90_minutes(name, extra):
    game = espn_event("A", "B", 1, 1)
    game["competitions"][0]["status"]["type"]["name"] = name
    assert EspnScores.parse({"events": [game]})[0].extra_time is extra


# ---------- configuração ----------

def test_the_project_config_has_cups_with_unique_codes_and_a_scoreboard():
    settings = load_settings(Path(__file__).resolve().parents[1])
    codes = [c.code for c in settings.competitions]
    assert len(codes) == len(set(codes)) and {"PT-TACA", "ES-TACA", "EN-EFL", "IT-TACA"} <= set(codes)
    assert all(c.cup and c.espn_league for c in settings.cups) and not any(lg.cup for lg in settings.leagues)
    assert settings.espn_leagues["ES-TACA"] == "esp.copa_del_rey"
