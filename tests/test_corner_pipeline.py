"""Testes dos cantos na execução: contexto e escolha dos jogos para a Pinnacle (corner_screen.py) e a execução
diária com cantos (pipeline.py). Sem rede."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta

import pytest
from test_corner_value import BOOKS, FORECAST, TOTALS, corner_bet, pinnacle_reference, with_corners
from test_decisions import NOW, FakeNews, FakeResults, Recorder, ScriptedLLM, event, probs, season
from test_sharp import FakeReference

from betai.analyst import BetAnalyst
from betai.bookmakers import Bookmaker, BookmakerUnavailable, OddsEvent
from betai.config import League, ModelSettings, Settings, StakeSettings
from betai.corner_markets import over_under_book
from betai.corner_screen import CornerDesk, CornerGame, corner_context
from betai.model import PoissonModel
from betai.names import TeamMatcher
from betai.pipeline import DailyAnalysis
from betai.report import ReportBuilder, plain
from betai.sharp import SharpLine
from betai.tracker import StateStore
from betai.value import ValueFinder

# ---------- contexto e escolha ----------

def test_corner_context_is_compact_and_says_where_the_fair_odds_come_from():
    info = corner_context(FORECAST, BOOKS, None, "FC Porto", "CD Tondela")
    assert (info["expected_home"], info["expected_away"], info["expected_total"]) == (5.4, 4.3, 9.7)
    assert info["source"] == "corners_model" and "só informação" in info["label"]
    assert info["label"].startswith("Cantos esperados 5,4 – 4,3 (FC Porto – CD Tondela), total 9,7")
    assert [line["market"] for line in info["lines"]] == ["Cantos", "Cantos da equipa da casa", "Mais cantos",
                                                          "Handicap de cantos"]
    total = info["lines"][0]
    assert total["selections"][0]["selection"] == "Mais de 9,5 cantos" and total["selections"][0]["betclic_odds"] == 2
    assert total["margin_pct"] == pytest.approx(100 * (1 / 2.0 + 1 / 1.7 - 1), abs=0.05)
    assert total["selections"][0]["fair_odds"] == round(FORECAST.fair_odds("corners_total", "O9.5"), 2)
    json.dumps(info)  # vai para o LLM tal como está
    priced = corner_context(FORECAST, BOOKS, {("corners_total", "O10.5"): 0.4, ("corners_total", "U10.5"): 0.6})
    line = priced["lines"][0]
    assert priced["source"] == line["source"] == "pinnacle" and "Pinnacle" in priced["label"]
    assert line["selections"][0]["selection"] == "Mais de 10,5 cantos"  # a linha principal entre as da Pinnacle
    assert line["selections"][0]["fair_odds"] == 2.5 and priced["lines"][1]["source"] == "corners_model"
    assert corner_context(FORECAST, [])["lines"] == []


def settings(**over) -> Settings:
    league = League("Liga Portugal", "P1", 32, "pt-PT", odds_api_sport="soccer_portugal_primeira_liga")
    return Settings(leagues=(league,), model=ModelSettings(), stake=StakeSettings(min_edge=0.02, min_picks=0),
                    bankroll_eur=100, **over)


def game(edge, event_id="ev", reference=True, league=None) -> CornerGame:
    league = league or settings().leagues[0]
    return CornerGame(league, event(), "A", "B", with_corners(probs(0.45, 0.28, 0.27)),
                      pinnacle_reference() if reference else None, TOTALS, {}, {}, event_id, edge)


def test_apparent_edge_looks_only_at_markets_the_pinnacle_can_price_and_at_playable_odds():
    desk = CornerDesk(settings())
    prediction = with_corners(probs(0.45, 0.28, 0.27))
    expected = max(s.odds * FORECAST.probability(s.market, s.key) - 1 for b in TOTALS for s in b.selections)
    assert desk.apparent_edge(BOOKS, prediction) == pytest.approx(expected)
    assert desk.apparent_edge([b for b in BOOKS if b.market != "corners_total"], prediction) is None
    wide = CornerDesk(settings(corners_reference_markets=("alternate_totals_corners", "alternate_spreads_corners")))
    assert wide.apparent_edge(BOOKS[-1:], prediction) is not None
    assert desk.apparent_edge([over_under_book("corners_total", 15.5, 9.0, 1.02)], prediction) is None  # fora


def test_choose_takes_the_best_games_above_the_screen_with_an_event_id_and_a_reference():
    desk = CornerDesk(settings(corners_reference_games=2, corners_screen_edge=0.0))
    games = [game(0.05, "a"), game(-0.01, "b"), game(0.20, "c"), game(0.10, "d"), game(0.30, None),
             game(0.40, "e", reference=False), game(0.50, "f", league=League("Sem API", "P1", 32))]
    assert [g.event_id for g in desk.choose(games)] == ["c", "d"]
    assert CornerDesk(settings(corners_reference_games=0)).choose(games) == []


class FakeCorners:
    """Fonte falsa dos cantos da Pinnacle (preços por jogo): conta os pedidos e gasta 1 crédito por pedido."""

    def __init__(self, by_event, remaining=None):
        self.by_event, self.remaining, self.calls = by_event, remaining, []

    def fetch(self, sport, event_id, markets, now=None):
        self.calls.append((sport, event_id, tuple(markets)))
        if self.remaining is not None:
            self.remaining -= 1
        return self.by_event.get(event_id, {})


def test_price_stops_when_credits_run_low_and_merges_the_corner_prices():
    fair = {("corners_total", "O9.5"): 0.54, ("corners_total", "U9.5"): 0.46}
    pinnacle = FakeCorners(dict.fromkeys("abc", fair), remaining=61)
    desk = CornerDesk(settings(odds_api_low_credits=60), pinnacle)
    warnings: list[str] = []
    priced = desk.price([game(0.3, "a"), game(0.2, "b"), game(0.1, "c")], lambda: pinnacle.remaining, warnings)
    assert [g.event_id for g, _ in priced] == ["a", "b"] and len(pinnacle.calls) == 2  # com 60 ainda pede
    assert warnings == ["Cantos: sem o preço da Pinnacle (restam 59 créditos da The Odds API)"]
    first, reference = priced[0]
    assert reference.exact[("corners_total", "O9.5")] == 0.54 and reference.exact[("1x2", "1")] == 0.45
    assert first.info["source"] == "pinnacle"
    assert pinnacle.calls[0] == ("soccer_portugal_primeira_liga", "a", ("alternate_totals_corners",))
    empty = FakeCorners({})
    assert CornerDesk(settings(), empty).price([game(0.3)], lambda: None, []) == [] and len(empty.calls) == 1
    assert CornerDesk(settings(), None).price([game(0.3)], lambda: None, []) == []


# ---------- execução diária ----------

CLOSING = {"1x2": {"1": 0.45, "X": 0.28, "2": 0.27}, "totals": {"O2.5": 0.52, "U2.5": 0.48}}


class CornerBook(Bookmaker):
    """Casa falsa com odds 1X2 e livros de cantos por jogo; conta os pedidos de cantos."""

    name = "Betclic"

    def __init__(self, events, corners):
        self.events, self.corners, self.corner_calls = events, corners, []

    def fetch(self, competition_id):
        return self.events.get(competition_id, [])

    def markets(self, event):
        return []

    def corner_markets(self, event):
        self.corner_calls.append((event.home, event.away))
        return self.corners.get((event.home, event.away), [])


def corner_analysis(tmp_path, corners_reference, remaining=400, **over):
    """Execução com cantos: Porto – Tondela e Braga – Rio Ave na Betclic, com o preço 1X2 da Pinnacle."""
    events = {32: [event("FC Porto", "CD Tondela", (2.2, 3.4, 3.5)),
                   event("SC Braga", "Rio Ave FC", (2.2, 3.4, 3.5), hours=12)]}
    corners = {("FC Porto", "CD Tondela"): BOOKS,  # odds generosas: maior valor aparente
               ("SC Braga", "Rio Ave FC"): [over_under_book("corners_total", 9.5, 1.45, 1.6)]}
    lines = [SharpLine(NOW + timedelta(hours=10), "Porto", "Tondela", {"1": 0.43, "X": 0.28, "2": 0.29},
                       event_id="ev-porto"),
             SharpLine(NOW + timedelta(hours=12), "Braga", "Rio Ave", {"1": 0.43, "X": 0.28, "2": 0.29},
                       event_id="ev-braga")]
    cfg = replace(settings(**over), state_path=tmp_path / "state.json")
    results = [replace(r, closing=CLOSING, home_corners=6 if r.home == "Porto" else 5, away_corners=4)
               for r in season("P1", "Porto", "Tondela", ["Braga", "Rio Ave"])]
    store = StateStore(cfg.state_path)
    llm = ScriptedLLM({"verdict": "confirm", "why": "ok", "risks": [], "news_points": []})
    book, notifier = CornerBook(events, corners), Recorder()
    matcher = TeamMatcher(store.team_names, ScriptedLLM({"mapping": {}}))
    daily = DailyAnalysis(cfg, FakeResults(results), [book], matcher,
                          PoissonModel(), ValueFinder(cfg.stake), FakeNews(), BetAnalyst(llm), notifier, store,
                          reference=FakeReference({"soccer_portugal_primeira_liga": lines}, remaining),
                          corner_reference=corners_reference)
    return daily, notifier, store, book, llm


PORTO_FAIR = {"ev-porto": {("corners_total", "O9.5"): 0.54, ("corners_total", "U9.5"): 0.46}}


def test_a_corner_value_bet_appears_only_with_the_pinnacle_corner_price(tmp_path):
    pinnacle = FakeCorners(PORTO_FAIR)
    daily, notifier, store, book, llm = corner_analysis(tmp_path, pinnacle, corners_screen_edge=-1.0)
    assert daily.run(NOW) is True
    assert sorted(book.corner_calls) == [("FC Porto", "CD Tondela"), ("SC Braga", "Rio Ave FC")]
    assert len(pinnacle.calls) == 2  # os 2 jogos passam a triagem (-100%) e cabem nos 3 por execução
    text = plain("\n".join(notifier.sent[0]))
    assert "🎯 Mais de 9,5 cantos · odd 2,00" in text and "Odd justa 1,85 (Pinnacle sem margem)" in text
    assert "aposta só a 1,91 ou mais" in text  # (1 + 3%) / 0,54
    (pick,) = [p for p in store.picks if p["market"] == "corners_total"]
    assert (pick["selection"], pick["selection_label"], pick["reference_probability"]) == (
        "O9.5", "Mais de 9,5 cantos", 0.54)
    assert pick["edge"] == pytest.approx(0.08)
    prompt = next(user for _, user in llm.prompts if "Mais de 9,5 cantos" in user)
    assert '"market": "Cantos"' in prompt and "Cantos esperados" in prompt and '"source": "pinnacle"' in prompt

    assert "🚩 Cantos: 2 jogos com cantos na Betclic" in text
    assert "2 com valor aparente, 1 comparado com a Pinnacle: 1 aposta de cantos." in text  # o outro sem preço

    without, notifier2, store2, _, _ = corner_analysis(tmp_path / "sem", None, corners_screen_edge=-1.0)
    assert without.run(NOW) is True
    assert not [p for p in store2.picks if p["market"].startswith("corners")]
    bets = [line for line in plain("\n".join(notifier2.sent[0])).splitlines() if line.startswith("🎯 ")]
    assert bets and not [line for line in bets if "cantos" in line]


def test_no_credits_are_spent_when_the_screen_finds_nothing_or_credits_are_low(tmp_path):
    picky = FakeCorners(PORTO_FAIR)
    daily, _, store, book, _ = corner_analysis(tmp_path, picky, corners_screen_edge=5.0)
    daily.run(NOW)
    assert picky.calls == [] and book.corner_calls  # leu os cantos da Betclic, não pediu a Pinnacle
    assert "nenhuma linha com valor aparente pelo nosso modelo: sem apostas de cantos." in plain(
        "\n".join(daily.notifier.sent[0]))
    poor = FakeCorners(PORTO_FAIR)
    daily, notifier, _, _, _ = corner_analysis(tmp_path / "pobre", poor, remaining=40, corners_screen_edge=-1.0)
    daily.run(NOW)
    assert poor.calls == []
    assert "Cantos: sem o preço da Pinnacle (restam 40 créditos da The Odds API)" in plain("\n".join(notifier.sent[0]))


def test_only_the_top_games_of_the_run_are_priced(tmp_path):
    pinnacle = FakeCorners(PORTO_FAIR)
    daily, _, _, _, _ = corner_analysis(tmp_path, pinnacle, corners_screen_edge=-1.0, corners_reference_games=1)
    daily.run(NOW)
    assert [call[1] for call in pinnacle.calls] == ["ev-porto"]  # o de maior valor aparente


def test_corners_can_be_switched_off(tmp_path):
    pinnacle = FakeCorners(PORTO_FAIR)
    daily, _, store, book, _ = corner_analysis(tmp_path, pinnacle, corners_enabled=False, corners_screen_edge=-1.0)
    daily.run(NOW)
    assert book.corner_calls == [] and pinnacle.calls == []
    assert not [p for p in store.picks if p["market"].startswith("corners")]


def test_every_analysed_game_carries_the_corner_context(tmp_path):
    daily, _, _, _, _ = corner_analysis(tmp_path, None)
    league = daily.settings.leagues[0]
    window = (NOW, NOW + timedelta(hours=24))
    scan = daily._scan(league, window, NOW.date())
    assert {(g.home, g.away) for g in scan.corners} == {("Porto", "Tondela"), ("Braga", "Rio Ave")}
    porto = next(g for g in scan.corners if g.home == "Porto")
    assert porto.event_id == "ev-porto" and porto.edge is not None and porto.prediction.corners is not None
    assert porto.context["corners"] is porto.info and porto.info["source"] == "corners_model"
    assert porto.info["expected_home"] > porto.info["expected_away"]  # o Porto ganha mais cantos nos dados


def test_the_fallback_explanation_talks_about_corners():
    finder = ValueFinder(StakeSettings(min_probability=0.0))
    bet = corner_bet(finder, {("corners_total", "O9.5"): 0.54, ("corners_total", "U9.5"): 0.46})
    bet.context = {"corners": corner_context(FORECAST, TOTALS)}
    why = ReportBuilder.explain(bet)
    assert why.startswith("Esperamos 5,4 – 4,3 cantos") and "A Pinnacle" in why and "golos" not in why


def test_the_evening_line_shows_the_corners():
    pick = {"match": "A - B", "status": "won", "score": "2-1", "corners": "7-4", "market": "corners_total",
            "selection": "O9.5",
            "selection_label": "Mais de 9,5 cantos", "odds": 2.0, "profit": 0.01}
    assert "A 2-1 B (cantos 7-4)" in plain(ReportBuilder().pick_line(pick))


def test_events_from_other_bookmakers_share_the_corner_context(tmp_path):
    daily, _, _, book, _ = corner_analysis(tmp_path, None)
    league = daily.settings.leagues[0]
    betano = OddsEvent("Betano", NOW + timedelta(hours=10), "Porto", "Tondela", {"1": 2.3, "X": 3.4, "2": 3.4},
                       "https://www.betano.pt/x")

    class Betano(Bookmaker):
        name = "Betano"

        def fetch(self, competition_id):
            return [betano]

        def markets(self, event):
            return []

        def corner_markets(self, event):
            return []

    daily.bookmakers = [Betano(), book]  # a Betano chega primeiro, sem cantos
    scan = daily._scan(league, (NOW, NOW + timedelta(hours=24)), NOW.date())
    porto = next(g for g in scan.corners if g.home == "Porto")
    assert porto.event.bookmaker == "Betclic" and porto.books == BOOKS


def test_corner_summary_is_empty_without_corner_books_and_counts_games_without_the_pinnacle():
    desk = CornerDesk(settings(corners_screen_edge=0.0))
    assert desk.summary([], 0) == "" and desk.summary([replace(game(0.3), books=[])], 0) == ""
    line = desk.summary([game(0.3), game(-0.1)], 0)
    assert line.startswith("🚩 Cantos: 2 jogos com cantos na Betclic (margem média de")
    assert line.endswith("1 com valor aparente, sem o preço de cantos da Pinnacle: nenhuma aposta de cantos.")


def test_a_bookmaker_without_the_league_is_not_asked_nor_reported_as_failing(tmp_path):
    daily, _, _, book, _ = corner_analysis(tmp_path, None)
    asked = []

    class NotThere(Bookmaker):
        name = "Betclic"

        def covers(self, competition_id):
            return False

        def fetch(self, competition_id):
            asked.append(competition_id)
            raise BookmakerUnavailable("sem a liga")

    daily.bookmakers = [NotThere(), book]
    events, warnings = daily._events(daily.settings.leagues[0], (NOW, NOW + timedelta(hours=24)))
    assert events and not asked and not warnings
