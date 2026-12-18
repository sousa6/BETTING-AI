"""Testes do preço justo (Pinnacle), da Betano, da escolha da melhor casa e do CLV."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import pytest
from test_decisions import NOW, FakeNews, FakeResults, Recorder, ScriptedLLM, event, probs, reviewed_bet, season

from betai.analyst import BetAnalyst
from betai.bookmakers import Betano, Betclic, Bookmaker, BookmakerUnavailable, FallbackBookmaker, OddsEvent, TheOddsApi
from betai.config import League, ModelSettings, Settings, StakeSettings, load_settings
from betai.fair import devig_power
from betai.markets import MarketBook, Selection
from betai.model import PoissonModel, Probabilities, score_matrix
from betai.names import TeamMatcher
from betai.pipeline import DailyAnalysis
from betai.report import ReportBuilder, plain
from betai.results import MatchResult, parse_results
from betai.sharp import ImpliedGoals, PinnacleOdds, SharpLine, over_probability, total_goals
from betai.tracker import RULES_SINCE, PickHistory, StateStore, summarise
from betai.value import ValueFinder

FIXTURES = Path(__file__).parent / "fixtures"


# ---------- preço justo ----------

def test_devig_power_sums_to_one_and_takes_more_margin_from_longshots():
    odds = {"1": 1.30, "X": 5.50, "2": 10.0}
    fair = devig_power(odds)
    assert sum(fair.values()) == pytest.approx(1.0)
    proportional = {k: (1 / o) / sum(1 / v for v in odds.values()) for k, o in odds.items()}
    assert fair["1"] > proportional["1"] and fair["2"] < proportional["2"]


def odds_api_event(home="Sporting Lisbon", away="FC Porto", h2h=(2.10, 3.40, 3.60), totals=((2.5, 1.95, 1.92),)):
    """Um jogo no formato da The Odds API, só com a Pinnacle."""
    markets = [{"key": "h2h", "outcomes": [{"name": home, "price": h2h[0]}, {"name": "Draw", "price": h2h[1]},
                                           {"name": away, "price": h2h[2]}]}]
    if totals:
        markets.append({"key": "totals", "outcomes": [o for point, over, under in totals for o in (
            {"name": "Over", "price": over, "point": point}, {"name": "Under", "price": under, "point": point})]})
    return {"home_team": home, "away_team": away, "commence_time": (NOW + timedelta(hours=10)).isoformat(),
            "bookmakers": [{"key": "pinnacle", "markets": markets}]}


def test_pinnacle_parse_devigs_result_and_totals_and_skips_incomplete_games():
    broken = odds_api_event(home="A", away="B")
    broken["bookmakers"][0]["markets"][0]["outcomes"].pop()  # sem a odd de fora
    lines = PinnacleOdds(None, "k").parse([odds_api_event(), broken, odds_api_event("C", "D", totals=())])
    assert [(line.home, line.away) for line in lines] == [("Sporting Lisbon", "FC Porto"), ("C", "D")]
    first = lines[0]
    assert sum(first.result.values()) == pytest.approx(1.0) and first.result["1"] > first.result["2"]
    assert set(first.totals) == {2.5} and sum(first.totals[2.5].values()) == pytest.approx(1.0)
    assert lines[1].totals == {}


class FakeResponse:
    def __init__(self, status, payload, remaining=""):
        self.status_code, self.payload, self.text = status, payload, "erro"
        self.headers = {"x-requests-remaining": remaining} if remaining else {}

    def json(self):
        return self.payload


class FakeSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.response


def test_pinnacle_fetch_asks_only_pinnacle_and_never_raises():
    session = FakeSession(FakeResponse(200, [odds_api_event()]))
    assert len(PinnacleOdds(session, "k").fetch("soccer_epl")) == 1
    url, params = session.calls[0]
    assert "soccer_epl" in url and params["bookmakers"] == "pinnacle" and params["markets"] == "h2h,totals"
    assert PinnacleOdds(FakeSession(FakeResponse(401, {})), "k").fetch("soccer_epl") == []


def test_pinnacle_answers_are_cached_for_fifteen_minutes_and_credits_are_tracked(tmp_path):
    session = FakeSession(FakeResponse(200, [odds_api_event()], remaining="438"))
    source = PinnacleOdds(session, "k", tmp_path / "odds_cache.json")
    assert len(source.fetch("soccer_epl", NOW)) == 1 and source.remaining == 438
    again = PinnacleOdds(session, "k", tmp_path / "odds_cache.json")  # outra corrida, pouco depois
    assert len(again.fetch("soccer_epl", NOW + timedelta(minutes=14))) == 1 and len(session.calls) == 1
    assert again.remaining is None  # não houve pedido
    again.fetch("soccer_epl", NOW + timedelta(minutes=16))  # já velha: pede outra vez
    assert len(session.calls) == 2
    again.fetch("soccer_italy_serie_a", NOW + timedelta(minutes=16))  # outra liga: pede
    assert len(session.calls) == 3


def test_a_cache_entry_from_the_future_is_not_fresh(tmp_path):
    session = FakeSession(FakeResponse(200, [odds_api_event()], remaining="438"))
    source = PinnacleOdds(session, "k", tmp_path / "odds_cache.json")
    source.fetch("soccer_epl", NOW + timedelta(days=1))  # gravada com a hora errada (ex.: o dia do relatório)
    source.fetch("soccer_epl", NOW)  # 20 h antes da hora gravada: não conta como recente
    assert len(session.calls) == 2


def test_a_broken_cache_file_is_ignored(tmp_path):
    cache = tmp_path / "odds_cache.json"
    cache.write_text("{não é json", encoding="utf-8")
    session = FakeSession(FakeResponse(200, [odds_api_event()]))
    assert len(PinnacleOdds(session, "k", cache).fetch("soccer_epl", NOW)) == 1 and len(session.calls) == 1


def sharp_line(result=(0.45, 0.28, 0.27), totals=None) -> SharpLine:
    return SharpLine(NOW, "A", "B", dict(zip("1X2", result, strict=True)), totals or {})


def test_implied_goals_keep_the_reference_exact_and_fill_the_other_markets():
    line = sharp_line(totals={2.5: {"O": 0.55, "U": 0.45}, 3.0: {"O": 0.4, "U": 0.6}})
    p = ImpliedGoals(-0.08, (0.45, 0.45)).probabilities(line)
    assert p.probability("1x2", "1") == 0.45 and p.probability("totals", "O2.5") == 0.55
    assert p.over25 == 0.55
    assert ("totals", "O3") not in p.exact  # linhas inteiras (com devolução) não entram
    assert p.expected_home > p.expected_away
    handicap = p.probability("handicap", "-1|1")  # vitória da casa por 2 ou mais
    assert 0 < handicap < 0.45
    home_wins = sum(v for (i, j), v in p.full_time.items() if i > j)
    assert home_wins == pytest.approx(0.45, abs=0.02)  # a matriz ajustada reproduz o resultado final


def test_over_probability_handles_half_whole_and_quarter_lines():
    totals = {0: 0.1, 1: 0.2, 2: 0.3, 3: 0.2, 4: 0.2}
    assert over_probability(totals, 2.5) == pytest.approx(0.4)
    assert over_probability(totals, 2.0) == pytest.approx(0.4 / (0.4 + 0.3))  # o 2 devolve a aposta
    quarter = over_probability(totals, 2.25)  # metade em 2,0 e metade em 2,5
    assert over_probability(totals, 2.0) > quarter > over_probability(totals, 2.5)
    assert over_probability(totals, 2.25) + (1 - over_probability(totals, 2.25)) == pytest.approx(1.0)


@pytest.mark.parametrize(("result", "point", "over", "max_over_55"), [
    ((0.046, 0.069, 0.884), 4.0, 0.522, 0.35),    # favorito enorme fora, linha inteira (Málaga – Barcelona)
    ((0.873, 0.075, 0.053), 4.25, 0.511, 0.38),   # favorito enorme em casa, linha de quarto
    ((0.45, 0.28, 0.27), 2.0, 0.55, 0.12),        # jogo equilibrado, poucos golos
])
def test_whole_and_quarter_goal_lines_set_the_total_not_only_the_result(result, point, over, max_over_55):
    line = sharp_line(result, {point: {"O": over, "U": 1 - over}})
    implied = ImpliedGoals(-0.08, (0.45, 0.45))
    p = implied.probabilities(line)
    assert over_probability(total_goals(p.full_time), point) == pytest.approx(over, abs=0.01)
    assert p.probability("totals", "O5.5") < max_over_55


def test_without_a_goal_line_only_the_result_has_a_reference():
    p = ImpliedGoals(-0.08, (0.45, 0.45)).probabilities(sharp_line((0.70, 0.18, 0.12)))
    assert p.probability("1x2", "1") == 0.70
    assert p.probability("totals", "O2.5") is None and p.probability("handicap", "-1|1") is None
    finder = ValueFinder(StakeSettings(min_edge=0.0, max_disagreement=0.5))
    books = [MarketBook("totals", (Selection("totals", "O2.5", "Mais de 2,5", 2.3),
                                   Selection("totals", "U2.5", "Menos de 2,5", 1.6)))]
    model = Probabilities(0.5, 0.3, 0.2, 0.6, 0.5, 1.6, 1.0, full_time=score_matrix(1.6, 1.0, -0.08, 10))
    bet = finder.best_bet("Liga", "P1", event(odds=(1.3, 5.0, 9.0)), "A", "B", model, books=books, reference=p)
    assert bet is not None and bet.market == "totals" and bet.reference_probability is None  # estimativa antiga


def test_implied_goals_follow_the_favourite():
    implied = ImpliedGoals(-0.08, (0.45, 0.45))
    home_fav = implied.fit(sharp_line((0.70, 0.18, 0.12)))
    away_fav = implied.fit(sharp_line((0.15, 0.22, 0.63)))
    assert home_fav[0] > home_fav[1] and away_fav[1] > away_fav[0]


# ---------- valor contra a referência ----------

def test_with_reference_the_value_is_measured_against_pinnacle():
    finder = ValueFinder(StakeSettings(min_edge=0.02, max_disagreement=0.05))
    model = probs(0.30, 0.30, 0.40)       # o modelo discorda muito: sem referência, o jogo seria excluído
    reference = probs(0.52, 0.26, 0.22)
    bet = finder.best_bet("Liga", "P1", event(odds=(2.05, 3.4, 3.8)), "A", "B", model, reference=reference)
    assert bet is not None and bet.selection == "1" and bet.probability == 0.52
    assert bet.edge == pytest.approx(0.52 * 2.05 - 1) and bet.reference_probability == 0.52
    assert bet.model_probability == 0.30
    assert finder.best_bet("Liga", "P1", event(odds=(2.05, 3.4, 3.8)), "A", "B", model) is None


def test_without_reference_the_old_blend_is_used_and_flagged():
    finder = ValueFinder(StakeSettings(min_edge=0.0))
    bet = finder.best_bet("Liga", "P1", event(odds=(2.2, 3.4, 3.6)), "A", "B", probs(0.50, 0.27, 0.23))
    assert bet is not None and bet.reference_probability is None
    assert 0.45 < bet.probability < 0.50  # mistura do modelo com a casa


def test_high_probability_list_uses_the_reference_probability():
    finder = ValueFinder(StakeSettings())
    reference = probs(0.64, 0.22, 0.14)
    likely = finder.high_probability("Liga", "P1", event(odds=(1.58, 4.0, 6.5)), "A", "B", probs(0.5, 0.3, 0.2),
                                     reference=reference)
    assert likely is not None and likely.probability == 0.64 and likely.edge == pytest.approx(0.64 * 1.58 - 1)
    assert finder.high_probability("Liga", "P1", event(odds=(1.50, 4.0, 6.5)), "A", "B", probs(0.5, 0.3, 0.2),
                                   reference=reference) is None  # provável, mas a perder dinheiro (−4%)
    assert finder.high_probability("Liga", "P1", event(odds=(1.50, 4.0, 6.5)), "A", "B", probs(0.5, 0.3, 0.2),
                                   reference=probs(0.55, 0.25, 0.20)) is None


# ---------- Betano ----------

def test_betano_reads_the_result_market_and_skips_live_games():
    events = Betano(None, {}).parse((FIXTURES / "betano_league.html").read_text(encoding="utf-8"))
    assert [(e.home, e.away) for e in events] == [("Estoril", "Santa Clara"), ("CS Marítimo", "Rio Ave FC")]
    first = events[0]
    assert first.bookmaker == "Betano" and first.odds == {"1": 3.0, "X": 3.3, "2": 2.42}
    assert first.url.startswith("https://www.betano.pt/odds/") and first.kickoff.tzinfo is not None


def test_betano_without_state_or_league_path_is_unavailable_not_a_crash():
    with pytest.raises(BookmakerUnavailable):
        Betano(None, {}).parse("<html>bloqueado</html>")
    with pytest.raises(BookmakerUnavailable):
        Betano(None, {}).fetch(32)


# ---------- várias casas no mesmo jogo ----------

class Book(Bookmaker):
    """Casa falsa com nome próprio."""

    def __init__(self, name, events):
        self.name, self.events = name, events

    def fetch(self, competition_id):
        return self.events.get(competition_id, [])

    def markets(self, event):
        return []


class FakeReference:
    def __init__(self, lines, remaining=400):
        self.lines, self.calls, self.remaining = lines, [], remaining

    def fetch(self, sport, now=None):
        self.calls.append(sport)
        return self.lines.get(sport, [])


def named(bookmaker: str, home: str, away: str, odds) -> OddsEvent:
    base = event(home, away, odds)
    return OddsEvent(bookmaker, base.kickoff, home, away, base.odds, f"https://{bookmaker.lower()}.pt/{home}")


def multi_analysis(tmp_path, books, lines, remaining=400):
    league = League("Liga Portugal", "P1", 32, "pt-PT", odds_api_sport="soccer_portugal_primeira_liga")
    settings = Settings(leagues=(league,), model=ModelSettings(), stake=StakeSettings(min_edge=0.02, min_picks=0),
                        bankroll_eur=100, state_path=tmp_path / "state.json")
    store = StateStore(settings.state_path)
    llm = ScriptedLLM({"verdict": "confirm", "why": "ok", "risks": [], "news_points": []})
    notifier = Recorder()
    daily = DailyAnalysis(settings, FakeResults(season("P1", "Porto", "Tondela", ["Braga", "Rio Ave"])), books,
                          TeamMatcher(store.team_names, ScriptedLLM({"mapping": {}})), PoissonModel(),
                          ValueFinder(settings.stake), FakeNews(), BetAnalyst(llm), notifier, store,
                          reference=FakeReference(lines, remaining))
    return daily, notifier, store


def test_the_bookmaker_that_pays_more_is_chosen_against_the_pinnacle_price(tmp_path):
    line = SharpLine(NOW + timedelta(hours=10), "Porto", "Tondela", {"1": 0.55, "X": 0.25, "2": 0.20})
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (1.80, 3.6, 4.6))]}),
             Book("Betano", {32: [named("Betano", "Porto", "Tondela", (1.92, 3.7, 4.8))]})]
    daily, notifier, store = multi_analysis(tmp_path, books, {"soccer_portugal_primeira_liga": [line]})
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    assert "Na Betano (na Betclic 1,80)" in text and "odd 1,92" in text
    assert "Odd justa 1,82 (Pinnacle sem margem)" in text and "1 jogos analisados" in text
    pick = store.picks[0]
    assert pick["bookmaker"] == "Betano" and pick["reference_probability"] == 0.55
    assert pick["edge"] == pytest.approx(0.55 * 1.92 - 1, abs=1e-4)


def test_same_team_with_different_names_in_each_source_is_one_game(tmp_path):
    line = SharpLine(NOW + timedelta(hours=10), "FC Porto", "CD Tondela", {"1": 0.55, "X": 0.25, "2": 0.20})
    books = [Book("Betclic", {32: [named("Betclic", "Porto", "Tondela", (1.80, 3.6, 4.6))]}),
             Book("Betano", {32: [named("Betano", "FC Porto", "CD Tondela", (1.92, 3.7, 4.8))]})]
    daily, notifier, _ = multi_analysis(tmp_path, books, {"soccer_portugal_primeira_liga": [line]})
    daily.run(NOW)
    text = plain("\n".join(notifier.sent[0]))
    assert "sem dados" not in text and "1 jogos analisados" in text


def test_reference_is_not_asked_for_leagues_without_games_and_low_credits_are_flagged(tmp_path):
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (2.4, 3.6, 4.6))]})]
    line = SharpLine(NOW + timedelta(hours=10), "Porto", "Tondela", {"1": 0.5, "X": 0.27, "2": 0.23})
    daily, notifier, _ = multi_analysis(tmp_path, books, {"soccer_portugal_primeira_liga": [line]}, remaining=35)
    daily.run(NOW)
    assert daily.reference.calls == ["soccer_portugal_primeira_liga"]
    assert "The Odds API: restam 35 créditos" in plain("\n".join(notifier.sent[0]))
    empty, _, _ = multi_analysis(tmp_path / "vazio", [Book("Betclic", {})], {})
    empty.run(NOW)
    assert empty.reference.calls == []  # sem jogos, não gasta créditos


def test_recorded_picks_keep_the_time_they_were_issued(tmp_path):
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (2.4, 3.6, 4.6))]})]
    line = SharpLine(NOW + timedelta(hours=10), "Porto", "Tondela", {"1": 0.5, "X": 0.27, "2": 0.23})
    daily, _, _ = multi_analysis(tmp_path, books, {"soccer_portugal_primeira_liga": [line]})
    daily.run(NOW)
    assert daily.history.picks and all(p["issued_at"] == NOW.isoformat() for p in daily.history.picks)


def test_without_the_automatic_morning_report_only_the_evening_runs(tmp_path):
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (2.4, 3.6, 4.6))]})]
    daily, notifier, store = multi_analysis(tmp_path, books, {})
    assert daily.run(NOW, morning=False) is False and notifier.sent == [] and daily.reference.calls == []
    assert daily.run(NOW, morning=False, mode="morning") is True  # pedido à mão
    assert daily.run(NOW + timedelta(days=1), morning=False, day=(NOW + timedelta(days=2)).date()) is True


def test_league_without_pinnacle_prices_is_flagged(tmp_path):
    books = [Book("Betclic", {32: [named("Betclic", "FC Porto", "CD Tondela", (2.4, 3.6, 4.6))]})]
    daily, notifier, _ = multi_analysis(tmp_path, books, {})
    daily.run(NOW)
    text = plain("\n".join(notifier.sent[0]))
    assert "Liga Portugal: sem odds da Pinnacle (valor estimado pelo modelo)" in text


# ---------- CLV ----------

def test_closing_odds_are_read_from_the_csv_pinnacle_first_then_betfair():
    header = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,BFECH,BFECD,BFECA,BFEC>2.5,BFEC<2.5\n"
    rows = parse_results(header + "P1,13/12/2026,Porto,Tondela,2,0,1.50,4.20,7.00,1.90,1.98,1.6,4.5,7.5,2.0,2.0\n"
                         "P1,13/12/2026,Braga,Rio Ave,1,1,,,,,,2.10,3.50,3.90,1.95,2.05\n"
                         "P1,13/12/2026,Arouca,Nacional,0,0,,,,,,,,,,\n", "P1")
    assert set(rows[0].closing) == {"1x2", "totals"}
    assert sum(rows[0].closing["1x2"].values()) == pytest.approx(1.0)
    assert rows[0].closing["totals"]["O2.5"] > 0.5  # Pinnacle (1,90), não a Betfair (2,0)
    assert rows[1].closing["1x2"]["1"] == pytest.approx(devig_power({"1": 2.1, "X": 3.5, "2": 3.9})["1"])
    assert rows[2].closing == {}


def test_clv_is_added_once_per_pick_and_averaged():
    history = PickHistory([])
    first, second = reviewed_bet(), reviewed_bet()
    first.odds, second.odds = 2.10, 1.80
    second.home, second.away = "Braga", "Rio Ave"
    history.record([first, second], date(2026, 12, 11), issued_at=RULES_SINCE)
    day = date.fromisoformat(history.picks[0]["kickoff"][:10])
    closing = {"1x2": {"1": 0.50, "X": 0.27, "2": 0.23}}
    results = [MatchResult("P1", day, first.home, first.away, 1, 0, closing=closing),
               MatchResult("P1", day, "Braga", "Rio Ave", 0, 0)]  # sem odds de fecho
    assert history.add_closing(results) == 1
    assert history.picks[0]["clv"] == pytest.approx(2.10 * 0.50 - 1)
    assert "clv" not in history.picks[1]
    assert history.add_closing(results) == 0  # não recalcula
    history.settle(results)
    perf = summarise(history.picks)
    assert perf.clv == pytest.approx(0.05) and perf.clv_count == 1
    assert "CLV +5,0% (1 aposta)" in ReportBuilder().performance_line("Últimos 30 dias", perf)


CSV_HEADER = "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,BFECH,BFECD,BFECA,BFEC>2.5,BFEC<2.5\n"


def test_broken_closing_odds_are_refused_market_by_market():
    rows = parse_results(CSV_HEADER
                         + "G1,16/12/2026,Atromitos,AEK,0,3,,,,,,1.46,1.67,2.15,1.25,1.90\n"  # caso real: soma 1,75
                         + "E1,13/12/2026,Preston,Stoke,1,1,,,,,,3.95,3.70,2.60,1.95,2.05\n"  # caso real: soma 0,91
                         + "I2,13/12/2026,Monza,Bari,1,0,1.01,1.01,1.01,,,1.52,4.40,9.00,,\n", "G1")
    closing = {row.home: row.closing for row in rows}
    assert closing["Atromitos"] == {}
    assert set(closing["Preston"]) == {"totals"}  # o 1X2 está estragado, os golos não
    assert closing["Monza"]["1x2"]["1"] == pytest.approx(devig_power({"1": 1.52, "X": 4.4, "2": 9.0})["1"])


def test_a_stored_clv_from_a_broken_closing_line_is_removed_and_others_are_kept():
    history = PickHistory([])
    first, second = reviewed_bet(), reviewed_bet()
    second.home, second.away = "Braga", "Rio Ave"
    history.record([first, second], date(2026, 12, 11))
    history.picks[0]["clv"], history.picks[1]["clv"] = 0.5958, 0.01
    day = date.fromisoformat(history.picks[0]["kickoff"][:10])
    assert history.add_closing([MatchResult("P1", day, first.home, first.away, 0, 3)]) == 1
    assert "clv" not in history.picks[0]
    assert history.picks[1]["clv"] == 0.01  # jogo fora dos resultados lidos: não se mexe


def test_clv_of_the_old_rules_is_shown_apart():
    base = {"stake": 0.01, "status": "won", "profit": 0.01}
    picks = [base | {"clv": 0.02, "issued_at": RULES_SINCE.isoformat()},
             base | {"clv": -0.06, "issued_at": (RULES_SINCE - timedelta(minutes=1)).isoformat()},
             base | {"clv": -0.10, "issued_at": None}]
    perf = summarise(picks)
    assert (perf.clv, perf.clv_count) == (pytest.approx(0.02), 1)
    assert (perf.old_clv, perf.old_clv_count) == (pytest.approx(-0.08), 2)
    line = ReportBuilder().performance_line("Total", perf)
    assert "CLV +2,0% (1 aposta) · CLV das regras antigas -8,0% (2 apostas)" in line.replace("−", "-")
    only_old = ReportBuilder().performance_line("Total", summarise(picks[1:]))
    assert "· CLV +" not in only_old and "regras antigas" in only_old


# ---------- ligas que uma das casas não tem ----------

def test_a_league_without_betclic_number_is_only_asked_to_betano():
    league = League("League One", "E2", None, betano_path="inglaterra/league-one/527")
    assert league.key == -527 and League("Championship", "E1", 28).key == 28
    betclic = FallbackBookmaker([Betclic(None), TheOddsApi(None, "chave", {})])
    assert not betclic.covers(league.key) and betclic.covers(28)
    assert Betano(None, {league.key: league.betano_path}).covers(league.key)
    with pytest.raises(ValueError, match="betclic_id"):
        _ = League("Sem casas", "X1", None).key


def test_every_configured_competition_has_its_own_number():
    settings = load_settings(Path(__file__).resolve().parents[1])
    keys = [league.key for league in settings.competitions]
    assert len(keys) == len(set(keys))
    assert {"E1", "E2", "SP2"} <= {league.code for league in settings.leagues}


def test_bet_block_shows_where_and_the_fair_price_or_that_it_is_missing():
    bet = reviewed_bet()
    bet.reference_probability, bet.alternatives = bet.probability, {"Betano": 2.0}
    text = plain(ReportBuilder().bet_block(0, bet, NOW.date()))
    assert "Na Betclic (na Betano 2,00)" in text and "Pinnacle sem margem" in text
    assert f"aposta só a {1.02 / bet.probability:.2f}".replace(".", ",") + " ou mais" in text
    bet.filler = True  # complemento: já está abaixo do valor mínimo, não há odd mínima
    assert "aposta só a" not in plain(ReportBuilder().bet_block(0, bet, NOW.date()))
    bet.filler = False
    bet.reference_probability, bet.alternatives = None, {}
    text = plain(ReportBuilder().bet_block(0, bet, NOW.date()))
    assert "Sem odds da Pinnacle" in text and "Na Betclic" in text


# ---------- distribuição dos golos e mercados derivados ----------

def test_com_poisson_keeps_the_mean_and_with_nu_one_is_the_poisson():
    from betai.sharp import ComPoisson
    poisson = ComPoisson(1.0, 10).pmf(1.6)
    assert poisson[2] == pytest.approx(math.exp(-1.6) * 1.6 ** 2 / 2, rel=2e-3)
    for mean in (0.4, 1.3, 2.7):
        tight = ComPoisson(1.15, 12).pmf(mean)
        assert sum(k * p for k, p in enumerate(tight)) == pytest.approx(mean, rel=5e-3)
        variance = sum((k - mean) ** 2 * p for k, p in enumerate(tight))
        assert variance < mean  # com nu > 1 os golos variam menos do que na Poisson


def derived_book(market: str, keys_odds: dict[str, float]) -> list[MarketBook]:
    return [MarketBook(market, tuple(Selection(market, k, k, o) for k, o in keys_odds.items()))]


def reference_for(result=(0.72, 0.17, 0.11), point=3.0, over=0.5) -> Probabilities:
    return ImpliedGoals(ImpliedGoals.RHO, (0.45, 0.45)).probabilities(
        sharp_line(result, {point: {"O": over, "U": 1 - over}}))


def test_handicap_favourite_by_two_or_more_is_refused_with_a_strong_favourite_but_not_the_other_side():
    finder = ValueFinder(StakeSettings(min_edge=0.0, min_probability=0.0, max_odds=10))
    ref = reference_for()
    model = probs(0.6, 0.25, 0.15)
    for key, allowed in (("-1|1", False), ("-2|1", False), ("-1|2", True), ("-2|2", True)):
        p = ref.probability("handicap", key)
        books = derived_book("handicap", {key: round(1.12 / p, 2)})  # +12%: dentro do limite de 15%
        bet = finder.best_bet("Liga", "P1", event(odds=(1.01, 30, 50)), "A", "B", model, books=books, reference=ref)
        assert (bet is not None and bet.market == "handicap") is allowed, key
    weaker = reference_for((0.52, 0.26, 0.22), 2.5)
    p = weaker.probability("handicap", "-1|1")
    books = derived_book("handicap", {"-1|1": round(1.10 / p, 2)})
    bet = finder.best_bet("Liga", "P1", event(odds=(1.01, 30, 50)), "A", "B", model, books=books, reference=weaker)
    assert bet is not None and bet.market == "handicap"  # favorito abaixo de 60%: entra


def test_derived_markets_need_five_percent_refuse_too_good_values_and_far_goal_lines():
    finder = ValueFinder(StakeSettings(min_edge=0.02, min_probability=0.0, max_odds=10))
    ref = reference_for((0.45, 0.28, 0.27), 2.5, 0.5)
    model = probs(0.45, 0.28, 0.27)
    plain_event = event(odds=(1.01, 30, 50))

    def best(market, key, edge):
        books = derived_book(market, {key: round((1 + edge) / ref.probability(market, key), 3)})
        return finder.best_bet("Liga", "P1", plain_event, "A", "B", model, books=books, reference=ref)

    assert best("btts", "Y", 0.03) is None  # 3% chega num preço da Pinnacle, não num derivado
    assert best("btts", "Y", 0.07).required_edge == 0.05
    assert best("btts", "Y", 0.25) is None  # valor grande demais: erro do ajuste, não da casa
    assert best("totals", "O3.5", 0.07) is not None and best("totals", "O4.5", 0.07) is None  # 2 golos da linha
    exact = best("totals", "O2.5", 0.03)  # a linha da própria Pinnacle: basta o mínimo normal
    assert exact is not None and exact.required_edge == 0.02
    relaxed = finder.best_bet("Liga", "P1", plain_event, "A", "B", model, relaxed=True, reference=ref,
                              books=derived_book("btts", {"Y": round(1.4 / ref.probability("btts", "Y"), 3)}))
    assert relaxed is None or relaxed.market != "btts"  # nem como complemento


def test_minimum_odds_line_uses_the_edge_the_bet_needed():
    bet = reviewed_bet()
    bet.reference_probability, bet.required_edge = bet.probability, 0.05
    text = plain(ReportBuilder().bet_block(0, bet, NOW.date()))
    assert f"aposta só a {1.05 / bet.probability:.2f}".replace(".", ",") in text
