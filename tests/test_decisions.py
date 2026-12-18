"""Testes das decisões: nomes das equipas, valor, stakes, análise do LLM, histórico, relatório e execução diária."""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest
import requests

from betai.analyst import BetAnalyst
from betai.bookmakers import Bookmaker, BookmakerUnavailable, OddsEvent
from betai.config import League, ModelSettings, Settings, StakeSettings
from betai.llm import LLMError
from betai.model import PoissonModel, Probabilities
from betai.names import TeamMatcher, similarity, tokens
from betai.news import NewsItem
from betai.notifier import TelegramNotifier
from betai.pipeline import DailyAnalysis
from betai.report import DayReport, ReportBuilder, plain
from betai.results import MatchResult
from betai.tracker import PickHistory, StateStore
from betai.value import ValueBet, ValueFinder, bookmaker_margin, fair_probabilities, kelly

NOW = datetime(2026, 12, 11, 9, 5, tzinfo=UTC)


class ScriptedLLM:
    """LLM falso: respostas pela ordem (ou sempre a mesma), guarda os pedidos."""

    def __init__(self, *answers, error: Exception | None = None):
        self.answers = list(answers)
        self.error = error
        self.prompts = []

    def json(self, system, user, temperature=0.2):
        self.prompts.append((system, user))
        if self.error:
            raise self.error
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


def event(home="Sporting CP", away="FC Porto", odds=(2.0, 3.4, 3.8), hours=10) -> OddsEvent:
    return OddsEvent("Betclic", NOW + timedelta(hours=hours), home, away, dict(zip("1X2", odds, strict=True)),
                     "https://www.betclic.pt/futebol-s1/x-m1")


def probs(home, draw, away) -> Probabilities:
    return Probabilities(home, draw, away, 0.5, 0.5, 1.5, 1.1)


# ---------- nomes ----------

@pytest.mark.parametrize(("bookmaker", "data", "candidates"), [
    ("FC Arouca", "Arouca", ["Arouca", "Porto", "Benfica"]),
    ("SC Braga", "Sp Braga", ["Sp Braga", "Sp Lisbon", "Benfica"]),
    ("Manchester City", "Man City", ["Man City", "Man United", "Chelsea"]),
    ("Nottingham Forest", "Nott'm Forest", ["Nott'm Forest", "Arsenal"]),
    ("Académico Viseu", "Academico Viseu", ["Academico Viseu", "Nacional"]),
])
def test_names_resolved_without_llm(bookmaker, data, candidates):
    llm = ScriptedLLM({"mapping": {}})
    assert TeamMatcher({}, llm).resolve("L", [bookmaker], candidates) == {bookmaker: data}
    assert llm.prompts == []


def test_ambiguous_names_go_to_the_llm():
    llm = ScriptedLLM({"mapping": {"SC Braga": "Sp Braga"}})
    assert TeamMatcher({}, llm).resolve("P1", ["SC Braga"], ["Sp Braga", "Braga B"]) == {"SC Braga": "Sp Braga"}
    assert len(llm.prompts) == 1


def test_hard_names_go_to_the_llm_restricted_to_the_league_and_are_cached():
    cache: dict = {}
    llm = ScriptedLLM({"mapping": {"Sporting CP": "Sp Lisbon", "Vitória SC": "Inventado", "Gil Vicente FC": "Porto"}})
    matcher = TeamMatcher(cache, llm)
    found = matcher.resolve("P1", ["Sporting CP", "Vitória SC", "FC Porto"], ["Sp Lisbon", "Guimaraes", "Porto"])
    assert found == {"Sporting CP": "Sp Lisbon", "FC Porto": "Porto"}  # nome fora da lista recusado
    assert "Guimaraes" in llm.prompts[0][1]
    assert cache["P1"]["Sporting CP"] == "Sp Lisbon"
    again = TeamMatcher(cache, ScriptedLLM(error=AssertionError("não devia perguntar")))
    assert again.resolve("P1", ["Sporting CP"], ["Sp Lisbon", "Porto"]) == {"Sporting CP": "Sp Lisbon"}


def test_llm_cannot_map_two_names_to_the_same_team_or_crash_the_run():
    llm = ScriptedLLM({"mapping": {"Inter Milano": "Inter", "Internazionale": "Inter"}})
    found = TeamMatcher({}, llm).resolve("I1", ["Inter Milano", "Internazionale"], ["Inter", "Milan"])
    assert list(found.values()) == ["Inter"]
    failing = TeamMatcher({}, ScriptedLLM(error=LLMError("down")))
    assert failing.resolve("I1", ["Xyz"], ["Inter", "Milan"]) == {}


def test_tokens_drop_generic_club_initials():
    assert tokens("FC Porto") == ["porto"] and tokens("Atlético de Madrid") == ["atletico", "madrid"]
    assert similarity("Manchester United", "Man United") > similarity("Manchester United", "Man City")


# ---------- valor e stake ----------

def test_fair_probabilities_margin_and_kelly():
    odds = {"1": 2.0, "X": 3.4, "2": 3.8}
    fair = fair_probabilities(odds)
    assert sum(fair.values()) == pytest.approx(1)
    proportional = {k: (1 / o) / sum(1 / v for v in odds.values()) for k, o in odds.items()}
    assert fair["1"] > proportional["1"] and fair["2"] < proportional["2"]  # a margem sai mais dos azarões
    assert bookmaker_margin(odds) == pytest.approx(1 / 2 + 1 / 3.4 + 1 / 3.8 - 1)
    assert kelly(0.55, 2.0) == pytest.approx(0.1) and kelly(0.4, 2.0) == 0


def test_best_bet_blends_model_and_market():
    finder = ValueFinder(StakeSettings())
    bet = finder.best_bet("Liga", "P1", event(), "Sp Lisbon", "Porto", probs(0.58, 0.24, 0.18))
    market = fair_probabilities(event().odds)["1"]
    assert bet.selection == "1" and bet.market_probability == pytest.approx(market)
    assert bet.probability == pytest.approx((0.58 + market) / 2)
    assert bet.edge == pytest.approx(bet.probability * 2.0 - 1)
    assert bet.stake == pytest.approx(0.25 * kelly(bet.probability, 2.0))
    assert bet.selection_label == "Vitória Sporting CP"


@pytest.mark.parametrize(("prediction", "odds", "rules", "has_bet"), [
    (probs(0.50, 0.27, 0.23), (2.0, 3.4, 3.8), {}, False),                     # igual ao mercado: sem valor
    (probs(0.80, 0.12, 0.08), (2.0, 3.4, 3.8), {}, False),                     # discorda demasiado do mercado
    (probs(0.80, 0.12, 0.08), (2.0, 3.4, 3.8), {"max_disagreement": 0.5}, True),
    (probs(0.20, 0.25, 0.55), (6.0, 4.5, 1.6), {}, True),                      # valor na equipa de fora
    (probs(0.20, 0.25, 0.55), (6.0, 4.5, 1.3), {}, False),                     # odd abaixo do mínimo
    (probs(0.30, 0.22, 0.48), (2.6, 3.4, 2.6), {"min_edge": 0.2}, False),
])
def test_best_bet_filters(prediction, odds, rules, has_bet):
    finder = ValueFinder(StakeSettings(**rules))
    assert (finder.best_bet("L", "C", event(odds=odds), "a", "b", prediction) is not None) is has_bet


def bet(edge=0.08, stake=0.02, verdict="confirm", home="A") -> ValueBet:
    return ValueBet("Liga", "P1", event(home=home), home, "B", "1", 2.0, 0.55, 0.5, 0.54, edge, stake=stake,
                    verdict=verdict)


def test_finalize_applies_verdicts_caps_and_daily_exposure():
    finder = ValueFinder(StakeSettings(max_stake=0.03, max_daily_exposure=0.05, max_picks=3))
    final = finder.finalize([bet(0.10, 0.06, home="Capped"), bet(0.09, 0.02, "caution", home="Halved"),
                             bet(0.20, 0.02, "avoid", home="Avoided"), bet(0.05, 0.002, home="Tiny"),
                             bet(0.07, 0.02, home="Third"), bet(0.06, 0.02, home="Fourth")])
    assert [b.home for b in final] == ["Capped", "Halved", "Third"]
    assert sum(b.stake for b in final) == pytest.approx(0.05, abs=1e-3)
    raw = [0.03, 0.01, 0.02]  # máximo por aposta, metade por cautela; depois a escala do limite diário
    assert [b.stake for b in final] == pytest.approx([s * 0.05 / sum(raw) for s in raw], abs=1e-4)


def test_finalize_never_increases_stakes():
    finder = ValueFinder(StakeSettings())
    before = [bet(0.1, 0.01), bet(0.09, 0.015, "caution", home="C")]
    assert all(a.stake <= b.stake for a, b in zip(finder.finalize(before), before, strict=True))


# ---------- análise do LLM ----------

def test_analyst_fills_the_review_and_sends_context():
    llm = ScriptedLLM({"verdict": "Caution", "summary": "Bom momento.", "risks": ["Avançado em dúvida", ""],
                       "news_points": ["Treinador poupa titulares"]})
    reviewed = BetAnalyst(llm).review(bet(), [NewsItem("Lesão do avançado", "resumo", "Record", NOW)])
    assert reviewed.verdict == "caution" and reviewed.risks == ["Avançado em dúvida"]
    assert reviewed.news == ["Treinador poupa titulares"] and reviewed.analysis == "Bom momento."
    assert "Lesão do avançado" in llm.prompts[0][1] and '"odds": 2.0' in llm.prompts[0][1]


@pytest.mark.parametrize("llm", [ScriptedLLM({"verdict": "bet everything"}), ScriptedLLM(error=LLMError("down"))])
def test_analyst_unknown_answer_or_failure_means_caution(llm):
    assert BetAnalyst(llm).review(bet(), []).verdict == "caution"


# ---------- histórico ----------

def test_history_records_settles_and_summarises():
    picks: list = []
    history = PickHistory(picks)
    history.record([bet(home="A"), ValueBet("Liga", "P1", event(home="C"), "C", "D", "X", 3.5, 0.3, 0.28, 0.29,
                                            0.01, stake=0.01)], date(2026, 12, 11))
    kickoff = event().kickoff.date()
    results = [MatchResult("P1", kickoff, "A", "B", 2, 0), MatchResult("P1", kickoff, "C", "D", 1, 2)]
    assert history.settle(results) == 2 and history.settle(results) == 0
    assert picks[0]["status"] == "won" and picks[0]["profit"] == pytest.approx(0.02)
    assert picks[1]["status"] == "lost" and picks[1]["profit"] == pytest.approx(-0.01) and picks[1]["score"] == "1-2"
    perf = history.performance(date(2026, 12, 12))
    assert (perf.settled, perf.won, perf.pending) == (2, 1, 0)
    assert perf.roi == pytest.approx(0.01 / 0.03)


def test_history_ignores_results_of_other_dates():
    history = PickHistory([])
    history.record([bet()], date(2026, 12, 11))
    assert history.settle([MatchResult("P1", date(2026, 9, 1), "A", "B", 1, 0)]) == 0


# ---------- relatório ----------

def reviewed_bet() -> ValueBet:
    b = bet(edge=0.081, stake=0.0175)
    b.analysis, b.risks, b.news = "Forma muito superior.", ["Dérbi"], ["Capitão volta"]
    b.context = {"home_team": {"form_last_6": "VVEVVV", "record_home": "5V 1E 0D", "goals_for_per_game": 2.1,
                               "goals_against_per_game": 0.7, "over25_pct": 60},
                 "away_team": {"form_last_6": "DEVDDE", "record_away": "1V 2E 3D", "goals_for_per_game": 1.0,
                               "goals_against_per_game": 1.6, "over25_pct": 45},
                 "head_to_head": ["01/03/2026 A 1-0 B"]}
    return b


def test_report_with_bankroll():
    report = DayReport(date(2026, 12, 11), [reviewed_bet()], 12, 3, avoided=["X – Y (Empate): lesões"])
    text = plain("\n".join(ReportBuilder(bankroll=200).build(report)))
    assert "🎯 Apostas do dia · 11/12/2026" in text and "Ordem do dia: 1 aposta · total 1,75% da banca (3,50 €)" in text
    assert "12 jogos analisados nas próximas 24 h" in text
    assert "1️⃣ A – FC Porto" in text and "🏆 Liga · hoje às 19:05" in text  # 19:05 UTC = Lisboa no inverno
    assert "🎯 Vitória A · odd 2,00" in text and "💰 Stake: 1,75% da banca (3,50 €)" in text
    assert "📈 Hipótese de ganhar 54% · valor esperado +8,1%" in text
    assert "💡 Porquê: Forma muito superior." in text and "⚠️ Dérbi" in text
    assert "📊 Forma: A 🟢🟢🟡🟢🟢🟢 · FC Porto 🔴🟡🟢🔴🔴🟡" in text
    assert "🚫 Ficaram de fora pelas notícias:\n• X – Y (Empate): lesões" in text
    assert "Aposta só o que podes perder" in text and "https://" not in text


def test_report_without_bets_and_without_bankroll():
    from betai.tracker import Performance
    report = DayReport(date(2026, 12, 11), [], 20, 0, skipped=["La Liga: odds indisponíveis (Betclic)"],
                       recent=Performance(4, 3, 0.08, 0.02, 1), overall=Performance(4, 3, 0.08, 0.02, 1))
    text = plain("\n".join(ReportBuilder().build(report)))
    assert "Ordem do dia: não apostar (0% da banca). Nenhuma odd tem valor esperado positivo" in text
    assert "total" not in text
    assert "📒 Últimos 30 dias: 3 de 4 ganhas · +2,0%" in text and "€" not in text
    assert "La Liga: odds indisponíveis (Betclic)" in text


def test_every_bet_has_a_why_even_without_the_llm():
    for selection in ("1", "X", "2"):
        b = reviewed_bet()
        b.selection, b.analysis = selection, ""
        text = plain(ReportBuilder().bet_block(0, b, date(2026, 12, 11)))
        why = text.split("💡 Porquê: ")[1].split("\n")[0]
        assert "Estimamos 54% de hipóteses e a odd paga como se fossem 50%." in why
    b = reviewed_bet()
    b.analysis, b.filler = "", True
    text = plain(ReportBuilder().bet_block(0, b, date(2026, 12, 11)))
    assert "A ganhou 5 dos últimos 6 jogos e marca 2,1 golos por jogo." in text
    assert "aposta de complemento" in text and "🔸 Complemento" in text


def test_report_escapes_html_from_names_and_the_llm():
    b = reviewed_bet()
    b.analysis = "Equipa <forte> & motivada"
    text = ReportBuilder().bet_block(0, b, date(2026, 12, 11))
    assert "Equipa &lt;forte&gt; &amp; motivada" in text and "<b>Porquê:</b>" in text


def test_report_says_when_there_were_no_odds_at_all():
    report = DayReport(date(2026, 12, 11), [], 0, 0, skipped=["Serie A: odds indisponíveis (Betano)"])
    text = "\n".join(ReportBuilder().build(report))
    assert "Não foi possível obter odds de nenhum jogo hoje" in text


@pytest.mark.parametrize(("whole_day", "when"), [(True, "a 16/12"), (False, "nas próximas 24 h")])
def test_report_says_when_the_leagues_do_not_play_instead_of_blaming_the_odds(whole_day, when):
    """As casas responderam sem jogos no período (ex.: terça a quinta, paragem de inverno): não é uma falha."""
    text = plain("\n".join(ReportBuilder().build(DayReport(date(2026, 12, 16), [], 0, 0, whole_day=whole_day))))
    assert f"Não há jogos das competições seguidas {when}" in text and "Não foi possível obter odds" not in text


def test_long_reports_are_split_between_bets():
    bets = [reviewed_bet() for _ in range(10)]
    for b in bets:
        b.analysis = "x" * 900
    messages = ReportBuilder().build(DayReport(date(2026, 12, 11), bets, 30, 10))
    assert len(messages) > 1 and all(len(m) <= 4096 for m in messages)
    assert sum(m.count("💰 Stake") for m in messages) == 10


# ---------- Telegram ----------

def test_telegram_error_never_logs_the_token(caplog):
    class Session:
        def post(self, url, **kwargs):
            response = requests.Response()
            response.status_code, response.url, response._content = 400, url, b'{"description":"chat not found"}'
            raise requests.HTTPError(f"400 for url: {url}", response=response)

    caplog.set_level(logging.ERROR)
    assert TelegramNotifier("SECRET-TOKEN", "1", Session()).send(["x"]) is False
    assert "SECRET-TOKEN" not in caplog.text and "chat not found" in caplog.text


# ---------- execução diária ----------

class FakeResults:
    def __init__(self, results):
        self.results = results

    def load(self, code, today):
        return [r for r in self.results if r.league == code]


class FakeBookmaker(Bookmaker):
    name = "Betclic"

    def __init__(self, events, fail=(), books=None):
        self.events, self.fail, self.books = events, set(fail), books or {}

    def markets(self, event):
        return self.books.get((event.home, event.away), [])

    def fetch(self, competition_id):
        if competition_id in self.fail:
            raise BookmakerUnavailable("bloqueado")
        return self.events.get(competition_id, [])


class FakeNews:
    def __init__(self):
        self.calls = []

    def for_match(self, home, away, market, now):
        self.calls.append((home, away, market))
        return []


class Recorder:
    def __init__(self):
        self.sent = []

    def send(self, messages):
        self.sent.append(messages)
        return True


def season(league_code: str, strong: str, weak: str, others: list[str]) -> list[MatchResult]:
    teams = [strong, weak, *others]
    out, day = [], date(2026, 8, 20)
    for _ in range(6):
        for home in teams:
            for away in teams:
                if home != away:
                    hg = 3 if home == strong else 0 if home == weak else 1
                    ag = 2 if away == strong else 0 if away == weak else 1
                    out.append(MatchResult(league_code, day, home, away, hg, ag))
        day += timedelta(days=14)
    return out


def analysis(tmp_path, events, fail=(), verdict="confirm", leagues=None):
    leagues = leagues or (League("Liga Portugal", "P1", 32, "pt-PT"), League("Premier League", "E0", 3))
    settings = Settings(leagues=leagues, model=ModelSettings(), stake=StakeSettings(max_disagreement=0.5),
                        bankroll_eur=100, state_path=tmp_path / "state.json")
    results = season("P1", "Porto", "Tondela", ["Braga", "Rio Ave"]) + season("E0", "Arsenal", "Burnley", ["Fulham"])
    store = StateStore(settings.state_path)
    llm = ScriptedLLM({"verdict": verdict, "summary": "ok", "risks": [], "news_points": []})
    notifier, news = Recorder(), FakeNews()
    daily = DailyAnalysis(settings, FakeResults(results), [FakeBookmaker(events, fail)],
                          TeamMatcher(store.team_names, ScriptedLLM({"mapping": {}})), PoissonModel(),
                          ValueFinder(settings.stake), news, BetAnalyst(llm), notifier, store)
    return daily, notifier, news, store


EVENTS = {
    32: [event("FC Porto", "CD Tondela", (1.9, 3.5, 4.2)), event("SC Braga", "Rio Ave FC", (2.0, 3.3, 3.9)),
         event("FC Porto", "SC Braga", (1.5, 4.0, 6.0), hours=60),     # fora do horizonte de 24 h
         event("Clube Inexistente", "Rio Ave FC", (2.0, 3.3, 3.9))],   # sem dados
    3: [event("Arsenal", "Burnley", (1.6, 4.0, 5.5))],
}


def test_daily_run_sends_once_records_picks_and_reports_problems(tmp_path):
    daily, notifier, news, store = analysis(tmp_path, EVENTS, fail=(3,))
    assert daily.run(NOW) is True
    text = "\n".join(notifier.sent[0])
    assert "Vitória FC Porto" in text and "💰 Stake:" in text and "💡 <b>Porquê:</b>" in text
    assert "Premier League: odds indisponíveis (Betclic)" in text
    assert "sem dados para Clube Inexistente – Rio Ave FC" in text
    assert ("FC Porto", "CD Tondela", "pt-PT") in news.calls
    assert all("SC Braga" != call[1] for call in news.calls)  # o jogo de daqui a 60 h não entra
    assert store.meta["last_report"] == "2026-12-11" and store.picks
    assert StateStore(tmp_path / "state.json").picks == store.picks  # gravado
    assert daily.run(NOW + timedelta(hours=2)) is False and len(notifier.sent) == 1  # uma vez por dia
    assert daily.run(NOW + timedelta(hours=2), force=True) is True


def test_daily_run_avoided_bets_are_listed_not_suggested(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, EVENTS, verdict="avoid")
    daily.run(NOW)
    text = "\n".join(notifier.sent[0])
    assert "Ficaram de fora pelas notícias" in text and "1️⃣" not in text
    assert store.picks == []


def test_dry_run_does_not_save(tmp_path):
    daily, notifier, _, _ = analysis(tmp_path, EVENTS)
    assert daily.run(NOW, force=True, persist=False) is True
    assert notifier.sent and not (tmp_path / "state.json").exists()


def test_report_waits_for_the_report_hour_then_runs_once(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, EVENTS)
    early = datetime(2026, 12, 11, 8, 50, tzinfo=UTC)  # 08:50 em Lisboa (inverno)
    assert daily.run(early) is False and notifier.sent == []
    assert daily.run(early, force=True) is True
    summer, summer_notifier, _, _ = analysis(tmp_path / "summer", {})
    assert summer.run(datetime(2027, 6, 1, 7, 55, tzinfo=UTC)) is False  # 08:55 em Lisboa (verão)
    assert summer.run(datetime(2027, 6, 1, 8, 5, tzinfo=UTC)) is True   # 09:05


def test_league_without_games_before_today_is_a_warning_not_a_crash(tmp_path):
    daily, notifier, _, _ = analysis(tmp_path, EVENTS)
    assert daily.run(datetime(2026, 8, 1, 9, 5, tzinfo=UTC)) is True  # antes do 1.º jogo da época sintética
    assert "sem jogos para estimar o modelo" in "\n".join(notifier.sent[0])


# ---------- mínimo diário de apostas ----------

def filler(home, edge, verdict="confirm") -> ValueBet:
    b = bet(edge=edge, stake=0.005, verdict=verdict, home=home)
    b.filler = True
    return b


def test_minimum_picks_are_completed_with_the_best_fillers():
    finder = ValueFinder(StakeSettings(min_picks=3, filler_stake=0.005))
    final = finder.finalize([bet(0.08, 0.02, home="Value")],
                            [filler("Worse", -0.04), filler("Best", 0.01), filler("Avoid", 0.03, "avoid"),
                             filler("Value", 0.02), filler("Doubt", 0.005, "caution"), filler("Zero", 0.0)])
    assert [b.home for b in final] == ["Value", "Best", "Doubt"]  # sem repetir o jogo nem as desaconselhadas
    assert [b.filler for b in final] == [False, True, True]
    assert [b.stake for b in final] == [0.02, 0.005, 0.0025]


def test_no_fillers_when_there_is_enough_value():
    finder = ValueFinder(StakeSettings(min_picks=2))
    final = finder.finalize([bet(0.08, home="A"), bet(0.06, home="B")], [filler("C", 0.03)])
    assert [b.home for b in final] == ["A", "B"]


def test_relaxed_selection_ignores_the_minimum_edge_but_keeps_odds_and_agreement_limits():
    finder = ValueFinder(StakeSettings())
    fair = probs(0.50, 0.27, 0.23)  # igual ao mercado: sem valor, nem como complemento
    assert finder.best_bet("L", "C", event(), "a", "b", fair, relaxed=True) is None
    small = probs(0.505, 0.27, 0.225)  # +1% segundo a Pinnacle: abaixo do mínimo, mas positivo
    assert finder.best_bet("L", "C", event(), "a", "b", fair, reference=small) is None
    relaxed = finder.best_bet("L", "C", event(), "a", "b", fair, relaxed=True, reference=small)
    assert relaxed.filler and 0 < relaxed.edge < 0.02 and relaxed.stake == StakeSettings().filler_stake
    blind = probs(0.95, 0.04, 0.01)  # só o "1" tem odd no intervalo, e aí o modelo discorda demasiado do mercado
    assert finder.best_bet("L", "C", event(odds=(1.45, 5.5, 9.0)), "a", "b", blind, relaxed=True) is None


def test_daily_run_never_suggests_a_bet_without_positive_expected_value(tmp_path):
    fair_events = {32: [event("FC Porto", "CD Tondela", (1.25, 6.0, 13.0)), event("SC Braga", "Rio Ave FC")],
                   3: [event("Arsenal", "Burnley", (1.4, 4.6, 8.0)), event("Fulham", "Arsenal", (5.0, 4.0, 1.7))]}
    daily, notifier, news, store = analysis(tmp_path, fair_events)
    daily.run(NOW)
    assert 0 < len(store.picks) < 3  # menos do que o mínimo diário: não se completa com apostas a perder
    assert all(p["edge"] > 0 for p in store.picks)
    assert len(news.calls) >= len(store.picks)


def test_value_bets_are_never_dropped_for_a_small_stake():
    finder = ValueFinder(StakeSettings(min_picks=3, filler_stake=0.005, caution_factor=0.5))
    small = [bet(0.05, 0.004, "caution", home="Small1"), bet(0.045, 0.001, home="Small2")]
    final = finder.finalize(small, [filler("Low", 0.01), filler("NoValue", -0.04)])
    assert [b.home for b in final] == ["Small1", "Small2", "Low"]
    assert [b.stake for b in final] == [0.0025, 0.005, 0.005]  # mínimo = stake de complemento (× cautela)
    assert [b.filler for b in final] == [False, False, True]


def test_at_most_max_picks_value_bets_by_highest_expected_value():
    finder = ValueFinder(StakeSettings(max_picks=10, min_picks=3))
    bets = [bet(0.05 + i / 100, 0.01, home=f"T{i}") for i in range(12)]
    final = finder.finalize(bets, [filler("NoValue", -0.01)])
    assert len(final) == 10 and not any(b.filler for b in final)
    assert [b.home for b in final] == [f"T{i}" for i in range(11, 1, -1)]
    assert round(sum(b.stake for b in final), 4) <= finder.rules.max_daily_exposure


def test_default_rules_need_two_percent_against_pinnacle_and_allow_three_to_ten_bets():
    rules = StakeSettings()
    assert (rules.min_edge, rules.min_picks, rules.max_picks) == (0.02, 3, 10)


SPREAD = {32: [event("FC Porto", "CD Tondela", (1.9, 3.5, 4.2), hours=10),       # hoje 19:05
              event("SC Braga", "Rio Ave FC", (2.0, 3.3, 3.9), hours=30),       # amanhã 15:05
              event("FC Porto", "SC Braga", (2.0, 3.3, 3.9), hours=60)]}        # depois de amanhã


def test_day_ahead_report_covers_that_day_only_and_counts_as_its_report(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, SPREAD)
    assert daily.run(NOW + timedelta(hours=5), day=date(2026, 12, 12)) is True
    text = "\n".join(notifier.sent[-1])
    assert "Apostas de amanhã · 12/12/2026" in text and "analisados de 12/12" in text and "amanhã às 15:05" in text
    assert [p["event_home"] for p in store.picks] == ["SC Braga"]
    assert store.picks[0]["date"] == "2026-12-12" and store.meta["last_report"] == "2026-12-12"
    assert daily.run(datetime(2026, 12, 12, 9, 30, tzinfo=UTC)) is False  # a manhã de amanhã não repete


def test_games_already_picked_are_not_suggested_again(tmp_path):
    daily, _, _, store = analysis(tmp_path, SPREAD)
    assert daily.run(NOW) is True  # próximas 24 h: o jogo de hoje
    assert [p["event_home"] for p in store.picks] == ["FC Porto"]
    assert daily.run(NOW + timedelta(hours=8), force=True) is True  # janela sobreposta: o de hoje não volta
    assert [p["event_home"] for p in store.picks] == ["FC Porto", "SC Braga"]


def test_games_already_picked_from_another_odds_source_are_not_suggested_again(tmp_path):
    daily, _, _, store = analysis(tmp_path, SPREAD)
    assert daily.run(NOW) is True
    store.picks[0]["event_home"], store.picks[0]["match"] = "Porto", "Porto - Tondela"  # nomes de outra fonte
    assert daily.run(NOW + timedelta(hours=1), force=True) is True
    assert [p["home"] for p in store.picks].count(store.picks[0]["home"]) == 1


def test_bets_already_suggested_for_the_day_count_for_the_minimum_maximum_and_exposure():
    finder = ValueFinder(StakeSettings(min_picks=3, max_picks=4, max_daily_exposure=0.05, filler_stake=0.005))
    value = [bet(0.06, 0.03, home="V1"), bet(0.05, 0.03, home="V2")]
    fillers = [filler("F1", 0.01), filler("F2", 0.005)]
    final = finder.finalize(value, fillers, already=3, already_stake=0.03)
    assert [b.home for b in final] == ["V1"]  # mínimo já cumprido; máximo 4 - 3 = 1
    assert round(sum(b.stake for b in final), 4) <= 0.02  # exposição: só sobram 2%
    assert [b.home for b in finder.finalize([], fillers, already=2)] == ["F1"]  # falta 1 para o mínimo


def test_finalize_never_lists_a_boost_above_what_the_bookmaker_accepts():
    boosted = bet(0.12, 0.03, home="Boost")
    boosted = replace(boosted, event=replace(boosted.event, max_stake=0.5))  # 0,50 € numa banca de 30 €
    final = ValueFinder(StakeSettings(max_stake=0.03), bankroll=30.0).finalize([boosted, bet(0.08, 0.02, home="B")])
    assert [b.stake for b in final] == [0.0166, 0.02]  # 0,5/30 = 0,01666… arredondado para baixo
    assert ValueFinder(StakeSettings(max_stake=0.03)).finalize([boosted])[0].stake == 0.03  # sem banca, sem limite
