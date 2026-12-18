"""Testes da lista "alta probabilidade": escolha, relatório da manhã, registo e balanço da noite."""

from datetime import date

from test_decisions import NOW, analysis, event, probs, reviewed_bet

from betai.config import StakeSettings
from betai.markets import MarketBook, Selection
from betai.report import DayReport, EveningReport, ReportBuilder, plain
from betai.tracker import PickHistory, summarise
from betai.value import ValueFinder


def test_picks_the_best_value_among_likely_selections_with_enough_odds():
    finder = ValueFinder(StakeSettings(max_disagreement=0.5))
    prediction = probs(0.72, 0.18, 0.10)
    likely = finder.high_probability("Liga", "P1", event(odds=(1.5, 4.0, 6.0)), "A", "B", prediction)
    assert likely.selection == "1" and likely.high and likely.stake == 0.0 and likely.probability >= 0.60
    assert finder.high_probability("Liga", "P1", event(odds=(1.3, 5.0, 9.0)), "A", "B", prediction) is None  # odd baixa
    assert finder.high_probability("Liga", "P1", event(odds=(2.2, 3.4, 3.0)), "A", "B",
                                   probs(0.45, 0.30, 0.25)) is None  # nada chega aos 60%


def test_other_markets_count_for_the_high_probability_list():
    finder = ValueFinder(StakeSettings(max_disagreement=0.5))
    prediction = probs(0.40, 0.30, 0.30)
    books = [MarketBook("btts", (Selection("btts", "Y", "Ambas marcam: sim", 1.6),
                                 Selection("btts", "N", "Ambas marcam: não", 2.4)))]
    prediction = type(prediction)(0.40, 0.30, 0.30, 0.5, 0.7, 1.5, 1.1, full_time={(1, 1): 0.7, (0, 0): 0.3})
    likely = finder.high_probability("Liga", "P1", event(odds=(2.5, 3.3, 2.9)), "A", "B", prediction, books)
    assert likely.edge > 0 and likely.market == "btts" and likely.selection_label == "Ambas marcam: sim"


def test_the_only_listed_game_becomes_the_day_solution_and_is_recorded_apart(tmp_path):
    events = {32: [event("FC Porto", "CD Tondela", (1.5, 4.0, 6.5))], 3: []}
    daily, notifier, _, store = analysis(tmp_path, events)
    # valor mínimo inalcançável e sem mínimo diário: o Porto (76%) só pode entrar na lista "alta probabilidade"
    daily.finder.rules = StakeSettings(max_disagreement=0.5, high_probability=0.55, min_edge=0.9, min_picks=0)
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[-1]))
    # sem apostas de valor, a única da lista "alta probabilidade" passa a solução do dia: sai da lista e tem stake
    assert [(p["home"], p["high"], p["solution"], p["stake"]) for p in store.picks] == [("Porto", False, True, 0.005)]
    assert "🎯 Solução do dia: Vitória FC Porto" in text and "Não apostar: só para comparação" not in text
    assert daily.history.performance(NOW.date()).settled == 0  # fora dos totais das apostas de valor


def test_a_game_with_a_value_bet_is_not_repeated_in_the_list(tmp_path):
    events = {32: [event("FC Porto", "CD Tondela", (1.5, 4.0, 6.5))], 3: []}
    daily, _, _, store = analysis(tmp_path, events)
    daily.finder.rules = StakeSettings(max_disagreement=0.5, high_probability=0.55, min_picks=0)
    assert daily.run(NOW) is True
    assert [(p["home"], p["high"]) for p in store.picks] == [("Porto", False)]


def test_report_block_of_the_list_has_no_stake_line():
    b = reviewed_bet()
    b.high, b.stake, b.verdict = True, 0.0, "caution"
    report = DayReport(date(2026, 12, 11), [], 5, 0, high=[b])
    text = plain("\n".join(ReportBuilder(bankroll=100).build(report)))
    assert "▫️ A – FC Porto" in text and "💰 Stake" not in text and "valor esperado +8,1%" in text
    assert "🟠 Com dúvidas (ver riscos)" in text and "stake reduzida" not in text


def test_evening_shows_the_list_apart_with_one_euro_each():
    base = {"league": "P1", "home": "A", "away": "B", "selection": "1", "stake": 0.0, "profit": 0.0, "high": True,
            "kickoff": "2026-12-11T15:00:00+00:00", "date": "2026-12-11"}
    high = [{**base, "event_home": "A", "event_away": "B", "selection_label": "Vitória A", "odds": 1.5,
             "status": "won", "score": "2-0"},
            {**base, "event_home": "C", "event_away": "D", "selection_label": "Menos de 3,5 golos", "odds": 1.6,
             "status": "lost", "score": "3-2"}]
    empty = summarise([])
    report = EveningReport(date(2026, 12, 11), [], empty, empty, empty, high=high)
    text = plain("\n".join(ReportBuilder(bankroll=100).build_evening(report)))
    assert "📋 Alta probabilidade (sem stake)" in text and "✅ A 2-0 B · Vitória A · odd 1,50" in text
    assert "1 de 2 ganhas · com 1 € em cada: -0,50 €" in text
    assert PickHistory(high).performance(date(2026, 12, 11)).settled == 0


def test_header_says_when_the_day_already_has_its_bets():
    report = DayReport(date(2026, 12, 12), [], 20, 0, already=4, issued=date(2026, 12, 11), whole_day=True)
    text = plain("\n".join(ReportBuilder().build(report)))
    assert "Apostas de amanhã · 12/12/2026" in text
    assert "Ordem do dia: nada de novo. Mantêm-se as 4 apostas já enviadas" in text
    assert "não há apostas" not in text
