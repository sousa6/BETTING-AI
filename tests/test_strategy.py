"""Testes da estratégia do dia: plano (strategy.py), secção do relatório (strategy_report.py) e histórico (plans.py)."""

from __future__ import annotations

import re
import time
from datetime import UTC, date, datetime, timedelta

import pytest

from betai.bookmakers import OddsEvent
from betai.explanation import TelegramHtml
from betai.plans import PlanHistory
from betai.report import plain
from betai.strategy import (
    Bet,
    DayPlanner,
    Leg,
    StrategyRules,
    distribution,
    leg_from_bet,
    plan_day,
    safest_multiple,
    summarise,
)
from betai.strategy_report import StrategySection
from betai.value import ValueBet

ALLOWED_TAGS = {"b", "i", "u"}
KICKOFF = datetime(2026, 12, 11, 19, 30, tzinfo=UTC)


def leg(key, p, odds, stake=0.0, kind="value", game=None, book="Betano", **kw):
    """Perna de teste: odd num número (na casa `book`) ou num dicionário casa → odd."""
    odds = odds if isinstance(odds, dict) else {book: odds}
    pick = {"league": "P1", "home": key, "away": f"Rival {key}", "market": "1x2", "selection": "1",
            "kickoff": KICKOFF.isoformat()}
    return Leg(key, game or key, f"Vitória {key}", f"{key} – Rival {key}", p, odds, book, kind, stake, pick=pick,
               **kw)


def tags(text):
    return {t.lower() for t in re.findall(r"</?\s*([a-zA-Z0-9]+)", text)}


# ---------------------------------------------------------------- distribuição exata

def test_distribution_of_two_singles_is_exact():
    a, b = leg("A", 0.5, 2.2), leg("B", 0.4, 3.0)
    bets = [Bet((a,), "Betano", 2.2, 1.0), Bet((b,), "Betano", 3.0, 1.0)]
    assert dict(distribution(bets)) == pytest.approx({-2.0: 0.3, 0.2: 0.3, 1.0: 0.2, 3.2: 0.2})
    plan = summarise(bets, "lista")
    assert plan.p_profit == pytest.approx(0.7) and plan.expected_profit == pytest.approx(0.1 + 0.2)
    assert (plan.worst, plan.p_worst, plan.best, plan.p_best) == pytest.approx((-2.0, 0.3, 3.2, 0.2))


def test_a_double_wins_only_when_both_legs_win_and_shared_legs_count_once():
    a, b = leg("A", 0.5, 2.0), leg("B", 0.5, 2.0)
    assert dict(distribution([Bet((a, b), "Betano", 4.0, 1.0)])) == pytest.approx({-1.0: 0.75, 3.0: 0.25})
    plan = summarise([Bet((a,), "Betano", 2.0, 1.0), Bet((a, b), "Betano", 4.0, 1.0)], "lista")
    assert dict(plan.distribution) == pytest.approx({-2.0: 0.5, 0.0: 0.25, 4.0: 0.25})
    assert plan.p_profit == pytest.approx(0.25)  # só A: +1 − 1 = 0 (não é lucro)


# ---------------------------------------------------------------- o plano segue a lista

def test_the_plan_has_exactly_the_listed_bets_and_stakes():
    legs = [leg("V1", 0.50, 2.20, 0.012), leg("V2", 0.36, 3.10, 0.008), leg("F1", 0.66, 1.42, 0.005, "filler"),
            leg("H1", 0.70, 1.50, 0.0, "high")]
    plan = plan_day(legs, 100)
    assert plan.mode == "lista"
    assert sorted((b.legs[0].key, b.stake) for b in plan.bets) == [("F1", 0.005), ("V1", 0.012), ("V2", 0.008)]
    assert plan.reduced == [] and plan.staked == pytest.approx(0.025)


def test_a_day_with_only_fillers_plays_exactly_those_fillers_with_their_stakes():
    legs = [leg("F1", 0.66, 1.53, 0.005, "filler"), leg("F2", 0.62, 1.62, 0.0025, "filler"),
            leg("F3", 0.48, 2.10, 0.005, "filler"), leg("H1", 0.70, 1.45, 0.0, "high")]
    plan = plan_day(legs, 100)
    assert [(b.legs[0].key, b.stake) for b in plan.bets] == [("F1", 0.005), ("F3", 0.005), ("F2", 0.0025)]
    assert 0 < plan.p_profit < 1 and plan.expected_profit > 0
    text = StrategySection(100).render(plan, safest_multiple(legs), min_picks=3)
    shown = plain(text)
    assert f"Probabilidade de terminar o dia com lucro: {round(100 * plan.p_profit)}%" in shown
    assert "<b>Os complementos têm valor positivo, mas abaixo do mínimo exigido (+" in text
    assert "menos de 3 apostas" in shown
    assert "não apostar" not in shown and shown.count("🔸") == 4  # 3 apostas + a nota


def test_value_stakes_may_be_halved_to_win_more_days_but_never_raised_or_dropped():
    legs = [leg("Boost", 0.58, 2.10, 0.03), leg("HSV", 0.4841, 2.22, 0.015), leg("F", 0.66, 1.42, 0.005, "filler")]
    plan = plan_day(legs, 100)
    stakes = {b.legs[0].key: b.stake for b in plan.bets}
    assert set(stakes) == {"Boost", "HSV", "F"} and stakes["F"] == 0.005  # complementos nunca mudam
    assert all(b.stake <= b.listed + 1e-12 for b in plan.bets)
    assert [b.legs[0].key for b in plan.reduced] == ["Boost"] and stakes["Boost"] == pytest.approx(0.015)
    listed = summarise(DayPlanner().listed_bets(legs), "lista")
    assert plan.p_profit > listed.p_profit and plan.expected_profit >= 0.25 * listed.expected_profit
    assert plan.listed_profit == pytest.approx(listed.expected_profit)
    assert not plan_day(legs, 100, StrategyRules(ev_share=1.0)).reduced  # sem perder valor: fica a lista


def test_halving_never_goes_below_the_minimum_stake():
    legs = [leg("A", 0.58, 2.10, 0.008), leg("B", 0.4841, 2.22, 0.006)]
    assert not plan_day(legs, 100).reduced  # metade ficaria abaixo de 0,5%


def test_the_boost_maximum_caps_the_stake():
    plan = plan_day([leg("Boost", 0.6, 2.4, 0.03, "boost", single_only=True, max_stake=0.01)], 100)
    assert plan.bets[0].stake == 0.01 and plan.bets[0].listed == 0.03


def test_without_staked_bets_the_plan_is_not_to_bet_with_the_best_likely_bet():
    legs = [leg("A", 0.62, 1.50, kind="high"), leg("B", 0.66, 1.53, kind="high"), leg("C", 0.40, 2.30, kind="high"),
            leg("D", 0.70, 1.48, kind="high", reference=False)]
    plan = plan_day(legs, 100)
    assert plan.bets == [] and plan.mode == "nenhum"
    fun = plan.alternative
    assert fun.mode == "diversao" and fun.bets[0].legs[0].key == "B"  # +1% (a A perde 7%); D sem Pinnacle
    assert fun.bets[0].stake == 0.005 and fun.expected_profit > 0
    assert plan_day(legs[:1], 100).alternative is None  # sem valor positivo, nem a opcional
    assert plan_day(legs, 100, StrategyRules(fun_stake=0)).alternative is None
    assert plan_day([], 100).alternative is None


def test_multiples_are_off_by_default_and_only_enter_when_they_raise_the_chance_of_profit():
    legs = [leg("A", 0.62, {"Betano": 1.75, "Betclic": 1.70}, 0.01), leg("B", 0.60, {"Betano": 1.80}, 0.01),
            leg("C", 0.6, 2.4, 0.01, "boost", single_only=True)]
    assert all(len(b.legs) == 1 for b in plan_day(legs, 100).bets)
    planner = DayPlanner(StrategyRules(max_legs=2, min_combo_edge=0.0))
    multiples = planner.multiples(planner.listed_bets(legs))
    assert [tuple(g.key for g in m.legs) for m in multiples] == [("A", "B")]  # o boost nunca entra
    assert multiples[0].bookmaker == "Betano" and multiples[0].odds == pytest.approx(1.75 * 1.80)
    with_multiples = planner.plan(legs, 100)
    singles = plan_day(legs, 100)
    assert with_multiples.p_profit >= singles.p_profit - 1e-9
    if len(with_multiples.bets) > len(singles.bets):
        assert round(with_multiples.p_profit, 3) > round(singles.p_profit, 3)


def test_ten_listed_bets_are_planned_quickly():
    legs = [leg(f"V{i}", 0.45 + 0.01 * i, 2.4, 0.01 + 0.001 * i) for i in range(10)]
    start = time.perf_counter()
    plan = plan_day(legs, 100)
    assert time.perf_counter() - start < 2.0 and len(plan.bets) == 10


def test_safest_multiple_takes_the_two_most_likely_legs_of_different_games_with_pinnacle():
    legs = [leg("A", 0.70, 1.35, game="G1"), leg("A2", 0.68, 1.40, game="G1"), leg("B", 0.65, 1.45),
            leg("X", 0.90, 1.10, reference=False), leg("C", 0.40, 2.4)]
    double = safest_multiple(legs)
    assert [g.key for g in double.legs] == ["A", "B"]
    assert double.probability == pytest.approx(0.70 * 0.65) and double.odds == pytest.approx(1.35 * 1.45)


def test_leg_from_bet_uses_the_report_price_and_marks_boosts_fillers_and_the_list():
    event = OddsEvent("Betclic", KICKOFF, "Sporting CP", "SC Braga", {"1": 2.10, "X": 3.4, "2": 3.6}, "",
                      boosted={"1": 1.62}, max_stake=10.0)
    bet = ValueBet("Liga", "P1", event, "Sp Lisbon", "Braga", "1", 2.10, 0.58, 0.58, 0.58, 0.218, stake=0.03,
                   reference_probability=0.58, alternatives={"Betano": 1.70})
    boost = leg_from_bet(bet, 100)
    assert (boost.kind, boost.bookmaker, boost.price, boost.single_only) == ("boost", "Betclic", 2.10, True)
    assert boost.max_stake == pytest.approx(0.10) and boost.odds == {"Betano": 1.70, "Betclic": 2.10}
    assert boost.pick["home"] == "Sp Lisbon" and boost.game == "P1|Sp Lisbon|Braga"
    plain_event = OddsEvent("Betano", KICKOFF, "A", "B", {"1": 1.5, "X": 4.0, "2": 6.0}, "")
    filler = ValueBet("Liga", "P1", plain_event, "A", "B", "1", 1.5, 0.6, 0.6, 0.6, -0.1, stake=0.005, filler=True)
    assert leg_from_bet(filler).kind == "filler" and not leg_from_bet(filler).reference
    filler.filler, filler.high = False, True
    assert leg_from_bet(filler).kind == "high" and leg_from_bet(filler).stake == 0.0


# ---------------------------------------------------------------- secção do relatório

def test_section_of_a_value_day_shows_bets_stakes_chance_value_and_cases():
    legs = [leg("Hamburger SV", 0.50, {"Betano": 2.22, "Betclic": 2.15}, 0.009), leg("Nice", 0.40, 2.75, 0.006)]
    plan = plan_day(legs, 100)
    assert not plan.reduced  # metade ficaria abaixo do mínimo: as stakes da lista
    text = StrategySection(100).render(plan, safest_multiple(legs))
    shown = plain(text)
    assert tags(text) <= ALLOWED_TAGS and TelegramHtml.balanced(text)
    assert "🧠 Estratégia do dia" in shown and "As apostas da lista: 2 simples" in shown
    assert f"<b>Probabilidade de terminar o dia com lucro: {round(100 * plan.p_profit)}%</b>" in text
    assert "Pior caso: −1,50 € (perdem todas: 30%)" in shown and "Melhor caso: +2,15 € (ganham todas: 20%)" in shown
    assert "odd 2,22 na Betano · aposta 0,90% da banca (0,90 €)" in shown
    assert "Lucro esperado: +0,16 € (+10,6% do apostado)" in shown
    assert "Em simples" in shown and "dupla mais provável" in shown


def test_section_says_when_a_stake_was_halved_and_what_it_costs():
    legs = [leg("Boost", 0.58, 2.10, 0.03), leg("HSV", 0.4841, 2.22, 0.015)]
    shown = plain(StrategySection(100).render(plan_day(legs, 100)))
    assert "aposta 1,50% da banca (1,50 €) (reduzida de 3,00%)" in shown
    assert "Stake reduzida a metade em Vitória Boost" in shown and "lucro esperado de +" in shown


def test_section_of_a_day_without_bets_says_not_to_bet_and_escapes_names():
    legs = [leg("Bétis & Co <x>", 0.66, 1.53, kind="high"), leg("Estugarda", 0.62, 1.50, kind="high")]
    text = StrategySection(100).render(plan_day(legs, 100), safest_multiple(legs))
    assert "não apostar" in text and "a melhor das restantes" in text and "dupla mais provável" in text
    assert "&amp;" in text and "&lt;x&gt;" in text and tags(text) <= ALLOWED_TAGS and TelegramHtml.balanced(text)


def test_section_without_bankroll_uses_percentages_and_respects_bets_sent_earlier():
    text = plain(StrategySection(None).render(plan_day([leg("A", 0.5, 2.3, 0.01)])))
    assert "da banca" in text and "€" not in text
    again = plain(StrategySection(100).render(plan_day([]), previous=4))
    assert "Sem apostas novas: a estratégia são as 4 já enviadas" in again and "não apostar" not in again
    more = plain(StrategySection(100).render(plan_day([leg("A", 0.5, 2.3, 0.01)]), previous=2))
    assert "Além das 2 já enviadas" in more


# ---------------------------------------------------------------- histórico e balanço da noite

def picks_for(legs, statuses):
    return [{**g.pick, "status": s} for g, s in zip(legs, statuses, strict=True)]


def test_plans_are_recorded_and_settled_from_the_picks():
    a, b, c = leg("A", 0.6, 1.8, 0.01), leg("B", 0.6, 1.8, 0.01), leg("C", 0.5, 2.1, 0.005, "filler")
    plan = summarise([Bet((a,), "Betano", 1.8, 0.01, 0.01), Bet((a, b), "Betano", 3.24, 0.005),
                      Bet((c,), "Betano", 2.1, 0.005, 0.005)], "lista")
    history = PlanHistory([])
    entry = history.record(plan, date(2026, 12, 11), KICKOFF - timedelta(hours=10))
    assert entry["status"] == "pending" and entry["bets"][1]["kind"] == "dupla"
    assert history.settle(picks_for([a, b, c], ["won", "pending", "lost"])) == 0  # a dupla ainda não acabou
    assert entry["bets"][0]["status"] == "won" and entry["bets"][2]["status"] == "lost"
    assert history.settle(picks_for([a, b, c], ["won", "lost", "lost"])) == 1
    assert entry["bets"][1]["status"] == "lost"  # uma perna perdida chega para perder a múltipla
    assert entry["profit"] == pytest.approx(0.008 - 0.005 - 0.005)
    record = history.performance(date(2026, 12, 12))
    assert (record.days, record.profitable) == (0 + 1, 0) and record.expected == pytest.approx(entry["p_profit"])


def test_a_multiple_wins_only_when_every_leg_wins():
    a, b = leg("A", 0.6, 1.8, 0.01), leg("B", 0.6, 1.8, 0.01)
    history = PlanHistory([])
    entry = history.record(summarise([Bet((a, b), "Betano", 3.24, 0.01)], "lista"), date(2026, 12, 11))
    history.settle(picks_for([a, b], ["won", "won"]))
    assert entry["bets"][0]["status"] == "won" and entry["profit"] == pytest.approx(0.0224)


def test_a_no_bet_plan_is_closed_at_once_and_its_optional_bet_is_settled():
    fun = leg("B", 0.66, 1.53, kind="high")
    plan = plan_day([fun], 100)
    history = PlanHistory([])
    entry = history.record(plan, date(2026, 12, 11))
    assert entry["status"] == "settled" and entry["alternative"]["status"] == "pending"
    history.settle(picks_for([fun], ["won"]))
    assert entry["alternative"]["status"] == "settled"
    assert entry["alternative"]["profit"] == pytest.approx(0.005 * 0.53, abs=1e-4)
    assert history.performance(date(2026, 12, 12)).days == 0  # "não apostar" fica fora do acumulado
    text = plain(StrategySection(100).evening(history.for_day(date(2026, 12, 11))))
    assert "Estratégia do dia: não apostar" in text and "Aposta opcional (Vitória B): ✅ +0,27 €" in text


def test_evening_block_shows_the_result_and_what_was_predicted():
    a, b = leg("A", 0.6, 1.8, 0.02), leg("B", 0.5, 2.1, 0.01)
    history = PlanHistory([])
    history.record(summarise(DayPlanner().listed_bets([a, b]), "lista"), date(2026, 12, 11))
    section = StrategySection(100)
    pending = plain(section.evening(history.for_day(date(2026, 12, 11))))
    assert "⏳ por terminar" in pending and "2 simples · apostado 3,00 € · previsto: 60% de hipóteses" in pending
    history.settle(picks_for([a, b], ["won", "lost"]))
    text = plain(section.evening(history.for_day(date(2026, 12, 11)), history.performance(date(2026, 12, 11))))
    assert "Estratégia do dia: ✅ +0,60 €" in text
    assert "Estratégia, últimos 30 dias: 1 de 1 dias com lucro (previstos 0,6) · +0,60 €" in text


def test_a_day_without_bets_only_offers_the_optional_bet_when_it_has_value():
    # a opcional tem valor (+1,5%), mas não passou as regras do dia (ex.: abaixo do valor mínimo)
    legs = [leg("Positivo", 0.70, 1.45, kind="high"), leg("Negativo", 0.60, 1.55, kind="high")]
    text = plain(StrategySection(100).render(plan_day(legs, 100)))
    assert "Nenhuma aposta passou as regras do dia" in text and "Nenhuma odd" not in text
    assert "ganha em média 1,5% do apostado, abaixo do valor mínimo" in text and "perde em média" not in text
    losing = plain(StrategySection(100).render(plan_day([leg("Negativo", 0.60, 1.55, kind="high")], 100)))
    assert "não apostar" in losing and "Se quiseres mesmo apostar" not in losing
