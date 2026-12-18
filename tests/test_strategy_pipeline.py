"""Testes da estratégia do dia na execução completa: manhã (plano no relatório e no estado) e noite (liquidação)."""

from __future__ import annotations

import dataclasses
from datetime import timedelta

import pytest
from test_decisions import NOW, FakeNews, FakeResults, Recorder, ScriptedLLM, bet, filler, season
from test_evening import FakeScores, score
from test_sharp import Book, FakeReference, named

from betai.analyst import BetAnalyst
from betai.config import League, ModelSettings, Settings, StakeSettings
from betai.model import PoissonModel
from betai.names import TeamMatcher
from betai.pipeline import DailyAnalysis
from betai.report import plain
from betai.sharp import SharpLine
from betai.tracker import StateStore
from betai.value import ValueFinder

KICKOFF = NOW + timedelta(hours=10)
SPORT = "soccer_portugal_primeira_liga"
# Pinnacle: Porto 55%, Braga 45%. Na Betano: Porto 1,92 (+5,6%) e Braga 2,35 (+5,8%) têm valor; 1,75 e 2,10 não.
LINES = {SPORT: [SharpLine(KICKOFF, "Porto", "Tondela", {"1": 0.55, "X": 0.25, "2": 0.20}),
                 SharpLine(KICKOFF, "Braga", "Rio Ave", {"1": 0.45, "X": 0.28, "2": 0.27})]}
VALUE = {32: [named("Betano", "FC Porto", "CD Tondela", (1.92, 3.7, 4.8)),
              named("Betano", "SC Braga", "Rio Ave FC", (2.35, 3.4, 3.5))]}
NO_VALUE = {32: [named("Betano", "FC Porto", "CD Tondela", (1.75, 3.6, 4.6)),
                 named("Betano", "SC Braga", "Rio Ave FC", (2.10, 3.3, 3.4))]}
# Porto 1,84 (+1,2%) e Braga 2,25 (+1,3%): valor positivo, mas abaixo dos 2% exigidos.
LOW_VALUE = {32: [named("Betano", "FC Porto", "CD Tondela", (1.84, 3.6, 4.6)),
                  named("Betano", "SC Braga", "Rio Ave FC", (2.25, 3.3, 3.4))]}


def day_analysis(tmp_path, events, stake: StakeSettings, scores=None):
    """Execução diária com uma liga, a Betano, a referência da Pinnacle e (opcional) o placar."""
    league = League("Liga Portugal", "P1", 32, "pt-PT", odds_api_sport=SPORT, espn_league="por.1")
    settings = Settings(leagues=(league,), model=ModelSettings(), stake=stake, bankroll_eur=100,
                        state_path=tmp_path / "state.json")
    store = StateStore(settings.state_path)
    llm = ScriptedLLM({"verdict": "confirm", "summary": "ok", "risks": [], "news_points": []})
    notifier = Recorder()
    daily = DailyAnalysis(settings, FakeResults(season("P1", "Porto", "Tondela", ["Braga", "Rio Ave"])),
                          [Book("Betano", events)], TeamMatcher(store.team_names, ScriptedLLM({"mapping": {}})),
                          PoissonModel(), ValueFinder(settings.stake), FakeNews(), BetAnalyst(llm), notifier, store,
                          scores=scores, reference=FakeReference(LINES))
    return daily, notifier, store


def test_a_value_day_plays_the_listed_value_bets_and_shows_the_chance_of_profit(tmp_path):
    daily, notifier, store = day_analysis(tmp_path, VALUE, StakeSettings(min_picks=0))
    assert daily.run(NOW) is True
    messages = notifier.sent[0]
    last = plain(messages[-1])
    assert "🧠 Estratégia do dia" in last and "As apostas da lista: 2 simples" in last
    plan = store.plans[0]
    assert plan["date"] == "2026-12-11" and plan["mode"] == "lista" and plan["status"] == "pending"
    assert f"Probabilidade de terminar o dia com lucro: {round(100 * plan['p_profit'])}%" in last
    assert "Vitória FC Porto" in last and "Vitória SC Braga" in last and "odd 1,92 na Betano" in last
    assert sorted(leg["home"] for b in plan["bets"] for leg in b["legs"]) == ["Braga", "Porto"]
    listed = {p["home"]: p["stake"] for p in store.picks}
    assert all(b["stake"] <= listed[b["legs"][0]["home"]] + 1e-9 for b in plan["bets"])  # nunca acima da lista
    # uma só ordem do dia: a stake registada de cada aposta é a do plano
    assert all(abs(b["stake"] - listed[b["legs"][0]["home"]]) < 1e-9 for b in plan["bets"])
    assert "estratégia do dia seguem nas próximas mensagens" in plain(messages[0])


@pytest.mark.parametrize("halved", ["Porto", "Braga"])
def test_a_stake_reduced_by_the_plan_is_the_one_listed_recorded_and_planned(tmp_path, monkeypatch, halved):
    """O plano reduz uma stake a metade: a lista, o registo e o plano dizem todos o mesmo número (2 casas)."""
    daily, notifier, store = day_analysis(tmp_path, VALUE, StakeSettings(min_picks=0))
    original = daily._strategy

    def halve(bets, high, already):
        plan, multiple = original(bets, high, already)
        bets_ = [b.with_stake(b.stake / 2) if b.legs[0].pick["home"] == halved else b for b in plan.bets]
        return dataclasses.replace(plan, bets=bets_), multiple

    monkeypatch.setattr(daily, "_strategy", halve)
    assert daily.run(NOW) is True
    planned = {b["legs"][0]["home"]: b["stake"] for b in store.plans[0]["bets"]}
    recorded = {p["home"]: p["stake"] for p in store.picks}
    assert recorded == planned and recorded[halved] < max(recorded.values())
    summary = plain(notifier.sent[0][0])
    shown = f"{100 * recorded[halved]:.2f}%".replace(".", ",")
    assert f"💰 {shown}" in summary and "Ordem do dia: 2 apostas" in summary


@pytest.mark.parametrize("min_picks", [0, 3])
def test_a_day_without_value_still_gives_the_day_solution_apart_from_the_value_bets(tmp_path, min_picks):
    daily, notifier, store = day_analysis(tmp_path, NO_VALUE, StakeSettings(min_picks=min_picks))
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    assert "Hoje a melhor estratégia é não apostar" not in text and "🎯 Solução do dia" in text
    assert "Hoje a estratégia é só a solução do dia" in text and "a casa cobra" in text
    [pick] = store.picks
    assert pick["solution"] and pick["stake"] == 0.005 and pick["edge"] <= 0
    plan = store.plans[0]
    assert plan["bets"] == [] and plan["alternative"]["mode"] == "solucao"  # o plano de valor continua vazio
    assert daily.history.performance(NOW.date()).pending == 0  # fora dos totais das apostas de valor


def test_a_day_with_only_fillers_plays_them_with_their_stakes_and_says_so(tmp_path):
    daily, notifier, store = day_analysis(tmp_path, LOW_VALUE, StakeSettings(min_picks=3, filler_stake=0.005))
    assert daily.run(NOW) is True
    last = plain(notifier.sent[0][-1])
    assert [p["filler"] for p in store.picks] == [True, True] and all(p["stake"] == 0.005 for p in store.picks)
    plan = store.plans[0]
    assert [b["stake"] for b in plan["bets"]] == [0.005, 0.005] and plan["expected_profit"] > 0
    assert f"Probabilidade de terminar o dia com lucro: {round(100 * plan['p_profit'])}%" in last
    assert "Os complementos têm valor positivo, mas abaixo do mínimo" in last and "menos de 3 apostas" in last
    assert "não apostar" not in last


def test_fillers_without_stake_are_listed_and_left_out_of_the_plan(tmp_path):
    stake = StakeSettings(min_picks=3, filler_stake=0.005, fillers_staked=False)
    daily, notifier, store = day_analysis(tmp_path, LOW_VALUE, stake)
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    assert [p["stake"] for p in store.picks] == [0.0, 0.0] and "💰 Stake" not in text
    assert "Sem apostas com valor: 2 complementos sem stake." in text
    assert "Hoje a melhor estratégia é não apostar" in text and store.plans[0]["bets"] == []
    assert daily.history.performance(NOW.date()).pending == 0  # fora dos totais


def test_finalize_keeps_the_minimum_but_without_stake_when_fillers_are_not_staked():
    rules = StakeSettings(min_picks=3, filler_stake=0.005, fillers_staked=False)
    final = ValueFinder(rules).finalize([bet(0.08, 0.02, home="Value")], [filler("F1", 0.01), filler("F2", 0.005)])
    assert [(b.home, b.filler, b.stake) for b in final] == [("Value", False, 0.02), ("F1", True, 0.0),
                                                           ("F2", True, 0.0)]
    assert StakeSettings().fillers_staked is True  # por omissão, como hoje


def test_the_evening_settles_the_plan_and_shows_its_result_and_prediction(tmp_path):
    games = {("por.1", KICKOFF.date()): [score("FC Porto", "CD Tondela", 2, 0, kickoff=KICKOFF),
                                         score("SC Braga", "Rio Ave FC", 0, 1, kickoff=KICKOFF)]}
    daily, notifier, store = day_analysis(tmp_path, VALUE, StakeSettings(min_picks=0), scores=FakeScores(games))
    assert daily.run(NOW) is True
    assert daily.run(NOW + timedelta(hours=14, minutes=30), mode="evening") is True
    plan = store.plans[0]
    stakes = {b["legs"][0]["home"]: b["stake"] for b in plan["bets"]}
    expected = stakes["Porto"] * 0.92 - stakes["Braga"]
    assert plan["status"] == "settled" and plan["profit"] == pytest.approx(expected, abs=1e-4)
    text = plain("\n".join(notifier.sent[-1]))
    icon = "✅" if expected > 0 else "❌"
    assert f"🧠 Estratégia do dia: {icon}" in text
    assert f"previsto: {round(100 * plan['p_profit'])}% de hipóteses de lucro" in text
    assert "Estratégia, últimos 30 dias: " in text and StateStore(tmp_path / "state.json").plans == store.plans
