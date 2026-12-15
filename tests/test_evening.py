"""Testes da performance do fim do dia: placar da ESPN, liquidação no próprio dia, relatório e horários. Sem rede."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest
from test_decisions import EVENTS, ScriptedLLM, analysis

from betai.analyst import PerformanceAnalyst
from betai.llm import LLMError
from betai.report import EveningReport, ReportBuilder, plain
from betai.scores import EspnScores, FinalScore
from betai.tracker import PickHistory, summarise

DAY = date(2026, 12, 11)
KICKOFF = datetime(2026, 12, 11, 20, 0, tzinfo=UTC)


def espn_event(home, away, hg, ag, when="2026-12-11T20:00Z", completed=True):
    return {"date": when, "competitions": [{
        "status": {"type": {"completed": completed}},
        "competitors": [{"homeAway": "home", "team": {"displayName": home}, "score": str(hg)},
                        {"homeAway": "away", "team": {"displayName": away}, "score": str(ag)}]}]}


class FakeScores(EspnScores):
    """Placar falso: jogos por (liga, dia), sem rede."""

    def __init__(self, games):
        super().__init__(session=None)
        self.games = games
        self.requests = []

    def day(self, league, day):
        self.requests.append((league, day))
        return self.games.get((league, day), [])


def score(home, away, hg, ag, kickoff=KICKOFF, completed=True):
    return FinalScore(kickoff, home, away, hg, ag, completed)


# ---------- placar ----------

def test_espn_parse_reads_finished_and_running_games_and_skips_broken_ones():
    data = {"events": [espn_event("Tottenham Hotspur", "Arsenal", 1, 1),
                       espn_event("Estoril", "Vitória de Guimaraes", 0, 2, completed=False),
                       {"date": "x", "competitions": []}]}
    parsed = EspnScores.parse(data)
    assert parsed[0] == FinalScore(KICKOFF, "Tottenham Hotspur", "Arsenal", 1, 1, True)
    assert len(parsed) == 2 and parsed[1].completed is False


@pytest.mark.parametrize(("homes", "aways", "found"), [
    (["Tottenham"], ["Arsenal"], True),                     # nome da casa de apostas
    (["Nápoles"], ["Juventus"], False),                     # tradução sem semelhança…
    (["Nápoles", "Napoli"], ["Juventus"], True),            # …mas o nome dos dados liga
])
def test_find_matches_names_and_kickoff(homes, aways, found):
    games = {("x.1", DAY): [score("Tottenham Hotspur", "Arsenal", 1, 1), score("Napoli", "Juventus", 2, 0)]}
    assert (FakeScores(games).find("x.1", KICKOFF, homes, aways) is not None) is found


def test_find_ignores_unfinished_games_and_other_kickoffs():
    games = {("x.1", DAY): [score("Porto", "Benfica", 1, 0, completed=False),
                            score("Porto", "Benfica", 2, 2, kickoff=KICKOFF - timedelta(hours=5))]}
    assert FakeScores(games).find("x.1", KICKOFF, ["FC Porto"], ["SL Benfica"]) is None


def test_find_looks_at_the_previous_day_for_late_kickoffs():
    late = datetime(2026, 12, 12, 0, 30, tzinfo=UTC)  # a ESPN pode ter o jogo no dia anterior (UTC)
    games = {("x.1", DAY): [score("Boca", "River", 1, 0, kickoff=datetime(2026, 12, 11, 23, 30, tzinfo=UTC))]}
    assert FakeScores(games).find("x.1", late, ["Boca"], ["River"]) is not None


# ---------- liquidação no próprio dia ----------

def pick(home, away, selection, odds=2.0, stake=0.02, filler=False, kickoff=KICKOFF, day=DAY):
    return {"date": day.isoformat(), "league": "E0", "home": home, "away": away, "match": f"{home} - {away}",
            "event_home": home, "event_away": away, "selection": selection, "selection_label": selection,
            "odds": odds, "stake": stake, "filler": filler, "kickoff": kickoff.isoformat(), "status": "pending",
            "profit": 0.0}


def test_settle_live_after_the_game_only():
    picks = [pick("Arsenal", "Chelsea", "1"), pick("Fulham", "Brentford", "X", odds=3.5, stake=0.005, filler=True),
             pick("Leeds", "Everton", "2", kickoff=KICKOFF + timedelta(hours=2))]
    games = {("eng.1", DAY): [score("Arsenal", "Chelsea", 2, 1), score("Fulham", "Brentford", 0, 1),
                              score("Leeds United", "Everton", 0, 3, kickoff=KICKOFF + timedelta(hours=2))]}
    history = PickHistory(picks)
    now = KICKOFF + timedelta(hours=2)  # o jogo das 22:00 ainda está a decorrer
    assert history.settle_live(FakeScores(games), {"E0": "eng.1"}, now) == 2
    assert [p["status"] for p in picks] == ["won", "lost", "pending"]
    assert picks[0]["profit"] == pytest.approx(0.02) and picks[1]["profit"] == pytest.approx(-0.005)
    assert history.settle_live(FakeScores(games), {"E0": "eng.1"}, now + timedelta(hours=2)) == 1
    assert picks[2]["status"] == "won" and picks[2]["score"] == "0-3"


def test_settle_live_skips_leagues_without_espn_and_old_picks():
    old = pick("A", "B", "1", kickoff=KICKOFF - timedelta(days=6), day=DAY - timedelta(days=6))
    scores = FakeScores({})
    assert PickHistory([pick("A", "B", "1"), old]).settle_live(scores, {}, KICKOFF + timedelta(hours=3)) == 0
    PickHistory([old]).settle_live(scores, {"E0": "eng.1"}, KICKOFF + timedelta(hours=3))
    assert scores.requests == []


# ---------- relatório da noite ----------

def evening(picks, review=""):
    settled = [p for p in picks]
    return EveningReport(DAY, settled, summarise(settled), summarise([p for p in settled if not p.get("filler")]),
                         summarise([p for p in settled if p.get("filler")]), recent=summarise(settled),
                         overall=summarise(settled), review=review)


def test_evening_report_lists_each_bet_and_the_day_totals():
    picks = [pick("Arsenal", "Chelsea", "1", odds=2.0, stake=0.02),
             pick("Fulham", "Brentford", "X", odds=3.5, stake=0.005, filler=True), pick("Leeds", "Everton", "2")]
    history = PickHistory(picks)
    history._apply(picks[0], (2, 1))
    history._apply(picks[1], (0, 1))
    text = plain("\n".join(ReportBuilder(bankroll=100).build_evening(evening(picks, "Dia positivo."))))
    assert "🌙 Balanço do dia · 11/12/2026" in text
    assert "✅ Arsenal 2-1 Chelsea\n      1 · odd 2,00 · +2,0% (+2,00 €)" in text
    assert "❌ Fulham 0-1 Brentford\n      X · odd 3,50 · -0,5% (-0,50 €) 🔸" in text
    assert "⏳ Leeds – Everton\n      2 · odd 2,00 · por terminar" in text
    assert "📊 Dia: 1 de 2 ganhas · +1,5% (+1,50 €)" in text
    assert "Com valor +2,0% (+2,00 €) · Complemento 🔸 -0,5% (-0,50 €)" in text
    assert "⏳ 1 por terminar" in text and "💬 Dia positivo." in text


def test_evening_report_without_bets():
    text = plain("\n".join(ReportBuilder().build_evening(evening([]))))
    assert "Hoje não houve jogos com apostas sugeridas." in text


def test_performance_analyst_needs_settled_bets_and_survives_failures():
    settled = pick("A", "B", "1")
    PickHistory([settled])._apply(settled, (1, 0))
    llm = ScriptedLLM({"review": "Uma vitória num dia é uma amostra pequena."})
    assert PerformanceAnalyst(llm).review([settled], {}) == "Uma vitória num dia é uma amostra pequena."
    assert '"score": "1-0"' in llm.prompts[0][1]
    assert PerformanceAnalyst(llm).review([pick("C", "D", "X")], {}) == ""
    assert PerformanceAnalyst(ScriptedLLM(error=LLMError("down"))).review([settled], {}) == ""


# ---------- horários: manhã e noite, uma vez cada ----------

def test_evening_runs_once_after_the_morning_report(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, EVENTS)
    daily.scores, daily.performance = FakeScores({}), PerformanceAnalyst(ScriptedLLM({"review": "ok"}))
    night = datetime(2026, 12, 11, 23, 40, tzinfo=UTC)
    assert daily.run(night) is False  # sem relatório da manhã não há performance
    assert daily.run(datetime(2026, 12, 11, 9, 5, tzinfo=UTC)) is True
    assert daily.run(datetime(2026, 12, 11, 23, 0, tzinfo=UTC)) is False  # antes das 23:30
    assert daily.run(night) is True
    assert "Balanço do dia · 11/12/2026" in notifier.sent[-1][0]
    assert store.meta["last_evening"] == "2026-12-11"
    assert daily.run(night + timedelta(minutes=10)) is False and len(notifier.sent) == 2
    assert daily.run(night, mode="evening", force=True) is True


def test_morning_settles_pending_bets_from_previous_days(tmp_path):
    daily, _, _, store = analysis(tmp_path, EVENTS)
    yesterday = pick("Arsenal", "Chelsea", "1", kickoff=KICKOFF - timedelta(days=1), day=DAY - timedelta(days=1))
    store.picks.append(yesterday)
    daily.scores = FakeScores({("eng.1", DAY - timedelta(days=1)): [score("Arsenal", "Chelsea", 3, 0,
                                                                         kickoff=KICKOFF - timedelta(days=1))]})
    daily.settings = daily.settings.__class__(**{**daily.settings.__dict__, "leagues": tuple(
        lg.__class__(**{**lg.__dict__, "espn_league": "eng.1"}) for lg in daily.settings.leagues)})
    daily.run(datetime(2026, 12, 11, 9, 5, tzinfo=UTC))
    assert yesterday["status"] == "won"


def test_evening_shows_the_games_played_today_whatever_report_suggested_them(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, {})
    daily.scores = FakeScores({})
    yesterday_report = pick("Levante", "Alaves", "2", kickoff=datetime(2026, 12, 12, 13, 0, tzinfo=UTC))
    today_report_tomorrow = pick("Lyon", "Nice", "1", kickoff=datetime(2026, 12, 13, 13, 0, tzinfo=UTC),
                                 day=date(2026, 12, 12))
    store.picks += [yesterday_report, today_report_tomorrow]
    assert daily.run(datetime(2026, 12, 12, 23, 40, tzinfo=UTC)) is True  # sem relatório hoje, mas há jogos
    text = "\n".join(notifier.sent[-1])
    assert "Levante – Alaves" in text and "Lyon" not in text


def test_played_on_uses_the_local_date():
    late = pick("A", "B", "1", kickoff=datetime(2026, 7, 1, 23, 30, tzinfo=UTC))  # 00:30 de 2/7 em Lisboa (verão)
    history = PickHistory([late])
    assert history.played_on(date(2026, 7, 2), "Europe/Lisbon") == [late]
    assert history.played_on(date(2026, 7, 1), "Europe/Lisbon") == []


# ---------- balanço em atraso ----------

def test_a_missed_evening_is_sent_by_the_next_morning_run(tmp_path):
    """O cron da noite não correu: a primeira execução da manhã seguinte envia o balanço de ontem, uma vez."""
    daily, notifier, _, store = analysis(tmp_path, {})
    daily.scores = FakeScores({("eng.1", DAY): [score("Arsenal", "Chelsea", 2, 0)]})
    store.picks.append(pick("Arsenal", "Chelsea", "1"))
    morning = datetime(2026, 12, 12, 9, 10, tzinfo=UTC)
    assert daily.run(morning, morning=False) is True
    assert "Balanço do dia · 11/12/2026" in notifier.sent[-1][0]
    assert store.meta["last_evening"] == "2026-12-11"
    assert daily.run(morning + timedelta(hours=1), morning=False) is False and len(notifier.sent) == 1


@pytest.mark.parametrize("kwargs", [{"morning": False}, {"day": date(2026, 12, 13)}])
def test_the_catch_up_also_runs_before_a_manual_or_automatic_report(tmp_path, kwargs):
    """Qualquer execução fora da hora da noite (automática ou o --day à mão) apanha o balanço que faltou."""
    daily, notifier, _, store = analysis(tmp_path, {})
    daily.scores = FakeScores({})
    store.picks.append(pick("Lyon", "Nice", "X", kickoff=datetime(2026, 12, 11, 15, 0, tzinfo=UTC)))
    daily.run(datetime(2026, 12, 12, 20, 0, tzinfo=UTC), **kwargs)
    assert any("Balanço do dia · 11/12/2026" in m[0] for m in notifier.sent)


def test_no_catch_up_when_yesterday_had_no_report_nor_bets_or_was_already_sent(tmp_path):
    daily, notifier, _, store = analysis(tmp_path, {})
    daily.scores = FakeScores({})
    assert daily.run(datetime(2026, 12, 12, 9, 10, tzinfo=UTC), morning=False) is False
    store.picks.append(pick("Porto", "Braga", "1"))
    store.meta["last_evening"] = "2026-12-11"
    assert daily.run(datetime(2026, 12, 12, 9, 10, tzinfo=UTC), morning=False) is False and notifier.sent == []
