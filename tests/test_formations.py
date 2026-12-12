"""Testes das formações táticas: tipos, recolha na ESPN, estatísticas, recuperação, ficheiro e análise."""

import json
from datetime import date, timedelta
from pathlib import Path

from test_decisions import reviewed_bet

from betai.espn import EspnClient
from betai.fatigue_source import SheetStore
from betai.formations import (
    EspnFormations,
    FormationAnalyzer,
    FormationStore,
    ShapedGame,
    _number,
    merge_stats,
    scoreboard_stats,
    season_months,
    shape,
    summary_stats,
)
from betai.model import FittedModel
from betai.report import ReportBuilder, plain

MODEL = FittedModel({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0}, {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0},
                    base=1.3, home_advantage=1.0, rho=0.0)
NAMES = {"Alpha FC": "A", "Beta FC": "B", "Gamma FC": "C", "Delta FC": "D"}


def test_shape_groups_formations_by_back_line_and_front():
    assert shape("4-2-3-1") == "defesa a 4 · 1 na frente"
    assert shape("4-4-2") == shape("4-3-3") == "defesa a 4 · 2+ na frente"
    assert shape("3-4-2-1") == shape("5-4-1") == "defesa a 3 · 1 na frente"
    assert shape("3-5-2") == "defesa a 3 · 2+ na frente"
    assert shape(None) is None and shape("") is None and shape("4-4") is None and shape("2-4-4") is None


def test_season_months_cover_the_previous_and_current_seasons():
    months = season_months(date(2026, 12, 11))
    assert months[0] == "2025-07" and months[-1] == "2026-12" and len(months) == 18
    assert season_months(date(2026, 3, 1))[0] == "2024-07"


class FakeSession:
    """Placar com 3 jogos (2 terminados) e resumos com as formações."""

    def __init__(self):
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url.rsplit("/", 1)[-1], dict(params or {})))
        if url.endswith("scoreboard"):
            events = [self.event(str(i), done) for i, done in ((1, True), (2, True), (3, False))]
            return FakeResponse({"events": events if params["dates"] == "202611" else []})
        return FakeResponse({"rosters": [{"homeAway": "home", "formation": "4-2-3-1"},
                                         {"homeAway": "away", "formation": "3-4-2-1"}]})

    @staticmethod
    def event(event_id, completed):
        team = [{"homeAway": "home", "score": "2", "team": {"displayName": "Alpha FC"}},
                {"homeAway": "away", "score": "1", "team": {"displayName": "Beta FC"}}]
        return {"id": event_id, "date": "2026-11-08T15:00Z",
                "competitions": [{"competitors": team, "status": {"type": {"completed": completed}}}]}


class FakeResponse:
    def __init__(self, data):
        self.data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self.data


def test_collect_respects_the_budget_and_marks_complete_months(tmp_path):
    store, session = FormationStore(tmp_path / "f.json"), FakeSession()
    collector = EspnFormations(session, store, budget=1, client=EspnClient(session, interval=0))
    assert collector.collect(["eng.1"], date(2026, 12, 11)) == 1  # só 1 pedido de jogo nesta execução
    assert "2026-11" not in store.league("eng.1")["complete_months"]
    collector.budget = 10
    assert collector.collect(["eng.1"], date(2026, 12, 11)) == 1  # o que faltava; o jogo por terminar fica de fora
    data = store.league("eng.1")
    assert "2026-11" in data["complete_months"] and "2026-12" not in data["complete_months"]  # mês atual nunca fecha
    stats = {"home": {}, "away": {}, "summary": True}  # o resumo já foi lido (sem estatísticas neste falso)
    assert data["games"]["1"] == ["2026-11-08", "Alpha FC", "Beta FC", 2, 1, "4-2-3-1", "3-4-2-1", stats]
    store.save()
    again = FormationStore(tmp_path / "f.json")
    assert again.games("eng.1")[0] == ShapedGame(date(2026, 11, 8), "Alpha FC", "Beta FC", 2, 1, "4-2-3-1", "3-4-2-1",
                                                 stats)
    before = len(session.calls)
    EspnFormations(session, again, budget=10, client=EspnClient(session, interval=0)).collect(["eng.1"],
                                                                                            date(2026, 12, 11))
    assert all(name == "scoreboard" and p["dates"] == "202612" for name, p in session.calls[before:])


def games_against_back_three(team_won: bool, count: int) -> list[ShapedGame]:
    start = date(2026, 8, 1)
    return [ShapedGame(start + timedelta(days=7 * i), "Alpha FC", "Beta FC" if i % 2 else "Gamma FC",
                       2 if team_won else 0, 0 if team_won else 1, "4-2-3-1", "3-4-2-1") for i in range(count)]


def test_record_compares_points_with_expected_against_a_shape():
    analyzer = FormationAnalyzer(games_against_back_three(True, 6), NAMES, MODEL)
    rec = analyzer.record("A", "defesa a 3 · 1 na frente")
    assert rec.games == 6 and rec.points_per_game == 3.0 and rec.vs_expected_per_game > 1.5
    assert rec.notable(6, 0.3) and not rec.notable(7, 0.3)
    assert analyzer.record("A", "defesa a 4 · 2+ na frente") is None
    assert analyzer.usual("A") == "4-2-3-1" and analyzer.usual("D") is None


def test_matchup_gives_only_the_usual_formations_and_ignores_unknown_teams():
    games = games_against_back_three(False, 6) + [
        ShapedGame(date(2026, 10, 1), "Delta FC", "Unknown FC", 1, 0, "3-4-2-1", "4-4-2")]
    analyzer = FormationAnalyzer(games, NAMES, MODEL)
    assert analyzer.matchup("A", "D") == {"home_usual_formation": "4-2-3-1", "away_usual_formation": None}
    only_delta = FormationAnalyzer(games[-1:], NAMES, MODEL)
    assert only_delta.matchup("A", "D") == {}  # o único jogo do Delta é contra uma equipa desconhecida: não conta
    assert analyzer.matchup("A", "B") == {"home_usual_formation": "4-2-3-1", "away_usual_formation": "3-4-2-1"}
    assert FormationAnalyzer([], NAMES, MODEL).matchup("A", "B") == {}


def test_report_tactics_line_shows_profiles_and_at_most_one_record():
    b = reviewed_bet()
    sentence = ("FC Porto fez 1,5 pts/jogo contra defesas a 3/5 (esperado 2,2), 15 jogos — amostra pequena, não muda a "
                "probabilidade")
    b.context["tactics"] = {
        "home_profile": {"usual_formation": "4-2-3-1", "possession_style": "domina a posse"},
        "away_profile": {"usual_formation": "5-3-2", "possession_style": "bloco baixo"},
        "records": [{"side": "away", "sentence": sentence, "sample_label": "amostra pequena"},
                    {"side": "home", "sentence": "Outra frase", "sample_label": "amostra pequena"}],
        "note": "Só contexto"}
    text = plain(ReportBuilder.tactics(b))
    assert text == f"🧩 Tática: A 4-2-3-1 (domina a posse) · FC Porto 5-3-2 (bloco baixo)\n      {sentence}"
    b.context["tactics"] = {"home_profile": {"usual_formation": "4-4-2", "possession_style": "posse repartida"},
                            "away_profile": {}, "records": []}
    assert plain(ReportBuilder.tactics(b)) == "🧩 Tática: A 4-4-2"
    b.context["tactics"] = {"home_profile": {}, "away_profile": {}}
    assert ReportBuilder.tactics(b) == ""
    del b.context["tactics"]
    assert ReportBuilder.tactics(b) == ""


def test_report_fatigue_line_shows_facts_and_the_price_note():
    b = reviewed_bet()
    assert ReportBuilder.fatigue(b) == ""
    b.context["midweek"] = {"away": {"team": "FC Porto", "facts": ["FC Porto jogou na quarta em casa (Liga dos "
                                                                   "Campeões), há 4 dias.", "Carga alta."],
                                     "confidence_label": "sem efeito comprovado"},
                            "note": "O preço já tem em conta este calendário."}
    assert plain(ReportBuilder.fatigue(b)) == ("🔋 FC Porto jogou na quarta em casa (Liga dos Campeões), há 4 dias. "
                                               "Carga alta.\n      O preço já tem em conta este calendário.")
    text = plain(ReportBuilder().bet_block(0, b, date(2026, 12, 11)))
    assert "🔋 FC Porto jogou na quarta" in text

# ---------- estatísticas, formato antigo e recuperação ----------

FIXTURES = Path(__file__).parent / "fixtures"


def test_stats_from_real_scoreboard_and_summary():
    board = scoreboard_stats(json.loads((FIXTURES / "espn_scoreboard_event.json").read_text()))
    assert board == {"home": {"wonCorners": 4, "possessionPct": 62.8}, "away": {"wonCorners": 5, "possessionPct": 37.2}}
    summary = summary_stats(json.loads((FIXTURES / "espn_summary_slim.json").read_text()))
    assert summary["home"] == {"wonCorners": 9, "possessionPct": 60.5, "totalPasses": 599, "totalLongBalls": 33}
    merged = merge_stats({"home": {"possessionPct": 50}, "summary": True}, summary)
    assert merged["home"]["possessionPct"] == 60.5 and merged["away"]["totalPasses"] == 391 and merged["summary"]
    assert scoreboard_stats({}) == {} and summary_stats({}) == {}
    assert _number("54%") == 54 and _number("62.8") == 62.8 and _number("-") is None and _number(None) is None


def test_old_files_with_seven_element_rows_still_load(tmp_path):
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"eng.1": {"complete_months": ["2026-11"], "games": {
        "1": ["2026-11-08", "Alpha FC", "Beta FC", 2, 1, "4-2-3-1", "3-4-2-1"],
        "2": ["2026-11-15", "Beta FC", "Alpha FC", 0, 0, "3-4-2-1", None, {"home": {"possessionPct": 40}}]}}}))
    games = FormationStore(path).games("eng.1")
    assert games[0] == ShapedGame(date(2026, 11, 8), "Alpha FC", "Beta FC", 2, 1, "4-2-3-1", "3-4-2-1")
    assert games[0].stats is None and games[1].stats == {"home": {"possessionPct": 40}}


class StatsSession:
    """ESPN falsa para a recuperação: placares com posse e cantos, resumos com estatísticas e plantéis."""

    def __init__(self, summary=None):
        self.calls = []
        self.summary = summary or {}

    def get(self, url, params=None, timeout=None):
        self.calls.append((url.rsplit("/", 1)[-1], dict(params or {})))
        if url.endswith("scoreboard"):
            if params["dates"] != "202611":
                return FakeResponse({"events": []})
            stats = [{"name": "possessionPct", "displayValue": "58.5"}, {"name": "wonCorners", "displayValue": "7"}]
            event = FakeSession.event("1", True)
            for competitor in event["competitions"][0]["competitors"]:
                competitor["statistics"] = stats
            return FakeResponse({"events": [event]})
        return FakeResponse(self.summary)


def old_store(tmp_path) -> FormationStore:
    path = tmp_path / "f.json"
    path.write_text(json.dumps({"eng.1": {"complete_months": [], "games": {
        "1": ["2026-11-08", "Alpha FC", "Beta FC", 2, 1, "4-2-3-1", "3-4-2-1"],
        "2": ["2026-11-20", "Beta FC", "Alpha FC", 0, 0, "4-4-2", "4-2-3-1"],
        "3": ["2026-10-04", "Beta FC", "Gamma FC", 1, 1, "4-4-2", "4-2-3-1"]}}}))
    return FormationStore(path)


def full_summary() -> dict:
    """Resumo com plantéis (jogo real da Liga dos Campeões) e as estatísticas de outro resumo real."""
    summary = json.loads((FIXTURES / "espn_summary_ucl.json").read_text())
    summary["boxscore"] = json.loads((FIXTURES / "espn_summary_slim.json").read_text())["boxscore"]
    return summary


def test_backfill_adds_board_stats_then_recent_summaries_within_its_budget(tmp_path):
    store, session = old_store(tmp_path), StatsSession(full_summary())
    sheets = SheetStore(tmp_path / "sheets.json")
    collector = EspnFormations(session, store, budget=0, sheets=sheets, backfill_budget=3,
                               client=EspnClient(session, interval=0), backfill_days=60, sheet_days=400)
    assert collector.backfill(["eng.1"], date(2026, 12, 11)) == 4  # 3 jogos com placar (2 meses) + 1 resumo
    games = store.league("eng.1")["games"]
    assert games["1"][7] == {"home": {"possessionPct": 58.5, "wonCorners": 7},
                             "away": {"possessionPct": 58.5, "wonCorners": 7}}
    assert games["3"][7] == {}  # o placar de outubro não o trouxe: não volta a ser pedido
    assert games["2"][7]["summary"] and games["2"][7]["home"]["totalPasses"] == 599  # o mais recente primeiro
    assert len(games["1"]) == 8 and "summary" not in games["1"][7]  # sem pedidos para o outro resumo
    assert [c[0] for c in session.calls] == ["scoreboard", "scoreboard", "summary"]
    assert sheets.data  # folhas de jogo guardadas na mesma passagem
    collector.backfill_budget = 10
    assert collector.backfill(["eng.1"], date(2026, 12, 11)) == 1  # só o outro resumo dos últimos 60 dias
    assert collector.backfill(["eng.1"], date(2026, 12, 11)) == 0 and len(session.calls) == 4  # nada em falta


def test_new_games_keep_stats_and_recent_league_sheets(tmp_path):
    store, session = FormationStore(tmp_path / "f.json"), StatsSession(full_summary())
    sheets = SheetStore(tmp_path / "sheets.json")
    EspnFormations(session, store, budget=5, sheets=sheets, client=EspnClient(session, interval=0)).collect(
        ["eng.1"], date(2026, 12, 11))
    row = store.league("eng.1")["games"]["1"]
    assert row[7]["summary"] and row[7]["home"]["possessionPct"] == 60.5 and row[7]["home"]["totalLongBalls"] == 33
    assert {s["competition"] for s in sheets.data.values()} == {"eng.1"}
    old = SheetStore(tmp_path / "old.json")
    EspnFormations(session, FormationStore(tmp_path / "g.json"), budget=5, sheets=old, sheet_days=5,
                   client=EspnClient(session, interval=0)).collect(["eng.1"], date(2026, 12, 11))
    assert old.data == {}  # jogo de há mais de 5 dias: a folha não serve


def test_a_blocked_espn_stops_collection_and_backfill(tmp_path):
    class Refusing:
        calls = 0

        def get(self, url, params=None, timeout=None):
            Refusing.calls += 1
            return type("R", (), {"status_code": 403})()

    store = old_store(tmp_path)
    collector = EspnFormations(Refusing(), store, budget=50, backfill_budget=50,
                               client=EspnClient(Refusing(), interval=0))
    assert collector.collect(["eng.1"], date(2026, 12, 11)) == 0
    assert collector.backfill(["eng.1"], date(2026, 12, 11)) == 0
    assert Refusing.calls == 1 and len(store.league("eng.1")["games"]["1"]) == 7
