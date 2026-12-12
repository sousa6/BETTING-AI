"""Testes do contexto da ESPN no pipeline: táticas e jogos a meio da semana a partir de dados falsos da ESPN, e o
relatório a sair na mesma quando a ESPN falha."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests
from test_decisions import NOW, FakeBookmaker, FakeNews, FakeResults, Recorder, ScriptedLLM, event, season

from betai.analyst import BetAnalyst
from betai.config import League, ModelSettings, Settings, StakeSettings
from betai.espn import EspnClient
from betai.espn_context import EspnLeagueContext
from betai.fatigue import PRICE_NOTE, Appearance, TeamSheet, parse_summary
from betai.fatigue_source import EspnSheetSource, SheetStore
from betai.formations import EspnFormations, FormationStore
from betai.model import PoissonModel
from betai.names import TeamMatcher
from betai.pipeline import DailyAnalysis
from betai.tactics import LABEL_SMALL, NOTE
from betai.tracker import StateStore
from betai.value import ValueFinder

FIXTURES = Path(__file__).parent / "fixtures"
ESPN_NAMES = {"Porto": "FC Porto", "Tondela": "CD Tondela", "Braga": "SC Braga", "Rio Ave": "Rio Ave FC"}
PORTO_ID = "503"
UEFA_KICKOFF = "2026-12-09T20:00Z"  # quarta-feira; o jogo a analisar é na sexta (NOW + 10 h)
LEAGUE = League("Liga Portugal", "P1", 32, "pt-PT", None, "por.1")


def results():
    """Época falsa da Liga com odds de fecho em todos os jogos."""
    closing = {"1x2": {"1": 0.45, "X": 0.27, "2": 0.28}}
    return [replace(r, closing=closing) for r in season("P1", "Porto", "Tondela", ["Braga", "Rio Ave"])]


def formation_file(path: Path, old_format: bool = False) -> Path:
    """Jogos da época no formato da ESPN: o Tondela joga em 5-3-2, o Porto domina a posse."""
    games = {}
    for i, r in enumerate(results()):
        row = [r.day.isoformat(), ESPN_NAMES[r.home], ESPN_NAMES[r.away], r.home_goals, r.away_goals,
               "5-3-2" if r.home == "Tondela" else "4-3-3", "5-3-2" if r.away == "Tondela" else "4-3-3"]
        if not old_format:
            poss = 62 if r.home == "Porto" else 38 if r.away == "Porto" else 50
            row.append({"home": {"possessionPct": poss}, "away": {"possessionPct": 100 - poss}, "summary": True})
        games[str(1000 + i)] = row
    path.write_text(json.dumps({"por.1": {"complete_months": [], "games": games}}))
    return path


def uefa_summary() -> dict:
    """Resumo real de um jogo da Liga dos Campeões, com a equipa da casa trocada pelo FC Porto."""
    summary = json.loads((FIXTURES / "espn_summary_ucl.json").read_text())
    summary["header"]["id"] = "777"
    competition = summary["header"]["competitions"][0]
    competition["date"] = UEFA_KICKOFF
    competition["competitors"][0]["team"] = {"id": PORTO_ID, "displayName": "FC Porto"}
    summary.pop("gameInfo", None)
    return summary


def league_sheets() -> list[TeamSheet]:
    """5 jogos da Liga do FC Porto com os titulares do jogo europeu a jogar tudo (são os habituais)."""
    starters = [a.player_id for a in parse_summary(uefa_summary(), "uefa.champions")[0].appearances if a.starter]
    start = datetime.fromisoformat(UEFA_KICKOFF.replace("Z", "+00:00")) - timedelta(days=38)
    return [TeamSheet(f"L{i}", start + timedelta(days=7 * i), "por.1", PORTO_ID, "FC Porto", "home", False, "1",
                      "CD Tondela", "", "", 90, False, False, 1, 0, tuple(Appearance(p, True, 0, 90) for p in starters))
            for i in range(5)]


class EspnSession:
    """ESPN falsa para a recolha das formações: placares vazios (nada de novo)."""

    def get(self, url, params=None, timeout=None):
        return type("R", (), {"status_code": 200, "raise_for_status": lambda self: None,
                              "json": lambda self: {"events": []}})()


class MidweekClient:
    """Cliente falso da ESPN para os jogos fora da liga: o FC Porto jogou na quarta na Liga dos Campeões."""

    def __init__(self):
        self.calls, self.blocked = [], False

    def get(self, competition, kind, params):
        self.calls.append((competition, kind))
        if kind == "summary":
            return uefa_summary()
        if competition != "uefa.champions":
            return {"events": []}
        return {"events": [{"id": "777", "date": UEFA_KICKOFF, "competitions": [{
            "status": {"type": {"completed": True}},
            "competitors": [{"team": {"id": PORTO_ID}}, {"team": {"id": "999"}}]}]}]}


class DownSession:
    """A ESPN não responde."""

    calls = 0

    def get(self, url, params=None, timeout=None):
        DownSession.calls += 1
        raise requests.ConnectionError("sem rede")


def daily(tmp_path, session, midweek_client, old_format=False, with_files=True):
    """Execução diária com uma liga, a ESPN falsa e os ficheiros de formações e de folhas."""
    settings = Settings(leagues=(LEAGUE,), model=ModelSettings(), stake=StakeSettings(max_disagreement=0.5),
                        bankroll_eur=100, state_path=tmp_path / "state.json")
    store = StateStore(settings.state_path)
    sheets = SheetStore(tmp_path / "sheets.json")
    if with_files:
        sheets.add(league_sheets())
    formations = FormationStore(formation_file(tmp_path / "f.json", old_format) if with_files else tmp_path / "f.json")
    llm = ScriptedLLM({"verdict": "confirm", "summary": "ok", "risks": [], "news_points": []})
    analysis = DailyAnalysis(
        settings, FakeResults(results()), [FakeBookmaker({32: [event("FC Porto", "CD Tondela", (1.9, 3.5, 4.2))]})],
        TeamMatcher(store.team_names, ScriptedLLM({"mapping": {}})), PoissonModel(), ValueFinder(settings.stake),
        FakeNews(), BetAnalyst(llm), Recorder(), store,
        formations=EspnFormations(session, formations, budget=5, sheets=sheets,
                                  client=EspnClient(session, interval=0)),
        midweek=EspnSheetSource(midweek_client, sheets))
    return analysis, llm


def payloads(llm: ScriptedLLM) -> list[dict]:
    """Pedidos enviados ao LLM para analisar apostas (JSON)."""
    return [json.loads(user) for _, user in llm.prompts]


def test_context_gets_tactics_and_midweek_blocks_from_espn_data(tmp_path):
    analysis, llm = daily(tmp_path, EspnSession(), MidweekClient())
    assert analysis.run(NOW) is True
    payload = next(p for p in payloads(llm) if p["match"] == "FC Porto - CD Tondela")
    tactics = payload["tactics"]
    assert tactics["home_profile"]["possession_style"] == "domina a posse"
    assert tactics["away_profile"]["back_line"] == "defesa a 3/5" and tactics["note"] == NOTE
    assert 1 <= len(tactics["records"]) <= 2
    record = next(r for r in tactics["records"] if r["side"] == "home")
    assert record["sample_label"] == LABEL_SMALL and record["games"] == 12
    assert record["sentence"] == ("FC Porto fez 3,0 pts/jogo contra defesas a 3/5 (esperado 1,4), 12 jogos — "
                                  "amostra pequena, não muda a probabilidade")
    midweek = payload["midweek"]
    assert set(midweek) == {"home", "note"} and midweek["note"] == PRICE_NOTE
    assert midweek["home"]["confidence_label"] == "sem efeito comprovado"
    assert midweek["home"]["facts"][0].startswith("FC Porto jogou na quarta em casa (Liga dos Campeões), há 2 dias")
    system = llm.prompts[0][0]
    assert "quote its\nsentence word for word" in system and '"midweek" (if present)' in system
    text = "\n".join(analysis.notifier.sent[0])
    assert "🧩 Tática: FC Porto 4-3-3 (domina a posse) · CD Tondela 5-3-2" in text
    assert "🔋 FC Porto jogou na quarta" in text and PRICE_NOTE in text
    assert SheetStore(tmp_path / "sheets.json").has_event("777")  # o jogo europeu lido ficou guardado


def test_espn_failure_leaves_the_report_working(tmp_path):
    DownSession.calls = 0
    analysis, llm = daily(tmp_path, DownSession(), EspnClient(DownSession(), interval=0), with_files=False)
    assert analysis.run(NOW) is True
    assert DownSession.calls <= 10  # pára de pedir depois de 5 falhas seguidas (em cada cliente)
    assert "Vitória FC Porto" in "\n".join(analysis.notifier.sent[0])
    assert all("tactics" not in p and "midweek" not in p for p in payloads(llm))


def test_a_bug_in_the_espn_context_never_stops_the_report(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("dados estranhos")

    monkeypatch.setattr(EspnLeagueContext, "blocks", broken)
    monkeypatch.setattr(EspnLeagueContext, "refresh", broken)
    analysis, llm = daily(tmp_path, EspnSession(), MidweekClient())
    assert analysis.run(NOW) is True and llm.prompts
    monkeypatch.setattr(EspnLeagueContext, "build", broken)
    (tmp_path / "b").mkdir()
    again, _ = daily(tmp_path / "b", EspnSession(), MidweekClient())
    assert again.run(NOW) is True


def test_old_formations_file_still_gives_the_usual_formations(tmp_path):
    analysis, llm = daily(tmp_path, EspnSession(), MidweekClient(), old_format=True)
    assert analysis.run(NOW) is True
    payload = next(p for p in payloads(llm) if p["match"] == "FC Porto - CD Tondela")
    assert payload["tactics"]["home_profile"] == {"usual_formation": "4-3-3", "back_line": "defesa a 4",
                                                  "strikers": "1 ponta de lança"}  # sem posse nos ficheiros antigos


# ---------- EspnLeagueContext ----------

class Matcher:
    """Tradutor falso: nomes da ESPN → nomes dos dados."""

    def resolve(self, league, names, candidates):
        reverse = {v: k for k, v in ESPN_NAMES.items()}
        return {n: reverse[n] for n in names if n in reverse}


def test_build_maps_espn_names_and_ids_and_refresh_asks_only_known_teams(tmp_path):
    sheets = SheetStore(tmp_path / "s.json")
    sheets.add(league_sheets())
    client = MidweekClient()
    context = EspnLeagueContext.build("por.1", "P1", list(ESPN_NAMES), results(), Matcher(),
                                      FormationStore(formation_file(tmp_path / "f.json")), sheets,
                                      EspnSheetSource(client, sheets))
    assert context.team_ids == {"Porto": PORTO_ID} and context.tactics is not None
    assert context.refresh({"Tondela"}, NOW.date()) == 0 and client.calls == []  # sem id ESPN: sem pedidos
    assert context.refresh({"Porto", "Tondela"}, NOW.date()) == 1
    kickoff = NOW + timedelta(hours=10)
    blocks = context.blocks("Porto", "Tondela", "FC Porto", "CD Tondela", kickoff)
    assert set(blocks) == {"tactics", "midweek"}
    assert context.midweek("Tondela", "Braga", "T", "B", kickoff) == {}
    assert context.blocks("Porto", "Tondela", "FC Porto", "CD Tondela", datetime(2026, 12, 20, tzinfo=UTC)).get(
        "midweek") is None  # 10 dias depois do jogo europeu: sem factos


def test_without_stores_there_is_no_context(tmp_path):
    context = EspnLeagueContext.build("por.1", "P1", list(ESPN_NAMES), results(), Matcher(), None, None)
    assert context.tactics is None and context.team_ids == {}
    assert context.blocks("Porto", "Tondela", "FC Porto", "CD Tondela", NOW) == {}
    assert context.refresh({"Porto"}, NOW.date()) == 0
