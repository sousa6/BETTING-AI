"""Testes do contexto dos jogos a meio da semana: folhas de jogo, habituais, carga, factos e recolha na ESPN."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from betai.fatigue import (
    CONFIDENCE_LABEL,
    PRICE_NOTE,
    Appearance,
    CoreLoad,
    FatigueAnalyzer,
    TeamSheet,
    _appearance,
    core_load,
    core_players,
    parse_minute,
    parse_summary,
)
from betai.fatigue_source import OTHER_COMPETITIONS, EspnSheetSource, SheetStore

FIXTURES = Path(__file__).parent / "fixtures"
PLAYERS = [f"p{i}" for i in range(1, 15)]
T0 = datetime(2026, 11, 1, 18, 0, tzinfo=UTC)


def fixture(name: str) -> dict:
    """Resumo real da ESPN, reduzido."""
    return json.loads((FIXTURES / name).read_text())


def sheet(event: str, day: datetime, comp: str, minutes: dict[str, int], team: str = "T", ha: str = "home",
          country: str = "Portugal", city: str = "Lisboa", extra_time: bool = False,
          bench: dict[str, int] | None = None) -> TeamSheet:
    """Folha sintética: `minutes` = titulares → minuto de saída; `bench` = suplentes → minuto de entrada."""
    length = 120 if extra_time else 90
    apps = [Appearance(p, True, 0, m) for p, m in minutes.items()]
    apps += [Appearance(p, False, m, length) for p, m in (bench or {}).items()]
    return TeamSheet(event, day, comp, team, "Team", ha, False, "O", "Opp", city, country, length, extra_time,
                     False, 1, 0, tuple(apps))


def league_history(n: int = 5) -> list[TeamSheet]:
    """n jogos da liga, um por semana: p1..p11 titulares a 90', p12 entra aos 80'."""
    return [sheet(f"L{i}", T0 + timedelta(days=7 * i), "por.1", dict.fromkeys(PLAYERS[:11], 90), bench={"p12": 80})
            for i in range(n)]


# ---------- folha de jogo ----------

def test_parse_minute_ignores_stoppage_time():
    assert parse_minute("64'") == 64
    assert parse_minute("45'+2'") == 45
    assert parse_minute("90'+3'") == 90
    assert parse_minute("") is None and parse_minute(None) is None


def test_appearance_minutes_and_flags():
    assert Appearance("x", True, 0, 90).minutes == 90
    assert Appearance("x", False, 95, 90).minutes == 0


def test_parse_summary_of_a_penalty_shootout_has_120_minutes_venue_and_flags():
    home, away = parse_summary(fixture("espn_summary_uefa_pen.json"), "uefa.europa")
    assert home.length == 120 and home.extra_time and home.penalties
    assert home.home_away == "home" and away.home_away == "away"
    assert home.country == "Denmark" and home.city == "Herning" and home.competition == "uefa.europa"
    assert sum(a.starter for a in home.appearances) == 11 and sum(a.starter for a in away.appearances) == 11
    assert home.team_id and home.opponent_id == away.team_id and not home.is_league
    starter_off = [a for a in home.appearances if a.starter and a.minute_off == 103]
    assert starter_off and starter_off[0].minutes == 103
    sub_on = [a for a in home.appearances if not a.starter and a.minute_on == 103]
    assert sub_on and sub_on[0].minutes == 17


def test_yellow_card_does_not_end_the_minutes():
    away = parse_summary(fixture("espn_summary_uefa_pen.json"), "uefa.europa")[1]
    assert [a for a in away.appearances if not a.starter and a.minute_on == 75 and a.minute_off == 120]


def test_sub_who_is_subbed_off_again_and_unused_sub():
    entry = {"starter": False, "subbedIn": True, "subbedOut": True, "athlete": {"id": "9"},
             "plays": [{"clock": {"displayValue": "46'"}, "substitution": True},
                       {"clock": {"displayValue": "80'"}, "substitution": False, "redCard": False},
                       {"clock": {"displayValue": "88'"}, "substitution": True}]}
    app = _appearance(entry, 90)
    assert (app.minute_on, app.minute_off, app.minutes) == (46, 88, 42)
    assert _appearance({"starter": False, "subbedIn": False, "athlete": {"id": "9"}}, 90) is None


def test_red_card_ends_the_minutes():
    away = parse_summary(fixture("espn_summary_red_card.json"), "uefa.champions_qual")[1]
    assert len([a for a in away.appearances if a.starter and a.minute_off == 71]) == 1
    assert sum(a.minutes for a in away.appearances) < 11 * 90


def test_regular_game_and_unfinished_or_incomplete_summaries():
    for s in parse_summary(fixture("espn_summary_ucl.json"), "uefa.champions"):
        assert s.length == 90 and not s.extra_time and s.goals_for is not None
    data = fixture("espn_summary_ucl.json")
    data["header"]["competitions"][0]["status"]["type"]["completed"] = False
    assert parse_summary(data, "uefa.champions") == []
    assert parse_summary({}, "uefa.champions") == []
    data = fixture("espn_summary_ucl.json")
    data["rosters"] = data["rosters"][:1]
    assert parse_summary(data, "uefa.champions") == []


# ---------- habituais e carga ----------

def test_core_players_rank_by_league_minutes_in_the_window():
    hist = league_history(6)
    hist[0] = sheet("L0", T0, "por.1", {**dict.fromkeys(PLAYERS[1:11], 90), "p13": 90})  # fora da janela de 5
    core = core_players(hist, games=5, size=11)
    ids = [c.player_id for c in core]
    assert len(core) == 11 and "p13" not in ids and "p12" not in ids
    assert core[0].league_minutes == 450 and core[0].league_starts == 5


def test_core_players_ignore_non_league_games():
    hist = league_history(3) + [sheet("C1", T0 + timedelta(days=30), "uefa.europa", {"p14": 90})]
    assert "p14" not in {c.player_id for c in core_players(hist)}


def test_core_load_counts_thresholds():
    core = core_players(league_history(5))
    mid = sheet("E1", T0 + timedelta(days=40), "uefa.europa",
                {**dict.fromkeys(PLAYERS[:6], 90), "p7": 70, "p8": 59, "p13": 90, "p14": 90, "p12": 90},
                bench={"p9": 80})
    load = core_load(core, mid)
    assert (load.started, load.played, load.over90, load.over60) == (8, 9, 6, 7)
    assert load.minutes == 6 * 90 + 70 + 59 + 10 and load.core_size == 11


def test_full_game_with_extra_time_means_120_minutes():
    core = core_players(league_history(5))
    et = sheet("E1", T0 + timedelta(days=40), "uefa.europa", {**dict.fromkeys(PLAYERS[:5], 120), "p6": 100},
               extra_time=True)
    assert core_load(core, et).over90 == 5


# ---------- factos ----------

def test_report_after_a_european_away_game_with_heavy_load():
    euro_day = datetime(2026, 12, 10, 17, 45, tzinfo=UTC)  # quinta-feira
    euro = sheet("E1", euro_day, "uefa.europa", dict.fromkeys(PLAYERS[:11], 90), ha="away", country="Turkey",
                 city="Istanbul")
    rep = FatigueAnalyzer().report("T", "Benfica", euro_day + timedelta(days=3, hours=2), league_history(5) + [euro])
    assert rep.last_game.competition == "uefa.europa" and rep.last_game.abroad
    assert rep.last_game.venue == "fora" and round(rep.last_game.rest_days) == 3
    assert rep.load.over90 == 11 and rep.heavy
    assert rep.facts == ("Benfica jogou na quinta em Istanbul (Liga Europa), há 3 dias: 11 dos 11 habituais jogaram "
                         "60 min ou mais (11 o jogo todo).",
                         "Deslocação ao estrangeiro (Turkey).",
                         "Carga alta dos habituais: alguma rotação no onze é possível (o onze só sai 1 h antes).")
    text = " ".join(rep.facts)
    assert "cansad" not in text and "vai rodar" not in text and "poupados" not in text
    assert rep.as_dict() == {"team": "Benfica", "competition": "Liga Europa", "days_ago": 3,
                             "facts": list(rep.facts), "confidence_label": CONFIDENCE_LABEL}


def test_report_is_silent_after_a_league_game_or_a_long_rest():
    hist = league_history(5)
    rep = FatigueAnalyzer().report("T", "X", hist[-1].kickoff + timedelta(days=3), hist)
    assert rep.load is None and rep.facts == ()
    euro = sheet("E1", hist[-1].kickoff + timedelta(days=3), "uefa.europa", dict.fromkeys(PLAYERS[:11], 90))
    rep = FatigueAnalyzer().report("T", "X", euro.kickoff + timedelta(days=6), hist + [euro])
    assert rep.load is None and rep.facts == ()
    assert FatigueAnalyzer().report("T", "X", T0, []).last_game is None


def test_report_ignores_later_games_and_other_teams():
    hist = league_history(5)
    euro = sheet("E1", hist[-1].kickoff + timedelta(days=4), "uefa.europa", dict.fromkeys(PLAYERS[:11], 90))
    other = sheet("E2", euro.kickoff + timedelta(hours=1), "uefa.europa", {"z": 90}, team="OTHER")
    later = sheet("L99", euro.kickoff + timedelta(days=10), "por.1", {"q": 90})
    rep = FatigueAnalyzer().report("T", "X", euro.kickoff + timedelta(days=3), hist + [euro, other, later])
    assert rep.last_game.competition == "uefa.europa" and rep.load.over90 == 11


def test_rotated_cup_game_says_most_regulars_were_rested():
    hist = league_history(5)
    cup = sheet("C1", hist[-1].kickoff + timedelta(days=4), "por.taca.portugal",
                {**{f"r{i}": 90 for i in range(10)}, "p1": 90})
    rep = FatigueAnalyzer().report("T", "X", cup.kickoff + timedelta(days=3), hist + [cup])
    assert rep.load.over90 == 1 and not rep.heavy
    assert rep.facts == ("X jogou na quinta em casa (Taça de Portugal), há 3 dias: poupou a maioria dos habituais "
                         "(só 1 dos 11 jogou 60 min ou mais).",)


def test_extra_time_has_its_own_heavy_threshold():
    analyzer = FatigueAnalyzer(heavy_over90=8, heavy_over90_et=6)
    load = CoreLoad(11, 11, 11, 11, 6, 900)
    assert analyzer.heavy(load, sheet("E", T0, "uefa.europa", {}, extra_time=True))
    assert not analyzer.heavy(load, sheet("E", T0, "uefa.europa", {}))


def test_old_league_games_do_not_define_the_regulars():
    hist = league_history(5)
    euro = sheet("E1", hist[-1].kickoff + timedelta(days=100), "uefa.europa", dict.fromkeys(PLAYERS[:11], 90))
    rep = FatigueAnalyzer().report("T", "X", euro.kickoff + timedelta(days=3), hist + [euro])
    assert rep.load is None and rep.facts == ()


def test_price_note_says_it_is_context_only():
    assert "não muda a probabilidade" in PRICE_NOTE


# ---------- ficheiro e recolha ----------

def test_sheet_store_round_trip_team_ids_and_prune(tmp_path):
    store = SheetStore(tmp_path / "s.json")
    sheets = parse_summary(fixture("espn_summary_uefa_pen.json"), "uefa.europa")
    store.add(sheets)
    store.add(league_history(1))
    assert store.has_event(sheets[0].event_id) and not store.has_event("nope")
    store.save()
    again = SheetStore(tmp_path / "s.json")
    loaded = again.team(sheets[0].team_id, datetime(2100, 1, 1, tzinfo=UTC))
    assert loaded == [sheets[0]]
    assert again.team(sheets[0].team_id, sheets[0].kickoff) == []  # só jogos anteriores
    assert again.team_ids("por.1") == {"Team": "T"} and again.team_ids("uefa.europa")[sheets[0].team_name]
    again.save(today=T0.date() + timedelta(days=71))  # apaga o que tem mais de 70 dias
    assert SheetStore(tmp_path / "s.json").data == {}


def test_broken_sheet_file_starts_empty(tmp_path):
    (tmp_path / "s.json").write_text("{not json")
    assert SheetStore(tmp_path / "s.json").data == {}


class FakeClient:
    """Cliente da ESPN falso: placares e resumos a partir de funções, guarda os pedidos."""

    def __init__(self, board=None, summary=None):
        self.board, self.summary, self.calls, self.blocked = board, summary, [], False

    def get(self, competition, kind, params):
        self.calls.append((competition, kind, dict(params)))
        if kind == "scoreboard":
            return self.board(competition, params) if self.board else {"events": []}
        return self.summary


def test_sheet_source_fetches_only_missing_non_league_games(tmp_path):
    summary = fixture("espn_summary_uefa_pen.json")
    competition = summary["header"]["competitions"][0]
    home_id, kickoff = competition["competitors"][0]["team"]["id"], competition["date"]
    board = {"events": [{"id": summary["header"]["id"], "date": kickoff, "competitions": [{
        "status": {"type": {"completed": True}}, "competitors": [{"team": {"id": home_id}}, {"team": {"id": "9"}}]}]}]}
    client = FakeClient(lambda comp, params: board if comp == "uefa.europa" else {"events": []}, summary)
    day = datetime.fromisoformat(kickoff.replace("Z", "+00:00")).date() + timedelta(days=2)
    store = SheetStore(tmp_path / "sheets.json")
    source = EspnSheetSource(client, store, budget=100)
    assert source.refresh({home_id}, day) == 1
    assert sum(kind == "summary" for _, kind, _ in client.calls) == 1
    boards = sum(kind == "scoreboard" for _, kind, _ in client.calls)
    assert len(OTHER_COMPETITIONS) <= boards <= 2 * len(OTHER_COMPETITIONS)
    assert source.refresh({"9"}, day) == 0  # mesmo jogo, já guardado; os placares não voltam a ser pedidos
    assert sum(kind == "scoreboard" for _, kind, _ in client.calls) == boards
    assert len(store.team(home_id, datetime(2100, 1, 1, tzinfo=UTC))) == 1
    assert source.refresh(set(), day) == 0


def test_sheet_source_respects_its_budget_and_a_blocked_client(tmp_path):
    client = FakeClient()
    source = EspnSheetSource(client, SheetStore(tmp_path / "s.json"), budget=5)
    source.refresh({"1"}, date(2026, 12, 3))
    assert source.calls == 5 and len(client.calls) == 5
    client.blocked = True
    other = EspnSheetSource(client, SheetStore(tmp_path / "s.json"), budget=50)
    assert other.refresh({"1"}, date(2026, 12, 3)) == 0 and other.calls == 0


def test_months_cover_the_lookback():
    assert EspnSheetSource.months(date(2026, 12, 20), 8) == ["202612"]
    assert EspnSheetSource.months(date(2026, 12, 3), 8) == ["202611", "202612"]
