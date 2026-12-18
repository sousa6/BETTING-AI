"""Estilo medido na ESPN e leitura de todos os jogos analisados (com ou sem aposta). Sem rede."""

from datetime import date, timedelta

import pytest
from test_cups import GIRONA, KING, MIRANDES, PORTUGAL, VIANENSE, cup_analysis
from test_decisions import NOW, ScriptedLLM
from test_espn_match import FakeEspn
from test_sharp import Book, named

from betai.espn_match import EspnMatchContext
from betai.game_reader import GameBrief, GameReader
from betai.llm import LLMError
from betai.news import NewsItem
from betai.report import ReportBuilder, plain
from betai.style import side_game, style_block
from betai.tracker import StateStore


def event(play_id, team, text, play_text=""):
    return {"text": text, "play": {"id": play_id, "team": {"displayName": team}, "text": play_text or text}}


def stats(**values):
    return [{"name": k, "displayValue": str(v)} for k, v in values.items()]


def summary(events=True, red=0):
    shots = [event(str(i), "Alfa FC", "Attempt missed. X (Alfa) right footed shot from outside the box.")
             for i in range(4)]
    commentary = [*shots,
                  event("10", "Alfa FC", "Goal! Alfa 1, Beta 0. X (Alfa) shot. Assisted by Y following a fast break."),
                  event("11", "Beta", "Attempt saved. Z (Beta) header from the box. Assisted by W following a corner."),
                  event("12", "Alfa FC", "Foul by X (Alfa).", "Z (Beta) wins a free kick in the defensive half."),
                  event("12", "Alfa FC", "Z (Beta) wins a free kick in the defensive half."),
                  event("13", "Alfa FC", "Foul by X (Alfa).", "Z (Beta) wins a free kick in the attacking half."),
                  {"text": "Lineups are announced"}]
    return {"commentary": commentary if events else commentary[-1:],
            "boxscore": {"teams": [
                {"team": {"id": "1", "displayName": "Alfa FC"}, "statistics": stats(
                    possessionPct=60, totalPasses=500, totalLongBalls=40, totalShots=15, shotsOnTarget=6,
                    foulsCommitted=10, totalTackles=10, interceptions=5, redCards=red)},
                {"team": {"id": "2", "displayName": "Beta"}, "statistics": stats(
                    possessionPct=40, totalPasses=300, totalLongBalls=60, totalShots=8)}]},
            "rosters": [{"team": {"id": "1"}, "roster": [
                {"starter": True, "athlete": {"displayName": "X"}, "stats": stats(totalGoals=1, totalShots=5)},
                {"starter": True, "athlete": {"displayName": "Guarda-redes"}, "stats": stats(totalGoals=0)}]}]}


def test_style_measures_transitions_set_pieces_pressing_and_players_for_both_sides():
    mine, theirs = side_game(summary(), "1"), side_game(summary(), "2")
    block = style_block("Alfa", [mine, mine])
    assert block["build_up"]["possession_style"] == "domina a posse"
    assert block["build_up"]["passing_style"] == "construção curta" and block["build_up"]["long_ball_share_pct"] == 8.0
    assert block["defending"]["opponent_passes_per_defensive_action"] == 12.0
    assert block["defending"]["fouls_in_opponent_half_pct"] == 50  # a falta repetida nos comentários conta uma vez
    assert block["transitions"]["fast_break_shots_total"] == 2 and block["transitions"]["fast_break_goals_total"] == 2
    assert block["set_pieces"]["shots_conceded_total"] == 2 and block["set_pieces"]["headed_shots_conceded_total"] == 2
    assert block["key_players"] == [{"name": "X", "starts": 2, "goals": 2, "assists": 0, "shots": 10}]
    other = style_block("Beta", [theirs])
    assert other["transitions"]["fast_break_goals_conceded_total"] == 1
    assert other["build_up"]["passing_style"] == "jogo direto"


def test_little_possession_is_never_called_a_low_block():
    data = brief()
    data.context["tactics"] = {"away_profile": {"possession_style": "bloco baixo"},
                               "records": [{"sentence": "Contra blocos baixos: 1 ponto"}]}
    request = str(GameReader.payload(data))
    assert "bloco" not in request and "pouca posse" in request and "equipas com pouca posse" in request


def test_leagues_without_commentary_have_no_transitions_instead_of_zeros():
    block = style_block("Alfa", [side_game(summary(events=False, red=1), "1")])
    assert "transitions" not in block and "set_pieces" not in block and block["defending"]["red_cards_total"] == 1
    assert side_game(summary(), "9") is None and side_game({}, "1") is None and style_block("A", []) == {}


def brief(style=True, news=True, game=GIRONA):
    context = {"style": {"home": style_block("Girona FC", [side_game(summary(), "1")]),
                         "away": style_block("Alavés", [side_game(summary(events=False), "2")])}} if style else {}
    return GameBrief(KING, game, "Girona", "Alavés", None, context,
                     [NewsItem("X lesionado", "Fora três semanas", "Marca", NOW)] if news else [])


ANSWER = {"sections": {"build_up": "O Girona tem 60% de posse.", "transitions": "Um golo em contra-ataque.",
                       "set_pieces": "Marcou 77 golos de canto.", "players": "X é o perigo.",
                       "absences": "X está fora (Marca).", "fit": "O Girona manda no jogo.", "odds": "1,50"},
          "lean": "home"}


def test_the_reading_keeps_only_known_topics_with_data_and_real_numbers():
    llm = ScriptedLLM(ANSWER)
    reading = GameReader(llm).read(brief())
    assert list(reading.sections) == ["build_up", "transitions", "players", "absences", "fit"]  # 77 foi inventado
    assert reading.lean == "home" and reading.missing == ["transições e bolas paradas"]
    assert "odds" not in llm.prompts[0][1] and "probability" not in llm.prompts[0][1]
    without_news = GameReader(ScriptedLLM(ANSWER)).read(brief(news=False))
    assert "absences" not in without_news.sections and "notícias" in without_news.missing


@pytest.mark.parametrize("error", [LLMError("x"), RuntimeError("rede")])
def test_a_failed_or_empty_reading_never_stops_the_report(error):
    failed, empty = GameReader(ScriptedLLM(ANSWER, error=error)).read_all([brief(), brief(style=False, news=False)])
    assert failed.sections == {} and empty.sections == {} and failed.lean == "none"
    text = plain("\n".join(ReportBuilder().readings([failed], date(2026, 12, 11))))
    assert "Sem leitura" in text and "Girona FC – Deportivo Alavés" in text


def test_every_analysed_game_is_read_even_without_any_bet(tmp_path):
    daily, notifier, store = cup_analysis(tmp_path, (KING,), {47: [MIRANDES, GIRONA]})
    daily.reader = GameReader(ScriptedLLM(ANSWER))
    daily.news.for_match = lambda *args: [NewsItem("X lesionado", "", "Marca", NOW)]
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    # 2 leituras + a da solução do dia (o jogo da aposta repete o encaixe no bloco 🎯)
    assert text.count("🧩 Encaixe: O Girona manda no jogo.") == 3 and "⚽ CD Mirandés – Deportivo La Coruña" in text
    assert len(store.picks) == 1 and len(store.readings) == 2  # o Mirandés não tem aposta, mas tem leitura
    assert store.readings[0]["reference"] and store.readings[0]["lean"] == "home"
    daily.run(NOW + timedelta(hours=1), force=True)
    assert len(StateStore(store.path).readings) == 2  # o mesmo jogo não se repete


def test_style_reuses_the_requests_of_the_match_context():
    client = FakeEspn()
    context = EspnMatchContext(client)
    fixture = context.find("esp.copa_del_rey", GIRONA.kickoff, ["Girona FC"], ["Deportivo Alavés"])
    context.blocks("esp.copa_del_rey", fixture, GIRONA.kickoff, "Girona FC", "Deportivo Alavés")
    count = len(client.calls)
    assert context.style(fixture, GIRONA.kickoff, "Girona FC", "Deportivo Alavés") == {}  # resumos sem as equipas
    assert len(client.calls) == count


def test_games_without_a_pinnacle_price_are_read_once_with_the_odds_of_both_houses(tmp_path):
    daily, notifier, store = cup_analysis(tmp_path, (PORTUGAL,), {138: [VIANENSE]})
    other = Book("Betclic", {138: [named("Betclic", "Vianense", "CD Mafra", (2.60, 2.8, 2.2))]})
    other.markets = other.corner_markets = lambda event: []
    daily.bookmakers.append(other)
    daily.reader = GameReader(ScriptedLLM(ANSWER))
    daily.news.for_match = lambda *args: [NewsItem("X lesionado", "", "Record", NOW)]
    assert daily.run(NOW) is True
    text = plain("\n".join(notifier.sent[0]))
    # uma leitura + o bloco da solução do dia, que sem a Pinnacle vem da inclinação da leitura (casa)
    assert text.count("⚽") == 2 and "1: 2,60 (Betclic) · X: 2,90 (Betano) · 2: 2,30 (Betano)" in text
    assert "sem Pinnacle não se avalia o valor" in text and "Ordem do dia: só a solução do dia" in text
    assert "sem a Pinnacle o valor não se mede" in text
    [pick] = store.picks
    assert pick["solution"] and pick["selection"] == "1" and pick["odds"] == 2.60 and pick["stake"] == 0.005
    assert store.readings[0]["reference"] is None
