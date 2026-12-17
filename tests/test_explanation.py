"""Testes da explicação por secções: validação, HTML seguro, orçamento, mensagens, pedido ao LLM e analista."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from betai.analyst import ANALYSIS_SYSTEM, BetAnalyst
from betai.bookmakers import OddsEvent
from betai.explanation import (
    SEPARATOR,
    ExplanationRenderer,
    NumberGuard,
    Section,
    SectionParser,
    TelegramHtml,
    available_topics,
    checked_text,
    complete,
    price_fallback,
    split_messages,
)
from betai.llm import LLMError
from betai.markets import MARKET_NAMES
from betai.model import Probabilities
from betai.news import NewsItem
from betai.payload import build_payload, form_counts, probability_source
from betai.value import ValueBet

NOW = datetime(2026, 12, 11, 9, 5, tzinfo=UTC)
TEAM = {"team": "A", "position": 3, "played": 12, "points": 25, "form_last_6": "VVEDVV", "record_home": "5V 1E 0D",
        "goals_for_per_game": 2.1, "goals_against_per_game": 0.7, "over25_pct": 60, "btts_pct": 45,
        "points_vs_expected": 1.2}
PAYLOAD = {"match": "A & Filhos - B", "odds": 2.22, "probability_pct": 48.4, "odds_implied_pct": 45.0,
           "fair_odds": 2.07, "home_team": TEAM, "away_team": TEAM | {"team": "B"},
           "head_to_head": ["12/04/2026 A 2-1 B"], "news": ["(no recent news found)"]}


class ScriptedLLM:
    """LLM falso: devolve sempre a mesma resposta (ou lança o erro); guarda os pedidos."""

    def __init__(self, answer: dict | None = None, error: Exception | None = None):
        self.answer, self.error, self.prompts = answer, error, []

    def json(self, system, user, temperature=0.2):
        self.prompts.append((system, user))
        if self.error:
            raise self.error
        return self.answer


def section(topic: str, facts: int = 2, size: int = 60) -> dict:
    """Secção em bruto como o LLM a daria (factos só com números dos dados)."""
    return {"topic": topic, "conclusion": f"Conclusão de {topic} com 48% de hipóteses.",
            "facts": [f"Facto {i} de {topic}: odd 2,22 " + "x" * size for i in range(facts)]}


def value_bet(high: bool = False, filler: bool = False, market: str = "1x2", context: dict | None = None,
              reference: float | None = 0.484) -> ValueBet:
    """Aposta de teste com contexto."""
    event = OddsEvent("Betclic", NOW + timedelta(hours=10), "A & Filhos", "B", {"1": 2.22, "X": 3.4, "2": 3.3}, "")
    return ValueBet("Liga", "P1", event, "A", "B", "1", 2.22, 0.5, 0.47, 0.484, 0.0747, stake=0.0077,
                    prediction=Probabilities(0.5, 0.27, 0.23, 0.5, 0.5, 1.69, 0.93), high=high, filler=filler,
                    market=market, context=context if context is not None else
                    {"home_team": TEAM, "away_team": TEAM | {"form_last_6": "DDEDVD"}, "head_to_head": []},
                    reference_probability=reference, verdict="confirm")


# ---------------------------------------------------------------- HTML seguro

def test_inline_escapes_everything_and_converts_bold_pairs():
    assert TelegramHtml.inline("A <script> & **forte** vs B") == "A &lt;script&gt; &amp; <b>forte</b> vs B"
    assert TelegramHtml.inline("**a** e **b**") == "<b>a</b> e <b>b</b>"
    assert TelegramHtml.inline("só ** um par") == "só  um par"  # ** sem par: retirado
    assert TelegramHtml.inline("**forte**", bold_marks=False) == "forte"
    assert TelegramHtml.inline("<b>tentativa</b>") == "&lt;b&gt;tentativa&lt;/b&gt;"  # etiquetas do LLM: texto


@pytest.mark.parametrize(("html", "ok"), [
    ("<b>a</b> <i>b</i>", True), ("<b><i>a</i></b>", True), ("<b>a", False), ("<b>a</i>", False),
    ("a</b>", False), ("<a href='x'>a</a>", False), ("<script>", False), ("2 < 3", False), ("2 &lt; 3", True),
])
def test_balanced_accepts_only_closed_allowed_tags(html, ok):
    assert TelegramHtml.balanced(html) is ok


def test_visible_length_counts_like_telegram():
    assert TelegramHtml.visible_length("<b>ab</b>") == 2
    assert TelegramHtml.visible_length("&lt;&amp;") == 2
    assert TelegramHtml.visible_length("🎯") == 2 and TelegramHtml.visible_length("1️⃣") == 3


# ---------------------------------------------------------------- dados e números

def test_available_topics_follow_the_data():
    assert available_topics(PAYLOAD) == {"reading", "price", "verdict", "form", "market", "h2h"}
    more = PAYLOAD | {"head_to_head": [], "tactics": {"home_usual_formation": "4-3-3"}, "midweek": [{"team": "A"}],
                      "news": ["[10/12 · X] Lesão do capitão"]}
    assert available_topics(more) == {"reading", "price", "verdict", "form", "market", "tactics", "fatigue", "news"}
    assert "market" in available_topics({"corners": {"line": 9.5}})
    assert "fatigue" in available_topics({"fatigue": [{"team": "A"}]})  # sinónimo de "midweek"


def test_number_guard_accepts_data_numbers_and_rejects_invented_ones():
    guard = NumberGuard(PAYLOAD | {"share": 0.637, "balance": -2.6})
    assert guard.unsupported("A Pinnacle dá 48% e a odd 2,22 paga como 45%; justa 2,07.") == []
    assert guard.unsupported("Marca 2,1 golos e sofre 0,7; 4 vitórias em 6; 64% de hipóteses; 2,6 pontos") == []
    assert guard.unsupported("12/04/2026: A 2-1 B") == []
    assert guard.unsupported("Ganhou 73% dos jogos e marca 3,4 golos") == ["73", "3,4"]
    assert guard.unsupported("odd 2,30") == ["2,30"]


def test_number_guard_accepts_the_numbers_the_prompt_itself_gives():
    guard = NumberGuard(PAYLOAD)
    assert guard.unsupported("mais de 2,5 golos em 62% dos jogos") == ["62"]  # 2,5 vem do prompt; 62 não está
    assert guard.unsupported("lista dos resultados com 60% ou mais; 90 minutos; 15 000 jogos testados") == []


def test_complete_adds_the_code_price_and_verdict_only_when_missing():
    price = price_fallback(0.484, 2.22, 0.0747, pinnacle=True)
    done = complete([Section("form", "Boa forma.")], price, "caution")
    assert [s.topic for s in done] == ["price", "form", "verdict"] and "dúvidas" in done[-1].conclusion
    llm_price = Section("price", "Do LLM.")
    assert complete([llm_price, Section("verdict", "Mantém-se.")], price, "confirm")[0] is llm_price
    assert complete([], price, "confirm") == []  # sem secções: fica o bloco atual


def test_form_counts_and_checked_text():
    assert form_counts("VVEDVV") == "4V 1E 1D"
    guard = NumberGuard(PAYLOAD)
    assert checked_text("  **Há valor:** <b>48%</b>  ", guard) == "Há valor: 48%"
    assert checked_text("Ganhou 73% dos jogos", guard) == "" and checked_text(None) == ""


# ---------------------------------------------------------------- leitura das secções

def test_parser_keeps_known_topics_with_data_in_reading_order():
    parser = SectionParser(available_topics(PAYLOAD), NumberGuard(PAYLOAD))
    raw = [section("verdict"), section("h2h"), section("tactics"), section("price"), section("price"),
           {"topic": "mood", "conclusion": "x"}, section("form", facts=5), "lixo"]
    parsed = parser.parse(raw)
    assert [s.topic for s in parsed] == ["price", "form", "h2h", "verdict"]  # tactics sem dados; ordem fixa
    assert len(parsed[1].facts) == 3 and parsed[-1].facts == ()  # máximo 3 factos; veredicto sem factos
    assert any("tactics: sem dados" in d for d in parser.dropped)
    assert parser.parse("não é lista") == [] and parser.parse(None) == []


def test_parser_cleans_markup_and_drops_invented_numbers():
    parser = SectionParser(available_topics(PAYLOAD), NumberGuard(PAYLOAD))
    parsed = parser.parse([
        {"topic": "price", "conclusion": "**Há valor:** a odd paga mais.", "facts": ["• <b>48%</b> de hipóteses",
                                                                                   "Ganhou 73% dos jogos"]},
        {"topic": "form", "conclusion": "A marca 3,4 golos por jogo.", "facts": ["2,1 golos por jogo"]},
    ])
    assert parsed == [Section("price", "Há valor: a odd paga mais.", ("48% de hipóteses",))]
    assert any("73" in d for d in parser.dropped) and any("form: conclusão" in d for d in parser.dropped)


def test_parser_takes_a_lone_fact_string_as_one_fact_never_as_letters():
    parser = SectionParser(available_topics(PAYLOAD), NumberGuard(PAYLOAD))
    parsed = parser.parse([{"topic": "price", "conclusion": "Há valor.", "facts": "48% de hipóteses"},
                           {"topic": "form", "conclusion": "Boa forma.", "facts": {"x": 1}}])
    assert [s.facts for s in parsed] == [("48% de hipóteses",), ()]


def test_price_fallback_wording():
    value = price_fallback(0.484, 2.22, 0.0747, pinnacle=True)
    assert value.conclusion.startswith("Há valor") and "48%" in value.facts[0] and "2,22" in value.facts[0]
    assert "45%" in value.facts[0] and "Pinnacle" in value.facts[0]
    assert "complemento" in price_fallback(0.6, 1.5, -0.01, True, filler=True).conclusion
    assert "paga menos" in price_fallback(0.64, 1.46, -0.07, True, high=True).conclusion
    assert price_fallback(0.5, 2.1, 0.05, pinnacle=False).facts[0].startswith("Estimamos")


# ---------------------------------------------------------------- desenho

def test_render_bolds_each_conclusion_and_lists_facts():
    sections = [Section("price", "Há valor <já>.", ("48% contra 45%",)), Section("market", "Golos: neutro.", ()),
                Section("verdict", "Mantém-se.")]
    html = ExplanationRenderer().render(sections, "totals", "caution", ["Dérbi & chuva"])
    assert "💶 <i>Preço</i>\n<b>Há valor &lt;já&gt;.</b>\n• 48% contra 45%" in html
    assert "⚽ <i>Golos</i>\n<b>Golos: neutro.</b>" in html
    assert "🟠 <i>Veredicto</i>\n<b>Mantém-se.</b>\n⚠️ Dérbi &amp; chuva" in html
    assert html.count("<b>") == 3 and TelegramHtml.balanced(html)


def test_render_adds_risks_without_a_verdict_section_and_compact_keeps_one_fact():
    html = ExplanationRenderer(compact=True).render([Section("price", "Valor.", ("um", "dois"))], "1x2", "confirm",
                                                    ["Lesão"])
    assert "• um" in html and "dois" not in html and "✅ <i>Veredicto</i>" in html and "⚠️ Lesão" in html


def test_corners_market_gets_its_own_title():
    html = ExplanationRenderer().render([Section("market", "Muitos cantos.", ())], "corners", "confirm")
    assert "🚩 <i>Cantos</i>" in html


def test_budget_trims_the_least_important_first_and_keeps_price_and_verdict():
    raw = [section(t, facts=3, size=120) for t in ("price", "form", "market", "h2h", "tactics", "fatigue", "news")]
    raw.append({"topic": "verdict", "conclusion": "Mantém-se."})
    payload = PAYLOAD | {"tactics": {"x": 1}, "midweek": [{"y": 1}], "news": ["[10/12 · X] notícia"]}
    sections = SectionParser(available_topics(payload), NumberGuard(payload)).parse(raw)
    full = ExplanationRenderer(budget=100_000).render(sections, "1x2", "confirm")
    trimmed = ExplanationRenderer(budget=2000).render(sections, "1x2", "confirm")
    assert TelegramHtml.visible_length(full) > 2000 >= TelegramHtml.visible_length(trimmed)
    assert "Facto 1 de tactics" not in trimmed and "Facto 1 de news" in trimmed  # tática corta antes de notícias
    tiny = ExplanationRenderer(budget=50).render(sections, "1x2", "confirm")
    assert "Preço" in tiny and "Veredicto" in tiny and "Tática" not in tiny


# ---------------------------------------------------------------- mensagens

def test_split_never_exceeds_the_limit_nor_cuts_a_tag():
    blocks = [f"<b>Bloco {i}</b>\n" + "\n".join(f"• linha <i>{j}</i> " + "y" * 80 for j in range(30))
              for i in range(5)]
    messages = split_messages([blocks[0], SEPARATOR, *blocks[1:]], limit=1000)
    assert all(TelegramHtml.visible_length(m) <= 1000 and TelegramHtml.balanced(m) for m in messages)
    assert not any(m.startswith(SEPARATOR) for m in messages)
    assert "".join(messages).count("Bloco") == 5


def test_split_measures_emojis_like_telegram():
    block = "🎯" * 1500  # 1500 caracteres no Python, 3000 unidades no Telegram
    assert len(split_messages([block, block], limit=4096)) == 2


def test_a_single_huge_line_is_cut_by_telegram_units_without_breaking_entities():
    line = "⚠️ Avisos: " + " · ".join(f"🎯 A & B {i}" for i in range(900))  # muito acima das 4096 unidades
    messages = split_messages([line], limit=4096)
    assert len(messages) == 1 and TelegramHtml.visible_length(messages[0]) <= 4096
    assert "&amp;" in messages[0] and not messages[0].rstrip().endswith("&amp")


# ---------------------------------------------------------------- pedido ao LLM

def test_payload_has_the_precomputed_numbers_and_no_bookmaker_probability_with_pinnacle():
    payload = build_payload(value_bet(), [], MARKET_NAMES)
    assert payload["odds_implied_pct"] == 45.0 and payload["fair_odds"] == 2.07
    assert payload["min_odds_for_value"] == 2.11 and payload["probability_source"] == "pinnacle"
    assert "market_probability_pct" not in payload and payload["home_team"]["form_last_6_counts"] == "4V 1E 1D"
    assert "head_to_head" not in payload and payload["news"] == ["(no recent news found)"]  # vazios fora


def test_payload_marks_complement_and_high_lists_without_min_odds():
    for b in (value_bet(filler=True), value_bet(high=True)):
        assert "min_odds_for_value" not in build_payload(b, [], MARKET_NAMES)


def test_payload_passes_the_other_agents_blocks_and_resolves_the_fatigue_alias():
    tactics = {"home_usual_formation": "4-2-3-1", "records_vs_opponent_profile": [
        {"team": "A", "opponent_profile": "defesa a 3", "games": 5, "sample_label": "amostra pequena (5 jogos)"}]}
    fatigue = [{"team": "B", "days_rest": 3, "confidence_label": "minutos reais (ESPN)"}]
    corners = {"line": 9.5, "source": "corners_model", "confidence_label": "estimativa própria"}
    bet = value_bet(market="corners", reference=None,
                    context={"tactics": tactics, "fatigue": fatigue, "corners": corners})
    payload = build_payload(bet, [], MARKET_NAMES)
    assert payload["tactics"] == tactics and payload["midweek"] == fatigue and "fatigue" not in payload
    assert payload["corners"] == corners and payload["market"] == "Cantos"
    assert payload["probability_source"] == "corners_model" and "market_probability_pct" in payload
    assert available_topics(payload) >= {"tactics", "fatigue", "market"}
    assert probability_source(value_bet(reference=None), {}) == "model_and_bookmaker"
    assert probability_source(value_bet(), {"probability_source": "x"}) == "x"


def test_prompt_documents_every_section_and_block():
    for word in ('"price"', '"form"', '"market"', '"h2h"', '"tactics"', '"fatigue"', '"news"', '"verdict"',
                 '"midweek"', '"corners"', "sample_label", "confidence_label", "conclusion"):
        assert word in ANALYSIS_SYSTEM


# ---------------------------------------------------------------- analista

def test_analyst_parses_sections_and_guards_them():
    answer = {"verdict": "confirm", "summary": "A em boa forma.", "risks": ["Dérbi", "Perdeu 97% dos jogos"],
              "sections": [{"topic": "form", "conclusion": "A está bem.", "facts": ["4V 1E 1D", "Marca 3,9 golos"]},
                           {"topic": "tactics", "conclusion": "Inventado.", "facts": []},
                           {"topic": "news", "conclusion": "Capitão volta.", "facts": ["Capitão treinou"]},
                           {"topic": "verdict", "conclusion": "Mantém-se."}]}
    llm = ScriptedLLM(answer)
    news = [NewsItem("Capitão volta", "treinou", "Record", NOW)]
    b = BetAnalyst(llm).review(value_bet(), news)
    assert b.verdict == "confirm" and b.analysis == "A em boa forma." and b.risks == ["Dérbi"]
    assert [s.topic for s in b.sections] == ["price", "form", "news", "verdict"]  # preço do código; sem tática
    assert b.sections[0].facts[0].startswith("A Pinnacle") and b.sections[1].facts == ("4V 1E 1D",)
    assert b.news == ["Capitão treinou"]
    sent = json.loads(llm.prompts[0][1])
    assert sent["odds_implied_pct"] == 45.0 and sent["min_odds_for_value"] == 2.11


def test_analyst_uses_its_minimum_edge_for_the_minimum_odds():
    llm = ScriptedLLM({"verdict": "confirm"})
    b = value_bet()
    b.required_edge = None
    BetAnalyst(llm, min_edge=0.05).review(b, [])
    assert json.loads(llm.prompts[0][1])["min_odds_for_value"] == round(1.05 / 0.484, 2)


def test_analyst_failure_keeps_the_bet_with_caution_and_no_sections():
    b = BetAnalyst(ScriptedLLM(error=LLMError("timeout"))).review(value_bet(), [])
    assert b.verdict == "caution" and b.sections == [] and b.risks


def test_analyst_replaces_a_verdict_with_invented_numbers_by_the_code_text():
    answer = {"verdict": "caution", "summary": "Testado em 12 345 jogos.", "sections": [
        {"topic": "price", "conclusion": "Há valor.", "facts": []},
        {"topic": "verdict", "conclusion": "Testado em 12 345 jogos."}]}
    b = BetAnalyst(ScriptedLLM(answer)).review(value_bet(), [])
    assert [s.topic for s in b.sections] == ["price", "verdict"] and b.sections[-1].conclusion.startswith("Com dúvidas")
    assert b.analysis == ""  # o resumo com números inventados também cai


def test_analyst_without_valid_sections_falls_back_to_the_summary():
    b = BetAnalyst(ScriptedLLM({"verdict": "maybe", "why": "Antigo.", "sections": "x"})).review(value_bet(), [])
    assert b.verdict == "caution" and b.sections == [] and b.analysis == "Antigo."
