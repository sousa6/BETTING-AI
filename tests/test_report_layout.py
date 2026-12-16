"""Testes do relatório da manhã com a explicação detalhada: ordem das mensagens, limites, HTML seguro e estratégia."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from betai.analyst import BetAnalyst
from betai.bookmakers import OddsEvent
from betai.explanation import TELEGRAM_LIMIT, Section, TelegramHtml
from betai.model import Probabilities
from betai.report import DayReport, ReportBuilder, plain
from betai.strategy import leg_from_bet, plan_day, safest_multiple
from betai.value import ValueBet

NOW = datetime(2026, 12, 11, 9, 5, tzinfo=UTC)
TEAM = {"team": "A", "position": 3, "played": 12, "points": 25, "form_last_6": "VVEDVV", "record_home": "5V 1E 0D",
        "goals_for_per_game": 2.1, "goals_against_per_game": 0.7, "over25_pct": 60, "btts_pct": 45}


class ScriptedLLM:
    """LLM falso com uma resposta fixa."""

    def __init__(self, answer):
        self.answer = answer

    def json(self, system, user, temperature=0.2):
        return self.answer


def bet(sections=None, high=False, filler=False, home="A & Filhos", stake=0.0077, edge=0.0747) -> ValueBet:
    """Aposta de teste (Pinnacle 48,4%, odd 2,22) com contexto e, se dadas, secções."""
    event = OddsEvent("Betclic", NOW + timedelta(hours=10), home, "B", {"1": 2.22, "X": 3.4, "2": 3.3}, "")
    b = ValueBet("Liga", "P1", event, home, "B", "1", 2.22, 0.5, 0.47, 0.484, edge, stake=stake,
                 prediction=Probabilities(0.5, 0.27, 0.23, 0.5, 0.5, 1.69, 0.93), high=high, filler=filler,
                 context={"home_team": TEAM, "away_team": TEAM | {"form_last_6": "DDEDVD"}},
                 reference_probability=0.484, verdict="confirm")
    b.analysis = "Resumo."
    b.sections = sections or []
    return b


def full_sections() -> list[Section]:
    """As 8 secções, cada uma no máximo (para medir o pior caso)."""
    facts = tuple("Facto longo com números 2,22 e 48% " + "z" * 150 for _ in range(3))
    return [Section(t, "Conclusão longa " + "w" * 180, () if t == "verdict" else facts)
            for t in ("price", "form", "market", "h2h", "tactics", "fatigue", "news", "verdict")]


def test_report_sends_summary_then_one_message_per_bet_then_the_list_and_the_strategy_last():
    bets = [bet(full_sections(), home=f"Casa {i}") for i in range(10)]
    high = [bet(full_sections(), high=True, home=f"Lista {i}", stake=0.0) for i in range(5)]
    legs = [leg_from_bet(b, 100) for b in bets + high]
    report = DayReport(date(2026, 12, 11), bets, 40, 12, avoided=["X – Y (Empate): lesões"], high=high,
                       strategy=plan_day(legs, 100), multiple=safest_multiple(legs), min_picks=3)
    messages = ReportBuilder(bankroll=100).build(report)
    assert all(TelegramHtml.visible_length(m) <= TELEGRAM_LIMIT and TelegramHtml.balanced(m) for m in messages)
    summary = plain(messages[0])
    assert "Ordem do dia: 10 apostas" in summary and "1️⃣ Casa 0 – B · hoje às 19:05" in summary
    assert "💰 0,77%" in summary and "Aposta exatamente estas stakes" in summary
    assert "💡" not in summary and "a estratégia do dia seguem nas próximas mensagens" in summary
    assert all(plain(m).count("💡 Porquê") == 1 for m in messages[1:11])
    assert "Alta probabilidade" in plain(messages[11])
    last = plain(messages[-1])
    assert "🧠 Estratégia do dia" in last and "Ficaram de fora" in last and "Aposta só o que podes perder" in last
    assert last.index("Estratégia do dia") < last.index("Ficaram de fora")


def test_bet_with_sections_shows_the_lead_bold_conclusions_and_form_dots():
    b = bet([Section("price", "Há valor.", ("48%",)), Section("verdict", "Mantém-se.")])
    b.risks = ["Dérbi"]
    html = ReportBuilder(bankroll=100).bet_block(0, b, NOW.date())
    assert "💡 <b>Porquê</b>\n<b>Resumo.</b>\n\n💶 <i>Preço</i>\n<b>Há valor.</b>\n• 48%" in html
    assert "💰 Stake: <b>0,77%</b> da banca (0,77 €)" in html and "⚠️ Dérbi" in html
    assert "📊 Forma: A &amp; Filhos 🟢🟢🟡🔴🟢🟢" in html and TelegramHtml.balanced(html)
    assert "aposta só a <b>2,11</b> ou mais" in html  # a odd mínima continua


def test_bet_without_sections_keeps_the_current_block():
    text = plain(ReportBuilder().bet_block(0, bet(), NOW.date()))
    assert "💡 Porquê: Resumo." in text and "Preço" not in text and "📊 Forma:" in text


def test_llm_output_with_markup_or_invented_numbers_renders_safely():
    answer = {"verdict": "confirm", "summary": "**Aposta forte** <script>alert(1)</script>",
              "risks": ["**Dérbi** & <b>chuva</b>", "Perdeu 97% dos jogos"],
              "sections": [{"topic": "price", "conclusion": "**Há valor** <i>claro</i> & 48%",
                            "facts": ["**48%** contra 45%", "Valor de 31,7% garantido"]},
                           {"topic": "form", "conclusion": "Venceu 87% dos jogos.", "facts": ["4V 1E 1D"]},
                           {"topic": "verdict", "conclusion": "Mantém-se </b> sem dúvidas."}]}
    reviewed = BetAnalyst(ScriptedLLM(answer)).review(bet(), [])
    html = ReportBuilder(bankroll=100).bet_block(0, reviewed, NOW.date())
    assert TelegramHtml.balanced(html) and "**" not in html and "<script>" not in html and "<i>claro</i>" not in html
    assert "<b>Há valor claro &amp; 48%</b>" in html
    assert "<b>Aposta forte &lt;script&gt;alert(1)&lt;/script&gt;</b>" in html  # etiquetas estranhas: texto
    assert "31,7" not in html and "87%" not in html and "97%" not in html  # números inventados caem
    assert "⚠️ Dérbi &amp; chuva" in html and "<b>Mantém-se sem dúvidas.</b>" in html


def test_a_day_without_bets_fits_in_one_message_with_the_strategy_and_the_footer():
    report = DayReport(date(2026, 12, 11), [], 20, 0, strategy=plan_day([], 100))
    messages = ReportBuilder(bankroll=100).build(report)
    assert len(messages) == 1
    text = plain(messages[0])
    assert "Ordem do dia: não apostar (0% da banca)" in text and "Hoje a melhor estratégia é não apostar" in text
    assert text.index("não apostar") < text.index("Aposta só o que podes perder")


def test_fillers_without_stake_are_listed_like_the_high_probability_list():
    filler = bet(filler=True, stake=0.0, edge=0.01, home="C")
    value = bet(home="V")
    report = DayReport(date(2026, 12, 11), [value, filler], 20, 2)
    text = plain("\n".join(ReportBuilder(bankroll=100).build(report)))
    assert "Ordem do dia: 1 aposta · total 0,77% da banca (0,77 €) · 1 complemento sem stake (não apostar)" in text
    assert "Vitória C · odd 2,22 🔸" in text and text.count("💰 Stake") == 1
    assert "Complemento sem stake: valor abaixo do mínimo, não apostar" in text
