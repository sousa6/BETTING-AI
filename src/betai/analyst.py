"""Análise de cada aposta candidata com o LLM: padrões, confrontos diretos e notícias.

O LLM não calcula probabilidades nem stakes (isso é do modelo e das regras). Lê o contexto e decide se a aposta
se mantém ("confirm"), se deve ser reduzida ("caution") ou retirada ("avoid") — por exemplo, quando as notícias
mostram ausências importantes que os números não veem. Nunca pode aumentar a stake.
"""

from __future__ import annotations

import json
import logging

from .llm import LLMClient, LLMError
from .news import NewsItem
from .value import ValueBet

log = logging.getLogger(__name__)

VERDICTS = ("confirm", "caution", "avoid")

ANALYSIS_SYSTEM = """You are a careful football betting analyst. Write in European Portuguese (pt-PT).
You receive ONE candidate bet: the selection and odds, the probabilities of a goals model (results-based, it does
NOT know injuries, suspensions, rotation or motivation) and of the market, the teams' result patterns, the
head-to-head and recent news. Decide whether the bet still makes sense:
- "confirm": nothing in the news or patterns contradicts it;
- "caution": a relevant doubt (a key player doubtful, rotation likely, poor recent form the model may underrate);
- "avoid": the news clearly weakens the selection (key absences on the selected side, key returns on the other,
  a much weaker line-up expected) or the patterns strongly contradict it.
Use ONLY the information given. Never invent players, injuries, numbers or results. If the news says nothing
relevant, say so and judge from the patterns.
Reply with JSON:
{"verdict": "confirm"|"caution"|"avoid",
 "summary": "2-3 sentences in pt-PT: why the bet has (or has not) value, citing the patterns/numbers given",
 "risks": ["short risk in pt-PT", ...],          // 0-3
 "news_points": ["short relevant news fact in pt-PT", ...]}  // 0-3, only facts present in the news"""


class BetAnalyst:
    """Pede ao LLM a análise de cada candidata e aplica a decisão (nunca aumenta a stake)."""

    def __init__(self, llm: LLMClient) -> None:
        """Cria o analista com o cliente LLM."""
        self.llm = llm

    def review(self, bet: ValueBet, news: list[NewsItem]) -> ValueBet:
        """Preenche a decisão, o resumo, os riscos e as notícias da aposta (é alterada e devolvida).

        Se o LLM falhar, a aposta segue com "caution" (stake reduzida) e a nota de que não foi analisada.
        """
        payload = {
            "match": f"{bet.event.home} - {bet.event.away}", "league": bet.league,
            "kickoff_utc": bet.event.kickoff.isoformat(), "selection": bet.selection_label, "odds": bet.odds,
            "model_probability_pct": round(100 * bet.model_probability, 1),
            "market_probability_pct": round(100 * bet.market_probability, 1),
            "blended_probability_pct": round(100 * bet.probability, 1), "expected_value_pct": round(100 * bet.edge, 1),
            "model_expected_goals": [round(bet.prediction.expected_home, 2), round(bet.prediction.expected_away, 2)]
            if bet.prediction else None,
            **bet.context,
            "news": [n.as_text() for n in news] or ["(no recent news found)"],
        }
        try:
            answer = self.llm.json(ANALYSIS_SYSTEM, json.dumps(payload, ensure_ascii=False))
        except LLMError as exc:
            log.warning("Análise indisponível para %s: %s", payload["match"], exc)
            bet.verdict, bet.analysis = "caution", "Análise de notícias indisponível: stake reduzida por precaução."
            return bet
        verdict = str(answer.get("verdict", "")).lower()
        bet.verdict = verdict if verdict in VERDICTS else "caution"
        bet.analysis = str(answer.get("summary") or "").strip()
        bet.risks = [str(r).strip() for r in answer.get("risks") or [] if str(r).strip()][:3]
        bet.news = [str(n).strip() for n in answer.get("news_points") or [] if str(n).strip()][:3]
        return bet
