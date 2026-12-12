"""Análise de cada aposta candidata com o LLM: padrões, confrontos diretos e notícias.

O LLM não calcula probabilidades nem stakes (isso é do modelo e das regras). Lê o contexto e decide se a aposta
se mantém ("confirm"), se deve ser reduzida ("caution") ou retirada ("avoid") — por exemplo, quando as notícias
mostram ausências importantes que os números não veem. Nunca pode aumentar a stake.
"""

from __future__ import annotations

import json
import logging

from .llm import LLMClient, LLMError
from .markets import MARKET_NAMES
from .news import NewsItem
from .value import ValueBet

log = logging.getLogger(__name__)

VERDICTS = ("confirm", "caution", "avoid")

ANALYSIS_SYSTEM = """You are a careful football betting analyst. Write in European Portuguese (pt-PT).
You receive ONE candidate bet: the market ("Resultado" = final result 1X2, "Handicap" = European handicap,
"Intervalo" = half-time result, "Golos" = total goals over/under, "Ambas marcam" = both teams to score), the
selection (in plain words) and odds, the chance of the selection ("probability_pct": from Pinnacle, the sharpest
bookmaker, without its margin, when "probability_source" is "pinnacle"; otherwise a mix of our goals model and the
bookmaker), the goals model's own probability (results-based, it does NOT know injuries, suspensions, rotation or
motivation), the teams' result patterns, the head-to-head and recent news. Decide whether the bet still makes sense:
- "confirm": nothing in the news or patterns contradicts it;
- "caution": a relevant doubt (a key player doubtful, rotation likely, poor recent form the model may underrate);
- "avoid": the news clearly weakens the selection (key absences on the selected side, key returns on the other,
  a much weaker line-up expected) or the patterns strongly contradict it.
Use ONLY the information given. Never invent players, injuries, numbers or results.
Weigh recent form by the level of the opponents ("forte"/"médio"/"fraco", from the strength the model gives each
team): wins against weak sides count less, draws/defeats against strong sides count less against a team.
"points_vs_expected" says whether a team got more (+) or fewer (-) points than expected against those opponents.
"tactics" (if present): each team's usual formation and style and at most one record per team against the
opponent's profile, as a ready "sentence" with its "sample_label". Context only: if you mention a record, quote its
sentence word for word; never use it for the verdict, the risks or the stake (records against profiles were tested on
past games and do not predict results beyond the price).
"midweek" (if present): a team's European or cup game in the last days and how many of its usual players played
("facts"). It is already in the Pinnacle price (tested on about 1 400 games): context only, at most one clause; never
write that a team "will be tired" or "will rotate"; never a reason for "caution" or "avoid" (only news of rotation or
absences can be).
The "why" is read by a casual bettor on a phone: plain pt-PT, no jargon (no "edge", "Kelly", "modelo", "mercado",
"probabilidade implícita"), 2-3 short sentences. Say why this team/result is a good bet using 2-3 concrete facts from
the data that matter for THAT market (e.g. goals scored/conceded and over 2.5 / btts rates for goal markets, how
often a team wins by 2+ for a handicap, form and who it came against for results, news) and, in a few words,
that the odds pay more than the estimated chance. If is_high_probability_list is true, the bet is in a separate
list of likely outcomes (>= 60%) with no recommended stake: explain why it is likely, and say plainly if the
expected value is negative (the odds pay less than the chance justifies). If is_complement is true, say plainly
that it is a complement bet,
the best option left on a day with few value bets, without the minimum value.
Reply with JSON:
{"verdict": "confirm"|"caution"|"avoid",
 "why": "2-3 short sentences in pt-PT (see above)",
 "risks": ["short risk in pt-PT, max 8 words", ...],  // 0-2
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
            "kickoff_utc": bet.event.kickoff.isoformat(), "market": MARKET_NAMES.get(bet.market, bet.market),
            "selection": bet.selection_label, "odds": bet.odds,
            "model_probability_pct": round(100 * bet.model_probability, 1),
            "market_probability_pct": round(100 * bet.market_probability, 1),
            "probability_pct": round(100 * bet.probability, 1), "expected_value_pct": round(100 * bet.edge, 1),
            "probability_source": "pinnacle" if bet.reference_probability is not None else "model_and_bookmaker",
            "bookmaker": bet.event.bookmaker,
            "is_complement": bet.filler, "is_high_probability_list": bet.high,
            "model_expected_goals": [round(bet.prediction.expected_home, 2), round(bet.prediction.expected_away, 2)]
            if bet.prediction else None,
            **bet.context,
            "news": [n.as_text() for n in news] or ["(no recent news found)"],
        }
        try:
            answer = self.llm.json(ANALYSIS_SYSTEM, json.dumps(payload, ensure_ascii=False))
        except LLMError as exc:
            log.warning("Análise indisponível para %s: %s", payload["match"], exc)
            bet.verdict = "caution"
            bet.risks = ["Notícias não analisadas: stake reduzida"]
            return bet
        verdict = str(answer.get("verdict", "")).lower()
        bet.verdict = verdict if verdict in VERDICTS else "caution"
        bet.analysis = str(answer.get("why") or answer.get("summary") or "").strip()
        bet.risks = [str(r).strip() for r in answer.get("risks") or [] if str(r).strip()][:2]
        bet.news = [str(n).strip() for n in answer.get("news_points") or [] if str(n).strip()][:3]
        return bet


PERFORMANCE_SYSTEM = """You review a day of football bets suggested by a betting model. Write in European Portuguese.
You receive each bet (match, selection, odds, estimated probability, expected value, stake as % of bankroll, whether
it was a value bet or a "complement" bet without the minimum value, the news-analysis verdict, the final score and
the result) and the day's and last 30 days' totals.
Write a short, honest review: what went right or wrong, whether the losses were bad luck (e.g. a 60% favourite
losing) or bad picks, and whether complement bets helped or hurt. One day is a tiny sample: never conclude that the
model works or fails from it, and never promise future results. Use ONLY the data given; never invent events.
Plain pt-PT for a casual bettor reading on a phone, no jargon (no "edge", "Kelly", "ROI" explanations).
Reply with JSON: {"review": "2-3 short sentences in pt-PT"}"""


class PerformanceAnalyst:
    """Comentário curto do LLM sobre o resultado das apostas do dia."""

    def __init__(self, llm: LLMClient) -> None:
        """Cria o analista com o cliente LLM."""
        self.llm = llm

    def review(self, picks: list[dict], totals: dict) -> str:
        """Comentário do dia em pt-PT; vazio se não houver apostas liquidadas ou se o LLM falhar."""
        settled = [p for p in picks if p["status"] in ("won", "lost")]
        if not settled:
            return ""
        payload = {"bets": [{k: p.get(k) for k in ("match", "selection_label", "odds", "probability", "edge", "stake",
                                                   "filler", "verdict", "score", "status", "profit")}
                            for p in picks], "totals": totals}
        try:
            answer = self.llm.json(PERFORMANCE_SYSTEM, json.dumps(payload, ensure_ascii=False))
        except LLMError as exc:
            log.warning("Comentário da performance indisponível: %s", exc)
            return ""
        return str(answer.get("review") or "").strip()
