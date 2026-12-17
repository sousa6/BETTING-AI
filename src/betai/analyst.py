"""Análise de cada aposta candidata com o LLM: padrões, confrontos diretos, tática, cansaço e notícias.

O LLM não calcula probabilidades nem stakes (isso é do modelo e das regras). Lê o contexto e decide se a aposta
se mantém ("confirm"), se deve ser reduzida ("caution") ou retirada ("avoid") — por exemplo, quando as notícias
mostram ausências importantes que os números não veem. Nunca pode aumentar a stake.

Explica também a aposta por secções (preço, forma, padrões do mercado, confrontos diretos, tática, cansaço, notícias,
veredicto), cada uma com uma conclusão (que o relatório põe a negrito) e os factos que a sustentam; ver
explanation.py (validação e desenho) e payload.py (o pedido).
"""

from __future__ import annotations

import json
import logging

from .explanation import (
    NumberGuard,
    SectionParser,
    available_topics,
    checked_text,
    complete,
    coverage,
    price_fallback,
)
from .llm import LLMClient, LLMError
from .markets import MARKET_NAMES
from .news import NewsItem
from .payload import build_payload
from .value import ValueBet

log = logging.getLogger(__name__)

VERDICTS = ("confirm", "caution", "avoid")

ANALYSIS_SYSTEM = """You are a careful football betting analyst. Write in European Portuguese (pt-PT).
You receive ONE candidate bet as JSON:
- "market" ("Resultado" = final result 1X2, "Handicap" = European handicap, "Intervalo" = half-time result,
  "Golos" = total goals over/under, "Ambas marcam" = both teams to score, "Cantos" = corners, "Hipótese
  dupla" = double chance, "Golos da equipa da casa/de fora" = goals of one team, "Golos na 1.ª parte" = first-half
  goals, "Resultado e golos" and "Ambas marcam e golos" = both conditions must happen), "selection" (plain
  words), "odds" and "bookmaker"; "boosted_from" (if present) = the normal odds before a bookmaker boost;
  "alternatives" (if present) = the same selection's odds at the other bookmaker.
- "probability_pct" = the chance of the selection. "probability_source": "pinnacle" = from Pinnacle, the sharpest
  bookmaker, without its margin; "model_and_bookmaker" = a mix of our goals model and the bookmaker (weaker);
  "corners_model" = our own corners estimate, no Pinnacle price (weaker). "odds_implied_pct" = the chance the odds pay
  for; "fair_odds" = the odds that match the chance; "min_odds_for_value" = the lowest odds that still have the
  minimum value; "expected_value_pct" = the average gain (+) or loss (−) per bet, in % of the stake.
- "model_probability_pct", "model_expected_goals": our results-only goals model (it does NOT know injuries,
  suspensions, rotation or motivation).
- "home_team"/"away_team": table position, points, form of the last 6 (oldest first; V win, E draw, D defeat) with
  counts, home or away record, goals for/against per game, % of games with over 2.5 goals and with both teams
  scoring, "failed_to_score_pct"/"clean_sheet_pct" (% of games without scoring/conceding), the last games with the
  opponent's level ("forte"/"médio"/"fraco", from the strength the model gives each
  team), "points_vs_expected" (+ = more points than expected against those opponents). "scope" (if
  present) = which games count; "sample_label" (if present) = quote it.
- "head_to_head": last meetings, most recent first. In every score the home team is written first, and "(em casa: X)"
  says whose ground it was: never place a game at the other team's ground or city.
- "tactics" (if present): usual formations and each team's record against the opponent's type of formation or
  style, with "games" and "sample_label".
- "style" (if present): each team's measured style in its last games: build-up (possession, long balls), defending
  ("opponent_passes_per_defensive_action": lower = more aggressive; "fouls_in_opponent_half_pct"), shots and goals after
  fast breaks and set pieces (totals over "games_with_events") and "key_players". Use it in "reading" and "tactics" to
  say how the two styles and the individuals fit together. Pressing height and low blocks are not measured: write "os
  números sugerem". Totals of 3 or less are weak evidence.
- "midweek" (if present): each team's last game, or last European or cup game ("facts": day, place, competition, days
  ago, how many of its usual players played 60+ minutes or the whole game) with "confidence_label".
- "corners" (if present): corner averages and the estimate for the line, with "source" ("pinnacle" or
  "corners_model") and "confidence_label".
- "cup" (if present): a cup tie, possibly between teams of different divisions: say so when the form or goals were
  made against weaker or stronger opposition. There is no model data: do not comment on its absence. The bet counts
  the score after 90 minutes (no extra time or penalties). Teams often
  rotate in cups: only rotation reported in the news counts for the verdict.
- "no_model" (if present): a league without historical data here. There is no model data: do not comment on its
  absence.
- "news": recent headlines ("[date · source] title — summary") or "(no recent news found)".

VERDICT
- "confirm": nothing in the news contradicts the bet;
- "caution": a relevant doubt in the news (a key player doubtful, rotation reported);
- "avoid": the news clearly weakens the selection (key absences on the selected side, key returns on the other,
  a much weaker line-up expected).
Form, streaks, opponent level, points_vs_expected, table, rest days, promotion, head-to-head, goal and corner
patterns, formations and midweek games are already in the Pinnacle price (tested on 15 000 past games: none
predicts results beyond it; formation matchups were tested too). Use them to EXPLAIN the bet, never as a reason for
"caution" or "avoid" when probability_source is "pinnacle"; otherwise only a strong contradiction in them can.
Only news the price may not have yet (injuries, suspensions, rotation, line-ups) can change the verdict. A midweek
game alone is not news; rotation or absences reported in the news are.

EXPLANATION
The reader is a casual bettor on a phone. Explain everything that was analysed, section by section, in plain pt-PT,
no jargon (no "edge", "Kelly", "modelo", "mercado", "probabilidade implícita", "xG"). Use the app's words: "odd"
(never "cotação"), "hipótese" (not "chance"), "valor". Impersonal voice (never "eu", "confirmo").
Each section has one "conclusion": ONE short sentence (max 20 words) saying what the data means for THIS bet (for
it, against it, or neutral); and 1-3 "facts": short phrases (max 20 words) with the numbers from the data that
support it. The conclusion is shown in bold by the app: plain text, no asterisks, markdown or HTML.
Sections, in this order. Write a section ONLY when its data is present; otherwise leave it out:
0. "reading" (when there is any team data or news): the football case for THIS selection. Combine form, goals,
   tactics, calendar and news into one conclusion: how the game is likely to go and whether that fits the selection.
   Facts: the 2-3 strongest findings, each starting with "A favor:" or "Contra:"; include at least one "Contra:" when
   the data has one. Never mention the odds or the value here. If the data does not support the selection, say so.
1. "price" (always): compare probability_pct with odds_implied_pct and say plainly whether the odds pay more than
   the chance (there is value) or less. Say where the chance comes from ("a Pinnacle, a casa de referência" or "a
   nossa estimativa"). The lines above the explanation already show the odds, the chance, the fair odds and the
   minimum odds: explain them in words, do not list the fair or minimum odds again. Boost: say so, with the normal
   odds. is_complement true: say plainly that it is a complement bet, the best option left on a day with few value
   bets: it has a small positive value, below the minimum we require. is_high_probability_list true:
   the bet is in a separate list of likely outcomes (>= 60%) with no recommended stake: say why it is likely and that
   its value is positive but below the minimum we require.
2. "form": form and the level of the opponents of both teams (who the wins and defeats came against),
   points_vs_expected, table. Wins against weak sides count less; draws or defeats against strong sides count less
   against a team.
3. "market": the patterns that matter for THIS market: goals for/against, over 2.5 and both-teams-score rates and
   model_expected_goals for goal markets; how often and by how much a team wins for a handicap; home or away record
   for a result; first halves for half-time; corner averages for corners.
4. "h2h": the meetings, with how many there are (few meetings say little).
5. "tactics": how the two formations and styles meet, in plain words, and what that suggests for THIS selection
   (fits it, goes against it, or neutral). Use formations and style, and at most one record per team against the
   opponent's profile: if you
   mention a record, quote its "sentence" word for word (it carries the sample_label). This is a reading of
   the game, already in the odds: never say that it raises the chance or predicts the result (tested: it does not).
6. "fatigue": the midweek games from "midweek" (day, place, competition, days ago, usual players who played); always
   quote the confidence_label. Never write that a team "will be tired" or "will rotate", nor how many players will be
   rested; context only unless the news reports rotation or absences.
7. "news": injuries, suspensions, line-ups, rotation: up to 4 facts, each naming the player or decision, the team and
   what it means for the bet, and ending with the source and date, e.g. "(Marca, 16/12)". If there are news but none
   of this, say so in the conclusion.
   Leave it out only when the news is "(no recent news found)".
8. "verdict" (always): the decision in plain words ("Mantém-se: …", "Com dúvidas: …", "Desaconselhada: …") and its
   reason (the news). If the news is "(no recent news found)", say that no recent news was found, so absences could
   not be checked. Say here, once, that form and the other patterns are already counted in the odds. No facts.
A pattern that goes against the bet is stated honestly in its section, never hidden.

FACTS
- Use ONLY the data given: never invent or assume players, injuries, coaches, styles, history, numbers or results,
  and add no outside football knowledge.
- Every number you write must be in the data; you may count items of a list (e.g. defeats in the last 6), but do not
  compute new averages, percentages or differences. Decimals with a comma (2,22); percentages rounded to whole
  numbers (63,7 → 64%).
- Name the teams as in "match". Say when a sample is small (few games).

Reply with JSON:
{"verdict": "confirm"|"caution"|"avoid",
 "summary": "one short sentence in pt-PT: the main football reason for the bet, not the price",
 "sections": [{"topic": "reading"|"price"|"form"|"market"|"h2h"|"tactics"|"fatigue"|"news"|"verdict",
               "conclusion": "one short sentence in pt-PT",
               "facts": ["short fact with numbers in pt-PT", ...]}],  // 1-3 facts (news: up to 4); none in "verdict"
 "risks": ["short risk in pt-PT, max 8 words", ...]}  // 0-2: about the match (absences, doubts, a pattern against
                                                      // the bet), not the price"""


class BetAnalyst:
    """Pede ao LLM a decisão e a explicação por secções de cada candidata (nunca aumenta a stake).

    As secções são validadas contra os dados do pedido (explanation.SectionParser + NumberGuard): tópicos sem dados
    e números que não estão nos dados caem; o preço e o veredicto são completados pelo código quando faltam.
    """

    def __init__(self, llm: LLMClient, min_edge: float = 0.02) -> None:
        """Cria o analista.

        Args:
            llm: Cliente LLM.
            min_edge: Valor mínimo das apostas de valor (para a odd mínima no pedido, se a aposta não trouxer o seu).
        """
        self.llm = llm
        self.min_edge = min_edge

    def review(self, bet: ValueBet, news: list[NewsItem]) -> ValueBet:
        """Preenche a decisão, o resumo, as secções, os riscos e as notícias (a aposta é alterada e devolvida).

        Se o LLM falhar, a aposta segue com "caution" (stake reduzida), sem secções: o relatório usa o porquê escrito
        pelo código.
        """
        payload = build_payload(bet, news, MARKET_NAMES, self.min_edge)
        bet.coverage = coverage(payload, [n.source for n in news])
        try:
            answer = self.llm.json(ANALYSIS_SYSTEM, json.dumps(payload, ensure_ascii=False))
        except LLMError as exc:
            log.warning("Análise indisponível para %s: %s", payload["match"], exc)
            bet.verdict = "caution"
            bet.risks = ["Notícias não analisadas: stake reduzida"]
            return bet
        verdict = str(answer.get("verdict", "")).lower()
        bet.verdict = verdict if verdict in VERDICTS else "caution"
        guard = NumberGuard(payload)
        bet.analysis = checked_text(answer.get("summary") or answer.get("why"), guard)
        bet.risks = [r for r in (checked_text(x, guard, 120) for x in answer.get("risks") or []) if r][:2]
        sections = SectionParser(available_topics(payload), guard).parse(answer.get("sections"))
        price = price_fallback(bet.probability, bet.odds, bet.edge, bet.reference_probability is not None,
                               bet.filler, bet.high)
        bet.sections = complete(sections, price, bet.verdict)
        news_facts = next((list(s.facts) for s in bet.sections if s.topic == "news"), [])
        bet.news = news_facts or [n for n in (checked_text(x, guard) for x in answer.get("news_points") or []) if n][:3]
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
