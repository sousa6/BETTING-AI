"""Leitura de cada jogo analisado, com ou sem aposta: como as duas equipas jogam e como o jogo deve encaixar.

Para todos os jogos do dia (não só os que passam no preço) junta o estilo medido (style.py), a forma, os confrontos, o
calendário e as notícias, e pede ao LLM uma leitura curta: construção e pressão, transições, bolas paradas, jogadores,
ausências e o encaixe. Os textos com números que não estão nos dados caem (explanation.NumberGuard).

A leitura não muda a probabilidade, o valor nem a stake: os testes com jogos passados não mostraram que estes padrões
acrescentem ao preço da Pinnacle. A inclinação ("lean") fica registada com o preço do momento para se poder medir se
acerta mais do que ele; só então poderia entrar no cálculo.
"""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .bookmakers import SELECTIONS, OddsEvent
from .config import League
from .explanation import NumberGuard, checked_text
from .llm import LLMClient, LLMError
from .model import Probabilities
from .news import NewsItem
from .payload import NO_NEWS, context_blocks
from .style import measured_words
from .value import fair_probabilities

log = logging.getLogger(__name__)

TOPICS = ("build_up", "transitions", "set_pieces", "players", "absences", "fit")
LEANS = ("home", "draw", "away", "none")
MAX_TEXT = 260

READING_SYSTEM = """You are a careful football tactics analyst. Write in European Portuguese (pt-PT), plain words, for
a casual reader on a phone. You receive ONE match as JSON and explain how the game is likely to go. No odds, no betting.

DATA
- "style": per team, measured in its last games ("games"): "build_up" (possession, passes, long balls as a share of
  passes, crosses), "defending" ("opponent_passes_per_defensive_action" over the whole pitch: lower = more aggressive;
  write it as "passes do adversário por ação defensiva"; compare only the two teams, it is NOT the usual PPDA;
  "fouls_in_opponent_half_pct": higher = engages higher up),
  "transitions" (shots and goals after a fast break, for and conceded, TOTALS over "games_with_events" games),
  "set_pieces" (shots and goals after corners or free kicks, totals) and "key_players" (starts, goals, assists, shots in
  those games).
- "home_team"/"away_team" (form, goals), "head_to_head", "tactics" (usual formations), "midweek" (calendar), "cup".
- "news": recent headlines and summaries, or "(no recent news found)".

SECTIONS (leave one out when there is no data for it)
- "build_up": how each team builds (short from the back, or direct) and how the other one meets it (higher or deeper).
- "transitions": who threatens after winning the ball and who is exposed when losing it.
- "set_pieces": who gains from corners, free kicks and aerial play.
- "players": the individuals who can decide it and the duel they create; use "key_players" and the news.
- "absences": injuries, suspensions, doubts and rotation reported in the news, with the source. Never from memory.
- "fit" (always): how the styles and the individuals fit together, the likely script of the game, and the main way it
  could go differently.
Each section is ONE or TWO short sentences (max 240 characters) with one or two numbers from the data.

RULES
- Use ONLY the data given: no outside knowledge of players, coaches or teams (it may be out of date). A player in
  "key_players" may be injured: if the news says so, say it; never state that a player will start unless the news does.
- Pressing height, low block and high build-up are not measured directly: write "os números sugerem", never as a fact,
  unless the news says it.
- Little possession is NOT a low block: never write "bloco baixo" unless the news says it.
- Few events are weak evidence: say so when a total is 3 or less, or when "games" is under 4.
- Averages include opponents of different levels: say so when one team faced clearly weaker sides.
- Every number must be in the data; do not compute new ones. Decimals with a comma.
"lean": the side the football reading favours ("home", "draw", "away"), or "none" when it is balanced or data is thin.

Reply with JSON: {"sections": {"build_up": "...", "transitions": "...", "set_pieces": "...", "players": "...",
"absences": "...", "fit": "..."}, "lean": "home"|"draw"|"away"|"none"}"""


@dataclass
class GameBrief:
    """Um jogo analisado e os dados para a leitura.

    Attributes:
        league: Competição.
        event: Jogo e odds da primeira casa onde apareceu.
        home: Equipa da casa (nome dos dados).
        away: Equipa de fora.
        reference: Probabilidades da Pinnacle (None sem preço).
        context: Blocos do contexto (ver payload.py) e "style" (ver style.py).
        news: Notícias do jogo.
        offers: Odds do resultado final em cada casa (sem boosts).
    """

    league: League
    event: OddsEvent
    home: str
    away: str
    reference: Probabilities | None = None
    context: dict = field(default_factory=dict)
    news: list[NewsItem] = field(default_factory=list)
    offers: list[OddsEvent] = field(default_factory=list)

    @property
    def chances(self) -> dict[str, float]:
        """Hipótese de cada resultado: a da Pinnacle ou, sem ela, a média das casas sem margem (só informação: com o
        preço das próprias casas não se sabe se uma odd tem valor)."""
        if self.reference:
            return {"1": self.reference.home, "X": self.reference.draw, "2": self.reference.away}
        fair = [fair_probabilities(offer.odds) for offer in self.offers]
        return {k: sum(f[k] for f in fair) / len(fair) for k in SELECTIONS} if fair else {}

    @property
    def best_odds(self) -> dict[str, tuple[float, str]]:
        """Melhor odd de cada resultado e a casa que a paga."""
        return {k: max((o.odds[k], o.bookmaker) for o in self.offers) for k in SELECTIONS} if self.offers else {}

    @property
    def key(self) -> tuple[str, str, str]:
        """Chave do jogo (liga, casa, fora)."""
        return self.league.code, self.home, self.away


@dataclass(frozen=True)
class GameReading:
    """Leitura de um jogo. `sections` segue a ordem de TOPICS; vazia = não foi possível fazer a leitura."""

    brief: GameBrief
    sections: dict[str, str] = field(default_factory=dict)
    lean: str = "none"

    @property
    def missing(self) -> list[str]:
        """Dados que faltaram (escrito pelo código, não pelo LLM)."""
        style = self.brief.context.get("style") or {}
        sides = [style.get("home") or {}, style.get("away") or {}]
        out = []
        if not all(sides):
            out.append("estilo de jogo")
        elif not all("transitions" in s for s in sides):
            out.append("transições e bolas paradas")
        if not self.brief.news:
            out.append("notícias")
        return out

    def as_record(self, day: str) -> dict:
        """Registo para medir mais tarde se a inclinação acerta mais do que o preço."""
        ref = self.brief.reference
        return {"date": day, "league": self.brief.league.code, "home": self.brief.home, "away": self.brief.away,
                "kickoff": self.brief.event.kickoff.isoformat(), "lean": self.lean,
                "reference": [round(p, 4) for p in (ref.home, ref.draw, ref.away)] if ref else None}


class GameReader:
    """Pede ao LLM a leitura de vários jogos em paralelo (cada resposta demora mais de um minuto)."""

    def __init__(self, llm: LLMClient, workers: int = 8) -> None:
        """Cria o leitor.

        Args:
            llm: Cliente LLM.
            workers: Pedidos em simultâneo.
        """
        self.llm = llm
        self.workers = max(1, workers)

    def read_all(self, briefs: list[GameBrief]) -> list[GameReading]:
        """Uma leitura por jogo, pela mesma ordem. Nunca lança exceção."""
        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(self.read, briefs))

    def read(self, brief: GameBrief) -> GameReading:
        """Leitura de um jogo (sem secções se não houver dados ou se o LLM falhar)."""
        payload = self.payload(brief)
        if not brief.news and not any(payload.get(k) for k in ("style", "home_team", "away_team", "tactics")):
            return GameReading(brief)
        try:
            answer = self.llm.json(READING_SYSTEM, json.dumps(payload, ensure_ascii=False))
        except LLMError as exc:
            log.warning("Leitura indisponível para %s: %s", payload["match"], exc)
            return GameReading(brief)
        except Exception:  # a leitura é explicação: uma falha nunca impede o relatório
            log.warning("Leitura falhou para %s", payload["match"], exc_info=True)
            return GameReading(brief)
        raw = answer.get("sections")
        raw = raw if isinstance(raw, dict) else {}
        guard = NumberGuard(payload)
        sections = {topic: text for topic in TOPICS if self._has_data(topic, brief)
                    and (text := checked_text(raw.get(topic), guard, MAX_TEXT))}
        lean = str(answer.get("lean", "")).lower()
        return GameReading(brief, sections, lean if lean in LEANS and sections else "none")

    @staticmethod
    def _has_data(topic: str, brief: GameBrief) -> bool:
        """Se há dados para o tópico (uma secção sem eles seria inventada)."""
        style = [s for s in (brief.context.get("style") or {}).values() if isinstance(s, dict)]
        if topic in ("transitions", "set_pieces"):
            return any(topic in s for s in style)
        if topic == "build_up":
            return bool(style or brief.context.get("tactics"))
        if topic == "players":
            return bool(brief.news) or any(s.get("key_players") for s in style)
        return topic != "absences" or bool(brief.news)

    @staticmethod
    def payload(brief: GameBrief) -> dict:
        """Pedido ao LLM: só futebol, sem odds nem probabilidades (para a leitura não repetir o preço)."""
        blocks = {k: measured_words(v) for k, v in context_blocks(brief.context).items()
                  if k not in ("corners", "no_model")}
        return {"match": f"{brief.event.home} - {brief.event.away}", "league": brief.league.name,
                "kickoff_utc": brief.event.kickoff.isoformat(), **blocks,
                "news": [n.as_text() for n in brief.news] or [NO_NEWS]}
