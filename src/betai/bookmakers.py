"""Odds das casas de apostas.

Betclic: a página de cada competição traz, embutido (estado do Angular, "ng-state"), o mercado principal de cada jogo
(Resultado 1X2). Os restantes mercados só carregam depois de a página abrir no browser, por isso ficam de fora.

Betano: o site recusa leituras automáticas (HTTP 403, proteção anti-robôs). Não se tenta contornar essa proteção;
a casa fica disponível para quando houver uma forma permitida de obter as odds (ex.: uma API de odds).
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

import requests

from .http import DEFAULT_TIMEOUT

log = logging.getLogger(__name__)

SELECTIONS = ("1", "X", "2")


@dataclass(frozen=True)
class OddsEvent:
    """Odds 1X2 de um jogo numa casa.

    Attributes:
        bookmaker: Nome da casa.
        kickoff: Hora de início (UTC).
        home: Equipa da casa (nome da casa de apostas).
        away: Equipa de fora.
        odds: Odds por seleção ("1", "X", "2").
        url: Página do jogo.
    """

    bookmaker: str
    kickoff: datetime
    home: str
    away: str
    odds: dict[str, float]
    url: str


class BookmakerUnavailable(RuntimeError):
    """A casa não deixou ler as odds (bloqueio, página mudou)."""


class Bookmaker(ABC):
    """Uma casa de apostas que sabe devolver as odds 1X2 de uma competição."""

    name: str

    @abstractmethod
    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Odds dos próximos jogos da competição.

        Raises:
            BookmakerUnavailable: se a casa recusar o pedido ou a página não tiver o formato esperado.
        """


class Betclic(Bookmaker):
    """Odds da Betclic Portugal, lidas do estado embutido na página da competição."""

    name = "Betclic"
    URL = "https://www.betclic.pt/futebol-s1/competicao-c{competition_id}"
    MATCH_URL = "https://www.betclic.pt/futebol-s1/{slug}-m{match_id}"
    _STATE = re.compile(r'<script id="ng-state" type="application/json">(.*?)</script>', re.S)

    def __init__(self, session: requests.Session) -> None:
        """Cria a fonte com a sessão HTTP partilhada."""
        self.session = session

    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Descarrega a página da competição e lê os jogos."""
        try:
            response = self.session.get(self.URL.format(competition_id=competition_id), timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BookmakerUnavailable(f"Betclic recusou a competição {competition_id}: {exc}") from exc
        return self.parse(response.text)

    def parse(self, html: str) -> list[OddsEvent]:
        """Jogos (não em direto) com as três odds do 1X2.

        Raises:
            BookmakerUnavailable: se a página não tiver o estado embutido.
        """
        match = self._STATE.search(html)
        if not match:
            raise BookmakerUnavailable("Betclic: a página não tem o estado embutido (o formato mudou?)")
        events: dict[str, OddsEvent] = {}
        for game in _find_matches(json.loads(match.group(1))):
            event = self._event(game)
            if event:
                events.setdefault(event.url, event)
        return sorted(events.values(), key=lambda e: e.kickoff)

    def _event(self, game: dict) -> OddsEvent | None:
        """Converte um jogo do estado da página; None se faltar algo ou estiver em direto."""
        contestants = game.get("contestants") or []
        selections = (game.get("market") or {}).get("mainSelections") or []
        if game.get("isLive") or len(contestants) != 2 or len(selections) != 3:
            return None
        home, away = (str(c.get("name", "")).strip() for c in contestants)
        names = [str(s.get("name", "")).strip() for s in selections]
        if names[0] != home or names[2] != away:  # a ordem tem de ser casa, empate, fora
            return None
        try:
            odds = {key: float(s["odds"]) for key, s in zip(SELECTIONS, selections, strict=True)}
            kickoff = datetime.fromisoformat(str(game["matchDateUtc"]).replace("Z", "+00:00")[:19] + "+00:00")
        except (KeyError, TypeError, ValueError):
            return None
        if any(o <= 1 for o in odds.values()):
            return None
        slug = re.sub(r"[^a-z0-9]+", "-", f"{home} {away}".lower()).strip("-")
        return OddsEvent(self.name, kickoff, home, away, odds,
                         self.MATCH_URL.format(slug=slug, match_id=game.get("matchId")))


def _find_matches(node: object) -> list[dict]:
    """Todos os objetos de jogo (com "matchId" e "market") dentro do estado da página."""
    found: list[dict] = []
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            if "matchId" in item and isinstance(item.get("market"), dict):
                found.append(item)
                continue
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


BOOKMAKERS = {"betclic": Betclic}
