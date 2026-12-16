"""Odds aumentadas (boosts) da Betclic e da Betano.

As casas portuguesas têm margens de 8–11% no resultado final: quase nenhuma odd normal paga mais do que a Pinnacle. Um
boost sobe a odd de uma seleção (ex.: 1,62 → 2,10) e pode passar a ter valor. Cada casa mostra os boosts do dia na
página inicial, embutidos no estado da página:

- Betclic: listas "boostedOdds" no "ng-state" (odd aumentada em "odds", a normal em "previousOdds", stake máxima em
  "maxStake"). Os "Os Meus Boosts" (fichas pessoais) precisam de sessão iniciada e ficam de fora.
- Betano: "structureComponents.betsofday.banners" no estado da página (ver betano_state.py), com "isEnhancedOdds" ou
  "isSuperEnhancedOdds" (a odd normal em "originalPrice"). As "Mega Odds" são ofertas de boas-vindas para contas
  novas e ficam de fora.

Por agora só entram os boosts do resultado final (1X2) de jogos que ainda não começaram. Cada boost vira uma cópia do
jogo da mesma casa com a odd aumentada (ver apply_boosts), e o valor é medido contra a Pinnacle como o das outras
apostas. Uma página que falhe deixa a casa sem boosts nesse dia (sem exceções).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta

import requests

from .betano_state import embedded_state, fetch_state
from .bookmakers import OddsEvent
from .http import DEFAULT_TIMEOUT

log = logging.getLogger(__name__)

DRAW_NAMES = {"empate", "draw", "x"}


@dataclass(frozen=True)
class Boost:
    """Uma odd aumentada do resultado final.

    Attributes:
        bookmaker: Casa ("Betclic", "Betano").
        event_id: Número do jogo na casa (aparece no endereço da página do jogo).
        home: Equipa da casa (nome da casa de apostas).
        away: Equipa de fora.
        kickoff: Hora de início (UTC).
        selection: "1", "X" ou "2".
        odds: Odd aumentada.
        previous_odds: Odd normal.
        max_stake: Aposta máxima em euros (None = sem limite indicado).
        title: Nome da promoção (ex.: "Super Boost").
    """

    bookmaker: str
    event_id: str
    home: str
    away: str
    kickoff: datetime
    selection: str
    odds: float
    previous_odds: float
    max_stake: float | None = None
    title: str = ""


def _norm(name: str) -> str:
    """Nome sem acentos, em minúsculas e sem espaços a mais (para comparar nomes da mesma casa)."""
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return " ".join(plain.casefold().split())


def _selection(name: str, home: str, away: str) -> str | None:
    """Seleção ("1", "X", "2") de um nome de seleção, comparado com os nomes das equipas."""
    key = _norm(name)
    if key in DRAW_NAMES:
        return "X"
    return {_norm(home): "1", _norm(away): "2"}.get(key)


class BoostSource(ABC):
    """Fonte de boosts de uma casa (lê a página inicial uma vez por corrida)."""

    name = ""
    URL = ""

    def __init__(self, session: requests.Session) -> None:
        """Cria a fonte com a sessão HTTP partilhada."""
        self.session = session
        self._boosts: list[Boost] | None = None

    def fetch(self) -> list[Boost]:
        """Boosts do resultado final ainda por jogar (lista vazia se a página falhar)."""
        if self._boosts is None:
            try:
                self._boosts = self._load()
            except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
                log.warning("Boosts da %s indisponíveis: %s", self.name, exc)
                self._boosts = []
            log.info("Boosts da %s: %d no resultado final", self.name, len(self._boosts))
        return self._boosts

    def _load(self) -> list[Boost]:
        """Descarrega a página inicial e lê os boosts."""
        response = self.session.get(self.URL, timeout=DEFAULT_TIMEOUT)
        response.raise_for_status()
        return self.parse(response.text)

    @abstractmethod
    def parse(self, html: str) -> list[Boost]:
        """Boosts da página inicial."""


class BetclicBoosts(BoostSource):
    """Boosts da Betclic: listas "boostedOdds" do estado da página inicial."""

    name = "Betclic"
    URL = "https://www.betclic.pt/"
    _STATE = re.compile(r'<script id="ng-state" type="application/json">(.*?)</script>', re.S)
    MARKETS = {"resultado (tempo regulamentar)", "resultado", "resultado final"}

    def parse(self, html: str) -> list[Boost]:
        """Boosts do 1X2 (sem repetidos: a mesma odd aparece em várias listas da página)."""
        match = self._STATE.search(html)
        if not match:
            raise ValueError("Betclic: página sem ng-state")
        found: dict[str, Boost] = {}
        for item in self._boosted(json.loads(match.group(1))):
            boost = self._boost(item)
            if boost:
                found[f"{boost.event_id}:{boost.selection}"] = boost
        return list(found.values())

    @classmethod
    def _boosted(cls, node: object) -> list[dict]:
        """Todos os elementos de listas "boostedOdds", em qualquer ponto do estado."""
        items: list[dict] = []
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "boostedOdds" and isinstance(value, list):
                    items += [v for v in value if isinstance(v, dict)]
                else:
                    items += cls._boosted(value)
        elif isinstance(node, list):
            for value in node:
                items += cls._boosted(value)
        return items

    def _boost(self, item: dict) -> Boost | None:
        """Um boost do 1X2 antes do jogo, ou None (outro mercado, ao vivo, sem odd normal)."""
        if item.get("isLive") or item.get("isOutright") or _norm(item.get("marketName", "")) not in self.MARKETS:
            return None
        teams = [c.get("name", "") for c in item.get("contestants", [])]
        if len(teams) != 2 and " - " in item.get("matchName", ""):
            teams = item["matchName"].split(" - ", 1)
        odds, previous = float(item.get("odds") or 0), float(item.get("previousOdds") or 0)
        if len(teams) != 2 or odds <= 1 or previous <= 1 or odds <= previous:
            return None
        selection = _selection(item.get("selectionName", ""), *teams)
        if not selection:
            return None
        kickoff = datetime.fromisoformat(item["matchDateUtc"].rstrip("Z")[:26]).replace(tzinfo=UTC)
        return Boost(self.name, str(item.get("matchId", "")), teams[0], teams[1], kickoff, selection, odds, previous,
                     float(item["maxStake"]) if item.get("maxStake") else None, item.get("title", ""))


class BetanoBoosts(BoostSource):
    """Boosts da Betano: banners "betsofday" do estado da página inicial."""

    name = "Betano"
    URL = "https://www.betano.pt/"
    MARKETS = {"resultado final", "resultado"}

    def _load(self) -> list[Boost]:
        """Lê os boosts do estado da página inicial (ver betano_state.py)."""
        return self.parse_state(fetch_state(self.session, self.URL))

    def parse(self, html: str) -> list[Boost]:
        """Boosts do estado embutido na página."""
        return self.parse_state(embedded_state(html))

    def parse_state(self, state: dict | None) -> list[Boost]:
        """Boosts do 1X2 de futebol (SuperOdds); as Mega Odds de boas-vindas ficam de fora."""
        if not state:
            raise ValueError("Betano: página sem estado")
        banners = (state.get("structureComponents") or state.get("data", {}).get("structureComponents") or {}) \
            .get("betsofday", {}).get("banners", [])
        return [boost for banner in banners for boost in self._boosts_of(banner)]

    def _boosts_of(self, banner: dict) -> list[Boost]:
        """Boosts de um banner (pode ter várias seleções)."""
        attributes, market = banner.get("marketAttributes") or {}, banner.get("market") or {}
        enhanced = attributes.get("isEnhancedOdds") or attributes.get("isSuperEnhancedOdds")
        if banner.get("sportId") != "FOOT" or banner.get("isLiveNow") or attributes.get("isMegaOdds") \
                or not enhanced or _norm(market.get("name", "")) not in self.MARKETS:
            return []
        teams = [p.get("name", "") for p in banner.get("participants", [])]
        if len(teams) != 2:
            return []
        kickoff = datetime.fromtimestamp(banner["startTime"] / 1000, tz=UTC)
        boosts = []
        for sel in market.get("selections", []):
            odds, previous = float(sel.get("price") or 0), float(sel.get("originalPrice") or 0)
            selection = _selection(sel.get("fullName") or sel.get("name", ""), *teams)
            if selection and previous > 1 and odds > previous:
                boosts.append(Boost(self.name, str(banner.get("eventId", "")), teams[0], teams[1], kickoff, selection,
                                    odds, previous, None, "SuperOdds"))
        return boosts


def apply_boosts(events: list[OddsEvent], boosts: list[Boost]) -> list[OddsEvent]:
    """Cópias dos jogos com a odd aumentada de cada boost da mesma casa.

    Um boost pertence a um jogo da mesma casa quando o número do jogo aparece no endereço da página do jogo ou, sem
    isso, quando os nomes das equipas coincidem e o início difere menos de 3 h. A cópia guarda a odd normal em
    `boosted`, para o relatório mostrar o boost e a stake máxima.
    """
    copies = []
    for boost in boosts:
        for event in events:
            if event.bookmaker != boost.bookmaker or event.boosted:
                continue
            same_id = bool(boost.event_id) and re.search(rf"\b{re.escape(boost.event_id)}\b", event.url) is not None
            same_names = _norm(event.home) == _norm(boost.home) and _norm(event.away) == _norm(boost.away) \
                and abs(event.kickoff - boost.kickoff) < timedelta(hours=3)
            if same_id or same_names:
                copies.append(replace(event, odds={**event.odds, boost.selection: boost.odds},
                                      boosted={boost.selection: boost.previous_odds}, max_stake=boost.max_stake))
                break
    return copies
