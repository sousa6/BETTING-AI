"""Odds das casas de apostas.

Betclic: a página de cada competição traz, embutido (estado do Angular, "ng-state"), o mercado principal de cada jogo
(Resultado 1X2); a página de cada jogo traz também handicap, intervalo, golos e ambas marcam (ver markets.py). Os
cantos e outras estatísticas só carregam depois de a página abrir no browser, por isso ficam de fora.

Betano: a página de cada liga traz, embutido (window["initial_state"]), o Resultado Final de cada jogo. As páginas de
desporto estão abertas no robots.txt; se o site recusar a leitura (ex.: a partir dos servidores do GitHub), a casa
fica de fora nesse dia, sem tentar contornar a recusa.

Com várias casas, o mesmo jogo aparece uma vez por casa e fica a aposta da casa que paga mais (ver pipeline.py).
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime

import requests

from .http import DEFAULT_TIMEOUT
from .markets import BetclicMatchPage, MarketBook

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
        boosted: Nas cópias com odd aumentada (ver boosts.py): odd normal da seleção aumentada ({"1": 1,62}).
        max_stake: Aposta máxima do boost, em euros (None = sem limite indicado).
    """

    bookmaker: str
    kickoff: datetime
    home: str
    away: str
    odds: dict[str, float]
    url: str
    boosted: dict[str, float] = field(default_factory=dict)
    max_stake: float | None = None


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

    def markets(self, event: OddsEvent) -> list[MarketBook]:
        """Outros mercados do jogo (handicap, intervalo, golos…); por omissão nenhum. Nunca lança exceção."""
        return []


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

    def markets(self, event: OddsEvent) -> list[MarketBook]:
        """Handicap, intervalo, golos e ambas marcam, lidos da página do jogo (vazio se falhar)."""
        try:
            response = self.session.get(event.url, timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Betclic: mercados de %s – %s indisponíveis: %s", event.home, event.away, exc)
            return []
        match_id = re.search(r"-m(\d+)$", event.url)
        return BetclicMatchPage(event.home, event.away, match_id.group(1) if match_id else None).parse(response.text)

    def parse(self, html: str) -> list[OddsEvent]:
        """Jogos (não em direto) com as três odds do 1X2.

        Raises:
            BookmakerUnavailable: se a página não tiver o estado embutido.
        """
        match = self._STATE.search(html)
        if not match:
            raise BookmakerUnavailable("Betclic: a página não tem o estado embutido (o formato mudou?)")
        links = {m.group(2): m.group(1) for m in re.finditer(r'href="(/[^"]+-m(\d+))"', html)}
        events: dict[str, OddsEvent] = {}
        for game in _find_matches(json.loads(match.group(1))):
            event = self._event(game, links)
            if event:
                events.setdefault(event.url, event)
        return sorted(events.values(), key=lambda e: e.kickoff)

    def _event(self, game: dict, links: dict[str, str] | None = None) -> OddsEvent | None:
        """Converte um jogo do estado da página; None se faltar algo ou estiver em direto.

        Args:
            game: Jogo no estado da página.
            links: Número do jogo → caminho da sua página, tal como a competição o liga (o endereço curto abre
                uma página com outros jogos).
        """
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
        path = (links or {}).get(str(game.get("matchId")))
        url = (f"https://www.betclic.pt{path}" if path
               else self.MATCH_URL.format(slug=slug, match_id=game.get("matchId")))
        return OddsEvent(self.name, kickoff, home, away, odds, url)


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


class TheOddsApi(Bookmaker):
    """Odds 1X2 de uma casa pela The Odds API (the-odds-api.com), quando a casa recusa a leitura direta.

    A Betclic disponível é a francesa (`betclic_fr`): as odds são próximas das da Betclic Portugal, mas não iguais.
    Custo: 1 crédito por liga e por região em cada pedido (o plano grátis dá 500 por mês); pedidos sem jogos não
    gastam créditos.
    """

    URL = "https://api.the-odds-api.com/v4/sports/{sport}/odds"
    DRAW = "Draw"

    def __init__(self, session: requests.Session, api_key: str, sports: dict[int, str],
                 bookmaker_key: str = "betclic_fr", region: str = "fr", label: str = "Betclic FR") -> None:
        """Cria a fonte.

        Args:
            session: Sessão HTTP partilhada.
            api_key: Chave da The Odds API.
            sports: Liga (betclic_id do config) → chave do desporto na API ("soccer_epl").
            bookmaker_key: Casa a ler.
            region: Região da casa na API.
            label: Nome da casa no relatório.
        """
        self.session = session
        self.api_key = api_key
        self.sports = sports
        self.bookmaker_key = bookmaker_key
        self.region = region
        self.name = label

    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Pede as odds da liga (o URL tem a chave: nunca vai para o log)."""
        sport = self.sports.get(competition_id)
        if not sport:
            raise BookmakerUnavailable(f"{self.name}: liga {competition_id} sem chave da The Odds API no config")
        params = {"apiKey": self.api_key, "regions": self.region, "markets": "h2h", "oddsFormat": "decimal",
                  "bookmakers": self.bookmaker_key}
        try:
            response = self.session.get(self.URL.format(sport=sport), params=params, timeout=DEFAULT_TIMEOUT)
        except requests.RequestException as exc:
            raise BookmakerUnavailable(f"{self.name}: falha de rede em {sport} ({type(exc).__name__})") from exc
        if response.status_code != 200:
            raise BookmakerUnavailable(f"{self.name}: {sport} recusado ({response.status_code}) {response.text[:150]}")
        log.info("The Odds API %s: %s créditos restantes", sport, response.headers.get("x-requests-remaining", "?"))
        return self.parse(response.json(), Betclic.URL.format(competition_id=competition_id))

    def parse(self, events: list[dict], url: str = "https://www.betclic.pt/futebol-s1") -> list[OddsEvent]:
        """Jogos com as três odds do 1X2 da casa pedida."""
        result = []
        for event in events if isinstance(events, list) else []:
            home, away = str(event.get("home_team", "")), str(event.get("away_team", ""))
            book = next((b for b in event.get("bookmakers") or [] if b.get("key") == self.bookmaker_key), None)
            market = next((m for m in (book or {}).get("markets") or [] if m.get("key") == "h2h"), None)
            prices = {str(o.get("name")): o.get("price") for o in (market or {}).get("outcomes") or []}
            try:
                odds = {"1": float(prices[home]), "X": float(prices[self.DRAW]), "2": float(prices[away])}
                kickoff = datetime.fromisoformat(str(event["commence_time"]).replace("Z", "+00:00"))
            except (KeyError, TypeError, ValueError):
                continue
            if all(o > 1 for o in odds.values()):
                result.append(OddsEvent(self.name, kickoff, home, away, odds, url))
        return sorted(result, key=lambda e: e.kickoff)


class FallbackBookmaker(Bookmaker):
    """Tenta as fontes pela ordem e usa a primeira que responder (ex.: Betclic direta → The Odds API)."""

    def __init__(self, sources: list[Bookmaker]) -> None:
        """Cria a cadeia de fontes."""
        self.sources = sources
        self.name = " / ".join(s.name for s in sources)

    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Odds da primeira fonte que responder.

        Raises:
            BookmakerUnavailable: se nenhuma responder (com o motivo de cada uma).
        """
        reasons = []
        for source in self.sources:
            try:
                return source.fetch(competition_id)
            except BookmakerUnavailable as exc:
                log.warning("%s", exc)
                reasons.append(str(exc))
        raise BookmakerUnavailable(" | ".join(reasons))

    def markets(self, event: OddsEvent) -> list[MarketBook]:
        """Mercados do jogo pela fonte de onde vieram as odds do jogo."""
        source = next((s for s in self.sources if s.name == event.bookmaker), None)
        return source.markets(event) if source else []


class Betano(Bookmaker):
    """Odds 1X2 da Betano Portugal, lidas do estado embutido na página de cada liga."""

    name = "Betano"
    BASE = "https://www.betano.pt"
    URL = BASE + "/sport/futebol/{path}/"
    _STATE = re.compile(r'window\["initial_state"\]\s*=\s*(\{.*?\})\s*</script>', re.S)

    def __init__(self, session: requests.Session, paths: dict[int, str]) -> None:
        """Cria a fonte.

        Args:
            session: Sessão HTTP partilhada.
            paths: Liga (betclic_id do config) → caminho da liga na Betano ("portugal/primeira-liga/17083").
        """
        self.session = session
        self.paths = paths

    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Descarrega a página da liga e lê os jogos."""
        path = self.paths.get(competition_id)
        if not path:
            raise BookmakerUnavailable(f"Betano: liga {competition_id} sem betano_path no config")
        try:
            response = self.session.get(self.URL.format(path=path), timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise BookmakerUnavailable(f"Betano recusou {path}: {exc}") from exc
        return self.parse(response.text)

    def parse(self, html: str) -> list[OddsEvent]:
        """Jogos (não em direto) com as três odds do Resultado Final.

        Raises:
            BookmakerUnavailable: se a página não tiver o estado embutido.
        """
        match = self._STATE.search(html)
        if not match:
            raise BookmakerUnavailable("Betano: a página não tem o estado embutido (o formato mudou?)")
        try:
            blocks = json.loads(match.group(1))["data"]["blocks"]
        except (KeyError, TypeError, ValueError) as exc:
            raise BookmakerUnavailable(f"Betano: estado com formato inesperado ({exc})") from exc
        events = {e.url: e for block in blocks for game in block.get("events") or [] if (e := self._event(game))}
        return sorted(events.values(), key=lambda e: e.kickoff)

    def _event(self, game: dict) -> OddsEvent | None:
        """Converte um jogo do estado da página; None se faltar algo ou estiver em direto."""
        if game.get("liveNow") or game.get("isLive"):
            return None
        participants = [str(p.get("name", "")).strip() for p in game.get("participants") or []]
        market = next((m for m in game.get("markets") or [] if m.get("type") == "MRES"), None)
        prices = {str(s.get("name")): s.get("price") for s in (market or {}).get("selections") or []}
        try:
            home, away = participants
            odds = {key: float(prices[key]) for key in SELECTIONS}
            kickoff = datetime.fromtimestamp(int(game["startTime"]) / 1000, UTC)
        except (KeyError, TypeError, ValueError):
            return None
        if any(o <= 1 for o in odds.values()):
            return None
        return OddsEvent(self.name, kickoff, home, away, odds, self.BASE + str(game.get("url", "")))
