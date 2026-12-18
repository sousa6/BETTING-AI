"""Odds das casas de apostas.

Betclic: a página de cada competição traz, embutido (estado do Angular, "ng-state"), o mercado principal de cada jogo
(Resultado 1X2); a página de cada jogo traz também handicap, intervalo, golos e ambas marcam (ver markets.py). Os
cantos (categoria "Estatísticas") chegam por um pedido gRPC-web por jogo, sem sessão (ver grpcweb.py e
corner_markets.py): no máximo um por jogo em cada execução e com pelo menos 2,5 s entre pedidos.

Betano: a página de cada liga traz no seu estado (ver betano_state.py) o Resultado Final de cada jogo; a página de cada
jogo traz os outros mercados (ver betano_page.py). As páginas de
desporto estão abertas no robots.txt; se o site recusar a leitura (ex.: a partir dos servidores do GitHub), a casa
fica de fora nesse dia, sem tentar contornar a recusa.

Com várias casas, o mesmo jogo aparece uma vez por casa e fica a aposta da casa que paga mais (ver pipeline.py).
"""

from __future__ import annotations

import json
import logging
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime

import requests

from . import grpcweb
from .betano_page import BetanoMatchPage
from .betano_state import embedded_state, fetch_state, league_paths
from .corner_markets import BetclicCorners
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
        result_only: A fonte só dá o resultado final (The Odds API): os outros mercados do jogo ficam por ver.
    """

    bookmaker: str
    kickoff: datetime
    home: str
    away: str
    odds: dict[str, float]
    url: str
    boosted: dict[str, float] = field(default_factory=dict)
    max_stake: float | None = None
    result_only: bool = False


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

    def covers(self, competition_id: int) -> bool:
        """Se a casa pode ter esta competição (um número negativo é uma liga que a Betclic não tem)."""
        return True

    def markets(self, event: OddsEvent) -> list[MarketBook]:
        """Outros mercados do jogo (handicap, intervalo, golos…); por omissão nenhum. Nunca lança exceção."""
        return []

    def corner_markets(self, event: OddsEvent) -> list[MarketBook]:
        """Mercados de cantos do jogo (ver corner_markets.py); por omissão nenhum. Nunca lança exceção."""
        return []


class Betclic(Bookmaker):
    """Odds da Betclic Portugal, lidas do estado embutido na página da competição."""

    name = "Betclic"
    URL = "https://www.betclic.pt/futebol-s1/competicao-c{competition_id}"
    MATCH_URL = "https://www.betclic.pt/futebol-s1/{slug}-m{match_id}"
    _STATE = re.compile(r'<script id="ng-state" type="application/json">(.*?)</script>', re.S)
    CORNER_DELAY = 2.5          # segundos, no mínimo, entre pedidos de cantos
    CORNER_MAX_BYTES = 5_000_000
    CORNER_MAX_SECONDS = 20.0   # tempo máximo a ler o stream de um jogo
    REFUSED = (401, 403, 429)   # recusas: não se volta a pedir cantos nesta execução

    def __init__(self, session: requests.Session, sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.monotonic) -> None:
        """Cria a fonte com a sessão HTTP partilhada.

        Args:
            session: Sessão HTTP partilhada.
            sleep: Espera entre pedidos de cantos (substituível nos testes).
            clock: Relógio monótono, em segundos (idem).
        """
        self.session = session
        self.sleep = sleep
        self.clock = clock
        self._corners: dict[str, list[MarketBook]] = {}
        self._last_corner_call: float | None = None
        self._corners_refused = False

    def covers(self, competition_id: int) -> bool:
        """Só as ligas com número da Betclic."""
        return competition_id > 0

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

    def corner_markets(self, event: OddsEvent) -> list[MarketBook]:
        """Cantos do jogo: total, de cada equipa, mais cantos e handicap (vazio se falhar; nunca lança exceção).

        Um pedido gRPC-web por jogo e por execução (a resposta fica guardada nesta instância), com pelo menos
        CORNER_DELAY segundos entre pedidos; depois de uma recusa (401/403/429) não pede mais nesta execução.
        """
        found = re.search(r"-m(\d+)$", event.url)
        if not found or event.bookmaker != self.name:
            return []
        match_id = found.group(1)
        if match_id not in self._corners:
            self._corners[match_id] = [] if self._corners_refused else self._fetch_corners(match_id, event)
        return self._corners[match_id]

    def _fetch_corners(self, match_id: str, event: OddsEvent) -> list[MarketBook]:
        """Pede a categoria "Estatísticas" do jogo e lê os cantos.

        Fecha o stream na primeira trama de dados completa (o resto são notificações), ou ao fim de
        CORNER_MAX_BYTES ou CORNER_MAX_SECONDS.
        """
        if self._last_corner_call is not None:
            wait = self.CORNER_DELAY - (self.clock() - self._last_corner_call)
            if wait > 0:
                self.sleep(wait)
        start = self._last_corner_call = self.clock()
        body = b""
        try:
            response = self.session.post(grpcweb.URL, data=grpcweb.encode_get_match_request(int(match_id)),
                                         headers=grpcweb.HEADERS, timeout=DEFAULT_TIMEOUT, stream=True)
            try:
                if response.status_code != 200:
                    self._corners_refused = response.status_code in self.REFUSED
                    log.warning("Betclic: cantos de %s – %s recusados (%s)", event.home, event.away,
                                response.status_code)
                    return []
                for chunk in response.iter_content(chunk_size=None):
                    body += chunk
                    if grpcweb.first_data_frame_complete(body) or len(body) > self.CORNER_MAX_BYTES \
                            or self.clock() - start > self.CORNER_MAX_SECONDS:
                        break
            finally:
                response.close()
            payload = grpcweb.decode_response(body)
        except (requests.RequestException, ValueError) as exc:
            log.warning("Betclic: cantos de %s – %s indisponíveis (%s)", event.home, event.away, type(exc).__name__)
            return []
        books = BetclicCorners().parse(payload)
        if not books:
            log.info("Betclic: %s – %s ainda sem cantos (grpc-status %s)", event.home, event.away,
                     response.headers.get("grpc-status", "?"))
        return books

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
            sports: Liga (League.key) → chave do desporto na API ("soccer_epl").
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

    def covers(self, competition_id: int) -> bool:
        """Só as ligas que a Betclic tem: esta fonte substitui a leitura direta dela (e cada pedido gasta créditos)."""
        return competition_id > 0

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
                result.append(OddsEvent(self.name, kickoff, home, away, odds, url, result_only=True))
        return sorted(result, key=lambda e: e.kickoff)


class FallbackBookmaker(Bookmaker):
    """Tenta as fontes pela ordem e usa a primeira que responder (ex.: Betclic direta → The Odds API)."""

    def __init__(self, sources: list[Bookmaker]) -> None:
        """Cria a cadeia de fontes."""
        self.sources = sources
        self.name = " / ".join(s.name for s in sources)

    def covers(self, competition_id: int) -> bool:
        """Se alguma das fontes pode ter a competição."""
        return any(source.covers(competition_id) for source in self.sources)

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

    def corner_markets(self, event: OddsEvent) -> list[MarketBook]:
        """Cantos do jogo pela fonte de onde vieram as odds do jogo."""
        source = next((s for s in self.sources if s.name == event.bookmaker), None)
        return source.corner_markets(event) if source else []


def _slug(path: str) -> str:
    """Caminho de uma liga da Betano sem o número final ("inglaterra/efl-cup/10215" → "inglaterra/efl-cup")."""
    return path.rpartition("/")[0]


class Betano(Bookmaker):
    """Odds da Betano Portugal, lidas do estado da página de cada liga (1X2) e de cada jogo (o resto)."""

    name = "Betano"
    BASE = "https://www.betano.pt"
    URL = BASE + "/sport/futebol/{path}/"

    def __init__(self, session: requests.Session, paths: dict[int, str]) -> None:
        """Cria a fonte.

        Args:
            session: Sessão HTTP partilhada.
            paths: Liga (League.key) → caminho da liga na Betano ("portugal/primeira-liga/17083").
        """
        self.session = session
        self.paths = paths

    def fetch(self, competition_id: int) -> list[OddsEvent]:
        """Descarrega a página da liga e lê os jogos.

        Se o número da liga tiver mudado no site, segue o endereço atual, procurado pelo nome na lista de competições.

        Raises:
            BookmakerUnavailable: se o site recusar, a liga não existir ou a página tiver outro formato.
        """
        path = self.paths.get(competition_id)
        if not path:
            raise BookmakerUnavailable(f"Betano: liga {competition_id} sem betano_path no config")
        try:
            state = fetch_state(self.session, self.URL.format(path=path))
            if (listing := league_paths(state)) is not None:  # endereço antigo: o site abre a página geral do futebol
                current = next((p for p in listing if _slug(p) == _slug(path) and p != path), None)
                if not current:
                    raise BookmakerUnavailable(f"Betano: {path} já não existe e não está na lista de competições")
                log.warning("Betano: %s mudou para %s (atualizar o betano_path no config)", path, current)
                state = fetch_state(self.session, self.URL.format(path=current))
        except requests.RequestException as exc:
            raise BookmakerUnavailable(f"Betano recusou {path}: {exc}") from exc
        return self.parse_state(state)

    def markets(self, event: OddsEvent) -> list[MarketBook]:
        """Outros mercados do jogo, lidos da sua página (vazio se falhar ou se o jogo for de outra casa)."""
        if event.bookmaker != self.name:
            return []
        try:
            state = fetch_state(self.session, event.url)
        except requests.RequestException as exc:
            log.warning("Betano: mercados de %s – %s indisponíveis: %s", event.home, event.away, exc)
            return []
        return BetanoMatchPage(event.home, event.away).parse_state(state)

    def parse(self, html: str) -> list[OddsEvent]:
        """Jogos (não em direto) com as três odds do Resultado Final.

        Raises:
            BookmakerUnavailable: se a página não tiver o estado embutido.
        """
        return self.parse_state(embedded_state(html))

    def parse_state(self, state: dict | None) -> list[OddsEvent]:
        """Jogos (não em direto) com as três odds do Resultado Final, a partir do estado da página.

        Raises:
            BookmakerUnavailable: se não houver estado ou se tiver outro formato.
        """
        if not state:
            raise BookmakerUnavailable("Betano: a página não tem o estado (o formato mudou?)")
        try:
            blocks = state["data"]["blocks"]
        except (KeyError, TypeError) as exc:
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
