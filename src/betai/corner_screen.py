"""Cantos numa execução: previsão do modelo, contexto para a explicação e escolha dos jogos para a Pinnacle.

Os cantos da Betclic têm margens de ~18% e o modelo de cantos (corner_model.py), embora calibrado, erra vários
pontos: sozinho não chega para dizer que uma odd tem valor. O preço de cantos da Pinnacle chega (é a referência, como
no resultado final), mas custa 1 crédito da The Odds API por mercado e por jogo. Por isso (ver pipeline.py):

1. Por liga, CornerDesk.fit ajusta o modelo de cantos com os resultados (os que têm cantos e odds de fecho).
2. Por jogo analisado, CornerDesk.prepare junta a previsão de cantos às probabilidades do jogo
   (Probabilities.corners), monta o contexto (context["corners"], ver corner_context) e calcula o valor aparente:
   o maior (odd da Betclic × probabilidade do modelo − 1) entre as seleções de cantos que a Pinnacle pode dar
   (mercados de corners_reference_markets) com odd dentro do intervalo das apostas. A previsão parte do preço da
   Pinnacle sem margem (1X2 e golos); sem ele, parte do modelo de golos e o jogo não entra na escolha.
3. Depois de todas as ligas, CornerDesk.price escolhe os corners_reference_games jogos da execução de maior valor
   aparente (≥ corners_screen_edge), pede os cantos da Pinnacle (nunca com menos de odds_api_low_credits créditos) e
   devolve a referência de cada um com os preços de cantos em `exact`; o pipeline volta a avaliar esses jogos (ver
   value.py: as seleções de cantos só são apostas com esse preço).

Ficam para depois: boosts de cantos (as casas quase não os dão; a regra de mistura modelo/casa da investigação seria
o ponto de partida) e os cantos da 1.ª parte (o football-data não os tem).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from datetime import date

from .bookmakers import OddsEvent
from .config import League, Settings
from .corner_markets import main_line, overround
from .corner_model import CornerForecast, CornerModel, FittedCorners
from .corner_reference import PinnacleCorners
from .markets import CORNER_MARKETS, MARKET_NAMES, MarketBook
from .model import Probabilities
from .results import MatchResult

log = logging.getLogger(__name__)

PINNACLE, MODEL = "pinnacle", "corners_model"


@dataclass
class CornerGame:
    """Um jogo com cantos na execução: o que é preciso para pedir a Pinnacle e voltar a avaliar as apostas.

    Attributes:
        league: Liga do jogo.
        event: Jogo na casa com os cantos (a Betclic).
        home: Equipa da casa (nome dos dados).
        away: Equipa de fora (nome dos dados).
        prediction: Probabilidades do jogo, com a previsão de cantos (Probabilities.corners).
        reference: Probabilidades segundo a Pinnacle (None se o jogo não tem o preço dela).
        books: Livros de cantos da casa.
        info: O bloco context["corners"] (partilhado com as apostas do jogo: atualizado com os preços da Pinnacle).
        context: O contexto do jogo (para as apostas novas que saírem dos cantos).
        event_id: Identificador do jogo na The Odds API (None sem ele).
        edge: Valor aparente (ver o topo do módulo); None sem preço da Pinnacle ou sem seleções preçáveis.
    """

    league: League
    event: OddsEvent
    home: str
    away: str
    prediction: Probabilities
    reference: Probabilities | None
    books: list[MarketBook]
    info: dict
    context: dict = field(default_factory=dict)
    event_id: str | None = None
    edge: float | None = None


def _decimal(value: float) -> str:
    """Número com uma casa decimal e vírgula ("9,5")."""
    return f"{value:.1f}".replace(".", ",")


def _main_line(books: list[MarketBook], market: str, fair: dict[tuple[str, str], float]) -> MarketBook | None:
    """A linha principal do mercado, entre as que a Pinnacle preçou (se alguma) ou entre todas."""
    priced = [b for b in books if b.market == market and all((s.market, s.key) in fair for s in b.selections)]
    return main_line(priced or books, market)


def corner_context(forecast: CornerForecast, books: list[MarketBook], fair: dict[tuple[str, str], float] | None = None,
                   home: str = "", away: str = "") -> dict:
    """O bloco context["corners"] de um jogo: compacto, para a explicação (LLM) e o relatório.

    Chaves:
        expected_home, expected_away, expected_total: cantos esperados pelo nosso modelo (1 casa decimal).
        source: "pinnacle" se alguma linha tem o preço da Pinnacle; senão "corners_model" (só informação).
        lines: a linha principal de cada mercado de cantos da Betclic: {"market" (nome pt-PT), "margin_pct" (margem
            da Betclic na linha), "source" ("pinnacle" | "corners_model": de onde vem a odd justa), "selections":
            [{"selection" (texto pt-PT), "betclic_odds", "fair_odds" (1 / probabilidade sem margem)}]}. Vazio sem
            odds de cantos da casa.
        label: frase pt-PT pronta a mostrar ("Cantos esperados 5,8 – 4,1 (Benfica – Braga), total 9,9; …").

    Args:
        forecast: Previsão do modelo de cantos.
        books: Livros de cantos da Betclic.
        fair: Preços de cantos da Pinnacle sem margem ({(mercado, seleção): p}); None/vazio sem eles.
        home: Equipa da casa (nome da casa), para o texto.
        away: Equipa de fora.
    """
    fair = fair or {}
    lines = []
    for market in CORNER_MARKETS:
        book = _main_line(books, market, fair)
        if book is None:
            continue
        priced = all((s.market, s.key) in fair for s in book.selections)
        selections = []
        for sel in book.selections:
            p = fair[(sel.market, sel.key)] if priced else forecast.probability(sel.market, sel.key)
            selections.append({"selection": sel.label, "betclic_odds": sel.odds,
                               "fair_odds": round(1 / p, 2) if p > 0 else None})
        lines.append({"market": MARKET_NAMES[market], "margin_pct": round(100 * overround(book), 1),
                      "source": PINNACLE if priced else MODEL, "selections": selections})
    source = PINNACLE if any(line["source"] == PINNACLE for line in lines) else MODEL
    names = f" ({home} – {away})" if home and away else ""
    where = ("odds justas da Pinnacle sem margem" if source == PINNACLE
             else "odds justas do nosso modelo de cantos (só informação: sem o preço da Pinnacle não há aposta)")
    return {
        "expected_home": round(forecast.expected_home, 1), "expected_away": round(forecast.expected_away, 1),
        "expected_total": round(forecast.expected_total, 1), "source": source, "lines": lines,
        "label": f"Cantos esperados {_decimal(forecast.expected_home)} – {_decimal(forecast.expected_away)}{names}, "
                 f"total {_decimal(forecast.expected_total)}; {where}",
        "confidence_label": "preço da Pinnacle" if source == PINNACLE
        else "estimativa do nosso modelo de cantos, sem a Pinnacle: só informação",
    }


class CornerDesk:
    """Os cantos de uma execução (ver o topo do módulo): modelo, valor aparente, escolha e preço da Pinnacle."""

    def __init__(self, settings: Settings, pinnacle: PinnacleCorners | None = None,
                 model: CornerModel | None = None) -> None:
        """Cria a mesa de cantos.

        Args:
            settings: Configuração (corners_*, odds_api_low_credits e o intervalo de odds das apostas).
            pinnacle: Fonte dos preços de cantos da Pinnacle (None = nunca pede).
            model: Modelo de cantos (por omissão, o da investigação).
        """
        self.settings = settings
        self.pinnacle = pinnacle
        self.model = model or CornerModel()
        self.priced = PinnacleCorners.priced(settings.corners_reference_markets)
        self.compared = 0  # jogos desta execução com o preço de cantos da Pinnacle (ver price)

    def fit(self, results: Iterable[MatchResult], today: date) -> FittedCorners | None:
        """Modelo de cantos ajustado com os resultados (None se nenhum jogo tiver cantos e odds de fecho)."""
        fitted = self.model.fit(results, today)
        return fitted if fitted.games else None

    def prepare(self, fitted: FittedCorners, league: League, event: OddsEvent, home: str, away: str,
                prediction: Probabilities, reference: Probabilities | None, books: list[MarketBook],
                context: dict, event_id: str | None, previous: CornerGame | None = None) -> CornerGame:
        """Previsão, contexto e valor aparente de um jogo (ver o topo do módulo).

        O mesmo jogo pode vir de várias casas: fica o que tem livros de cantos (a previsão e o bloco do contexto são
        partilhados, para todas as apostas do jogo verem o mesmo).

        Args:
            fitted: Modelo de cantos ajustado da liga.
            league: Liga do jogo.
            event: Jogo nesta casa.
            home: Equipa da casa (nome dos dados).
            away: Equipa de fora (nome dos dados).
            prediction: Probabilidades do modelo de golos.
            reference: Probabilidades segundo a Pinnacle (None sem elas).
            books: Livros de cantos desta casa para o jogo (vazio se não os tiver).
            context: Contexto do jogo nesta casa.
            event_id: Identificador do jogo na The Odds API.
            previous: O que o jogo já tinha de outra casa.
        """
        if previous is not None and (previous.books or not books):
            return previous
        if previous is not None:
            forecast = previous.prediction.corners
        else:
            source = reference or prediction
            forecast = fitted.predict(home, away, source.home, source.away, source.over25, league.code)
        info = previous.info if previous is not None else {}
        info.clear()
        info.update(corner_context(forecast, books, None, event.home, event.away))  # type: ignore[arg-type]
        with_corners = replace(prediction, corners=forecast)
        edge = self.apparent_edge(books, with_corners) if reference is not None else None
        return CornerGame(league, event, home, away, with_corners, reference, books, info, context, event_id, edge)

    def apparent_edge(self, books: list[MarketBook], prediction: Probabilities) -> float | None:
        """Maior (odd × probabilidade do modelo − 1) entre as seleções de cantos que a Pinnacle pode dar, com odd
        dentro do intervalo das apostas (None se não houver nenhuma)."""
        rules = self.settings.stake
        edges = [sel.odds * p - 1 for book in books if book.market in self.priced for sel in book.selections
                 if rules.min_odds <= sel.odds <= rules.max_odds
                 and (p := prediction.probability(sel.market, sel.key)) is not None]
        return max(edges, default=None)

    def choose(self, games: Iterable[CornerGame]) -> list[CornerGame]:
        """Os jogos que merecem um pedido à Pinnacle: com preço de 1X2 dela, identificador e liga na The Odds API, e
        valor aparente ≥ corners_screen_edge; os corners_reference_games de maior valor aparente."""
        eligible = [g for g in games if g.edge is not None and g.edge >= self.settings.corners_screen_edge
                    and g.event_id and g.reference is not None and g.league.odds_api_sport]
        return sorted(eligible, key=lambda g: g.edge, reverse=True)[: max(0, self.settings.corners_reference_games)]

    def price(self, games: Iterable[CornerGame], credits: Callable[[], int | None],
              warnings: list[str]) -> list[tuple[CornerGame, Probabilities]]:
        """Pede os cantos da Pinnacle para os jogos escolhidos; devolve cada jogo com a referência completada.

        Antes de cada pedido confirma os créditos (`credits`: os que restam, None se não se sabe): abaixo de
        odds_api_low_credits pára e avisa. Um jogo sem cantos na Pinnacle fica de fora (só informação). O bloco
        do contexto dos jogos com preço passa a mostrar as odds justas da Pinnacle.
        """
        chosen = self.choose(games)
        if not chosen or self.pinnacle is None:
            return []
        priced = []
        for game in chosen:
            if (left := credits()) is not None and left < self.settings.odds_api_low_credits:
                warnings.append(f"Cantos: sem o preço da Pinnacle (restam {left} créditos da The Odds API)")
                break
            fair = self.pinnacle.fetch(str(game.league.odds_api_sport), str(game.event_id),
                                       self.settings.corners_reference_markets)
            log.info("Cantos %s – %s (valor aparente %+.1f%%): %d preços da Pinnacle", game.event.home,
                     game.event.away, 100 * (game.edge or 0.0), len(fair))
            if not fair or game.reference is None:
                continue
            game.info.update(corner_context(game.prediction.corners, game.books, fair,  # type: ignore[arg-type]
                                            game.event.home, game.event.away))
            priced.append((game, replace(game.reference, exact={**(game.reference.exact or {}), **fair})))
        self.compared += len(priced)
        return priced

    def summary(self, games: Iterable[CornerGame], corner_bets: int) -> str:
        """Linha dos cantos para o resumo do relatório: o que foi visto e porque há (ou não há) apostas de cantos.

        Vazia quando nenhum jogo teve cantos na casa (ex.: a Betclic recusou a leitura).

        Args:
            games: Jogos da execução com cantos (os de CornerDesk.prepare).
            corner_bets: Apostas de cantos que ficaram na lista.
        """
        with_books = [g for g in games if g.books]
        if not with_books:
            return ""
        margins = [overround(book) for g in with_books if (book := main_line(g.books, "corners_total"))]
        margin = f" (margem média de {100 * sum(margins) / len(margins):.0f}% no total)" if margins else ""
        head = f"🚩 Cantos: {len(with_books)} jogo{'s' if len(with_books) != 1 else ''} com cantos na Betclic{margin}"
        hopeful = sum(g.edge is not None and g.edge >= self.settings.corners_screen_edge for g in with_books)
        if not hopeful:
            return f"{head}; nenhuma linha com valor aparente pelo nosso modelo: sem apostas de cantos."
        compared = (f"{self.compared} comparado{'s' if self.compared != 1 else ''} com a Pinnacle"
                    if self.compared else "sem o preço de cantos da Pinnacle")
        bets = f"{corner_bets} aposta{'s' if corner_bets != 1 else ''} de cantos" if corner_bets else \
            "nenhuma aposta de cantos"
        return f"{head}; {hopeful} com valor aparente, {compared}: {bets}."
