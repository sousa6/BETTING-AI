"""Mercados da página de um jogo na Betano (estado da página, ver betano_state.py).

Cada mercado traz o tipo ("HCTG", "DBLC"…) e as seleções com nome, odd e linha. Só se leem os mercados que a matriz de
resultados sabe calcular (ver markets.py), e só as linhas completas: uma linha com uma seleção em falta não deixa tirar
a margem. Os cantos da Betano não são lidos (os preços de cantos da Pinnacle comparam-se com os da Betclic).
"""

from __future__ import annotations

import re

from . import markets
from .betano_state import embedded_state
from .markets import MarketBook


class BetanoMatchPage:
    """Lê os mercados de golos e de resultado da página de um jogo."""

    # Tipo na Betano → mercado nosso de "mais/menos golos".
    TOTALS = {"HCTG": "totals", "OUHG": "home_totals", "OUAG": "away_totals", "OUH1": "ht_totals"}

    def __init__(self, home: str, away: str) -> None:
        """Cria o leitor com os nomes das equipas na Betano (as seleções usam-nos)."""
        self.home = home
        self.away = away

    def parse(self, html: str) -> list[MarketBook]:
        """Todos os livros completos da página (vazio se ela não tiver o formato esperado)."""
        return self.parse_state(embedded_state(html))

    def parse_state(self, state: dict | None) -> list[MarketBook]:
        """Todos os livros completos do estado da página (vazio se não tiver o formato esperado)."""
        try:
            raw = state["data"]["event"]["markets"] if state else []
        except (KeyError, TypeError):
            return []
        books: list[MarketBook] = []
        for market in raw if isinstance(raw, list) else []:
            books += self._books(market)
        return books

    def _books(self, market: dict) -> list[MarketBook]:
        """Livros de um mercado (vazio se for de um tipo que não seguimos)."""
        kind, home, away = market.get("type"), self.home, self.away
        if kind == "FHMR":
            return self._handicaps(market)
        prices = self._prices(market.get("selections"))
        if kind in self.TOTALS:
            lines = sorted({float(m.group(1)) for name in prices if (m := re.search(r"(\d+\.5)$", name))})
            return self._complete(markets.totals_book(self.TOTALS[kind], line, prices.get(f"Mais de {line}"),
                                                      prices.get(f"Menos {line}"), home, away) for line in lines)
        if kind == "DBLC":
            return self._complete([markets.double_chance_book(
                home, away, prices.get(f"{home} ou Empate"), prices.get(f"{home} ou {away}"),
                prices.get(f"{away} ou Empate"))])
        if kind == "BTSC":
            return self._complete([markets.both_score_book(prices.get("Sim"), prices.get("Não"))])
        if kind == "H1RS":
            return self._complete([markets.half_time_book(home, away, prices.get(home), prices.get("Empate"),
                                                          prices.get(away))])
        line = re.search(r"\((\d+\.5)\)", str(market.get("name", "")))
        if kind in ("MROU", "BSOU") and line:
            point = float(line.group(1))
            sides = {"1": home, "X": "Empate", "2": away} if kind == "MROU" else {"Y": "Sim", "N": "Não"}
            odds = {}
            for key, name in sides.items():
                odds[f"{key}&O{point}"] = prices.get(f"{name} e Mais {point}", prices.get(f"{name} e Mais de {point}"))
                odds[f"{key}&U{point}"] = prices.get(f"{name} e Menos {point}")
            return self._complete([markets.combo_book("result_totals" if kind == "MROU" else "btts_totals", odds,
                                                      home, away)])
        return []

    def _handicaps(self, market: dict) -> list[MarketBook]:
        """Handicap europeu: as linhas vêm na tabela (tableLayout), com "Empate -1" a dar a linha da casa."""
        books = []
        for row in (market.get("tableLayout") or {}).get("rows") or []:
            for group in row.get("groupSelections") or []:
                prices = self._prices(group.get("selections"))
                line = next((int(m.group(1)) for name in prices if (m := re.fullmatch(r"Empate ([+-]\d+)", name))), 0)
                if line:
                    books.append(markets.handicap_book(
                        self.home, self.away, line, prices.get(f"{self.home} {line:+d}"),
                        prices.get(f"Empate {line:+d}"), prices.get(f"{self.away} {-line:+d}")))
        return self._complete(books)

    @staticmethod
    def _prices(selections: object) -> dict[str, float]:
        """Nome da seleção → odd (só odds válidas)."""
        prices = {}
        for selection in selections if isinstance(selections, list) else []:
            try:
                price = float(selection["price"])
            except (KeyError, TypeError, ValueError):
                continue
            if price > 1:
                prices[str(selection.get("name", "")).strip()] = price
        return prices

    @staticmethod
    def _complete(books) -> list[MarketBook]:
        """Só os livros completos (os construtores devolvem None quando falta uma odd)."""
        return [book for book in books if book]
