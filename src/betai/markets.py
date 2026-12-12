"""Mercados de apostas: seleções, probabilidade pelo modelo, liquidação e leitura da página do jogo na Betclic.

Mercados (chave → seleções):
    "1x2"      Resultado final: "1", "X", "2".
    "handicap" Handicap europeu (3 vias), do ponto de vista da casa: "-1|1", "-1|X", "-1|2" = casa com -1 golo
               (a casa ganha a aposta "1" se vencer por 2+, "X" se vencer por exatamente 1, "2" nos outros casos).
    "ht"       Resultado ao intervalo: "1", "X", "2".
    "totals"   Golos no jogo: "O2.5" (mais de 2,5), "U2.5" (menos de 2,5)…
    "btts"     Ambas marcam: "Y" (sim), "N" (não).

Mercados de cantos (ver corner_markets.py; contam os cantos, não os golos):
    "corners_total"    Cantos no jogo: "O9.5" (mais de 9,5), "U9.5" (menos de 9,5)… (só meias-linhas).
    "corners_home"     Cantos da equipa da casa: "O4.5", "U4.5"…
    "corners_away"     Cantos da equipa de fora: "O4.5", "U4.5"…
    "corners_1x2"      Mais cantos: "1" (casa), "X" (iguais), "2" (fora).
    "corners_handicap" Handicap asiático de cantos em meia-linha, com a linha do lado da casa: "-1.5|1" = casa com
                       -1,5 (ganha se cantos casa − 1,5 > cantos fora), "-1.5|2" = fora com +1,5 (o contrário).

Uma regra por mercado diz, para um resultado (golos casa, golos fora; ou cantos casa, cantos fora nos mercados de
cantos), se a seleção ganha: a mesma regra dá a probabilidade (somando a matriz de resultados do modelo) e liquida a
aposta (com o resultado real).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

MARKET_NAMES = {"1x2": "Resultado", "handicap": "Handicap", "ht": "Intervalo", "totals": "Golos",
                "btts": "Ambas marcam", "corners_total": "Cantos", "corners_home": "Cantos da equipa da casa",
                "corners_away": "Cantos da equipa de fora", "corners_1x2": "Mais cantos",
                "corners_handicap": "Handicap de cantos"}
CORNER_MARKETS = ("corners_total", "corners_home", "corners_away", "corners_1x2", "corners_handicap")


def is_corner(market: str | None) -> bool:
    """Se o mercado é de cantos (liquida-se com os cantos, não com os golos)."""
    return market in CORNER_MARKETS


@dataclass(frozen=True)
class Selection:
    """Uma seleção com odd.

    Attributes:
        market: Mercado ("1x2", "handicap", "ht", "totals", "btts" ou um dos de cantos, CORNER_MARKETS).
        key: Seleção dentro do mercado (ver o topo do módulo).
        label: Texto para o relatório (pt-PT, nomes da casa de apostas).
        odds: Odd.
    """

    market: str
    key: str
    label: str
    odds: float


@dataclass(frozen=True)
class MarketBook:
    """As seleções de uma linha de um mercado, que juntas cobrem todos os resultados (para retirar a margem)."""

    market: str
    selections: tuple[Selection, ...]


def _three_way(diff: float) -> str:
    """"1", "X" ou "2" pela diferença (casa − fora) de golos ou de cantos."""
    return "1" if diff > 0 else "X" if diff == 0 else "2"


def wins(market: str, key: str, home: int, away: int) -> bool:
    """Se a seleção ganha com este resultado (para o mercado "ht", o resultado ao intervalo; para os de cantos, os
    cantos da casa e de fora).

    Raises:
        ValueError: mercado ou seleção desconhecidos.
    """
    if market in ("1x2", "ht"):
        return _three_way(home - away) == key
    if market == "handicap":
        line, _, side = key.partition("|")
        return _three_way(home - away + int(line)) == side
    if market == "totals":
        line = float(key[1:])
        return home + away > line if key[0] == "O" else home + away < line
    if market == "btts":
        return (home > 0 and away > 0) == (key == "Y")
    if market in ("corners_total", "corners_home", "corners_away"):
        count = {"corners_home": home, "corners_away": away}.get(market, home + away)
        line = float(key[1:])
        return count > line if key[0] == "O" else count < line
    if market == "corners_1x2":
        return _three_way(home - away) == key
    if market == "corners_handicap":
        line, _, side = key.partition("|")
        return _three_way(home + float(line) - away) == side
    raise ValueError(f"Mercado desconhecido: {market}")


def probability(market: str, key: str, matrix: dict[tuple[int, int], float]) -> float:
    """Probabilidade da seleção pela matriz de resultados (a do intervalo para o mercado "ht")."""
    return sum(p for (i, j), p in matrix.items() if wins(market, key, i, j))


def settle(market: str, key: str, full_time: tuple[int, int], half_time: tuple[int, int] | None,
           corners: tuple[int, int] | None = None) -> bool | None:
    """Se a aposta ganhou (None quando falta o resultado ao intervalo num mercado de intervalo, ou os cantos num
    mercado de cantos).

    Args:
        market: Mercado da aposta.
        key: Seleção.
        full_time: Golos (casa, fora) no fim do jogo.
        half_time: Golos ao intervalo (None se não houver).
        corners: Cantos (casa, fora) no fim do jogo (None se não houver: o placar da ESPN não os tem).
    """
    if is_corner(market):
        return None if corners is None else wins(market, key, *corners)
    if market == "ht":
        return None if half_time is None else wins(market, key, *half_time)
    return wins(market, key, *full_time)


def handicap_label(home: str, away: str, line: int, side: str) -> str:
    """Handicap em linguagem simples: "Benfica vence por 2 ou mais (handicap Benfica -1)"."""
    tag = f"handicap {home} {line:+d}"
    if side == "1":
        text = (f"{home} vence por {1 - line} ou mais" if line < 0 else f"{home} não perde" if line == 1
                else f"{home} não perde por {line} ou mais")
    elif side == "X":
        text = f"{home} vence por exatamente {-line}" if line < 0 else f"{away} vence por exatamente {line}"
    else:
        text = (f"{away} vence por {line + 1} ou mais" if line > 0 else f"{away} não perde" if line == -1
                else f"{away} não perde por {-line} ou mais")
    return f"{text} ({tag})"


def _number(text: str) -> float | None:
    """Primeiro número de um texto, com vírgula ou ponto ("Acima de 2,5" → 2.5)."""
    match = re.search(r"[+-]?\d+(?:[.,]\d+)?", text)
    return float(match.group().replace(",", ".")) if match else None


class BetclicMatchPage:
    """Lê os mercados da página de um jogo na Betclic (estado embutido "ng-state", tal como na competição)."""

    _STATE = re.compile(r'<script id="ng-state" type="application/json">(.*?)</script>', re.S)

    def __init__(self, home: str, away: str, match_id: str | None = None) -> None:
        """Cria o leitor.

        Args:
            home: Equipa da casa na Betclic (para os textos das seleções).
            away: Equipa de fora.
            match_id: Número do jogo na Betclic (a página pode trazer outros jogos, sem mercados).
        """
        self.home = home
        self.away = away
        self.match_id = match_id

    def parse(self, html: str) -> list[MarketBook]:
        """Mercados de handicap, intervalo, golos e ambas marcam (vazio se a página não tiver o formato esperado)."""
        found = self._STATE.search(html)
        if not found:
            return []
        try:
            match = self._match(json.loads(found.group(1)))
        except ValueError:
            return []
        if not match:
            return []
        books: list[MarketBook] = []
        for market in (m for sub in match.get("subCategories") or [] for m in sub.get("markets") or []):
            name = str(market.get("name", ""))
            if name == "Resultado handicap":
                books += self._rows(market, 3, self._handicap)
            elif name == "Total de golos - acima/abaixo":
                books += self._rows(market, 2, self._totals)
            elif name == "As duas equipas marcam":
                books += self._rows(market, 2, self._btts)
            for group in market.get("groupMarkets") or []:
                if str(group.get("name", "")) == "1.ª parte":
                    books += self._rows(group, 3, self._half_time)
        return books

    def _match(self, node: object) -> dict | None:
        """O objeto do jogo com mercados ("subCategories" não vazio; o do match_id, se for dado)."""
        stack = [node]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                if item.get("subCategories") and "matchId" in item \
                        and (self.match_id is None or str(item["matchId"]) == self.match_id):
                    return item
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
        return None

    @staticmethod
    def _rows(market: dict, size: int, build) -> list[MarketBook]:
        """Cada linha da matriz de seleções com `size` seleções válidas vira um livro (via `build`)."""
        books = []
        for row in market.get("selectionMatrix") or []:
            cells = [s.get("selectionOneof", {}).get("selection") for s in row.get("selections") or []]
            if len(cells) != size or not all(cells):
                continue
            try:
                pairs = [(str(c["name"]).strip(), float(c["odds"])) for c in cells]
            except (KeyError, TypeError, ValueError):
                continue
            if any(o <= 1 for _, o in pairs) or any(c.get("status") not in (None, 1) for c in cells):
                continue
            book = build(pairs)
            if book:
                books.append(book)
        return books

    def _handicap(self, pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Casa (h)", "Empate (Casa h)", "Fora (−h)": o handicap lê-se no empate, do lado da casa."""
        draw_name = pairs[1][0]
        line = _number(draw_name.rsplit(" ", 1)[-1]) if self.home in draw_name else None
        if line is None or line != int(line) or line == 0:
            return None
        h = int(line)
        return MarketBook("handicap", tuple(
            Selection("handicap", f"{h:+d}|{side}", handicap_label(self.home, self.away, h, side), odds)
            for side, (_, odds) in zip("1X2", pairs, strict=True)))

    def _totals(self, pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Acima de L", "Abaixo de L" (só linhas ,5: sem reembolso)."""
        (over_name, over), (under_name, under) = pairs
        line = _number(over_name)
        if line is None or line != _number(under_name) or line % 1 != 0.5 or not over_name.startswith("Acima"):
            return None
        text = f"{line:.1f}".replace(".", ",")
        return MarketBook("totals", (Selection("totals", f"O{line}", f"Mais de {text} golos", over),
                                     Selection("totals", f"U{line}", f"Menos de {text} golos", under)))

    @staticmethod
    def _btts(pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Sim", "Não"."""
        if [n for n, _ in pairs] != ["Sim", "Não"]:
            return None
        return MarketBook("btts", (Selection("btts", "Y", "Ambas marcam: sim", pairs[0][1]),
                                   Selection("btts", "N", "Ambas marcam: não", pairs[1][1])))

    def _half_time(self, pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Casa", "Empate", "Fora" da 1.ª parte."""
        if [n for n, _ in pairs] != [self.home, "Empate", self.away]:
            return None
        labels = (f"Intervalo: {self.home} a vencer", "Intervalo: empate", f"Intervalo: {self.away} a vencer")
        return MarketBook("ht", tuple(Selection("ht", key, label, odds)
                                      for key, label, (_, odds) in zip("1X2", labels, pairs, strict=True)))
