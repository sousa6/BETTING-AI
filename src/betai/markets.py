"""Mercados de apostas: seleções, probabilidade pelo modelo, liquidação e leitura da página do jogo na Betclic.

Mercados (chave → seleções):
    "1x2"      Resultado final: "1", "X", "2".
    "handicap" Handicap europeu (3 vias), do ponto de vista da casa: "-1|1", "-1|X", "-1|2" = casa com -1 golo
               (a casa ganha a aposta "1" se vencer por 2+, "X" se vencer por exatamente 1, "2" nos outros casos).
    "ht"       Resultado ao intervalo: "1", "X", "2".
    "totals"   Golos no jogo: "O2.5" (mais de 2,5), "U2.5" (menos de 2,5)…
    "btts"     Ambas marcam: "Y" (sim), "N" (não).
    "dc"       Hipótese dupla: "1X", "12", "X2" (duas das três seleções ganham sempre: ver fair_book em value.py).
    "home_totals", "away_totals"  Golos de uma equipa: "O1.5", "U1.5"…
    "ht_totals"      Golos na 1.ª parte: "O0.5", "U0.5"…
    "result_totals"  Resultado e golos: "1&O2.5" (a casa vence e há mais de 2,5 golos), "X&U2.5"…
    "btts_totals"    Ambas marcam e golos: "Y&O2.5", "N&U2.5"…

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
                "btts": "Ambas marcam", "dc": "Hipótese dupla", "home_totals": "Golos da equipa da casa",
                "away_totals": "Golos da equipa de fora", "ht_totals": "Golos na 1.ª parte",
                "result_totals": "Resultado e golos", "btts_totals": "Ambas marcam e golos",
                "corners_total": "Cantos", "corners_home": "Cantos da equipa da casa",
                "corners_away": "Cantos da equipa de fora", "corners_1x2": "Mais cantos",
                "corners_handicap": "Handicap de cantos"}
CORNER_MARKETS = ("corners_total", "corners_home", "corners_away", "corners_1x2", "corners_handicap")

HALF_MARKETS = ("ht", "ht_totals")
COMBO_MARKETS = ("result_totals", "btts_totals")


def is_half(market: str | None) -> bool:
    """Se o mercado é da 1.ª parte (calcula-se e liquida-se com os golos ao intervalo)."""
    return market in HALF_MARKETS


def goal_line(market: str, key: str) -> float | None:
    """Linha do total de golos do jogo de que a seleção depende ("1&O2.5" → 2,5); None se não depender de nenhuma."""
    return float(key.rpartition("&")[2][1:]) if market == "totals" or market in COMBO_MARKETS else None


def is_corner(market: str | None) -> bool:
    """Se o mercado é de cantos (liquida-se com os cantos, não com os golos)."""
    return market in CORNER_MARKETS


@dataclass(frozen=True)
class Selection:
    """Uma seleção com odd.

    Attributes:
        market: Mercado (ver o topo do módulo).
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
    """Se a seleção ganha com este resultado (nos mercados da 1.ª parte, o resultado ao intervalo; para os de cantos, os
    cantos da casa e de fora).

    Raises:
        ValueError: mercado ou seleção desconhecidos.
    """
    if market in ("1x2", "ht"):
        return _three_way(home - away) == key
    if market == "handicap":
        line, _, side = key.partition("|")
        return _three_way(home - away + int(line)) == side
    if market == "dc":
        return _three_way(home - away) in key
    if market in COMBO_MARKETS:
        side, _, total = key.partition("&")
        return wins("1x2" if market == "result_totals" else "btts", side, home, away) \
            and wins("totals", total, home, away)
    if market in ("home_totals", "away_totals"):
        return wins("totals", key, *((home, 0) if market == "home_totals" else (0, away)))
    if market in ("totals", "ht_totals"):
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
    """Probabilidade da seleção pela matriz de resultados (a do intervalo nos da 1.ª parte)."""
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
    if is_half(market):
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


def _book(market: str, rows: list[tuple[str, str, float | None]]) -> MarketBook | None:
    """Livro com as seleções (chave, texto, odd); None se faltar alguma odd (sem todas não se tira a margem)."""
    if any(odds is None or odds <= 1 for *_, odds in rows):
        return None
    return MarketBook(market, tuple(Selection(market, key, label, float(odds or 0)) for key, label, odds in rows))


def _goals_text(total: str) -> str:
    """ "O2.5" → "mais de 2,5 golos"."""
    return f"{'mais' if total[0] == 'O' else 'menos'} de {float(total[1:]):.1f} golos".replace(".", ",")


def totals_book(market: str, line: float, over: float | None, under: float | None, home: str,
                away: str) -> MarketBook | None:
    """Mais/menos golos no jogo, de uma equipa ou na 1.ª parte ("totals", "home_totals", "away_totals", "ht_totals")."""
    rows = []
    for key, odds in ((f"O{line}", over), (f"U{line}", under)):
        text = _goals_text(key)
        label = {"home_totals": f"{home}: {text}", "away_totals": f"{away}: {text}",
                 "ht_totals": f"1.ª parte: {text}"}.get(market, text[0].upper() + text[1:])
        rows.append((key, label, odds))
    return _book(market, rows)


def double_chance_book(home: str, away: str, home_draw: float | None, either: float | None,
                       away_draw: float | None) -> MarketBook | None:
    """Hipótese dupla."""
    return _book("dc", [("1X", f"{home} não perde (hipótese dupla 1X)", home_draw),
                        ("12", f"{home} ou {away} vence (hipótese dupla 12)", either),
                        ("X2", f"{away} não perde (hipótese dupla X2)", away_draw)])


def both_score_book(yes: float | None, no: float | None) -> MarketBook | None:
    """Ambas marcam."""
    return _book("btts", [("Y", "Ambas marcam: sim", yes), ("N", "Ambas marcam: não", no)])


def half_time_book(home: str, away: str, one: float | None, draw: float | None, two: float | None) -> MarketBook | None:
    """Resultado ao intervalo."""
    return _book("ht", [("1", f"Intervalo: {home} a vencer", one), ("X", "Intervalo: empate", draw),
                        ("2", f"Intervalo: {away} a vencer", two)])


def handicap_book(home: str, away: str, line: int, one: float | None, draw: float | None,
                  two: float | None) -> MarketBook | None:
    """Handicap europeu, com a linha do lado da casa."""
    return _book("handicap", [(f"{line:+d}|{side}", handicap_label(home, away, line, side), odds)
                              for side, odds in (("1", one), ("X", draw), ("2", two))])


def combo_book(market: str, odds: dict[str, float | None], home: str, away: str) -> MarketBook | None:
    """Combinado de resultado (ou ambas marcam) com mais/menos golos; `odds` com todas as seleções da linha."""
    sides = {"1": f"{home} vence", "X": "Empate", "2": f"{away} vence", "Y": "Ambas marcam", "N": "Não marcam ambas"}
    return _book(market, [(key, f"{sides[key[0]]} e {_goals_text(key[2:])}", price) for key, price in odds.items()])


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
        """Todos os mercados seguidos menos os cantos (vazio se a página não tiver o formato esperado)."""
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
            elif name == f"{self.home} - Total de golos":
                books += self._rows(market, 2, lambda pairs: self._totals(pairs, "home_totals"))
            elif name == f"{self.away} - Total de golos":
                books += self._rows(market, 2, lambda pairs: self._totals(pairs, "away_totals"))
            elif name == "Resultado duplo":
                books += self._double_chance(market)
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
        return handicap_book(self.home, self.away, int(line), *(odds for _, odds in pairs))

    def _double_chance(self, market: dict) -> list[MarketBook]:
        """Hipótese dupla: cada seleção vem na sua linha ("A ou empate", "A ou B", "Empate ou B")."""
        prices: dict[str, float] = {}

        def collect(pairs: list[tuple[str, float]]) -> None:
            prices.update({name.lower(): odds for name, odds in pairs})

        self._rows(market, 1, collect)
        home, away = self.home.lower(), self.away.lower()
        book = double_chance_book(self.home, self.away, prices.get(f"{home} ou empate"),
                                  prices.get(f"{home} ou {away}"), prices.get(f"empate ou {away}"))
        return [book] if book else []

    def _totals(self, pairs: list[tuple[str, float]], market: str = "totals") -> MarketBook | None:
        """Linha "Acima de L", "Abaixo de L" (só linhas ,5: sem reembolso)."""
        (over_name, over), (under_name, under) = pairs
        line = _number(over_name)
        if line is None or line != _number(under_name) or line % 1 != 0.5 or not over_name.startswith("Acima"):
            return None
        return totals_book(market, line, over, under, self.home, self.away)

    @staticmethod
    def _btts(pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Sim", "Não"."""
        return both_score_book(pairs[0][1], pairs[1][1]) if [n for n, _ in pairs] == ["Sim", "Não"] else None

    def _half_time(self, pairs: list[tuple[str, float]]) -> MarketBook | None:
        """Linha "Casa", "Empate", "Fora" da 1.ª parte."""
        if [n for n, _ in pairs] != [self.home, "Empate", self.away]:
            return None
        return half_time_book(self.home, self.away, *(odds for _, odds in pairs))
