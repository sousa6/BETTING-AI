"""Mercados de cantos: chaves e textos das seleções, leitura das odds de cantos da Betclic e linhas principais.

Chaves (as de markets.py, do ponto de vista da casa): "corners_total", "corners_home", "corners_away" ("O9.5",
"U9.5"…), "corners_1x2" ("1", "X", "2") e "corners_handicap" ("-1.5|1", "-1.5|2": linha do lado da casa). As
funções total_key e handicap_key são a única forma de escrever as chaves, para que as odds da Betclic e os preços da
Pinnacle (corner_reference.py) caiam nas mesmas seleções.

Cada MarketBook é uma linha completa (todas as seleções que cobrem os resultados), para retirar a margem; linhas
incompletas ou com um lado suspenso ficam de fora. Só meias-linhas (sem reembolso, como os mercados de golos).

Betclic: categoria "Estatísticas" (id "ca_ftb_prp") da página do jogo, que NÃO vem no HTML (o ng-state só traz
"Top"); chega pelo pedido gRPC-web GetMatchWithNotification (grpcweb.py). O dict descodificado tem a forma do
ng-state: match.contestants[i].name; match.subCategories[] ({"id": "subca_ftb_crnr", "name": "Cantos"}).markets[]
{name, selectionMatrix[].selections[].selectionOneof.selection {name, odds, status (1 = aberta)}}. Nomes lidos:
"Total de Cantos" ("Acima de 9,5"/"Abaixo de 9,5"), "Total de Cantos - <equipa>", "Mais Cantos" (casa/"Empate"/
fora) e "Total de Cantos - Handicap" ("Casa (-2,5)"/"Fora (+2.5)"). A grelha pode vir desalinhada: os lados juntam-se
pela linha, não pela linha da grelha. Jogos a mais de ~4 dias ainda não têm a categoria (o servidor responde com
"Top").

Ficam de fora: os cantos da 1.ª parte (o football-data só tem os cantos do jogo inteiro: não há como os prever nem
liquidar), os intervalos e o par/ímpar, e os cantos da Betano (margem ~25%, pior do que a Betclic em quase todas as
linhas comparadas).
"""

from __future__ import annotations

import re

from .markets import MarketBook, Selection

_NUMBER = re.compile(r"[+-]?\d+(?:[.,]\d+)?")


def total_key(side: str, line: float) -> str:
    """Chave de mais/menos: ("O", 9.5) → "O9.5"."""
    return f"{side}{line:g}"


def handicap_key(line: float, side: str) -> str:
    """Chave do handicap com a linha da casa: (-1.5, "1") → "-1.5|1"; (0.5, "2") → "+0.5|2"."""
    return f"{line:+g}|{side}"


def _text(line: float, signed: bool = False) -> str:
    """Linha em texto pt-PT: 9.5 → "9,5"; com sinal, -1.5 → "-1,5" e 1.5 → "+1,5"."""
    return (f"{line:+.1f}" if signed else f"{line:.1f}").replace(".", ",")


def over_under_book(market: str, line: float, over: float, under: float, team: str | None = None) -> MarketBook:
    """Livro mais/menos de cantos com os textos pt-PT ("Mais de 9,5 cantos"; "Benfica: mais de 4,5 cantos")."""
    if team:
        labels = (f"{team}: mais de {_text(line)} cantos", f"{team}: menos de {_text(line)} cantos")
    else:
        labels = (f"Mais de {_text(line)} cantos", f"Menos de {_text(line)} cantos")
    return MarketBook(market, (Selection(market, total_key("O", line), labels[0], over),
                               Selection(market, total_key("U", line), labels[1], under)))


def one_x_two_book(home: str, away: str, odds: tuple[float, float, float]) -> MarketBook:
    """Livro "mais cantos" ("Mais cantos: Benfica", "Mais cantos: empate", "Mais cantos: Braga")."""
    labels = (f"Mais cantos: {home}", "Mais cantos: empate", f"Mais cantos: {away}")
    return MarketBook("corners_1x2", tuple(Selection("corners_1x2", key, label, o)
                                           for key, label, o in zip("1X2", labels, odds, strict=True)))


def handicap_book(home: str, away: str, line: float, home_odds: float, away_odds: float) -> MarketBook:
    """Livro do handicap asiático de cantos (meia-linha), com a linha do lado da casa ("Cantos: Benfica -1,5")."""
    return MarketBook("corners_handicap", (
        Selection("corners_handicap", handicap_key(line, "1"), f"Cantos: {home} {_text(line, True)}", home_odds),
        Selection("corners_handicap", handicap_key(line, "2"), f"Cantos: {away} {_text(-line, True)}", away_odds)))


def overround(book: MarketBook) -> float:
    """Margem da casa na linha: soma das probabilidades implícitas − 1 (0,18 = 18%)."""
    return sum(1 / s.odds for s in book.selections) - 1


def main_line(books: list[MarketBook], market: str) -> MarketBook | None:
    """A linha principal de um mercado: nos de duas vias, a mais equilibrada (odds mais próximas); no "mais
    cantos", o único livro. None se o mercado não tiver livros."""
    candidates = [b for b in books if b.market == market]
    if len(candidates) <= 1:
        return candidates[0] if candidates else None
    return min(candidates, key=lambda b: abs(1 / b.selections[0].odds - 1 / b.selections[-1].odds))


def _number(text: str) -> float | None:
    """Primeiro número de um texto, com vírgula ou ponto ("Acima de 9,5" → 9.5; "SC Braga (+3.5)" → 3.5)."""
    found = _NUMBER.search(text)
    return float(found.group().replace(",", ".")) if found else None


def _half_line(value: float | None) -> bool:
    """Se é uma meia-linha (x,5): sem reembolso possível."""
    return value is not None and abs(value % 1 - 0.5) < 1e-9


class BetclicCorners:
    """Lê os mercados de cantos da categoria "Estatísticas" de um jogo da Betclic (dict do gRPC ou do ng-state)."""

    TOTAL = "Total de Cantos"
    ONE_X_TWO = "Mais Cantos"
    HANDICAP = "Total de Cantos - Handicap"
    TEAM_PREFIX = "Total de Cantos - "

    def __init__(self, home: str | None = None, away: str | None = None) -> None:
        """Cria o leitor.

        Args:
            home: Equipa da casa na Betclic; por omissão, a primeira dos "contestants" do próprio jogo.
            away: Equipa de fora; por omissão, a segunda.
        """
        self.home = home
        self.away = away

    def parse(self, payload: object) -> list[MarketBook]:
        """Livros de cantos (vazio se o jogo não tiver a categoria ou o formato mudar). Nunca lança exceção."""
        match = payload.get("match", payload) if isinstance(payload, dict) else None
        if not isinstance(match, dict):
            return []
        names = [str(c.get("name", "")).strip() for c in match.get("contestants") or [] if isinstance(c, dict)]
        home = self.home or (names[0] if len(names) == 2 else None)
        away = self.away or (names[1] if len(names) == 2 else None)
        if not home or not away:
            return []
        books: list[MarketBook] = []
        for sub in match.get("subCategories") or []:
            for market in (sub.get("markets") or []) if isinstance(sub, dict) else []:
                if isinstance(market, dict):
                    books += self._market(market, home, away)
        return books

    def _market(self, market: dict, home: str, away: str) -> list[MarketBook]:
        """Livros de um mercado da categoria (vazio se não for um dos lidos)."""
        name = str(market.get("name", "")).strip()
        rows = self._rows(market)
        if name == self.TOTAL:
            return self._totals("corners_total", rows, None)
        if name == f"{self.TEAM_PREFIX}{home}":
            return self._totals("corners_home", rows, home)
        if name == f"{self.TEAM_PREFIX}{away}":
            return self._totals("corners_away", rows, away)
        if name == self.ONE_X_TWO:
            return self._one_x_two(rows, home, away)
        if name == self.HANDICAP:
            return self._handicaps(rows, home, away)
        return []

    @staticmethod
    def _rows(market: dict) -> list[list[tuple[str, float]]]:
        """Linhas da matriz de seleções como [(nome, odd)], sem as células vazias, suspensas, fechadas ou sem odd.

        A matriz é uma grelha por colunas (ex.: "Acima" | "Abaixo") e as linhas podem vir desalinhadas quando falta
        uma célula ("Acima de 3,5" ao lado de "Abaixo de 2,5"): por isso os totais e o handicap juntam os lados pela
        linha, não pela posição na grelha.
        """
        out = []
        for row in market.get("selectionMatrix") or []:
            cells = []
            for cell in (row.get("selections") or []) if isinstance(row, dict) else []:
                sel = (cell.get("selectionOneof") or {}).get("selection") or cell.get("selection") \
                    if isinstance(cell, dict) else None
                try:
                    if sel and sel.get("status") in (None, 1) and float(sel["odds"]) > 1:
                        cells.append((str(sel["name"]).strip(), float(sel["odds"])))
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
            out.append(cells)
        return out

    @staticmethod
    def _totals(market: str, rows: list[list[tuple[str, float]]], team: str | None) -> list[MarketBook]:
        """Linhas "Acima de L" / "Abaixo de L" (só meias-linhas), juntas pela linha."""
        sides: dict[float, dict[str, float]] = {}
        for name, odds in (cell for row in rows for cell in row):
            line = _number(name)
            side = "O" if name.startswith("Acima") else "U" if name.startswith("Abaixo") else None
            if side and line is not None and _half_line(line):
                sides.setdefault(line, {})[side] = odds
        return [over_under_book(market, line, s["O"], s["U"], team)
                for line, s in sorted(sides.items()) if "O" in s and "U" in s]

    @staticmethod
    def _one_x_two(rows: list[list[tuple[str, float]]], home: str, away: str) -> list[MarketBook]:
        """Três seleções: casa, "Empate", fora (as três têm de estar disponíveis)."""
        cells = [cell for row in rows for cell in row]
        if [n for n, _ in cells] != [home, "Empate", away]:
            return []
        return [one_x_two_book(home, away, (cells[0][1], cells[1][1], cells[2][1]))]

    @staticmethod
    def _handicaps(rows: list[list[tuple[str, float]]], home: str, away: str) -> list[MarketBook]:
        """Células "Casa (-2,5)" e "Fora (+2.5)" juntas pela linha da casa (meias-linhas)."""
        sides: dict[float, dict[str, float]] = {}
        for name, odds in (cell for row in rows for cell in row):
            line = _number(name.rsplit("(", 1)[-1])
            if line is None or not _half_line(line):
                continue
            if name.startswith(f"{home} ("):
                sides.setdefault(line, {})["1"] = odds
            elif name.startswith(f"{away} ("):
                sides.setdefault(-line, {})["2"] = odds
        return [handicap_book(home, away, line, s["1"], s["2"])
                for line, s in sorted(sides.items()) if "1" in s and "2" in s]
