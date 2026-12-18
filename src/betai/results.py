"""Resultados históricos das ligas (football-data.co.uk: CSV grátis com golos, xG, cantos e odds de fecho)."""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from datetime import date, datetime

import requests

from .fair import devig_power
from .http import DEFAULT_TIMEOUT

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MatchResult:
    """Um jogo terminado.

    Attributes:
        league: Código da divisão ("P1").
        day: Data do jogo.
        home: Equipa da casa (nome do football-data).
        away: Equipa de fora.
        home_goals: Golos da equipa da casa.
        away_goals: Golos da equipa de fora.
        home_xg: Golos esperados da casa, se o ficheiro os tiver.
        away_xg: Golos esperados de fora.
        home_ht: Golos da casa ao intervalo, se o ficheiro os tiver.
        away_ht: Golos de fora ao intervalo.
        closing: Probabilidades sem margem das odds de fecho de uma casa de referência, por mercado
            ({"1x2": {"1": p, …}, "totals": {"O2.5": p, "U2.5": p}}); vazio se o ficheiro não as tiver. Servem
            para o CLV (ver CLOSING_SOURCES).
        home_corners: Cantos da equipa da casa (coluna HC), se o ficheiro os tiver.
        away_corners: Cantos da equipa de fora (coluna AC).
    """

    league: str
    day: date
    home: str
    away: str
    home_goals: int
    away_goals: int
    home_xg: float | None = None
    away_xg: float | None = None
    home_ht: int | None = None
    away_ht: int | None = None
    closing: dict[str, dict[str, float]] = field(default_factory=dict)
    home_corners: int | None = None
    away_corners: int | None = None

    @property
    def corners(self) -> tuple[int, int] | None:
        """Cantos (casa, fora), ou None se faltar algum."""
        if self.home_corners is None or self.away_corners is None:
            return None
        return self.home_corners, self.away_corners

    @property
    def outcome(self) -> str:
        """Resultado: "1" (vitória da casa), "X" (empate) ou "2" (vitória de fora)."""
        if self.home_goals > self.away_goals:
            return "1"
        return "X" if self.home_goals == self.away_goals else "2"


def season_code(day: date, back: int = 0) -> str:
    """Código da época do football-data ("2627" para 2026/27); as épocas começam em julho.

    Args:
        day: Dia de referência.
        back: Quantas épocas para trás (0 = a atual).
    """
    start = (day.year if day.month >= 7 else day.year - 1) - back
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


def _float(value: str | None) -> float | None:
    """Número de uma célula do CSV (None se vazia ou inválida)."""
    try:
        return float(value) if value not in (None, "") else None
    except ValueError:
        return None


def _count(value: str | None) -> int | None:
    """Contagem inteira de uma célula do CSV (None se vazia ou inválida)."""
    number = _float(value)
    return None if number is None else int(number)


def _day(value: str) -> date | None:
    """Data "dd/mm/aaaa" ou "dd/mm/aa"."""
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value.strip(), fmt).date()
        except ValueError:
            continue
    return None


# Odds de fecho de referência, por ordem de preferência: a Pinnacle (o football-data deixou de a publicar a meio de
# 2025/26) e a Betfair Exchange, tão certeira ao fecho como a Pinnacle (log loss 0,9535 contra 0,9539 em 3 106 jogos
# com as duas, de 2019/20 a 2025/26).
CLOSING_SOURCES = (
    {"1x2": {"1": "PSCH", "X": "PSCD", "2": "PSCA"}, "totals": {"O2.5": "PC>2.5", "U2.5": "PC<2.5"}},
    {"1x2": {"1": "BFECH", "X": "BFECD", "2": "BFECA"}, "totals": {"O2.5": "BFEC>2.5", "U2.5": "BFEC<2.5"}},
)

# Soma das probabilidades (1/odd) aceitável num fecho a sério. Em 8 088 jogos da Betfair (2025/26 e 2026/27) 98% ficam
# entre 1,00 e 1,02, e a Pinnacle anda pelos 1,03 (99,9% até 1,07). Fora disto a linha está estragada: um mercado quase
# sem ofertas (Atromitos–AEK a 16/12/2026: 1,46/1,67/2,15 soma 1,75) dava CLV falso de +60%.
CLOSING_OVERROUND = (0.99, 1.08)


def _plausible(odds: dict[str, float | None]) -> bool:
    """Se as odds de fecho estão completas e a margem é a de um mercado a sério (ver CLOSING_OVERROUND)."""
    if any(o is None or o <= 1 for o in odds.values()):
        return False
    low, high = CLOSING_OVERROUND
    return low <= sum(1 / o for o in odds.values() if o) <= high


def _closing(row: dict) -> dict[str, dict[str, float]]:
    """Odds de fecho de referência da linha do CSV, sem margem, por mercado (a primeira fonte plausível de cada)."""
    closing: dict[str, dict[str, float]] = {}
    for source in CLOSING_SOURCES:
        for market, columns in source.items():
            odds = {key: _float(row.get(column)) for key, column in columns.items()}
            if market not in closing and _plausible(odds):
                closing[market] = devig_power(odds)  # type: ignore[arg-type]
    return closing


def parse_results(text: str, league: str) -> list[MatchResult]:
    """Converte o CSV de uma divisão em jogos terminados (linhas incompletas são ignoradas).

    Args:
        text: Conteúdo do CSV.
        league: Código da divisão.
    """
    results = []
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        day = _day(row.get("Date") or "")
        home_goals, away_goals = _float(row.get("FTHG")), _float(row.get("FTAG"))
        if not day or not row.get("HomeTeam") or home_goals is None or away_goals is None:
            continue
        home_ht, away_ht = _float(row.get("HTHG")), _float(row.get("HTAG"))
        results.append(MatchResult(league, day, row["HomeTeam"].strip(), row["AwayTeam"].strip(), int(home_goals),
                                   int(away_goals), _float(row.get("HxG")), _float(row.get("AxG")),
                                   None if home_ht is None else int(home_ht),
                                   None if away_ht is None else int(away_ht), _closing(row),
                                   _count(row.get("HC")), _count(row.get("AC"))))
    return sorted(results, key=lambda r: r.day)


class FootballDataSource:
    """Descarrega os resultados da época atual (e das anteriores) de cada divisão."""

    URL = "https://football-data.co.uk/mmz4281/{season}/{code}.csv"

    def __init__(self, session: requests.Session, seasons_back: int = 1) -> None:
        """Cria a fonte.

        Args:
            session: Sessão HTTP partilhada.
            seasons_back: Épocas anteriores a incluir (dão força às equipas no início da época).
        """
        self.session = session
        self.seasons_back = seasons_back

    def load(self, code: str, today: date) -> list[MatchResult]:
        """Jogos terminados da divisão, do mais antigo para o mais recente. Nunca lança exceção.

        Args:
            code: Código da divisão.
            today: Dia de referência (define a época).
        """
        results: list[MatchResult] = []
        for back in range(self.seasons_back, -1, -1):
            url = self.URL.format(season=season_code(today, back), code=code)
            try:
                response = self.session.get(url, timeout=DEFAULT_TIMEOUT)
                response.raise_for_status()
            except requests.RequestException as exc:
                log.warning("Resultados %s indisponíveis (%s): %s", code, url, exc)
                continue
            results += parse_results(response.content.decode("utf-8-sig", errors="replace"), code)
        return results
