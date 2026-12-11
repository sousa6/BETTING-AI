"""Backtest: apostar quando a odd de uma casa bate a probabilidade da Pinnacle sem margem.

Usa as odds históricas do football-data.co.uk (abertura ≈ sexta/terça à tarde; fecho = ao apito) das ligas do
config.yaml. Para cada estratégia mostra o número de apostas, a taxa de acerto (real e esperada pela Pinnacle), o
lucro por aposta (aposta fixa, com o intervalo de 95%), o CLV contra a Pinnacle de fecho e o lucro por época.

Casas: BW = bwin (licenciada em Portugal), B365 = Bet365, WH = William Hill, Max = a melhor odd de ~40 casas.

Uso: PYTHONPATH=src .venv/bin/python scripts/backtest_sharp.py [épocas, ex.: 1920 2021 ... 2526]
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import csv  # noqa: E402
import io  # noqa: E402

from betai.config import load_settings  # noqa: E402
from betai.fair import devig_power  # noqa: E402
from betai.http import make_session  # noqa: E402

SEASONS = sys.argv[1:] or ["1920", "2021", "2122", "2223", "2324", "2425", "2526"]
URL = "https://football-data.co.uk/mmz4281/{season}/{code}.csv"


def number(value: str | None) -> float | None:
    """Odd válida ou None."""
    try:
        odds = float(value or "")
    except ValueError:
        return None
    return odds if odds > 1 else None


def load() -> list[dict]:
    """Jogos terminados das ligas do config.yaml, nas épocas pedidas."""
    settings = load_settings(Path(__file__).resolve().parents[1])
    session, games = make_session(), []
    for league in settings.leagues:
        for season in SEASONS:
            response = session.get(URL.format(season=season, code=league.code), timeout=30)
            if response.status_code != 200:
                continue
            for row in csv.DictReader(io.StringIO(response.text.lstrip("﻿"))):
                if row.get("FTHG", "").isdigit() and row.get("FTAG", "").isdigit():
                    hg, ag = int(row["FTHG"]), int(row["FTAG"])
                    row["_season"], row["_won"] = season, "1" if hg > ag else "X" if hg == ag else "2"
                    games.append(row)
    return games


def run(games: list[dict], books: list[str], low: float, high: float, edge: float, close: bool = False) -> str:
    """Uma estratégia: no máximo uma aposta por jogo, a de maior valor entre as que cumprem os filtros."""
    suffix = "C" if close else ""
    by_season: dict[str, list[float]] = defaultdict(lambda: [0, 0, 0.0, 0.0, 0.0])  # n, ganhas, lucro, clv, p
    squares = 0.0
    for game in games:
        sharp = {k: number(game.get(f"PS{suffix}{c}")) for k, c in zip("1X2", "HDA", strict=True)}
        closing = {k: number(game.get(f"PSC{c}")) for k, c in zip("1X2", "HDA", strict=True)}
        if None in sharp.values():
            continue
        fair = devig_power(sharp)  # type: ignore[arg-type]
        fair_close = devig_power(closing) if None not in closing.values() else None  # type: ignore[arg-type]
        best = None
        for key, c in zip("1X2", "HDA", strict=True):
            offers = [o for b in books if (o := number(game.get(f"{b}{suffix}{c}")))]
            if offers and low <= (odds := max(offers)) <= high and (value := fair[key] * odds - 1) >= edge:
                if best is None or value > best[0]:
                    best = (value, key, odds)
        if best:
            _, key, odds = best
            won = key == game["_won"]
            stats = by_season[game["_season"]]
            profit = odds - 1 if won else -1.0
            stats[0] += 1
            stats[1] += won
            stats[2] += profit
            stats[3] += odds * fair_close[key] - 1 if fair_close else 0.0
            stats[4] += fair[key]
            squares += profit ** 2
    n = sum(s[0] for s in by_season.values())
    if not n:
        return "sem apostas"
    won, profit = sum(s[1] for s in by_season.values()), sum(s[2] for s in by_season.values())
    clv, expected = sum(s[3] for s in by_season.values()) / n, sum(s[4] for s in by_season.values()) / n
    margin = 1.96 * math.sqrt(max(squares / n - (profit / n) ** 2, 0) / n)
    seasons = " ".join(f"{k}:{s[2] / s[0]:+.0%}" for k, s in sorted(by_season.items()) if s[0])
    return (f"n={n:5d} acerto={won / n:5.1%} (esperado {expected:5.1%}) lucro={profit / n:+6.2%} ±{margin:5.2%} "
            f"CLV={clv:+5.2%} | {seasons}")


def main() -> None:
    """Corre as estratégias principais (favoritos: odd 1,25–1,85)."""
    games = load()
    print(f"{len(games)} jogos, épocas {' '.join(SEASONS)}\n")
    strategies = [
        ("bwin, favoritos que batem a Pinnacle", ["BW"], 1.25, 1.85, 0.0, False),
        ("melhor de bwin/Bet365/William Hill, favoritos", ["BW", "B365", "WH"], 1.25, 1.85, 0.0, False),
        ("melhor de bwin/Bet365/William Hill, valor ≥ 2%", ["BW", "B365", "WH"], 1.01, 99, 0.02, False),
        ("melhor de ~40 casas, favoritos", ["Max"], 1.25, 1.85, 0.0, False),
        ("melhor de ~40 casas, favoritos, valor ≥ 2%", ["Max"], 1.25, 1.85, 0.02, False),
        ("melhor de ~40 casas ao fecho, favoritos, valor ≥ 2%", ["Max"], 1.25, 1.85, 0.02, True),
        ("favorito sempre na bwin (sem filtro)", ["BW"], 1.25, 1.85, -1.0, False),
    ]
    for label, books, low, high, edge, close in strategies:
        print(f"{label:52s} {run(games, books, low, high, edge, close)}")


if __name__ == "__main__":
    main()
