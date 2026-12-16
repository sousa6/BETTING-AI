"""Calibração dos mercados calculados a partir da Pinnacle (golos de cada equipa, 1.ª parte, combinados…).

Para cada jogo do football-data com odds de fecho de referência (1X2 e 2,5 golos), calcula a probabilidade de cada
seleção como no relatório (sharp.ImpliedGoals) e compara a média com a frequência real. "Razão" abaixo de 1: a seleção
sai menos vezes do que prevemos, e o valor mínimo exigido (derived_min_edge, combo_min_edge) tem de cobrir a diferença.

Uso: PYTHONPATH=src .venv/bin/python scripts/backtest_markets.py [jogos da amostra, por omissão 6000]
"""

from __future__ import annotations

import math
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from betai.http import make_session  # noqa: E402
from betai.markets import settle  # noqa: E402
from betai.results import MatchResult, parse_results  # noqa: E402
from betai.sharp import ImpliedGoals, SharpLine  # noqa: E402

SEASONS = ("1920", "2021", "2122", "2223", "2324", "2425", "2526")
LEAGUES = ("P1", "E0", "SP1", "I1", "D1", "F1")
URL = "https://football-data.co.uk/mmz4281/{season}/{code}.csv"
IMPLIED = ImpliedGoals(ImpliedGoals.RHO, (0.445, 0.445))
KEYS = [("btts", "Y"), ("btts", "N"), *(("dc", k) for k in ("1X", "12", "X2")),
        *((m, f"{s}{n}") for m in ("home_totals", "away_totals", "ht_totals") for n in (0.5, 1.5, 2.5) for s in "OU"),
        *(("result_totals", f"{r}&{s}{n}") for r in "1X2" for n in (1.5, 2.5, 3.5) for s in "OU"),
        *(("btts_totals", f"{b}&{s}{n}") for b in "YN" for n in (2.5, 3.5) for s in "OU")]


def evaluate(game: MatchResult) -> list[tuple[str, str, float, bool]]:
    """(mercado, seleção, probabilidade prevista, se ganhou) de cada seleção do jogo."""
    line = SharpLine(datetime.now(UTC), game.home, game.away, game.closing["1x2"],
                     {2.5: {side[0]: p for side, p in game.closing["totals"].items()}})
    fair = IMPLIED.probabilities(line)
    half = None if game.home_ht is None or game.away_ht is None else (game.home_ht, game.away_ht)
    rows = []
    for market, key in KEYS:
        won = settle(market, key, (game.home_goals, game.away_goals), half)
        probability = fair.probability(market, key)
        if won is not None and probability is not None:
            rows.append((market, key, probability, won))
    return rows


def main() -> None:
    """Descarrega os jogos, avalia uma amostra em paralelo e mostra a tabela (só hipóteses ≥ 20%, as apostáveis)."""
    session, games = make_session(), []
    for season in SEASONS:
        for code in LEAGUES:
            response = session.get(URL.format(season=season, code=code), timeout=40)
            if response.ok:
                parsed = parse_results(response.content.decode("utf-8-sig", errors="replace"), code)
                games += [g for g in parsed if len(g.closing) == 2]
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    sample = random.Random(1).sample(games, min(size, len(games)))
    totals: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0, 0, 0.0])
    with ProcessPoolExecutor() as pool:
        for rows in pool.map(evaluate, sample, chunksize=50):
            for market, key, probability, won in rows:
                if probability >= 0.2:
                    cell = totals[(market, key)]
                    cell[0] += 1
                    cell[1] += probability
                    cell[2] += won
                    cell[3] += probability * (1 - probability)
    print(f"{len(sample)} jogos (de {len(games)})")
    for (market, key), (n, expected, won, variance) in sorted(totals.items()):
        if n >= 250:
            print(f"{market:14} {key:8} n={n:5} previsto {100 * expected / n:5.1f}%  real {100 * won / n:5.1f}%  "
                  f"razão {won / expected:.3f}  z {(won - expected) / math.sqrt(variance):+.1f}")


if __name__ == "__main__":
    main()
