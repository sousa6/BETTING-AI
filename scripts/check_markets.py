"""Verificação dos mercados novos com os jogos desta época (correr na raiz: .venv/bin/python scripts/check_markets.py).

Para cada jogo, o modelo é ajustado só com os jogos anteriores (de 7 em 7 dias). Mede:
- mais/menos de 2,5 golos: perda logarítmica do modelo, do mercado (odds médias de fecho, sem margem) e da mistura
  50/50 usada nas apostas (menor = melhor);
- intervalo e handicap -1: probabilidade média prevista vs frequência real.
"""

import csv
import io
import math
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from betai.config import load_settings  # noqa: E402
from betai.http import make_session  # noqa: E402
from betai.markets import probability  # noqa: E402
from betai.model import PoissonModel  # noqa: E402
from betai.results import FootballDataSource, season_code  # noqa: E402

settings = load_settings(Path("."))
session = make_session()
source = FootballDataSource(session, 1)
today = date.today()
loss = {"modelo": [], "mercado": [], "mistura": []}
ht = {"1": [0.0, 0], "X": [0.0, 0], "2": [0.0, 0]}
hcp = [0.0, 0]
for league in settings.leagues:
    results = source.load(league.code, today)
    text = session.get(f"https://football-data.co.uk/mmz4281/{season_code(today)}/{league.code}.csv", timeout=30).text
    market = {}
    for row in csv.DictReader(io.StringIO(text.lstrip("﻿"))):
        try:
            over, under = float(row["Avg>2.5"]), float(row["Avg<2.5"])
        except (KeyError, ValueError):
            continue
        market[(row["HomeTeam"], row["AwayTeam"])] = (1 / over) / (1 / over + 1 / under)
    current = [r for r in results if season_code(r.day) == season_code(today)]
    if not current:
        continue
    start, fitted, fitted_on = current[0].day + timedelta(days=28), None, None
    for r in current:
        if r.day < start:
            continue
        if fitted_on is None or (r.day - fitted_on).days >= 7:
            fitted, fitted_on = PoissonModel().fit([g for g in results if g.day < r.day], r.day), r.day
        if not (fitted.knows(r.home) and fitted.knows(r.away)):
            continue
        p = fitted.predict(r.home, r.away)
        went_over = r.home_goals + r.away_goals > 2.5
        model_p = probability("totals", "O2.5", p.full_time)
        if (r.home, r.away) in market:
            for name, q in (("modelo", model_p), ("mercado", market[(r.home, r.away)]),
                            ("mistura", 0.5 * model_p + 0.5 * market[(r.home, r.away)])):
                q = min(max(q, 1e-6), 1 - 1e-6)
                loss[name].append(-math.log(q if went_over else 1 - q))
        if r.home_ht is not None:
            for key in "1X2":
                ht[key][0] += probability("ht", key, p.half_time)
                ht[key][1] += {"1": r.home_ht > r.away_ht, "X": r.home_ht == r.away_ht,
                               "2": r.home_ht < r.away_ht}[key]
        hcp[0] += probability("handicap", "-1|1", p.full_time)
        hcp[1] += r.home_goals - r.away_goals >= 2
n = len(loss["modelo"])
print(f"Mais/menos de 2,5 ({n} jogos), perda logarítmica:",
      " · ".join(f"{k} {sum(v) / len(v):.4f}" for k, v in loss.items()))
total = ht["1"][1] + ht["X"][1] + ht["2"][1]
print("Intervalo, previsto vs real:", " · ".join(f"{k} {100 * s / total:.1f}% vs {100 * c / total:.1f}%"
                                                for k, (s, c) in ht.items()))
print(f"Casa vence por 2+ (handicap -1): previsto {100 * hcp[0] / total:.1f}% vs real {100 * hcp[1] / total:.1f}%")
