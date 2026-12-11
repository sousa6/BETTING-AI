"""Teste com jogos passados: o rendimento contra um tipo de formação (só com jogos anteriores) prevê o jogo seguinte?

Correr na raiz do projeto: .venv/bin/python scripts/backtest_formations.py


Para cada jogo, e cada equipa, calcula com os jogos ANTERIORES: a formação habitual do adversário e o rendimento da
equipa contra esse tipo (pontos/jogo acima do esperado). Se for "notável", regista o valor previsto e o desvio real
nesse jogo (pontos − pontos esperados). Mede a correlação e o desvio real médio dos grupos acima/abaixo.

Resultado em 11/12/2026 (6 ligas, época atual e anterior, 1248 casos): correlação 0,02; assinaladas acima +0,027
pts, abaixo −0,009 (erro ±0,034). Sem valor para prever: as formações só aparecem no relatório como informação.
Usa o LLM (LLM_API_KEY do .env) para traduzir os nomes da ESPN que forem ambíguos; não grava nada.
"""
import json
import statistics
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from betai.config import load_settings
from betai.formations import FormationAnalyzer, FormationStore, shape
from betai.http import make_session
from betai.llm import LLMClient
from betai.model import PoissonModel
from betai.names import TeamMatcher
from betai.results import FootballDataSource

root = Path(".")
settings = load_settings(root)
state = json.loads(Path("state/state.json").read_text())
store = FormationStore(Path("state/formations.json"))
LLM = LLMClient(settings.llm_api_key, settings.llm_model, settings.llm_base_url, reasoning_effort="low")
source = FootballDataSource(make_session(), settings.model.seasons_back)
today = date.today()
pairs = []
for league in settings.leagues:
    results = source.load(league.code, today)
    fitted = PoissonModel().fit(results, today)
    games = store.games(league.espn_league)
    espn_names = sorted({n for g in games for n in (g.home, g.away)})
    names = TeamMatcher(state["team_names"], LLM).resolve(league.code, espn_names, fitted.teams)
    full = FormationAnalyzer(games, names, fitted)
    known = full.games
    print(league.code, len(games), "jogos,", len(names), "nomes,", len(known), "utilizáveis")
    for i, g in enumerate(known):
        if i < 100:
            continue
        before = FormationAnalyzer(known[:i], names, fitted)
        home, away = names[g.home], names[g.away]
        p = fitted.predict(home, away)
        for team, opp, at_home in ((home, away, True), (away, home, False)):
            opp_usual = before.usual(opp)
            if not opp_usual:
                continue
            rec = before.record(team, shape(opp_usual))
            if not rec or not rec.notable(6, 0.3):
                continue
            gf, ga = (g.home_goals, g.away_goals) if at_home else (g.away_goals, g.home_goals)
            win, loss = (p.home, p.away) if at_home else (p.away, p.home)
            actual = (3 if gf > ga else 1 if gf == ga else 0) - (3 * win + 1 - win - loss)
            pairs.append((rec.vs_expected_per_game, actual))
pred, real = [a for a, _ in pairs], [b for _, b in pairs]
print(len(pairs), "casos notáveis")
print("correlação:", round(statistics.correlation(pred, real), 3))
up = [b for a, b in pairs if a > 0]
down = [b for a, b in pairs if a < 0]
print(f"assinaladas acima: {len(up)} casos, desvio real médio {statistics.mean(up):+.3f} pts")
print(f"assinaladas abaixo: {len(down)} casos, desvio real médio {statistics.mean(down):+.3f} pts")
se = statistics.pstdev(real) / len(real) ** 0.5
print(f"erro padrão de uma média com todos os casos: ±{se:.3f}")
