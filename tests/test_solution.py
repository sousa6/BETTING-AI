"""Testes da solução do dia (solution.py): há sempre uma aposta, o preço decide e a leitura tática só desempata."""

from datetime import UTC, date, datetime, timedelta

import pytest

from betai.bookmakers import OddsEvent
from betai.config import League
from betai.game_reader import GameBrief, GameReading
from betai.model import Probabilities
from betai.report import DayReport, ReportBuilder, plain
from betai.solution import SolutionPicker, lean_support
from betai.value import ValueBet

NOW = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
LIGA = League("Liga Portugal", "P1", None)
SERIE_A = League("Serie A", "I1", None)


def event(home: str, away: str, odds=(2.0, 3.4, 3.8), house: str = "Betclic") -> OddsEvent:
    """Jogo com odds 1X2 numa casa."""
    return OddsEvent(house, NOW + timedelta(hours=8), home, away, dict(zip("1X2", odds, strict=True)), "")


def candidate(home: str, away: str, edge: float, market: str = "1x2", selection: str = "1",
              probability: float = 0.6, league: League = LIGA, verdict: str = "") -> ValueBet:
    """Candidata medida contra a Pinnacle, com o valor pedido."""
    bet = ValueBet(league.name, league.code, event(home, away), home, away, selection, (1 + edge) / probability,
                   probability, probability, probability, edge, market=market, label=f"{market} {selection}",
                   reference_probability=probability)
    bet.verdict = verdict
    return bet


def reading(home: str, away: str, lean: str, league: League = LIGA, reference=True,
            offers: list[OddsEvent] | None = None) -> GameReading:
    """Leitura de um jogo com uma inclinação."""
    ref = Probabilities(0.5, 0.27, 0.23, 0.5, 0.5, 1.5, 1.0) if reference else None
    brief = GameBrief(league, event(home, away), home, away, ref, offers=offers or [event(home, away)])
    return GameReading(brief, {"fit": f"O {home} deve mandar no jogo."}, lean)


# ---------- acordo com a leitura ----------

@pytest.mark.parametrize(("market", "selection", "lean", "expected"), [
    ("1x2", "1", "home", 1), ("1x2", "2", "home", -1), ("1x2", "X", "draw", 1),
    ("dc", "X2", "away", 1), ("dc", "1X", "away", -1),
    ("handicap", "-1|1", "home", 1),                    # a casa por 2+ acompanha a leitura da casa
    ("totals", "U2.5", "draw", 1),                      # o empate típico tem poucos golos
    ("btts", "Y", "home", 0),                           # ambas marcam: indiferente a quem ganha
    ("corners_total", "O9.5", "home", None),            # cantos não dependem dos golos
    ("1x2", "1", "none", None),
])
def test_lean_support_reads_every_goal_market_by_its_own_settlement_rule(market, selection, lean, expected):
    assert lean_support(market, selection, lean) == expected


# ---------- escolha ----------

def test_with_value_bets_the_solution_is_the_one_with_the_largest_expected_profit():
    small, big = candidate("Porto", "Tondela", 0.10), candidate("Inter", "Lecce", 0.05, league=SERIE_A)
    small.stake, big.stake = 0.005, 0.03
    solution = SolutionPicker(0.005, 0.01, 3).pick([small, big], [], [reading("Inter", "Lecce", "home", SERIE_A)])
    assert solution.bet is big and solution.source == "valor" and solution.plan is None
    assert solution.stake == 0.03 and solution.support == 1


def test_without_value_the_closest_to_the_fair_price_wins_even_against_the_lean():
    near = candidate("Porto", "Tondela", -0.01, selection="2")
    far = candidate("Inter", "Lecce", -0.05, league=SERIE_A)
    readings = [reading("Porto", "Tondela", "home"), reading("Inter", "Lecce", "home", SERIE_A)]
    solution = SolutionPicker(0.005, 0.01, 3).pick([], [far, near], readings)
    # −1% − 1% (contraria a leitura) ainda é melhor do que −5% + 1%
    assert solution.bet is near and solution.source == "preco" and solution.support == -1
    assert solution.bet.solution and solution.bet.stake == 0.005 and solution.plan.mode == "solucao"


def test_the_lean_breaks_a_near_tie_between_two_prices():
    against = candidate("Lazio", "Roma", -0.020, selection="1", league=SERIE_A)
    along = candidate("Braga", "Gil Vicente", -0.025, market="dc", selection="X2")
    readings = [reading("Lazio", "Roma", "away", SERIE_A), reading("Braga", "Gil Vicente", "away")]
    solution = SolutionPicker(0.005, 0.01, 3).pick([], [against, along], readings)
    assert solution.bet is along and solution.support == 1


def test_a_candidate_the_news_advise_against_gives_way_to_the_next():
    first, second = candidate("Porto", "Tondela", -0.01), candidate("Inter", "Lecce", -0.03, league=SERIE_A)
    seen = []

    def review(bet):
        seen.append(bet.home)
        bet.verdict = "avoid" if bet is first else "confirm"
        return bet

    solution = SolutionPicker(0.005, 0.0, 3, review=review).pick([], [first, second], [])
    assert solution.bet is second and seen == ["Porto", "Inter"]


def test_without_any_pinnacle_price_the_lean_picks_the_result_at_the_best_house_odds():
    offers = [event("Vianense", "Mafra", (2.60, 2.8, 2.2), "Betclic"), event("Vianense", "Mafra", (2.4, 2.9, 2.3),
                                                                              "Betano")]
    other = reading("Celta", "Getafe", "none", League("Taça do Rei", "ES-TACA", None), reference=False)
    cup = League("Taça de Portugal", "PT-TACA", None)
    solution = SolutionPicker(0.005, 0.01, 3).pick([], [], [other, reading("Vianense", "Mafra", "home", cup, False,
                                                                           offers)])
    assert solution.source == "leitura" and not solution.measured
    assert (solution.bet.selection, solution.bet.odds, solution.bet.event.bookmaker) == ("1", 2.60, "Betclic")


def test_no_games_means_no_solution():
    assert SolutionPicker(0.005, 0.01, 3).pick([], [], []) is None


# ---------- relatório ----------

def test_report_shows_the_solution_with_the_honest_price_and_the_tactical_reading():
    bet = candidate("Porto", "Tondela", -0.02)
    solution = SolutionPicker(0.005, 0.01, 3).pick([], [bet], [reading("Porto", "Tondela", "home")])
    report = DayReport(date(2026, 12, 18), [], 12, 0, solution=solution, issued=date(2026, 12, 18))
    text = plain("\n".join(ReportBuilder(bankroll=100).build(report)))
    assert "Ordem do dia: só a solução do dia · 0,50% da banca (0,50 €)" in text
    assert "🎯 Solução do dia: 1x2 1" in text and "a casa cobra 2,0% a mais do que o preço justo" in text
    assert "favorece o Porto; a aposta vai no mesmo sentido." in text and "🧩 Encaixe: O Porto deve mandar" in text
    assert "não apostar" not in text.lower().split("alta probabilidade")[0]
