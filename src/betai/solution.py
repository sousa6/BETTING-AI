"""Solução do dia: uma aposta concreta todos os dias, com a leitura tática do jogo.

Ordem de escolha:
1. "valor": há apostas com stake na lista → a de maior lucro esperado (stake × valor) é a solução; não muda a lista.
2. "preco": sem elas, a seleção mais perto do preço justo da Pinnacle entre todos os jogos e mercados (a lista
   "alta probabilidade" e ValueFinder.closest), com hipótese mínima. O valor pode ser ≤ 0: o relatório diz quanto a
   casa cobra a mais, e a stake é pequena (solution_stake).
3. "leitura": sem nenhum preço da Pinnacle, o resultado para que a leitura tática inclina, com a melhor odd das
   casas (a hipótese é a média das casas sem margem, por isso o valor não se mede).

A inclinação da leitura (game_reader.GameReading.lean) só desempata no passo 2: soma lean_bonus ao valor quando a
seleção ganha mais vezes nos resultados para que a leitura inclina, e tira-o quando ganha menos (lean_support). Nos
testes com jogos passados a leitura não acrescentou ao preço da Pinnacle, por isso não pode pesar mais do que isso.
As candidatas do passo 2 passam pela análise das notícias (até `reviews`): uma desaconselhada dá a vez à seguinte.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .bookmakers import SELECTIONS
from .game_reader import GameReading
from .markets import is_corner, wins
from .strategy import Bet, Plan, leg_from_bet, summarise
from .value import ValueBet

# Resultados típicos de cada inclinação (golos casa, golos fora), para ver se uma seleção de qualquer mercado de golos
# acompanha a leitura.
LEAN_SCORES: dict[str, tuple[tuple[int, int], ...]] = {
    "home": ((1, 0), (2, 0), (2, 1), (3, 1)),
    "draw": ((0, 0), (1, 1), (2, 2)),
    "away": ((0, 1), (0, 2), (1, 2), (1, 3)),
}
LEAN_SELECTION = {"home": "1", "draw": "X", "away": "2"}
LEAN_MARGIN = 0.1  # diferença mínima (fração dos resultados típicos) para concordar ou contrariar


def lean_support(market: str, selection: str, lean: str) -> int | None:
    """Se a seleção acompanha a inclinação da leitura: 1 concorda, -1 contraria, 0 indiferente, None sem leitura.

    Compara a fração dos resultados típicos da inclinação em que a seleção ganha com a fração em todos os resultados
    típicos; diferenças até LEAN_MARGIN são indiferentes (ex.: ambas marcam). Os mercados de cantos não dependem dos
    golos: None.
    """
    if lean not in LEAN_SCORES or is_corner(market):
        return None
    every = [score for scores in LEAN_SCORES.values() for score in scores]
    try:
        inside = sum(wins(market, selection, *s) for s in LEAN_SCORES[lean]) / len(LEAN_SCORES[lean])
        overall = sum(wins(market, selection, *s) for s in every) / len(every)
    except ValueError:
        return None
    return 1 if inside > overall + LEAN_MARGIN else -1 if inside < overall - LEAN_MARGIN else 0


@dataclass
class DaySolution:
    """A solução do dia.

    Attributes:
        bet: A aposta (da lista, da lista "alta probabilidade" ou a mais perto do preço justo).
        stake: Stake (fração da banca).
        source: "valor", "preco" ou "leitura" (ver o topo do módulo).
        reading: Leitura tática do jogo (None se o jogo não a teve).
        support: Acordo com a inclinação da leitura (ver lean_support).
        plan: Plano de uma aposta só, para registar e liquidar (None na "valor": já está no plano do dia).
    """

    bet: ValueBet
    stake: float
    source: str
    reading: GameReading | None = None
    support: int | None = None
    plan: Plan | None = None

    @property
    def measured(self) -> bool:
        """Se o valor foi medido contra a Pinnacle."""
        return self.bet.reference_probability is not None


class SolutionPicker:
    """Escolhe a solução do dia (ver o topo do módulo)."""

    def __init__(self, stake: float, lean_bonus: float, reviews: int,
                 review: Callable[[ValueBet], ValueBet] | None = None, min_odds: float = 1.3,
                 bankroll: float | None = None) -> None:
        """Cria o escolhedor.

        Args:
            stake: Stake da solução sem apostas de valor (fração da banca).
            lean_bonus: Desempate pela leitura tática (somado ao valor; ver lean_support).
            reviews: Máximo de candidatas analisadas com as notícias.
            review: Análise das notícias de uma aposta (preenche verdict); None = sem análise.
            min_odds: Odd mínima no passo "leitura".
            bankroll: Banca em euros (para o plano).
        """
        self.stake = stake
        self.lean_bonus = lean_bonus
        self.reviews = max(1, reviews)
        self.review = review
        self.min_odds = min_odds
        self.bankroll = bankroll

    def pick(self, bets: list[ValueBet], pool: list[ValueBet], readings: list[GameReading]) -> DaySolution | None:
        """A solução do dia; None só sem nenhum jogo com odds.

        Args:
            bets: Apostas da lista (com as stakes finais).
            pool: Candidatas sem valor mínimo: lista "alta probabilidade" e as mais perto do preço justo.
            readings: Leituras dos jogos analisados.
        """
        by_game = {r.brief.key: r for r in readings if r.sections}
        staked = [b for b in bets if b.stake > 0 and not b.high]
        if staked:
            best = max(staked, key=lambda b: (b.stake * b.edge, b.edge))
            return self._solution(best, best.stake, "valor", by_game, plan=False)
        taken = {(b.league_code, b.home, b.away) for b in bets}
        ranked = sorted((b for b in pool if (b.league_code, b.home, b.away) not in taken),
                        key=lambda b: self.score(b, by_game), reverse=True)
        for bet in ranked[: self.reviews]:
            if not bet.verdict and self.review:
                self.review(bet)
            if bet.verdict != "avoid":
                return self._solution(bet, self.stake, "preco", by_game)
        if fallback := self.from_readings(readings):
            return self._solution(fallback, self.stake, "leitura", by_game)
        return None

    def score(self, bet: ValueBet, readings: dict[tuple[str, str, str], GameReading]) -> tuple[float, float]:
        """Ordem das candidatas: valor + desempate da leitura, depois a hipótese."""
        reading = readings.get((bet.league_code, bet.home, bet.away))
        support = lean_support(bet.market, bet.selection, reading.lean) if reading else None
        return bet.edge + self.lean_bonus * (support or 0), bet.probability

    def from_readings(self, readings: list[GameReading]) -> ValueBet | None:
        """Sem preço da Pinnacle: o resultado para que a leitura inclina, à melhor odd (a mais provável, se nenhuma
        leitura inclinar). A hipótese é a média das casas sem margem: o valor fica por medir."""
        options = []
        for reading in readings:
            brief, chances, best = reading.brief, reading.brief.chances, reading.brief.best_odds
            if not chances or not best:
                continue
            for key in SELECTIONS:
                price, house = best[key]
                if price < self.min_odds:
                    continue
                leaning = reading.sections and LEAN_SELECTION.get(reading.lean) == key
                options.append((leaning, chances[key], reading, key, price, house))
        if not options:
            return None
        leaning, chance, reading, key, price, house = max(options, key=lambda o: (o[0], o[1]))
        brief = reading.brief
        event = next(o for o in brief.offers if o.bookmaker == house)
        return ValueBet(brief.league.name, brief.league.code, event, brief.home, brief.away, key, price, chance,
                        chance, chance, chance * price - 1, context=dict(brief.context), solution=True)

    def _solution(self, bet: ValueBet, stake: float, source: str,
                  readings: dict[tuple[str, str, str], GameReading], plan: bool = True) -> DaySolution:
        """Monta a solução e, fora da "valor", o plano de uma aposta para registar e liquidar."""
        reading = readings.get((bet.league_code, bet.home, bet.away))
        support = lean_support(bet.market, bet.selection, reading.lean) if reading else None
        if source != "valor":  # sai da lista "alta probabilidade", se vinha dela: passa a ter stake
            bet.solution, bet.high, bet.stake = True, False, stake
        single = None
        if plan:
            leg = leg_from_bet(bet, self.bankroll)
            single = summarise([Bet((leg,), leg.bookmaker, leg.price, stake=stake)], "solucao", self.bankroll)
        return DaySolution(bet, stake, source, reading, support, single)
