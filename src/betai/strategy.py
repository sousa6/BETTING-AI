"""Estratégia do dia: as apostas do relatório vistas como um todo (simples ou múltiplas) e a hipótese de lucro do dia.

O plano tem sempre as mesmas apostas e stakes da lista do relatório (as de valor com a stake de Kelly, os
complementos com a stake de complemento): a secção nunca contradiz a lista. Sobre essa base, o planeador só pode:

1. reduzir a metade a stake de algumas apostas de VALOR (nunca aumentar, nunca tirar uma aposta), quando isso sobe a
   probabilidade de terminar o dia com lucro e mantém pelo menos ev_share do valor esperado das apostas de valor
   (no backtest, 2019/20–2023/24 e verificado em 2024/25–2025/26: +4 a +7 pontos de dias com lucro por 7–11% do
   lucro esperado);
2. juntar uma múltipla de apostas de valor (todas as pernas com valor ≥ 0, a mesma casa), só quando sobe a
   probabilidade de lucro do dia. Desligado por omissão (max_legs = 1): numa múltipla as margens das casas
   multiplicam-se, e no backtest a dupla "segura" vale cerca de −7% do apostado e a tripla −12% contra o fecho.

Sem apostas com stake no relatório, o plano é "não apostar", com a aposta "de diversão" opcional (a menos má das
prováveis, stake pequena) para quem quer mesmo apostar. A "múltipla mais provável" (safest_multiple) é mostrada
sempre como comparação honesta: ganha poucas vezes e tem valor esperado negativo.

Jogos diferentes são independentes; uma perna por jogo. A distribuição do lucro do dia é exata (convolução das
simples; enumeração dos 2^n resultados das pernas quando há múltiplas). Puro Python, sem dependências do projeto
(leg_from_bet lê uma ValueBet sem a importar).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations, product
from typing import Any

EPS = 1e-9
STAKE_LEVELS = (1.0, 0.5)  # stake de cada aposta de valor: a da lista ou metade dela
VALUE_KINDS = ("value", "boost")
MAX_ENUMERATED_LEGS = 20  # enumeração exata dos resultados das pernas (planos com múltiplas)


@dataclass(frozen=True, eq=False)
class Leg:
    """Uma seleção (perna) candidata, tal como aparece no relatório.

    Attributes:
        key: Identificador único ("P1|Porto|Tondela|1x2|1").
        game: Identificador do jogo: pernas do mesmo jogo nunca entram juntas no plano.
        label: Seleção por extenso ("Vitória FC Porto").
        match: Jogo por extenso ("FC Porto – CD Tondela").
        probability: Probabilidade da seleção (Pinnacle sem margem ou, sem ela, a estimativa).
        odds: Odd em cada casa ({"Betano": 1,62, "Betclic": 1,58}); uma múltipla usa as odds de uma só casa.
        bookmaker: Casa onde o relatório manda apostar (a odd da aposta é odds[bookmaker]).
        kind: Origem: "value", "boost", "filler" (complemento), "high" (lista "alta probabilidade") ou "solution"
            (solução do dia sem valor mínimo, ver solution.py).
        stake: Stake da lista do relatório (fração da banca); 0 = sem stake.
        single_only: True se só pode ser apostada em simples (ex.: boosts).
        max_stake: Aposta máxima permitida pela casa, em fração da banca (None = sem limite).
        reference: False se a probabilidade não vem da Pinnacle (estimativa do modelo).
        pick: Identificação da aposta no histórico (liga, equipas, mercado, seleção, início), para liquidar o plano.
    """

    key: str
    game: str
    label: str
    match: str
    probability: float
    odds: dict[str, float]
    bookmaker: str
    kind: str = "value"
    stake: float = 0.0
    single_only: bool = False
    max_stake: float | None = None
    reference: bool = True
    pick: dict = field(default_factory=dict)

    @property
    def price(self) -> float:
        """Odd na casa do relatório."""
        return self.odds[self.bookmaker]

    @property
    def edge(self) -> float:
        """Valor esperado por unidade apostada, à odd do relatório (0,05 = +5%)."""
        return self.probability * self.price - 1

    @property
    def value(self) -> bool:
        """Se é uma aposta de valor (com o valor mínimo contra a referência)."""
        return self.kind in VALUE_KINDS


@dataclass(frozen=True, eq=False)
class Bet:
    """Uma aposta do plano: simples (1 perna) ou múltipla (2+ pernas, todas na mesma casa).

    Attributes:
        legs: Pernas (jogos diferentes).
        bookmaker: Casa onde se aposta.
        odds: Odd total (produto das odds das pernas nessa casa).
        stake: Fração da banca.
        listed: Stake da lista do relatório (0 numa aposta que não está na lista, ex. uma múltipla).
    """

    legs: tuple[Leg, ...]
    bookmaker: str
    odds: float
    stake: float = 0.0
    listed: float = 0.0

    @property
    def probability(self) -> float:
        """Probabilidade de a aposta ganhar (todas as pernas)."""
        return math.prod(leg.probability for leg in self.legs)

    @property
    def edge(self) -> float:
        """Valor esperado por unidade apostada."""
        return self.probability * self.odds - 1

    @property
    def kind(self) -> str:
        """ "simples", "dupla", "tripla" ou "múltipla"."""
        return {1: "simples", 2: "dupla", 3: "tripla"}.get(len(self.legs), "múltipla")

    @property
    def value(self) -> bool:
        """Se todas as pernas são apostas de valor."""
        return all(leg.value for leg in self.legs)

    def with_stake(self, stake: float) -> Bet:
        """Cópia com outra stake."""
        return Bet(self.legs, self.bookmaker, self.odds, stake, self.listed)


@dataclass(frozen=True)
class StrategyRules:
    """Regras do plano do dia (frações da banca).

    Attributes:
        max_stake: Máximo por aposta (teto de uma múltipla).
        max_daily_exposure: Máximo do dia, já sem o que foi apostado noutro relatório do mesmo dia.
        kelly_fraction: Fração de Kelly para a stake de uma múltipla.
        min_stake: Stake mínima de uma aposta reduzida ou de uma múltipla.
        stake_step: Arredondamento (para baixo) das stakes calculadas aqui.
        min_combo_edge: Valor mínimo de uma múltipla (todas as pernas com valor ≥ 0).
        max_legs: Pernas por aposta (1 = só simples).
        max_combo_odds: Odd máxima de uma múltipla.
        max_combo_legs: Pernas de valor consideradas para múltiplas (as de maior valor).
        max_reallocate: Apostas de valor cuja stake pode ser reduzida (as de maior stake).
        ev_share: Fração do valor esperado das apostas de valor (com as stakes da lista) que o plano tem de manter.
        fun_stake: Stake da aposta "de diversão" nos dias sem apostas (0 = não sugerir nenhuma).
        fun_min_probability: Probabilidade mínima da aposta de diversão.
    """

    max_stake: float = 0.03
    max_daily_exposure: float = 0.10
    kelly_fraction: float = 0.25
    min_stake: float = 0.005
    stake_step: float = 0.001
    min_combo_edge: float = 0.04
    max_legs: int = 1
    max_combo_odds: float = 10.0
    max_combo_legs: int = 6
    max_reallocate: int = 6
    ev_share: float = 0.25
    fun_stake: float = 0.005
    fun_min_probability: float = 0.5


@dataclass
class Plan:
    """O plano do dia e a distribuição exata do lucro.

    Attributes:
        bets: Apostas (com stake); vazio = não apostar.
        mode: "lista" (as apostas do relatório), "diversao" (a aposta opcional) ou "nenhum".
        p_profit: Probabilidade de terminar o dia com lucro (> 0).
        expected_profit: Lucro esperado (fração da banca).
        staked: Total apostado (fração da banca).
        worst: Pior resultado (fração da banca) e a sua probabilidade em p_worst.
        best: Melhor resultado e a sua probabilidade em p_best.
        distribution: [(lucro, probabilidade)] por lucro crescente.
        bankroll: Banca em euros (para mostrar euros).
        listed_profit: Lucro esperado com as stakes da lista (para mostrar o custo de reduzir stakes).
        alternative: Num dia sem apostas, a aposta "de diversão" opcional; None se não houver.
    """

    bets: list[Bet]
    mode: str
    p_profit: float = 0.0
    expected_profit: float = 0.0
    staked: float = 0.0
    worst: float = 0.0
    p_worst: float = 1.0
    best: float = 0.0
    p_best: float = 1.0
    distribution: list[tuple[float, float]] = field(default_factory=list)
    bankroll: float | None = None
    listed_profit: float = 0.0
    alternative: Plan | None = None

    @property
    def roi(self) -> float:
        """Valor esperado por unidade apostada (0 sem apostas)."""
        return self.expected_profit / self.staked if self.staked else 0.0

    @property
    def reduced(self) -> list[Bet]:
        """Apostas da lista com a stake reduzida pelo plano."""
        return [b for b in self.bets if b.listed > 0 and b.stake < b.listed - EPS]

    @property
    def fillers(self) -> list[Bet]:
        """Apostas de complemento do plano."""
        return [b for b in self.bets if any(leg.kind == "filler" for leg in b.legs)]


def kelly(probability: float, odds: float) -> float:
    """Fração de Kelly completa (0 sem valor)."""
    return max(0.0, (probability * odds - 1) / (odds - 1)) if odds > 1 else 0.0


def _unique_legs(bets: list[Bet]) -> list[Leg]:
    """Pernas distintas das apostas (a mesma perna pode estar numa simples e numa múltipla)."""
    legs: list[Leg] = []
    for bet in bets:
        for leg in bet.legs:
            if all(leg is not other for other in legs):
                legs.append(leg)
    return legs


def _convolve(bets: list[Bet]) -> dict[float, float]:
    """Distribuição do lucro de simples independentes (pernas distintas), por convolução."""
    out = {0.0: 1.0}
    for bet in bets:
        win, lose = bet.stake * (bet.odds - 1), -bet.stake
        step: dict[float, float] = {}
        for profit, prob in out.items():
            for delta, p in ((win, bet.probability), (lose, 1 - bet.probability)):
                key = round(profit + delta, 9)
                step[key] = step.get(key, 0.0) + prob * p
        out = step
    return out


def _enumerate(bets: list[Bet]) -> dict[float, float]:
    """Distribuição do lucro com múltiplas: enumera os 2^n resultados das pernas distintas."""
    legs = _unique_legs(bets)
    if len(legs) > MAX_ENUMERATED_LEGS:
        raise ValueError(f"demasiadas pernas para enumerar ({len(legs)})")
    index = {id(leg): i for i, leg in enumerate(legs)}
    masks = [sum(1 << index[id(leg)] for leg in bet.legs) for bet in bets]
    out: dict[float, float] = {}
    for outcome in range(1 << len(legs)):
        prob = 1.0
        for i, leg in enumerate(legs):
            prob *= leg.probability if outcome >> i & 1 else 1 - leg.probability
        profit = sum(b.stake * (b.odds if outcome & m == m else 0.0) - b.stake
                     for b, m in zip(bets, masks, strict=True))
        key = round(profit, 9)
        out[key] = out.get(key, 0.0) + prob
    return out


def distribution(bets: list[Bet]) -> list[tuple[float, float]]:
    """Distribuição exata do lucro do dia: [(lucro, probabilidade)] por lucro crescente (jogos independentes)."""
    if not bets:
        return [(0.0, 1.0)]
    singles = all(len(b.legs) == 1 for b in bets) and len(_unique_legs(bets)) == len(bets)
    return sorted((_convolve if singles else _enumerate)(bets).items())


def summarise(bets: list[Bet], mode: str, bankroll: float | None = None) -> Plan:
    """Plano com as estatísticas exatas (probabilidade de lucro, valor esperado, pior e melhor caso)."""
    if not bets:
        return Plan([], mode, bankroll=bankroll, distribution=[(0.0, 1.0)])
    dist = distribution(bets)
    expected = sum(b.stake * b.edge for b in bets)
    return Plan(bets, mode, p_profit=sum(p for v, p in dist if v > EPS), expected_profit=expected,
                staked=sum(b.stake for b in bets), worst=dist[0][0], p_worst=dist[0][1], best=dist[-1][0],
                p_best=dist[-1][1], distribution=dist, bankroll=bankroll,
                listed_profit=sum(b.listed * b.edge for b in bets))


@dataclass(frozen=True)
class _Option:
    """Um plano possível durante a procura."""

    p_profit: float
    value_ev: float
    ev: float
    reduced: int
    bets: tuple[Bet, ...]


class DayPlanner:
    """Constrói o plano do dia a partir das pernas do relatório (ver o topo do módulo)."""

    def __init__(self, rules: StrategyRules | None = None) -> None:
        """Cria o planeador com as regras (por omissão, as escolhidas no backtest)."""
        self.rules = rules or StrategyRules()

    @staticmethod
    def _usable(leg: Leg) -> bool:
        """Perna com probabilidade e odd válidas."""
        return 0 < leg.probability < 1 and leg.bookmaker in leg.odds and leg.price > 1

    def _option(self, bets: list[Bet], reduced: int) -> _Option:
        """Avalia um conjunto de apostas com stakes."""
        dist = distribution(bets)
        value_ev = sum(b.stake * b.edge for b in bets if b.value)
        return _Option(sum(p for v, p in dist if v > EPS), value_ev, sum(b.stake * b.edge for b in bets), reduced,
                       tuple(bets))

    def listed_bets(self, legs: list[Leg]) -> list[Bet]:
        """As simples da lista do relatório, com a stake da lista (limitada pela aposta máxima da casa)."""
        bets = []
        for leg in legs:
            stake = min(leg.stake, leg.max_stake) if leg.max_stake is not None else leg.stake
            bets.append(Bet((leg,), leg.bookmaker, leg.price, stake, listed=leg.stake))
        return bets

    def reallocations(self, base: list[Bet]) -> list[_Option]:
        """As stakes possíveis: cada aposta de valor (das max_reallocate de maior stake) com a stake ou metade."""
        r = self.rules
        variable = sorted((i for i, b in enumerate(base) if b.value), key=lambda i: base[i].stake,
                          reverse=True)[: r.max_reallocate]
        options = []
        for levels in product(STAKE_LEVELS, repeat=len(variable)):
            bets = list(base)
            for i, level in zip(variable, levels, strict=True):
                if level < 1:
                    stake = math.floor(base[i].stake * level / r.stake_step + EPS) * r.stake_step
                    if stake < r.min_stake - EPS:
                        break
                    bets[i] = base[i].with_stake(stake)
            else:
                options.append(self._option(bets, sum(level < 1 for level in levels)))
        return options

    def multiples(self, base: list[Bet]) -> list[Bet]:
        """Múltiplas possíveis das apostas de valor da lista (mesma casa, jogos diferentes, com valor)."""
        r = self.rules
        if r.max_legs < 2:
            return []
        legs = sorted((b.legs[0] for b in base if b.value and not b.legs[0].single_only and b.legs[0].edge >= 0),
                      key=lambda g: g.edge, reverse=True)[: r.max_combo_legs]
        room = r.max_daily_exposure - sum(b.stake for b in base)
        out = []
        for size in range(2, r.max_legs + 1):
            for combo in combinations(legs, size):
                if len({leg.game for leg in combo}) < size:
                    continue
                books = set.intersection(*(set(leg.odds) for leg in combo))
                if not books:
                    continue
                book = max(books, key=lambda b: math.prod(leg.odds[b] for leg in combo))
                bet = Bet(combo, book, math.prod(leg.odds[book] for leg in combo))
                if bet.odds > r.max_combo_odds or bet.edge < r.min_combo_edge:
                    continue
                cap = min(r.max_stake, max(r.min_stake, r.kelly_fraction * kelly(bet.probability, bet.odds)), room)
                stake = math.floor(cap / r.stake_step + EPS) * r.stake_step
                if stake >= r.min_stake - EPS:
                    out.append(bet.with_stake(stake))
        return out

    def choose(self, options: list[_Option], listed: _Option) -> _Option:
        """O de maior probabilidade de lucro entre os que mantêm ev_share do valor esperado das apostas de valor.

        Empates (à décima de ponto percentual): maior valor esperado, depois menos stakes reduzidas.
        """
        floor = self.rules.ev_share * listed.value_ev - EPS
        feasible = [o for o in options if o.value_ev >= floor] or [listed]
        return max(feasible, key=lambda o: (round(o.p_profit, 3), o.ev, -o.reduced))

    def plan(self, legs: list[Leg], bankroll: float | None = None) -> Plan:
        """Plano do dia: as apostas com stake da lista; sem nenhuma, "não apostar" com a alternativa de diversão."""
        legs = [leg for leg in legs if self._usable(leg)]
        staked, seen = [], set()
        for leg in sorted(legs, key=lambda g: g.stake, reverse=True):
            if leg.stake > 0 and leg.game not in seen:  # uma perna por jogo (a lista já só tem uma)
                staked.append(leg)
                seen.add(leg.game)
        if not staked:
            plan = summarise([], "nenhum", bankroll)
            plan.alternative = self.fun_plan(legs, bankroll)
            return plan
        base = self.listed_bets(staked)
        listed = self._option(base, 0)
        chosen = self.choose(self.reallocations(base), listed)
        extra = [self._option(base + [m], 0) for m in self.multiples(base)]
        if extra:
            best = self.choose(extra, listed)
            if round(best.p_profit, 3) > round(chosen.p_profit, 3):
                chosen = best
        return summarise(list(chosen.bets), "lista", bankroll)

    def fun_plan(self, legs: list[Leg], bankroll: float | None = None) -> Plan | None:
        """Dia sem apostas: a simples provável de maior valor esperado (positivo) com a Pinnacle (stake fun_stake)."""
        r = self.rules
        likely = [leg for leg in legs if leg.reference and leg.edge > 0 and leg.probability >= r.fun_min_probability]
        if r.fun_stake <= 0 or not likely:
            return None
        leg = max(likely, key=lambda g: (g.edge, g.probability))
        return summarise([Bet((leg,), leg.bookmaker, leg.price, stake=r.fun_stake)], "diversao", bankroll)


def safest_multiple(legs: list[Leg], size: int = 2) -> Bet | None:
    """A múltipla mais provável das candidatas (jogos diferentes, mesma casa, com a Pinnacle, sem as só-simples).

    Serve de comparação no relatório: é a "dupla segura" que muitos apostadores fariam (stake 1, só para os números).
    """
    chosen: list[Leg] = []
    for leg in sorted(legs, key=lambda g: g.probability, reverse=True):
        if not leg.reference or leg.single_only or not DayPlanner._usable(leg):
            continue
        trial = chosen + [leg]
        if all(leg.game != g.game for g in chosen) and set.intersection(*(set(g.odds) for g in trial)):
            chosen = trial
        if len(chosen) == size:
            books = set.intersection(*(set(g.odds) for g in chosen))
            book = max(books, key=lambda b: math.prod(g.odds[b] for g in chosen))
            return Bet(tuple(chosen), book, math.prod(g.odds[book] for g in chosen), stake=1.0)
    return None


def plan_day(candidates: list[Leg], bankroll: float | None = None, rules: StrategyRules | None = None) -> Plan:
    """Atalho: plano do dia para as pernas do relatório (ver DayPlanner)."""
    return DayPlanner(rules).plan(candidates, bankroll)


def leg_from_bet(bet: Any, bankroll: float | None = None) -> Leg:
    """Perna a partir de uma aposta do relatório (betai.value.ValueBet).

    A odd e a casa são as do relatório; as outras casas (alternatives) só servem para preçar múltiplas. Um boost é
    só em simples e a sua aposta máxima (em euros) passa a fração da banca. A stake é a da lista (0 na lista "alta
    probabilidade" e nos complementos sem stake).
    """
    event = bet.event
    boosted = bet.market == "1x2" and bool(event.boosted.get(bet.selection))
    kind = "high" if bet.high else "filler" if bet.filler else "solution" if bet.solution else \
        "boost" if boosted else "value"
    max_stake = event.max_stake / bankroll if boosted and event.max_stake and bankroll else None
    game = f"{bet.league_code}|{bet.home}|{bet.away}"
    pick = {"league": bet.league_code, "home": bet.home, "away": bet.away, "market": bet.market,
            "selection": bet.selection, "kickoff": event.kickoff.isoformat()}
    return Leg(f"{game}|{bet.market}|{bet.selection}", game, bet.selection_label, f"{event.home} – {event.away}",
               bet.probability, {**bet.alternatives, event.bookmaker: bet.odds}, event.bookmaker, kind,
               0.0 if bet.high else bet.stake, single_only=boosted, max_stake=max_stake,
               reference=bet.reference_probability is not None, pick=pick)
