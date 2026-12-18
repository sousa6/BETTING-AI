"""Deteção de apostas com valor e cálculo da stake (percentagem da banca).

Probabilidade final:
- com referência (odds da Pinnacle sem margem, ver sharp.py): a da referência. É o preço mais afinado do mercado e o
  backtest mostra que o nosso modelo não lhe acrescenta nada; o valor mede-se então contra ela.
- sem referência (a Pinnacle não tem o jogo ou a The Odds API falhou): mistura da probabilidade do modelo com a da
  própria casa sem margem, excluindo as discordâncias enormes (sinal de que falta informação ao modelo). É uma
  estimativa mais fraca, e o relatório di-lo.

Stake = fração de Kelly (por omissão 1/4) da Kelly completa, com limites por aposta e por dia:
    Kelly completa f* = (p × odd − 1) / (odd − 1)

Regra de base: nenhuma aposta sai sem valor esperado positivo, seja de valor, de complemento ou da lista "alta
probabilidade". A solução do dia (solution.py) é a exceção à vista: num dia sem valor é a seleção mais perto do preço
justo (closest), com stake pequena, e o relatório diz quanto a casa cobra a mais.

Complementos: quando há menos de min_picks apostas com valor, o relatório junta as melhores das restantes que tenham
valor esperado positivo mas abaixo do mínimo exigido, com uma stake fixa pequena (filler_stake). Se não houver que
cheguem, o dia fica com menos apostas do que min_picks (ou nenhuma).

Cantos (ver corner_screen.py): a probabilidade de uma seleção de cantos é só o preço de cantos da Pinnacle sem margem
(em reference.exact); exige corners_min_edge e é descartada acima de derived_max_edge, como os derivados. Sem esse
preço, a seleção nunca é aposta (nem de valor, nem de complemento, nem da lista "alta probabilidade"): o modelo de
cantos é informação, porque o seu erro é maior do que o valor que as margens da Betclic (~18%) deixam encontrar.

Com fillers_staked = false, os complementos aparecem sem stake (como a lista "alta probabilidade").
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from .bookmakers import SELECTIONS, OddsEvent
from .config import StakeSettings
from .fair import devig_power
from .markets import COMBO_MARKETS, MarketBook, Selection, goal_line, is_corner
from .model import Probabilities


def fair_probabilities(odds: dict[str, float]) -> dict[str, float]:
    """Probabilidades implícitas sem a margem da casa (método da potência, ver fair.devig_power).

    As casas portuguesas carregam a margem nos azarões (football-data 2019/20–2025/26: −1% nas odds até 1,30, −19%
    acima de 8); a normalização proporcional sobrestimava os azarões e subestimava os favoritos.
    """
    return devig_power(odds)


def fair_book(book: MarketBook) -> dict[str, float]:
    """Probabilidades sem margem das seleções de um livro.

    Na hipótese dupla ganham sempre duas das três seleções: as probabilidades somam 2, e não 1. Tira-se a margem às
    metades e volta-se a dobrar.
    """
    factor = 2 if book.market == "dc" else 1
    fair = fair_probabilities({s.key: s.odds * factor for s in book.selections})
    return {key: p * factor for key, p in fair.items()}


def bookmaker_margin(odds: dict[str, float]) -> float:
    """Margem da casa no mercado (0,05 = 5%)."""
    return sum(1 / o for o in odds.values()) - 1


def kelly(probability: float, odds: float) -> float:
    """Fração de Kelly completa (0 quando não há valor)."""
    return max(0.0, (probability * odds - 1) / (odds - 1))


@dataclass
class ValueBet:
    """Uma aposta candidata.

    Attributes:
        league: Nome da liga.
        league_code: Código da liga nos dados.
        event: Jogo e odds da casa.
        home: Equipa da casa (nome dos dados).
        away: Equipa de fora (nome dos dados).
        selection: Seleção dentro do mercado ("1", "X", "2" no resultado; ver markets.py nos outros).
        odds: Odd da seleção.
        model_probability: Probabilidade do modelo.
        market_probability: Probabilidade do mercado (sem margem).
        probability: Probabilidade final (mistura).
        edge: Valor esperado por unidade apostada (0,08 = +8%).
        stake: Fração da banca a apostar (0,02 = 2%).
        prediction: Probabilidades completas do modelo (golos esperados, mais de 2,5, ambas marcam).
        verdict: Decisão da análise de notícias e padrões ("confirm", "caution", "avoid"; vazio = sem análise).
        analysis: Texto da análise (pt-PT).
        risks: Riscos apontados pela análise.
        news: Notícias relevantes apontadas pela análise.
        context: Padrões e confrontos diretos usados na análise.
        filler: True se é uma aposta de complemento (sem o valor mínimo), para cumprir o mínimo diário.
        market: Mercado (ver markets.py).
        label: Seleção por extenso (vazio no resultado final: é construída a partir dos nomes).
        high: True se é da lista "alta probabilidade" (sem stake; não conta para os totais das apostas com valor).
        reference_probability: Probabilidade da referência (Pinnacle sem margem); None se o jogo não a tinha.
        alternatives: Odd da mesma seleção nas outras casas (casa → odd), para comparar.
        required_edge: Valor mínimo que a aposta teve de cumprir (None = o min_edge das regras).
        sections: Explicação por secções do LLM (explanation.Section), validada; vazia = sem análise detalhada.
        coverage: O que foi consultado para a análise e o que faltou (explanation.coverage).
        solution: True se é a solução do dia escolhida fora das apostas de valor (pode ter valor ≤ 0; ver
            solution.py): fica fora dos totais das apostas de valor.
    """

    league: str
    league_code: str
    event: OddsEvent
    home: str
    away: str
    selection: str
    odds: float
    model_probability: float
    market_probability: float
    probability: float
    edge: float
    stake: float = 0.0
    prediction: Probabilities | None = None
    verdict: str = ""
    analysis: str = ""
    risks: list[str] = field(default_factory=list)
    news: list[str] = field(default_factory=list)
    context: dict = field(default_factory=dict)
    filler: bool = False
    market: str = "1x2"
    label: str = ""
    high: bool = False
    reference_probability: float | None = None
    alternatives: dict[str, float] = field(default_factory=dict)
    required_edge: float | None = None
    sections: list = field(default_factory=list)
    coverage: str = ""
    solution: bool = False

    @property
    def selection_label(self) -> str:
        """Seleção por extenso, com os nomes da casa de apostas."""
        if self.label:
            return self.label
        return {"1": f"Vitória {self.event.home}", "X": "Empate", "2": f"Vitória {self.event.away}"}[self.selection]


class ValueFinder:
    """Aplica as regras de valor e de stake."""

    def __init__(self, rules: StakeSettings, bankroll: float | None = None) -> None:
        """Cria o avaliador com as regras do config.yaml.

        Args:
            rules: Regras de valor e de stake.
            bankroll: Banca em euros: converte a aposta máxima de um boost (em euros) em fração da banca (None =
                sem esse limite).
        """
        self.rules = rules
        self.bankroll = bankroll

    def best_bet(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                 prediction: Probabilities, relaxed: bool = False,
                 books: list[MarketBook] | None = None, reference: Probabilities | None = None) -> ValueBet | None:
        """A seleção com mais valor do jogo, em todos os mercados, se passar os filtros (uma aposta por jogo).

        Cada livro (linha de um mercado) tira a sua própria margem; o resultado final (event.odds) entra sempre.

        Args:
            relaxed: Para as apostas de complemento: só exige valor esperado positivo, o intervalo de odds e que
                modelo e mercado não discordem demasiado (sem o valor nem a probabilidade mínimos).
            books: Outros mercados do jogo (handicap, intervalo, golos, ambas marcam).
            reference: Probabilidades segundo a Pinnacle (ver sharp.py); None = sem referência.
        """
        main = MarketBook("1x2", tuple(Selection("1x2", k, "", event.odds[k]) for k in SELECTIONS))
        best: ValueBet | None = None
        for book in [main, *(books or [])]:
            fair = fair_book(book)
            for sel in book.selections:
                bet = self._evaluate(league, code, event, home, away, prediction, sel, fair[sel.key], relaxed,
                                     reference)
                if bet and (best is None or bet.edge > best.edge):
                    best = bet
        return best

    def high_probability(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                         prediction: Probabilities, books: list[MarketBook] | None = None,
                         reference: Probabilities | None = None) -> ValueBet | None:
        """A seleção do jogo para a lista "alta probabilidade": hipótese ≥ high_probability e odd ≥
        high_probability_min_odds, com valor esperado positivo; entre as que cumprem, a de maior valor. Sem stake.
        """
        r = self.rules
        bet = self._likeliest(league, code, event, home, away, prediction, books, reference, r.high_probability,
                              r.high_probability_min_odds, need_value=True)
        if bet:
            bet.high = True
        return bet

    def closest(self, league: str, code: str, event: OddsEvent, home: str, away: str, prediction: Probabilities,
                books: list[MarketBook] | None, reference: Probabilities | None, min_probability: float,
                min_odds: float) -> ValueBet | None:
        """A seleção do jogo mais perto do preço justo da Pinnacle (maior valor, mesmo ≤ 0), para a solução do dia.

        Só com o preço da Pinnacle (sem ele não se sabe quanto a casa cobra) e com as mesmas exclusões dos derivados
        e dos cantos. Sem stake: a stake da solução é decidida em solution.py.

        Args:
            min_probability: Hipótese mínima da seleção.
            min_odds: Odd mínima da seleção.
        """
        if reference is None:
            return None
        bet = self._likeliest(league, code, event, home, away, prediction, books, reference, min_probability,
                              min_odds, need_value=False)
        if bet and bet.reference_probability is None:
            return None
        if bet:
            bet.solution = True
        return bet

    def _likeliest(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                   prediction: Probabilities, books: list[MarketBook] | None, reference: Probabilities | None,
                   min_probability: float, min_odds: float, need_value: bool) -> ValueBet | None:
        """A seleção de maior valor do jogo entre as que têm hipótese ≥ min_probability e odd ≥ min_odds.

        Args:
            need_value: True = só seleções com valor esperado positivo.
        """
        r = self.rules
        main = MarketBook("1x2", tuple(Selection("1x2", k, "", event.odds[k]) for k in SELECTIONS))
        best: ValueBet | None = None
        for book in [main, *(books or [])]:
            fair = fair_book(book)
            for sel in book.selections:
                if sel.odds < min_odds:
                    continue
                probability, model_p, reference_p = self._probability(prediction, sel, fair[sel.key], reference)
                if probability is None or probability < min_probability or (need_value and probability * sel.odds <= 1):
                    continue
                if self.derived(sel, reference) and (self._unreliable(sel, reference)
                                                     or probability * sel.odds - 1 > r.derived_max_edge):
                    continue
                if is_corner(sel.market) and probability * sel.odds - 1 > r.derived_max_edge:
                    continue
                bet = ValueBet(league, code, event, home, away, sel.key, sel.odds, model_p, fair[sel.key],
                               probability, probability * sel.odds - 1, prediction=prediction, market=sel.market,
                               label=sel.label, reference_probability=reference_p)
                if best is None or bet.edge > best.edge:
                    best = bet
        return best

    def _probability(self, prediction: Probabilities, sel: Selection, market_p: float,
                     reference: Probabilities | None) -> tuple[float | None, float, float | None]:
        """Probabilidade final de uma seleção (ver o topo do módulo), a do modelo e a da referência.

        A final é None quando não há referência e o modelo não a sabe calcular ou discorda demasiado da casa.
        """
        r = self.rules
        if is_corner(sel.market):
            return self._corner_probability(prediction, sel, reference)
        model_p = prediction.probability(sel.market, sel.key)
        reference_p = reference.probability(sel.market, sel.key) if reference else None
        if reference_p is not None:
            return reference_p, model_p if model_p is not None else reference_p, reference_p
        if model_p is None or abs(model_p - market_p) > r.max_disagreement:
            return None, model_p or 0.0, None
        return r.model_weight * model_p + (1 - r.model_weight) * market_p, model_p, None

    @staticmethod
    def _corner_probability(prediction: Probabilities, sel: Selection,
                            reference: Probabilities | None) -> tuple[float | None, float, float | None]:
        """Cantos: a final é o preço de cantos da Pinnacle sem margem (reference.exact) ou None sem ele; a do modelo
        (de cantos, se o jogo a tiver) fica só como informação."""
        reference_p = (reference.exact or {}).get((sel.market, sel.key)) if reference else None
        model_p = prediction.probability(sel.market, sel.key)
        return reference_p, model_p if model_p is not None else reference_p or 0.0, reference_p

    @staticmethod
    def derived(sel: Selection, reference: Probabilities | None) -> bool:
        """Se a probabilidade da seleção sai do ajuste aos preços da Pinnacle e não de um preço dela.

        O resultado final e as linhas de golos da Pinnacle são preços dela; handicap, intervalo, ambas marcam e as
        outras linhas de golos são derivados (ver sharp.ImpliedGoals). Sem matriz na referência (jogo sem linha de
        golos), a seleção usa a estimativa sem referência e não é derivada.
        """
        return reference is not None and sel.market != "1x2" and (sel.market, sel.key) not in (reference.exact or {}) \
            and reference.probability(sel.market, sel.key) is not None

    def _unreliable(self, sel: Selection, reference: Probabilities) -> bool:
        """Seleções derivadas onde o ajuste erra demasiado para as margens da Betclic e da Betano.

        Medido nas odds de fecho da Pinnacle (2019/20–2025/26): com um favorito forte (≥ 60%), o handicap "o
        favorito vence por 2 ou mais / 3 ou mais" sai até 9% acima do handicap asiático da própria Pinnacle; e as
        linhas de golos longe da linha da referência dependem só da forma da distribuição.
        """
        r = self.rules
        if sel.market == "handicap":
            line, side = sel.key.split("|")
            favourite_home = reference.home >= reference.away
            favourite_by_more = (favourite_home and int(line) < 0 and side == "1") or \
                (not favourite_home and int(line) > 0 and side == "2")
            return favourite_by_more and max(reference.home, reference.away) >= r.derived_max_favourite
        if (point := goal_line(sel.market, sel.key)) is not None and reference.goal_lines:
            return min(abs(point - line) for line in reference.goal_lines) > r.derived_max_line_distance
        return False

    def _evaluate(self, league: str, code: str, event: OddsEvent, home: str, away: str, prediction: Probabilities,
                  sel: Selection, market_p: float, relaxed: bool,
                  reference: Probabilities | None = None) -> ValueBet | None:
        """Aplica os filtros a uma seleção; devolve a aposta (com a stake de Kelly) ou None.

        As seleções derivadas (ver derived) exigem mais valor (derived_min_edge, que cobre o erro do ajuste) e são
        descartadas acima de derived_max_edge: um valor assim nos mercados derivados é quase sempre erro do ajuste
        (o erro raro mais alto medido dá 14–19%), não da casa. As de cantos (só com o preço da Pinnacle) exigem
        corners_min_edge e também são descartadas acima de derived_max_edge (linha mal emparelhada ou preço velho).
        """
        r = self.rules
        if not r.min_odds <= sel.odds <= r.max_odds:
            return None
        probability, model_p, reference_p = self._probability(prediction, sel, market_p, reference)
        if probability is None:
            return None
        edge = probability * sel.odds - 1
        if edge <= 0:  # nunca uma aposta sem valor esperado positivo, nem de complemento
            return None
        derived = self.derived(sel, reference)
        if derived and (self._unreliable(sel, reference) or edge > r.derived_max_edge):  # type: ignore[arg-type]
            return None
        corner = is_corner(sel.market)
        if corner and edge > r.derived_max_edge:
            return None
        required = r.corners_min_edge if corner else r.min_edge if not derived else \
            r.combo_min_edge if sel.market in COMBO_MARKETS else r.derived_min_edge
        if not relaxed and (probability < r.min_probability or edge < required):
            return None
        return ValueBet(league, code, event, home, away, sel.key, sel.odds, model_p, market_p, probability, edge,
                        stake=r.filler_stake if relaxed else r.kelly_fraction * kelly(probability, sel.odds),
                        prediction=prediction, filler=relaxed, market=sel.market, label=sel.label,
                        reference_probability=reference_p, required_edge=required)

    def finalize(self, bets: list[ValueBet], fillers: list[ValueBet] | None = None, already: int = 0,
                 already_stake: float = 0.0) -> list[ValueBet]:
        """Stakes finais: retira as desaconselhadas, reduz as de cautela, aplica os limites e ordena por valor.

        A stake de uma aposta com valor fica entre a de complemento (filler_stake, reduzida pela cautela) e max_stake,
        e nunca passa a aposta máxima que a casa aceita num boost (com a banca conhecida).

        Nenhuma aposta sem valor esperado positivo passa daqui. Se ficarem menos de min_picks apostas com valor,
        junta as melhores de complemento (não desaconselhadas, de jogos ainda sem aposta), com a stake de complemento
        (sem stake com fillers_staked = false). A exposição total do dia nunca passa max_daily_exposure (as stakes são
        reduzidas na mesma proporção).

        Args:
            already: Apostas já sugeridas para o mesmo dia (ex.: num relatório anterior): contam para o mínimo e
                para o máximo de apostas do dia.
            already_stake: Soma das stakes já sugeridas para o dia: conta para a exposição máxima.
        """
        r = self.rules
        kept = []
        for bet in bets:
            if bet.verdict == "avoid" or bet.edge <= 0:
                continue
            factor = r.caution_factor if bet.verdict == "caution" else 1.0
            # uma aposta com valor nunca fica abaixo da stake de complemento (nem é trocada por uma sem valor)
            stake = max(min(bet.stake * factor, r.max_stake), r.filler_stake * factor)
            kept.append(replace(bet, stake=min(stake, self.house_limit(bet))))
        kept = sorted(kept, key=lambda b: b.edge, reverse=True)[: max(0, r.max_picks - already)]
        used = {(b.home, b.away) for b in kept}
        for extra in sorted(fillers or [], key=lambda b: b.edge, reverse=True):
            if len(kept) + already >= r.min_picks:
                break
            if extra.verdict == "avoid" or extra.edge <= 0 or (extra.home, extra.away) in used:
                continue
            factor = (r.caution_factor if extra.verdict == "caution" else 1.0) if r.fillers_staked else 0.0
            kept.append(replace(extra, stake=r.filler_stake * factor, filler=True))
            used.add((extra.home, extra.away))
        total = sum(b.stake for b in kept)
        room = max(0.0, r.max_daily_exposure - already_stake)
        if total > room:
            scale = room / total
            kept = [replace(b, stake=b.stake * scale) for b in kept]
        return [replace(b, stake=round(b.stake, 4)) for b in kept]

    def house_limit(self, bet: ValueBet) -> float:
        """Aposta máxima aceite pela casa, em fração da banca (a de um boost; infinito se não houver limite)."""
        limit = bet.event.max_stake
        # arredondada para baixo às 4 casas da stake final: nunca a ultrapassa por arredondamento
        return math.floor(limit / self.bankroll * 10_000) / 10_000 if limit and self.bankroll else math.inf
