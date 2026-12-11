"""Deteção de apostas com valor e cálculo da stake (percentagem da banca).

Probabilidade final = mistura da probabilidade do modelo com a do mercado (odds da casa sem a margem).
Misturar com o mercado é deliberado: o modelo só vê resultados, o mercado já reflete lesões, onzes e notícias.
Assim, uma aposta só tem valor quando o modelo discorda do mercado de forma consistente, e as discordâncias
enormes (sinal de que falta informação ao modelo) são excluídas.

Stake = fração de Kelly (por omissão 1/4) da Kelly completa, com limites por aposta e por dia:
    Kelly completa f* = (p × odd − 1) / (odd − 1)

Mínimo diário: quando há menos de min_picks apostas com valor, o relatório é completado com as melhores das
restantes (as de maior valor esperado, mesmo abaixo do mínimo ou negativo). São marcadas como complemento e levam
uma stake fixa pequena (filler_stake): a Kelly daria zero, porque sem valor esperado positivo não há stake ótima.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .bookmakers import SELECTIONS, OddsEvent
from .config import StakeSettings
from .markets import MarketBook, Selection
from .model import Probabilities


def fair_probabilities(odds: dict[str, float]) -> dict[str, float]:
    """Probabilidades implícitas sem a margem da casa (normalização proporcional)."""
    raw = {k: 1 / o for k, o in odds.items()}
    total = sum(raw.values())
    return {k: v / total for k, v in raw.items()}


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
        market: Mercado ("1x2", "handicap", "ht", "totals", "btts").
        label: Seleção por extenso (vazio no resultado final: é construída a partir dos nomes).
        high: True se é da lista "alta probabilidade" (sem stake; não conta para os totais das apostas com valor).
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

    @property
    def selection_label(self) -> str:
        """Seleção por extenso, com os nomes da casa de apostas."""
        if self.label:
            return self.label
        return {"1": f"Vitória {self.event.home}", "X": "Empate", "2": f"Vitória {self.event.away}"}[self.selection]


class ValueFinder:
    """Aplica as regras de valor e de stake."""

    def __init__(self, rules: StakeSettings) -> None:
        """Cria o avaliador com as regras do config.yaml."""
        self.rules = rules

    def best_bet(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                 prediction: Probabilities, relaxed: bool = False,
                 books: list[MarketBook] | None = None) -> ValueBet | None:
        """A seleção com mais valor do jogo, em todos os mercados, se passar os filtros (uma aposta por jogo).

        Cada livro (linha de um mercado) tira a sua própria margem; o resultado final (event.odds) entra sempre.

        Args:
            relaxed: Para as apostas de complemento: só exige o intervalo de odds e que modelo e mercado não
                discordem demasiado (sem valor nem probabilidade mínimos).
            books: Outros mercados do jogo (handicap, intervalo, golos, ambas marcam).
        """
        main = MarketBook("1x2", tuple(Selection("1x2", k, "", event.odds[k]) for k in SELECTIONS))
        best: ValueBet | None = None
        for book in [main, *(books or [])]:
            fair = fair_probabilities({s.key: s.odds for s in book.selections})
            for sel in book.selections:
                bet = self._evaluate(league, code, event, home, away, prediction, sel, fair[sel.key], relaxed)
                if bet and (best is None or bet.edge > best.edge):
                    best = bet
        return best

    def high_probability(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                         prediction: Probabilities, books: list[MarketBook] | None = None) -> ValueBet | None:
        """A seleção do jogo para a lista "alta probabilidade": hipótese ≥ high_probability e odd ≥
        high_probability_min_odds (sem exigir valor); entre as que cumprem, a de maior valor esperado. Sem stake.
        """
        r = self.rules
        main = MarketBook("1x2", tuple(Selection("1x2", k, "", event.odds[k]) for k in SELECTIONS))
        best: ValueBet | None = None
        for book in [main, *(books or [])]:
            fair = fair_probabilities({s.key: s.odds for s in book.selections})
            for sel in book.selections:
                model_p = prediction.probability(sel.market, sel.key)
                if model_p is None or sel.odds < r.high_probability_min_odds:
                    continue
                if abs(model_p - fair[sel.key]) > r.max_disagreement:
                    continue
                probability = r.model_weight * model_p + (1 - r.model_weight) * fair[sel.key]
                if probability < r.high_probability:
                    continue
                bet = ValueBet(league, code, event, home, away, sel.key, sel.odds, model_p, fair[sel.key],
                               probability, probability * sel.odds - 1, prediction=prediction, market=sel.market,
                               label=sel.label, high=True)
                if best is None or bet.edge > best.edge:
                    best = bet
        return best

    def _evaluate(self, league: str, code: str, event: OddsEvent, home: str, away: str, prediction: Probabilities,
                  sel: Selection, market_p: float, relaxed: bool) -> ValueBet | None:
        """Aplica os filtros a uma seleção; devolve a aposta (com a stake de Kelly) ou None."""
        r = self.rules
        model_p = prediction.probability(sel.market, sel.key)
        if model_p is None or not r.min_odds <= sel.odds <= r.max_odds:
            return None
        if abs(model_p - market_p) > r.max_disagreement:
            return None
        probability = r.model_weight * model_p + (1 - r.model_weight) * market_p
        edge = probability * sel.odds - 1
        if not relaxed and (probability < r.min_probability or edge < r.min_edge):
            return None
        return ValueBet(league, code, event, home, away, sel.key, sel.odds, model_p, market_p, probability, edge,
                        stake=r.filler_stake if relaxed else r.kelly_fraction * kelly(probability, sel.odds),
                        prediction=prediction, filler=relaxed, market=sel.market, label=sel.label)

    def finalize(self, bets: list[ValueBet], fillers: list[ValueBet] | None = None, already: int = 0,
                 already_stake: float = 0.0) -> list[ValueBet]:
        """Stakes finais: retira as desaconselhadas, reduz as de cautela, aplica os limites e ordena por valor.

        A stake de uma aposta com valor fica entre a de complemento (filler_stake, reduzida pela cautela) e max_stake.

        Se ficarem menos de min_picks apostas com valor, junta as melhores de complemento (não desaconselhadas,
        de jogos ainda sem aposta), com a stake de complemento. A exposição total do dia nunca passa
        max_daily_exposure (as stakes são reduzidas na mesma proporção).

        Args:
            already: Apostas já sugeridas para o mesmo dia (ex.: num relatório anterior): contam para o mínimo e
                para o máximo de apostas do dia.
            already_stake: Soma das stakes já sugeridas para o dia: conta para a exposição máxima.
        """
        r = self.rules
        kept = []
        for bet in bets:
            if bet.verdict == "avoid":
                continue
            factor = r.caution_factor if bet.verdict == "caution" else 1.0
            # uma aposta com valor nunca fica abaixo da stake de complemento (nem é trocada por uma sem valor)
            stake = max(min(bet.stake * factor, r.max_stake), r.filler_stake * factor)
            kept.append(replace(bet, stake=stake))
        kept = sorted(kept, key=lambda b: b.edge, reverse=True)[: max(0, r.max_picks - already)]
        used = {(b.home, b.away) for b in kept}
        for extra in sorted(fillers or [], key=lambda b: b.edge, reverse=True):
            if len(kept) + already >= r.min_picks:
                break
            if extra.verdict == "avoid" or (extra.home, extra.away) in used:
                continue
            factor = r.caution_factor if extra.verdict == "caution" else 1.0
            kept.append(replace(extra, stake=r.filler_stake * factor, filler=True))
            used.add((extra.home, extra.away))
        total = sum(b.stake for b in kept)
        room = max(0.0, r.max_daily_exposure - already_stake)
        if total > room:
            scale = room / total
            kept = [replace(b, stake=b.stake * scale) for b in kept]
        return [replace(b, stake=round(b.stake, 4)) for b in kept]
