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
        selection: "1", "X" ou "2".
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

    @property
    def selection_label(self) -> str:
        """Seleção por extenso, com os nomes da casa de apostas."""
        return {"1": f"Vitória {self.event.home}", "X": "Empate", "2": f"Vitória {self.event.away}"}[self.selection]


class ValueFinder:
    """Aplica as regras de valor e de stake."""

    def __init__(self, rules: StakeSettings) -> None:
        """Cria o avaliador com as regras do config.yaml."""
        self.rules = rules

    def best_bet(self, league: str, code: str, event: OddsEvent, home: str, away: str,
                 prediction: Probabilities, relaxed: bool = False) -> ValueBet | None:
        """A seleção com mais valor do jogo, se passar os filtros (uma aposta por jogo, no máximo).

        Args:
            relaxed: Para as apostas de complemento: só exige o intervalo de odds e que modelo e mercado não
                discordem demasiado (sem valor nem probabilidade mínimos).
        """
        r = self.rules
        market = fair_probabilities(event.odds)
        best: ValueBet | None = None
        for selection in SELECTIONS:
            odds, model_p, market_p = event.odds[selection], prediction.outcome(selection), market[selection]
            probability = r.model_weight * model_p + (1 - r.model_weight) * market_p
            edge = probability * odds - 1
            if not (r.min_odds <= odds <= r.max_odds) or abs(model_p - market_p) > r.max_disagreement:
                continue
            if not relaxed and (probability < r.min_probability or edge < r.min_edge):
                continue
            bet = ValueBet(league, code, event, home, away, selection, odds, model_p, market_p, probability, edge,
                           stake=r.filler_stake if relaxed else r.kelly_fraction * kelly(probability, odds),
                           prediction=prediction, filler=relaxed)
            if best is None or bet.edge > best.edge:
                best = bet
        return best

    def finalize(self, bets: list[ValueBet], fillers: list[ValueBet] | None = None) -> list[ValueBet]:
        """Stakes finais: retira as desaconselhadas, reduz as de cautela, aplica os limites e ordena por valor.

        A stake de uma aposta com valor fica entre a de complemento (filler_stake, reduzida pela cautela) e max_stake.

        Se ficarem menos de min_picks apostas com valor, junta as melhores de complemento (não desaconselhadas,
        de jogos ainda sem aposta), com a stake de complemento. A exposição total do dia nunca passa
        max_daily_exposure (as stakes são reduzidas na mesma proporção).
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
        kept = sorted(kept, key=lambda b: b.edge, reverse=True)[: r.max_picks]
        used = {(b.home, b.away) for b in kept}
        for extra in sorted(fillers or [], key=lambda b: b.edge, reverse=True):
            if len(kept) >= r.min_picks:
                break
            if extra.verdict == "avoid" or (extra.home, extra.away) in used:
                continue
            factor = r.caution_factor if extra.verdict == "caution" else 1.0
            kept.append(replace(extra, stake=r.filler_stake * factor, filler=True))
            used.add((extra.home, extra.away))
        total = sum(b.stake for b in kept)
        if total > r.max_daily_exposure:
            scale = r.max_daily_exposure / total
            kept = [replace(b, stake=b.stake * scale) for b in kept]
        return [replace(b, stake=round(b.stake, 4)) for b in kept]
