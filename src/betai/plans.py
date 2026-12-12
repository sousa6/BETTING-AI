"""Histórico dos planos do dia (estratégia): registo de manhã, liquidação à noite e acumulado.

Cada plano fica em state.json ("plans") com as apostas (simples ou múltiplas), as stakes e o que estava previsto
(probabilidade de lucro, lucro esperado). É liquidado a partir das apostas do histórico (tracker.PickHistory), que já
são liquidadas pelo placar: uma múltipla só ganha se todas as pernas ganharem e perde logo que uma perca. O acumulado
compara os dias com lucro com os previstos (a soma das probabilidades), para ver se a previsão bate certo.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .strategy import Bet, Plan

PICK_KEYS = ("league", "home", "away", "market", "selection")


@dataclass(frozen=True)
class PlanRecord:
    """Acumulado dos planos liquidados (só os dias com apostas).

    Attributes:
        days: Dias com plano liquidado.
        profitable: Dias que acabaram com lucro.
        expected: Dias com lucro previstos (soma das probabilidades de lucro).
        profit: Lucro total (fração da banca).
    """

    days: int
    profitable: int
    expected: float
    profit: float


def _pick_key(item: dict) -> tuple:
    """Chave de uma aposta (do histórico ou de uma perna do plano): liga, equipas, mercado, seleção e dia."""
    return (*(item.get(k, "1x2" if k == "market" else None) for k in PICK_KEYS), str(item.get("kickoff", ""))[:10])


def _bet_dict(bet: Bet) -> dict:
    """Uma aposta do plano em JSON."""
    return {"kind": bet.kind, "bookmaker": bet.bookmaker, "odds": round(bet.odds, 4), "stake": round(bet.stake, 4),
            "listed": round(bet.listed, 4), "status": "pending", "profit": 0.0,
            "legs": [{**leg.pick, "label": leg.label, "match": leg.match, "odds": leg.price,
                      "probability": round(leg.probability, 4), "kind": leg.kind} for leg in bet.legs]}


def _plan_dict(plan: Plan) -> dict:
    """Números do plano em JSON (sem a distribuição completa)."""
    return {"mode": plan.mode, "p_profit": round(plan.p_profit, 4), "expected_profit": round(plan.expected_profit, 5),
            "staked": round(plan.staked, 4), "worst": round(plan.worst, 4), "best": round(plan.best, 4),
            "bets": [_bet_dict(b) for b in plan.bets], "status": "pending" if plan.bets else "settled",
            "profit": 0.0}


class PlanHistory:
    """Regista, liquida e resume os planos do dia."""

    def __init__(self, plans: list[dict]) -> None:
        """Usa a lista de planos do estado (é alterada)."""
        self.plans = plans

    def record(self, plan: Plan, day: date, issued_at: datetime | None = None) -> dict:
        """Regista o plano do relatório do dia (com a aposta opcional, se houver) e devolve-o."""
        entry = {"date": day.isoformat(), "issued_at": issued_at.isoformat() if issued_at else None,
                 **_plan_dict(plan), "alternative": _plan_dict(plan.alternative) if plan.alternative else None}
        self.plans.append(entry)
        return entry

    @staticmethod
    def _settle_bets(entry: dict, picks: dict[tuple, dict]) -> bool:
        """Liquida as apostas de um plano (ou da alternativa) pelas apostas do histórico; True se ficou liquidado."""
        if entry.get("status") == "settled":
            return False
        for bet in entry["bets"]:
            if bet["status"] != "pending":
                continue
            states = [picks.get(_pick_key(leg), {}).get("status", "pending") for leg in bet["legs"]]
            if "lost" in states:
                bet["status"], bet["profit"] = "lost", -bet["stake"]
            elif all(s == "won" for s in states):
                bet["status"], bet["profit"] = "won", round(bet["stake"] * (bet["odds"] - 1), 4)
        if any(b["status"] == "pending" for b in entry["bets"]):
            return False
        entry["status"], entry["profit"] = "settled", round(sum(b["profit"] for b in entry["bets"]), 4)
        return True

    def settle(self, picks: list[dict]) -> int:
        """Liquida os planos pendentes com as apostas já liquidadas do histórico; devolve quantos ficaram fechados."""
        index = {_pick_key(p): p for p in picks}
        settled = 0
        for plan in self.plans:
            if alternative := plan.get("alternative"):
                self._settle_bets(alternative, index)
            settled += self._settle_bets(plan, index)
        return settled

    def for_day(self, day: date) -> list[dict]:
        """Planos do relatório desse dia."""
        return [p for p in self.plans if p["date"] == day.isoformat()]

    def performance(self, today: date, days: int = 30) -> PlanRecord:
        """Acumulado dos planos com apostas, liquidados, dos últimos `days` dias."""
        start = today - timedelta(days=days)
        done = [p for p in self.plans if p.get("bets") and p.get("status") == "settled"
                and date.fromisoformat(p["date"]) >= start]
        return PlanRecord(len(done), sum(p["profit"] > 1e-9 for p in done), sum(p["p_profit"] for p in done),
                          sum(p["profit"] for p in done))
