"""Estado persistente e histórico das apostas sugeridas (com a liquidação pelos resultados reais).

O histórico serve para medir, com dados, se as sugestões dão lucro: cada aposta fica registada com a odd e a stake
e é liquidada quando o resultado aparece nos dados (o football-data atualiza 2 a 3 vezes por semana).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from .results import MatchResult
from .value import ValueBet


class StateStore:
    """Ficheiro JSON com o estado: meta (último relatório), nomes das equipas e apostas."""

    def __init__(self, path: Path) -> None:
        """Lê o estado (vazio se o ficheiro não existir)."""
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.meta: dict = data.get("meta", {})
        self.team_names: dict = data.get("team_names", {})
        self.picks: list[dict] = data.get("picks", [])

    def save(self) -> None:
        """Grava o estado."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"meta": self.meta, "team_names": self.team_names, "picks": self.picks}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


@dataclass(frozen=True)
class Performance:
    """Resultado das apostas liquidadas num período.

    Attributes:
        settled: Apostas liquidadas.
        won: Ganhas.
        staked: Soma das stakes (fração da banca).
        profit: Lucro (fração da banca; negativo = prejuízo).
        pending: Apostas ainda por liquidar.
    """

    settled: int
    won: int
    staked: float
    profit: float
    pending: int

    @property
    def roi(self) -> float | None:
        """Retorno sobre o apostado (None sem apostas liquidadas)."""
        return self.profit / self.staked if self.staked else None


class PickHistory:
    """Regista, liquida e resume as apostas sugeridas."""

    def __init__(self, picks: list[dict]) -> None:
        """Usa a lista de apostas do estado (é alterada)."""
        self.picks = picks

    def record(self, bets: list[ValueBet], day: date) -> None:
        """Regista as apostas do relatório do dia."""
        for bet in bets:
            self.picks.append({
                "date": day.isoformat(), "league": bet.league_code, "home": bet.home, "away": bet.away,
                "match": f"{bet.event.home} - {bet.event.away}", "selection": bet.selection, "odds": bet.odds,
                "stake": bet.stake, "probability": round(bet.probability, 4), "kickoff": bet.event.kickoff.isoformat(),
                "status": "pending", "profit": 0.0,
            })

    def settle(self, results: list[MatchResult]) -> int:
        """Liquida as apostas pendentes cujo resultado já está nos dados. Devolve quantas foram liquidadas."""
        index = {(r.league, r.home, r.away): r for r in results}
        settled = 0
        for pick in self.picks:
            if pick["status"] != "pending":
                continue
            result = index.get((pick["league"], pick["home"], pick["away"]))
            kickoff = datetime.fromisoformat(pick["kickoff"]).date()
            if not result or abs((result.day - kickoff).days) > 1:
                continue
            won = result.outcome == pick["selection"]
            pick["status"] = "won" if won else "lost"
            pick["profit"] = round(pick["stake"] * (pick["odds"] - 1) if won else -pick["stake"], 4)
            pick["score"] = f"{result.home_goals}-{result.away_goals}"
            settled += 1
        return settled

    def performance(self, today: date, days: int | None = None) -> Performance:
        """Resumo das apostas dos últimos `days` dias (None = todas)."""
        start = today - timedelta(days=days) if days else date.min
        picks = [p for p in self.picks if date.fromisoformat(p["date"]) >= start]
        done = [p for p in picks if p["status"] in ("won", "lost")]
        return Performance(settled=len(done), won=sum(p["status"] == "won" for p in done),
                           staked=sum(p["stake"] for p in done), profit=sum(p["profit"] for p in done),
                           pending=sum(p["status"] == "pending" for p in picks))
