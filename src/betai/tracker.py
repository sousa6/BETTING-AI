"""Estado persistente e histórico das apostas sugeridas (com a liquidação pelos resultados reais).

O histórico serve para medir, com dados, se as sugestões dão lucro: cada aposta fica registada com a odd e a stake
e é liquidada quando o resultado aparece nos dados (o football-data atualiza 2 a 3 vezes por semana).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .results import MatchResult
from .scores import EspnScores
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
                "match": f"{bet.event.home} - {bet.event.away}", "event_home": bet.event.home,
                "event_away": bet.event.away, "league_name": bet.league, "selection": bet.selection,
                "selection_label": bet.selection_label, "odds": bet.odds, "stake": bet.stake,
                "probability": round(bet.probability, 4), "edge": round(bet.edge, 4), "filler": bet.filler,
                "verdict": bet.verdict, "kickoff": bet.event.kickoff.isoformat(), "status": "pending", "profit": 0.0,
            })

    @staticmethod
    def _apply(pick: dict, home_goals: int, away_goals: int) -> None:
        """Liquida uma aposta com o resultado final."""
        outcome = "1" if home_goals > away_goals else "X" if home_goals == away_goals else "2"
        won = outcome == pick["selection"]
        pick["status"] = "won" if won else "lost"
        pick["profit"] = round(pick["stake"] * (pick["odds"] - 1) if won else -pick["stake"], 4)
        pick["score"] = f"{home_goals}-{away_goals}"

    def settle_live(self, scores: EspnScores, espn_leagues: dict[str, str], now: datetime) -> int:
        """Liquida as apostas pendentes dos últimos dias com o placar do próprio dia (ESPN).

        Args:
            scores: Fonte do placar.
            espn_leagues: Código da liga nos dados ("E0") → liga na ESPN ("eng.1").
            now: Momento atual (só se procuram jogos que já começaram há pelo menos 1h45).

        Returns:
            Quantas apostas foram liquidadas.
        """
        settled = 0
        for pick in self.picks:
            kickoff = datetime.fromisoformat(pick["kickoff"])
            league = espn_leagues.get(pick["league"])
            if pick["status"] != "pending" or not league or now - kickoff < timedelta(minutes=105) \
                    or now - kickoff > timedelta(days=4):
                continue
            home_name, _, away_name = pick["match"].partition(" - ")
            score = scores.find(league, kickoff, [pick.get("event_home", home_name), pick["home"]],
                                [pick.get("event_away", away_name), pick["away"]])
            if score:
                self._apply(pick, score.home_goals, score.away_goals)
                settled += 1
        return settled

    def played_on(self, day: date, timezone: str) -> list[dict]:
        """Apostas cujos jogos se jogam nesse dia (hora local), seja qual for o relatório que as sugeriu."""
        tz = ZoneInfo(timezone)
        return sorted((p for p in self.picks if datetime.fromisoformat(p["kickoff"]).astimezone(tz).date() == day),
                      key=lambda p: p["kickoff"])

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
            self._apply(pick, result.home_goals, result.away_goals)
            settled += 1
        return settled

    def performance(self, today: date, days: int | None = None) -> Performance:
        """Resumo das apostas dos últimos `days` dias (None = todas)."""
        start = today - timedelta(days=days) if days else date.min
        return summarise([p for p in self.picks if date.fromisoformat(p["date"]) >= start])


def summarise(picks: list[dict]) -> Performance:
    """Resumo de uma lista de apostas (ganhas, apostado, resultado e pendentes)."""
    done = [p for p in picks if p["status"] in ("won", "lost")]
    return Performance(settled=len(done), won=sum(p["status"] == "won" for p in done),
                       staked=sum(p["stake"] for p in done), profit=sum(p["profit"] for p in done),
                       pending=sum(p["status"] == "pending" for p in picks))
