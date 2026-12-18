"""Estado persistente e histórico das apostas sugeridas (com a liquidação pelos resultados reais).

O histórico serve para medir, com dados, se as sugestões dão lucro: cada aposta fica registada com a odd e a stake
e é liquidada quando o resultado aparece nos dados (o football-data atualiza 2 a 3 vezes por semana).

CLV (closing line value): quanto a odd apanhada vale contra a probabilidade de fecho de referência (Pinnacle ou
Betfair Exchange, sem margem; ver results.CLOSING_SOURCES),
    CLV = odd × probabilidade de fecho − 1
É o melhor sinal precoce de que se está a ganhar à casa: o lucro precisa de milhares de apostas para deixar de ser
sorte; um CLV médio positivo vê-se em dezenas.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from . import markets
from .results import MatchResult
from .scores import EspnScores
from .value import ValueBet

# Desde quando valem as regras atuais: só apostas com valor positivo contra a Pinnacle. Antes havia complementos com
# valor negativo, e o CLV deles não diz nada sobre a estratégia de agora. Mudar esta data se as regras mudarem.
RULES_SINCE = datetime(2026, 12, 16, 14, 23, tzinfo=UTC)


class StateStore:
    """Ficheiro JSON com o estado: meta (último relatório), nomes das equipas, apostas, planos do dia e leituras."""

    def __init__(self, path: Path) -> None:
        """Lê o estado (vazio se o ficheiro não existir)."""
        self.path = path
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        self.meta: dict = data.get("meta", {})
        self.team_names: dict = data.get("team_names", {})
        self.picks: list[dict] = data.get("picks", [])
        self.plans: list[dict] = data.get("plans", [])
        self.readings: list[dict] = data.get("readings", [])

    def record_readings(self, entries: list[dict]) -> None:
        """Guarda as leituras (game_reader.GameReading.as_record); uma nova do mesmo jogo substitui a antiga."""
        def key(entry: dict) -> tuple:
            return entry["league"], entry["home"], entry["away"], entry["kickoff"][:10]

        fresh = {key(e) for e in entries}
        self.readings[:] = [r for r in self.readings if key(r) not in fresh] + entries

    def save(self) -> None:
        """Grava o estado."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"meta": self.meta, "team_names": self.team_names, "picks": self.picks, "plans": self.plans,
                "readings": self.readings}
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
        clv: CLV médio das apostas das regras atuais que o têm (None se nenhuma tiver; ver RULES_SINCE).
        clv_count: Quantas dessas apostas têm CLV.
        old_clv: CLV médio das apostas feitas com as regras antigas (None se nenhuma tiver).
        old_clv_count: Quantas apostas antigas têm CLV.
        expected_won: Vitórias esperadas pelas probabilidades no momento da aposta.
    """

    settled: int
    won: int
    staked: float
    profit: float
    pending: int
    clv: float | None = None
    clv_count: int = 0
    old_clv: float | None = None
    old_clv_count: int = 0
    expected_won: float = 0.0

    @property
    def roi(self) -> float | None:
        """Retorno sobre o apostado (None sem apostas liquidadas)."""
        return self.profit / self.staked if self.staked else None


class PickHistory:
    """Regista, liquida e resume as apostas sugeridas."""

    def __init__(self, picks: list[dict]) -> None:
        """Usa a lista de apostas do estado (é alterada)."""
        self.picks = picks

    def record(self, bets: list[ValueBet], day: date, issued_at: datetime | None = None) -> None:
        """Regista as apostas do relatório do dia.

        Args:
            bets: Apostas do relatório.
            day: Dia dos jogos.
            issued_at: Momento em que o relatório saiu (para medir o CLV pelas horas que faltavam para o jogo).
        """
        for bet in bets:
            self.picks.append({
                "date": day.isoformat(), "league": bet.league_code, "home": bet.home, "away": bet.away,
                "match": f"{bet.event.home} - {bet.event.away}", "event_home": bet.event.home,
                "event_away": bet.event.away, "league_name": bet.league, "market": bet.market,
                "selection": bet.selection,
                "selection_label": bet.selection_label, "odds": bet.odds, "stake": bet.stake,
                "probability": round(bet.probability, 4), "edge": round(bet.edge, 4), "filler": bet.filler,
                "verdict": bet.verdict, "kickoff": bet.event.kickoff.isoformat(), "status": "pending", "profit": 0.0,
                "high": bet.high, "solution": bet.solution, "bookmaker": bet.event.bookmaker,
                "issued_at": issued_at.isoformat() if issued_at else None,
                "boosted_from": bet.event.boosted.get(bet.selection) if bet.market == "1x2" else None,
                "reference_probability": None if bet.reference_probability is None
                else round(bet.reference_probability, 4),
            })

    @staticmethod
    def _apply(pick: dict, full_time: tuple[int, int], half_time: tuple[int, int] | None = None,
               corners: tuple[int, int] | None = None) -> bool:
        """Liquida uma aposta com o resultado (e o do intervalo e os cantos, se houver).

        Returns:
            False se faltar o que a aposta precisa (o resultado ao intervalo ou os cantos): fica pendente.
        """
        won = markets.settle(pick.get("market", "1x2"), pick["selection"], full_time, half_time, corners)
        if won is None:
            return False
        pick["status"] = "won" if won else "lost"
        pick["profit"] = round(pick["stake"] * (pick["odds"] - 1) if won else -pick["stake"], 4)
        pick["score"] = f"{full_time[0]}-{full_time[1]}"
        if half_time is not None:
            pick["half_time"] = f"{half_time[0]}-{half_time[1]}"
        if corners is not None and markets.is_corner(pick.get("market")):
            pick["corners"] = f"{corners[0]}-{corners[1]}"
        return True

    def settle_live(self, scores: EspnScores, espn_leagues: dict[str, str], now: datetime) -> int:
        """Liquida as apostas pendentes dos últimos dias com o placar do próprio dia (ESPN).

        As apostas de cantos liquidam-se com os cantos do placar ("wonCorners"); se o placar não os tiver, ficam
        pendentes até o football-data os publicar (ver settle). Num jogo com prolongamento conta o resultado aos 90
        minutos, como nas casas; se a ESPN não o der, a aposta fica pendente.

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
            if not score:
                continue
            full_time = (score.home_goals, score.away_goals) if not score.extra_time \
                else scores.regular_time(league, score)
            if full_time is None:
                continue
            half = scores.half_time(league, score) if markets.is_half(pick.get("market")) else None
            corners = None if score.extra_time else score.corners  # com prolongamento, incluem os dessa parte
            settled += self._apply(pick, full_time, half, corners)
        return settled

    def played_on(self, day: date, timezone: str) -> list[dict]:
        """Apostas cujos jogos se jogam nesse dia (hora local), seja qual for o relatório que as sugeriu."""
        tz = ZoneInfo(timezone)
        return sorted((p for p in self.picks if datetime.fromisoformat(p["kickoff"]).astimezone(tz).date() == day),
                      key=lambda p: p["kickoff"])

    def settle(self, results: list[MatchResult]) -> int:
        """Liquida as apostas pendentes cujo resultado já está nos dados (as de cantos, com as colunas HC/AC).

        Returns:
            Quantas foram liquidadas.
        """
        index = {(r.league, r.home, r.away): r for r in results}
        settled = 0
        for pick in self.picks:
            if pick["status"] != "pending":
                continue
            result = index.get((pick["league"], pick["home"], pick["away"]))
            kickoff = datetime.fromisoformat(pick["kickoff"]).date()
            if not result or abs((result.day - kickoff).days) > 1:
                continue
            half = None if result.home_ht is None else (result.home_ht, result.away_ht)
            settled += self._apply(pick, (result.home_goals, result.away_goals), half, result.corners)
        return settled

    def add_closing(self, results: list[MatchResult]) -> int:
        """Acerta o CLV das apostas com as odds de fecho de referência dos resultados.

        Só para o resultado final e a linha de 2,5 golos (as que o football-data traz). Um CLV já guardado é refeito,
        e apagado se o fecho do jogo já não servir (ver results.CLOSING_OVERROUND). Devolve quantas mudaram.
        """
        index = {(r.league, r.home, r.away): r for r in results}
        added = 0
        for pick in self.picks:
            result = index.get((pick["league"], pick["home"], pick["away"]))
            kickoff = datetime.fromisoformat(pick["kickoff"]).date()
            if not result or abs((result.day - kickoff).days) > 1:
                continue
            closing = result.closing.get(pick.get("market", "1x2"), {}).get(pick["selection"])
            before = pick.pop("clv", None)
            if closing is not None:
                pick["clv"] = round(pick["odds"] * closing - 1, 4)
            added += pick.get("clv") != before
        return added

    def performance(self, today: date, days: int | None = None) -> Performance:
        """Resumo das apostas (com stake) dos últimos `days` dias (None = todas); sem a lista "alta probabilidade" nem
        as soluções do dia escolhidas fora das apostas de valor (contam à parte: solution_performance)."""
        start = today - timedelta(days=days) if days else date.min
        return summarise([p for p in self.picks if date.fromisoformat(p["date"]) >= start and not p.get("high")
                          and not p.get("solution")])

    def solution_performance(self, today: date, days: int | None = None) -> Performance:
        """Resumo só das soluções do dia sem valor mínimo (para ver se a escolha pela leitura e pelo preço resulta)."""
        start = today - timedelta(days=days) if days else date.min
        return summarise([p for p in self.picks if date.fromisoformat(p["date"]) >= start and p.get("solution")])


def current_rules(pick: dict) -> bool:
    """Se a aposta foi feita com as regras atuais (as primeiras apostas não guardavam a hora: são antigas)."""
    issued = pick.get("issued_at")
    return bool(issued) and datetime.fromisoformat(issued) >= RULES_SINCE


def _mean(values: list[float]) -> float | None:
    """Média (None sem valores)."""
    return sum(values) / len(values) if values else None


def summarise(picks: list[dict]) -> Performance:
    """Resumo de uma lista de apostas (ganhas, apostado, resultado e pendentes).

    Só contam as apostas com stake: os complementos sem stake (fillers_staked = false) aparecem no balanço mas não
    nos totais, como a lista "alta probabilidade".
    """
    picks = [p for p in picks if p.get("stake", 0) > 0]
    done = [p for p in picks if p["status"] in ("won", "lost")]
    measured = [p for p in picks if p.get("clv") is not None]
    clvs = [p["clv"] for p in measured if current_rules(p)]
    old = [p["clv"] for p in measured if not current_rules(p)]
    return Performance(settled=len(done), won=sum(p["status"] == "won" for p in done),
                       staked=sum(p["stake"] for p in done), profit=sum(p["profit"] for p in done),
                       pending=sum(p["status"] == "pending" for p in picks),
                       clv=_mean(clvs), clv_count=len(clvs), old_clv=_mean(old), old_clv_count=len(old),
                       expected_won=sum(p.get("probability", 0.0) for p in done))
