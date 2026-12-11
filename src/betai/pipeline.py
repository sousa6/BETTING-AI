"""Análise diária: resultados → modelo e padrões → odds → valor → notícias e análise → stakes → relatório."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .analyst import BetAnalyst
from .bookmakers import Bookmaker, BookmakerUnavailable, OddsEvent
from .config import League, Settings
from .model import PoissonModel
from .names import TeamMatcher
from .news import NewsSearch
from .notifier import Notifier
from .patterns import PatternAnalyzer
from .report import DayReport, ReportBuilder
from .results import FootballDataSource, MatchResult, season_code
from .tracker import PickHistory, StateStore
from .value import ValueBet, ValueFinder

log = logging.getLogger(__name__)


@dataclass
class LeagueScan:
    """O que a análise de uma liga produziu."""

    candidates: list[ValueBet]
    fillers: list[ValueBet]
    analysed: int
    results: list[MatchResult]
    warnings: list[str]


class DailyAnalysis:
    """Executa a análise do dia e envia o relatório (uma vez por dia, salvo --force)."""

    def __init__(self, settings: Settings, results: FootballDataSource, bookmakers: list[Bookmaker],
                 matcher: TeamMatcher, model: PoissonModel, finder: ValueFinder, news: NewsSearch,
                 analyst: BetAnalyst, notifier: Notifier, store: StateStore) -> None:
        """Liga as peças (ver main.py)."""
        self.settings = settings
        self.results = results
        self.bookmakers = bookmakers
        self.matcher = matcher
        self.model = model
        self.finder = finder
        self.news = news
        self.analyst = analyst
        self.notifier = notifier
        self.store = store
        self.history = PickHistory(store.picks)
        self.builder = ReportBuilder(settings.timezone, settings.bankroll_eur)

    def run(self, now: datetime, force: bool = False, persist: bool = True) -> bool:
        """Corre a análise do dia.

        Args:
            now: Momento atual (UTC, com fuso).
            force: Envia mesmo que o relatório de hoje já tenha sido enviado ou que ainda não seja a hora.
            persist: Grava o estado e regista as apostas (False no --dry-run).

        Returns:
            True se o relatório foi enviado.
        """
        local = now.astimezone(ZoneInfo(self.settings.timezone))
        today = local.date()
        if self.store.meta.get("last_report") == today.isoformat() and not force:
            log.info("O relatório de %s já foi enviado", today)
            return False
        if local.hour < self.settings.report_hour and not force:  # o cron externo acorda o bot a toda a hora
            log.info("Ainda não são %02d:00 em %s: a análise do dia fica para depois", self.settings.report_hour,
                     self.settings.timezone)
            return False
        candidates, fillers, analysed, warnings, all_results = [], [], 0, [], []
        for league in self.settings.leagues:
            scan = self._scan(league, now, today)
            candidates += scan.candidates
            fillers += scan.fillers
            analysed += scan.analysed
            warnings += scan.warnings
            all_results += scan.results
        settled = self.history.settle(all_results)
        log.info("%d jogos analisados, %d candidatas, %d apostas antigas liquidadas", analysed, len(candidates),
                 settled)
        reviewed, avoided = self._review(candidates, now, self.settings.max_analyses)
        missing = max(0, self.finder.rules.min_picks - sum(b.verdict != "avoid" for b in reviewed))
        extra, extra_avoided = self._review(fillers, now, missing + 2) if missing else ([], [])
        bets = self.finder.finalize(reviewed, extra)
        avoided += extra_avoided
        report = DayReport(today, bets, analysed, len(candidates), avoided, warnings,
                           recent=self.history.performance(today, 30), overall=self.history.performance(today))
        sent = self.notifier.send(self.builder.build(report))
        if sent and persist:
            self.history.record(bets, today)
            self.store.meta["last_report"] = today.isoformat()
        if persist:
            self.store.save()
        return sent

    def _scan(self, league: League, now: datetime, today: date) -> LeagueScan:
        """Modelo, padrões e odds de uma liga; devolve as apostas com valor (a melhor por jogo)."""
        results = self.results.load(league.code, today)
        if not results:
            return LeagueScan([], [], 0, [], [f"{league.name}: sem resultados históricos"])
        try:
            fitted = self.model.fit(results, today)
        except ValueError:  # ex.: início de época sem jogos anteriores a hoje
            return LeagueScan([], [], 0, results, [f"{league.name}: sem jogos para estimar o modelo"])
        current = season_code(today)
        patterns = PatternAnalyzer([r for r in results if season_code(r.day) == current], results)
        events, warnings = self._events(league, now)
        names = self.matcher.resolve(league.code, [n for e in events for n in (e.home, e.away)], fitted.teams)
        best: dict[tuple[str, str], ValueBet] = {}
        fillers: dict[tuple[str, str], ValueBet] = {}
        analysed, unmatched = 0, []
        for event in events:
            home, away = names.get(event.home), names.get(event.away)
            if not home or not away:
                unmatched.append(f"{event.home} – {event.away}")
                continue
            analysed += 1
            prediction = fitted.predict(home, away)
            for pool, relaxed in ((best, False), (fillers, True)):
                bet = self.finder.best_bet(league.name, league.code, event, home, away, prediction, relaxed)
                if bet and ((home, away) not in pool or bet.edge > pool[(home, away)].edge):
                    bet.context = self._context(patterns, home, away)
                    pool[(home, away)] = bet
        if unmatched:
            warnings.append(f"{league.name}: sem dados para {', '.join(unmatched)}")
        extra = [b for key, b in fillers.items() if key not in best]
        return LeagueScan(list(best.values()), extra, analysed, results, warnings)

    def _events(self, league: League, now: datetime) -> tuple[list[OddsEvent], list[str]]:
        """Jogos com odds dentro do horizonte (das próximas horas), de todas as casas."""
        end = now + timedelta(hours=self.settings.horizon_hours)
        events, warnings = [], []
        for bookmaker in self.bookmakers:
            try:
                events += [e for e in bookmaker.fetch(league.betclic_id) if now <= e.kickoff <= end]
            except BookmakerUnavailable as exc:
                log.warning("%s", exc)
                warnings.append(f"{league.name}: odds indisponíveis ({bookmaker.name})")
        return events, warnings

    @staticmethod
    def _context(patterns: PatternAnalyzer, home: str, away: str) -> dict:
        """Padrões das duas equipas e confrontos diretos (para a análise e o relatório)."""
        context: dict = {"head_to_head": patterns.head_to_head(home, away)}
        if (home_pattern := patterns.team(home, "home")) is not None:
            context["home_team"] = home_pattern.as_dict("home")
        if (away_pattern := patterns.team(away, "away")) is not None:
            context["away_team"] = away_pattern.as_dict("away")
        return context

    def _review(self, candidates: list[ValueBet], now: datetime, limit: int) -> tuple[list[ValueBet], list[str]]:
        """Analisa as `limit` melhores candidatas com notícias e LLM; devolve-as e as retiradas (com motivo)."""
        markets = {league.code: league.news_market for league in self.settings.leagues}
        reviewed, avoided = [], []
        top = sorted(candidates, key=lambda b: b.edge, reverse=True)[:limit]
        for bet in top:
            news = self.news.for_match(bet.event.home, bet.event.away, markets.get(bet.league_code, "en-GB"), now)
            self.analyst.review(bet, news)
            if bet.verdict == "avoid":
                reason = bet.analysis or (bet.risks[0] if bet.risks else "notícias desfavoráveis")
                avoided.append(f"{bet.event.home} – {bet.event.away} ({bet.selection_label}): {reason}")
            reviewed.append(bet)
        return reviewed, avoided
