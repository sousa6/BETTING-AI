"""Execução diária do Betting-AI.

Manhã (a partir de report_hour): resultados → modelo e padrões → odds (todas as casas) e preço justo (Pinnacle) →
valor → notícias e análise → stakes → estratégia do dia → relatório. Noite (a partir de evening_report_time): liquida
as apostas do dia pelo placar e envia a performance. Cada um sai uma vez por dia; o cron externo pode acordar o bot
com a frequência que quiser.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .analyst import BetAnalyst, PerformanceAnalyst
from .bookmakers import Bookmaker, BookmakerUnavailable, OddsEvent
from .boosts import BoostSource, apply_boosts
from .config import League, Settings
from .corner_model import FittedCorners
from .corner_reference import PinnacleCorners
from .corner_screen import CornerDesk, CornerGame
from .espn_context import EspnLeagueContext
from .espn_match import EspnMatchContext
from .fatigue_source import EspnSheetSource, SheetStore
from .formations import EspnFormations
from .game_reader import GameBrief, GameReader, GameReading
from .markets import MarketBook, is_corner
from .model import FittedModel, PoissonModel, Probabilities
from .names import TeamMatcher, similarity
from .news import NewsItem, NewsSearch
from .notifier import Notifier
from .patterns import PatternAnalyzer
from .plans import PlanHistory
from .report import DayReport, EveningReport, ReportBuilder
from .results import FootballDataSource, MatchResult, season_code
from .scores import EspnScores
from .sharp import ImpliedGoals, PinnacleOdds, SharpLine
from .solution import DaySolution, SolutionPicker
from .strategy import Bet, DayPlanner, Plan, StrategyRules, leg_from_bet, safest_multiple
from .strength import ScheduleAnalyzer
from .tracker import PickHistory, StateStore, summarise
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
    high: list[ValueBet] = field(default_factory=list)
    corners: list[CornerGame] = field(default_factory=list)
    closest: list[ValueBet] = field(default_factory=list)  # a mais perto do preço justo de cada jogo (solution.py)
    unpriced: int = 0  # jogos sem preço da Pinnacle numa competição sem modelo (fora da análise)


CUP_NOTE = "Jogo de taça: conta o resultado aos 90 minutos, sem prolongamento nem penáltis."
SAME_TEAM = 0.6  # semelhança mínima dos nomes de duas casas para ser a mesma equipa
NO_MODEL_NOTE = "Liga sem histórico nos nossos dados: a probabilidade é só a da Pinnacle."


class DailyAnalysis:
    """Executa a análise do dia e envia o relatório (uma vez por dia, salvo --force)."""

    def __init__(self, settings: Settings, results: FootballDataSource, bookmakers: list[Bookmaker],
                 matcher: TeamMatcher, model: PoissonModel, finder: ValueFinder, news: NewsSearch,
                 analyst: BetAnalyst, notifier: Notifier, store: StateStore, scores: EspnScores | None = None,
                 performance: PerformanceAnalyst | None = None, formations: EspnFormations | None = None,
                 reference: PinnacleOdds | None = None, boosts: list[BoostSource] | None = None,
                 corner_reference: PinnacleCorners | None = None,
                 midweek: EspnSheetSource | None = None,
                 match_context: EspnMatchContext | None = None, reader: GameReader | None = None) -> None:
        """Liga as peças (ver main.py).

        `reference` dá o preço justo (sem ela, o valor é estimado pelo modelo); `boosts` são as fontes de odds
        aumentadas das casas (ver boosts.py); `corner_reference` dá o preço de cantos da Pinnacle para os jogos
        escolhidos (ver corner_screen.py; sem ela, os cantos ficam só como informação); `midweek` lê os jogos fora
        da liga dos últimos dias (contexto de cansaço, ver fatigue.py); `match_context` dá a forma, a tática e o
        calendário dos jogos sem histórico nos nossos dados (taças e ligas sem modelo, ver espn_match.py);
        `reader` explica como deve ser cada jogo analisado, com ou sem aposta (ver game_reader.py).
        """
        self.reader = reader
        self._games: dict[tuple[str, str, str], GameBrief] = {}  # jogos analisados nesta execução
        self._news: dict[tuple[str, str, str], list[NewsItem]] = {}
        self.match_context = match_context
        self._full_events = 0  # jogos lidos de uma casa com todos os mercados (ver DayReport.result_only)
        self.midweek = midweek
        self.reference = reference
        self.corner_reference = corner_reference
        self.corners = CornerDesk(settings, corner_reference) if settings.corners_enabled else None
        self.boosts = boosts or []
        self.formations = formations
        self.scores = scores
        self.performance = performance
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
        self.plans = PlanHistory(store.plans)
        self.builder = ReportBuilder(settings.timezone, settings.bankroll_eur, settings.stake.min_edge)

    def run(self, now: datetime, force: bool = False, persist: bool = True, mode: str | None = None,
            day: date | None = None, morning: bool = True) -> bool:
        """Corre o que for devido agora: o relatório da manhã, a performance da noite ou nada.

        Args:
            now: Momento atual (UTC, com fuso).
            force: Corre mesmo que já tenha corrido hoje ou ainda não seja a hora.
            persist: Grava o estado e regista as apostas (False no --dry-run).
            mode: "morning" ou "evening" para escolher; None = conforme a hora.
            day: Relatório para os jogos desse dia (ex.: amanhã), em vez das próximas horas; conta como o relatório
                desse dia, para a corrida automática da manhã não o repetir.
            morning: False = sem relatório da manhã automático (mode None antes da hora da noite não faz nada): o
                relatório corre à mão, e o GitHub só envia o balanço da noite.

        Returns:
            True se foi enviada alguma mensagem.
        """
        local = now.astimezone(ZoneInfo(self.settings.timezone))
        today = local.date()
        self._collect_formations(today, persist)
        hour, minute = (int(x) for x in self.settings.evening_report_time.split(":"))
        evening = (local.hour, local.minute) >= (hour, minute)
        caught_up = self._catch_up_evening(now, today, persist) if mode is None and not evening else False
        if day is not None:
            return self._morning(now, local, force, persist, day) or caught_up
        if mode == "evening" or (mode is None and evening):
            return self._evening(now, today, force, persist)
        if mode is None and not morning:
            log.info("Relatório da manhã automático desligado (--no-morning): corre à mão")
            return caught_up
        return self._morning(now, local, force, persist) or caught_up

    def _catch_up_evening(self, now: datetime, today: date, persist: bool) -> bool:
        """Envia o balanço de ontem se nenhuma execução o enviou (ex.: o cron da noite atrasou ou não correu).

        O agendamento do GitHub atrasa ou salta corridas e o cron externo pode acordar o bot só de manhã: sem isto,
        um balanço falhado nunca mais saía e as apostas ficavam por liquidar no relatório. Só envia se ontem houve
        relatório ou jogos com apostas (as mesmas regras de `_evening`), e uma vez por dia.

        Args:
            now: Momento atual (UTC, com fuso).
            today: Dia de hoje (hora local).
            persist: Grava o estado.

        Returns:
            True se foi enviado o balanço de ontem.
        """
        yesterday = today - timedelta(days=1)
        last = self.store.meta.get("last_evening")
        if last is not None and last >= yesterday.isoformat():
            return False
        log.info("Balanço de %s não enviado: a verificar se há o que enviar", yesterday)
        return self._evening(now, yesterday, False, persist)

    def _evening(self, now: datetime, today: date, force: bool, persist: bool) -> bool:
        """Liquida pelo placar as apostas dos jogos de hoje e envia a performance.

        Entram os jogos jogados hoje, sugeridos no relatório de hoje ou num anterior (ex.: um jogo das 13:00 que
        estava nas 24 h do relatório de ontem). Só envia se houve relatório hoje ou se há jogos com apostas hoje.
        """
        if not force and self.store.meta.get("last_evening") == today.isoformat():
            log.info("A performance de %s já foi enviada", today)
            return False
        picks = self.history.played_on(today, self.settings.timezone)
        if not force and not picks and self.store.meta.get("last_report") != today.isoformat():
            log.info("Performance de %s: sem relatório nem jogos com apostas hoje", today)
            return False
        if self.scores:
            log.info("%d apostas liquidadas pelo placar",
                     self.history.settle_live(self.scores, self.settings.espn_leagues, now))
        self.plans.settle(self.store.picks)
        high = [p for p in picks if p.get("high")]
        picks = [p for p in picks if not p.get("high")]
        report = EveningReport(
            today, picks, summarise(picks), summarise([p for p in picks if not p.get("filler")]),
            summarise([p for p in picks if p.get("filler")]), recent=self.history.performance(today, 30),
            overall=self.history.performance(today), high=high, plans=self.plans.for_day(today),
            plan_record=self.plans.performance(today, 30))
        if self.performance:
            report.review = self.performance.review(picks, {"day": asdict(report.day_totals),
                                                            "last_30_days": asdict(report.recent)})
        sent = self.notifier.send(self.builder.build_evening(report))
        if sent and persist:
            self.store.meta["last_evening"] = today.isoformat()
        if persist:
            self.store.save()
        return sent

    def _collect_formations(self, today: date, persist: bool) -> None:
        """Recolhe as formações em falta e completa os jogos guardados (até ao limite de pedidos de cada execução)."""
        if not self.formations:
            return
        leagues = [lg.espn_league for lg in self.settings.leagues if lg.espn_league]
        log.info("Formações: %d jogos novos", self.formations.collect(leagues, today))
        if self.formations.backfill_budget > 0:
            log.info("Formações: %d jogos completados (estatísticas e folhas)",
                     self.formations.backfill(leagues, today))
        if persist:
            self.formations.store.save()
            self._save_sheets(today)

    def _sheets(self) -> SheetStore | None:
        """Folhas de jogo guardadas (as da recolha dos jogos fora da liga ou as da recolha das formações)."""
        if self.midweek:
            return self.midweek.store
        return self.formations.sheets if self.formations else None

    def _save_sheets(self, today: date) -> None:
        """Grava as folhas de jogo (sem as que já não servem)."""
        if (sheets := self._sheets()) is not None:
            sheets.save(today)

    def _espn(self, league: League, fitted: FittedModel, results: list[MatchResult]) -> EspnLeagueContext | None:
        """Contexto da ESPN da liga (táticas e jogos a meio da semana); None sem dados ou se algo falhar."""
        if not league.espn_league or not (self.formations or self.midweek):
            return None
        try:
            return EspnLeagueContext.build(league.espn_league, league.code, fitted.teams, results, self.matcher,
                                           self.formations.store if self.formations else None, self._sheets(),
                                           self.midweek)
        except Exception:  # contexto apenas: um erro nos dados da ESPN nunca impede o relatório
            log.warning("%s: contexto da ESPN indisponível", league.name, exc_info=True)
            return None

    def _morning(self, now: datetime, local: datetime, force: bool, persist: bool, day: date | None = None) -> bool:
        """Relatório da manhã (uma vez por dia, a partir de report_hour): jogos das próximas horas ou de `day`."""
        today = local.date()
        report_day = day or today
        if day is None:
            window = (now, now + timedelta(hours=self.settings.horizon_hours))
        else:
            tz = ZoneInfo(self.settings.timezone)
            start = datetime.combine(day, datetime.min.time(), tz)
            window = (max(now, start), start + timedelta(days=1))
        if self.store.meta.get("last_report") == report_day.isoformat() and not force:
            log.info("O relatório de %s já foi enviado", report_day)
            return False
        if day is None and local.hour < self.settings.report_hour and not force:  # o cron acorda o bot a toda a hora
            log.info("Ainda não são %02d:00 em %s: a análise do dia fica para depois", self.settings.report_hour,
                     self.settings.timezone)
            return False
        if self.scores:  # apostas de dias anteriores que ficaram por liquidar à noite
            self.history.settle_live(self.scores, self.settings.espn_leagues, now)
        candidates, fillers, analysed, warnings, all_results, high, closest = [], [], 0, [], [], [], []
        corner_games: list[CornerGame] = []
        unpriced = 0
        self._games.clear()
        for league in self.settings.competitions:
            scan = self._scan(league, window, today) if league.has_model else self._scan_market(league, window)
            unpriced += scan.unpriced
            high += scan.high
            closest += scan.closest
            candidates += scan.candidates
            fillers += scan.fillers
            analysed += scan.analysed
            warnings += scan.warnings
            all_results += scan.results
            corner_games += scan.corners
        candidates, fillers, high, closest = self._corner_bets(corner_games, candidates, fillers, high, closest,
                                                               warnings)
        if persist:
            self._save_sheets(today)
        if (left := self._credits()) is not None and left < self.settings.odds_api_low_credits:
            warnings.append(f"The Odds API: restam {left} créditos este mês (cada relatório gasta 2 por liga com "
                            "jogos e 1 por jogo nos cantos da Pinnacle)")
        settled = self.history.settle(all_results)
        self.plans.settle(self.store.picks)
        log.info("CLV juntado a %d apostas", self.history.add_closing(all_results))
        log.info("%d jogos analisados, %d candidatas, %d apostas antigas liquidadas", analysed, len(candidates),
                 settled)
        readings = self._read_games(now)
        reviewed, avoided = self._review(candidates, now, self.settings.max_analyses)
        same_day = [p for p in self.store.picks if p["date"] == report_day.isoformat()]
        missing = max(0, self.finder.rules.min_picks - len(same_day) - sum(b.verdict != "avoid" for b in reviewed))
        extra, extra_avoided = self._review(fillers, now, missing + 2) if missing else ([], [])
        bets = self.finder.finalize(reviewed, extra, len(same_day), sum(p["stake"] for p in same_day))
        avoided += extra_avoided
        high_list = self._high_list(high, bets, now)
        plan, multiple = self._strategy(bets, high_list, sum(p["stake"] for p in same_day))
        self._apply_plan(bets, plan)
        solution = self._solution(bets, high_list, closest, readings, now) if not same_day else None
        if solution and solution.plan:
            plan.alternative = solution.plan
            high_list = [h for h in high_list if h is not solution.bet]
        report = DayReport(report_day, bets, analysed, len(candidates), avoided, warnings,
                           recent=self.history.performance(today, 30), overall=self.history.performance(today),
                           issued=today, whole_day=day is not None, high=high_list,
                           already=sum(not p.get("high") for p in same_day), strategy=plan, multiple=multiple,
                           min_picks=self.finder.rules.min_picks, unpriced=unpriced, readings=readings,
                           solution=solution,
                           result_only=analysed > 0 and not self._full_events,
                           corners=self.corners.summary(corner_games, sum(is_corner(b.market) for b in bets))
                           if self.corners else "")
        sent = self.notifier.send(self.builder.build(report))
        if sent and persist:
            extra_pick = [solution.bet] if solution and solution.plan else []
            self.history.record(bets + high_list + extra_pick, report_day, now)
            self.plans.record(plan, report_day, now)
            self.store.record_readings([r.as_record(report_day.isoformat()) for r in readings if r.sections])
            self.store.meta["last_report"] = report_day.isoformat()
        if persist:
            self.store.save()
        return sent

    @staticmethod
    def _apply_plan(bets: list[ValueBet], plan: Plan) -> None:
        """Uma só ordem do dia: a stake de cada aposta passa a ser a do plano, arredondada a 0,01% da banca.

        O plano pode reduzir a metade a stake de apostas de valor; sem isto, a lista, a estratégia e o registo
        mostravam números diferentes para a mesma aposta, e a avaliação não sabia qual foi a instrução. As
        múltiplas (strategy.max_legs ≥ 2) não são apostas da lista e ficam só no plano.

        Args:
            bets: Apostas da lista (alteradas no lugar).
            plan: Plano do dia (strategy.DayPlanner), com as stakes finais das simples.
        """
        final = {b.legs[0].key: b.stake for b in plan.bets if len(b.legs) == 1}
        for bet in bets:
            key = f"{bet.league_code}|{bet.home}|{bet.away}|{bet.market}|{bet.selection}"
            bet.stake = round(final.get(key, bet.stake), 4)

    def _strategy(self, bets: list[ValueBet], high: list[ValueBet], already_stake: float) -> tuple[Plan, Bet | None]:
        """Plano do dia (as apostas com stake da lista) e a múltipla mais provável, para comparar.

        A exposição do dia desconta o que já foi apostado noutro relatório do mesmo dia; a aposta máxima de um boost
        passa a fração da banca (sem banca, não há limite em fração).
        """
        stake, strategy = self.finder.rules, self.settings.strategy
        rules = StrategyRules(
            max_stake=stake.max_stake, max_daily_exposure=max(0.0, stake.max_daily_exposure - already_stake),
            kelly_fraction=stake.kelly_fraction, min_stake=stake.filler_stake, min_combo_edge=strategy.min_combo_edge,
            max_legs=strategy.max_legs, max_combo_odds=strategy.max_combo_odds,
            max_reallocate=strategy.max_reallocate, ev_share=strategy.ev_share, fun_stake=strategy.fun_stake,
            fun_min_probability=strategy.fun_min_probability)
        legs = [leg_from_bet(b, self.settings.bankroll_eur) for b in bets + high]
        plan = DayPlanner(rules).plan(legs, self.settings.bankroll_eur)
        return plan, safest_multiple(legs) if strategy.compare_multiple else None

    def _solution(self, bets: list[ValueBet], high: list[ValueBet], closest: list[ValueBet],
                  readings: list[GameReading], now: datetime) -> DaySolution | None:
        """Solução do dia (ver solution.py): a melhor aposta da lista ou, sem ela, a mais perto do preço justo,
        desempatada pela leitura tática. As candidatas sem análise passam pelas notícias antes de serem escolhidas."""
        strategy = self.settings.strategy
        picker = SolutionPicker(strategy.solution_stake, strategy.solution_lean_bonus, strategy.solution_reviews,
                                review=lambda bet: self._review([bet], now, 1), min_odds=strategy.solution_min_odds,
                                bankroll=self.settings.bankroll_eur)
        pool = {(b.league_code, b.home, b.away, b.market, b.selection): b for b in closest}
        pool.update({(b.league_code, b.home, b.away, b.market, b.selection): b for b in high})  # já analisadas
        return picker.pick(bets, list(pool.values()), readings)

    def _high_list(self, high: list[ValueBet], bets: list[ValueBet], now: datetime) -> list[ValueBet]:
        """Lista "alta probabilidade": jogos sem aposta com valor, por valor esperado, analisados pelo LLM."""
        taken = {(b.league_code, b.home, b.away) for b in bets}
        pool = sorted((h for h in high if (h.league_code, h.home, h.away) not in taken), key=lambda h: h.edge,
                      reverse=True)
        limit = self.finder.rules.high_probability_max
        reviewed, _ = self._review(pool, now, limit + 2)
        return [h for h in reviewed if h.verdict != "avoid"][:limit]

    def _scan(self, league: League, window: tuple[datetime, datetime], today: date) -> LeagueScan:
        """Modelo, padrões e odds de uma liga; devolve as apostas com valor (a melhor por jogo)."""
        results = self.results.load(league.code, today)
        if not results:
            return LeagueScan([], [], 0, [], [f"{league.name}: sem resultados históricos"])
        try:
            fitted = self.model.fit(results, today)
        except ValueError:  # ex.: início de época sem jogos anteriores a hoje
            return LeagueScan([], [], 0, results, [f"{league.name}: sem jogos para estimar o modelo"])
        current = season_code(today)
        season = [r for r in results if season_code(r.day) == current]
        patterns, schedule = PatternAnalyzer(season, results), ScheduleAnalyzer(season, fitted)
        corner_fit = self.corners.fit(results, today) if self.corners else None
        corner_games: dict[tuple[str, str], CornerGame] = {}
        events, warnings = self._events(league, window)
        lines = self._reference_lines(league, window, warnings) if events else []  # sem jogos, não gasta créditos
        names = self._names(league, events, lines, fitted.teams)
        espn = self._espn(league, fitted, results) if events else None
        if espn:  # jogos fora da liga dos últimos dias das equipas que vão jogar (contexto de cansaço)
            self._refresh_midweek(espn, league, {n for e in events for n in (names.get(e.home), names.get(e.away))
                                                 if n}, today)
        implied = ImpliedGoals(ImpliedGoals.RHO, fitted.half_time_share, fitted.max_goals)
        best: dict[tuple[str, str], ValueBet] = {}
        fillers: dict[tuple[str, str], ValueBet] = {}
        high: dict[tuple[str, str], ValueBet] = {}
        closest: dict[tuple[str, str], ValueBet] = {}
        offers: dict[tuple[str, str], list[OddsEvent]] = {}
        references: dict[tuple[str, str], Probabilities | None] = {}
        unmatched = []
        # um jogo já sugerido não volta a entrar (as janelas de 24 h de relatórios seguidos sobrepõem-se); compara
        # pelos nomes dos dados, iguais seja qual for a fonte das odds (Betclic, Betano, The Odds API…)
        picked = {(p["league"], p["home"], p["away"], p["kickoff"][:10]) for p in self.store.picks}
        for event in events:
            home, away = names.get(event.home), names.get(event.away)
            if not home or not away:
                unmatched.append(f"{event.home} – {event.away}")
                continue
            if (league.code, home, away, event.kickoff.date().isoformat()) in picked:
                continue
            key = (home, away)
            offers.setdefault(key, []).append(event)
            prediction = fitted.predict(home, away)
            if key not in references:
                line = self._match_line(lines, names, home, away, event.kickoff)
                references[key] = implied.probabilities(line, (prediction.expected_home, prediction.expected_away)) \
                    if line else None
            if event.boosted and references[key] is None:
                continue  # um boost só conta com o preço justo da Pinnacle
            reference, books = references[key], self._books(event)
            context = self._context(patterns, schedule, home, away) | self._espn_blocks(espn, event, home, away)
            prediction, books = self._add_corners(corner_fit, league, event, home, away, prediction, reference, books,
                                                  context, self._match_line(lines, names, home, away, event.kickoff),
                                                  corner_games)
            self._note_game(GameBrief(league, event, home, away, reference, context))
            if (likely := self.finder.high_probability(league.name, league.code, event, home, away, prediction,
                                                       books, reference)) is not None:
                self._keep(high, key, likely, context)
            if (near := self.finder.closest(league.name, league.code, event, home, away, prediction, books,
                                            reference, *self._solution_limits)) is not None:
                self._keep(closest, key, near, context)
            for pool, relaxed in ((best, False), (fillers, True)):
                bet = self.finder.best_bet(league.name, league.code, event, home, away, prediction, relaxed, books,
                                           reference)
                if bet:
                    self._keep(pool, key, bet, context)
        if unmatched:
            warnings.append(f"{league.name}: sem dados para {', '.join(sorted(set(unmatched)))}")
        if lines and (missing := [k for k, ref in references.items() if ref is None]):
            warnings.append(f"{league.name}: sem odds da Pinnacle para {len(missing)} jogo(s) (valor estimado pelo "
                            "modelo)")
        for pool in (best, fillers, high, closest):
            for key, bet in pool.items():
                bet.alternatives = self._alternatives(bet, offers.get(key, []))
        extra = [b for key, b in fillers.items() if key not in best]
        return LeagueScan(list(best.values()), extra, len(offers), results, warnings, list(high.values()),
                          list(corner_games.values()), list(closest.values()))

    def _scan_market(self, league: League, window: tuple[datetime, datetime]) -> LeagueScan:
        """Apostas de uma competição sem modelo (taça ou liga sem histórico), medidas só contra a Pinnacle.

        Entram os mesmos mercados dos campeonatos, com as mesmas exigências, menos os cantos (que precisam do
        modelo). Os golos da 1.ª parte usam a fração média dos campeonatos. As equipas ficam com os nomes da
        Pinnacle. Um jogo sem preço dela é só contado (LeagueScan.unpriced): sem ele não se sabe se a odd tem valor.
        """
        sport = league.odds_api_sport
        if sport and self.reference and not self.reference.has_games(sport, *window):
            return LeagueScan([], [], 0, [], [])
        events, warnings = self._events(league, window)
        if not sport:  # só se contam os jogos: uma casa que falhe não muda as apostas do dia
            warnings = []
        lines = self._reference_lines(league, window, []) if events else []
        teams = sorted({name for line in lines for name in (line.home, line.away)})
        names = self._names(league, events, lines, teams) if lines else {}
        implied = ImpliedGoals(ImpliedGoals.RHO, (0.445, 0.445))
        context = {"cup": {"note": CUP_NOTE}} if league.cup else {"no_model": {"note": NO_MODEL_NOTE}}
        picked = {(p["league"], p["home"], p["away"], p["kickoff"][:10]) for p in self.store.picks}
        pools: tuple[dict, dict, dict, dict] = ({}, {}, {}, {})  # valor, complemento, alta probabilidade, solução
        best, fillers, high, closest = pools
        offers: dict[tuple[str, str], list[OddsEvent]] = {}
        references: dict[tuple[str, str], Probabilities] = {}
        unpriced: dict[str, set[tuple[datetime, str]]] = {}
        for event in events:
            home, away = names.get(event.home), names.get(event.away)
            line = self._match_line(lines, names, home, away, event.kickoff) if home and away else None
            if line is None:
                if not event.boosted:
                    unpriced.setdefault(event.bookmaker, set()).add((event.kickoff, event.home))
                    self._note_game(GameBrief(league, event, event.home, event.away, None, dict(context)))
                continue
            if (league.code, home, away, event.kickoff.date().isoformat()) in picked:
                continue
            key = (home, away)
            offers.setdefault(key, []).append(event)
            reference = references.setdefault(key, implied.probabilities(line))
            self._note_game(GameBrief(league, event, home, away, reference, dict(context)))
            books = self._books(event)
            args = (league.name, league.code, event, home, away, reference)
            found = (self.finder.best_bet(*args, False, books, reference),
                     self.finder.best_bet(*args, True, books, reference),
                     self.finder.high_probability(*args, books, reference),
                     self.finder.closest(*args, books, reference, *self._solution_limits))
            for pool, bet in zip(pools, found, strict=True):
                if bet:
                    bet.prediction = None  # a "previsão" é a da própria Pinnacle: não há modelo para mostrar
                    self._keep(pool, key, bet, dict(context))
        for pool in pools:
            for key, bet in pool.items():
                bet.alternatives = self._alternatives(bet, offers.get(key, []))
        missing = max((len(games) for games in unpriced.values()), default=0)  # a casa com mais jogos por avaliar
        if missing:
            warnings.append(f"{league.name}: {missing} jogo(s) sem preço da Pinnacle (sem ele, não há aposta)")
        return LeagueScan(list(best.values()), [b for key, b in fillers.items() if key not in best], len(offers), [],
                          warnings, list(high.values()), unpriced=missing, closest=list(closest.values()))

    def _add_corners(self, fitted: FittedCorners | None, league: League, event: OddsEvent, home: str, away: str,
                     prediction: Probabilities, reference: Probabilities | None, books: list[MarketBook],
                     context: dict, sharp: SharpLine | None,
                     games: dict[tuple[str, str], CornerGame]) -> tuple[Probabilities, list[MarketBook]]:
        """Cantos do jogo (ver corner_screen.py): junta a previsão de cantos às probabilidades e os livros de cantos
        da casa aos outros mercados, põe context["corners"] e guarda o jogo para a escolha da Pinnacle.

        Sem modelo de cantos (desligado, ou liga sem jogos com cantos e odds de fecho) ou numa cópia com boost, não
        muda nada. Sem o preço de cantos da Pinnacle as seleções de cantos não passam a apostas (ver value.py).
        """
        if self.corners is None or fitted is None or event.boosted:
            return prediction, books
        corner_books = [book for bookmaker in self.bookmakers for book in bookmaker.corner_markets(event)]
        game = self.corners.prepare(fitted, league, event, home, away, prediction, reference, corner_books, context,
                                    sharp.event_id if sharp else None, games.get((home, away)))
        games[(home, away)] = game
        context["corners"] = game.info
        return game.prediction, books + corner_books

    def _corner_bets(self, games: list[CornerGame], candidates: list[ValueBet], fillers: list[ValueBet],
                     high: list[ValueBet], closest: list[ValueBet], warnings: list[str]
                     ) -> tuple[list[ValueBet], list[ValueBet], list[ValueBet], list[ValueBet]]:
        """Pede os cantos da Pinnacle para os jogos escolhidos da execução e volta a avaliar esses jogos.

        A melhor aposta de cada jogo com o preço de cantos (de qualquer mercado) fica no lugar da que havia se tiver
        mais valor (uma aposta por jogo); um jogo que passa a ter aposta de valor deixa de ter a de complemento.
        """
        if self.corners is None:
            return candidates, fillers, high, closest
        for game, reference in self.corners.price(games, self._credits, warnings):
            league, args = game.league, (game.event, game.home, game.away, game.prediction)
            candidates = self._merge(candidates, self.finder.best_bet(
                league.name, league.code, *args, False, game.books, reference), game.context)
            fillers = self._merge(fillers, self.finder.best_bet(
                league.name, league.code, *args, True, game.books, reference), game.context)
            high = self._merge(high, self.finder.high_probability(
                league.name, league.code, *args, game.books, reference), game.context)
            closest = self._merge(closest, self.finder.closest(
                league.name, league.code, *args, game.books, reference, *self._solution_limits), game.context)
        taken = {(b.league_code, b.home, b.away) for b in candidates}
        return candidates, [b for b in fillers if (b.league_code, b.home, b.away) not in taken], high, closest

    @property
    def _solution_limits(self) -> tuple[float, float]:
        """Hipótese e odd mínimas das candidatas à solução do dia (config.yaml, strategy.solution_*)."""
        return self.settings.strategy.solution_min_probability, self.settings.strategy.solution_min_odds

    @staticmethod
    def _merge(pool: list[ValueBet], bet: ValueBet | None, context: dict) -> list[ValueBet]:
        """A aposta entra no lugar da do mesmo jogo, se tiver mais valor (ou se o jogo não tinha nenhuma)."""
        if bet is None:
            return pool
        key = (bet.league_code, bet.home, bet.away)
        if any((b.league_code, b.home, b.away) == key and b.edge >= bet.edge for b in pool):
            return pool
        bet.context = context
        return [b for b in pool if (b.league_code, b.home, b.away) != key] + [bet]

    def _credits(self) -> int | None:
        """Créditos da The Odds API que restam: o valor mais baixo conhecido nesta execução (None se nenhum)."""
        known = [source.remaining for source in (self.reference, self.corner_reference)
                 if source is not None and source.remaining is not None]
        return min(known, default=None)

    def _names(self, league: League, events: list[OddsEvent], lines: list[SharpLine],
               teams: list[str]) -> dict[str, str]:
        """Nomes de cada fonte (cada casa e a referência) → nomes dos dados.

        Cada fonte é traduzida à parte: dentro de uma fonte, dois nomes nunca dão a mesma equipa, mas fontes diferentes
        dão ("Alavés" na Betclic e "Deportivo Alavés" na Betano são a mesma equipa dos dados).
        """
        groups: dict[str, list[str]] = {}
        for event in events:
            groups.setdefault(event.bookmaker, []).extend((event.home, event.away))
        groups["referência"] = [n for line in lines for n in (line.home, line.away)]
        names: dict[str, str] = {}
        for group in groups.values():
            if group:
                names |= self.matcher.resolve(league.code, group, teams)
        return names

    @staticmethod
    def _keep(pool: dict[tuple[str, str], ValueBet], key: tuple[str, str], bet: ValueBet, context: dict) -> None:
        """Guarda a aposta se for a primeira do jogo ou tiver mais valor do que a guardada (ex.: noutra casa)."""
        if key not in pool or bet.edge > pool[key].edge:
            bet.context = context
            pool[key] = bet

    @staticmethod
    def _alternatives(bet: ValueBet, events: list[OddsEvent]) -> dict[str, float]:
        """Odd da mesma seleção do resultado final nas outras casas (para o relatório comparar)."""
        if bet.market != "1x2":
            return {}
        return {e.bookmaker: e.odds[bet.selection] for e in events
                if e.bookmaker != bet.event.bookmaker and not e.boosted}

    def _reference_lines(self, league: League, window: tuple[datetime, datetime],
                         warnings: list[str]) -> list[SharpLine]:
        """Preços da Pinnacle dos jogos da janela (vazio sem fonte, sem chave da liga ou se falhar)."""
        if not self.reference or not league.odds_api_sport:
            return []
        start, end = window
        # a idade da cache conta-se pelo relógio (não pelo início da janela: com --day seria o dia do relatório)
        lines = [line for line in self.reference.fetch(league.odds_api_sport)
                 if start - timedelta(hours=6) <= line.kickoff <= end + timedelta(hours=6)]
        if not lines:
            warnings.append(f"{league.name}: sem odds da Pinnacle (valor estimado pelo modelo)")
        return lines

    @staticmethod
    def _match_line(lines: list[SharpLine], names: dict[str, str], home: str, away: str,
                    kickoff: datetime) -> SharpLine | None:
        """O jogo da referência com as mesmas equipas (nomes dos dados) e início a menos de 6 h."""
        found = [line for line in lines if names.get(line.home) == home and names.get(line.away) == away
                 and abs((line.kickoff - kickoff).total_seconds()) < 6 * 3600]
        return min(found, key=lambda line: abs((line.kickoff - kickoff).total_seconds()), default=None)

    def _books(self, event: OddsEvent) -> list[MarketBook]:
        """Outros mercados do jogo (handicap, intervalo, golos, ambas marcam), da casa de onde vieram as odds.

        As cópias com boost só têm o resultado final (os outros mercados já entram com o jogo original).
        """
        if event.boosted:
            return []
        return [book for bookmaker in self.bookmakers for book in bookmaker.markets(event)]

    def _events(self, league: League, window: tuple[datetime, datetime]) -> tuple[list[OddsEvent], list[str]]:
        """Jogos com odds dentro da janela, de todas as casas."""
        start, end = window
        events, warnings = [], []
        for bookmaker in self.bookmakers:
            if not bookmaker.covers(league.key):
                continue
            try:
                found = [e for e in bookmaker.fetch(league.key) if start <= e.kickoff <= end]
                events += found
                self._full_events += sum(not e.result_only for e in found)
            except BookmakerUnavailable as exc:
                log.warning("%s", exc)
                warnings.append(f"{league.name}: odds indisponíveis ({bookmaker.name})")
        return events + apply_boosts(events, [boost for source in self.boosts for boost in source.fetch()]), warnings

    @staticmethod
    def _refresh_midweek(espn: EspnLeagueContext, league: League, teams: set[str], today: date) -> None:
        """Lê na ESPN os jogos fora da liga dos últimos dias destas equipas (sem dados, não há factos de cansaço)."""
        try:
            log.info("%s: %d jogos fora da liga lidos", league.name, espn.refresh(teams, today))
        except Exception:  # contexto apenas: nunca impede o relatório
            log.warning("%s: jogos fora da liga indisponíveis", league.name, exc_info=True)

    @staticmethod
    def _espn_blocks(espn: EspnLeagueContext | None, event: OddsEvent, home: str, away: str) -> dict:
        """Táticas e jogos a meio da semana do jogo (só contexto; vazio sem dados ou se algo falhar)."""
        if espn is None:
            return {}
        try:
            return espn.blocks(home, away, event.home, event.away, event.kickoff)
        except Exception:  # contexto apenas: nunca impede a análise do jogo
            log.warning("Contexto da ESPN indisponível para %s – %s", home, away, exc_info=True)
            return {}

    @staticmethod
    def _context(patterns: PatternAnalyzer, schedule: ScheduleAnalyzer, home: str, away: str) -> dict:
        """Padrões das duas equipas, nível dos adversários e confrontos diretos (análise e relatório)."""
        context: dict = {"head_to_head": patterns.head_to_head(home, away)}
        for key, team, venue in (("home_team", home, "home"), ("away_team", away, "away")):
            if (pattern := patterns.team(team, venue)) is None:
                continue
            context[key] = pattern.as_dict(venue) | {"level": schedule.level(team)}
            if (summary := schedule.summary(team)) is not None:
                context[key] |= summary.as_dict(venue)
        return context

    def _review(self, candidates: list[ValueBet], now: datetime, limit: int) -> tuple[list[ValueBet], list[str]]:
        """Analisa as `limit` melhores candidatas com notícias e LLM; devolve-as e as retiradas (com motivo)."""
        leagues = {league.code: league for league in self.settings.competitions}
        reviewed, avoided = [], []
        top = sorted(candidates, key=lambda b: b.edge, reverse=True)[:limit]
        for bet in top:
            league = leagues.get(bet.league_code)
            home, away = self._complete_context(bet, league)
            news = self._match_news(home, away, league, now)
            self.analyst.review(bet, news)
            if bet.verdict == "avoid":
                reason = " · ".join(bet.risks) or "notícias desfavoráveis"  # curto: os riscos, não o porquê
                avoided.append(f"{bet.event.home} – {bet.event.away} ({bet.selection_label}): {reason}")
            reviewed.append(bet)
        return reviewed, avoided

    def _note_game(self, brief: GameBrief) -> None:
        """Guarda o jogo para a leitura e junta-lhe as odds de cada casa.

        Sem preço da Pinnacle os nomes são os de cada casa ("SC Braga", "Braga"): é o mesmo jogo se a hora for a mesma e
        os nomes das duas equipas forem parecidos.
        """
        known = self._games.get(brief.key)
        if known is None and brief.reference is None:
            known = next((g for g in self._games.values() if g.league == brief.league and g.reference is None
                          and g.event.kickoff == brief.event.kickoff
                          and min(similarity(g.home, brief.home), similarity(g.away, brief.away)) >= SAME_TEAM), None)
        if known is None:
            known = self._games[brief.key] = brief
        if not brief.event.boosted:
            known.offers.append(brief.event)

    def _match_news(self, home: str, away: str, league: League | None, now: datetime) -> list[NewsItem]:
        """Notícias do jogo, pedidas uma só vez por execução (servem a leitura do jogo e a análise da aposta)."""
        market = league.news_market if league else "en-GB"
        key = (home, away, market)
        if key not in self._news:
            self._news[key] = self.news.for_match(home, away, market, now)
        return self._news[key]

    def _read_games(self, now: datetime) -> list[GameReading]:
        """Leitura de todos os jogos analisados, por hora de início: estilo, encaixe, jogadores e notícias.

        Os dados juntam-se um jogo de cada vez (respeita o intervalo entre pedidos); só o LLM corre em paralelo.
        """
        if self.reader is None or not self._games:
            return []
        briefs = sorted(self._games.values(), key=lambda b: (b.event.kickoff, b.home))
        if len(briefs) > (limit := self.settings.readings_max_games):
            log.warning("Leitura dos jogos: só os primeiros %d de %d", limit, len(briefs))
            briefs = briefs[:limit]
        for brief in briefs:
            home, away = self._complete_context(brief, brief.league)
            brief.news = self._match_news(home, away, brief.league, now)
        readings = self.reader.read_all(briefs)
        log.info("Leitura feita a %d de %d jogos", sum(bool(r.sections) for r in readings), len(self._games))
        return readings

    def _complete_context(self, bet: ValueBet | GameBrief, league: League | None) -> tuple[str, str]:
        """Junta à aposta (ou ao jogo) o contexto da ESPN que os nossos dados não têm; devolve os nomes das notícias.

        Os blocos que já existem (dos dados da liga) prevalecem. Os nomes da ESPN são os que a imprensa usa ("Bologna"
        e não "Bolonha"); sem o jogo na ESPN, ficam os da casa de apostas.
        """
        names = bet.event.home, bet.event.away
        if self.match_context is None or league is None or not league.espn_league:
            return names
        fixture = self.match_context.find(league.espn_league, bet.event.kickoff, [names[0], bet.home],
                                          [names[1], bet.away])
        if fixture is None:
            return names
        if not (bet.context.get("home_team") and bet.context.get("away_team")):
            blocks = self.match_context.blocks(league.espn_league, fixture, bet.event.kickoff, *names)
            bet.context = blocks | {k: v for k, v in bet.context.items() if v}
        if style := self.match_context.style(fixture, bet.event.kickoff, *names):
            bet.context = bet.context | {"style": style}
        return fixture.home, fixture.away
