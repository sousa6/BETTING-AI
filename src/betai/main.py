"""Ponto de entrada: python -m betai.main [--dry-run] [--force] [--test-telegram]."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from .analyst import BetAnalyst, PerformanceAnalyst
from .bookmakers import Betano, Betclic, Bookmaker, FallbackBookmaker, TheOddsApi
from .boosts import BetanoBoosts, BetclicBoosts
from .config import load_settings
from .corner_reference import PinnacleCorners
from .espn import EspnClient
from .espn_match import EspnMatchContext
from .fatigue_source import EspnSheetSource, SheetStore
from .formations import EspnFormations, FormationStore
from .game_reader import GameReader
from .http import make_session
from .llm import LLMClient
from .model import PoissonModel
from .names import TeamMatcher
from .news import NewsSearch
from .notifier import ConsoleNotifier, Notifier, TelegramNotifier
from .pipeline import DailyAnalysis
from .results import FootballDataSource
from .scores import EspnScores
from .sharp import PinnacleOdds
from .tracker import StateStore
from .value import ValueFinder

ROOT = Path(__file__).resolve().parents[2]
log = logging.getLogger("betai")


def main(argv: list[str] | None = None) -> int:
    """Lê os argumentos, monta as peças e corre a análise do dia."""
    parser = argparse.ArgumentParser(description="Análise diária de apostas desportivas")
    parser.add_argument("--dry-run", action="store_true", help="mostra o relatório na consola e não grava nada")
    parser.add_argument("--force", action="store_true", help="envia mesmo que já tenha enviado hoje ou antes da hora")
    parser.add_argument("--evening", action="store_true", help="envia já a performance do dia")
    parser.add_argument("--morning", action="store_true", help="envia já o relatório da manhã")
    parser.add_argument("--no-morning", action="store_true",
                        help="sem relatório da manhã automático (só o balanço da noite; o relatório corre à mão)")
    parser.add_argument("--day", help="relatório para os jogos desse dia: 'tomorrow' ou AAAA-MM-DD (já, uma vez)")
    parser.add_argument("--test-telegram", action="store_true", help="envia uma mensagem de teste e termina")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    settings = load_settings(ROOT)
    session = make_session()
    notifier: Notifier
    if args.dry_run:
        notifier = ConsoleNotifier()
    elif settings.telegram_token and settings.telegram_chat_id:
        notifier = TelegramNotifier(settings.telegram_token, settings.telegram_chat_id, session)
    else:
        log.error("Faltam TELEGRAM_BOT_TOKEN e/ou TELEGRAM_CHAT_ID (ou usa --dry-run)")
        return 2
    if args.test_telegram:
        return 0 if notifier.send(["🎯 Betting-AI: teste de ligação ✅"]) else 1
    if not settings.llm_api_key:
        log.error("Falta LLM_API_KEY")
        return 2

    llm = LLMClient(settings.llm_api_key, settings.llm_model, settings.llm_base_url,
                    reasoning_effort=settings.llm_reasoning_effort)
    store = StateStore(settings.state_path)
    sources: list[Bookmaker] = [Betclic(session)]
    if settings.odds_api_key:  # a Betclic recusa os servidores do GitHub: a The Odds API é a alternativa
        sports = {lg.betclic_id: lg.odds_api_sport for lg in settings.competitions if lg.odds_api_sport}
        sources.append(TheOddsApi(session, settings.odds_api_key, sports))
    else:
        log.info("Sem ODDS_API_KEY: só a leitura direta da Betclic, sem o preço justo da Pinnacle")
    bookmakers: list[Bookmaker] = [FallbackBookmaker(sources)]
    if betano := {lg.betclic_id: lg.betano_path for lg in settings.competitions if lg.betano_path}:
        bookmakers.append(Betano(session, betano))
    boosts = [BetclicBoosts(session)] + ([BetanoBoosts(session)] if betano else [])
    m = settings.model
    espn, sheets = EspnClient(session), SheetStore(settings.fatigue_sheets_path)
    analysis = DailyAnalysis(
        settings=settings,
        results=FootballDataSource(session, m.seasons_back),
        bookmakers=bookmakers,
        reference=PinnacleOdds(session, settings.odds_api_key, settings.odds_cache_path)
        if settings.odds_api_key else None,
        # 1 crédito por jogo: nunca num --dry-run (os cantos ficam só como informação, sem aposta)
        corner_reference=PinnacleCorners(session, settings.odds_api_key, settings.odds_cache_path)
        if settings.odds_api_key and settings.corners_enabled and not args.dry_run else None,
        boosts=boosts,
        matcher=TeamMatcher(store.team_names, llm),
        model=PoissonModel(m.half_life_days, m.xg_weight, m.prior_matches, m.rho),
        finder=ValueFinder(settings.stake, settings.bankroll_eur),
        news=NewsSearch(session, settings.news_max_age_hours),
        analyst=BetAnalyst(llm, settings.stake.min_edge),
        notifier=notifier,
        store=store,
        scores=EspnScores(session),
        performance=PerformanceAnalyst(llm),
        formations=EspnFormations(session, FormationStore(settings.formations_path), settings.formations_budget,
                                  sheets=sheets, backfill_budget=settings.espn_backfill_budget, client=espn),
        midweek=EspnSheetSource(espn, sheets),
        match_context=EspnMatchContext(espn, budget=settings.espn_context_budget),
        reader=GameReader(llm, settings.readings_workers) if settings.readings_enabled else None,
    )
    mode = "evening" if args.evening else "morning" if args.morning else None
    now = datetime.now(UTC)
    day = None
    if args.day:
        local_today = now.astimezone(ZoneInfo(settings.timezone)).date()
        day = local_today + timedelta(days=1) if args.day == "tomorrow" else date.fromisoformat(args.day)
    analysis.run(now, force=args.force or args.dry_run or mode is not None, persist=not args.dry_run,
                 mode=mode, day=day, morning=not args.no_morning)
    return 0


if __name__ == "__main__":
    sys.exit(main())
