"""Configuração do Betting-AI: config.yaml (regras e ligas) + variáveis de ambiente (segredos)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class League:
    """Uma competição acompanhada: uma liga ou uma taça (`cup`).

    Sem histórico no football-data (taças e algumas ligas, como a saudita) não há modelo (`has_model` False): as
    apostas medem-se só contra os preços da Pinnacle (ver DailyAnalysis._scan_market).

    Attributes:
        name: Nome legível ("Liga Portugal").
        code: Código da divisão no football-data.co.uk ("P1", "E0"); sem modelo, um código próprio ("ES-TACA").
        betclic_id: Identificador da competição na Betclic (o número no fim do URL, "c32" → 32); None se a
            Betclic não tiver a liga: só contam as outras casas.
        news_market: Edição do Bing News para as notícias dos jogos ("pt-PT", "en-GB").
        odds_api_sport: Chave da liga na The Odds API ("soccer_epl"), usada quando a Betclic recusa a leitura.
        espn_league: Liga no placar da ESPN ("eng.1"), para os resultados do próprio dia.
        betano_path: Caminho da liga na Betano, depois de /sport/futebol/ ("portugal/primeira-liga/17083").
        cup: True numa taça (ou competição europeia): o resultado que conta é o dos 90 minutos.
        history: False num campeonato sem histórico para o modelo (ver has_model). Sem modelo e sem
            odds_api_sport não há preço da Pinnacle: os jogos só são contados no relatório, nunca dão apostas.
    """

    name: str
    code: str
    betclic_id: int | None
    news_market: str = "en-GB"
    odds_api_sport: str | None = None
    espn_league: str | None = None
    betano_path: str | None = None
    cup: bool = False
    history: bool = True

    @property
    def key(self) -> int:
        """Número da liga para as casas: o da Betclic ou, sem ele, o da Betano em negativo (ver Bookmaker.covers)."""
        if self.betclic_id is not None:
            return self.betclic_id
        number = re.search(r"/(\d+)\w*$", self.betano_path or "")
        if number is None:
            raise ValueError(f"{self.name}: falta o betclic_id ou o betano_path no config.yaml")
        return -int(number.group(1))

    @property
    def has_model(self) -> bool:
        """Se há histórico para o modelo de golos (nunca numa taça)."""
        return self.history and not self.cup

    @classmethod
    def from_config(cls, raw: dict, cup: bool = False, history: bool = True) -> League:
        """Cria a competição a partir da sua entrada no config.yaml (secção leagues, market_leagues ou cups)."""
        betclic_id = raw.get("betclic_id")
        return cls(str(raw["name"]), str(raw["code"]), None if betclic_id is None else int(betclic_id),
                   str(raw.get("news_market", "en-GB")),
                   raw.get("odds_api_sport"), raw.get("espn_league"), raw.get("betano_path"), cup,
                   history)


@dataclass(frozen=True)
class ModelSettings:
    """Parâmetros do modelo de golos (ver model.py)."""

    half_life_days: float = 120.0
    xg_weight: float = 0.4
    prior_matches: float = 4.0
    rho: float = -0.08
    seasons_back: int = 1


@dataclass(frozen=True)
class StakeSettings:
    """Regras de valor e de gestão da banca (ver value.py)."""

    model_weight: float = 0.5
    min_edge: float = 0.02
    min_odds: float = 1.4
    max_odds: float = 5.0
    min_probability: float = 0.2
    max_disagreement: float = 0.15
    kelly_fraction: float = 0.25
    max_stake: float = 0.03
    max_daily_exposure: float = 0.10
    max_picks: int = 10
    caution_factor: float = 0.5
    min_picks: int = 3
    filler_stake: float = 0.005
    high_probability: float = 0.60
    high_probability_min_odds: float = 1.45
    high_probability_max: int = 5
    derived_min_edge: float = 0.05
    derived_max_edge: float = 0.15
    derived_max_favourite: float = 0.60
    derived_max_line_distance: float = 1.0
    combo_min_edge: float = 0.08
    corners_min_edge: float = 0.03
    fillers_staked: bool = True


@dataclass(frozen=True)
class StrategySettings:
    """Regras da estratégia do dia (ver strategy.py); as stakes e os limites vêm de StakeSettings."""

    max_legs: int = 1
    ev_share: float = 0.25
    min_combo_edge: float = 0.04
    max_combo_odds: float = 10.0
    max_reallocate: int = 6
    fun_stake: float = 0.005
    fun_min_probability: float = 0.5
    compare_multiple: bool = True
    solution_stake: float = 0.005
    solution_min_probability: float = 0.5
    solution_min_odds: float = 1.3
    solution_lean_bonus: float = 0.01
    solution_reviews: int = 3


@dataclass(frozen=True)
class Settings:
    """Toda a configuração de uma execução.

    `leagues` são os campeonatos com modelo; `market_leagues` (campeonatos) e `cups` (taças) só têm o preço da
    Pinnacle; `competitions` junta-os.

    Cantos (ver corner_screen.py): corners_enabled liga a leitura dos cantos da Betclic e o modelo de cantos;
    corners_reference_games é o máximo de jogos por execução em que se pede o preço de cantos da Pinnacle (os de
    maior valor aparente, se for ≥ corners_screen_edge), com os mercados corners_reference_markets da The Odds API
    (1 crédito cada por jogo). O valor mínimo das apostas de cantos é stake.corners_min_edge.
    """

    leagues: tuple[League, ...]
    model: ModelSettings
    stake: StakeSettings
    strategy: StrategySettings = StrategySettings()
    horizon_hours: int = 24
    report_hour: int = 9
    evening_report_time: str = "23:30"
    timezone: str = "Europe/Lisbon"
    bankroll_eur: float | None = None
    max_analyses: int = 13
    news_max_age_hours: int = 72
    llm_model: str = "gpt-4o-mini"
    llm_reasoning_effort: str | None = None
    state_path: Path = Path("state/state.json")
    formations_path: Path = Path("state/formations.json")
    formations_budget: int = 600
    espn_backfill_budget: int = 300
    fatigue_sheets_path: Path = Path("state/fatigue_sheets.json")
    odds_cache_path: Path = Path("state/odds_cache.json")
    odds_api_low_credits: int = 60
    corners_enabled: bool = True
    corners_reference_games: int = 3
    corners_reference_markets: tuple[str, ...] = ("alternate_totals_corners",)
    corners_screen_edge: float = 0.0
    readings_enabled: bool = True
    readings_max_games: int = 60
    readings_workers: int = 8
    espn_context_budget: int = 1000
    telegram_token: str | None = field(default=None, repr=False)
    telegram_chat_id: str | None = None
    llm_api_key: str | None = field(default=None, repr=False)
    llm_base_url: str | None = None
    odds_api_key: str | None = field(default=None, repr=False)
    cups: tuple[League, ...] = ()
    market_leagues: tuple[League, ...] = ()

    @property
    def competitions(self) -> tuple[League, ...]:
        """Campeonatos (com e sem modelo) e taças, por esta ordem."""
        return self.leagues + self.market_leagues + self.cups

    @property
    def espn_leagues(self) -> dict[str, str]:
        """Código de cada competição → a sua liga no placar da ESPN (para liquidar as apostas)."""
        return {c.code: c.espn_league for c in self.competitions if c.espn_league}


def load_dotenv(path: Path) -> None:
    """Carrega um ficheiro .env simples (CHAVE=valor) sem sobrepor variáveis já definidas.

    Args:
        path: Caminho do ficheiro .env; se não existir, não faz nada.
    """
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def env(name: str) -> str | None:
    """Devolve a variável de ambiente ou None se estiver vazia."""
    value = os.environ.get(name, "").strip()
    return value or None


def _section(cls: type, raw: dict | None) -> object:
    """Cria uma secção (dataclass) só com as chaves conhecidas; as restantes ficam com o valor por omissão."""
    known = cls.__dataclass_fields__  # type: ignore[attr-defined]
    return cls(**{k: v for k, v in (raw or {}).items() if k in known})


def load_settings(root: Path) -> Settings:
    """Lê config.yaml e o .env da pasta do projeto.

    Args:
        root: Pasta do projeto.
    """
    load_dotenv(root / ".env")
    raw = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8")) or {}
    leagues = tuple(League.from_config(x) for x in raw.get("leagues") or [])
    cups = tuple(League.from_config(x, cup=True) for x in raw.get("cups") or [])
    bankroll = raw.get("bankroll_eur")
    return Settings(
        leagues=leagues,
        cups=cups,
        market_leagues=tuple(League.from_config(x, history=False) for x in raw.get("market_leagues") or []),
        model=_section(ModelSettings, raw.get("model")),  # type: ignore[arg-type]
        stake=_section(StakeSettings, raw.get("stake")),  # type: ignore[arg-type]
        strategy=_section(StrategySettings, raw.get("strategy")),  # type: ignore[arg-type]
        horizon_hours=int(raw.get("horizon_hours", 24)),
        report_hour=int(raw.get("report_hour", 9)),
        evening_report_time=str(raw.get("evening_report_time", "23:30")),
        timezone=str(raw.get("timezone", "Europe/Lisbon")),
        bankroll_eur=float(bankroll) if bankroll else None,
        max_analyses=int(raw.get("max_analyses", 13)),
        news_max_age_hours=int(raw.get("news_max_age_hours", 72)),
        llm_model=env("LLM_MODEL") or str(raw.get("llm_model", "gpt-4o-mini")),
        llm_reasoning_effort=env("LLM_REASONING_EFFORT") or raw.get("llm_reasoning_effort") or None,
        state_path=root / str(raw.get("state_path", "state/state.json")),
        formations_path=root / str(raw.get("formations_path", "state/formations.json")),
        formations_budget=int(raw.get("formations_budget", 600)),
        espn_backfill_budget=int(raw.get("espn_backfill_budget", 300)),
        fatigue_sheets_path=root / str(raw.get("fatigue_sheets_path", "state/fatigue_sheets.json")),
        odds_cache_path=root / str(raw.get("odds_cache_path", "state/odds_cache.json")),
        odds_api_low_credits=int(raw.get("odds_api_low_credits", 60)),
        corners_enabled=bool(raw.get("corners_enabled", True)),
        corners_reference_games=int(raw.get("corners_reference_games", 3)),
        corners_reference_markets=tuple(str(m) for m in raw.get("corners_reference_markets",
                                                                ("alternate_totals_corners",)) or ()),
        corners_screen_edge=float(raw.get("corners_screen_edge", 0.0)),
        readings_enabled=bool(raw.get("readings_enabled", True)),
        readings_max_games=int(raw.get("readings_max_games", 60)),
        readings_workers=int(raw.get("readings_workers", 8)),
        espn_context_budget=int(raw.get("espn_context_budget", 1000)),
        telegram_token=env("TELEGRAM_BOT_TOKEN"),
        telegram_chat_id=env("TELEGRAM_CHAT_ID"),
        llm_api_key=env("LLM_API_KEY"),
        llm_base_url=env("LLM_BASE_URL"),
        odds_api_key=env("ODDS_API_KEY"),
    )
