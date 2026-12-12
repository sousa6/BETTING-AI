"""Jogos a meio da semana: carga dos jogadores habituais no último jogo de cada equipa (só contexto).

Para cada equipa de um jogo a analisar: se o último jogo foi noutra competição (Europa ou taça) há 4,5 dias ou
menos, quantos dos 11 habituais na liga (os que somam mais minutos nos últimos 5 jogos da liga) jogaram 60 minutos
ou mais, quantos jogaram o jogo todo, onde foi, se houve prolongamento. Sai em frases curtas (factos), prontas para o
relatório e para o LLM.

O que NÃO faz: mexer em probabilidades, valor, stakes ou na decisão. No teste com jogos passados (1 408 jogos de liga
a seguir a um jogo europeu ou de taça, 6 ligas, 2023/24–2026/27, treino e teste separados) a carga dos habituais não
previu pontos, golos nem cantos para lá das odds da Pinnacle (nem as de abertura, que o bot vê na véspera, nem as de
fecho), e o preço não se mexe por causa dela. A rotação no jogo seguinte também não é previsível (erro médio de
~1,3 jogadores): as frases nunca dizem quantos jogadores vão descansar nem que a equipa "vai estar cansada".

Entradas: folhas de jogo (`TeamSheet`) dos resumos da ESPN (`parse_summary`), guardadas em fatigue_source.SheetStore.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta

#: Nome em português de cada competição da ESPN (as que não estão aqui usam o código).
COMPETITION_LABELS: dict[str, str] = {
    "uefa.champions": "Liga dos Campeões", "uefa.champions_qual": "pré-eliminatória da Liga dos Campeões",
    "uefa.europa": "Liga Europa", "uefa.europa_qual": "pré-eliminatória da Liga Europa",
    "uefa.europa.conf": "Liga Conferência", "uefa.europa.conf_qual": "pré-eliminatória da Liga Conferência",
    "uefa.super_cup": "Supertaça Europeia", "fifa.cwc": "Mundial de Clubes",
    "por.taca.portugal": "Taça de Portugal", "eng.fa": "Taça de Inglaterra", "eng.league_cup": "Taça da Liga inglesa",
    "esp.copa_del_rey": "Taça do Rei", "ita.coppa_italia": "Taça de Itália", "ger.dfb_pokal": "Taça da Alemanha",
    "fra.coupe_de_france": "Taça de França", "esp.super_cup": "Supertaça de Espanha",
    "ita.super_cup": "Supertaça de Itália", "ger.super_cup": "Supertaça da Alemanha",
    "fra.super_cup": "Supertaça de França", "eng.charity": "Supertaça inglesa",
    "por.1": "Liga Portugal", "eng.1": "Premier League", "esp.1": "La Liga", "ita.1": "Serie A",
    "ger.1": "Bundesliga", "fra.1": "Ligue 1",
}
#: Ligas nacionais (os jogos que definem os habituais).
LEAGUES = frozenset({"por.1", "eng.1", "esp.1", "ita.1", "ger.1", "fra.1"})
#: País de cada liga, como a ESPN o escreve na morada do estádio.
LEAGUE_COUNTRY = {"por.1": "Portugal", "eng.1": "England", "esp.1": "Spain", "ita.1": "Italy",
                  "ger.1": "Germany", "fra.1": "France"}
#: Países que contam como "o mesmo" para a deslocação (Reino Unido).
SAME_COUNTRY = {"England": {"England", "Wales", "Scotland", "United Kingdom"}}
WEEKDAYS = ("segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo")
#: Nota que acompanha sempre os factos (no relatório e para o LLM).
PRICE_NOTE = "O preço já tem em conta este calendário: é contexto, não muda a probabilidade."
#: Etiqueta de confiança do contexto de cansaço (testado: sem efeito para lá do preço).
CONFIDENCE_LABEL = "sem efeito comprovado"

_CLOCK = re.compile(r"(\d+)")


def parse_minute(display: str | None) -> int | None:
    """Minuto base de um relógio da ESPN: "64'" → 64, "45'+2'" → 45, "90'+3'" → 90 (descontos ignorados)."""
    match = _CLOCK.search(display or "")
    return int(match.group(1)) if match else None


def _int(value: object) -> int | None:
    """Inteiro ou None."""
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


# ------------------------------------------------------------------ folha de jogo

@dataclass(frozen=True)
class Appearance:
    """Participação de um jogador num jogo.

    Attributes:
        player_id: Id do atleta na ESPN.
        starter: Se foi titular.
        minute_on: Minuto em que entrou (0 para os titulares).
        minute_off: Minuto em que saiu (substituição, expulsão ou fim do jogo).
    """

    player_id: str
    starter: bool
    minute_on: int
    minute_off: int

    @property
    def minutes(self) -> int:
        """Minutos jogados (nunca negativos)."""
        return max(0, self.minute_off - self.minute_on)


@dataclass(frozen=True)
class TeamSheet:
    """Uma equipa num jogo terminado: contexto do jogo e minutos de cada jogador utilizado.

    Attributes:
        event_id: Id do jogo na ESPN.
        kickoff: Início (UTC).
        competition: Código da competição na ESPN ("uefa.champions").
        team_id: Id da equipa na ESPN.
        team_name: Nome da equipa na ESPN.
        home_away: "home" ou "away" (como a ESPN o dá, mesmo em campo neutro).
        neutral: Campo neutro.
        opponent_id: Id do adversário.
        opponent_name: Nome do adversário.
        city: Cidade do estádio ("" se a ESPN não a der).
        country: País do estádio.
        length: Duração jogada (90, ou 120 com prolongamento).
        extra_time: Houve prolongamento.
        penalties: Houve desempate por penáltis.
        goals_for: Golos marcados (sem os penáltis do desempate).
        goals_against: Golos sofridos.
        appearances: Jogadores utilizados.
    """

    event_id: str
    kickoff: datetime
    competition: str
    team_id: str
    team_name: str
    home_away: str
    neutral: bool
    opponent_id: str
    opponent_name: str
    city: str
    country: str
    length: int
    extra_time: bool
    penalties: bool
    goals_for: int | None
    goals_against: int | None
    appearances: tuple[Appearance, ...] = field(default_factory=tuple)

    @property
    def is_league(self) -> bool:
        """Se é um jogo de uma das ligas nacionais."""
        return self.competition in LEAGUES


def _appearance(entry: dict, length: int) -> Appearance | None:
    """Participação a partir de uma entrada de `rosters[].roster[]` do resumo (None se o jogador não jogou)."""
    starter, came_on, went_off = bool(entry.get("starter")), bool(entry.get("subbedIn")), bool(entry.get("subbedOut"))
    if not starter and not came_on:
        return None
    plays = entry.get("plays") or []
    subs = [m for m in (parse_minute((p.get("clock") or {}).get("displayValue")) for p in plays
                        if p.get("substitution")) if m is not None]
    reds = [m for m in (parse_minute((p.get("clock") or {}).get("displayValue")) for p in plays
                        if p.get("redCard")) if m is not None]
    minute_on = 0 if starter else (subs[0] if subs else length)
    off_candidates = list(reds)
    if went_off and (later := subs if starter else subs[1:]):
        off_candidates.append(later[-1])
    minute_off = min([m for m in off_candidates if m >= minute_on] or [length])
    athlete = entry.get("athlete") or {}
    return Appearance(str(athlete.get("id", "")), starter, min(minute_on, length), min(minute_off, length))


def parse_summary(summary: dict, competition: str) -> list[TeamSheet]:
    """As duas folhas de equipa de um resumo da ESPN (lista vazia se o jogo não terminou ou faltar o plantel).

    Args:
        summary: Resposta de `.../soccer/<competição>/summary?event=<id>`.
        competition: Código da competição (a ESPN não o repete de forma fiável no resumo).
    """
    header = summary.get("header") or {}
    comp = (header.get("competitions") or [{}])[0]
    status = (comp.get("status") or {}).get("type") or {}
    if not status.get("completed"):
        return []
    name = status.get("name", "")
    extra_time = name in ("STATUS_FINAL_AET", "STATUS_FINAL_PEN")
    length = 120 if extra_time else 90
    try:
        kickoff = datetime.fromisoformat(str(comp.get("date") or header.get("date")).replace("Z", "+00:00"))
    except ValueError:
        return []
    venue = ((summary.get("gameInfo") or {}).get("venue") or {}).get("address") or {}
    competitors = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    rosters = {r.get("homeAway"): r for r in summary.get("rosters") or []}
    if not {"home", "away"} <= set(competitors) or not {"home", "away"} <= set(rosters):
        return []
    sheets = []
    for side, other in (("home", "away"), ("away", "home")):
        apps = tuple(a for a in (_appearance(e, length) for e in rosters[side].get("roster") or []) if a)
        if not apps:
            return []
        me, opp = competitors[side], competitors[other]
        sheets.append(TeamSheet(
            event_id=str(header.get("id") or ""), kickoff=kickoff, competition=competition,
            team_id=str((me.get("team") or {}).get("id", "")), team_name=(me.get("team") or {}).get("displayName", ""),
            home_away=side, neutral=bool(comp.get("neutralSite")),
            opponent_id=str((opp.get("team") or {}).get("id", "")),
            opponent_name=(opp.get("team") or {}).get("displayName", ""),
            city=venue.get("city") or "", country=venue.get("country") or "", length=length, extra_time=extra_time,
            penalties=name == "STATUS_FINAL_PEN", goals_for=_int(me.get("score")), goals_against=_int(opp.get("score")),
            appearances=apps))
    return sheets


# ------------------------------------------------------------------ habituais e carga

@dataclass(frozen=True)
class CorePlayer:
    """Jogador habitual: um dos que somam mais minutos na liga nos últimos jogos.

    Attributes:
        player_id: Id ESPN.
        league_minutes: Minutos na liga na janela.
        league_starts: Jogos como titular na janela.
    """

    player_id: str
    league_minutes: int
    league_starts: int


def core_players(league_sheets: Sequence[TeamSheet], games: int = 5, size: int = 11) -> list[CorePlayer]:
    """Os `size` jogadores com mais minutos nos últimos `games` jogos da liga (desempate: titularidades, id).

    Args:
        league_sheets: Folhas da equipa ANTERIORES ao jogo em causa (as que não são da liga são ignoradas).
        games: Tamanho da janela.
        size: Número de habituais.
    """
    recent = sorted((s for s in league_sheets if s.is_league), key=lambda s: s.kickoff)[-games:]
    minutes: dict[str, int] = defaultdict(int)
    starts: dict[str, int] = defaultdict(int)
    for sheet in recent:
        for a in sheet.appearances:
            minutes[a.player_id] += a.minutes
            starts[a.player_id] += a.starter
    ranked = sorted(minutes, key=lambda p: (-minutes[p], -starts[p], p))[:size]
    return [CorePlayer(p, minutes[p], starts[p]) for p in ranked]


@dataclass(frozen=True)
class CoreLoad:
    """Carga dos habituais num jogo.

    Attributes:
        core_size: Número de habituais.
        started: Quantos foram titulares.
        played: Quantos jogaram (titulares ou suplentes utilizados).
        over60: Quantos jogaram 60 minutos ou mais.
        over90: Quantos jogaram o jogo todo (90, ou 120 com prolongamento; sair aos 89' não conta).
        minutes: Soma dos minutos dos habituais.
    """

    core_size: int
    started: int
    played: int
    over60: int
    over90: int
    minutes: int


def core_load(core: Sequence[CorePlayer], sheet: TeamSheet) -> CoreLoad:
    """Carga dos habituais `core` no jogo `sheet`."""
    ids = {c.player_id for c in core}
    apps = [a for a in sheet.appearances if a.player_id in ids]
    return CoreLoad(len(core), sum(a.starter for a in apps), len(apps), sum(a.minutes >= 60 for a in apps),
                    sum(a.minutes >= sheet.length for a in apps), sum(a.minutes for a in apps))


# ------------------------------------------------------------------ relatório

@dataclass(frozen=True)
class LastGame:
    """O jogo mais recente da equipa antes do jogo a analisar.

    Attributes:
        kickoff: Início (UTC).
        competition: Código ESPN.
        label: Nome da competição em português.
        venue: "casa", "fora" ou "neutro".
        city: Cidade do estádio.
        country: País do estádio.
        abroad: Se jogou fora do país da sua liga.
        rest_days: Dias (fracionários) entre os dois inícios.
        extra_time: Prolongamento.
        penalties: Penáltis.
    """

    kickoff: datetime
    competition: str
    label: str
    venue: str
    city: str
    country: str
    abroad: bool
    rest_days: float
    extra_time: bool
    penalties: bool


@dataclass(frozen=True)
class FatigueReport:
    """Contexto de cansaço de uma equipa para um jogo.

    Attributes:
        team_id: Id ESPN.
        team: Nome usado nas frases.
        last_game: Último jogo (None sem dados).
        load: Carga dos habituais no último jogo (None quando não há factos a dar).
        heavy: Carga alta (só escolhe as palavras; nunca mexe em probabilidades).
        facts: Frases curtas em pt-PT (sem a nota do preço, PRICE_NOTE, que acompanha sempre).
    """

    team_id: str
    team: str
    last_game: LastGame | None
    load: CoreLoad | None
    heavy: bool
    facts: tuple[str, ...]

    def as_dict(self) -> dict:
        """Versão para o LLM e para o relatório (só faz sentido com factos)."""
        game = self.last_game
        return {"team": self.team, "competition": game.label if game else None,
                "days_ago": round(game.rest_days) if game else None, "facts": list(self.facts),
                "confidence_label": CONFIDENCE_LABEL}


class FatigueAnalyzer:
    """Constrói o `FatigueReport` de cada equipa a partir das folhas dos seus jogos recentes.

    Regras (fixadas no teste com jogos passados; ver a docstring do módulo):
      * só há factos se o último jogo foi noutra competição que não a liga, há ≤ `max_rest` dias, e a equipa tem
        pelo menos `min_core_games` jogos da liga nos `core_max_age_days` dias antes dele (para saber os habituais);
      * "carga alta" = pelo menos `heavy_over90` habituais fizeram o jogo todo (`heavy_over90_et` com
        prolongamento): só acrescenta a frase de que alguma rotação é possível.
    """

    def __init__(self, core_games: int = 5, core_size: int = 11, max_rest: float = 4.5, heavy_over90: int = 7,
                 heavy_over90_et: int = 5, min_core_games: int = 3, core_max_age_days: int = 50) -> None:
        """Cria o analisador.

        Args:
            core_games: Jogos da liga na janela dos habituais.
            core_size: Número de habituais.
            max_rest: Só há factos se o último jogo (noutra competição) foi há ≤ max_rest dias.
            heavy_over90: Habituais com o jogo todo para "carga alta" (90 min).
            heavy_over90_et: O mesmo quando houve prolongamento.
            min_core_games: Mínimo de jogos da liga na janela (menos = habituais pouco fiáveis, sem factos).
            core_max_age_days: Jogos da liga mais antigos do que isto (antes do último jogo) não contam para os
                habituais (evita usar o fim da época anterior no arranque da nova).
        """
        self.core_games = core_games
        self.core_size = core_size
        self.max_rest = max_rest
        self.heavy_over90 = heavy_over90
        self.heavy_over90_et = heavy_over90_et
        self.min_core_games = min_core_games
        self.core_max_age_days = core_max_age_days

    def report(self, team_id: str, team: str, kickoff: datetime, sheets: Iterable[TeamSheet],
               home_country: str | None = None) -> FatigueReport:
        """Relatório de uma equipa para o jogo que começa em `kickoff`.

        Args:
            team_id: Id ESPN da equipa.
            team: Nome a usar nas frases.
            kickoff: Início do jogo a analisar (UTC).
            sheets: Folhas da equipa (todas as competições); as de outras equipas e as posteriores a `kickoff`
                são ignoradas.
            home_country: País da liga da equipa (deslocação ao estrangeiro); None = o da última liga vista.
        """
        past = sorted((s for s in sheets if s.team_id == team_id and s.kickoff < kickoff), key=lambda s: s.kickoff)
        if not past:
            return FatigueReport(team_id, team, None, None, False, ())
        last = past[-1]
        if home_country is None:
            home_country = next((LEAGUE_COUNTRY.get(s.competition, "") for s in reversed(past) if s.is_league), "")
        game = self._last_game(last, kickoff, home_country)
        oldest = last.kickoff - timedelta(days=self.core_max_age_days)
        window = [s for s in past[:-1] if s.is_league and s.kickoff >= oldest][-self.core_games:]
        core = core_players(window, self.core_games, self.core_size)
        if (last.is_league or game.rest_days > self.max_rest or len(window) < self.min_core_games
                or len(core) < self.core_size):
            return FatigueReport(team_id, team, game, None, False, ())
        load = core_load(core, last)
        heavy = self.heavy(load, last)
        return FatigueReport(team_id, team, game, load, heavy, tuple(self.facts(team, game, load, heavy)))

    def heavy(self, load: CoreLoad, sheet: TeamSheet) -> bool:
        """Se a carga dos habituais conta como alta (só para a escolha das palavras)."""
        return load.over90 >= (self.heavy_over90_et if sheet.extra_time else self.heavy_over90)

    @staticmethod
    def _last_game(last: TeamSheet, kickoff: datetime, home_country: str) -> LastGame:
        """Resumo do último jogo."""
        same = SAME_COUNTRY.get(home_country, {home_country})
        abroad = bool(last.country) and last.country not in same
        venue = "neutro" if last.neutral else ("casa" if last.home_away == "home" else "fora")
        return LastGame(last.kickoff, last.competition, COMPETITION_LABELS.get(last.competition, last.competition),
                        venue, last.city, last.country, abroad, (kickoff - last.kickoff).total_seconds() / 86400,
                        last.extra_time, last.penalties)

    @staticmethod
    def facts(team: str, game: LastGame, load: CoreLoad, heavy: bool) -> list[str]:
        """Frases de contexto.

        Regras: só factos verificáveis (dia, local, competição, prolongamento, minutos dos habituais); nunca um
        número de jogadores poupados no jogo seguinte; rotação só como "possível" e só com carga alta; nunca "vai
        estar cansado" ou "vai jogar pior". A nota de que o preço já o inclui (PRICE_NOTE) vai à parte.
        """
        day = WEEKDAYS[game.kickoff.weekday()]
        where = ("em casa" if game.venue == "casa" else f"em {game.city}" if game.city else
                 "fora" if game.venue == "fora" else "em campo neutro")
        extra = " (prolongamento e penáltis)" if game.penalties else " (prolongamento)" if game.extra_time else ""
        rest = round(game.rest_days)
        first = f"{team} jogou na {day} {where} ({game.label}){extra}, há {rest} {'dia' if rest == 1 else 'dias'}"
        if load.over60 <= 3:
            first += (f": poupou a maioria dos habituais (só {load.over60} dos {load.core_size} "
                      f"{'jogou' if load.over60 == 1 else 'jogaram'} 60 min ou mais)")
        else:
            first += f": {load.over60} dos {load.core_size} habituais jogaram 60 min ou mais"
            if load.over90:
                first += f" ({load.over90} o jogo todo)"
        facts = [first + "."]
        if game.abroad:
            facts.append(f"Deslocação ao estrangeiro ({game.country}).")
        if heavy:
            facts.append("Carga alta dos habituais: alguma rotação no onze é possível (o onze só sai 1 h antes).")
        return facts
