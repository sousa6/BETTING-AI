"""Táticas: perfil esperado de cada equipa e o seu registo contra o perfil do adversário (só contexto).

Por jogo a analisar:
- o perfil esperado de cada equipa: formação habitual (a mais usada nos últimos 5 jogos com formação), linha
  defensiva (a 3/5 ou a 4), pontas de lança (1 ou 2), posse média e estilo (domina a posse / posse repartida / bloco
  baixo) e, havendo dados, jogo direto ou construção curta (bolas longas por passe);
- no máximo um registo por equipa contra um perfil "distintivo" do adversário (defesa a 3/5, 2 pontas de lança,
  domina a posse, bloco baixo, jogo direto, construção curta), nos últimos 730 dias da liga: pontos por jogo contra
  os pontos esperados pelo preço de fecho, com uma etiqueta de confiança.

O que NÃO faz: mexer em probabilidades, valor, stakes ou na decisão. No teste com jogos passados (6 ligas, 15 374
jogos de 2019/20 a 2026/27, 79 hipóteses equipa × perfil e estilo × estilo) nenhum registo previu o resultado, os
golos ou os cantos do jogo seguinte para lá do preço de fecho: nos 1 629 casos em que esta regra mostraria um registo
(desvio aparente médio de 0,65 pts/jogo), o jogo seguinte ficou a −0,01 ± 0,06 pts do esperado. Por isso as frases
dizem sempre que não muda a probabilidade, e nunca que uma equipa "é vulnerável" ou "tem dificuldades".

Encolhimento: desvio encolhido = soma dos desvios / (jogos + 150). A variância real dos efeitos equipa × perfil
estimada no treino é ≤ 0,015 (pts/jogo)², o que dá k ≥ 180; com k = 150, 20 jogos a −1,0 pts/jogo ficam em −0,12.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta

from .formations import ShapedGame
from .results import MatchResult

# ------------------------------------------------------------------ parâmetros (fixados nos dados de treino)
WINDOW_DAYS = 730          # histórico dos registos (época atual e anterior)
USUAL_LAST = 5             # formação habitual: a mais usada em até 5 jogos com formação (dos últimos 10)
STYLE_LAST = 10            # posse e estilo: média dos jogos com o dado entre os últimos 10 jogos da equipa
STYLE_MIN = 3              # mínimo de jogos para dar um estilo
DOMINANT_MIN = 55.0        # posse média ≥ 55% → "domina a posse"
LOW_BLOCK_MAX = 45.0       # posse média ≤ 45% → "bloco baixo"
DIRECT_MIN = 0.142         # bolas longas / passes ≥ → "jogo direto" (terço superior, treino 2023/24–2024/25)
BUILD_UP_MAX = 0.106       # ≤ → "construção curta" (terço inferior)
SHRINK_GAMES = 150         # k do encolhimento
MIN_GAMES = 8              # abaixo disto o registo não existe (nem para o LLM)
SMALL_SAMPLE = 20          # abaixo disto a etiqueta é sempre "amostra pequena"
SHOW_GAP = 0.5             # só se mostra um registo com |pts/jogo − esperado| ≥ 0,5
HINT_SHRUNK = 0.15         # |desvio encolhido| ≥ 0,15 pts/jogo (e ≥ SMALL_SAMPLE jogos) → "indício fraco"

BACK_THREE, BACK_FOUR = "defesa a 3/5", "defesa a 4"
ONE_STRIKER, TWO_STRIKERS = "1 ponta de lança", "2 pontas de lança"
DOMINANT, BALANCED, LOW_BLOCK = "domina a posse", "posse repartida", "bloco baixo"
DIRECT, BUILD_UP, MIXED = "jogo direto", "construção curta", "estilo misto"

LABEL_SMALL = "amostra pequena"
LABEL_HINT = "indício fraco"
LABEL_NONE = "sem efeito comprovado"
NO_CHANGE = "não muda a probabilidade"
NOTE = ("Só contexto: nos testes com jogos passados, o registo de uma equipa contra um perfil de adversário não "
        "previu o jogo seguinte para lá do preço.")

#: Como se escreve "contra <perfil>" na frase.
AGAINST = {
    BACK_THREE: "defesas a 3/5", BACK_FOUR: "defesas a 4",
    ONE_STRIKER: "equipas com 1 ponta de lança", TWO_STRIKERS: "equipas com 2 pontas de lança",
    DOMINANT: "equipas que dominam a posse", BALANCED: "equipas de posse repartida",
    LOW_BLOCK: "equipas em bloco baixo",
    DIRECT: "equipas de jogo direto", BUILD_UP: "equipas de construção curta", MIXED: "equipas de estilo misto",
}
#: Perfis "distintivos": só estes dão registos (contra a maioria o registo é quase o rendimento geral da equipa).
DISTINCTIVE = {"back": {BACK_THREE}, "front": {TWO_STRIKERS}, "possession": {DOMINANT, LOW_BLOCK},
               "style": {DIRECT, BUILD_UP}}


# ------------------------------------------------------------------ classificação

def _parts(formation: str | None) -> list[int]:
    """Números de uma formação "4-2-3-1" (lista vazia se não for reconhecida: têm de somar 10 jogadores de campo)."""
    parts = [int(p) for p in str(formation or "").split("-") if p.isdigit()]
    return parts if len(parts) >= 3 and sum(parts) == 10 else []


def back_line(formation: str | None) -> str | None:
    """Linha defensiva: "defesa a 3/5" (três centrais, com ou sem alas: 3-4-3, 3-5-2, 5-3-2…) ou "defesa a 4"."""
    parts = _parts(formation)
    if not parts or parts[0] not in (3, 4, 5):
        return None
    return BACK_FOUR if parts[0] == 4 else BACK_THREE


def strikers(formation: str | None) -> str | None:
    """Pontas de lança: 2 se a última linha tem 2 jogadores (4-4-2, 3-5-2, 4-3-1-2…), senão 1 (o 4-3-3 tem 1)."""
    parts = _parts(formation)
    if not parts:
        return None
    return TWO_STRIKERS if parts[-1] == 2 else ONE_STRIKER


def possession_style(average: float | None) -> str | None:
    """Estilo pela posse média: domina a posse (≥ 55%), bloco baixo (≤ 45%) ou posse repartida."""
    if average is None:
        return None
    if average >= DOMINANT_MIN:
        return DOMINANT
    return LOW_BLOCK if average <= LOW_BLOCK_MAX else BALANCED


def play_style(long_ball_share: float | None) -> str | None:
    """Jogo direto / construção curta / estilo misto, pela fração de bolas longas nos passes."""
    if long_ball_share is None:
        return None
    if long_ball_share >= DIRECT_MIN:
        return DIRECT
    return BUILD_UP if long_ball_share <= BUILD_UP_MAX else MIXED


def decimal(value: float, digits: int = 1) -> str:
    """Número em pt-PT: "1,2", "−0,4"."""
    text = f"{abs(value):.{digits}f}".replace(".", ",")
    return ("−" if value < 0 and text.strip("0,") else "") + text


def label_for(games: int, shrunk_points: float) -> str:
    """Etiqueta de confiança de um registo (nenhuma muda a probabilidade).

    - "amostra pequena": menos de SMALL_SAMPLE jogos;
    - "indício fraco": ≥ SMALL_SAMPLE jogos e |desvio encolhido| ≥ HINT_SHRUNK pts/jogo (com k = 150 é preciso,
      p. ex., 40 jogos a −0,7 pts/jogo): raro, e mesmo assim não previu nada nos testes;
    - "sem efeito comprovado": o resto.
    """
    if games < SMALL_SAMPLE:
        return LABEL_SMALL
    return LABEL_HINT if abs(shrunk_points) >= HINT_SHRUNK else LABEL_NONE


# ------------------------------------------------------------------ dados

@dataclass(frozen=True)
class TeamGame:
    """Um jogo da liga terminado, do ponto de vista de uma equipa (nomes dos dados de resultados).

    Attributes:
        day: Dia do jogo.
        team: Equipa.
        opponent: Adversário.
        home: Se a equipa jogou em casa.
        goals_for: Golos marcados.
        goals_against: Golos sofridos.
        formation: Formação inicial da equipa (None se não houver).
        opponent_formation: Formação inicial do adversário.
        possession: Posse de bola da equipa (%).
        long_ball_share: Bolas longas / passes da equipa (None se não houver).
        expected_points: Pontos esperados pelo preço de fecho sem margem (3·P(vitória) + P(empate); None sem odds).
    """

    day: date
    team: str
    opponent: str
    home: bool
    goals_for: int
    goals_against: int
    formation: str | None = None
    opponent_formation: str | None = None
    possession: float | None = None
    long_ball_share: float | None = None
    expected_points: float | None = None

    @property
    def points(self) -> int:
        """Pontos ganhos."""
        return 3 if self.goals_for > self.goals_against else 1 if self.goals_for == self.goals_against else 0


@dataclass(frozen=True)
class Profile:
    """Perfil esperado de uma equipa antes de um jogo (só com jogos anteriores).

    Attributes:
        team: Equipa.
        formation: Formação habitual (None sem formações).
        back: Linha defensiva da formação habitual.
        front: Pontas de lança da formação habitual.
        possession: Posse média nos últimos jogos (%).
        possession_style: Estilo pela posse.
        long_ball_share: Bolas longas / passes, média.
        play_style: Jogo direto / construção curta / misto.
    """

    team: str
    formation: str | None
    back: str | None
    front: str | None
    possession: float | None
    possession_style: str | None
    long_ball_share: float | None
    play_style: str | None

    def value(self, dimension: str) -> str | None:
        """Valor do perfil numa dimensão ("back", "front", "possession", "style")."""
        return {"back": self.back, "front": self.front, "possession": self.possession_style,
                "style": self.play_style}[dimension]

    def as_dict(self) -> dict:
        """Versão para o LLM e para o relatório (sem os campos desconhecidos)."""
        out = {"usual_formation": self.formation, "back_line": self.back, "strikers": self.front,
               "possession_pct": None if self.possession is None else round(self.possession),
               "possession_style": self.possession_style, "play_style": self.play_style}
        return {k: v for k, v in out.items() if v is not None}


@dataclass(frozen=True)
class SplitRecord:
    """Registo de uma equipa contra um perfil de adversário, comparado com o preço de fecho.

    Attributes:
        team: Equipa.
        dimension: "back", "front", "possession" ou "style".
        opponent_profile: Perfil do adversário ("defesa a 3/5"…).
        games: Jogos contra esse perfil com preço de fecho.
        points_per_game: Pontos por jogo.
        expected_points_per_game: Pontos esperados por jogo (preço de fecho).
        shrunk_points: Desvio de pontos por jogo encolhido para 0: soma dos desvios / (jogos + SHRINK_GAMES).
        label: Etiqueta de confiança (ver label_for).
    """

    team: str
    dimension: str
    opponent_profile: str
    games: int
    points_per_game: float
    expected_points_per_game: float
    shrunk_points: float
    label: str

    @property
    def raw_points(self) -> float:
        """Desvio de pontos por jogo sem encolhimento."""
        return self.points_per_game - self.expected_points_per_game

    @property
    def shown(self) -> bool:
        """Se o registo aparece: diferença bruta ≥ SHOW_GAP (o resto não acrescenta nada)."""
        return abs(self.raw_points) >= SHOW_GAP

    @property
    def strength(self) -> float:
        """Ordenação entre registos do mesmo jogo: |desvio bruto| × √jogos."""
        return abs(self.raw_points) * self.games ** 0.5

    def sentence(self, name: str | None = None) -> str:
        """Frase de formato fixo, para citar tal e qual (relatório e LLM).

        Args:
            name: Nome da equipa a escrever (por omissão, o dos dados).
        """
        return (f"{name or self.team} fez {decimal(self.points_per_game)} pts/jogo contra "
                f"{AGAINST.get(self.opponent_profile, self.opponent_profile)} "
                f"(esperado {decimal(self.expected_points_per_game)}), {self.games} jogos — {self.label}, {NO_CHANGE}")

    def as_dict(self, side: str, name: str | None = None) -> dict:
        """Versão para o LLM e para o relatório ("sample_label" é a etiqueta; a frase já vem pronta)."""
        return {"side": side, "team": name or self.team, "opponent_profile": self.opponent_profile,
                "games": self.games, "points_per_game": round(self.points_per_game, 2),
                "expected_points_per_game": round(self.expected_points_per_game, 2), "sample_label": self.label,
                "sentence": self.sentence(name)}


# ------------------------------------------------------------------ análise

@dataclass
class TacticsAnalyzer:
    """Perfis e registos contra perfis numa liga (jogos de todas as equipas, nomes dos dados de resultados).

    Attributes:
        games: Jogos terminados, duas linhas por jogo (uma por equipa).
        window_days: Histórico dos registos.
    """

    games: list[TeamGame]
    window_days: int = WINDOW_DAYS
    _by_team: dict[str, list[TeamGame]] = field(default_factory=dict, init=False, repr=False)
    _profiles: dict[tuple[str, date], Profile] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        """Indexa os jogos por equipa, por ordem de data."""
        for g in sorted(self.games, key=lambda g: g.day):
            self._by_team.setdefault(g.team, []).append(g)

    def _before(self, team: str, day: date) -> list[TeamGame]:
        """Jogos da equipa antes do dia (por ordem de data)."""
        return [g for g in self._by_team.get(team, []) if g.day < day]

    def profile(self, team: str, day: date) -> Profile:
        """Perfil esperado da equipa num jogo do dia `day` (só jogos anteriores; guardado para não repetir)."""
        key = (team, day)
        if key not in self._profiles:
            past = self._before(team, day)[-STYLE_LAST:]  # só os últimos 10 jogos: sem dados velhos quando faltam
            formations = [g.formation for g in past if _parts(g.formation)][-USUAL_LAST:]
            usual = None
            if formations:
                counts = Counter(formations)
                usual = max(reversed(formations), key=lambda f: counts[f])  # empate: a mais recente
            poss = [g.possession for g in past if g.possession is not None]
            longs = [g.long_ball_share for g in past if g.long_ball_share is not None]
            avg_poss = sum(poss) / len(poss) if len(poss) >= STYLE_MIN else None
            avg_long = sum(longs) / len(longs) if len(longs) >= STYLE_MIN else None
            self._profiles[key] = Profile(team, usual, back_line(usual), strikers(usual), avg_poss,
                                          possession_style(avg_poss), avg_long, play_style(avg_long))
        return self._profiles[key]

    def _opponent_value(self, game: TeamGame, dimension: str) -> str | None:
        """Perfil do adversário num jogo passado: formação real (linha, pontas) ou estilo antes do jogo (posse,
        direto)."""
        if dimension == "back":
            return back_line(game.opponent_formation)
        if dimension == "front":
            return strikers(game.opponent_formation)
        return self.profile(game.opponent, game.day).value(dimension)

    def record(self, team: str, dimension: str, opponent_profile: str, day: date) -> SplitRecord | None:
        """Registo da equipa contra adversários com esse perfil (None com menos de MIN_GAMES jogos com preço)."""
        start = day - timedelta(days=self.window_days)
        games = [g for g in self._before(team, day) if g.day >= start and g.expected_points is not None
                 and self._opponent_value(g, dimension) == opponent_profile]
        n = len(games)
        if n < MIN_GAMES:
            return None
        points = sum(g.points for g in games)
        expected = sum(g.expected_points or 0.0 for g in games)
        shrunk = (points - expected) / (n + SHRINK_GAMES)
        return SplitRecord(team, dimension, opponent_profile, n, points / n, expected / n, shrunk,
                           label_for(n, shrunk))

    def matchup(self, home: str, away: str, day: date, labels: tuple[str, str] | None = None) -> dict:
        """Contexto tático de um jogo: perfis esperados e, no máximo, um registo por equipa.

        Para cada equipa procura o registo contra cada perfil distintivo do adversário, fica com os que se mostram
        (|desvio bruto| ≥ SHOW_GAP) e escolhe o de maior |desvio| × √jogos. Os registos vêm do mais forte para o
        mais fraco (o relatório mostra só o primeiro).

        Args:
            home: Equipa da casa (nome dos dados).
            away: Equipa de fora.
            day: Dia do jogo (só contam jogos anteriores).
            labels: Nomes a escrever nas frases (casa, fora); por omissão, os dos dados.

        Returns:
            {"home_profile", "away_profile", "records": [...], "note"}; {} sem nenhum perfil.
        """
        names = dict(zip(("home", "away"), labels or (home, away), strict=True))
        profiles = {"home": self.profile(home, day), "away": self.profile(away, day)}
        if not any(p.as_dict() for p in profiles.values()):
            return {}
        best: list[tuple[str, SplitRecord]] = []
        for side, team, other in (("home", home, "away"), ("away", away, "home")):
            candidates = []
            for dimension, distinctive in DISTINCTIVE.items():
                value = profiles[other].value(dimension)
                if value in distinctive and (rec := self.record(team, dimension, value, day)) and rec.shown:
                    candidates.append(rec)
            if candidates:
                best.append((side, max(candidates, key=lambda r: r.strength)))
        best.sort(key=lambda item: item[1].strength, reverse=True)
        return {"home_profile": profiles["home"].as_dict(), "away_profile": profiles["away"].as_dict(),
                "records": [rec.as_dict(side, names[side]) for side, rec in best], "note": NOTE}


# ------------------------------------------------------------------ entradas a partir dos dados do bot

ExpectedPoints = Callable[[date, str, str], "tuple[float, float] | None"]


class ClosingPrices:
    """Pontos esperados de cada jogo passado pelo preço de fecho sem margem (results.MatchResult.closing)."""

    def __init__(self, results: Iterable[MatchResult]) -> None:
        """Indexa os jogos com odds de fecho do resultado final por (casa, fora)."""
        self._by_pair: dict[tuple[str, str], list[MatchResult]] = {}
        for r in results:
            if "1x2" in r.closing:
                self._by_pair.setdefault((r.home, r.away), []).append(r)

    def expected_points(self, day: date, home: str, away: str) -> tuple[float, float] | None:
        """(pontos esperados da casa, de fora) do jogo entre as duas equipas a ±1 dia de `day` (None sem odds).

        A ESPN dá o dia em UTC e o football-data o dia local: um jogo perto da meia-noite pode mudar de dia.
        """
        found = [r for r in self._by_pair.get((home, away), []) if abs((r.day - day).days) <= 1]
        if not found:
            return None
        p = min(found, key=lambda r: abs((r.day - day).days)).closing["1x2"]
        return 3 * p["1"] + p["X"], 3 * p["2"] + p["X"]


def _share(stats: dict) -> float | None:
    """Bolas longas / passes (None sem os dois números)."""
    passes, longs = stats.get("totalPasses"), stats.get("totalLongBalls")
    return longs / passes if passes and longs is not None else None


def team_games(games: Iterable[ShapedGame], names: dict[str, str], expected: ExpectedPoints) -> list[TeamGame]:
    """Duas linhas TeamGame por jogo guardado da ESPN, com os nomes dos dados de resultados.

    Args:
        games: Jogos com formações e estatísticas (formations.FormationStore.games).
        names: Nome ESPN → nome dos dados (os jogos com uma equipa sem tradução ficam de fora).
        expected: (dia, casa, fora) → (pontos esperados da casa, de fora) ou None (ex.: ClosingPrices).
    """
    out = []
    for g in games:
        home, away = names.get(g.home), names.get(g.away)
        if not home or not away:
            continue
        exp = expected(g.day, home, away)
        stats = g.stats or {}
        for side, team, other, gf, ga, form, other_form in (
                ("home", home, away, g.home_goals, g.away_goals, g.home_formation, g.away_formation),
                ("away", away, home, g.away_goals, g.home_goals, g.away_formation, g.home_formation)):
            mine = stats.get(side) or {}
            out.append(TeamGame(g.day, team, other, side == "home", gf, ga, form, other_form,
                                mine.get("possessionPct"), _share(mine),
                                None if exp is None else exp[0 if side == "home" else 1]))
    return out
