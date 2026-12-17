"""Estilo de jogo medido nos resumos da ESPN: construção, pressão, transições, bolas paradas e jogadores.

As estatísticas dizem como a equipa sai a jogar (posse, passes, bolas longas) e os comentários do jogo dizem o que as
estatísticas não têm: remates em contra-ataque ("following a fast break"), depois de canto ou bola parada, de cabeça, e
em que metade do campo foi cada falta. Nem todas as ligas têm comentários completos: nesses jogos só há estatísticas, e
"games_with_events" diz em quantos se mediram as transições.

É descrição, não previsão: nada daqui entra na probabilidade, no valor ou na stake (ver tactics.py para o teste).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field

from .formations import number
from .tactics import LOW_BLOCK, play_style, possession_style

MIN_ATTEMPTS = 5      # menos remates comentados do que isto = liga sem comentários completos
KEY_PLAYERS = 6
LITTLE_POSSESSION = "pouca posse"  # tactics.py chama-lhe "bloco baixo", mas a posse não mede a altura da defesa
STATS = ("possessionPct", "totalPasses", "totalLongBalls", "totalCrosses", "totalShots", "shotsOnTarget",
         "foulsCommitted", "redCards", "totalTackles", "interceptions")


@dataclass
class SideGame:
    """Um jogo visto por uma equipa.

    Attributes:
        stats: Estatísticas da equipa (ver STATS).
        against: As mesmas do adversário.
        events: Contagens dos comentários da equipa (ver _events); None sem comentários completos.
        conceded: As mesmas contagens do adversário.
        players: Jogador → contagens (titular, golos, assistências, remates).
    """

    stats: dict[str, float]
    against: dict[str, float]
    events: Counter | None = None
    conceded: Counter | None = None
    players: dict[str, Counter] = field(default_factory=dict)


def _shot_kinds(text: str) -> list[str]:
    """Como nasceu um remate, pelo texto do comentário."""
    kinds = ["shots"]
    if "fast break" in text:
        kinds.append("fast_break")
    if "following a corner" in text or "set piece" in text or "direct free kick" in text:
        kinds.append("set_piece")
    if " header " in text:
        kinds.append("header")
    if "outside the box" in text:
        kinds.append("outside_box")
    goal = text.startswith("Goal!")
    return kinds + [f"{kind}_goals" for kind in kinds[1:3] if goal and kind in ("fast_break", "set_piece")]


def _events(summary: dict) -> dict[str, Counter] | None:
    """Contagens por equipa (nome da ESPN) dos comentários de um jogo; None se não forem completos."""
    counts: dict[str, Counter] = {}
    seen: set[tuple[str, str]] = set()
    for item in summary.get("commentary") or []:
        play = item.get("play") or {}
        team = (play.get("team") or {}).get("displayName")
        texts = f"{item.get('text') or ''} {play.get('text') or ''}"
        text = str(item.get("text") or play.get("text") or "")
        if not team:
            continue
        kind = "foul" if "wins a free kick" in texts else "shot" if text.startswith(("Attempt", "Goal!")) else ""
        key = (kind, str(play.get("id")))
        if not kind or key in seen:
            continue
        seen.add(key)
        mine = counts.setdefault(team, Counter())
        if kind == "shot":
            mine.update(_shot_kinds(text))
        else:  # a equipa do lance é a que faz a falta; "defensive half" é a metade de quem a sofre
            mine["fouls"] += 1
            mine["high_fouls"] += "defensive half" in texts
    return counts if sum(c["shots"] for c in counts.values()) >= MIN_ATTEMPTS else None


def side_game(summary: dict, team_id: str) -> SideGame | None:
    """Lê um jogo do lado de uma equipa (None se o resumo não tiver as duas equipas)."""
    teams = {str(t["team"].get("id")): t for t in (summary.get("boxscore") or {}).get("teams") or [] if t.get("team")}
    other = next((i for i in teams if i != team_id), None)
    if team_id not in teams or other is None:
        return None

    def stats(key: str) -> dict[str, float]:
        return {s["name"]: value for s in teams[key].get("statistics") or []
                if s.get("name") in STATS and (value := number(s.get("displayValue"))) is not None}

    events = _events(summary)
    mine, theirs = (teams[i]["team"].get("displayName") for i in (team_id, other))
    players: dict[str, Counter] = {}
    for roster in summary.get("rosters") or []:
        if str((roster.get("team") or {}).get("id")) != team_id:
            continue
        for entry in roster.get("roster") or []:
            values = {s.get("name"): number(s.get("displayValue")) or 0 for s in entry.get("stats") or []}
            name = (entry.get("athlete") or {}).get("displayName")
            if name:
                players[name] = Counter(starts=int(bool(entry.get("starter"))), goals=values.get("totalGoals", 0),
                                        assists=values.get("goalAssists", 0), shots=values.get("totalShots", 0))
    return SideGame(stats(team_id), stats(other), events.get(mine, Counter()) if events else None,
                    events.get(theirs, Counter()) if events else None, players)


def measured_words(value: object) -> object:
    """Troca "bloco baixo" por "pouca posse" nos blocos de dados: é só isso que foi medido."""
    if isinstance(value, str):
        return value.replace("blocos baixos", "equipas com pouca posse").replace(LOW_BLOCK, LITTLE_POSSESSION)
    if isinstance(value, dict):
        return {k: measured_words(v) for k, v in value.items()}
    return [measured_words(v) for v in value] if isinstance(value, list) else value


def _mean(values: Iterable[float | None], digits: int = 1) -> float | None:
    """Média dos valores conhecidos (None sem nenhum)."""
    known = [v for v in values if v is not None]
    return round(sum(known) / len(known), digits) if known else None


def _passes_per_action(game: SideGame) -> float | None:
    """Passes do adversário por ação defensiva no campo todo (menos = defesa mais agressiva). Não é o PPDA habitual."""
    actions = sum(game.stats.get(k, 0) for k in ("totalTackles", "interceptions", "foulsCommitted"))
    passes = game.against.get("totalPasses")
    return passes / actions if passes and actions else None


def key_players(games: list[SideGame], limit: int = KEY_PLAYERS) -> list[dict]:
    """Os jogadores que mais participam no ataque nestes jogos (golos, assistências e remates)."""
    totals: dict[str, Counter] = {}
    for game in games:
        for name, counts in game.players.items():
            totals.setdefault(name, Counter()).update(counts)
    ranked = sorted(totals.items(), key=lambda kv: (-(3 * kv[1]["goals"] + 2 * kv[1]["assists"] + kv[1]["shots"] / 4),
                                                    kv[0]))
    return [{"name": name, **{k: int(c[k]) for k in ("starts", "goals", "assists", "shots")}}
            for name, c in ranked[:limit] if c["goals"] or c["assists"] or c["shots"]]


def style_block(team: str, games: list[SideGame]) -> dict:
    """Perfil de uma equipa nos jogos dados, pronto para o pedido ao LLM ({} sem estatísticas)."""
    with_stats = [g for g in games if g.stats.get("totalPasses")]
    if not with_stats:
        return {}

    def mean(stat: str, side: str = "stats") -> float | None:
        return _mean(getattr(g, side).get(stat) for g in with_stats)

    long_share = _mean((g.stats["totalLongBalls"] / g.stats["totalPasses"] for g in with_stats
                        if "totalLongBalls" in g.stats), 3)
    possession = mean("possessionPct")
    block = {
        "team": team, "games": len(with_stats),
        "build_up": {"possession_pct": possession, "possession_style": measured_words(possession_style(possession)),
                     "passes_per_game": mean("totalPasses"),
                     "long_ball_share_pct": None if long_share is None else round(100 * long_share, 1),
                     "passing_style": play_style(long_share), "crosses_per_game": mean("totalCrosses")},
        "defending": {"opponent_passes_per_defensive_action": _mean(_passes_per_action(g) for g in with_stats),
                      "fouls_per_game": mean("foulsCommitted"),
                      "red_cards_total": int(sum(g.stats.get("redCards", 0) for g in with_stats)),
                      "shots_conceded_per_game": mean("totalShots", "against"),
                      "shots_on_target_conceded_per_game": mean("shotsOnTarget", "against")},
        "attack": {"shots_per_game": mean("totalShots"), "shots_on_target_per_game": mean("shotsOnTarget")},
        "key_players": key_players(games),
    }
    if events := [g for g in games if g.events is not None and g.conceded is not None]:
        own, conceded = sum((g.events for g in events), Counter()), sum((g.conceded for g in events), Counter())
        block["games_with_events"] = len(events)
        block["transitions"] = {
            "fast_break_shots_total": own["fast_break"], "fast_break_goals_total": own["fast_break_goals"],
            "fast_break_shots_conceded_total": conceded["fast_break"],
            "fast_break_goals_conceded_total": conceded["fast_break_goals"]}
        block["set_pieces"] = {
            "shots_total": own["set_piece"], "goals_total": own["set_piece_goals"],
            "shots_conceded_total": conceded["set_piece"], "goals_conceded_total": conceded["set_piece_goals"],
            "headed_shots_total": own["header"], "headed_shots_conceded_total": conceded["header"]}
        if own["fouls"]:
            block["defending"]["fouls_in_opponent_half_pct"] = round(100 * own["high_fouls"] / own["fouls"])
    return {k: {a: b for a, b in v.items() if b is not None} if isinstance(v, dict) else v for k, v in block.items()}
