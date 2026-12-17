"""Pedido ao LLM para a análise de cada aposta candidata (ver analyst.py).

Tem os dados da aposta e os números de que a explicação precisa já calculados (o LLM não faz contas: as que fazia —
percentagem que a odd paga, odd justa, odd mínima, contagem da forma — eram a fonte mais provável de números
errados). Sem a probabilidade da casa sem margem quando a fonte é a Pinnacle (não acrescenta nada e confunde).

Blocos do contexto (ValueBet.context, preenchido pelo pipeline): passam tal e qual para o pedido. Todos são
opcionais: um bloco ausente ou vazio tira a secção correspondente da explicação (explanation.available_topics), e o
LLM é instruído a não a escrever. Chaves combinadas com os outros módulos:

- "home_team" / "away_team" (patterns.py + strength.py): posição, pontos, forma ("form_last_6"), registo em casa ou
  fora, golos por jogo, % de mais de 2,5 e de ambas marcam, últimos jogos com o nível do adversário,
  "points_vs_expected". Aqui junta-se "form_last_6_counts" ("4V 1E 1D"). Secções "form" e "market".
- "head_to_head" (patterns.py): lista de textos "dd/mm/aaaa A 2-1 B", o mais recente primeiro. Secção "h2h".
- "tactics" (espn_context.py / tactics.py): {"home_profile", "away_profile", "records": [{"side", "team",
  "opponent_profile", "games", "points_per_game", "expected_points_per_game", "sample_label", "sentence"}], "note"},
  o registo mais forte primeiro. A "sentence" (com o "sample_label", ex.: "amostra pequena") é citada palavra por
  palavra. Secção "tactics" (só contexto: os registos contra perfis não preveem resultados).
- "midweek" (espn_context.py / fatigue.py): {"home": {"team", "competition", "days_ago", "facts",
  "confidence_label"}, "away": {…}, "note"}, só com as equipas que jogaram fora da liga nos últimos dias.
  "fatigue" é aceite como sinónimo e passa a "midweek" no pedido. Secção "fatigue".
- "corners" (corner_screen.corner_context): {"expected_home", "expected_away", "expected_total", "source"
  ("pinnacle" ou "corners_model"), "lines": [{"market", "margin_pct", "source", "selections"}], "label",
  "confidence_label"}. Numa aposta de cantos sem a Pinnacle ("source": "corners_model") a fonte da probabilidade
  passa a "corners_model". Secção "market".
- "cup" ou "no_model" (pipeline._scan_market): {"note"}, nas taças e nas ligas sem histórico. Não há modelo: a
  probabilidade dele não vai no pedido. Os outros blocos vêm da ESPN (espn_match.py), com a forma em todas as
  competições ("scope") e, com poucos jogos conhecidos, "sample_label".
- "style" (style.py): {"home", "away"}, o estilo medido de cada equipa: construção, defesa, transições, bolas paradas
  e jogadores. Secções "reading" e "tactics".
- "probability_source" (opcional): sobrepõe a fonte da probabilidade ("pinnacle", "model_and_bookmaker",
  "corners_model"); não vai como bloco para o pedido.
"""

from __future__ import annotations

from typing import Any

NO_NEWS = "(no recent news found)"
# Nomes dos mercados que ainda não estão em markets.MARKET_NAMES (o de lá prevalece).
EXTRA_MARKET_NAMES = {"corners": "Cantos"}


def form_counts(form: str) -> str:
    """ "VVEDVV" → "4V 1E 1D"."""
    return f"{form.count('V')}V {form.count('E')}E {form.count('D')}D"


def probability_source(bet: Any, context: dict) -> str:
    """De onde vem a probabilidade da aposta ("pinnacle", "corners_model" ou "model_and_bookmaker")."""
    if explicit := context.get("probability_source"):
        return str(explicit)
    if bet.reference_probability is not None:
        return "pinnacle"
    corners = context.get("corners")
    if bet.market.startswith("corners") and isinstance(corners, dict) and corners.get("source") == "corners_model":
        return "corners_model"
    return "model_and_bookmaker"


def context_blocks(raw: dict) -> dict:
    """Blocos do contexto prontos para o pedido (sinónimos resolvidos, contagens da forma, vazios fora)."""
    context = {k: v for k, v in dict(raw).items() if v not in (None, [], {}, "")}
    context.pop("probability_source", None)
    if "fatigue" in context:
        fatigue = context.pop("fatigue")
        context.setdefault("midweek", fatigue)
    for side in ("home_team", "away_team"):
        team = context.get(side)
        if isinstance(team, dict) and team.get("form_last_6"):
            context[side] = team | {"form_last_6_counts": form_counts(team["form_last_6"])}
    return context


def build_payload(bet: Any, news: list[Any], market_names: dict[str, str], min_edge: float = 0.02) -> dict:
    """Pedido ao LLM para uma aposta (ValueBet) e as suas notícias (NewsItem).

    Args:
        bet: Aposta candidata (betai.value.ValueBet), com o contexto do pipeline em bet.context.
        news: Notícias do jogo.
        market_names: Nomes dos mercados para o LLM (betai.markets.MARKET_NAMES).
        min_edge: Valor mínimo das apostas de valor (se a aposta não trouxer o seu).

    Returns:
        Dicionário pronto para JSON, sem chaves de valor None.
    """
    names = EXTRA_MARKET_NAMES | market_names
    source = probability_source(bet, bet.context)
    required = bet.required_edge if bet.required_edge is not None else min_edge
    boosted = bet.event.boosted.get(bet.selection) if bet.market == "1x2" else None
    payload = {
        "match": f"{bet.event.home} - {bet.event.away}", "league": bet.league,
        "kickoff_utc": bet.event.kickoff.isoformat(), "market": names.get(bet.market, bet.market),
        "selection": bet.selection_label, "odds": bet.odds, "bookmaker": bet.event.bookmaker,
        "boosted_from": boosted, "alternatives": bet.alternatives or None,
        "probability_pct": round(100 * bet.probability, 1), "probability_source": source,
        "odds_implied_pct": round(100 / bet.odds, 1), "fair_odds": round(1 / bet.probability, 2),
        "min_odds_for_value": None if bet.filler or bet.high else round((1 + required) / bet.probability, 2),
        "expected_value_pct": round(100 * bet.edge, 1),
        "market_probability_pct": None if source == "pinnacle" else round(100 * bet.market_probability, 1),
        "model_probability_pct": None if {"cup", "no_model"} & set(bet.context)
        else round(100 * bet.model_probability, 1),
        "model_expected_goals": [round(bet.prediction.expected_home, 2), round(bet.prediction.expected_away, 2)]
        if bet.prediction else None,
        "is_complement": bet.filler, "is_high_probability_list": bet.high,
        **context_blocks(bet.context),
        "news": [n.as_text() for n in news] or [NO_NEWS],
    }
    return {k: v for k, v in payload.items() if v is not None}
