"""Probabilidades justas (sem a margem da casa) a partir de odds."""

from __future__ import annotations


def devig_power(odds: dict[str, float]) -> dict[str, float]:
    """Probabilidades sem margem pelo método da potência (p_i = (1/odd_i)^k, com soma 1).

    Ao contrário da normalização proporcional, tira mais margem aos azarões do que aos favoritos, como as casas
    fazem (viés favorito–azarão).
    """
    inverse = {k: 1 / o for k, o in odds.items()}
    low, high = 0.5, 3.0
    for _ in range(60):
        k = (low + high) / 2
        if sum(v ** k for v in inverse.values()) > 1:
            low = k
        else:
            high = k
    k = (low + high) / 2
    raw = {key: v ** k for key, v in inverse.items()}
    total = sum(raw.values())
    return {key: v / total for key, v in raw.items()}
