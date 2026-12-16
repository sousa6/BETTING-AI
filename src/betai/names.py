"""Correspondência entre os nomes das equipas na casa de apostas e nos dados de resultados.

A Betclic escreve "Sporting CP" e o football-data "Sp Lisbon". Primeiro tenta-se uma comparação por palavras
(sem acentos, sem siglas genéricas, aceitando abreviaturas: "Man" → "Manchester"); os nomes que ficam por resolver vão
ao LLM, que só pode escolher entre as equipas da mesma liga. As respostas ficam guardadas no estado, para não repetir.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from difflib import SequenceMatcher

from .llm import LLMClient, LLMError

log = logging.getLogger(__name__)

# Siglas e artigos que não distinguem equipas (FC Porto ↔ Porto; "Al" abre quase todos os nomes sauditas).
GENERIC_TOKENS = {"fc", "cf", "sc", "ac", "cd", "sd", "ud", "afc", "as", "ss", "us", "ssc", "sv", "vfb", "vfl", "tsg",
                  "bv", "fsv", "club", "de", "da", "do", "of", "the", "rc", "rcd", "ca", "cp", "ogc", "losc", "1", "al"}

MAPPING_SYSTEM = """Match football team names from a bookmaker to the names used in a results database, same league.
For each bookmaker name, answer the database name of THE SAME club, or null if none of the list is that club.
Use only names from the database list, each at most once.
Reply with JSON: {"mapping": {"<bookmaker name>": "<database name or null>"}}"""


def tokens(name: str) -> list[str]:
    """Palavras significativas de um nome, sem acentos nem pontuação."""
    text = unicodedata.normalize("NFKD", name.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.split(r"[^a-z0-9]+", text) if t and t not in GENERIC_TOKENS]


def similarity(bookmaker_name: str, data_name: str) -> float:
    """Semelhança 0-1 entre dois nomes: palavras em comum (ou abreviaturas) e semelhança do texto."""
    a, b = tokens(bookmaker_name), tokens(data_name)
    if not a or not b:
        return 0.0

    def covered(token: str, others: list[str]) -> bool:
        return any(o == token or (len(token) >= 3 and o.startswith(token)) or (len(o) >= 3 and token.startswith(o))
                   for o in others)

    overlap = (sum(covered(t, a) for t in b) / len(b) + sum(covered(t, b) for t in a) / len(a)) / 2
    return 0.7 * overlap + 0.3 * SequenceMatcher(None, " ".join(a), " ".join(b)).ratio()


class TeamMatcher:
    """Traduz nomes da casa de apostas para nomes dos dados, por liga."""

    def __init__(self, cache: dict, llm: LLMClient | None = None, threshold: float = 0.75,
                 margin: float = 0.15) -> None:
        """Cria o tradutor.

        Args:
            cache: Secção do estado com as traduções já feitas ({liga: {nome_casa: nome_dados}}); é alterada.
            llm: Cliente LLM para os nomes difíceis (None = só comparação por palavras).
            threshold: Semelhança mínima para aceitar sem LLM.
            margin: Diferença mínima para o segundo melhor (evita confundir "Man City" e "Man United").
        """
        self.cache = cache
        self.llm = llm
        self.threshold = threshold
        self.margin = margin

    def resolve(self, league: str, names: list[str], candidates: list[str]) -> dict[str, str]:
        """Traduções dos nomes que foi possível resolver.

        Args:
            league: Código da liga.
            names: Nomes da casa de apostas.
            candidates: Equipas da liga nos dados.
        """
        known = self.cache.setdefault(league, {})
        result: dict[str, str] = {}
        pending = []
        for name in dict.fromkeys(names):
            if known.get(name) in candidates:
                result[name] = known[name]
                continue
            ranked = sorted(((similarity(name, c), c) for c in candidates), reverse=True)
            best = ranked[0] if ranked else (0.0, "")
            second = ranked[1][0] if len(ranked) > 1 else 0.0
            if best[0] >= self.threshold and best[0] - second >= self.margin:
                result[name] = known[name] = best[1]
            else:
                pending.append(name)
        if pending and self.llm:
            for name, data_name in self._ask_llm(pending, candidates, used=set(result.values())).items():
                result[name] = known[name] = data_name
        unresolved = [n for n in names if n not in result]
        if unresolved:
            log.info("Equipas sem correspondência em %s: %s", league, ", ".join(unresolved))
        return result

    def _ask_llm(self, names: list[str], candidates: list[str], used: set[str]) -> dict[str, str]:
        """Pergunta ao LLM; só aceita nomes da lista, ainda não usados e sem repetições."""
        user = json.dumps({"bookmaker_names": names, "database_names": candidates}, ensure_ascii=False)
        try:
            answer = self.llm.json(MAPPING_SYSTEM, user) if self.llm else {}
        except LLMError as exc:
            log.warning("LLM indisponível para os nomes das equipas: %s", exc)
            return {}
        mapping = answer.get("mapping") if isinstance(answer.get("mapping"), dict) else {}
        accepted: dict[str, str] = {}
        for name in names:
            data_name = mapping.get(name)
            if isinstance(data_name, str) and data_name in candidates and data_name not in used:
                accepted[name] = data_name
                used.add(data_name)
        return accepted
