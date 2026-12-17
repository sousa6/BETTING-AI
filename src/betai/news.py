"""Notícias recentes de um jogo (lesões, castigos, onzes, contexto) pelo Bing News RSS.

Três pesquisas por jogo: as duas equipas juntas (antevisão, onzes prováveis) e cada equipa com a palavra "lesão" na
língua da edição. A conjunta sozinha falhava ausências noticiadas sem o nome do adversário.
"""

from __future__ import annotations

import calendar
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from urllib.parse import quote_plus

import feedparser
import requests
from bs4 import BeautifulSoup

from .http import DEFAULT_TIMEOUT
from .names import tokens

log = logging.getLogger(__name__)

# "Lesão" na língua de cada edição do Bing News (news_market no config.yaml).
INJURY_WORDS = {"pt": "lesão", "es": "lesión", "it": "infortunio", "de": "verletzt", "fr": "blessure",
                "nl": "blessure", "tr": "sakatlık", "el": "τραυματισμός", "en": "injury"}


@dataclass(frozen=True)
class NewsItem:
    """Uma notícia: título, resumo, fonte e data."""

    title: str
    summary: str
    source: str
    published: datetime | None

    def as_text(self) -> str:
        """Linha para o LLM."""
        when = f"{self.published:%d/%m %H:%M}" if self.published else "?"
        return f"[{when} · {self.source}] {self.title} — {self.summary[:300]}"


class NewsSearch:
    """Pesquisa notícias de um jogo numa edição do Bing News."""

    URL = "https://www.bing.com/news/search?q={query}&format=rss&mkt={market}&qft=sortbydate%3d%221%22"

    def __init__(self, session: requests.Session, max_age_hours: int = 72, limit: int = 10,
                 team_limit: int = 5) -> None:
        """Cria a pesquisa.

        Args:
            session: Sessão HTTP partilhada.
            max_age_hours: Idade máxima das notícias.
            limit: Máximo de notícias da pesquisa conjunta.
            team_limit: Máximo de notícias da pesquisa de ausências de cada equipa.
        """
        self.session = session
        self.max_age = timedelta(hours=max_age_hours)
        self.limit = limit
        self.team_limit = team_limit

    def for_match(self, home: str, away: str, market: str, now: datetime) -> list[NewsItem]:
        """Notícias recentes do jogo e das ausências de cada equipa, sem repetições. Nunca lança exceção."""
        found = self._search(f'"{home}" "{away}"', market, now)[: self.limit]
        word = INJURY_WORDS.get(market.split("-")[0], INJURY_WORDS["en"])
        for team in (home, away):
            items = [i for i in self._search(f'"{team}" {word}', market, now) if self.mentions(i, team)]
            found += items[: self.team_limit]
        unique: dict[str, NewsItem] = {}
        for item in found:
            unique.setdefault(item.title.casefold(), item)
        return list(unique.values())

    @staticmethod
    def mentions(item: NewsItem, team: str) -> bool:
        """Se a notícia fala da equipa (o Bing devolve também notícias de outras)."""
        words = set(tokens(f"{item.title} {item.summary}"))
        wanted = tokens(team)
        return bool(wanted) and all(t in words for t in wanted)

    def _search(self, query: str, market: str, now: datetime) -> list[NewsItem]:
        """Notícias de uma pesquisa (vazio se falhar)."""
        url = self.URL.format(query=quote_plus(query), market=market)
        try:
            response = self.session.get(url, timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Notícias de %s indisponíveis: %s", query, exc)
            return []
        return self.parse(response.content, now)

    def parse(self, content: bytes | str, now: datetime) -> list[NewsItem]:
        """Notícias do feed dentro da idade máxima, das mais recentes para as mais antigas."""
        items = []
        for entry in feedparser.parse(content).entries:
            struct = entry.get("published_parsed")
            published = datetime.fromtimestamp(calendar.timegm(struct), tz=UTC) if struct else None
            if published and now - published > self.max_age:
                continue
            items.append(NewsItem(
                title=BeautifulSoup(entry.get("title", ""), "html.parser").get_text(" ", strip=True),
                summary=BeautifulSoup(entry.get("summary", ""), "html.parser").get_text(" ", strip=True),
                source=str(entry.get("news_source") or "Bing News"), published=published,
            ))
        epoch = datetime.min.replace(tzinfo=UTC)
        return sorted(items, key=lambda i: i.published or epoch, reverse=True)
