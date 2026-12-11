"""Notícias recentes de um jogo (lesões, castigos, onzes, contexto) pelo Bing News RSS."""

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

log = logging.getLogger(__name__)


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

    def __init__(self, session: requests.Session, max_age_hours: int = 72, limit: int = 10) -> None:
        """Cria a pesquisa.

        Args:
            session: Sessão HTTP partilhada.
            max_age_hours: Idade máxima das notícias.
            limit: Máximo de notícias por jogo.
        """
        self.session = session
        self.max_age = timedelta(hours=max_age_hours)
        self.limit = limit

    def for_match(self, home: str, away: str, market: str, now: datetime) -> list[NewsItem]:
        """Notícias recentes que falam das duas equipas (por pesquisa conjunta). Nunca lança exceção."""
        url = self.URL.format(query=quote_plus(f'"{home}" "{away}"'), market=market)
        try:
            response = self.session.get(url, timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
        except requests.RequestException as exc:
            log.warning("Notícias de %s - %s indisponíveis: %s", home, away, exc)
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
        return sorted(items, key=lambda i: i.published or epoch, reverse=True)[: self.limit]
