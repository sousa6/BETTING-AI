"""Sessão HTTP partilhada."""

from __future__ import annotations

import requests

DEFAULT_TIMEOUT = 20
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"


def make_session() -> requests.Session:
    """Sessão com um User-Agent de browser e língua portuguesa (as casas de apostas servem a página em pt-PT)."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Language": "pt-PT,pt;q=0.9,en;q=0.8"})
    return session
