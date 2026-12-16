"""Estado das páginas da Betano (o objeto "initial_state" que o site usa para se desenhar).

O estado vinha embutido na página. Desde a versão do site de 16/12/2026 a página só diz onde ele está
(`const apiPath = "/api/…"`) e o browser vai buscá-lo em JSON, sem sessão; o robots.txt permite esse caminho. Lê-se como
o browser: se a página ainda trouxer o estado, usa-se esse; senão, segue-se o endereço que ela indica.
"""

from __future__ import annotations

import json
import re
from urllib.parse import urljoin

import requests

from .http import DEFAULT_TIMEOUT

BASE = "https://www.betano.pt"
_STATE = re.compile(r'window\["initial_state"\]\s*=\s*(\{.*?\})\s*</script>', re.S)
_API_PATH = re.compile(r'\bapiPath\s*=\s*"(/api/[^"]*)"')


def embedded_state(html: str) -> dict | None:
    """Estado embutido na página (None se não houver ou se não for JSON válido)."""
    found = _STATE.search(html)
    try:
        state = json.loads(found.group(1)) if found else None
    except ValueError:
        return None
    return state if isinstance(state, dict) else None


def fetch_state(session: requests.Session, url: str) -> dict | None:
    """Descarrega uma página da Betano e devolve o seu estado.

    Args:
        session: Sessão HTTP partilhada.
        url: Endereço da página (liga, jogo ou página inicial).

    Returns:
        O estado, ou None se a página não o trouxer nem indicar onde está.

    Raises:
        requests.RequestException: se o site recusar ou falhar um dos pedidos.
    """
    response = session.get(url, timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    state = embedded_state(response.text)
    path = None if state else _API_PATH.search(response.text)
    if not path:
        return state
    response = session.get(urljoin(BASE, path.group(1)), timeout=DEFAULT_TIMEOUT)
    response.raise_for_status()
    try:
        state = json.loads(response.text)
    except ValueError:
        return None
    return state if isinstance(state, dict) else None
