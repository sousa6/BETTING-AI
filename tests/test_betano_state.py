"""Estado das páginas da Betano: embutido (site antigo) ou no endereço que a página indica (site de 16/12/2026)."""

import json
from pathlib import Path

import pytest
import requests

from betai.betano_state import embedded_state, fetch_state, league_paths
from betai.bookmakers import Betano, BookmakerUnavailable
from betai.boosts import BetanoBoosts

FIXTURES = Path(__file__).parent / "fixtures"
SHELL = '<script>(function () { const apiPath = "/api/sport/x/"; window[\'initial_state\'] = data; })();</script>'


class Site:
    """Site falso: endereço → texto (um endereço em falta responde 403)."""

    def __init__(self, pages):
        self.pages, self.urls = pages, []

    def get(self, url, timeout=None):
        self.urls.append(url)
        response = requests.Response()
        response.status_code = 200 if url in self.pages else 403
        response._content = self.pages.get(url, "").encode()
        response.encoding = "utf-8"
        return response


def new_site(url, state):
    return Site({url: SHELL, "https://www.betano.pt/api/sport/x/": state})


def test_embedded_state_needs_no_second_request():
    site = Site({"u": '<script>window["initial_state"] = {"data": 1}</script>'})
    assert fetch_state(site, "u") == {"data": 1} and site.urls == ["u"]


def test_the_new_site_is_read_from_the_path_the_page_gives():
    site = new_site("u", '{"data": 2}')
    assert fetch_state(site, "u") == {"data": 2} and len(site.urls) == 2


def test_the_home_page_state_is_at_the_api_root():
    home = SHELL.replace("/api/sport/x/", "/api/")
    assert fetch_state(Site({"u": home, "https://www.betano.pt/api/": '{"data": 3}'}), "u") == {"data": 3}


def test_pages_without_usable_state_give_none():
    assert fetch_state(Site({"u": "<html>bloqueado</html>"}), "u") is None
    assert fetch_state(new_site("u", "<html>"), "u") is None and fetch_state(new_site("u", "[]"), "u") is None
    with pytest.raises(requests.RequestException):
        fetch_state(Site({"u": SHELL}), "u")


def test_league_match_and_boosts_work_on_the_new_site():
    league = embedded_state((FIXTURES / "betano_league.html").read_text(encoding="utf-8"))
    url = Betano.URL.format(path="p")
    events = Betano(new_site(url, json.dumps(league)), {1: "p"}).fetch(1)
    assert [e.home for e in events] == ["Estoril", "CS Marítimo"]
    with pytest.raises(BookmakerUnavailable):
        Betano(Site({url: SHELL}), {1: "p"}).fetch(1)

    match = embedded_state((FIXTURES / "betano_match.html").read_text(encoding="utf-8"))
    assert Betano(new_site(events[0].url, json.dumps(match)), {}).markets(events[0])

    boosts = BetanoBoosts(new_site(BetanoBoosts.URL, '{"structureComponents": {"betsofday": {"banners": []}}}'))
    assert boosts.fetch() == [] and len(boosts.session.urls) == 2


def embedded(state):
    return f'<script>window["initial_state"] = {json.dumps(state)}</script>'


def football_page(*urls):
    """Página geral do futebol: para onde o site manda os endereços de ligas que já não existem."""
    return {"data": {"regionGroups": [{"regions": [{"leagues": [{"url": u} for u in urls]}, {}]}, {}]}}


@pytest.mark.parametrize(("old", "new"), [
    ("uefa-liga-conferencia/liga-conferencia/434", "uefa-liga-conferencia/liga-conferencia/434g"),
    ("italia/serie-a/1635", "italia/serie-a/99"),
])
def test_a_league_whose_number_changed_is_followed_by_name(old, new):
    home = football_page("/sport/futebol/italia/serie-b/10210/", f"/sport/futebol/{new}/")
    league = (FIXTURES / "betano_league.html").read_text(encoding="utf-8")
    site = Site({Betano.URL.format(path=old): embedded(home), Betano.URL.format(path=new): league})
    assert [e.home for e in Betano(site, {1: old}).fetch(1)] == ["Estoril", "CS Marítimo"]
    assert len(site.urls) == 2


def test_a_league_that_is_not_listed_is_unavailable():
    old = "italia/taca-de-italia/10815"
    site = Site({Betano.URL.format(path=old): embedded(football_page("/sport/futebol/italia/serie-b/10210/"))})
    with pytest.raises(BookmakerUnavailable, match="já não existe"):
        Betano(site, {1: old}).fetch(1)
    assert len(site.urls) == 1


def test_only_the_football_page_lists_leagues():
    assert league_paths(None) is None and league_paths({"data": {"blocks": []}}) is None
    assert league_paths(football_page("/sport/futebol/a/b/1/", "/outro/")) == ["a/b/1"]
