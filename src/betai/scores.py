"""Resultados do próprio dia (placar público da ESPN), para liquidar as apostas à noite.

O football-data.co.uk só atualiza 2 a 3 vezes por semana; o placar da ESPN tem o resultado minutos depois do fim
do jogo. Não precisa de chave. Os nomes das equipas são os da ESPN ("Tottenham Hotspur"): a ligação às apostas
faz-se pela hora de início e pela semelhança dos nomes com os da casa de apostas.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import requests

from .http import DEFAULT_TIMEOUT
from .names import similarity

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FinalScore:
    """Resultado de um jogo no placar.

    Attributes:
        kickoff: Hora de início (UTC).
        home: Equipa da casa (nome da ESPN).
        away: Equipa de fora.
        home_goals: Golos da casa.
        away_goals: Golos de fora.
        completed: True se o jogo terminou.
        event_id: Identificador do jogo na ESPN (para pedir o resultado ao intervalo).
        corners: Cantos (casa, fora), quando o placar os dá ("wonCorners"); None se faltarem.
        extra_time: True se o jogo foi a prolongamento ou penáltis: os golos do placar incluem o prolongamento, e as
            apostas liquidam-se com os dos 90 minutos (ver EspnScores.regular_time).
    """

    kickoff: datetime
    home: str
    away: str
    home_goals: int
    away_goals: int
    completed: bool
    event_id: str = ""
    corners: tuple[int, int] | None = None
    extra_time: bool = False


EXTRA_TIME_STATUS = ("STATUS_FINAL_AET", "STATUS_FINAL_PEN")  # a ESPN: depois do prolongamento / dos penáltis


def _corners(sides: dict[str, dict]) -> tuple[int, int] | None:
    """Cantos de cada equipa nas estatísticas do placar ("wonCorners"); None se faltar algum."""
    found = []
    for side in ("home", "away"):
        values = [s.get("displayValue") for s in sides[side].get("statistics") or [] if s.get("name") == "wonCorners"]
        try:
            found.append(int(float(values[0])))
        except (IndexError, TypeError, ValueError):
            return None
    return found[0], found[1]


class EspnScores:
    """Lê o placar de uma liga num dia."""

    URL = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/scoreboard"

    def __init__(self, session: requests.Session) -> None:
        """Cria a fonte com a sessão HTTP partilhada."""
        self.session = session
        self._cache: dict[tuple[str, date], list[FinalScore]] = {}

    def day(self, league: str, day: date) -> list[FinalScore]:
        """Jogos da liga nesse dia (UTC). Nunca lança exceção; cada liga/dia é pedido uma vez por execução."""
        key = (league, day)
        if key not in self._cache:
            try:
                response = self.session.get(self.URL.format(league=league), params={"dates": f"{day:%Y%m%d}"},
                                            timeout=DEFAULT_TIMEOUT)
                response.raise_for_status()
                self._cache[key] = self.parse(response.json())
            except (requests.RequestException, ValueError) as exc:
                log.warning("Placar %s de %s indisponível: %s", league, day, exc)
                self._cache[key] = []
        return self._cache[key]

    @staticmethod
    def parse(data: dict) -> list[FinalScore]:
        """Converte a resposta da ESPN (jogos sem equipas, golos ou hora são ignorados)."""
        scores = []
        for event in data.get("events") or []:
            try:
                competition = event["competitions"][0]
                sides = {c["homeAway"]: c for c in competition["competitors"]}
                kickoff = datetime.fromisoformat(str(event["date"]).replace("Z", "+00:00"))
                scores.append(FinalScore(
                    kickoff=kickoff, home=sides["home"]["team"]["displayName"],
                    away=sides["away"]["team"]["displayName"], home_goals=int(sides["home"]["score"]),
                    away_goals=int(sides["away"]["score"]),
                    completed=bool(competition["status"]["type"].get("completed")), event_id=str(event.get("id", "")),
                    corners=_corners(sides),
                    extra_time=competition["status"]["type"].get("name") in EXTRA_TIME_STATUS,
                ))
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return scores

    SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/soccer/{league}/summary"

    def half_time(self, league: str, score: FinalScore) -> tuple[int, int] | None:
        """Resultado ao intervalo (golos da 1.ª parte de cada equipa, no resumo do jogo); None se faltar."""
        return self._goals_by_period(league, score, 1)

    def regular_time(self, league: str, score: FinalScore) -> tuple[int, int] | None:
        """Resultado aos 90 minutos, sem prolongamento nem penáltis; None se a ESPN não der os golos por parte."""
        return self._goals_by_period(league, score, 2)

    def _goals_by_period(self, league: str, score: FinalScore, periods: int) -> tuple[int, int] | None:
        """Golos de cada equipa somados nas primeiras `periods` partes, lidos no resumo do jogo; None se faltarem."""
        if not score.event_id:
            return None
        try:
            response = self.session.get(self.SUMMARY.format(league=league), params={"event": score.event_id},
                                        timeout=DEFAULT_TIMEOUT)
            response.raise_for_status()
            sides = {c["homeAway"]: c for c in response.json()["header"]["competitions"][0]["competitors"]}
            home, away = (sum(int(sides[s]["linescores"][i]["displayValue"]) for i in range(periods))
                          for s in ("home", "away"))
            return home, away
        except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
            log.warning("Golos por parte de %s indisponíveis: %s", score.event_id, exc)
            return None

    def find(self, league: str, kickoff: datetime, homes: list[str], aways: list[str]) -> FinalScore | None:
        """Jogo terminado que corresponde à aposta: hora de início até 3 h de diferença e nomes semelhantes.

        Procura-se entre todos os jogos: se o mais parecido ainda não acabou, devolve None (e não outro já acabado).

        Args:
            league: Liga na ESPN ("eng.1").
            kickoff: Hora de início da aposta.
            homes: Nomes da equipa da casa (o da casa de apostas e o dos dados): vale o mais parecido.
            aways: Nomes da equipa de fora.
        """
        days = {kickoff.date(), (kickoff - timedelta(hours=3)).date(), (kickoff + timedelta(hours=3)).date()}
        best, best_score = None, 0.0
        for score in (s for d in sorted(days) for s in self.day(league, d)):
            if abs(score.kickoff - kickoff) > timedelta(hours=3):
                continue
            home_sim = max(similarity(name, score.home) for name in homes)
            away_sim = max(similarity(name, score.away) for name in aways)
            if min(home_sim, away_sim) >= 0.4 and home_sim + away_sim > best_score:
                best, best_score = score, home_sim + away_sim
        return best if best and best.completed else None
