"""Folhas de jogo para o contexto de cansaço: ficheiro (SheetStore) e recolha na ESPN (EspnSheetSource).

Pedidos à ESPN por relatório (o bot corre na véspera):
  * placares das competições que não são liga (Europa e taças), só do mês dos últimos `lookback_days` dias: 16
    competições → 16 a 32 pedidos (o parâmetro `dates` aceita um mês; intervalos não funcionam);
  * um resumo por jogo terminado fora da liga, nesses dias, de uma equipa que joga a seguir: 0 a ~20 pedidos;
  * jogos da liga: nenhum pedido novo, as folhas vêm dos resumos que formations.EspnFormations já pede.
Um jogo terminado não muda: cada folha fica guardada até ter mais de `keep_days` dias (o núcleo de habituais usa
~50 dias).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from datetime import date, datetime, timedelta
from pathlib import Path

from .espn import EspnClient
from .fatigue import Appearance, TeamSheet, parse_summary

log = logging.getLogger(__name__)

#: Competições a vigiar além das ligas (códigos da ESPN). A Taça da Liga portuguesa não existe na ESPN.
OTHER_COMPETITIONS = ("uefa.champions", "uefa.europa", "uefa.europa.conf", "uefa.champions_qual",
                      "uefa.europa_qual", "uefa.europa.conf_qual", "uefa.super_cup", "eng.fa", "eng.league_cup",
                      "esp.copa_del_rey", "ita.coppa_italia", "ger.dfb_pokal", "fra.coupe_de_france",
                      "por.taca.portugal", "esp.super_cup", "ita.super_cup")


class SheetStore:
    """Folhas de jogo num ficheiro JSON: {"<id do jogo>:<id da equipa>": {...folha...}}.

    Cada folha guarda o contexto do jogo e os jogadores utilizados em forma compacta
    ([id, titular 0/1, minuto de entrada, minuto de saída]).
    """

    def __init__(self, path: Path, keep_days: int = 70) -> None:
        """Lê o ficheiro (vazio se não existir ou estiver estragado: as folhas voltam a encher-se).

        Args:
            path: Ficheiro JSON.
            keep_days: Ao gravar, apagam-se as folhas com mais destes dias.
        """
        self.path = path
        self.keep_days = keep_days
        self.data: dict[str, dict] = {}
        if path.exists():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                self.data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError) as exc:
                log.warning("Folhas de jogo ilegíveis (%s): começa vazio", exc)

    def has_event(self, event_id: str) -> bool:
        """Se o jogo já foi lido (as duas equipas ficam guardadas ao mesmo tempo)."""
        return any(key.startswith(f"{event_id}:") for key in self.data)

    def add(self, sheets: Iterable[TeamSheet]) -> None:
        """Guarda folhas (substitui as do mesmo jogo e equipa)."""
        for s in sheets:
            self.data[f"{s.event_id}:{s.team_id}"] = {
                "kickoff": s.kickoff.isoformat(), "competition": s.competition, "team_id": s.team_id,
                "team_name": s.team_name, "home_away": s.home_away, "neutral": s.neutral,
                "opponent_id": s.opponent_id, "opponent_name": s.opponent_name, "city": s.city, "country": s.country,
                "length": s.length, "extra_time": s.extra_time, "penalties": s.penalties, "goals_for": s.goals_for,
                "goals_against": s.goals_against,
                "appearances": [[a.player_id, int(a.starter), a.minute_on, a.minute_off] for a in s.appearances]}

    @staticmethod
    def _sheet(key: str, row: dict) -> TeamSheet:
        """Folha a partir de uma entrada do ficheiro."""
        fields = {k: v for k, v in row.items() if k not in ("kickoff", "appearances")}
        return TeamSheet(event_id=key.split(":", 1)[0], kickoff=datetime.fromisoformat(row["kickoff"]), **fields,
                         appearances=tuple(Appearance(str(p), bool(s), int(on), int(off))
                                           for p, s, on, off in row["appearances"]))

    def team(self, team_id: str, before: datetime) -> list[TeamSheet]:
        """Folhas da equipa em jogos que começaram antes de `before`, por ordem cronológica."""
        out = []
        for key, row in self.data.items():
            if row.get("team_id") == team_id and datetime.fromisoformat(row["kickoff"]) < before:
                try:
                    out.append(self._sheet(key, row))
                except (KeyError, TypeError, ValueError):
                    continue
        return sorted(out, key=lambda s: s.kickoff)

    def team_ids(self, competition: str) -> dict[str, str]:
        """Nome ESPN → id ESPN das equipas com folhas nessa competição (para ligar aos nomes dos resultados)."""
        return {row["team_name"]: row["team_id"] for row in self.data.values()
                if row.get("competition") == competition and row.get("team_name") and row.get("team_id")}

    def prune(self, today: date) -> None:
        """Apaga as folhas com mais de `keep_days` dias."""
        oldest = (today - timedelta(days=self.keep_days)).isoformat()
        self.data = {k: v for k, v in self.data.items() if str(v.get("kickoff", ""))[:10] >= oldest}

    def save(self, today: date | None = None) -> None:
        """Grava (compacto), depois de apagar as folhas antigas se `today` for dado."""
        if today is not None:
            self.prune(today)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


class EspnSheetSource:
    """Junta às folhas guardadas os jogos fora da liga (Europa e taças) dos últimos dias de certas equipas."""

    def __init__(self, client: EspnClient, store: SheetStore, budget: int = 60, lookback_days: int = 8) -> None:
        """Cria a fonte.

        Args:
            client: Cliente da ESPN (partilhado com a recolha das formações).
            store: Folhas guardadas.
            budget: Máximo de pedidos por execução (placares + resumos).
            lookback_days: Quantos dias para trás procurar jogos fora da liga.
        """
        self.client = client
        self.store = store
        self.budget = budget
        self.lookback_days = lookback_days
        self.calls = 0
        self._boards: dict[tuple[str, str], dict | None] = {}

    def _get(self, competition: str, kind: str, params: dict) -> dict | None:
        """Pedido com contagem e limite."""
        if self.calls >= self.budget or self.client.blocked:
            return None
        self.calls += 1
        return self.client.get(competition, kind, params)

    def _board(self, competition: str, month: str) -> dict | None:
        """Placar mensal de uma competição (pedido uma vez por execução, mesmo com várias ligas)."""
        key = (competition, month)
        if key not in self._boards:
            self._boards[key] = self._get(competition, "scoreboard", {"dates": month, "limit": 500})
        return self._boards[key]

    @staticmethod
    def months(today: date, lookback_days: int) -> list[str]:
        """Meses AAAAMM que cobrem os últimos `lookback_days` dias."""
        first = f"{today - timedelta(days=lookback_days):%Y%m}"
        return [first] if first == f"{today:%Y%m}" else [first, f"{today:%Y%m}"]

    def refresh(self, team_ids: set[str], today: date) -> int:
        """Lê os jogos fora da liga, terminados nos últimos dias, das equipas indicadas; devolve quantos guardou.

        Nunca lança exceção: sem resposta da ESPN, ficam só as folhas que já havia.
        """
        if not team_ids:
            return 0
        since = (today - timedelta(days=self.lookback_days)).isoformat()
        wanted: set[tuple[str, str, str]] = set()
        for competition in OTHER_COMPETITIONS:
            for month in self.months(today, self.lookback_days):
                for event in (self._board(competition, month) or {}).get("events") or []:
                    comp = (event.get("competitions") or [{}])[0]
                    ids = {str((c.get("team") or {}).get("id")) for c in comp.get("competitors") or []}
                    done = ((comp.get("status") or {}).get("type") or {}).get("completed")
                    if done and ids & team_ids and str(event.get("date", ""))[:10] >= since:
                        wanted.add((str(event.get("date")), competition, str(event.get("id"))))
        added = 0
        for _, competition, event_id in sorted(wanted, reverse=True):  # os mais recentes primeiro
            if self.store.has_event(event_id):
                continue
            summary = self._get(competition, "summary", {"event": event_id})
            if summary and (sheets := parse_summary(summary, competition)):
                self.store.add(sheets)
                added += 1
        return added
