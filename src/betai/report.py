"""Relatório diário em texto (pt-PT) para o Telegram."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from zoneinfo import ZoneInfo

from .tracker import Performance
from .value import ValueBet

RESULT_ICONS = {"won": "✅", "lost": "❌", "pending": "⏳"}

KEYCAPS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"]
VERDICT_LABELS = {"confirm": "✅ confirmada pela análise", "caution": "⚠️ cautela: stake reduzida a metade"}
TELEGRAM_LIMIT = 4096


@dataclass
class DayReport:
    """Tudo o que entra no relatório do dia.

    Attributes:
        day: Dia do relatório.
        bets: Apostas finais (com stake).
        matches_analysed: Jogos com odds e modelo.
        candidates: Apostas com valor antes da análise de notícias.
        avoided: Candidatas retiradas pela análise (jogo e motivo).
        skipped: Problemas da execução (ligas sem odds, equipas sem dados…).
        recent: Desempenho dos últimos 30 dias.
        overall: Desempenho desde o início.
    """

    day: date
    bets: list[ValueBet]
    matches_analysed: int
    candidates: int
    avoided: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    recent: Performance | None = None
    overall: Performance | None = None


def _pct(value: float, digits: int = 1) -> str:
    """Percentagem em formato português ("2,5%")."""
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def _eur(value: float) -> str:
    """Euros em formato português ("2,50 €")."""
    return f"{value:.2f} €".replace(".", ",")


def _odds(value: float) -> str:
    """Odd com vírgula ("2,50")."""
    return f"{value:.2f}".replace(".", ",")


@dataclass
class EveningReport:
    """Performance das apostas sugeridas num dia.

    Attributes:
        day: Dia.
        picks: Apostas dos jogos jogados nesse dia, já liquidadas quando há resultado.
        day_totals: Totais do dia.
        value_totals: Totais só das apostas com valor.
        filler_totals: Totais só das de complemento.
        recent: Últimos 30 dias.
        overall: Desde o início.
        review: Comentário do LLM.
    """

    day: date
    picks: list[dict]
    day_totals: Performance
    value_totals: Performance
    filler_totals: Performance
    recent: Performance | None = None
    overall: Performance | None = None
    review: str = ""


class ReportBuilder:
    """Monta as mensagens do relatório."""

    def __init__(self, timezone: str = "Europe/Lisbon", bankroll: float | None = None) -> None:
        """Cria o construtor.

        Args:
            timezone: Fuso horário das horas dos jogos.
            bankroll: Banca em euros (None = só percentagens).
        """
        self.tz = ZoneInfo(timezone)
        self.bankroll = bankroll

    def stake_text(self, stake: float) -> str:
        """Stake em percentagem e, se houver banca, em euros."""
        return _pct(stake) + (f" da banca ({_eur(stake * self.bankroll)})" if self.bankroll else " da banca")

    def bet_block(self, number: int, bet: ValueBet) -> str:
        """Bloco de uma aposta."""
        kickoff = bet.event.kickoff.astimezone(self.tz)
        lines = [
            f"{KEYCAPS[number] if number < len(KEYCAPS) else f'{number + 1}.'} {bet.league} · {kickoff:%d/%m %H:%M}",
            f"⚽ {bet.event.home} – {bet.event.away}",
            f"👉 {bet.selection_label} @ {_odds(bet.odds)} ({bet.event.bookmaker})",
            f"📊 Probabilidade {_pct(bet.probability, 0)} (modelo {_pct(bet.model_probability, 0)} · "
            f"mercado {_pct(bet.market_probability, 0)}) · valor esperado {'+' if bet.edge >= 0 else ''}"
            f"{_pct(bet.edge)}",
            f"💰 Stake: {self.stake_text(bet.stake)}",
        ]
        if bet.filler:
            lines.insert(1, "🔸 Aposta de complemento (para o mínimo diário): sem o valor mínimo, stake reduzida")
        home, away = bet.context.get("home_team"), bet.context.get("away_team")
        if home and away:
            lines.append(f"📈 Forma: {bet.event.home} {home['form_last_6']} ({home['record_home']} em casa) · "
                         f"{bet.event.away} {away['form_last_6']} ({away['record_away']} fora)")
            lines.append(f"🥅 Golos/jogo: {bet.event.home} "
                         f"{home['goals_for_per_game']}-{home['goals_against_per_game']} · {bet.event.away} "
                         f"{away['goals_for_per_game']}-{away['goals_against_per_game']} · "
                         f"+2,5: {home['over25_pct']}% / {away['over25_pct']}%")
        if bet.context.get("head_to_head"):
            lines.append("🔁 Últimos confrontos: " + " | ".join(bet.context["head_to_head"][:3]))
        lines += [f"📰 {n}" for n in bet.news]
        if bet.analysis:
            lines.append(f"🧠 {bet.analysis}")
        lines += [f"⚠️ {r}" for r in bet.risks]
        if bet.verdict in VERDICT_LABELS:
            lines.append(VERDICT_LABELS[bet.verdict])
        lines.append(bet.event.url)
        return "\n".join(lines)

    def performance_text(self, label: str, perf: Performance | None) -> str:
        """Linha do desempenho (vazia se ainda não houver apostas liquidadas)."""
        if not perf or not perf.settled:
            return ""
        roi = f" · ROI {_pct(perf.roi)}" if perf.roi is not None else ""
        profit = _pct(perf.profit) if perf.profit < 0 else f"+{_pct(perf.profit)}"
        euros = f" ({_eur(perf.profit * self.bankroll)})" if self.bankroll else ""
        return f"{label}: {perf.won}/{perf.settled} ganhas · resultado {profit} da banca{euros}{roi}"

    def build(self, report: DayReport) -> list[str]:
        """Mensagens do relatório (divididas para caberem no limite do Telegram)."""
        exposure = sum(b.stake for b in report.bets)
        fillers = sum(b.filler for b in report.bets)
        head = [f"🎯 Betting-AI · análises de {report.day:%d/%m/%Y}",
                f"{report.matches_analysed} jogos analisados · {report.candidates} com valor · "
                f"{len(report.bets)} apostas sugeridas" + (f" ({fillers} de complemento)" if fillers else "")]
        if report.bets:
            head.append(f"Exposição total: {self.stake_text(exposure)}")
        elif not report.matches_analysed:
            head.append("❌ Não foi possível obter odds de nenhum jogo hoje: não há apostas (ver avisos no fim).")
        else:
            head.append("Nenhum jogo das próximas horas cumpre os critérios mínimos (odds e modelo vs mercado).")
        blocks = ["\n".join(head)] + [self.bet_block(i, b) for i, b in enumerate(report.bets)]
        footer = []
        if report.avoided:
            footer.append("🚫 Retiradas pela análise de notícias:\n" + "\n".join(f"• {a}" for a in report.avoided))
        perf = [t for t in (self.performance_text("📒 Últimos 30 dias", report.recent),
                            self.performance_text("📒 Desde o início", report.overall)) if t]
        pending = report.overall.pending if report.overall else 0
        if perf or pending:
            footer.append("\n".join(perf + ([f"⏳ {pending} apostas por liquidar"] if pending else [])))
        if report.skipped:
            footer.append("ℹ️ " + "\n• ".join(["Avisos:", *report.skipped]))
        footer.append("Valores estimados, não garantias. Aposta só o que podes perder.")
        blocks.append("\n\n".join(footer))
        return self._split(blocks)

    def _signed(self, value: float) -> str:
        """Resultado em % da banca com sinal e, se houver banca, em euros ("+1,2% (+1,20 €)")."""
        sign = "+" if value >= 0 else ""
        euros = f" ({sign}{_eur(value * self.bankroll)})" if self.bankroll else ""
        return f"{sign}{_pct(value)}{euros}"

    def build_evening(self, report: EveningReport) -> list[str]:
        """Mensagens da análise de performance do fim do dia."""
        head = [f"🌙 Betting-AI · performance de {report.day:%d/%m/%Y}"]
        if not report.picks:
            head.append("Hoje não houve jogos com apostas sugeridas.")
            return self._split(["\n".join(head)])
        lines = []
        for pick in report.picks:
            icon = RESULT_ICONS.get(pick["status"], "⏳")
            score = f" · {pick['score']}" if pick.get("score") else " · por terminar ou sem resultado ainda"
            result = f" · {self._signed(pick['profit'])}" if pick["status"] != "pending" else ""
            tag = " 🔸" if pick.get("filler") else ""
            lines.append(f"{icon} {pick['match']}{score}\n    {pick.get('selection_label', pick['selection'])} @ "
                         f"{_odds(pick['odds'])} · stake {_pct(pick['stake'])}{result}{tag}")
        day = report.day_totals
        summary = [f"📊 Dia: {day.won}/{day.settled} ganhas · resultado {self._signed(day.profit)}"
                   + (f" · ROI {_pct(day.roi)}" if day.roi is not None else "")]
        if report.value_totals.settled and report.filler_totals.settled:
            summary.append(f"   Com valor: {self._signed(report.value_totals.profit)} · "
                           f"de complemento 🔸: {self._signed(report.filler_totals.profit)}")
        if day.pending:
            summary.append(f"⏳ {day.pending} por liquidar: entram no balanço quando houver resultado")
        summary += [t for t in (self.performance_text("📒 Últimos 30 dias", report.recent),
                                self.performance_text("📒 Desde o início", report.overall)) if t]
        blocks = ["\n".join(head), "\n".join(lines), "\n".join(summary)]
        if report.review:
            blocks.append(f"🧠 {report.review}")
        return self._split(blocks)

    @staticmethod
    def _split(blocks: list[str]) -> list[str]:
        """Junta os blocos em mensagens até ao limite do Telegram, sem cortar um bloco a meio."""
        messages, current = [], ""
        for block in blocks:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) > TELEGRAM_LIMIT and current:
                messages.append(current)
                candidate = block
            current = candidate[:TELEGRAM_LIMIT]
        if current:
            messages.append(current)
        return messages
