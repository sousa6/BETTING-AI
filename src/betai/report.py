"""Mensagens do Telegram (pt-PT, HTML): relatório da manhã e balanço da noite.

Pensadas para ler no telemóvel: o essencial de cada aposta em destaque (jogo, aposta, odd, stake), sempre um
"Porquê" em linguagem simples e os pormenores técnicos fora da mensagem. O texto que vem de fora (nomes, análise do
LLM) é escapado, porque a mensagem usa a formatação HTML do Telegram.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from html import escape, unescape
from zoneinfo import ZoneInfo

from .tracker import Performance
from .value import ValueBet

KEYCAPS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"]
FORM_DOTS = {"V": "🟢", "E": "🟡", "D": "🔴"}
RESULT_ICONS = {"won": "✅", "lost": "❌", "pending": "⏳"}
SEPARATOR = "──────────"
TELEGRAM_LIMIT = 4096


@dataclass
class DayReport:
    """Tudo o que entra no relatório da manhã.

    Attributes:
        day: Dia do relatório.
        bets: Apostas finais (com stake).
        matches_analysed: Jogos com odds e modelo.
        candidates: Apostas com valor antes da análise de notícias.
        avoided: Candidatas retiradas pela análise (jogo e motivo).
        skipped: Problemas da execução (ligas sem odds, equipas sem dados…).
        recent: Desempenho dos últimos 30 dias.
        overall: Desempenho desde o início.
        issued: Dia em que o relatório é enviado (por omissão, `day`): as horas dizem "hoje"/"amanhã" a partir dele.
        whole_day: Se analisa os jogos do dia inteiro (relatório antecipado) em vez das próximas 24 h.
        high: Lista "alta probabilidade" (sem stake).
        already: Apostas com valor já enviadas para o mesmo dia (num relatório anterior).
    """

    day: date
    bets: list[ValueBet]
    matches_analysed: int
    candidates: int
    avoided: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    recent: Performance | None = None
    overall: Performance | None = None
    issued: date | None = None
    whole_day: bool = False
    high: list[ValueBet] = field(default_factory=list)
    already: int = 0


@dataclass
class EveningReport:
    """Balanço das apostas dos jogos jogados num dia.

    Attributes:
        day: Dia.
        picks: Apostas dos jogos jogados nesse dia, já liquidadas quando há resultado.
        day_totals: Totais do dia.
        value_totals: Totais só das apostas com valor.
        filler_totals: Totais só das de complemento.
        recent: Últimos 30 dias.
        overall: Desde o início.
        review: Comentário do LLM.
        high: Apostas da lista "alta probabilidade" dos jogos desse dia (sem stake).
    """

    day: date
    picks: list[dict]
    day_totals: Performance
    value_totals: Performance
    filler_totals: Performance
    recent: Performance | None = None
    overall: Performance | None = None
    review: str = ""
    high: list[dict] = field(default_factory=list)


def _pct(value: float, digits: int = 1) -> str:
    """Percentagem em formato português ("2,5%")."""
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def _eur(value: float) -> str:
    """Euros em formato português ("2,50 €")."""
    return f"{value:.2f} €".replace(".", ",")


def _odds(value: float) -> str:
    """Odd com vírgula ("2,50")."""
    return f"{value:.2f}".replace(".", ",")


def form_dots(form: str) -> str:
    """Forma em bolinhas: V → 🟢, E → 🟡, D → 🔴 (do jogo mais antigo para o mais recente)."""
    return "".join(FORM_DOTS.get(letter, "") for letter in form)


def plain(text: str) -> str:
    """Texto sem as etiquetas HTML (para a consola)."""
    return unescape(re.sub(r"</?(b|i)>", "", text))


class ReportBuilder:
    """Monta as mensagens do relatório da manhã e do balanço da noite."""

    def __init__(self, timezone: str = "Europe/Lisbon", bankroll: float | None = None,
                 min_edge: float = 0.02) -> None:
        """Cria o construtor.

        Args:
            timezone: Fuso horário das horas dos jogos.
            bankroll: Banca em euros (None = só percentagens).
            min_edge: Valor esperado mínimo de uma aposta de valor (para a odd mínima a que ainda vale a pena).
        """
        self.tz = ZoneInfo(timezone)
        self.bankroll = bankroll
        self.min_edge = min_edge

    def fair_line(self, bet: ValueBet) -> str:
        """Linha da odd justa da Pinnacle e, nas apostas de valor, da odd mínima a que ainda vale a pena.

        As casas portuguesas corrigem as odds na direção da Pinnacle até ao jogo: quem aposta logo guarda o valor; se
        a odd já tiver descido abaixo da mínima, o valor acabou e a aposta deixa de valer a pena.
        """
        if bet.reference_probability is None:
            return "⚖️ <i>Sem odds da Pinnacle: hipótese estimada pelo nosso modelo</i>"
        line = f"⚖️ Odd justa {_odds(1 / bet.probability)} (Pinnacle sem margem)"
        if not bet.filler and not bet.high:
            required = self.min_edge if bet.required_edge is None else bet.required_edge
            line += f" · aposta só a <b>{_odds((1 + required) / bet.probability)}</b> ou mais"
        return line

    # ------------------------------------------------------------ partes comuns

    def signed(self, fraction: float) -> str:
        """Resultado com sinal: "+1,2% (+1,20 €)" ou "-0,5% (-0,50 €)"."""
        sign = "+" if fraction >= 0 else ""
        euros = f" ({sign}{_eur(fraction * self.bankroll)})" if self.bankroll else ""
        return f"{sign}{_pct(fraction)}{euros}"

    def when(self, bet: ValueBet, day: date) -> str:
        """Hora do jogo em linguagem simples: "hoje às 19:30", "amanhã às 13:00" ou "13/12 às 15:00"."""
        kickoff = bet.event.kickoff.astimezone(self.tz)
        delta = (kickoff.date() - day).days
        label = "hoje" if delta == 0 else "amanhã" if delta == 1 else f"{kickoff:%d/%m}"
        return f"{label} às {kickoff:%H:%M}"

    def performance_line(self, label: str, perf: Performance | None) -> str:
        """Linha do acumulado (vazia se ainda não houver apostas liquidadas)."""
        if not perf or not perf.settled:
            return ""
        line = f"📒 {label}: {perf.won} de {perf.settled} ganhas · {self.signed(perf.profit)}"
        if perf.clv is not None:
            line += f" · CLV {'+' if perf.clv >= 0 else ''}{_pct(perf.clv)}"
        return line

    # ------------------------------------------------------------ manhã

    @staticmethod
    def where(bet: ValueBet) -> str:
        """Onde apostar e quanto pagam as outras casas pela mesma seleção (ou, num boost, a odd normal)."""
        if bet.market == "1x2" and (normal := bet.event.boosted.get(bet.selection)):
            limit = f" · aposta máxima {_eur(bet.event.max_stake)}" if bet.event.max_stake else ""
            return f"🚀 <b>Boost da {escape(bet.event.bookmaker)}</b> (odd normal {_odds(normal)}){limit}"
        line = f"🏦 Na <b>{escape(bet.event.bookmaker)}</b>"
        others = [f"{escape(name)} {_odds(odds)}" for name, odds in sorted(bet.alternatives.items())]
        return line + (f" (na {' · '.join(others)})" if others else "")

    @staticmethod
    def explain(bet: ValueBet) -> str:
        """Explicação escrita pelo código, quando o LLM não deu nenhuma (nunca há aposta sem porquê)."""
        parts = []
        home, away = bet.context.get("home_team"), bet.context.get("away_team")
        if bet.market != "1x2" and bet.prediction:
            xg_home, xg_away = bet.prediction.expected_home, bet.prediction.expected_away
            goals = f"{xg_home:.1f} – {xg_away:.1f}".replace(".", ",")
            parts.append(f"O modelo espera {goals} golos ({bet.event.home} – {bet.event.away}).")
        elif bet.market != "1x2":
            pass
        elif bet.selection in ("1", "2") and home and away:
            team, name = (home, bet.event.home) if bet.selection == "1" else (away, bet.event.away)
            wins, games = team["form_last_6"].count("V"), len(team["form_last_6"])
            goals = str(team["goals_for_per_game"]).replace(".", ",")
            parts.append(f"{name} ganhou {wins} dos últimos {games} jogos e marca {goals} golos por jogo.")
        elif bet.selection == "X" and home and away and "position" in home and "position" in away:
            gap = abs(home["position"] - away["position"])
            parts.append(f"Equipas equilibradas: estão separadas por {gap} lugar{'es' if gap != 1 else ''} na tabela.")
        source = ("A Pinnacle, a casa de referência, dá" if bet.reference_probability is not None
                  else "Estimamos")
        parts.append(f"{source} {_pct(bet.probability, 0)} de hipóteses e a odd paga como se fossem "
                     f"{_pct(1 / bet.odds, 0)}.")
        if bet.filler:
            parts.append("É uma aposta de complemento: a melhor opção que sobrou num dia com poucas apostas de valor.")
        return " ".join(parts)

    def bet_block(self, number: int, bet: ValueBet, day: date, icon: str | None = None) -> str:
        """Bloco de uma aposta (icon substitui o número, ex. na lista "alta probabilidade")."""
        icon = icon or (KEYCAPS[number] if number < len(KEYCAPS) else f"{number + 1}.")
        value = f"{'+' if bet.edge >= 0 else ''}{_pct(bet.edge)}"
        lines = [
            f"{icon} <b>{escape(bet.event.home)} – {escape(bet.event.away)}</b>",
            f"🏆 {escape(bet.league)} · {self.when(bet, day)}",
            "",
            f"🎯 <b>{escape(bet.selection_label)} · odd {_odds(bet.odds)}</b>",
            self.where(bet),
        ]
        if not bet.high:
            lines.append(f"💰 Stake: <b>{_pct(bet.stake)}</b> da banca"
                         + (f" ({_eur(bet.stake * self.bankroll)})" if self.bankroll else ""))
        lines.append(f"📈 Hipótese de ganhar {_pct(bet.probability, 0)} · valor esperado {value}")
        lines.append(self.fair_line(bet))
        if bet.filler:
            lines.append("🔸 <i>Complemento: sem o valor mínimo, stake pequena</i>")
        elif bet.verdict == "caution":
            lines.append("🟠 <i>Com dúvidas (ver riscos)</i>" if bet.high
                         else "🟠 <i>Com dúvidas: stake reduzida a metade</i>")
        lines += ["", f"💡 <b>Porquê:</b> {escape(bet.analysis or self.explain(bet))}"]
        if bet.risks:
            lines.append(f"⚠️ {escape(' · '.join(bet.risks))}")
        home, away = bet.context.get("home_team"), bet.context.get("away_team")
        if home and away:
            lines.append(f"📊 Forma: {escape(bet.event.home)} {form_dots(home['form_last_6'])} · "
                         f"{escape(bet.event.away)} {form_dots(away['form_last_6'])}")
            levels = [self.opponents(name, team) for name, team in ((bet.event.home, home), (bet.event.away, away))]
            if any(levels):
                lines.append("🆚 Contra quem (últimos 6):\n" + "\n".join(f"      {t}" for t in levels if t))
        if tactics := self.tactics(bet):
            lines.append(tactics)
        if fatigue := self.fatigue(bet):
            lines.append(fatigue)
        return "\n".join(lines)

    @staticmethod
    def tactics(bet: ValueBet) -> str:
        """ "🧩 Tática: A 4-2-3-1 (domina a posse) · B 5-3-2 (bloco baixo)" e, se houver, a frase do registo mais
        forte (citada tal e qual; vazio sem perfis).

        Lê context["tactics"] (espn_context.EspnLeagueContext): "home_profile"/"away_profile" e "records".
        """
        info = bet.context.get("tactics") or {}
        sides = []
        for name, key in ((bet.event.home, "home_profile"), (bet.event.away, "away_profile")):
            profile = info.get(key) or {}
            style = profile.get("possession_style")
            parts = [p for p in (profile.get("usual_formation"),
                                 f"({style})" if style in ("domina a posse", "bloco baixo") else None) if p]
            if parts:
                sides.append(f"{escape(name)} {' '.join(parts)}")
        if not sides:
            return ""
        line = "🧩 Tática: " + " · ".join(sides)
        if records := info.get("records"):
            line += f"\n      <i>{escape(records[0]['sentence'])}</i>"
        return line

    @staticmethod
    def fatigue(bet: ValueBet) -> str:
        """ "🔋 <equipa> jogou na quarta…" por equipa com factos e a nota de que já está no preço (vazio sem factos).

        Lê context["midweek"] (espn_context.EspnLeagueContext): "home"/"away" com "facts", e "note".
        """
        info = bet.context.get("midweek") or {}
        lines = [f"🔋 {escape(' '.join(facts))}" for side in ("home", "away")
                 if (facts := (info.get(side) or {}).get("facts"))]
        if lines and info.get("note"):
            lines.append(f"      <i>{escape(info['note'])}</i>")
        return "\n".join(lines)

    @staticmethod
    def opponents(name: str, team: dict) -> str:
        """ "Hamburger SV: 3 fortes · 2 médios · 1 fraco → +2,3 pts acima do esperado" (vazio sem dados)."""
        counts = team.get("opponent_levels")
        if not counts:
            return ""
        plural = {"forte": "fortes", "médio": "médios", "fraco": "fracos"}
        parts = " · ".join(f"{n} {level if n == 1 else plural[level]}" for level, n in counts.items())
        balance = team.get("points_vs_expected", 0.0)
        side = "acima" if balance >= 0 else "abaixo"
        value = f"{'+' if balance >= 0 else '−'}{abs(balance):.1f}".replace(".", ",")
        return f"{escape(name)}: {parts} → {value} pts {side} do esperado"

    def build(self, report: DayReport) -> list[str]:
        """Mensagens do relatório da manhã (divididas para caberem no limite do Telegram)."""
        total = sum(b.stake for b in report.bets)
        issued = report.issued or report.day
        ahead = (report.day - issued).days
        label = "do dia" if ahead <= 0 else "de amanhã" if ahead == 1 else "do dia"
        head = [f"🎯 <b>Apostas {label} · {report.day:%d/%m/%Y}</b>"]
        if report.bets:
            count = len(report.bets)
            euros = f" ({_eur(total * self.bankroll)})" if self.bankroll else ""
            head.append(f"{count} aposta{'s' if count != 1 else ''} · total {_pct(total)} da banca{euros}")
        elif report.already:
            head.append(f"Sem apostas novas com valor: as {report.already} deste dia já foram enviadas.")
        elif not report.matches_analysed:
            head.append("❌ Não foi possível obter odds de nenhum jogo hoje: sem apostas (ver avisos no fim).")
        else:
            head.append("Nenhum jogo das próximas horas cumpre os critérios mínimos: hoje não há apostas.")
        scope = f"de {report.day:%d/%m}" if report.whole_day else "nas próximas 24 h"
        head.append(f"<i>{report.matches_analysed} jogos analisados {scope}</i>")
        blocks = ["\n".join(head)]
        for i, bet in enumerate(report.bets):
            blocks += [SEPARATOR, self.bet_block(i, bet, issued)]
        if report.high:
            blocks += [SEPARATOR, "📋 <b>Alta probabilidade</b> (hipótese ≥ 60%, odd ≥ 1,45)\n"
                       "<i>Sem stake recomendada: ganham mais vezes, mas com valor esperado negativo perdem dinheiro "
                       "a longo prazo. Decides tu.</i>"]
            blocks += [self.bet_block(i, bet, issued, icon="▫️") for i, bet in enumerate(report.high)]
        footer = []
        if report.avoided:
            footer.append("🚫 <b>Ficaram de fora pelas notícias:</b>\n"
                          + "\n".join(f"• {escape(a)}" for a in report.avoided))
        record = [t for t in (self.performance_line("Últimos 30 dias", report.recent),
                              self.performance_line("Desde o início", report.overall)) if t]
        if record:
            footer.append("\n".join(record))
        if report.skipped:
            footer.append("ℹ️ <i>" + escape("; ".join(report.skipped)) + "</i>")
        footer.append("<i>Estimativas, não garantias. Aposta só o que podes perder.</i>")
        blocks += [SEPARATOR, "\n\n".join(footer)]
        return self._split(blocks)

    # ------------------------------------------------------------ noite

    def pick_line(self, pick: dict) -> str:
        """Linha de uma aposta no balanço: resultado do jogo, aposta e lucro."""
        home, _, away = pick["match"].partition(" - ")
        home, away = pick.get("event_home", home), pick.get("event_away", away)
        icon = RESULT_ICONS.get(pick["status"], "⏳")
        game = (f"{escape(home)} {pick['score']} {escape(away)}" if pick.get("score")
                else f"{escape(home)} – {escape(away)}")
        outcome = self.signed(pick["profit"]) if pick["status"] != "pending" else "por terminar"
        tag = " 🔸" if pick.get("filler") else ""
        if pick.get("half_time") and pick.get("market") == "ht":
            game += f" (intervalo {pick['half_time']})"
        label = escape(pick.get("selection_label", pick["selection"]))
        return f"{icon} <b>{game}</b>\n      {label} · odd {_odds(pick['odds'])} · {outcome}{tag}"

    def build_evening(self, report: EveningReport) -> list[str]:
        """Mensagens do balanço da noite."""
        head = f"🌙 <b>Balanço do dia · {report.day:%d/%m/%Y}</b>"
        if not report.picks:
            blocks = [f"{head}\nHoje não houve jogos com apostas sugeridas."]
            return self._split(blocks + ([SEPARATOR, self.high_summary(report.high)] if report.high else []))
        day = report.day_totals
        summary = [f"📊 <b>Dia: {day.won} de {day.settled} ganhas · {self.signed(day.profit)}</b>"
                   if day.settled else "📊 <b>Dia: ainda sem resultados</b>"]
        if report.value_totals.settled and report.filler_totals.settled:
            summary.append(f"      Com valor {self.signed(report.value_totals.profit)} · "
                           f"Complemento 🔸 {self.signed(report.filler_totals.profit)}")
        if day.pending:
            summary.append(f"⏳ {day.pending} por terminar: entram no balanço quando houver resultado")
        summary += [t for t in (self.performance_line("Últimos 30 dias", report.recent),
                                self.performance_line("Desde o início", report.overall)) if t]
        blocks = [head, "\n\n".join(self.pick_line(p) for p in report.picks), SEPARATOR, "\n".join(summary)]
        if report.review:
            blocks.append(f"💬 {escape(report.review)}")
        if report.high:
            blocks += [SEPARATOR, self.high_summary(report.high)]
        return self._split(blocks)

    def high_summary(self, picks: list[dict]) -> str:
        """Lista "alta probabilidade" do dia: cada uma e o resultado de 1 € em cada (não entra nos totais)."""
        lines = ["📋 <b>Alta probabilidade</b> (sem stake)"]
        units = 0.0
        for p in picks:
            home, away = p.get("event_home", ""), p.get("event_away", "")
            icon = RESULT_ICONS.get(p["status"], "⏳")
            game = (f"{escape(home)} {p['score']} {escape(away)}" if p.get("score")
                    else f"{escape(home)} – {escape(away)}")
            if p["status"] in ("won", "lost"):
                units += p["odds"] - 1 if p["status"] == "won" else -1
            lines.append(f"{icon} {game} · {escape(p.get('selection_label', ''))} · odd {_odds(p['odds'])}")
        done = [p for p in picks if p["status"] in ("won", "lost")]
        if done:
            won = sum(p["status"] == "won" for p in done)
            lines.append(f"<i>{won} de {len(done)} ganhas · com 1 € em cada: {'+' if units >= 0 else ''}"
                         f"{_eur(units)}</i>")
        return "\n".join(lines)

    # ------------------------------------------------------------ envio

    @staticmethod
    def _split(blocks: list[str]) -> list[str]:
        """Junta os blocos em mensagens até ao limite do Telegram, sem cortar um bloco a meio."""
        messages, current = [], ""
        for block in blocks:
            candidate = f"{current}\n\n{block}" if current else block
            if len(candidate) > TELEGRAM_LIMIT and current:
                messages.append(current)
                candidate = "" if block == SEPARATOR else block
            current = candidate
        if current:
            messages.append(current)
        return [m[:TELEGRAM_LIMIT] for m in messages if m.strip()]
