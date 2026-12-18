"""Mensagens do Telegram (pt-PT, HTML): relatório da manhã e balanço da noite.

Pensadas para ler no telemóvel. O relatório da manhã sai em várias mensagens:
1. o resumo do dia: cabeçalho, a solução do dia, uma linha por aposta (jogo, hora, seleção, odd, stake) e a lista
   "alta probabilidade"; logo a seguir, a mensagem da solução do dia (solution.py): a aposta, o preço e a leitura
   tática do jogo;
2. uma mensagem por aposta: o essencial em destaque (jogo, aposta, odd, casa, stake, hipótese, odd justa e mínima) e o
   "Porquê" detalhado por secções, com a conclusão de cada uma a negrito (explanation.py); sem secções (o LLM falhou),
   o porquê numa frase;
3. a lista "alta probabilidade", junta até ao limite do Telegram;
4. a leitura de todos os jogos analisados, com ou sem aposta (game_reader.py);
5. no fim, a estratégia do dia (strategy_report.py), os jogos retirados, o acumulado, os avisos e o aviso legal.
O texto que vem de fora (nomes, análise do LLM) é escapado, porque a mensagem usa a formatação HTML do Telegram; as
mensagens são divididas sem cortar etiquetas e medidas como o Telegram as mede (explanation.split_messages).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from html import escape, unescape
from zoneinfo import ZoneInfo

from .bookmakers import OddsEvent
from .explanation import SEPARATOR, TELEGRAM_LIMIT, ExplanationRenderer, TelegramHtml, split_messages
from .formatting import eur as _eur
from .formatting import odds as _odds
from .formatting import pct as _pct
from .game_reader import GameReading
from .markets import is_corner, is_half
from .plans import PlanRecord
from .solution import DaySolution
from .strategy import Bet, Plan
from .strategy_report import StrategySection
from .tracker import Performance
from .value import ValueBet

KEYCAPS = ["1️⃣", "2️⃣", "3️⃣", "4️⃣", "5️⃣", "6️⃣", "7️⃣", "8️⃣", "9️⃣", "🔟"]
FORM_DOTS = {"V": "🟢", "E": "🟡", "D": "🔴"}
RESULT_ICONS = {"won": "✅", "lost": "❌", "pending": "⏳"}
HIGH_HEADER = ("📋 <b>Alta probabilidade</b> (hipótese ≥ 60%, odd ≥ 1,45)\n"
               "<i>Não apostar: só para comparação (registadas com 1 € fictício). O valor esperado é positivo, mas "
               "abaixo do mínimo que exigimos.</i>")
READING_TITLES = {"build_up": "🧱 Construção e pressão", "transitions": "⚡ Transições",
                  "set_pieces": "🚩 Bolas paradas", "players": "⭐ Jogadores",
                  "absences": "🩹 Ausências", "fit": "🧩 Encaixe"}
READINGS_HEADER = ("🔎 <b>Como deve ser cada jogo</b>\n<i>Leitura de todos os jogos analisados. Explica o jogo, não é "
                   "indicação para apostar: a ordem do dia é a da primeira mensagem.</i>")
__all__ = ["SEPARATOR", "TELEGRAM_LIMIT", "DayReport", "EveningReport", "ReportBuilder", "form_dots", "plain"]


def _bets(count: int) -> str:
    """Número de apostas por extenso: "1 aposta" ou "12 apostas"."""
    return f"{count} aposta{'' if count == 1 else 's'}"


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
        strategy: Plano do dia (strategy.DayPlanner); None = sem a secção da estratégia.
        multiple: Múltipla mais provável do dia, para comparar na estratégia (None = sem comparação).
        min_picks: Mínimo de apostas por dia (para a nota sobre os complementos).
        corners: Linha dos cantos no resumo (CornerDesk.summary; vazia = sem a linha).
        unpriced: Jogos com odds nas casas mas sem preço da Pinnacle (sem ele, não há aposta).
        readings: Leitura de cada jogo analisado, com ou sem aposta (game_reader.py).
        result_only: As casas recusaram a leitura: só se viu o resultado final (1X2) de todos os jogos.
        solution: Solução do dia (solution.py); None só sem nenhum jogo com odds.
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
    strategy: Plan | None = None
    multiple: Bet | None = None
    min_picks: int | None = None
    corners: str = ""
    unpriced: int = 0
    result_only: bool = False
    readings: list[GameReading] = field(default_factory=list)
    solution: DaySolution | None = None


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
        plans: Planos da estratégia do relatório desse dia (plans.PlanHistory), já liquidados quando há resultados.
        plan_record: Acumulado dos planos dos últimos 30 dias.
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
    plans: list[dict] = field(default_factory=list)
    plan_record: PlanRecord | None = None


def form_dots(form: str) -> str:
    """Forma em bolinhas: V → 🟢, E → 🟡, D → 🔴 (do jogo mais antigo para o mais recente)."""
    return "".join(FORM_DOTS.get(letter, "") for letter in form)


def plain(text: str) -> str:
    """Texto sem as etiquetas HTML (para a consola)."""
    return unescape(re.sub(r"</?(b|i|u)>", "", text))


class ReportBuilder:
    """Monta as mensagens do relatório da manhã e do balanço da noite."""

    def __init__(self, timezone: str = "Europe/Lisbon", bankroll: float | None = None,
                 min_edge: float = 0.02, bet_budget: int = 3000, compact_budget: int = 1100) -> None:
        """Cria o construtor.

        Args:
            timezone: Fuso horário das horas dos jogos.
            bankroll: Banca em euros (None = só percentagens).
            min_edge: Valor esperado mínimo de uma aposta de valor (para a odd mínima a que ainda vale a pena).
            bet_budget: Comprimento visível máximo do "Porquê" de uma aposta (unidades do Telegram).
            compact_budget: O mesmo, na lista "alta probabilidade" (um facto por secção).
        """
        self.tz = ZoneInfo(timezone)
        self.bankroll = bankroll
        self.min_edge = min_edge
        self.bet_budget = bet_budget
        self.compact_budget = compact_budget
        self.strategy = StrategySection(bankroll)

    def fair_line(self, bet: ValueBet) -> str:
        """Linha da odd justa da Pinnacle e, nas apostas de valor, da odd mínima a que ainda vale a pena.

        As casas portuguesas corrigem as odds na direção da Pinnacle até ao jogo: quem aposta logo guarda o valor; se
        a odd já tiver descido abaixo da mínima, o valor acabou e a aposta deixa de valer a pena.
        """
        if bet.reference_probability is None:
            return "⚖️ <i>Sem odds da Pinnacle: hipótese estimada pelo nosso modelo</i>"
        direct = bet.market in ("1x2", "dc", "totals") or is_corner(bet.market)
        source = "Pinnacle sem margem" if direct else "calculada a partir dos preços da Pinnacle"
        line = f"⚖️ Odd justa {_odds(1 / bet.probability)} ({source})"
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

    def when(self, event: OddsEvent, day: date) -> str:
        """Hora do jogo em linguagem simples: "hoje às 19:30", "amanhã às 13:00" ou "13/12 às 15:00"."""
        kickoff = event.kickoff.astimezone(self.tz)
        delta = (kickoff.date() - day).days
        label = "hoje" if delta == 0 else "amanhã" if delta == 1 else f"{kickoff:%d/%m}"
        return f"{label} às {kickoff:%H:%M}"

    def performance_line(self, label: str, perf: Performance | None) -> str:
        """Linha do acumulado (vazia se ainda não houver apostas liquidadas)."""
        if not perf or not perf.settled:
            return ""
        line = f"📒 {label}: {perf.won} de {perf.settled} ganhas · {self.signed(perf.profit)}"
        if perf.clv is not None:
            line += f" · CLV {'+' if perf.clv >= 0 else ''}{_pct(perf.clv)} ({_bets(perf.clv_count)})"
        if perf.old_clv is not None:
            line += (f" · CLV das regras antigas {'+' if perf.old_clv >= 0 else ''}{_pct(perf.old_clv)} "
                     f"({_bets(perf.old_clv_count)})")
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
        if is_corner(bet.market):
            parts += [text] if (text := ReportBuilder.corner_reason(bet)) else []
        elif bet.market != "1x2" and bet.prediction:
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

    @staticmethod
    def corner_reason(bet: ValueBet) -> str:
        """Cantos esperados pelo nosso modelo ("Esperamos 5,8 – 4,1 cantos (A – B)."); vazio sem a previsão."""
        info = bet.context.get("corners") or {}
        if "expected_home" not in info:
            return ""
        expected = f"{info['expected_home']:.1f} – {info['expected_away']:.1f}".replace(".", ",")
        return f"Esperamos {expected} cantos ({bet.event.home} – {bet.event.away})."

    def header_lines(self, number: int, bet: ValueBet, day: date, icon: str | None = None) -> list[str]:
        """Cabeçalho do bloco de uma aposta: jogo, liga e hora, seleção e odd, casa, stake, hipótese e odd justa."""
        icon = icon or (KEYCAPS[number] if number < len(KEYCAPS) else f"{number + 1}.")
        value = f"{'+' if bet.edge >= 0 else ''}{_pct(bet.edge)}"
        lines = [
            f"{icon} <b>{escape(bet.event.home)} – {escape(bet.event.away)}</b>",
            f"🏆 {escape(bet.league)} · {self.when(bet.event, day)}",
            "",
            f"🎯 <b>{escape(bet.selection_label)} · odd {_odds(bet.odds)}</b>",
            self.where(bet),
        ]
        if bet.context.get("cup"):
            lines.append("⏱️ <i>Taça: conta o resultado aos 90 minutos, sem prolongamento nem penáltis</i>")
        if self.staked(bet):
            lines.append(f"💰 Stake: <b>{_pct(bet.stake, 2)}</b> da banca"
                         + (f" ({_eur(bet.stake * self.bankroll)})" if self.bankroll else ""))
        lines.append(f"📈 Hipótese de ganhar {_pct(bet.probability, 0)} · valor esperado {value}")
        lines.append(self.fair_line(bet))
        if bet.filler:
            lines.append("🔸 <i>Complemento: valor positivo mas abaixo do mínimo, stake pequena</i>" if self.staked(bet)
                         else "🔸 <i>Complemento sem stake: valor abaixo do mínimo, não apostar</i>")
        elif bet.verdict == "caution":
            lines.append("🟠 <i>Com dúvidas (ver riscos)</i>" if bet.high
                         else "🟠 <i>Com dúvidas: stake reduzida a metade</i>")
        return lines

    @staticmethod
    def staked(bet: ValueBet) -> bool:
        """Se a aposta tem stake recomendada (a lista "alta probabilidade" e os complementos sem stake não têm)."""
        return not bet.high and not (bet.filler and bet.stake <= 0)

    def bet_block(self, number: int, bet: ValueBet, day: date, icon: str | None = None,
                  compact: bool = False) -> str:
        """Bloco de uma aposta (icon substitui o número, ex. na lista "alta probabilidade").

        Com a explicação por secções do LLM: cabeçalho, forma e o "Porquê" detalhado (conclusões a negrito). Sem ela
        (o LLM falhou ou não deu secções válidas): o porquê numa frase, os riscos, a forma, os adversários e a tática.

        Args:
            compact: Um facto por secção e orçamento menor (lista "alta probabilidade").
        """
        if bet.sections:
            return self.detailed_block(number, bet, day, icon, compact)
        lines = self.header_lines(number, bet, day, icon)
        lines += ["", f"💡 <b>Porquê:</b> {escape(bet.analysis or self.explain(bet))}"]
        if bet.risks:
            lines.append(f"⚠️ {escape(' · '.join(bet.risks))}")
        if form := self.form_line(bet):
            lines.append(form)
            home, away = bet.context["home_team"], bet.context["away_team"]
            levels = [self.opponents(name, team) for name, team in ((bet.event.home, home), (bet.event.away, away))]
            if any(levels):
                lines.append("🆚 Contra quem (últimos 6):\n" + "\n".join(f"      {t}" for t in levels if t))
        if tactics := self.tactics(bet):
            lines.append(tactics)
        if fatigue := self.fatigue(bet):
            lines.append(fatigue)
        if bet.coverage:
            lines.append(f"🔎 <i>{escape(bet.coverage)}</i>")
        return "\n".join(lines)

    def detailed_block(self, number: int, bet: ValueBet, day: date, icon: str | None = None,
                       compact: bool = False) -> str:
        """Bloco com o "Porquê" por secções: cada secção com o título, a conclusão a negrito e os factos."""
        lines = self.header_lines(number, bet, day, icon)
        if form := self.form_line(bet):
            lines.append(form)
        header = "\n".join(lines)
        lead = f"\n<b>{TelegramHtml.inline(bet.analysis, bold_marks=False)}</b>" if bet.analysis and not compact else ""
        checked = f"\n\n🔎 <i>{escape(bet.coverage)}</i>" if bet.coverage else ""
        room = TELEGRAM_LIMIT - TelegramHtml.visible_length(header + lead + checked) - 40
        budget = max(200, min(self.compact_budget if compact else self.bet_budget, room))
        body = ExplanationRenderer(compact, budget).render(bet.sections, bet.market, bet.verdict, bet.risks)
        return f"{header}\n\n💡 <b>Porquê</b>{lead}\n\n{body}{checked}"

    @staticmethod
    def form_line(bet: ValueBet) -> str:
        """ "📊 Forma: A 🟢🟢🟡 · B 🔴🟡🟢" (vazio sem a forma das duas equipas)."""
        home, away = bet.context.get("home_team"), bet.context.get("away_team")
        if not home or not away or "form_last_6" not in home or "form_last_6" not in away:
            return ""
        return (f"📊 Forma: {escape(bet.event.home)} {form_dots(home['form_last_6'])} · "
                f"{escape(bet.event.away)} {form_dots(away['form_last_6'])}")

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

    def summary_line(self, number: int, bet: ValueBet, day: date, icon: str | None = None) -> str:
        """Linha do resumo: "1️⃣ A – B · hoje às 19:30" e "Vitória A · odd 2,22 na Betano · 💰 0,77%"."""
        icon = icon or (KEYCAPS[number] if number < len(KEYCAPS) else f"{number + 1}.")
        line = (f"{icon} <b>{escape(bet.event.home)} – {escape(bet.event.away)}</b> · {self.when(bet.event, day)}\n"
                f"      {escape(bet.selection_label)} · odd {_odds(bet.odds)}")
        if self.staked(bet):
            line += f" na {escape(bet.event.bookmaker)} · 💰 <b>{_pct(bet.stake, 2)}</b>"
        return line + (" 🔸" if bet.filler else " 🟠" if bet.verdict == "caution" else "")

    def summary(self, report: DayReport) -> str:
        """Primeira mensagem: o dia num relance (o porquê e a estratégia seguem nas mensagens seguintes)."""
        staked = [b for b in report.bets if self.staked(b)]
        unstaked = len(report.bets) - len(staked)
        total = sum(b.stake for b in staked)
        issued = report.issued or report.day
        ahead = (report.day - issued).days
        label = "de amanhã" if ahead == 1 else "do dia"
        head = [f"🎯 <b>Apostas {label} · {report.day:%d/%m/%Y}</b>"]
        if staked:
            count = len(staked)
            euros = f" ({_eur(total * self.bankroll)})" if self.bankroll else ""
            line = (f"📋 <b>Ordem do dia: {count} aposta{'s' if count != 1 else ''} · total {_pct(total, 2)} da "
                    f"banca</b>{euros}")
            head.append(line + (f" · {unstaked} complemento{'s' if unstaked != 1 else ''} sem stake (não apostar)"
                                if unstaked else ""))
        elif report.solution:
            sol = report.solution
            euros = f" ({_eur(sol.stake * self.bankroll)})" if self.bankroll else ""
            head.append(f"📋 <b>Ordem do dia: só a solução do dia · {_pct(sol.stake, 2)} da banca</b>{euros}. "
                        "Nenhuma odd passou o valor mínimo: a solução é a melhor opção que sobra, com stake mínima.")
        elif report.bets:
            head.append(f"📋 <b>Ordem do dia: não apostar (0% da banca).</b> Sem apostas com valor: "
                        f"{len(report.bets)} complemento{'s' if len(report.bets) != 1 else ''} sem stake.")
        elif report.already:
            head.append(f"📋 <b>Ordem do dia: nada de novo.</b> Mantêm-se as {report.already} apostas já enviadas "
                        "para este dia.")
        elif not report.matches_analysed and any("odds indisponíveis" in w for w in report.skipped):
            head.append("📋 <b>Ordem do dia: não apostar (0% da banca).</b> ❌ Não foi possível obter odds de "
                        "nenhum jogo hoje (ver avisos no fim).")
        elif not report.matches_analysed and report.unpriced:
            head.append("📋 <b>Ordem do dia: não apostar (0% da banca).</b> Só há jogos sem preço da "
                        "Pinnacle: sem ele não sabemos se a odd tem valor.")
        elif not report.matches_analysed:  # as casas responderam, mas não há jogos seguidos neste período
            when = f"a {report.day:%d/%m}" if report.whole_day else "nas próximas 24 h"
            head.append(f"📋 <b>Ordem do dia: não apostar (0% da banca).</b> Não há jogos das competições seguidas "
                        f"{when}.")
        else:
            head.append("📋 <b>Ordem do dia: não apostar (0% da banca).</b> Nenhuma odd tem valor esperado "
                        "positivo que cumpra os critérios.")
        scope = f"de {report.day:%d/%m}" if report.whole_day else "nas próximas 24 h"
        head.append(f"<i>{report.matches_analysed} jogos analisados {scope}</i>")
        if report.unpriced and report.matches_analysed:
            head.append(f"<i>Mais {report.unpriced} sem preço da Pinnacle (fora da análise)</i>")
        if report.result_only:
            head.append("⚠️ <b>Análise incompleta:</b> as casas portuguesas recusaram a leitura, por isso só se viu o "
                        "resultado final (1X2). Golos, ambas marcam, handicap e os outros mercados ficaram por ver: "
                        "corre o relatório no computador para os incluir.")
        if report.corners:
            head.append(f"<i>{escape(report.corners)}</i>")
        parts = ["\n".join(head)]
        if report.solution:
            parts.append(self.solution_line(report.solution, issued))
        if report.bets:
            parts.append("\n".join(self.summary_line(i, b, issued) for i, b in enumerate(report.bets)))
            if staked:
                parts.append("<i>Aposta exatamente estas stakes (% da banca), na casa e à odd indicadas ou "
                             "melhor. Nada mais: o resto do relatório é explicação.</i>")
        if report.high:
            parts.append("📋 <b>Alta probabilidade</b> (não apostar: só para comparação)\n"
                         + "\n".join(self.summary_line(i, b, issued, "▫️") for i, b in enumerate(report.high)))
        if report.bets or report.high:
            later = "O porquê de cada aposta e a estratégia do dia seguem" if report.strategy \
                else "O porquê de cada aposta segue"
            parts.append(f"<i>{later} nas próximas mensagens.</i>")
        return "\n\n".join(parts)

    def solution_line(self, solution: DaySolution, day: date) -> str:
        """Linha da solução no resumo: o jogo, a aposta, a odd, a casa e a stake."""
        bet = solution.bet
        return (f"🎯 <b>Solução do dia: {escape(bet.selection_label)}</b>\n"
                f"      {escape(bet.event.home)} – {escape(bet.event.away)} · {self.when(bet.event, day)}\n"
                f"      odd {_odds(bet.odds)} na {escape(bet.event.bookmaker)} · 💰 <b>{_pct(solution.stake, 2)}</b>")

    def solution_block(self, solution: DaySolution, day: date, games: int) -> str:
        """Mensagem da solução do dia: a aposta, porquê esta, o preço com honestidade e a leitura tática do jogo.

        Args:
            solution: Solução do dia.
            day: Dia em que o relatório sai (para as horas).
            games: Jogos analisados (para dizer entre quantos foi escolhida).
        """
        bet, reading = solution.bet, solution.reading
        lines = ["🎯 <b>Solução do dia</b>",
                 f"⚽ <b>{escape(bet.event.home)} – {escape(bet.event.away)}</b>",
                 f"🏆 {escape(bet.league)} · {self.when(bet.event, day)}",
                 f"✅ <b>{escape(bet.selection_label)}</b> · odd {_odds(bet.odds)} na {escape(bet.event.bookmaker)} · "
                 f"💰 <b>{_pct(solution.stake, 2)}</b>" + (f" ({_eur(solution.stake * self.bankroll)})"
                                                         if self.bankroll else "")]
        lines.append(f"🧭 <b>Porquê esta:</b> {self.solution_reason(solution, games)}")
        lines.append(self.solution_price(solution))
        lines.append(f"🧠 <b>Leitura tática:</b> {self.solution_lean(solution)}")
        if reading:
            lines += [f"<b>{READING_TITLES[topic]}:</b> {escape(text)}" for topic, text in reading.sections.items()
                      if topic in ("fit", "transitions", "set_pieces", "players", "absences")]
        if bet.verdict and bet.analysis and solution.source != "valor":
            lines.append(f"📰 <b>Notícias:</b> {escape(plain(bet.analysis))}")
        if bet.risks:
            lines.append(f"⚠️ {escape(' · '.join(bet.risks))}")
        return "\n".join(lines)

    @staticmethod
    def solution_reason(solution: DaySolution, games: int) -> str:
        """Porque foi esta a escolhida (pela origem da solução)."""
        if solution.source == "valor":
            return "é a aposta de valor da lista com maior lucro esperado (stake × valor)."
        if solution.source == "preco":
            tie = {1: " A leitura tática acompanha-a, o que a pôs à frente das que tinham preço parecido.",
                   -1: " A leitura tática inclina para o outro lado: ganhou pelo preço, não pelo jogo."}
            return (f"de {games} jogos e todos os mercados, é a seleção com hipótese ≥ 50% mais perto do preço justo "
                    "da Pinnacle (a que a casa cobra menos)." + tie.get(solution.support or 0, ""))
        return ("sem preço da Pinnacle em nenhum jogo, é o resultado para que a leitura tática inclina (ou o mais "
                "provável, se nenhuma inclinar), à melhor odd das casas.")

    def solution_price(self, solution: DaySolution) -> str:
        """Linha do preço: hipótese, odd justa e quanto a casa paga a mais ou cobra a mais."""
        bet = solution.bet
        if not solution.measured:
            return (f"⚖️ Hipótese {_pct(bet.probability, 0)} <i>(média das casas sem margem: sem a Pinnacle o valor "
                    "não se mede)</i>")
        head = f"⚖️ Hipótese {_pct(bet.probability, 0)} · odd justa {_odds(1 / bet.probability)} (Pinnacle)"
        if bet.edge > 0:
            return f"{head} · valor <b>+{_pct(bet.edge)}</b>"
        return (f"{head} · a casa cobra <b>{_pct(-bet.edge)}</b> a mais do que o preço justo\n"
                "<i>Não é uma aposta de valor: é a menos cara do dia. Por isso a stake é a mínima.</i>")

    @staticmethod
    def solution_lean(solution: DaySolution) -> str:
        """Para que lado inclina a leitura do jogo e se a aposta a acompanha."""
        reading, bet = solution.reading, solution.bet
        if reading is None:
            return "sem leitura deste jogo (faltaram dados)."
        side = {"home": f"favorece o {bet.event.home}", "away": f"favorece o {bet.event.away}",
                "draw": "aponta para um jogo equilibrado, com o empate em aberto"}.get(reading.lean)
        if side is None:
            return "o jogo está equilibrado no papel: a escolha vem do preço."
        agree = {1: "a aposta vai no mesmo sentido.", -1: "a aposta vai no sentido contrário (decidiu o preço).",
                 0: "a aposta não depende de quem ganha.", None: "a aposta é de cantos, não depende do resultado."}
        return f"{escape(side)}; {agree[solution.support]}"

    def footer(self, report: DayReport) -> str:
        """Fecho do relatório: jogos retirados, acumulado, avisos e o aviso legal."""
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
        return "\n\n".join(footer)

    def build(self, report: DayReport) -> list[str]:
        """Mensagens do relatório da manhã: o resumo, uma por aposta, a lista "alta probabilidade" e o fecho.

        O fecho tem a estratégia do dia (se houver plano) e o rodapé. Num dia sem apostas nem lista, tudo segue
        numa mensagem (se couber).
        """
        issued = report.issued or report.day
        closing = [self.strategy.render(report.strategy, report.multiple, report.already, report.min_picks)
                   if report.strategy else "", self.footer(report)]
        closing = [c for c in closing if c]
        readings = self.readings(report.readings, issued)
        solution = [self.solution_block(report.solution, issued, report.matches_analysed)] if report.solution else []
        if not report.bets and not report.high and not readings:
            return split_messages([self.summary(report), *[b for s in solution for b in (SEPARATOR, s)],
                                   SEPARATOR, *self._separated(closing)])
        messages = split_messages([self.summary(report)]) + (split_messages(solution) if solution else [])
        for i, bet in enumerate(report.bets):
            messages += split_messages([self.bet_block(i, bet, issued)])
        if report.high:
            blocks = [HIGH_HEADER]
            for i, bet in enumerate(report.high):
                blocks += [SEPARATOR, self.bet_block(i, bet, issued, icon="▫️", compact=True)]
            messages += split_messages(blocks)
        return messages + readings + split_messages(self._separated(closing))

    def readings(self, readings: list[GameReading], day: date) -> list[str]:
        """Mensagens com a leitura de cada jogo (vazio sem nenhuma); diz em quais não foi possível fazê-la."""
        done = [r for r in readings if r.sections]
        if not readings:
            return []
        blocks = [READINGS_HEADER]
        for reading in done:
            blocks += [SEPARATOR, self.reading_block(reading, day)]
        if failed := [f"{r.brief.event.home} – {r.brief.event.away}" for r in readings if not r.sections]:
            blocks += [SEPARATOR, "⚠️ <i>Sem leitura (faltaram dados ou a análise falhou): "
                                  f"{escape('; '.join(failed))}</i>"]
        return split_messages(blocks)

    def reading_block(self, reading: GameReading, day: date) -> str:
        """Bloco de um jogo: título, uma linha por tópico e os dados que faltaram."""
        event = reading.brief.event
        lines = [f"⚽ <b>{escape(event.home)} – {escape(event.away)}</b>",
                 f"🏆 {escape(reading.brief.league.name)} · {self.when(event, day)}"]
        if odds := reading.brief.best_odds:
            lines.append("💶 " + " · ".join(f"{k}: {_odds(o)} ({escape(house)})" for k, (o, house) in odds.items()))
            source = "Pinnacle" if reading.brief.reference else "média das casas; sem Pinnacle não se avalia o valor"
            chances = " · ".join(f"{k} {_pct(p, 0)}" for k, p in reading.brief.chances.items())
            lines.append(f"📈 Hipótese: {chances} <i>({source})</i>")
        lines += [f"<b>{READING_TITLES[topic]}:</b> {escape(text)}" for topic, text in reading.sections.items()]
        if reading.missing:
            lines.append(f"<i>Sem dados: {', '.join(reading.missing)}</i>")
        return "\n".join(lines)

    @staticmethod
    def _separated(blocks: list[str]) -> list[str]:
        """Blocos com o separador entre eles."""
        out: list[str] = []
        for block in blocks:
            out += [SEPARATOR, block] if out else [block]
        return out

    # ------------------------------------------------------------ noite

    def pick_line(self, pick: dict) -> str:
        """Linha de uma aposta no balanço: resultado do jogo, aposta e lucro."""
        home, _, away = pick["match"].partition(" - ")
        home, away = pick.get("event_home", home), pick.get("event_away", away)
        icon = RESULT_ICONS.get(pick["status"], "⏳")
        game = (f"{escape(home)} {pick['score']} {escape(away)}" if pick.get("score")
                else f"{escape(home)} – {escape(away)}")
        outcome = self.signed(pick["profit"]) if pick["status"] != "pending" else "por terminar"
        if not pick.get("stake") and pick["status"] != "pending":
            outcome = "sem stake"
        tag = " 🔸" if pick.get("filler") else ""
        if pick.get("half_time") and is_half(pick.get("market")):
            game += f" (intervalo {pick['half_time']})"
        if pick.get("corners") and is_corner(pick.get("market")):
            game += f" (cantos {pick['corners']})"
        label = escape(pick.get("selection_label", pick["selection"]))
        return f"{icon} <b>{game}</b>\n      {label} · odd {_odds(pick['odds'])} · {outcome}{tag}"

    def build_evening(self, report: EveningReport) -> list[str]:
        """Mensagens do balanço da noite."""
        head = f"🌙 <b>Balanço do dia · {report.day:%d/%m/%Y}</b>"
        strategy = self.strategy.evening(report.plans, report.plan_record) if report.plans else ""
        if not report.picks:
            blocks = [f"{head}\nHoje não houve jogos com apostas sugeridas."]
            blocks += [SEPARATOR, strategy] if strategy else []
            return split_messages(blocks + ([SEPARATOR, self.high_summary(report.high)] if report.high else []))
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
        if strategy:
            blocks.append(strategy)
        if report.review:
            blocks.append(f"💬 {escape(report.review)}")
        if report.high:
            blocks += [SEPARATOR, self.high_summary(report.high)]
        return split_messages(blocks)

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
