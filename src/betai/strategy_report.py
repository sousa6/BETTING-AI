"""Secção "🧠 Estratégia do dia" do relatório da manhã e linha da estratégia no balanço da noite (HTML do Telegram).

Para um apostador casual: as apostas do dia como um todo (as mesmas da lista, com as mesmas stakes salvo quando o
plano reduz alguma a metade, e diz porquê), a probabilidade de terminar o dia com lucro, o lucro esperado e os
casos extremos, com cada conclusão a negrito. Diz quando um complemento tem valor positivo mas abaixo do mínimo.
Todo o texto de fora (nomes) é escapado.
"""

from __future__ import annotations

from html import escape

from .formatting import eur, odds, pct, sign
from .plans import PlanRecord
from .strategy import Bet, Plan

KINDS = {1: "Simples", 2: "Dupla", 3: "Tripla"}
PLURALS = {"simples": "simples", "dupla": "duplas", "tripla": "triplas", "múltipla": "múltiplas"}
HEAD = "🧠 <b>Estratégia do dia</b>"
WHY_SINGLES = ("<i>Em simples: numa múltipla as margens das casas multiplicam-se (em 6 épocas, a dupla das duas "
               "mais prováveis de cada dia valeu cerca de −7% do apostado e a tripla −12%). Um dia pode correr mal: o "
               "lucro vem de repetir apostas com valor.</i>")


class StrategySection:
    """Monta a secção da estratégia do dia a partir do plano (ver strategy.DayPlanner)."""

    def __init__(self, bankroll: float | None = None) -> None:
        """Cria o construtor; bankroll em euros (None = só percentagens da banca)."""
        self.bankroll = bankroll

    def money(self, fraction: float, signed: bool = False) -> str:
        """Fração da banca em euros ("2,50 €") ou, sem banca, em percentagem ("2,5% da banca")."""
        text = eur(abs(fraction) * self.bankroll) if self.bankroll else f"{pct(abs(fraction))} da banca"
        return (sign(fraction) if signed else "") + text

    def stake(self, fraction: float) -> str:
        """Stake em percentagem da banca, com 2 casas (a ordem do dia), e em euros ("0,77% da banca (0,77 €)")."""
        return f"{pct(fraction, 2)} da banca ({eur(fraction * self.bankroll)})" if self.bankroll \
            else f"{pct(fraction, 2)} da banca"

    # ------------------------------------------------------------ manhã

    def bet_lines(self, bet: Bet) -> str:
        """Linhas de uma aposta: tipo e seleções, jogos, odd, casa e stake (e a da lista, se mudou).

        Com um marcador e não com o número: a ordem do plano (por stake) não é a da lista.
        """
        kind = KINDS.get(len(bet.legs), f"Múltipla de {len(bet.legs)}")
        picks = " + ".join(escape(g.label) for g in bet.legs)
        games = " · ".join(escape(g.match) for g in bet.legs)
        tags = (" 🚀" if any(g.kind == "boost" for g in bet.legs) else "") + \
            (" 🔸" if any(g.kind == "filler" for g in bet.legs) else "")
        line = f"odd {odds(bet.odds)} na {escape(bet.bookmaker)} · aposta <b>{self.stake(bet.stake)}</b>"
        if bet.listed > 0 and abs(bet.stake - bet.listed) > 1e-9:
            line += f" <i>(reduzida de {pct(bet.listed, 2)})</i>"
        return f"▪️ <b>{kind}: {picks}</b>{tags}\n      {games}\n      {line}"

    def numbers(self, plan: Plan) -> str:
        """Probabilidade de lucro, lucro esperado, pior e melhor caso (conclusões a negrito)."""
        many = len(plan.bets) > 1
        all_lost = abs(plan.worst + plan.staked) < 1e-9
        worst = ("perdem todas" if many else "perde") if all_lost else "o pior cenário"
        return "\n".join([
            f"📌 <b>Probabilidade de terminar o dia com lucro: {pct(plan.p_profit, 0)}</b>",
            f"📈 Lucro esperado: <b>{self.money(plan.expected_profit, signed=True)}</b> "
            f"({sign(plan.roi)}{pct(abs(plan.roi))} do apostado)",
            f"📉 Pior caso: <b>{self.money(plan.worst, signed=True)}</b> ({worst}: {pct(plan.p_worst, 0)})",
            f"🏆 Melhor caso: <b>{self.money(plan.best, signed=True)}</b> "
            f"({'ganham todas' if many else 'ganha'}: {pct(plan.p_best, 0)})",
        ])

    def notes(self, plan: Plan, min_picks: int | None) -> list[str]:
        """Notas honestas: stakes reduzidas, complementos sem valor e apostas sem a Pinnacle."""
        out = []
        if reduced := plan.reduced:
            names = ", ".join(escape(b.legs[0].label) for b in reduced)
            out.append(f"🔁 <b>Stake reduzida a metade em {names}</b>: assim uma vitória cobre mais vezes as "
                       f"perdas das outras (lucro esperado de {self.money(plan.listed_profit, signed=True)} para "
                       f"{self.money(plan.expected_profit, signed=True)}).")
        if fillers := plan.fillers:
            staked = sum(b.stake for b in fillers)
            edge = sum(b.stake * b.edge for b in fillers) / staked if staked else 0.0
            minimum = f" de {min_picks}" if min_picks else ""
            out.append(f"🔸 <b>Os complementos têm valor positivo, mas abaixo do mínimo exigido "
                       f"({sign(edge)}{pct(abs(edge))})</b>: entram quando há menos{minimum} apostas de valor.")
        estimated = sum(not leg.reference for b in plan.bets for leg in b.legs)
        if estimated:
            out.append(f"⚖️ <i>{estimated} aposta{'s' if estimated != 1 else ''} sem odds da Pinnacle: hipótese "
                       "estimada pelo nosso modelo, menos fiável.</i>")
        return out

    def comparison(self, double: Bet | None, plan: Plan | None = None) -> str:
        """Linha de comparação com a múltipla mais provável de hoje (vazia sem ela).

        Com um plano, compara também com a probabilidade de o dia acabar com lucro em simples.
        """
        if double is None:
            return ""
        picks = " + ".join(escape(g.label) for g in double.legs)
        only = "só " if plan is None or double.probability < plan.p_profit else ""
        versus = f"; em simples, o dia acaba com lucro {pct(plan.p_profit, 0)} das vezes" \
            if plan is not None and plan.bets else ""
        return (f"⚖️ <i>Para comparar: a {double.kind} mais provável de hoje ({picks}, odd {odds(double.odds)} na "
                f"{escape(double.bookmaker)}) ganha {only}{pct(double.probability, 0)} das vezes, com valor esperado "
                f"{sign(double.edge)}{pct(abs(double.edge))} por aposta{versus}.</i>")

    def render(self, plan: Plan, double: Bet | None = None, previous: int = 0, min_picks: int | None = None) -> str:
        """A secção completa (um bloco do relatório da manhã).

        Args:
            plan: Plano do dia.
            double: Múltipla mais provável, para comparar (None = sem comparação).
            previous: Apostas já enviadas para o mesmo dia noutro relatório (não entram nas contas).
            min_picks: Mínimo de apostas por dia (para explicar os complementos).
        """
        if not plan.bets:
            return self.render_empty(plan, double, previous)
        kinds: dict[str, int] = {}
        for bet in plan.bets:
            kinds[bet.kind] = kinds.get(bet.kind, 0) + 1
        count = " + ".join(f"{n} {PLURALS[k] if n > 1 else k}" for k, n in kinds.items())
        total = self.money(plan.staked) + (f" ({pct(plan.staked)} da banca)" if self.bankroll else "")
        intro = "As apostas da lista" if all(b.listed > 0 for b in plan.bets) else "As apostas da lista e uma múltipla"
        head = f"{HEAD}\n<b>{intro}: {count} · total {total}</b>"
        if previous:
            head += f"\n<i>Além das {previous} já enviadas para este dia (fora destas contas).</i>"
        blocks = [head, "\n".join(self.bet_lines(b) for b in plan.bets), self.numbers(plan)]
        if notes := self.notes(plan, min_picks):
            blocks.append("\n".join(notes))
        blocks.append(WHY_SINGLES if all(len(b.legs) == 1 for b in plan.bets) else
                      "<i>A múltipla só entra porque sobe a hipótese de lucro do dia. Um dia pode correr mal: o "
                      "lucro vem de repetir apostas com valor.</i>")
        if comparison := self.comparison(double, plan):
            blocks.append(comparison)
        return "\n\n".join(blocks)

    def render_empty(self, plan: Plan, double: Bet | None, previous: int) -> str:
        """Dia sem apostas com stake: não apostar (ou manter as de um relatório anterior)."""
        if previous:
            return f"{HEAD}\n<b>Sem apostas novas: a estratégia são as {previous} já enviadas para este dia.</b>"
        if (fun := plan.alternative) and fun.mode == "solucao":
            bet = fun.bets[0]
            edge = (f"valor esperado {sign(bet.edge)}{pct(abs(bet.edge))} do apostado"
                    if bet.legs[0].reference else "valor por medir (sem a Pinnacle)")
            blocks = [f"{HEAD}\n<b>Hoje a estratégia é só a solução do dia (🎯), com {self.stake(bet.stake)}.</b> "
                      "Nenhuma aposta passou as regras de valor (valor mínimo contra a Pinnacle, hipótese mínima e "
                      "notícias): a solução é a melhor opção que sobra, e por isso vai com a stake mínima.",
                      f"▪️ <b>{escape(bet.legs[0].label)}</b> ({escape(bet.legs[0].match)}) · odd {odds(bet.odds)} "
                      f"na {escape(bet.bookmaker)}\n      Ganha {pct(fun.p_profit, 0)} das vezes; {edge} "
                      f"({self.money(fun.expected_profit, signed=True)})."]
            if comparison := self.comparison(double):
                blocks.append(comparison)
            return "\n\n".join(blocks)
        blocks = [f"{HEAD}\n<b>Hoje a melhor estratégia é não apostar.</b> Nenhuma aposta passou as regras do "
                  "dia (valor mínimo contra a Pinnacle, hipótese mínima e notícias): apostar só por apostar perde "
                  "dinheiro a prazo."]
        if fun:
            bet = fun.bets[0]
            leg = bet.legs[0]
            average = f"ganha em média {pct(bet.edge)} do apostado, abaixo do valor mínimo exigido"
            blocks.append(
                f"🎲 <i>Se quiseres mesmo apostar, a melhor das restantes:</i> <b>{escape(leg.label)}</b> "
                f"({escape(leg.match)}) · odd {odds(bet.odds)} na {escape(bet.bookmaker)} · "
                f"<b>{self.stake(bet.stake)}</b>\n"
                f"      Termina o dia com lucro {pct(fun.p_profit, 0)} das vezes; {average} "
                f"({self.money(fun.expected_profit, signed=True)}).")
        if comparison := self.comparison(double):
            blocks.append(comparison)
        return "\n\n".join(blocks)

    # ------------------------------------------------------------ noite

    def evening(self, plans: list[dict], record: PlanRecord | None = None) -> str:
        """Bloco da estratégia no balanço da noite: resultado de cada plano do dia e o acumulado."""
        lines = []
        for plan in plans:
            if not plan.get("bets"):
                lines.append(f"{HEAD}: não apostar")
            else:
                lines.append(self._evening_plan(plan))
            if alt := plan.get("alternative"):
                label = " + ".join(escape(leg["label"]) for b in alt["bets"] for leg in b["legs"])
                title = "🎯 Solução do dia" if alt.get("mode") == "solucao" else "🎲 Aposta opcional"
                lines.append(f"{title} ({label}): {self.outcome(alt)}")
        if record and record.days:
            expected = f"{record.expected:.1f}".replace(".", ",")
            lines.append(f"📒 Estratégia, últimos 30 dias: {record.profitable} de {record.days} dias com lucro "
                         f"(previstos {expected}) · {self.money(record.profit, signed=True)}")
        return "\n".join(lines)

    def outcome(self, entry: dict, bold: bool = False) -> str:
        """Resultado de um plano (ou da aposta opcional): "✅ +1,20 €", "❌ −2,30 €" ou "⏳ por terminar"."""
        if entry.get("status") != "settled":
            return "⏳ por terminar"
        profit = entry["profit"]
        icon = "✅" if profit > 1e-9 else "❌" if profit < -1e-9 else "➖"
        money = self.money(profit, signed=True)
        return f"{icon} <b>{money}</b>" if bold else f"{icon} {money}"

    def _evening_plan(self, plan: dict) -> str:
        """Linhas de um plano no balanço: resultado (ou por terminar) e o que estava previsto."""
        kinds: dict[str, int] = {}
        for bet in plan["bets"]:
            kind = {1: "simples", 2: "dupla", 3: "tripla"}.get(len(bet["legs"]), "múltipla")
            kinds[kind] = kinds.get(kind, 0) + 1
        count = " + ".join(f"{n} {PLURALS[k] if n > 1 else k}" for k, n in kinds.items())
        return (f"{HEAD}: {self.outcome(plan, bold=True)}\n      {count} · apostado {self.money(plan['staked'])} · "
                f"previsto: {pct(plan['p_profit'], 0)} de hipóteses de lucro")
