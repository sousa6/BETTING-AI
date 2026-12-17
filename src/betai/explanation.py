"""Explicação detalhada de cada aposta ("💡 Porquê"): secções do LLM, validação e HTML do Telegram.

O LLM devolve uma lista de secções (preço, forma, padrões do mercado, confrontos diretos, tática, cansaço, notícias,
veredicto), cada uma com UMA conclusão e 1–3 factos com números. Este módulo:

- valida as secções (só tópicos conhecidos e com dados no pedido; números que não estão nos dados → o facto cai);
- desenha-as em HTML do Telegram: título em itálico, conclusão a negrito, factos em lista; tudo o que vem do LLM é
  escapado e as únicas etiquetas são as que o código põe (com verificação final do equilíbrio das etiquetas);
- converte com segurança marcas **…** do LLM em <b>…</b> (texto corrido) ou retira-as;
- mede o texto como o Telegram (unidades UTF-16 do texto visível) e corta factos/secções de menor prioridade para
  caber no orçamento; divide as mensagens sem nunca cortar uma etiqueta a meio.

Puro Python, sem dependências do resto do projeto (o relatório passa-lhe os valores de que precisa). Os blocos do
pedido que dão origem a cada tópico estão documentados em payload.py.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from html import escape, unescape

log = logging.getLogger(__name__)

TELEGRAM_LIMIT = 4096
SEPARATOR = "──────────"

# Ordem de leitura: o que o jogo diz da aposta (leitura) → porque é aposta (preço) → o que a explica e já está no
# preço → o que pode mudar a decisão
# (notícias) → decisão.
TOPIC_ORDER = ("reading", "price", "form", "market", "h2h", "tactics", "fatigue", "news", "verdict")
TITLES = {
    "reading": ("🧠", "Leitura do jogo"),
    "price": ("💶", "Preço"),
    "form": ("📊", "Forma e adversários"),
    "h2h": ("🤝", "Confrontos diretos"),
    "tactics": ("🧩", "Tática"),
    "fatigue": ("🔋", "Calendário e cansaço"),
    "news": ("📰", "Notícias"),
}
MARKET_TITLES = {
    "1x2": ("🏟️", "Em casa e fora"),
    "totals": ("⚽", "Golos"),
    "btts": ("🥅", "Ambas marcam"),
    "handicap": ("📐", "Margem de vitória"),
    "ht": ("⏱️", "Primeira parte"),
    "ht_totals": ("⏱️", "Primeira parte"),
    "home_totals": ("⚽", "Golos"),
    "away_totals": ("⚽", "Golos"),
    "result_totals": ("⚽", "Resultado e golos"),
    "btts_totals": ("⚽", "Golos"),
    "dc": ("🏟️", "Em casa e fora"),
    "corners": ("🚩", "Cantos"),
}
VERDICT_ICONS = {"confirm": "✅", "caution": "🟠", "avoid": "🚫"}
# Ao cortar para caber no orçamento: primeiro os factos/secções que menos pesam na decisão.
TRIM_ORDER = ("tactics", "h2h", "fatigue", "market", "form", "reading", "news", "price")

MAX_FACTS = 3
NEWS_FACTS = 4
MAX_CONCLUSION = 220
MAX_FACT = 200
SMALL_COUNTS = 10  # contagens que o LLM pode fazer sobre listas dos dados (ex.: derrotas nos últimos 6)
# Números que o próprio prompt dá ao LLM (linha dos "mais de 2,5 golos", lista dos ≥ 60%, jogo inteiro de 90
# minutos, 15 000 jogos do teste): têm de constar aqui, senão o facto que os cita cai por engano.
PROMPT_NUMBERS = (2.5, 60.0, 90.0, 15000.0)
VERDICT_FALLBACK = {
    "confirm": "Mantém-se: as notícias não mostram nada contra a aposta.",
    "caution": "Com dúvidas nas notícias (ver riscos).",
    "avoid": "Desaconselhada pelas notícias.",
}

_NUMBER = re.compile(r"\d{1,3}(?: \d{3})+(?:,\d+)?|\d+(?:[.,]\d+)?")
_TAG = re.compile(r"</?([a-z]+)>")
_STRAY_TAGS = re.compile(r"</?(?:b|i|u|s|strong|em|code|pre)>", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[•\-–*]|\d+[.)])\s+")
_NO_NEWS = "(no recent news found)"


@dataclass(frozen=True)
class Section:
    """Uma secção da explicação.

    Attributes:
        topic: Tópico (ver TOPIC_ORDER).
        conclusion: Conclusão numa frase (mostrada a negrito).
        facts: Factos com números que sustentam a conclusão (0–3).
    """

    topic: str
    conclusion: str
    facts: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """Versão para gravar/registar (JSON)."""
        return {"topic": self.topic, "conclusion": self.conclusion, "facts": list(self.facts)}


# ---------------------------------------------------------------- dados disponíveis


def available_topics(payload: dict) -> set[str]:
    """Tópicos com dados no pedido ao LLM: uma secção sobre outra coisa seria inventada e é descartada."""
    topics = {"price", "verdict"}
    if payload.get("home_team") or payload.get("away_team"):
        topics |= {"form", "market"}
    if payload.get("corners"):
        topics.add("market")
    if payload.get("head_to_head"):
        topics.add("h2h")
    if payload.get("tactics") or payload.get("style"):
        topics.add("tactics")
    if payload.get("midweek") or payload.get("fatigue"):
        topics.add("fatigue")
    if [n for n in payload.get("news") or [] if n != _NO_NEWS]:
        topics.add("news")
    if topics - {"price", "verdict"}:  # sem nada do jogo analisado, uma "leitura" seria inventada
        topics.add("reading")
    return topics


def coverage(payload: dict, sources: Iterable[str] = ()) -> str:
    """O que foi consultado para a aposta e o que faltou, escrito pelo código (não depende do LLM).

    Args:
        payload: Pedido ao LLM (ver payload.py).
        sources: Fonte de cada notícia lida.
    """
    topics = available_topics(payload)
    names = {"form": "forma e golos", "h2h": "confrontos diretos", "tactics": "tática", "fatigue": "calendário"}
    tactics = payload.get("tactics") or {}
    pairs = {"form": (payload.get("home_team"), payload.get("away_team")),
             "tactics": (tactics.get("home_profile"), tactics.get("away_profile"))}
    one_sided = {topic for topic, (home, away) in pairs.items() if bool(home) != bool(away)}
    seen = [name + (" (só de uma equipa)" if topic in one_sided else "")
            for topic, name in names.items() if topic in topics]
    missing = [name for topic, name in names.items() if topic not in topics]
    sources = list(sources)
    if sources:
        unique = list(dict.fromkeys(sources))
        plural = "s" if len(sources) != 1 else ""
        seen.append(f"{len(sources)} notícia{plural} ({', '.join(unique[:4])}{'…' if len(unique) > 4 else ''})")
    else:
        missing.append("notícias")
    text = f"Analisado: {', '.join(['preço', *seen])}."
    return text + (f" Sem dados: {', '.join(missing)}." if missing else "")


class NumberGuard:
    """Verifica se os números de um texto do LLM existem nos dados que lhe foram dados.

    Aceita um número do texto quando há nos dados um valor igual à precisão escrita ("48%" aceita 48,4; "2,1"
    aceita 2,12), o mesmo valor em percentagem (0,484 → 48) ou uma contagem pequena (≤ SMALL_COUNTS), que o LLM pode
    fazer sobre listas dos dados. Não apanha tudo (uma contagem errada passa), mas apanha percentagens, odds, médias
    e datas inventadas.
    """

    def __init__(self, payload: dict, small_counts: int = SMALL_COUNTS,
                 extra: Iterable[float] = PROMPT_NUMBERS) -> None:
        """Recolhe todos os números do pedido (valores e números dentro de textos) e os do prompt (extra)."""
        self.small_counts = small_counts
        self.values: set[float] = set(extra)
        self._collect(payload)

    def _collect(self, value: object) -> None:
        """Percorre o pedido e guarda os números."""
        if isinstance(value, bool) or value is None:
            return
        if isinstance(value, int | float):
            number = abs(float(value))
            self.values.add(number)
            if 0 < number < 1:
                self.values.add(100 * number)
        elif isinstance(value, str):
            self.values.update(_to_float(token) for token in _NUMBER.findall(value))
        elif isinstance(value, dict):  # só os valores: os nomes das chaves ("over25_pct") não são dados
            for item in value.values():
                self._collect(item)
        elif isinstance(value, list | tuple):
            for item in value:
                self._collect(item)

    def supported(self, token: str) -> bool:
        """Se o número (como escrito no texto) existe nos dados."""
        number = _to_float(token)
        decimals = len(re.split(r"[.,]", token.replace(" ", ""))[1]) if re.search(r"[.,]", token) else 0
        if decimals == 0 and number <= self.small_counts:
            return True
        tolerance = 0.5 * 10 ** -decimals + 1e-9
        return any(abs(number - v) <= tolerance for v in self.values)

    def unsupported(self, text: str) -> list[str]:
        """Números do texto que não existem nos dados (vazio = tudo confirmado)."""
        return [token for token in _NUMBER.findall(text) if not self.supported(token)]


def _to_float(token: str) -> float:
    """ "2,22" ou "2.22" → 2.22; "15 000" → 15000."""
    return float(token.replace(" ", "").replace(",", "."))


# ---------------------------------------------------------------- leitura das secções


def _clean(text: object) -> str:
    """Texto de uma conclusão ou facto: uma linha, sem marcadores de lista, sem ** e sem etiquetas HTML."""
    if not isinstance(text, str):
        return ""
    text = _STRAY_TAGS.sub("", text).replace("**", "").replace("__", "")
    text = _BULLET.sub("", " ".join(text.split()))
    return text.strip()


def _shorten(text: str, limit: int) -> str:
    """Corta numa palavra e acaba em "…" se passar o limite."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0].rstrip(",;:") + "…"


class SectionParser:
    """Converte a resposta do LLM em secções válidas, pela ordem fixa de leitura."""

    def __init__(self, available: set[str], guard: NumberGuard | None = None) -> None:
        """Cria o leitor.

        Args:
            available: Tópicos com dados no pedido (ver available_topics).
            guard: Verificação dos números (None = sem verificação).
        """
        self.available = available
        self.guard = guard
        self.dropped: list[str] = []  # o que caiu e porquê (para o registo)

    def parse(self, raw: object) -> list[Section]:
        """Secções válidas: tópico conhecido e com dados, conclusão não vazia e com números confirmados.

        Um facto com um número que não está nos dados cai; uma conclusão assim faz cair a secção toda. Tópicos
        repetidos: fica o primeiro. O veredicto não leva factos (os riscos são mostrados à parte).
        """
        if not isinstance(raw, list):
            return []
        kept: dict[str, Section] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            topic = str(item.get("topic", "")).strip().lower()
            if topic not in TOPIC_ORDER or topic in kept:
                continue
            if topic not in self.available:
                self.dropped.append(f"{topic}: sem dados no pedido")
                continue
            conclusion = _clean(item.get("conclusion"))
            if not conclusion:
                continue
            if self.guard and (bad := self.guard.unsupported(conclusion)):
                self.dropped.append(f"{topic}: conclusão com números fora dos dados {bad}")
                continue  # o preço e o veredicto voltam pelo complete() com o texto do código
            facts = []
            raw = item.get("facts") or []
            raw = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []  # um facto solto conta
            for fact in raw if topic != "verdict" else []:
                fact = _clean(fact)
                if not fact:
                    continue
                if self.guard and (bad := self.guard.unsupported(fact)):
                    self.dropped.append(f"{topic}: facto com números fora dos dados {bad}: {fact}")
                    continue
                facts.append(_shorten(fact, MAX_FACT))
            limit = NEWS_FACTS if topic == "news" else MAX_FACTS
            kept[topic] = Section(topic, _shorten(conclusion, MAX_CONCLUSION), tuple(facts[:limit]))
        if self.dropped:
            log.info("Explicação: partes descartadas: %s", "; ".join(self.dropped))
        return [kept[t] for t in TOPIC_ORDER if t in kept]


def complete(sections: list[Section], price: Section, verdict: str) -> list[Section]:
    """Garante a secção do preço (primeira) e a do veredicto (última), com o texto do código se faltarem."""
    if not sections:
        return []
    done = list(sections)
    if not any(s.topic == "price" for s in done):
        done.insert(0, price)
    if not any(s.topic == "verdict" for s in done):
        done.append(Section("verdict", VERDICT_FALLBACK.get(verdict, VERDICT_FALLBACK["caution"])))
    return done


def price_fallback(probability: float, odds: float, edge: float, pinnacle: bool, filler: bool = False,
                   high: bool = False) -> Section:
    """Secção do preço escrita pelo código (quando o LLM não a deu ou foi descartada): nunca há aposta sem ela."""
    source = "A Pinnacle, a casa de referência, dá" if pinnacle else "Estimamos"
    price = f"{odds:.2f}".replace(".", ",")
    fact = f"{source} {100 * probability:.0f}% de hipóteses; a odd {price} paga como se fossem {100 / odds:.0f}%."
    if filler:
        conclusion = "Aposta de complemento: a melhor opção que sobrou num dia com poucas apostas de valor."
    elif high:
        conclusion = ("Resultado provável, mas a odd paga menos do que a hipótese justifica." if edge < 0
                      else "Resultado provável e a odd ainda paga um pouco mais do que a hipótese.")
    else:
        conclusion = ("Há valor: a odd paga mais do que a hipótese real." if edge > 0
                      else "Sem valor: a odd paga menos do que a hipótese real.")
    return Section("price", conclusion, (fact,))


def checked_text(text: object, guard: NumberGuard | None = None, limit: int = MAX_CONCLUSION) -> str:
    """Texto curto do LLM (ex. o resumo) limpo numa linha; vazio se não for texto ou tiver números inventados."""
    clean = _clean(text)
    if not clean or (guard and guard.unsupported(clean)):
        return ""
    return _shorten(clean, limit)


# ---------------------------------------------------------------- HTML do Telegram


class TelegramHtml:
    """Conversões seguras para o modo HTML do Telegram (só <b>, <i> e <u> postos pelo código)."""

    ALLOWED = ("b", "i", "u")

    @staticmethod
    def inline(text: str, bold_marks: bool = True) -> str:
        """Escapa o texto e converte pares **…** em <b>…</b> (ou retira-os, com bold_marks=False).

        Um ** sem par é retirado. Se, ainda assim, o resultado não tiver as etiquetas equilibradas, devolve o texto
        escapado sem nenhuma marca (nunca uma mensagem que o Telegram recuse).
        """
        safe = escape(text, quote=False)
        if bold_marks:
            safe = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<b>\1</b>", safe)
        safe = safe.replace("**", "")
        if TelegramHtml.balanced(safe):
            return safe
        return escape(text.replace("**", ""), quote=False)

    @staticmethod
    def balanced(html: str) -> bool:
        """Se as etiquetas estão equilibradas e são só as permitidas (o resto do texto tem de estar escapado)."""
        stack: list[str] = []
        position = 0
        for match in _TAG.finditer(html):
            if "<" in html[position:match.start()] or ">" in html[position:match.start()]:
                return False
            position = match.end()
            tag = match.group(1)
            if tag not in TelegramHtml.ALLOWED:
                return False
            if match.group(0).startswith("</"):
                if not stack or stack.pop() != tag:
                    return False
            else:
                stack.append(tag)
        rest = html[position:]
        return not stack and "<" not in rest and ">" not in rest

    @staticmethod
    def visible_length(html: str) -> int:
        """Comprimento como o Telegram o conta: unidades UTF-16 do texto visível (sem etiquetas, entidades feitas).

        O limite de 4096 é sobre o texto depois de interpretadas as etiquetas; os emojis fora do plano básico contam
        2 (o len() do Python conta 1).
        """
        text = unescape(_TAG.sub("", html))
        return len(text.encode("utf-16-le")) // 2


def _cut_utf16(text: str, units: int) -> str:
    """Corta o texto a `units` unidades UTF-16 (como o Telegram conta), sem partir um emoji ao meio."""
    used = 0
    for i, char in enumerate(text):
        used += len(char.encode("utf-16-le")) // 2
        if used > units:
            return text[:i]
    return text


# ---------------------------------------------------------------- desenho


class ExplanationRenderer:
    """Desenha as secções: título (ícone + itálico), conclusão a negrito e factos em lista."""

    def __init__(self, compact: bool = False, budget: int = 3000) -> None:
        """Cria o desenhador.

        Args:
            compact: Um facto por secção (lista "alta probabilidade").
            budget: Comprimento visível máximo da explicação (unidades do Telegram); corta o que menos pesa.
        """
        self.compact = compact
        self.budget = budget

    @staticmethod
    def title(topic: str, market: str, verdict: str) -> str:
        """Título da secção ("💶 <i>Preço</i>"); o de padrões depende do mercado e o do veredicto da decisão."""
        if topic == "market":
            icon, text = MARKET_TITLES.get(market, ("📌", "Padrões"))
        elif topic == "verdict":
            icon, text = VERDICT_ICONS.get(verdict, "🟠"), "Veredicto"
        else:
            icon, text = TITLES[topic]
        return f"{icon} <i>{text}</i>"

    def _html(self, sections: list[Section], market: str, verdict: str, risks: list[str]) -> str:
        """HTML das secções (sem cortes)."""
        parts = []
        for section in sections:
            lines = [self.title(section.topic, market, verdict),
                     f"<b>{TelegramHtml.inline(section.conclusion, bold_marks=False)}</b>"]
            lines += [f"• {TelegramHtml.inline(fact, bold_marks=False)}" for fact in section.facts]
            if section.topic == "verdict":
                lines += [f"⚠️ {TelegramHtml.inline(risk, bold_marks=False)}" for risk in risks]
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    def render(self, sections: Iterable[Section], market: str, verdict: str, risks: list[str] | None = None) -> str:
        """HTML da explicação, dentro do orçamento; secções sem veredicto recebem os riscos numa secção própria."""
        risks = [r for r in (risks or []) if r]
        items = [replace(s, facts=s.facts[:1]) if self.compact else s for s in sections]
        if risks and not any(s.topic == "verdict" for s in items):
            items.append(Section("verdict", "Riscos a ter em conta."))
        html = self._html(items, market, verdict, risks)
        while TelegramHtml.visible_length(html) > self.budget and self._trim(items):
            html = self._html(items, market, verdict, risks)
        if not TelegramHtml.balanced(html):  # defesa final: nunca enviar HTML que o Telegram recuse
            log.warning("Explicação com etiquetas desequilibradas: enviada sem formatação")
            html = escape(unescape(_TAG.sub("", html)))
        return html

    @staticmethod
    def _trim(items: list[Section]) -> bool:
        """Corta um facto (ou, sem factos, uma secção) do tópico que menos pesa; False se já não há o que cortar."""
        for topic in TRIM_ORDER:
            for i, section in enumerate(items):
                if section.topic == topic and len(section.facts) > 1:
                    items[i] = replace(section, facts=section.facts[:-1])
                    return True
        for topic in TRIM_ORDER:
            for i, section in enumerate(items):
                if section.topic == topic and section.facts:
                    items[i] = replace(section, facts=())
                    return True
        for topic in TRIM_ORDER[:-1]:  # o preço e o veredicto ficam sempre
            for i, section in enumerate(items):
                if section.topic == topic:
                    del items[i]
                    return True
        return False


# ---------------------------------------------------------------- mensagens


def split_messages(blocks: list[str], limit: int = TELEGRAM_LIMIT, joiner: str = "\n\n") -> list[str]:
    """Junta blocos em mensagens até ao limite (medido como o Telegram), sem cortar um bloco nem uma etiqueta.

    Um bloco maior do que o limite é partido em linhas (cada linha do relatório tem as etiquetas fechadas); uma
    linha sozinha maior do que o limite segue sem formatação, cortada. Um separador nunca abre uma mensagem.
    """
    pieces: list[str] = []
    for block in blocks:
        if TelegramHtml.visible_length(block) <= limit:
            pieces.append(block)
            continue
        chunk = ""
        for line in block.split("\n"):
            if TelegramHtml.visible_length(line) > limit:
                line = escape(_cut_utf16(unescape(_TAG.sub("", line)), limit - 1))
            candidate = f"{chunk}\n{line}" if chunk else line
            if TelegramHtml.visible_length(candidate) > limit:
                pieces.append(chunk)
                candidate = line
            chunk = candidate
        if chunk:
            pieces.append(chunk)
    messages, current = [], ""
    for piece in pieces:
        candidate = f"{current}{joiner}{piece}" if current else piece
        if TelegramHtml.visible_length(candidate) > limit and current:
            messages.append(current)
            candidate = "" if piece == SEPARATOR else piece
        current = candidate
    if current:
        messages.append(current)
    return [m for m in messages if m.strip() and m.strip() != SEPARATOR]
