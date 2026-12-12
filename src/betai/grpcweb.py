"""gRPC-web mínimo em Python puro para a API de oferta da Betclic (offering.begmedia.com).

A página de um jogo na Betclic só traz no HTML (ng-state) a categoria "Top"; as outras (ex.: "Estatísticas", onde
estão os cantos) chegam pelo pedido gRPC-web `MatchService/GetMatchWithNotification` com `category_id`, sem sessão
iniciada nem parâmetros no endereço. Este módulo codifica o pedido, separa as tramas da resposta e descodifica as
mensagens com um esquema mínimo (números de campo tirados dos descritores protobuf-ts do main.js da Betclic: os
números de campo do protobuf são estáveis por desenho). A resposta é um stream (dados + notificações): basta a
primeira trama de dados completa, e o stream deve ser fechado logo a seguir (first_data_frame_complete).
"""

from __future__ import annotations

import struct

URL = "https://offering.begmedia.com/web/offering.access.api/offering.access.api.MatchService/GetMatchWithNotification"
HEADERS = {
    "Content-Type": "application/grpc-web+proto",
    "Accept": "application/grpc-web+proto",
    "X-Grpc-Web": "1",
    "X-BG-REGULATION": "PT",
    "X-BG-Ref-Brand": "BETCLIC",
    "X-BG-Ref-Regulator-Zone": "PT",
    "X-BG-Ref-Platform": "DESKTOP",
    "Accept-Language": "pt-PT",
    "Origin": "https://www.betclic.pt",
    "Referer": "https://www.betclic.pt/",
}
STATS_CATEGORY = "ca_ftb_prp"  # separador "Estatísticas" (cantos, cartões, remates…)

# Esquema mínimo: mensagem → {campo: (nome, tipo, repetido)}; tipo = "string" | "double" | "int" | "bool" | "skip" |
# outra mensagem do esquema.
SCHEMA: dict[str, dict[int, tuple[str, str, bool]]] = {
    "GetMatchResponse": {1: ("payload", "GetMatchPayload", False), 2: ("notifications", "skip", False)},
    "GetMatchPayload": {1: ("match", "Match", False)},
    "Match": {1: ("matchId", "int", False), 2: ("name", "string", False), 3: ("matchDateUtc", "string", False),
              4: ("isLive", "bool", False), 7: ("openMarketCount", "int", False),
              10: ("categories", "Category", True), 11: ("subCategories", "SubCategory", True),
              12: ("contestants", "Contestant", True)},
    "Category": {2: ("id", "string", False), 3: ("name", "string", False)},
    "SubCategory": {1: ("id", "string", False), 2: ("name", "string", False), 3: ("markets", "Market", True)},
    "Contestant": {2: ("contestantId", "int", False), 3: ("name", "string", False)},
    "Market": {1: ("id", "int", False), 2: ("name", "string", False), 9: ("layout", "int", False),
               10: ("selectionMatrix", "Row", True), 11: ("splitCardGroups", "SplitCard", True),
               13: ("groupMarkets", "Market", True), 14: ("tabs", "Tab", True),
               16: ("mainSelections", "Selection", True)},
    "Row": {1: ("selections", "Cell", True)},
    "Cell": {1: ("selection", "Selection", False)},
    "SplitCard": {1: ("name", "string", False), 2: ("selections", "Selection", True)},
    "Tab": {1: ("name", "string", False), 2: ("tabMarkets", "Market", True)},
    "Selection": {1: ("id", "int", False), 10: ("name", "string", False), 12: ("odds", "double", False),
                  14: ("status", "int", False)},
}


def _varint(value: int) -> bytes:
    """Inteiro sem sinal em varint (protobuf)."""
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def encode_get_match_request(match_id: int, category_id: str | None = STATS_CATEGORY, language: str = "pt") -> bytes:
    """Corpo gRPC-web do pedido GetMatchRequest (trama de dados: 0x00 + comprimento big-endian + mensagem).

    Args:
        match_id: Número do jogo na Betclic (o do endereço da página, "…-m<número>").
        category_id: Separador pedido (None = o separador por omissão, "Top").
        language: Língua dos nomes.
    """
    msg = b"\x08" + _varint(int(match_id))
    lang = language.encode()
    msg += b"\x12" + _varint(len(lang)) + lang
    if category_id:
        cat = category_id.encode()
        msg += b"\x1a" + _varint(len(cat)) + cat
    return b"\x00" + struct.pack(">I", len(msg)) + msg


def frames(body: bytes) -> list[tuple[int, bytes]]:
    """Tramas completas (flag, conteúdo) da resposta; a última pode faltar se o stream foi cortado.

    Flag 0x00 = dados; 0x80 = trailers (estado gRPC).
    """
    out, pos = [], 0
    while pos + 5 <= len(body):
        flag, size = body[pos], struct.unpack(">I", body[pos + 1:pos + 5])[0]
        if pos + 5 + size > len(body):
            break
        out.append((flag, body[pos + 5:pos + 5 + size]))
        pos += 5 + size
    return out


def first_data_frame_complete(body: bytes) -> bool:
    """Se já chegou a primeira trama de dados inteira (para fechar o stream sem esperar notificações)."""
    return any(flag == 0 for flag, _ in frames(body))


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    """Lê um varint a partir de `pos`; devolve (valor, posição seguinte)."""
    shift = result = 0
    while True:
        byte = data[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7


def _field(raw: int | bytes, typ: str) -> object:
    """Valor de um campo já lido, pelo tipo do esquema."""
    if typ == "string":
        return raw.decode("utf-8", "replace")  # type: ignore[union-attr]
    if typ == "double":
        return struct.unpack("<d", raw)[0]  # type: ignore[arg-type]
    if typ == "int":
        return raw - (1 << 64) if raw >= 1 << 63 else raw  # type: ignore[operator]
    if typ == "bool":
        return bool(raw)
    return decode(raw, typ)  # type: ignore[arg-type]


def decode(data: bytes, message: str) -> dict:
    """Descodifica uma mensagem com o esquema mínimo (campos desconhecidos são ignorados).

    O resultado tem a forma do estado embutido nas páginas (ng-state): as células da grelha de seleções ficam
    {"selectionOneof": {"oneofKind": "selection", "selection": {...}}}.

    Raises:
        ValueError: bytes truncados, tipo de fio inesperado ou campo com um tipo diferente do esquema.
    """
    fields = SCHEMA[message]
    out: dict = {}
    pos = 0
    try:
        while pos < len(data):
            key, pos = _read_varint(data, pos)
            number, wire = key >> 3, key & 7
            raw: int | bytes
            if wire == 0:
                raw, pos = _read_varint(data, pos)
            elif wire in (1, 2, 5):
                if wire == 2:
                    size, pos = _read_varint(data, pos)
                else:
                    size = 8 if wire == 1 else 4
                if pos + size > len(data):
                    raise ValueError(f"mensagem {message} truncada")
                raw, pos = data[pos:pos + size], pos + size
            else:
                raise ValueError(f"tipo de fio {wire} não suportado")
            if number not in fields or fields[number][1] == "skip":
                continue
            name, typ, repeated = fields[number]
            value = _field(raw, typ)
            if repeated:
                out.setdefault(name, []).append(value)
            else:
                out[name] = value
    except (IndexError, struct.error) as exc:
        raise ValueError(f"mensagem {message} truncada") from exc
    except (TypeError, AttributeError) as exc:  # tipo de fio diferente do esquema (o formato mudou)
        raise ValueError(f"mensagem {message} com formato inesperado") from exc
    if message == "Cell":  # a mesma forma do ng-state (oneof do protobuf-ts)
        return {"selectionOneof": {"oneofKind": "selection", "selection": out["selection"]}
                if "selection" in out else {"oneofKind": None}}
    return out


def decode_response(body: bytes) -> dict | None:
    """Payload da primeira trama de dados ({"match": {...}}, como no ng-state), ou None se não houver.

    Raises:
        ValueError: a trama de dados está corrompida.
    """
    for flag, payload in frames(body):
        if flag == 0:
            return decode(payload, "GetMatchResponse").get("payload")
    return None
