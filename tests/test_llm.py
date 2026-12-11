"""Testes dos clientes LLM: escolha do cliente, pedido ao Claude e leitura do JSON."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from betai.llm import ClaudeClient, LLMError, OpenAIClient, make_llm


class FakeStream:
    """Imita o gestor de contexto de `client.beta.messages.stream`."""

    def __init__(self, message: SimpleNamespace) -> None:
        self.message = message

    def __enter__(self) -> FakeStream:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def get_final_message(self) -> SimpleNamespace:
        return self.message


class FakeAnthropic:
    """Cliente falso que devolve as respostas dadas, por ordem, e guarda os pedidos."""

    def __init__(self, *texts: str, stop_reason: str = "end_turn") -> None:
        self.texts = list(texts)
        self.stop_reason = stop_reason
        self.calls: list[dict] = []
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **kwargs: object) -> FakeStream:
        self.calls.append(kwargs)
        content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=self.texts.pop(0))]
        return FakeStream(SimpleNamespace(content=content, stop_reason=self.stop_reason))


def test_make_llm_picks_claude_by_model_name() -> None:
    assert isinstance(make_llm(None, "claude-opus-5-5", anthropic_api_key="k"), ClaudeClient)
    assert isinstance(make_llm("k", "gpt-4o-mini"), OpenAIClient)


def test_claude_sends_effort_adaptive_thinking_and_fallback() -> None:
    fake = FakeAnthropic('{"ok": true}')
    client = ClaudeClient(None, "claude-opus-5-5", reasoning_effort="xhigh", client=fake)
    assert client.json("Sistema", "Pergunta") == {"ok": True}
    call = fake.calls[0]
    assert call["model"] == "claude-opus-5-5"
    assert call["output_config"] == {"effort": "xhigh"}
    assert call["thinking"] == {"type": "adaptive"}
    assert call["fallbacks"] == "default"
    assert "temperature" not in call
    assert call["system"].startswith("Sistema")


def test_claude_without_effort_sends_no_output_config() -> None:
    fake = FakeAnthropic("{}")
    ClaudeClient(None, "claude-opus-5-5", client=fake).json("s", "u")
    assert "output_config" not in fake.calls[0]


def test_claude_strips_code_fences_and_retries_invalid_json() -> None:
    fake = FakeAnthropic("não é JSON", '```json\n{"why": "x"}\n```')
    assert ClaudeClient(None, "claude-opus-5-5", client=fake).json("s", "u") == {"why": "x"}
    assert len(fake.calls) == 2


def test_claude_refusal_raises() -> None:
    fake = FakeAnthropic("{}", stop_reason="refusal")
    with pytest.raises(LLMError):
        ClaudeClient(None, "claude-opus-5-5", client=fake).json("s", "u")


def test_openai_client_keeps_reasoning_effort_instead_of_temperature() -> None:
    calls: list[dict] = []

    def create(**kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'))])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    client = OpenAIClient("k", "gpt-x", reasoning_effort="high", client=fake)
    assert client.json("s", "u") == {"a": 1}
    assert calls[0]["reasoning_effort"] == "high" and "temperature" not in calls[0]
