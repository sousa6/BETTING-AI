"""Clientes LLM que devolvem respostas JSON: Claude (API da Anthropic) e APIs compatíveis com a OpenAI."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod

import anthropic
from openai import OpenAI, OpenAIError

log = logging.getLogger(__name__)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


class LLMError(RuntimeError):
    """Erro irrecuperável ao chamar o LLM."""


class LLMClient(ABC):
    """Base comum: pede JSON ao modelo e repete quando a resposta não é JSON válido."""

    def __init__(self, model: str, retries: int = 2, reasoning_effort: str | None = None) -> None:
        """Guarda a configuração comum.

        Args:
            model: Nome do modelo.
            retries: Tentativas extra quando a resposta não é JSON válido.
            reasoning_effort: Nível de raciocínio ("low", "medium", "high", "xhigh", "max"); None para o
                valor por omissão do modelo.
        """
        self.model = model
        self.retries = retries
        self.reasoning_effort = reasoning_effort

    @abstractmethod
    def _complete(self, system: str, user: str, temperature: float) -> str:
        """Faz um pedido e devolve o texto da resposta.

        Raises:
            LLMError: se a API falhar ou recusar o pedido.
        """

    def json(self, system: str, user: str, temperature: float = 0.2) -> dict:
        """Pede uma resposta em JSON.

        Args:
            system: Instruções de sistema.
            user: Mensagem do utilizador.
            temperature: Criatividade (baixa para extração, mais alta para copy); ignorada nos modelos de
                raciocínio.

        Returns:
            O objeto JSON devolvido pelo modelo.

        Raises:
            LLMError: se a API falhar ou o JSON continuar inválido após as tentativas.
        """
        last_error: Exception | None = None
        for _ in range(self.retries + 1):
            try:
                return json.loads(_FENCE.sub("", self._complete(system, user, temperature).strip()) or "{}")
            except json.JSONDecodeError as exc:
                last_error = exc
                log.warning("Resposta do LLM não é JSON válido; a repetir")
        raise LLMError(f"JSON inválido após {self.retries + 1} tentativas: {last_error}")


class OpenAIClient(LLMClient):
    """Cliente para APIs compatíveis com a OpenAI (OpenAI, OpenRouter, Groq, Azure, etc.)."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None, retries: int = 2,
                 reasoning_effort: str | None = None, client: OpenAI | None = None) -> None:
        """Cria o cliente.

        Args:
            api_key: Chave da API.
            model: Nome do modelo.
            base_url: Endpoint alternativo compatível com OpenAI (opcional).
            retries: Tentativas extra quando a resposta não é JSON válido.
            reasoning_effort: Nível de raciocínio dos modelos que o têm; None para modelos sem raciocínio.
            client: Cliente já criado (substituível nos testes).
        """
        super().__init__(model, retries, reasoning_effort)
        if client is None:
            client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        self.client = client

    def _sampling(self, temperature: float) -> dict:
        """Parâmetros de geração conforme o tipo de modelo.

        Os modelos de raciocínio recusam uma temperatura diferente da por omissão (erro 400): com eles envia-se
        o nível de raciocínio e não a temperatura.
        """
        if self.reasoning_effort:
            return {"reasoning_effort": self.reasoning_effort}
        return {"temperature": temperature}

    def _complete(self, system: str, user: str, temperature: float) -> str:
        """Pede uma resposta em modo JSON."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                **self._sampling(temperature),
                response_format={"type": "json_object"},
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
        except OpenAIError as exc:
            raise LLMError(str(exc)) from exc
        return response.choices[0].message.content or ""


class ClaudeClient(LLMClient):
    """Cliente para os modelos Claude, pela API da Anthropic.

    Usa raciocínio adaptativo (sempre ligado no Opus 5.5) com o nível de esforço configurado, em streaming para
    não esbarrar nos tempos limite com esforço alto, e com o modelo de recurso do servidor quando o pedido é
    recusado pelos filtros de segurança.
    """

    MAX_TOKENS = 64000
    JSON_RULE = "\n\nReply with the JSON object only: no text before or after it, no code fences."
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, api_key: str | None, model: str, retries: int = 2, reasoning_effort: str | None = None,
                 client: anthropic.Anthropic | None = None) -> None:
        """Cria o cliente.

        Args:
            api_key: Chave da API da Anthropic; None usa as credenciais do ambiente.
            model: Nome do modelo (ex.: "claude-opus-5-5").
            retries: Tentativas extra quando a resposta não é JSON válido.
            reasoning_effort: Nível de esforço ("low" a "max"); None usa o do modelo.
            client: Cliente já criado (substituível nos testes).
        """
        super().__init__(model, retries, reasoning_effort)
        self.client = client or anthropic.Anthropic(api_key=api_key)

    def _complete(self, system: str, user: str, temperature: float) -> str:
        """Pede a resposta e devolve o texto, ignorando os blocos de raciocínio."""
        options: dict = {"output_config": {"effort": self.reasoning_effort}} if self.reasoning_effort else {}
        try:
            with self.client.beta.messages.stream(
                model=self.model,
                max_tokens=self.MAX_TOKENS,
                thinking={"type": "adaptive"},
                betas=[self.FALLBACK_BETA],
                fallbacks="default",
                system=system + self.JSON_RULE,
                messages=[{"role": "user", "content": user}],
                **options,
            ) as stream:
                message = stream.get_final_message()
        except anthropic.APIError as exc:
            raise LLMError(str(exc)) from exc
        if message.stop_reason == "refusal":
            raise LLMError("O modelo recusou o pedido")
        return "".join(block.text for block in message.content if block.type == "text")


def make_llm(api_key: str | None, model: str, base_url: str | None = None,
             reasoning_effort: str | None = None, anthropic_api_key: str | None = None) -> LLMClient:
    """Escolhe o cliente pelo nome do modelo: "claude-…" vai à Anthropic, o resto a uma API tipo OpenAI.

    Args:
        api_key: Chave da API compatível com a OpenAI.
        model: Nome do modelo.
        base_url: Endpoint alternativo compatível com OpenAI (opcional).
        reasoning_effort: Nível de raciocínio/esforço.
        anthropic_api_key: Chave da API da Anthropic (para os modelos Claude).
    """
    if model.startswith("claude-"):
        return ClaudeClient(anthropic_api_key, model, reasoning_effort=reasoning_effort)
    return OpenAIClient(api_key or "", model, base_url, reasoning_effort=reasoning_effort)
