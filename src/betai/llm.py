"""Cliente LLM compatível com a API da OpenAI (OpenAI, OpenRouter, Groq, Azure, etc.)."""

from __future__ import annotations

import json
import logging

from openai import OpenAI, OpenAIError

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Erro irrecuperável ao chamar o LLM."""


class LLMClient:
    """Envia prompts e devolve respostas JSON já interpretadas."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None, retries: int = 2,
                 reasoning_effort: str | None = None, client: OpenAI | None = None) -> None:
        """Cria o cliente.

        Args:
            api_key: Chave da API.
            model: Nome do modelo.
            base_url: Endpoint alternativo compatível com OpenAI (opcional).
            retries: Tentativas extra quando a resposta não é JSON válido.
            reasoning_effort: Nível de raciocínio dos modelos que o têm ("none", "low", "medium", "high",
                "xhigh"); None para modelos sem raciocínio.
            client: Cliente já criado (substituível nos testes).
        """
        if client is None:
            client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
        self.client = client
        self.model = model
        self.retries = retries
        self.reasoning_effort = reasoning_effort

    def _sampling(self, temperature: float) -> dict:
        """Parâmetros de geração conforme o tipo de modelo.

        Os modelos de raciocínio recusam uma temperatura diferente da por omissão (erro 400): com eles envia-se
        o nível de raciocínio e não a temperatura.
        """
        if self.reasoning_effort:
            return {"reasoning_effort": self.reasoning_effort}
        return {"temperature": temperature}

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
                response = self.client.chat.completions.create(
                    model=self.model,
                    **self._sampling(temperature),
                    response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                return json.loads(response.choices[0].message.content or "{}")
            except json.JSONDecodeError as exc:
                last_error = exc
                log.warning("Resposta do LLM não é JSON válido; a repetir")
            except OpenAIError as exc:
                raise LLMError(str(exc)) from exc
        raise LLMError(f"JSON inválido após {self.retries + 1} tentativas: {last_error}")
