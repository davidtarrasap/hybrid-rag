"""Answer model client: the harness's settings (AGENT_*) plus a hard cap on the reply."""

import os
from typing import Any

import httpx

from agent_eval.llm import DEFAULTS, ChatResponse
from agent_eval.trace import Usage

# With answer.PROMPT_BUDGET this fits the 8k window. Without a cap a reasoning model can loop:
# one dev question generated for over 30 minutes.
MAX_OUTPUT_TOKENS = 2048


class AnswerClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str,
        reasoning_effort: str | None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url, self.model, self.reasoning_effort = base_url, model, reasoning_effort
        self._http = httpx.Client(
            timeout=300.0, transport=transport, headers={"authorization": f"Bearer {api_key}"}
        )

    @classmethod
    def from_env(cls) -> "AnswerClient":
        defaults = DEFAULTS["AGENT"]

        def get(key: str) -> str:
            return os.environ.get(f"AGENT_{key}") or defaults[key]

        # Set but empty means "do not send it": the model then reasons before answering.
        effort = os.environ.get("AGENT_REASONING_EFFORT", defaults["REASONING_EFFORT"])
        return cls(get("BASE_URL"), get("MODEL"), get("API_KEY"), effort or None)

    def chat(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> ChatResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        response = self._http.post(f"{self.base_url}/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        usage = data.get("usage") or {}
        return ChatResponse(
            content=data["choices"][0]["message"].get("content") or "",
            usage=Usage(
                input_tokens=usage.get("prompt_tokens", 0),
                output_tokens=usage.get("completion_tokens", 0),
            ),
        )
