import json
from typing import Any

import httpx
import pytest

from hybrid_rag.llm import MAX_OUTPUT_TOKENS, AnswerClient


def server(content: str | None, seen: list[dict[str, Any]]) -> httpx.MockTransport:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": content}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 20},
            },
        )

    return httpx.MockTransport(handle)


def test_output_is_capped_so_reasoning_cannot_run_forever() -> None:
    seen: list[dict[str, Any]] = []
    client = AnswerClient("http://x/v1", "m", "k", "none", transport=server("ok [1]", seen))
    reply = client.chat([{"role": "user", "content": "q"}])
    assert seen[0]["max_tokens"] == MAX_OUTPUT_TOKENS
    assert seen[0]["reasoning_effort"] == "none" and seen[0]["temperature"] == 0
    assert reply.content == "ok [1]" and reply.usage.output_tokens == 20


def test_reply_cut_while_still_reasoning_is_empty_not_an_error() -> None:
    reply = AnswerClient("http://x/v1", "m", "k", None, transport=server(None, [])).chat([])
    assert reply.content == ""


def test_settings_come_from_the_harness_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_BASE_URL", "http://127.0.0.1:11435/v1")
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "")
    client = AnswerClient.from_env()
    assert client.base_url == "http://127.0.0.1:11435/v1" and client.reasoning_effort is None
