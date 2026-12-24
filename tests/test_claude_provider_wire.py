"""Wire-level tests: the real Anthropic SDK against a local HTTP server.

A fake client accepts any keyword, so it cannot catch parameters the SDK or the
Messages API rejects. These tests assert on the request body that is sent.
"""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from llm.core.types import LLMInput, Message, Role, ToolCall, ToolDefinition
from llm.providers.claude import ClaudeProvider
from llm.tools import ReActAgent, ToolExecutor, ToolRegistry

THINKING = {"type": "thinking", "thinking": "", "signature": "sig-1"}


def tool_use(id: str, key: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": id, "name": "lookup", "input": {"key": key}}


def reply(content: list[dict[str, Any]], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-6",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


class Api:
    def __init__(self) -> None:
        self.replies: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.url = ""


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Iterator[Api]:
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    state = Api()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            state.requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps(state.replies.pop(0)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    state.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield state
    server.shutdown()
    server.server_close()
    thread.join()


def run_agent(api: Api, calls: list[str]) -> Any:
    def lookup(key: str) -> str:
        calls.append(key)
        if key == "bad":
            raise RuntimeError("boom")
        return f"value:{key}"

    registry = ToolRegistry()
    definition = ToolDefinition(name="lookup", description="Look up", parameters={"type": "object"})
    registry.register(definition, lookup)
    agent = ReActAgent(ClaudeProvider(api_key="test", base_url=api.url), ToolExecutor(registry))
    return asyncio.run(
        agent.run(
            LLMInput(
                messages=[Message(role=Role.USER, content="go")],
                model="claude-opus-5-6",
                tools=[definition],
            )
        )
    )


@pytest.mark.parametrize("model", ["claude-opus-5-6", "claude-opus-4-8", "claude-sonnet-4-6", None])
def test_sampling_parameters_are_never_sent(api: Api, model: str | None) -> None:
    api.replies = [reply([{"type": "text", "text": "ok"}])]

    output = ClaudeProvider(api_key="test", base_url=api.url).generate(
        LLMInput(messages=[Message(role=Role.USER, content="hi")], model=model, temperature=0.2)
    )

    assert output.content == "ok"
    assert "temperature" not in api.requests[0]


def test_opus_5_6_is_listed() -> None:
    models = {m.name: m for m in ClaudeProvider(api_key="test").list_models()}

    assert models["claude-opus-5-6"].context_window == 1_000_000
    assert models["claude-opus-5-6"].max_tokens == 128_000


def test_tool_results_go_back_as_one_user_message(api: Api) -> None:
    calls: list[str] = []
    api.replies = [
        reply([tool_use("t1", "a"), tool_use("t2", "bad")], "tool_use"),
        reply([{"type": "text", "text": "done"}]),
    ]

    output = run_agent(api, calls)

    assert output.content == "done"
    assert calls == ["a", "bad"]
    messages = api.requests[1]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": "value:a"},
            {
                "type": "tool_result",
                "tool_use_id": "t2",
                "content": "Error executing lookup: tool failed",
                "is_error": True,
            },
        ],
    }


def test_assistant_blocks_are_replayed_unchanged(api: Api) -> None:
    content = [THINKING, {"type": "text", "text": "Checking."}, tool_use("t1", "a")]
    api.replies = [reply(content, "tool_use"), reply([{"type": "text", "text": "done"}])]

    run_agent(api, [])

    assert api.requests[1]["messages"][1] == {"role": "assistant", "content": content}


def test_assistant_tool_calls_without_original_blocks_are_rebuilt(api: Api) -> None:
    api.replies = [reply([{"type": "text", "text": "ok"}])]

    ClaudeProvider(api_key="test", base_url=api.url).generate(
        LLMInput(
            messages=[
                Message(role=Role.USER, content="go"),
                Message(
                    role=Role.ASSISTANT,
                    content="Checking.",
                    tool_calls=[ToolCall(id="t1", name="lookup", arguments={"key": "a"})],
                ),
                Message(role=Role.TOOL, content="value:a", tool_call_id="t1"),
            ]
        )
    )

    assert api.requests[0]["messages"][1] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "Checking."}, tool_use("t1", "a")],
    }


@pytest.mark.parametrize(
    "stop_reason",
    ["refusal", "max_tokens", "model_context_window_exceeded", "schema_enforcement_failed"],
)
def test_tools_do_not_run_from_an_interrupted_response(api: Api, stop_reason: str) -> None:
    calls: list[str] = []
    api.replies = [reply([tool_use("t1", "a")], stop_reason)]

    output = run_agent(api, calls)

    assert calls == []
    assert output.stop_reason == stop_reason
    assert len(api.requests) == 1
