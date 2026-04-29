from __future__ import annotations

import json
from urllib import request

import pytest

from omnimodalkit import OmniModalKit, ToolRegistry
from omnimodalkit.text import ChatMessage, ToolCall
from omnimodalkit.tools import ToolError


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_tool_registry_builds_openai_compatible_schema_and_runs_call() -> None:
    registry = ToolRegistry()
    registry.register(
        name="add",
        description="Add two integers.",
        parameters={
            "type": "object",
            "properties": {
                "a": {"type": "integer"},
                "b": {"type": "integer"},
            },
            "required": ["a", "b"],
        },
        function=lambda a, b: a + b,
    )

    assert registry.schemas() == [
        {
            "type": "function",
            "function": {
                "name": "add",
                "description": "Add two integers.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer"},
                        "b": {"type": "integer"},
                    },
                    "required": ["a", "b"],
                },
            },
        }
    ]

    tool_call = ToolCall(id="call_1", name="add", arguments='{"a": 2, "b": 3}')
    assert registry.run(tool_call) == 5
    assert registry.tool_result_message(tool_call, {"value": 5}) == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": '{"value": 5}',
    }


def test_tool_registry_loads_function_from_python_file(tmp_path) -> None:
    tool_file = tmp_path / "web.py"
    tool_file.write_text(
        "def search(query: str) -> str:\n"
        "    return f'result for {query}'\n",
        encoding="utf-8",
    )
    registry = ToolRegistry()
    registry.register_from_path(
        path=tool_file,
        function_name="search",
        name="web_search",
        description="Search the web.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )

    result = registry.run(
        ToolCall(id="call_1", name="web_search", arguments='{"query": "python"}')
    )

    assert result == "result for python"


def test_tool_registry_rejects_unknown_tool() -> None:
    registry = ToolRegistry()

    with pytest.raises(ToolError, match="Unknown tool"):
        registry.run(ToolCall(id="call_1", name="missing", arguments="{}"))


def test_chat_message_round_trips_tool_calls() -> None:
    message = ChatMessage.from_mapping(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "web_search",
                        "arguments": '{"query": "python"}',
                    },
                }
            ],
        }
    )

    assert message.tool_calls == [
        ToolCall(
            id="call_1",
            type="function",
            name="web_search",
            arguments='{"query": "python"}',
        )
    ]
    assert message.to_payload() == {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "web_search",
                    "arguments": '{"query": "python"}',
                },
            }
        ],
    }


def test_chat_completion_passes_tools_and_normalizes_tool_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = []

    def fake_urlopen(req, timeout: float):
        seen.append(json.loads(req.data.decode("utf-8")))
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "web_search",
                                        "arguments": '{"query": "python"}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        )

    registry = ToolRegistry()
    registry.register(
        name="web_search",
        description="Search the web.",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        function=lambda query: f"result for {query}",
    )
    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OmniModalKit(base_url="http://localhost:8080")
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": "Search for Python"}],
        tools=registry.schemas(),
        tool_choice="auto",
    )

    assert seen == [
        {
            "messages": [{"role": "user", "content": "Search for Python"}],
            "tools": registry.schemas(),
            "tool_choice": "auto",
        }
    ]
    assert response.tool_calls == [
        ToolCall(
            id="call_1",
            type="function",
            name="web_search",
            arguments='{"query": "python"}',
        )
    ]
