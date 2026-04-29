from __future__ import annotations

import json
from urllib import error, request

import pytest

from omnimodalkit import OmniModalKit
from omnimodalkit.providers import LlamaCppProvider
from omnimodalkit.text import ChatCompletionRequest, ChatMessage
from omnimodalkit.types import ProviderError


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        return None

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def make_http_error(url: str, code: int, payload: str) -> error.HTTPError:
    return error.HTTPError(
        url=url,
        code=code,
        msg="error",
        hdrs=None,
        fp=FakeResponse({"error": payload}),
    )


def test_llama_cpp_provider_uses_openai_compatible_chat_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(req, timeout: float):
        seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return FakeResponse(
            {
                "choices": [
                    {"message": {"role": "assistant", "content": "Hello from chat"}}
                ]
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    provider = LlamaCppProvider(base_url="http://localhost:8080")
    response = provider.chat_completion(
        ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="Be brief"),
                ChatMessage(role="user", content="Say hi"),
            ],
            max_tokens=32,
            temperature=0.7,
        )
    )

    assert response.text == "Hello from chat"
    assert seen == [
        (
            "http://localhost:8080/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": "Say hi"},
                ],
                "max_tokens": 32,
                "temperature": 0.7,
            },
        )
    ]


def test_llama_cpp_provider_falls_back_to_legacy_completion_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(req, timeout: float):
        payload = json.loads(req.data.decode("utf-8"))
        seen.append((req.full_url, payload))
        if req.full_url.endswith("/v1/chat/completions"):
            raise make_http_error(req.full_url, 404, "not found")
        return FakeResponse({"content": "Hello from completion"})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    provider = LlamaCppProvider(base_url="http://localhost:8080")
    response = provider.chat_completion(
        ChatCompletionRequest(
            messages=[
                ChatMessage(role="system", content="Be brief"),
                ChatMessage(role="user", content="Say hi"),
            ],
            max_tokens=16,
            temperature=0.7,
        )
    )

    assert response.text == "Hello from completion"
    assert seen == [
        (
            "http://localhost:8080/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "Be brief"},
                    {"role": "user", "content": "Say hi"},
                ],
                "max_tokens": 16,
                "temperature": 0.7,
            },
        ),
        (
            "http://localhost:8080/completion",
            {
                "prompt": "System: Be brief\nUser: Say hi\nAssistant:",
                "n_predict": 16,
                "temperature": 0.7,
            },
        ),
    ]


def test_llama_cpp_provider_raises_on_connection_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(req, timeout: float):
        raise error.URLError("connection refused")

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    provider = LlamaCppProvider(base_url="http://localhost:8080")

    with pytest.raises(ProviderError, match="Could not reach llama.cpp server"):
        provider.chat_completion(
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="Say hi")]
            )
        )


def test_llama_cpp_provider_raises_on_invalid_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(req, timeout: float):
        return FakeResponse({"choices": []})

    monkeypatch.setattr(request, "urlopen", fake_urlopen)
    provider = LlamaCppProvider(base_url="http://localhost:8080")

    with pytest.raises(ProviderError, match="Unexpected chat completion payload"):
        provider.chat_completion(
            ChatCompletionRequest(
                messages=[ChatMessage(role="user", content="Say hi")]
            )
        )


def test_chat_completions_create_uses_configured_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(req, timeout: float):
        seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return FakeResponse(
            {
                "id": "chatcmpl-local",
                "model": "local-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from facade",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5,
                },
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OmniModalKit(
        provider="llama_cpp",
        base_url="http://localhost:8080",
    )
    response = client.chat.completions.create(
        model="local-model",
        messages=[{"role": "user", "content": "Say hi"}],
        max_tokens=12,
        temperature=0.2,
    )

    assert response.text == "Hello from facade"
    assert response.model == "local-model"
    assert response.usage is not None
    assert response.usage.total_tokens == 5
    assert seen == [
        (
            "http://localhost:8080/v1/chat/completions",
            {
                "messages": [{"role": "user", "content": "Say hi"}],
                "model": "local-model",
                "max_tokens": 12,
                "temperature": 0.2,
            },
        )
    ]


def test_generate_convenience_method_returns_first_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(req, timeout: float):
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Generated text",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OmniModalKit(base_url="http://localhost:8080")
    result = client.generate("Say hi")

    assert result == "Generated text"
