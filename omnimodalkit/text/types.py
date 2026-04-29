"""Canonical text request and response models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


ChatRole = Literal["system", "user", "assistant", "tool"]
ChatContent = str | list[dict[str, Any]]


@dataclass(slots=True)
class ToolCall:
    """An OpenAI-style tool call returned by a model."""

    id: str
    name: str
    arguments: str
    type: str = "function"

    @classmethod
    def from_openai_payload(cls, payload: dict[str, Any]) -> "ToolCall":
        function = payload.get("function") or {}
        return cls(
            id=str(payload["id"]),
            type=str(payload.get("type", "function")),
            name=str(function["name"]),
            arguments=str(function.get("arguments", "")),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "function": {
                "name": self.name,
                "arguments": self.arguments,
            },
        }


@dataclass(slots=True)
class ChatMessage:
    """A single OpenAI-style chat message."""

    role: ChatRole | str
    content: ChatContent | None
    tool_calls: list[ToolCall] | None = None
    tool_call_id: str | None = None

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "ChatMessage":
        content = value.get("content")
        tool_calls_payload = value.get("tool_calls")
        tool_calls = None
        if isinstance(tool_calls_payload, list):
            tool_calls = [
                ToolCall.from_openai_payload(tool_call)
                for tool_call in tool_calls_payload
            ]

        if isinstance(content, list):
            parsed_content: ChatContent | None = content
        elif content is None:
            parsed_content = None
        else:
            parsed_content = str(content)

        return cls(
            role=str(value["role"]),
            content=parsed_content,
            tool_calls=tool_calls,
            tool_call_id=value.get("tool_call_id"),
        )

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role}
        if self.content is not None:
            payload["content"] = self.content
        if self.tool_calls is not None:
            payload["tool_calls"] = [
                tool_call.to_payload() for tool_call in self.tool_calls
            ]
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        return payload


@dataclass(slots=True)
class ChatCompletionRequest:
    """Provider-neutral chat completion request."""

    messages: list[ChatMessage]
    model: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    def to_openai_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "messages": [message.to_payload() for message in self.messages],
        }
        if self.model is not None:
            payload["model"] = self.model
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.stream:
            payload["stream"] = self.stream
        payload.update(self.extra)
        return payload


@dataclass(slots=True)
class CompletionUsage:
    """Token usage returned by a provider when available."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "CompletionUsage | None":
        if not isinstance(payload, dict):
            return None
        return cls(
            prompt_tokens=_optional_int(payload.get("prompt_tokens")),
            completion_tokens=_optional_int(payload.get("completion_tokens")),
            total_tokens=_optional_int(payload.get("total_tokens")),
        )


@dataclass(slots=True)
class ChatCompletionChoice:
    """One generated chat completion choice."""

    index: int
    message: ChatMessage
    finish_reason: str | None = None


@dataclass(slots=True)
class ChatCompletionResponse:
    """Normalized chat completion response."""

    choices: list[ChatCompletionChoice]
    id: str | None = None
    model: str | None = None
    usage: CompletionUsage | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        """Return the first assistant message content."""

        content = self.choices[0].message.content
        if isinstance(content, str):
            return content
        return ""

    @property
    def tool_calls(self) -> list[ToolCall]:
        """Return tool calls from the first choice, if present."""

        return self.choices[0].message.tool_calls or []

    @classmethod
    def from_openai_payload(cls, payload: dict[str, Any]) -> "ChatCompletionResponse":
        choices_payload = payload["choices"]
        if not isinstance(choices_payload, list) or not choices_payload:
            raise ValueError("chat completion response did not include choices")

        choices: list[ChatCompletionChoice] = []
        for fallback_index, choice_payload in enumerate(choices_payload):
            message_payload = choice_payload["message"]
            message = ChatMessage.from_mapping(message_payload)
            choices.append(
                ChatCompletionChoice(
                    index=_optional_int(choice_payload.get("index")) or fallback_index,
                    message=message,
                    finish_reason=choice_payload.get("finish_reason"),
                )
            )

        return cls(
            id=payload.get("id"),
            model=payload.get("model"),
            choices=choices,
            usage=CompletionUsage.from_payload(payload.get("usage")),
            raw=payload,
        )


def messages_from_openai(
    messages: list[ChatMessage | dict[str, Any]],
) -> list[ChatMessage]:
    """Convert OpenAI-style message dictionaries into typed messages."""

    converted: list[ChatMessage] = []
    for message in messages:
        if isinstance(message, ChatMessage):
            converted.append(message)
        else:
            converted.append(ChatMessage.from_mapping(message))
    return converted


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)
