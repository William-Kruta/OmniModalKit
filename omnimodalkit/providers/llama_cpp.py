"""llama.cpp provider defaults and compatibility behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from omnimodalkit.image.types import ImagePromptRequest
from omnimodalkit.providers.openai_compatible import OpenAICompatibleProvider
from omnimodalkit.text.types import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
)
from omnimodalkit.types import ProviderError


@dataclass(slots=True)
class LlamaCppProvider(OpenAICompatibleProvider):
    """OpenAI-compatible provider configured for llama.cpp's HTTP server."""

    root_url: str = "http://127.0.0.1:8080"
    use_legacy_completion_fallback: bool = True

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: str | None = "not-needed",
        timeout: float = 30.0,
        use_legacy_completion_fallback: bool = True,
    ) -> None:
        root_url = base_url.rstrip("/")
        v1_url = root_url if root_url.endswith("/v1") else f"{root_url}/v1"
        OpenAICompatibleProvider.__init__(
            self,
            base_url=v1_url,
            api_key=api_key,
            timeout=timeout,
        )
        self.root_url = root_url.removesuffix("/v1")
        self.use_legacy_completion_fallback = use_legacy_completion_fallback

    def chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        try:
            return OpenAICompatibleProvider.chat_completion(self, request)
        except ProviderError as exc:
            if (
                not self.use_legacy_completion_fallback
                or self._has_multimodal_content(request)
                or not self._is_missing_endpoint(exc)
            ):
                raise

        payload = {
            "prompt": self._legacy_prompt(request.messages),
        }
        if request.max_tokens is not None:
            payload["n_predict"] = request.max_tokens
        if request.temperature is not None:
            payload["temperature"] = request.temperature

        response = self._post_legacy_json("/completion", payload)
        return self._legacy_completion_response(response)

    def image_prompt(self, request: ImagePromptRequest) -> ChatCompletionResponse:
        """Send image input in a format accepted by llama.cpp's image loader."""

        return self.chat_completion(
            ChatCompletionRequest(
                messages=[
                    ChatMessage(
                        role="user",
                        content=request.to_message_content(
                            convert_to_mime_type="image/png"
                        ),
                    )
                ]
            )
        )

    def _post_legacy_json(
        self, path: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            return OpenAICompatibleProvider._post_json_to_base(
                self,
                self.root_url,
                path,
                payload,
            )
        except ProviderError as exc:
            raise self._provider_error(exc) from exc

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            return OpenAICompatibleProvider._post_json(self, path, payload)
        except ProviderError as exc:
            raise self._provider_error(exc) from exc

    def _provider_error(self, exc: ProviderError) -> ProviderError:
        return ProviderError(
            str(exc).replace(
                "OpenAI-compatible provider",
                "llama.cpp server",
            )
        )

    def _legacy_completion_response(
        self, payload: dict[str, Any]
    ) -> ChatCompletionResponse:
        content = None
        for key in ("content", "response"):
            value = payload.get(key)
            if isinstance(value, str) and value.strip():
                content = value
                break
        if content is None:
            raise ProviderError(f"Unexpected completion payload: {payload}")

        return ChatCompletionResponse(
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                )
            ],
            raw=payload,
        )

    def _legacy_prompt(self, messages: list[ChatMessage]) -> str:
        lines: list[str] = []
        for message in messages:
            label = message.role.title()
            lines.append(f"{label}: {message.content}")
        lines.append("Assistant:")
        return "\n".join(lines)

    def _has_multimodal_content(self, request: ChatCompletionRequest) -> bool:
        return any(not isinstance(message.content, str) for message in request.messages)

    def _is_missing_endpoint(self, exc: ProviderError) -> bool:
        message = str(exc)
        return "status 404" in message or "status 405" in message
