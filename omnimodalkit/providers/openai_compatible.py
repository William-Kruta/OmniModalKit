"""Reusable provider for OpenAI-compatible HTTP APIs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any
from urllib import error, request as urlrequest

from omnimodalkit.image.types import ImagePromptRequest
from omnimodalkit.text.types import ChatCompletionRequest, ChatCompletionResponse
from omnimodalkit.text.types import ChatMessage
from omnimodalkit.types import ProviderError


@dataclass(slots=True)
class OpenAICompatibleProvider:
    """HTTP adapter for providers that expose OpenAI-compatible endpoints."""

    base_url: str
    api_key: str | None = None
    timeout: float = 30.0

    def chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        payload = self._post_json("/chat/completions", request.to_openai_payload())
        try:
            return ChatCompletionResponse.from_openai_payload(payload)
        except (KeyError, TypeError, ValueError) as exc:
            raise ProviderError(
                f"Unexpected chat completion payload: {payload}"
            ) from exc

    def image_prompt(self, request: ImagePromptRequest) -> ChatCompletionResponse:
        """Send a prompt plus image as an OpenAI-compatible vision chat request."""

        return self.chat_completion(
            ChatCompletionRequest(
                messages=[
                    ChatMessage(role="user", content=request.to_message_content())
                ]
            )
        )

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post_json_to_base(self.base_url, path, payload)

    def _post_json_to_base(
        self,
        base_url: str,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urlrequest.Request(
            f"{base_url.rstrip('/')}{path}",
            data=body,
            headers=self._headers(),
            method="POST",
        )

        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as response:
                raw_body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            response_text = exc.read().decode("utf-8", errors="replace")
            raise ProviderError(
                f"OpenAI-compatible request failed with status "
                f"{exc.code}: {response_text}"
            ) from exc
        except error.URLError as exc:
            raise ProviderError(
                f"Could not reach OpenAI-compatible provider at "
                f"{base_url}: {exc.reason}"
            ) from exc

        try:
            decoded = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                f"Provider returned invalid JSON from {path}: {raw_body}"
            ) from exc
        if not isinstance(decoded, dict):
            raise ProviderError(f"Provider returned non-object JSON from {path}")
        return decoded

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers
