"""Provider contracts used by the public client."""

from __future__ import annotations

from typing import Protocol

from omnimodalkit.image.types import ImagePromptRequest
from omnimodalkit.text.types import ChatCompletionRequest, ChatCompletionResponse


class TextProvider(Protocol):
    """Provider contract for text generation."""

    def chat_completion(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        """Create a chat completion."""


class ImagePromptProvider(TextProvider, Protocol):
    """Provider contract for prompt-plus-image understanding."""

    def image_prompt(self, request: ImagePromptRequest) -> ChatCompletionResponse:
        """Create a response to a prompt and image."""
