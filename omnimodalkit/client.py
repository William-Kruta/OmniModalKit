"""Public client facade for omnimodalkit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from omnimodalkit.audio.speech_to_text import AudioInput, WhisperTask, transcribe_audio
from omnimodalkit.audio.text_to_speech import (
    AudioOutputPath,
    TextToSpeechEngine,
    TextToSpeechResult,
    synthesize_speech,
)
from omnimodalkit.providers import LlamaCppProvider, OpenAICompatibleProvider
from omnimodalkit.providers.base import TextProvider
from omnimodalkit.image.types import ImageInput, ImagePromptRequest
from omnimodalkit.text.types import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    messages_from_openai,
)


@dataclass(slots=True)
class ChatCompletionsClient:
    """OpenAI-style chat completions namespace."""

    provider: TextProvider

    def create(
        self,
        *,
        messages: list[ChatMessage | dict[str, Any]],
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        stream: bool = False,
        **extra: Any,
    ) -> ChatCompletionResponse:
        request = ChatCompletionRequest(
            messages=messages_from_openai(messages),
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            stream=stream,
            extra=extra,
        )
        return self.provider.chat_completion(request)


@dataclass(slots=True)
class ChatClient:
    """OpenAI-style chat namespace."""

    completions: ChatCompletionsClient


@dataclass(slots=True)
class ImageClient:
    """Image understanding namespace."""

    provider: TextProvider

    def create(
        self,
        *,
        prompt: str,
        image: ImageInput,
        mime_type: str | None = None,
        detail: str | None = None,
    ) -> ChatCompletionResponse:
        request = ImagePromptRequest(
            prompt=prompt,
            image=image,
            mime_type=mime_type,
            detail=detail,
        )
        image_prompt = getattr(self.provider, "image_prompt")
        return image_prompt(request)


@dataclass(slots=True)
class AudioTranscriptionsClient:
    """OpenAI-style audio transcriptions namespace."""

    def create(
        self,
        *,
        file: AudioInput,
        model: str = "base",
        language: str | None = None,
        task: WhisperTask = "transcribe",
        device: str | None = None,
        download_root: str | None = None,
        **transcribe_options: Any,
    ) -> str:
        return transcribe_audio(
            file,
            model=model,
            language=language,
            task=task,
            device=device,
            download_root=download_root,
            **transcribe_options,
        )


@dataclass(slots=True)
class AudioSpeechClient:
    """OpenAI-style audio speech namespace."""

    def create(
        self,
        *,
        text: str,
        engine: TextToSpeechEngine,
        voice: str | None = None,
        model: str | None = None,
        output_format: str = "wav",
        speed: float | None = None,
        output_path: AudioOutputPath | None = None,
        **extra: Any,
    ) -> TextToSpeechResult:
        return synthesize_speech(
            text,
            engine=engine,
            voice=voice,
            model=model,
            output_format=output_format,
            speed=speed,
            output_path=output_path,
            **extra,
        )


@dataclass(slots=True)
class AudioClient:
    """OpenAI-style audio namespace."""

    transcriptions: AudioTranscriptionsClient
    speech: AudioSpeechClient


@dataclass(slots=True)
class VoiceResponse:
    """Text response plus synthesized speech audio."""

    text: str
    speech: TextToSpeechResult


class OmniModalKit:
    """Main omnimodalkit client."""

    def __init__(
        self,
        *,
        provider: str | TextProvider = "llama_cpp",
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.provider = self._build_provider(
            provider=provider,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )
        self.chat = ChatClient(completions=ChatCompletionsClient(self.provider))
        self.image = ImageClient(provider=self.provider)
        self.audio = AudioClient(
            transcriptions=AudioTranscriptionsClient(),
            speech=AudioSpeechClient(),
        )

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        model: str | None = None,
        max_tokens: int = 128,
        temperature: float = 0.7,
    ) -> str:
        messages: list[ChatMessage | dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self.chat.completions.create(
            messages=messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return response.text

    def describe_image(
        self,
        prompt: str,
        image: ImageInput,
        *,
        mime_type: str | None = None,
        detail: str | None = None,
    ) -> str:
        response = self.image.create(
            prompt=prompt,
            image=image,
            mime_type=mime_type,
            detail=detail,
        )
        return response.text

    def transcribe_audio(
        self,
        audio_file: AudioInput,
        *,
        model: str = "base",
        language: str | None = None,
        task: WhisperTask = "transcribe",
        device: str | None = None,
        download_root: str | None = None,
        **transcribe_options: Any,
    ) -> str:
        return self.audio.transcriptions.create(
            file=audio_file,
            model=model,
            language=language,
            task=task,
            device=device,
            download_root=download_root,
            **transcribe_options,
        )

    def synthesize_speech(
        self,
        text: str,
        *,
        engine: TextToSpeechEngine,
        voice: str | None = None,
        model: str | None = None,
        output_format: str = "wav",
        speed: float | None = None,
        output_path: AudioOutputPath | None = None,
        **extra: Any,
    ) -> TextToSpeechResult:
        return self.audio.speech.create(
            text=text,
            engine=engine,
            voice=voice,
            model=model,
            output_format=output_format,
            speed=speed,
            output_path=output_path,
            **extra,
        )

    def get_response_with_voice(
        self,
        prompt: str,
        *,
        engine: TextToSpeechEngine,
        system_prompt: str | None = None,
        chat_model: str | None = None,
        max_tokens: int = 128,
        temperature: float = 0.7,
        voice: str | None = None,
        speech_model: str | None = None,
        output_format: str = "wav",
        speed: float | None = None,
        output_path: AudioOutputPath | None = None,
        **speech_options: Any,
    ) -> VoiceResponse:
        text = self.generate(
            prompt,
            system_prompt=system_prompt,
            model=chat_model,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        speech = self.synthesize_speech(
            text,
            engine=engine,
            voice=voice,
            model=speech_model,
            output_format=output_format,
            speed=speed,
            output_path=output_path,
            **speech_options,
        )
        return VoiceResponse(text=text, speech=speech)

    def _build_provider(
        self,
        *,
        provider: str | TextProvider,
        base_url: str | None,
        api_key: str | None,
        timeout: float,
    ) -> TextProvider:
        if not isinstance(provider, str):
            return provider

        if provider == "llama_cpp":
            kwargs: dict[str, Any] = {"timeout": timeout}
            if base_url is not None:
                kwargs["base_url"] = base_url
            if api_key is not None:
                kwargs["api_key"] = api_key
            return LlamaCppProvider(**kwargs)

        if provider == "openai_compatible":
            if base_url is None:
                raise ValueError("base_url is required for openai_compatible")
            return OpenAICompatibleProvider(
                base_url=base_url,
                api_key=api_key,
                timeout=timeout,
            )

        raise ValueError(f"Unknown provider: {provider}")
