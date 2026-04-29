"""Text-to-speech boilerplate.

This module intentionally does not choose a synthesis dependency yet. It defines
the public request/result shape and an engine hook that future provider-specific
or dependency-backed implementations can satisfy.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import wave
from typing import Any, Protocol


AudioOutputPath = str | Path


class TextToSpeechError(RuntimeError):
    """Raised when text-to-speech synthesis cannot run."""


@dataclass(slots=True)
class TextToSpeechRequest:
    """Provider-neutral text-to-speech request."""

    text: str
    voice: str | None = None
    model: str | None = None
    output_format: str = "wav"
    speed: float | None = None
    extra: dict[str, Any] | None = None


@dataclass(slots=True)
class TextToSpeechResult:
    """Synthesized speech audio."""

    audio: bytes
    output_format: str
    voice: str | None = None
    model: str | None = None

    def write_to(self, output_path: AudioOutputPath) -> Path:
        path = Path(output_path)
        path.write_bytes(self.audio)
        return path


class TextToSpeechEngine(Protocol):
    """Contract for future dependency-backed TTS engines."""

    def synthesize(self, request: TextToSpeechRequest) -> TextToSpeechResult:
        """Synthesize speech from text."""


@dataclass(slots=True)
class PiperTextToSpeechEngine:
    """Piper-backed text-to-speech engine.

    ``model_path`` should point to a downloaded Piper ``.onnx`` voice model.
    Piper will use the adjacent ``.onnx.json`` config file unless ``config_path``
    is supplied.
    """

    model_path: str | Path
    config_path: str | Path | None = None
    use_cuda: bool = False

    def synthesize(self, request: TextToSpeechRequest) -> TextToSpeechResult:
        if request.output_format != "wav":
            raise TextToSpeechError("PiperTextToSpeechEngine currently returns WAV.")

        kwargs = _piper_synthesis_kwargs(request)
        piper_voice = _load_piper_voice(
            model_path=Path(self.model_path),
            config_path=Path(self.config_path) if self.config_path is not None else None,
            use_cuda=self.use_cuda,
        )

        output = BytesIO()
        with wave.open(output, "wb") as wav_file:
            piper_voice.synthesize_wav(request.text, wav_file, **kwargs)

        return TextToSpeechResult(
            audio=output.getvalue(),
            output_format="wav",
            voice=request.voice,
            model=str(self.model_path),
        )


def synthesize_speech(
    text: str,
    *,
    engine: TextToSpeechEngine | None = None,
    voice: str | None = None,
    model: str | None = None,
    output_format: str = "wav",
    speed: float | None = None,
    output_path: AudioOutputPath | None = None,
    **extra: Any,
) -> TextToSpeechResult:
    """Synthesize speech from text using a supplied engine.

    A concrete engine is required until the project chooses a default local or
    remote text-to-speech dependency.
    """

    if not text.strip():
        raise TextToSpeechError("Text-to-speech input text cannot be empty.")

    if engine is None:
        raise TextToSpeechError(
            "No text-to-speech engine is configured yet. Pass an engine that "
            "implements TextToSpeechEngine; a default dependency will be chosen "
            "later."
        )

    request = TextToSpeechRequest(
        text=text,
        voice=voice,
        model=model,
        output_format=output_format,
        speed=speed,
        extra=extra or None,
    )
    result = engine.synthesize(request)

    if output_path is not None:
        result.write_to(output_path)
    return result


def _load_piper_voice(
    *,
    model_path: Path,
    config_path: Path | None,
    use_cuda: bool,
) -> Any:
    if not model_path.exists():
        raise TextToSpeechError(f"Piper model file does not exist: {model_path}")

    try:
        from piper import PiperVoice
    except ImportError as exc:
        raise TextToSpeechError(
            "Piper text-to-speech requires the optional Piper dependency. "
            "Install it with `uv sync --extra tts-piper` or "
            "`uv add piper-tts`."
        ) from exc

    return PiperVoice.load(
        str(model_path),
        config_path=str(config_path) if config_path is not None else None,
        use_cuda=use_cuda,
    )


def _piper_synthesis_kwargs(request: TextToSpeechRequest) -> dict[str, Any]:
    extra = dict(request.extra or {})

    if request.voice is not None:
        try:
            extra.setdefault("speaker_id", int(request.voice))
        except ValueError as exc:
            raise TextToSpeechError(
                "Piper voices use numeric speaker IDs; pass voice as an integer "
                "string or omit it for the default speaker."
            ) from exc

    if request.speed is not None:
        if request.speed <= 0:
            raise TextToSpeechError("Text-to-speech speed must be greater than 0.")
        extra.setdefault("length_scale", 1 / request.speed)

    return extra
