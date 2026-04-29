"""Speech-to-text helpers backed by Whisper."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal


AudioInput = str | Path
WhisperTask = Literal["transcribe", "translate"]


class SpeechToTextError(RuntimeError):
    """Raised when local speech-to-text transcription cannot run."""


def transcribe_audio(
    audio_file: AudioInput,
    *,
    model: str = "base",
    language: str | None = None,
    task: WhisperTask = "transcribe",
    device: str | None = None,
    download_root: str | None = None,
    **transcribe_options: Any,
) -> str:
    """Transcribe an audio file with Whisper and return the text.

    The ``openai-whisper`` package is imported lazily so audio support remains an
    optional dependency.
    """

    whisper_model = _load_whisper_model(
        model_name=model,
        device=device,
        download_root=download_root,
    )
    result = whisper_model.transcribe(
        str(audio_file),
        language=language,
        task=task,
        **transcribe_options,
    )

    text = result.get("text")
    if not isinstance(text, str):
        raise SpeechToTextError(f"Whisper returned an invalid payload: {result}")
    return text.strip()


@lru_cache(maxsize=4)
def _load_whisper_model(
    *,
    model_name: str,
    device: str | None,
    download_root: str | None,
) -> Any:
    try:
        import whisper
    except ImportError as exc:
        raise SpeechToTextError(
            "Whisper support requires the optional audio dependency. "
            "Install it with `uv sync --extra audio` or "
            "`uv add openai-whisper`."
        ) from exc

    return whisper.load_model(
        model_name,
        device=device,
        download_root=download_root,
    )
