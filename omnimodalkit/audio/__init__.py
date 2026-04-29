"""Audio interfaces for omnimodalkit."""

from .speech_to_text import SpeechToTextError, transcribe_audio
from .text_to_speech import (
    PiperTextToSpeechEngine,
    TextToSpeechEngine,
    TextToSpeechError,
    TextToSpeechRequest,
    TextToSpeechResult,
    synthesize_speech,
)

__all__ = [
    "SpeechToTextError",
    "PiperTextToSpeechEngine",
    "TextToSpeechEngine",
    "TextToSpeechError",
    "TextToSpeechRequest",
    "TextToSpeechResult",
    "synthesize_speech",
    "transcribe_audio",
]
