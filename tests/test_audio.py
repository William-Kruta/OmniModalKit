from __future__ import annotations

import builtins
import json
import sys
from types import SimpleNamespace
from urllib import request

import pytest

from omnimodalkit import OmniModalKit
from omnimodalkit.audio import (
    PiperTextToSpeechEngine,
    SpeechToTextError,
    TextToSpeechError,
    TextToSpeechRequest,
    TextToSpeechResult,
    synthesize_speech,
    transcribe_audio,
)
from omnimodalkit.audio import speech_to_text


class FakeWhisperModel:
    def __init__(self) -> None:
        self.calls = []

    def transcribe(self, audio_file, **options):
        self.calls.append((audio_file, options))
        return {"text": "  hello from audio  "}


def test_transcribe_audio_uses_selected_whisper_model(monkeypatch) -> None:
    fake_model = FakeWhisperModel()
    loaded = []

    def load_model(*args, **kwargs):
        loaded.append((args, kwargs))
        return fake_model

    fake_whisper = SimpleNamespace(load_model=load_model)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    speech_to_text._load_whisper_model.cache_clear()

    result = transcribe_audio(
        "sample.wav",
        model="small",
        language="en",
        device="cpu",
        temperature=0,
    )

    assert result == "hello from audio"
    assert loaded == [
        (
            ("small",),
            {"device": "cpu", "download_root": None},
        )
    ]
    assert fake_model.calls == [
        (
            "sample.wav",
            {
                "language": "en",
                "task": "transcribe",
                "temperature": 0,
            },
        )
    ]


def test_transcribe_audio_requires_optional_whisper_dependency(monkeypatch) -> None:
    monkeypatch.delitem(sys.modules, "whisper", raising=False)

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "whisper":
            raise ImportError("No module named whisper")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    speech_to_text._load_whisper_model.cache_clear()

    with pytest.raises(SpeechToTextError, match="uv sync --extra audio"):
        transcribe_audio("sample.wav")


def test_transcribe_audio_rejects_invalid_whisper_payload(monkeypatch) -> None:
    fake_model = SimpleNamespace(transcribe=lambda *args, **kwargs: {"segments": []})
    fake_whisper = SimpleNamespace(load_model=lambda *args, **kwargs: fake_model)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    speech_to_text._load_whisper_model.cache_clear()

    with pytest.raises(SpeechToTextError, match="invalid payload"):
        transcribe_audio("sample.wav")


def test_client_audio_transcriptions_create_uses_speech_to_text_helper(
    monkeypatch,
) -> None:
    fake_model = FakeWhisperModel()
    fake_whisper = SimpleNamespace(load_model=lambda *args, **kwargs: fake_model)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    speech_to_text._load_whisper_model.cache_clear()

    client = OmniModalKit()
    result = client.audio.transcriptions.create(
        file="sample.wav",
        model="base",
        language="en",
        device="cpu",
        temperature=0,
    )

    assert result == "hello from audio"
    assert fake_model.calls == [
        (
            "sample.wav",
            {
                "language": "en",
                "task": "transcribe",
                "temperature": 0,
            },
        )
    ]


def test_client_transcribe_audio_convenience_method(monkeypatch) -> None:
    fake_model = FakeWhisperModel()
    fake_whisper = SimpleNamespace(load_model=lambda *args, **kwargs: fake_model)
    monkeypatch.setitem(sys.modules, "whisper", fake_whisper)
    speech_to_text._load_whisper_model.cache_clear()

    client = OmniModalKit()
    result = client.transcribe_audio("sample.wav", language="en")

    assert result == "hello from audio"


class FakeTextToSpeechEngine:
    def __init__(self) -> None:
        self.requests = []

    def synthesize(self, request: TextToSpeechRequest) -> TextToSpeechResult:
        self.requests.append(request)
        return TextToSpeechResult(
            audio=b"audio-bytes",
            output_format=request.output_format,
            voice=request.voice,
            model=request.model,
        )


def test_synthesize_speech_uses_supplied_engine(tmp_path) -> None:
    engine = FakeTextToSpeechEngine()
    output_path = tmp_path / "speech.wav"

    result = synthesize_speech(
        "Hello there",
        engine=engine,
        voice="default",
        model="demo-model",
        output_format="wav",
        speed=1.1,
        output_path=output_path,
        style="clear",
    )

    assert result.audio == b"audio-bytes"
    assert output_path.read_bytes() == b"audio-bytes"
    assert engine.requests == [
        TextToSpeechRequest(
            text="Hello there",
            voice="default",
            model="demo-model",
            output_format="wav",
            speed=1.1,
            extra={"style": "clear"},
        )
    ]


def test_client_audio_speech_create_uses_text_to_speech_engine(tmp_path) -> None:
    engine = FakeTextToSpeechEngine()
    output_path = tmp_path / "client-speech.wav"

    client = OmniModalKit()
    result = client.audio.speech.create(
        text="Hello from the client",
        engine=engine,
        voice="default",
        model="demo-model",
        output_path=output_path,
    )

    assert result.audio == b"audio-bytes"
    assert output_path.read_bytes() == b"audio-bytes"
    assert engine.requests == [
        TextToSpeechRequest(
            text="Hello from the client",
            voice="default",
            model="demo-model",
            output_format="wav",
            speed=None,
            extra=None,
        )
    ]


def test_client_synthesize_speech_convenience_method(tmp_path) -> None:
    engine = FakeTextToSpeechEngine()
    output_path = tmp_path / "convenience-speech.wav"

    client = OmniModalKit()
    result = client.synthesize_speech(
        "Hello from convenience",
        engine=engine,
        output_path=output_path,
        speed=1.2,
    )

    assert result.audio == b"audio-bytes"
    assert output_path.read_bytes() == b"audio-bytes"
    assert engine.requests == [
        TextToSpeechRequest(
            text="Hello from convenience",
            voice=None,
            model=None,
            output_format="wav",
            speed=1.2,
            extra=None,
        )
    ]


def test_client_get_response_with_voice_generates_text_then_speech(
    monkeypatch,
    tmp_path,
) -> None:
    class FakeResponse:
        def read(self) -> bytes:
            return json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Generated answer",
                            }
                        }
                    ]
                }
            ).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            return None

    monkeypatch.setattr(request, "urlopen", lambda req, timeout: FakeResponse())
    engine = FakeTextToSpeechEngine()
    output_path = tmp_path / "voice-response.wav"

    client = OmniModalKit(base_url="http://localhost:8080")
    response = client.get_response_with_voice(
        "Say hi",
        engine=engine,
        system_prompt="Be brief",
        chat_model="local-model",
        max_tokens=32,
        temperature=0.2,
        output_path=output_path,
    )

    assert response.text == "Generated answer"
    assert response.speech.audio == b"audio-bytes"
    assert output_path.read_bytes() == b"audio-bytes"
    assert engine.requests == [
        TextToSpeechRequest(
            text="Generated answer",
            voice=None,
            model=None,
            output_format="wav",
            speed=None,
            extra=None,
        )
    ]


def test_synthesize_speech_requires_engine() -> None:
    with pytest.raises(TextToSpeechError, match="No text-to-speech engine"):
        synthesize_speech("Hello there")


def test_synthesize_speech_rejects_empty_text() -> None:
    with pytest.raises(TextToSpeechError, match="cannot be empty"):
        synthesize_speech("   ", engine=FakeTextToSpeechEngine())


class FakePiperVoice:
    def __init__(self) -> None:
        self.calls = []

    def synthesize_wav(self, text, wav_file, **kwargs) -> None:
        self.calls.append((text, kwargs))
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00\x01\x00")


def test_piper_text_to_speech_engine_synthesizes_wav(monkeypatch, tmp_path) -> None:
    model_path = tmp_path / "voice.onnx"
    model_path.write_bytes(b"fake-model")
    fake_voice = FakePiperVoice()
    loaded = []

    def load(model_path_arg, **kwargs):
        loaded.append((model_path_arg, kwargs))
        return fake_voice

    fake_piper = SimpleNamespace(PiperVoice=SimpleNamespace(load=load))
    monkeypatch.setitem(sys.modules, "piper", fake_piper)

    engine = PiperTextToSpeechEngine(model_path=model_path, use_cuda=True)
    result = synthesize_speech(
        "Hello there",
        engine=engine,
        voice="2",
        speed=2.0,
        noise_scale=0.5,
    )

    assert result.output_format == "wav"
    assert result.model == str(model_path)
    assert result.audio.startswith(b"RIFF")
    assert loaded == [
        (
            str(model_path),
            {"config_path": None, "use_cuda": True},
        )
    ]
    assert fake_voice.calls == [
        (
            "Hello there",
            {
                "noise_scale": 0.5,
                "speaker_id": 2,
                "length_scale": 0.5,
            },
        )
    ]


def test_piper_text_to_speech_engine_requires_optional_dependency(
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "voice.onnx"
    model_path.write_bytes(b"fake-model")
    monkeypatch.delitem(sys.modules, "piper", raising=False)

    original_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "piper":
            raise ImportError("No module named piper")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    engine = PiperTextToSpeechEngine(model_path=model_path)
    with pytest.raises(TextToSpeechError, match="uv sync --extra tts-piper"):
        synthesize_speech("Hello there", engine=engine)


def test_piper_text_to_speech_engine_requires_existing_model_path(tmp_path) -> None:
    engine = PiperTextToSpeechEngine(model_path=tmp_path / "missing.onnx")

    with pytest.raises(TextToSpeechError, match="does not exist"):
        synthesize_speech("Hello there", engine=engine)


def test_piper_text_to_speech_engine_rejects_non_wav_output(tmp_path) -> None:
    model_path = tmp_path / "voice.onnx"
    model_path.write_bytes(b"fake-model")
    engine = PiperTextToSpeechEngine(model_path=model_path)

    with pytest.raises(TextToSpeechError, match="returns WAV"):
        synthesize_speech("Hello there", engine=engine, output_format="mp3")


def test_piper_text_to_speech_engine_rejects_non_numeric_voice(
    monkeypatch,
    tmp_path,
) -> None:
    model_path = tmp_path / "voice.onnx"
    model_path.write_bytes(b"fake-model")
    fake_piper = SimpleNamespace(
        PiperVoice=SimpleNamespace(load=lambda *args, **kwargs: FakePiperVoice())
    )
    monkeypatch.setitem(sys.modules, "piper", fake_piper)
    engine = PiperTextToSpeechEngine(model_path=model_path)

    with pytest.raises(TextToSpeechError, match="numeric speaker IDs"):
        synthesize_speech("Hello there", engine=engine, voice="speaker-a")
