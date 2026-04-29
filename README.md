# OmniModalKit

`omnimodalkit` is a lightweight Python toolkit for using text, image, and audio
capabilities behind a consistent OpenAI-style interface.

The current implementation focuses on OpenAI-compatible local providers,
especially `llama.cpp`, while keeping modality code separate from provider
transport code.

## Install

This project uses `uv`.

```bash
uv sync
```

Optional audio extras:

```bash
uv sync --extra audio
uv sync --extra tts-piper
uv sync --extra audio --extra tts-piper
```

- `audio` installs `openai-whisper` for speech-to-text.
- `tts-piper` installs `piper-tts` for local text-to-speech.

Whisper also needs `ffmpeg` available on `PATH`.

## Basic Text Usage

```python
from omnimodalkit import OmniModalKit

client = OmniModalKit(base_url="http://127.0.0.1:8080")

response = client.chat.completions.create(
    messages=[{"role": "user", "content": "Say hi"}],
    max_tokens=64,
)

print(response.text)
```

Convenience:

```python
text = client.generate("Say hi", max_tokens=64)
```

## Image Prompting

Image prompting uses OpenAI-compatible chat content parts. Local images are
converted to data URLs. For `llama.cpp`, image input is converted to PNG because
some server builds reject WebP data URLs.

```python
response = client.image.create(
    prompt="Briefly describe this image.",
    image="dog.webp",
    mime_type="image/webp",
)

print(response.text)
```

You can also convert an image path yourself:

```python
from omnimodalkit.image import image_path_to_data_url

data_url = image_path_to_data_url(
    "dog.webp",
    convert_to_mime_type="image/png",
)
```

## Speech-To-Text

Speech-to-text uses Whisper as an optional dependency.

```python
text = client.audio.transcriptions.create(
    file="audio.m4a",
    model="base",
    language="en",
)
```

Convenience:

```python
text = client.transcribe_audio("audio.m4a", model="base", language="en")
```

The default Whisper model is `base`, which is a practical balance between
resource use and accuracy. Users can choose `tiny`, `base`, `small`, `medium`,
or `large`.

## Text-To-Speech

Text-to-speech is engine-based. Piper is currently supported as an optional
local engine.

```python
from omnimodalkit.audio import PiperTextToSpeechEngine

engine = PiperTextToSpeechEngine(
    model_path="en_US-amy-medium.onnx",
)

speech = client.audio.speech.create(
    text="Hello from OmniModalKit.",
    engine=engine,
)

audio_bytes = speech.audio
```

To save the audio:

```python
speech.write_to("speech.wav")
```

Or pass `output_path`:

```python
speech = client.synthesize_speech(
    "Hello from OmniModalKit.",
    engine=engine,
    output_path="speech.wav",
)
```

## LLM Response With Voice

`get_response_with_voice` queries the LLM first, then sends the text response to
the configured text-to-speech engine.

```python
response = client.get_response_with_voice(
    "Say one short sentence about multimodal tools.",
    engine=engine,
    output_path="response.wav",
)

print(response.text)
audio_bytes = response.speech.audio
```

## Tools

Tools are explicit. OmniModalKit does not scan or execute files automatically.
The host application registers approved functions and passes their schemas to
the model.

```python
from omnimodalkit import ToolRegistry

tools = ToolRegistry()

tools.register_from_path(
    path="tools/web.py",
    function_name="search",
    name="web_search",
    description="Search the web.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string"},
        },
        "required": ["query"],
    },
)

response = client.chat.completions.create(
    messages=[{"role": "user", "content": "Search for Python news"}],
    tools=tools.schemas(),
    tool_choice="auto",
)

for call in response.tool_calls:
    result = tools.run(call)
    tool_message = tools.tool_result_message(call, result)
```

Append `tool_message` to the conversation and send another chat request to let
the model produce the final answer.

## Architecture

Current layout:

```text
omnimodalkit/
  client.py                  # public facade
  types.py                   # shared errors
  tools.py                   # explicit tool registry
  text/types.py              # chat, response, tool-call models
  image/types.py             # image prompt/data URL helpers
  audio/speech_to_text.py    # Whisper-backed transcription helper
  audio/text_to_speech.py    # TTS request/result types and Piper engine
  providers/base.py          # provider protocols
  providers/openai_compatible.py
  providers/llama_cpp.py
```

Provider-specific code belongs under `omnimodalkit/providers/`. Modality
packages should contain request/response shaping and modality helpers, not
provider-specific adapters.

## Tests

```bash
uv run pytest -q
```
