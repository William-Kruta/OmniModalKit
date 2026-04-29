Python project using `uv`.

## Project Intent

`omnimodalkit` is a lightweight Python toolkit that gives applications access to
text, image, audio, and tool-calling capabilities through a consistent
OpenAI-style interface.

The immediate implementation target is OpenAI-compatible provider behavior,
especially local `llama.cpp` servers. The project should remain small, typed,
and dependency-conscious.

## Current Repository State

The repository now has a working first API surface.

Top-level files:

- `pyproject.toml`: package metadata, Python `>=3.12`, optional extras.
- `README.md`: user-facing usage examples.
- `AGENTS.md`: project outline and contributor guidance.
- `test.py`: manual local integration script using Whisper, Piper, and llama.cpp.
- `tests/`: pytest suite.

Current package layout:

- `omnimodalkit/client.py`: public `OmniModalKit` facade.
- `omnimodalkit/types.py`: shared project errors.
- `omnimodalkit/tools.py`: explicit tool registry and Python file loader.
- `omnimodalkit/text/`: chat request/response/tool-call types.
- `omnimodalkit/image/`: image prompt and data URL helpers.
- `omnimodalkit/audio/`: speech-to-text and text-to-speech helpers.
- `omnimodalkit/providers/`: concrete provider adapters and provider protocols.

Provider-specific files belong only under `omnimodalkit/providers/`.

## Implemented Capabilities

### Text

- `client.chat.completions.create(...)`
- `client.generate(...)`
- OpenAI-compatible `/v1/chat/completions` transport.
- Normalized `ChatCompletionResponse`.
- Tool-call preservation through `response.tool_calls`.

### Image

- `client.image.create(prompt=..., image=...)`
- `client.describe_image(...)`
- OpenAI-compatible multimodal chat content parts.
- Local file/bytes to base64 data URL conversion.
- `llama.cpp` image prompts are converted to PNG data URLs for compatibility.

### Audio

- `client.audio.transcriptions.create(...)`
- `client.transcribe_audio(...)`
- Optional Whisper speech-to-text through `openai-whisper`.
- `client.audio.speech.create(...)`
- `client.synthesize_speech(...)`
- Optional Piper text-to-speech through `piper-tts`.
- `client.get_response_with_voice(...)` queries the LLM, then sends the response
  to text-to-speech.

### Tools

- `ToolRegistry`
- `register(...)` for direct callables.
- `register_from_path(...)` for explicit `tools/file.py::function_name` loading.
- OpenAI-compatible tool schemas.
- Tool execution is explicit. The package must not scan, auto-load, or execute
  arbitrary files without user registration.

## Dependency Policy

Keep base dependencies light.

Current base dependencies:

- `pillow`: used for image format conversion, especially WebP to PNG for
  llama.cpp compatibility.

Optional extras:

- `audio`: installs `openai-whisper`.
- `tts-piper`: installs `piper-tts`.

Do not move optional audio/TTS dependencies into core dependencies unless there
is a strong reason.

## Architecture Guidelines

### Public API Layer

`omnimodalkit/client.py` exposes the stable user-facing facade:

- `chat.completions.create`
- `image.create`
- `audio.transcriptions.create`
- `audio.speech.create`
- convenience methods such as `generate`, `describe_image`,
  `transcribe_audio`, `synthesize_speech`, and `get_response_with_voice`

Keep this layer thin. It should assemble typed requests and delegate.

### Modality Layers

The `text`, `image`, and `audio` packages should hold modality-specific request
and response logic:

- `text/`: chat messages, responses, tool-call models.
- `image/`: prompt/image shaping and data URL helpers.
- `audio/`: speech-to-text and text-to-speech request/result helpers.

Do not put provider-specific files such as `llama_cpp.py`, `piper.py`, or
`openai.py` inside modality packages.

### Provider Layer

The `providers/` package contains adapters for concrete backends:

- `openai_compatible.py`: reusable OpenAI-compatible HTTP transport.
- `llama_cpp.py`: llama.cpp defaults and compatibility behavior.
- `base.py`: provider protocols.

Future provider-specific adapters should go here.

### Tool Layer

Tools are application-controlled. OmniModalKit can provide schemas, load
explicitly registered Python functions, and execute registered callables, but the
host application owns the security model and decides what to expose.

Avoid auto-discovery of tools.

## OpenAI Compatibility Guidance

Compatibility should be pragmatic, not perfect parity.

Targets:

- familiar client method naming
- familiar request payload shapes
- chat/message interactions
- image prompt content parts
- tool/function call pass-through and normalization
- predictable error objects

Non-goals for the current stage:

- complete OpenAI endpoint coverage
- complete streaming support
- automatic tool execution loops
- heavy default dependencies

## Testing

Use pytest.

Run:

```bash
uv run pytest -q
```

Tests should avoid requiring real Whisper/Piper/llama.cpp services unless they
are clearly manual integration tests. Unit tests should mock optional dependency
modules and HTTP calls.

## Working Principle

Keep the first version small, typed, explicit, and boring.

Prefer OpenAI-compatible shapes when they keep provider adapters simple. Keep
transport and schema separate. Normalize responses near provider boundaries.
Make optional dependencies opt-in.
