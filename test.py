from omnimodalkit import OmniModalKit
from omnimodalkit.audio import PiperTextToSpeechEngine

PIPER_MODEL = "/home/william/AI_APPS/PIPER_MODELS/en_US-amy-medium.onnx"

client = OmniModalKit(base_url="http://127.0.0.1:8080")
tts_engine = PiperTextToSpeechEngine(model_path=PIPER_MODEL)

# text = client.transcribe_audio("test.m4a", model="base", language="en")
# speech = client.audio.speech.create(
#     text=text,
#     engine=tts_engine,
#     output_path="test-speech.wav",
# )
voice_response = client.get_response_with_voice(
    "Say one short sentence about airplanes.",
    engine=tts_engine,
    system_prompt="Be concise.",
    max_tokens=64,
    temperature=0.2,
    output_path="test-llm-response.wav",
)
# response = client.image.create(
#     prompt="Briefly describe this image.",
#     image="dog.webp",
#     mime_type="image/png",
# )

# print(text)
# print(f"Wrote {len(speech.audio)} bytes to test-speech.wav")
# print(voice_response.text)
# print(f"Wrote {len(voice_response.speech.audio)} bytes to test-llm-response.wav")
