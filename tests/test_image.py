from __future__ import annotations

from io import BytesIO
import json
from urllib import request

import pytest
from PIL import Image

from omnimodalkit import OmniModalKit
from omnimodalkit.image import ImagePromptRequest, image_path_to_data_url, image_to_url


class FakeResponse:
    def __init__(self, payload: dict[str, object]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def close(self) -> None:
        return None

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def tiny_webp_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (1, 1), (120, 80, 40)).save(output, format="WEBP")
    return output.getvalue()


def write_tiny_webp(path) -> None:
    Image.new("RGB", (1, 1), (120, 80, 40)).save(path, format="WEBP")


def test_image_to_url_converts_bytes_to_data_url() -> None:
    assert image_to_url(b"image-bytes", "image/jpeg") == (
        "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM="
    )


def test_image_prompt_request_builds_openai_compatible_content_parts() -> None:
    request_payload = ImagePromptRequest(
        prompt="Describe this image",
        image=b"image-bytes",
        mime_type="image/jpeg",
        detail="low",
    )

    assert request_payload.to_message_content() == [
        {"type": "text", "text": "Describe this image"},
        {
            "type": "image_url",
            "image_url": {
                "url": "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM=",
                "detail": "low",
            },
        },
    ]


def test_image_to_url_can_convert_webp_bytes_to_png_data_url() -> None:
    assert image_to_url(
        tiny_webp_bytes(),
        "image/webp",
        convert_to_mime_type="image/png",
    ).startswith("data:image/png;base64,")


def test_image_path_to_data_url_uses_detected_mime_type(tmp_path) -> None:
    image_path = tmp_path / "tiny.webp"
    write_tiny_webp(image_path)

    result = image_path_to_data_url(image_path)

    assert result.startswith("data:image/webp;base64,")


def test_image_path_to_data_url_can_convert_to_png(tmp_path) -> None:
    image_path = tmp_path / "tiny.webp"
    write_tiny_webp(image_path)

    result = image_path_to_data_url(image_path, convert_to_mime_type="image/png")

    assert result.startswith("data:image/png;base64,")


def test_image_create_posts_openai_compatible_vision_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[str, dict[str, object]]] = []

    def fake_urlopen(req, timeout: float):
        seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The image shows a dog.",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OmniModalKit(base_url="http://localhost:8080")
    response = client.image.create(
        prompt="What is in this image?",
        image=tiny_webp_bytes(),
        mime_type="image/webp",
    )

    assert response.text == "The image shows a dog."
    assert len(seen) == 1
    url, payload = seen[0]
    assert url == "http://localhost:8080/v1/chat/completions"
    assert payload["messages"][0]["content"][0] == {
        "type": "text",
        "text": "What is in this image?",
    }
    assert payload["messages"][0]["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


def test_describe_image_returns_first_response_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(req, timeout: float):
        return FakeResponse(
            {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "A dog is looking at the camera.",
                        }
                    }
                ]
            }
        )

    monkeypatch.setattr(request, "urlopen", fake_urlopen)

    client = OmniModalKit(base_url="http://localhost:8080")
    result = client.describe_image("Describe this image", tiny_webp_bytes())

    assert result == "A dog is looking at the camera."
