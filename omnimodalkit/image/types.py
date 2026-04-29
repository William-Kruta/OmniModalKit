"""Image request helpers for OpenAI-compatible vision inputs."""

from __future__ import annotations

import base64
import mimetypes
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image


ImageInput = str | bytes | Path


@dataclass(slots=True)
class ImagePromptRequest:
    """Prompt plus image input for a vision-capable provider."""

    prompt: str
    image: ImageInput
    mime_type: str | None = None
    detail: str | None = None

    def to_message_content(
        self,
        *,
        convert_to_mime_type: str | None = None,
    ) -> list[dict[str, Any]]:
        image_url: dict[str, Any] = {
            "url": image_to_url(
                self.image,
                self.mime_type,
                convert_to_mime_type=convert_to_mime_type,
            )
        }
        if self.detail is not None:
            image_url["detail"] = self.detail
        return [
            {"type": "text", "text": self.prompt},
            {"type": "image_url", "image_url": image_url},
        ]


def image_to_url(
    image: ImageInput,
    mime_type: str | None = None,
    *,
    convert_to_mime_type: str | None = None,
) -> str:
    """Return a URL or data URL suitable for OpenAI-compatible image content."""

    if isinstance(image, bytes):
        if convert_to_mime_type is not None:
            return _converted_data_url(image, convert_to_mime_type)
        return _data_url(image, mime_type or "image/png")

    if isinstance(image, Path):
        return _path_to_data_url(image, mime_type, convert_to_mime_type)

    if image.startswith(("http://", "https://", "data:")):
        return image

    path = Path(image)
    if path.exists():
        return _path_to_data_url(path, mime_type, convert_to_mime_type)

    return image


def image_path_to_data_url(
    image_path: str | Path,
    mime_type: str | None = None,
    *,
    convert_to_mime_type: str | None = None,
) -> str:
    """Convert a local image path to an OpenAI-compatible base64 data URL."""

    return _path_to_data_url(Path(image_path), mime_type, convert_to_mime_type)


def _path_to_data_url(
    path: Path,
    mime_type: str | None,
    convert_to_mime_type: str | None,
) -> str:
    if convert_to_mime_type is not None:
        return _converted_data_url(path.read_bytes(), convert_to_mime_type)

    detected_mime_type = mime_type or mimetypes.guess_type(path.name)[0] or "image/png"
    return _data_url(path.read_bytes(), detected_mime_type)


def _converted_data_url(data: bytes, mime_type: str) -> str:
    image_format = mime_type.rsplit("/", maxsplit=1)[-1].upper()
    if image_format == "JPG":
        image_format = "JPEG"

    with Image.open(BytesIO(data)) as image:
        output = BytesIO()
        image.save(output, format=image_format)
    return _data_url(output.getvalue(), mime_type)


def _data_url(data: bytes, mime_type: str) -> str:
    encoded = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"
