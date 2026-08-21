"""Core helpers for verifying the DeepSeek vision API.

Reference docs:
- Vision: https://api-docs.deepseek.com/zh-cn/guides/vision
- Files:  https://api-docs.deepseek.com/zh-cn/guides/files_api/
"""

from __future__ import annotations

import base64
import logging
import mimetypes
import os
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-v4-flash-vision-exp"
SUPPORTED_MIME_TYPES = {
    "image/jpeg",
    "image/png",
    "image/gif",
    "image/webp",
}
# 32 MiB single-image limit for inline base64 / external URLs.
MAX_INLINE_IMAGE_BYTES = 32 * 1024 * 1024
# 64 MiB single-file limit when referenced via Files API file_id.
MAX_FILE_API_IMAGE_BYTES = 64 * 1024 * 1024

VisionMode = Literal["base64", "file", "url"]
DetailLevel = Literal["low", "high", "original", "auto"]


class VisionError(RuntimeError):
    """Raised when input validation fails before calling the API."""


ImageInput = str | Path


def _as_path(image: ImageInput) -> Path:
    return image if isinstance(image, Path) else Path(image)


def detect_media_type(image_path: ImageInput) -> str:
    """Detect an image's MIME type from its actual content.

    The DeepSeek API judges format by file content, not filename, but we still
    need a correct MIME type for the ``data:`` URL we send inline. This peeks at
    well-known magic bytes and falls back to the extension guess.
    """
    path = _as_path(image_path)
    with path.open("rb") as f:
        head = f.read(16)

    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    # RIFF....WEBP
    if head.startswith(b"RIFF") and len(head) >= 12 and head[8:12] == b"WEBP":
        return "image/webp"

    guessed, _ = mimetypes.guess_type(path.name)
    if guessed in SUPPORTED_MIME_TYPES:
        return guessed
    raise VisionError(
        f"Unsupported image type for {path.name!r}. "
        "Supported formats: JPEG, PNG, GIF, WebP."
    )


def encode_image_data_url(image_path: ImageInput) -> str:
    """Base64-encode an image and return a ``data:`` URL."""
    path = _as_path(image_path)
    media_type = detect_media_type(path)
    size = path.stat().st_size
    if size > MAX_INLINE_IMAGE_BYTES:
        raise VisionError(
            f"{path} is {size} bytes, exceeding the {MAX_INLINE_IMAGE_BYTES} "
            "byte inline limit. Use --mode file to upload via the Files API."
        )
    with path.open("rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{media_type};base64,{b64}"


def build_content_blocks(
    *,
    prompt: str,
    image_path: ImageInput,
    mode: VisionMode = "base64",
    detail: DetailLevel = "auto",
) -> list[dict[str, Any]]:
    """Build a multimodal ``content`` array for a chat completion request.

    ``mode``:
        - ``base64``: embed an inline ``image_url`` data URL.
        - ``url``:    image_path is treated as an http(s) URL string. Pass a
                      ``str`` (not ``pathlib.Path``) because Path collapses the
                      double slash in ``https://...``.
        - ``file``:   emit a placeholder ``{"type": "file", "file_id": None}``;
                      the caller fills in ``file_id`` after uploading (or use
                      :func:`run_vision` which does this for you).
    """
    if mode == "url":
        url = str(image_path)
        # Path() collapses double slashes, so accept URLs passed as strings only.
        if not url.startswith(("http://", "https://")):
            raise VisionError(f"--mode url requires an http(s) URL, got {url!r}")
        image_block: dict[str, Any] = {
            "type": "image_url",
            "image_url": {"url": url, "detail": detail},
        }
    elif mode == "base64":
        image_block = {
            "type": "image_url",
            "image_url": {
                "url": encode_image_data_url(image_path),
                "detail": detail,
            },
        }
    elif mode == "file":
        # file_id is filled in by run_vision after upload. For file mode we
        # validate size now against the Files API single-file limit.
        path = _as_path(image_path)
        size = path.stat().st_size
        if size > MAX_FILE_API_IMAGE_BYTES:
            raise VisionError(
                f"{path} is {size} bytes, exceeding the "
                f"{MAX_FILE_API_IMAGE_BYTES} byte Files API limit."
            )
        image_block = {"type": "file", "file_id": None}
    else:  # pragma: no cover - exhausted Literal
        raise VisionError(f"Unknown mode: {mode!r}")

    return [{"type": "text", "text": prompt}, image_block]


def upload_image(client: OpenAI, image_path: ImageInput) -> str:
    """Upload an image via the Files API and return its ``file_id``."""
    with _as_path(image_path).open("rb") as f:
        uploaded = client.files.create(file=f, purpose="user_data")
    return str(uploaded.id)


def delete_image(client: OpenAI, file_id: str) -> None:
    """Delete a previously uploaded file by ``file_id``."""
    client.files.delete(file_id)


def run_vision(
    *,
    image_path: ImageInput,
    prompt: str,
    api_key: str | None = None,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    mode: VisionMode = "base64",
    detail: DetailLevel = "auto",
    max_tokens: int | None = None,
    temperature: float | None = None,
    keep_uploaded_file: bool = False,
) -> Any:
    """Call the DeepSeek vision model and return the raw chat completion.

    The model output text is available at ``response.choices[0].message.content``.

    When ``mode == "file"``, the image is uploaded to the Files API. By default
    the uploaded file is deleted after the request to avoid accumulating
    permanent files on your account. Pass ``keep_uploaded_file=True`` (or use
    the CLI ``--keep-file`` flag) to retain it for reuse.
    """
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise VisionError(
            "Missing API key. Set the DEEPSEEK_API_KEY environment variable "
            "or pass api_key=..."
        )

    client = OpenAI(api_key=api_key, base_url=base_url)
    content = build_content_blocks(
        prompt=prompt,
        image_path=image_path,
        mode=mode,
        detail=detail,
    )

    file_id: str | None = None
    if mode == "file":
        file_id = upload_image(client, image_path)
        content[1] = {"type": "file", "file_id": file_id}

    request_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
    }
    if max_tokens is not None:
        request_kwargs["max_tokens"] = max_tokens
    if temperature is not None:
        request_kwargs["temperature"] = temperature

    try:
        return client.chat.completions.create(**request_kwargs)
    finally:
        if mode == "file" and file_id is not None and not keep_uploaded_file:
            try:
                delete_image(client, file_id)
            except Exception:
                logger.warning("Failed to delete uploaded file %s", file_id, exc_info=True)
