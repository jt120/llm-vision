"""Tests for vision helpers that do not touch the network."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import pytest

from llm_vision import vision as vision_module
from llm_vision.vision import (
    VisionError,
    build_content_blocks,
    detect_media_type,
    encode_image_data_url,
    run_vision,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_IMAGE = PROJECT_ROOT / "20260526124321.jpg"


def test_detect_media_type_jpeg() -> None:
    assert detect_media_type(SAMPLE_IMAGE) == "image/jpeg"


def test_encode_image_data_url_is_valid_data_url() -> None:
    data_url = encode_image_data_url(SAMPLE_IMAGE)
    assert data_url.startswith("data:image/jpeg;base64,")
    payload = data_url.split(",", 1)[1]
    decoded = base64.b64decode(payload)
    assert decoded[:3] == b"\xff\xd8\xff"


def test_build_content_blocks_base64() -> None:
    blocks = build_content_blocks(
        prompt="描述图片",
        image_path=SAMPLE_IMAGE,
        mode="base64",
        detail="low",
    )
    assert len(blocks) == 2
    assert blocks[0] == {"type": "text", "text": "描述图片"}
    assert blocks[1]["type"] == "image_url"
    assert blocks[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert blocks[1]["image_url"]["detail"] == "low"


def test_build_content_blocks_url_requires_http() -> None:
    with pytest.raises(VisionError):
        build_content_blocks(
            prompt="x",
            image_path=Path("not-a-url.jpg"),
            mode="url",
        )


def test_build_content_blocks_url() -> None:
    blocks = build_content_blocks(
        prompt="x",
        image_path="https://example.com/cat.jpg",
        mode="url",
    )
    assert blocks[1] == {
        "type": "image_url",
        "image_url": {"url": "https://example.com/cat.jpg", "detail": "auto"},
    }


def test_build_content_blocks_file_placeholder() -> None:
    blocks = build_content_blocks(
        prompt="x",
        image_path=SAMPLE_IMAGE,
        mode="file",
    )
    assert blocks[1] == {"type": "file", "file_id": None}


class _FakeFiles:
    def __init__(self) -> None:
        self.uploaded: list[str] = []
        self.deleted: list[str] = []

    def create(self, *, file: Any, purpose: str) -> Any:
        from types import SimpleNamespace

        assert purpose == "user_data"
        assert hasattr(file, "read")
        file_id = "file-api-test-001"
        self.uploaded.append(file_id)
        return SimpleNamespace(id=file_id)

    def delete(self, file_id: str) -> None:
        self.deleted.append(file_id)


class _FakeCompletions:
    def create(self, **_kwargs: Any) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="ok", reasoning_content=None),
                    finish_reason="stop",
                )
            ],
            model="fake-model",
            usage=SimpleNamespace(
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                completion_tokens_details=None,
            ),
        )


class _FakeChat:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()


class _FakeClient:
    def __init__(self, files: _FakeFiles) -> None:
        self.files = files
        self.chat = _FakeChat()


def test_file_mode_cleans_up_uploaded_file_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_files = _FakeFiles()

    def fake_openai(*_args: Any, **_kwargs: Any) -> _FakeClient:
        return _FakeClient(fake_files)

    monkeypatch.setattr(vision_module, "OpenAI", fake_openai)

    response = run_vision(
        image_path=SAMPLE_IMAGE,
        prompt="x",
        api_key="test-key",
        mode="file",
    )

    assert response.choices[0].message.content == "ok"
    assert fake_files.uploaded == ["file-api-test-001"]
    assert fake_files.deleted == ["file-api-test-001"]


def test_file_mode_keep_uploaded_file(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_files = _FakeFiles()

    def fake_openai(*_args: Any, **_kwargs: Any) -> _FakeClient:
        return _FakeClient(fake_files)

    monkeypatch.setattr(vision_module, "OpenAI", fake_openai)

    run_vision(
        image_path=SAMPLE_IMAGE,
        prompt="x",
        api_key="test-key",
        mode="file",
        keep_uploaded_file=True,
    )

    assert fake_files.uploaded == ["file-api-test-001"]
    assert fake_files.deleted == []
