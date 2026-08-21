"""Verify the DeepSeek vision API with an image and a sentence.

Example:
    DEEPSEEK_API_KEY=sk-... uv run python -m llm_vision.vision_cli \
        --image 20260526124321.jpg --prompt "这张图片里有什么？"

Reference docs:
- Vision: https://api-docs.deepseek.com/zh-cn/guides/vision
- Files:  https://api-docs.deepseek.com/zh-cn/guides/files_api/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from llm_vision.vision import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    VisionError,
    run_vision,
)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify the DeepSeek vision API: send an image + prompt, "
        "print the model output.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-i",
        "--image",
        required=True,
        help="Path to a local image file (JPEG/PNG/GIF/WebP), or an http(s) "
        "URL when --mode url is used.",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        required=True,
        help="The sentence/question to ask about the image.",
    )
    parser.add_argument(
        "--mode",
        choices=["base64", "file", "url"],
        default="base64",
        help="How to provide the image: inline base64 data URL, Files API "
        "upload, or an external http(s) URL.",
    )
    parser.add_argument(
        "--detail",
        choices=["low", "high", "original", "auto"],
        default="auto",
        help="Detail level for image_url inputs (ignored for file_id).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("DEEPSEEK_MODEL", DEFAULT_MODEL),
        help="Model ID to call.",
    )
    parser.add_argument(
        "--base-url",
        default=os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL),
        help="API base URL.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=4096,
        help="Maximum number of tokens in the response. The vision model is a "
        "reasoning model and consumes tokens on reasoning before producing "
        "the final answer, so keep this generous.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature.",
    )
    parser.add_argument(
        "--show-reasoning",
        action="store_true",
        help="Also print the model's reasoning_content (chain-of-thought) if present.",
    )
    parser.add_argument(
        "--keep-file",
        action="store_true",
        help="With --mode file, keep the uploaded file on the DeepSeek account "
        "instead of deleting it after the request. By default it is cleaned up.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the full JSON response object in addition to the output text.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    image_input: str | Path = args.image
    if args.mode != "url":
        image_path = Path(args.image)
        if not image_path.is_file():
            print(f"Error: image file not found: {image_path}", file=sys.stderr)
            return 2
        image_input = image_path

    try:
        response = run_vision(
            image_path=image_input,
            prompt=args.prompt,
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url=args.base_url,
            model=args.model,
            mode=args.mode,
            detail=args.detail,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            keep_uploaded_file=args.keep_file,
        )
    except VisionError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - surface API/network errors cleanly
        print(f"API request failed: {e}", file=sys.stderr)
        return 1

    message: Any = response.choices[0].message
    output_text: str = message.content or ""
    reasoning_text: str = getattr(message, "reasoning_content", None) or ""
    finish_reason: str = response.choices[0].finish_reason or ""

    if args.show_reasoning and reasoning_text:
        print("=== Reasoning ===")
        print(reasoning_text)
        print()

    print("=== Model output ===")
    print(output_text)
    if not output_text:
        print(
            "(empty content: the model may have run out of tokens while "
            "reasoning. Try a larger --max-tokens, or re-run with "
            "--show-reasoning to inspect the chain of thought.)",
            file=sys.stderr,
        )
    print()
    print(f"Model: {response.model}")
    if finish_reason:
        print(f"Finish reason: {finish_reason}")
    usage: Any = getattr(response, "usage", None)
    if usage is not None:
        details = getattr(usage, "completion_tokens_details", None)
        reasoning_tokens = getattr(details, "reasoning_tokens", None) if details else None
        token_line = (
            f"Tokens: prompt={usage.prompt_tokens}, "
            f"completion={usage.completion_tokens}, total={usage.total_tokens}"
        )
        if reasoning_tokens:
            token_line += f" (reasoning={reasoning_tokens})"
        print(token_line)

    if args.json:
        print()
        print("=== Full response (JSON) ===")
        print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
