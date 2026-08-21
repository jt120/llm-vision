.PHONY: install test lint format typecheck check run clean vision

IMAGE ?= 20260526124321.jpg
PROMPT ?= 这张图片里有什么？

install:
	uv sync

test:
	uv run pytest

lint:
	uv run ruff check .

format:
	uv run ruff format .

typecheck:
	uv run mypy src

check:
	uv run ruff check .
	uv run mypy src
	uv run pytest

run:
	uv run python -m llm_vision.main

# Verify the DeepSeek vision API. Override with: make vision IMAGE=... PROMPT="..."
# Requires DEEPSEEK_API_KEY in the environment.
vision:
	uv run python -m llm_vision.vision_cli --image "$(IMAGE)" --prompt "$(PROMPT)"

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build *.egg-info
