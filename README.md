# llm-vision

Verify the [DeepSeek vision API](https://api-docs.deepseek.com/zh-cn/guides/vision):
send an image plus one sentence of prompt and print the model's output.

It supports all three image input modes documented by DeepSeek:

- `base64` (default): inline `image_url` data URL, simplest for local files.
- `file`: upload once via the [Files API](https://api-docs.deepseek.com/zh-cn/guides/files_api/)
  and reference the returned `file_id`. Best for large or reused images.
- `url`: pass a public `http(s)` image URL.

Model: `deepseek-v4-flash-vision-exp` (a reasoning model, so it consumes
`reasoning_tokens` before producing the final answer).

## Setup

```bash
uv sync
export DEEPSEEK_API_KEY=sk-...
```

## Usage

```bash
# Inline base64 (default)
uv run python -m llm_vision.vision_cli \
  --image 20260526124321.jpg \
  --prompt "这张图片里有什么？"

# Or via make:
make vision IMAGE=20260526124321.jpg PROMPT="用一句话说明图片主题"

# Upload via Files API, then reference by file_id
uv run python -m llm_vision.vision_cli \
  --image 20260526124321.jpg \
  --prompt "描述图片" \
  --mode file

# Public image URL
uv run python -m llm_vision.vision_cli \
  --image https://example.com/cat.jpg \
  --prompt "What is in this image?" \
  --mode url
```

Useful flags:

- `--max-tokens N` (default 4096). Keep this generous because the model spends
  tokens on reasoning before answering.
- `--detail {low,high,original,auto}` controls image processing for `image_url`
  inputs (ignored for `file_id`).
- `--mode file` uploads the image to the Files API, references it by `file_id`,
  and deletes the uploaded file afterward (pass `--keep-file` to retain it for
  reuse). This is best for images over the 32 MiB inline limit.
- `--show-reasoning` prints `reasoning_content` (the chain of thought) as well.
- `--json` prints the full raw response, including usage and `reasoning_content`.
- `--model`, `--base-url` override the endpoint/model. Environment variables
  `DEEPSEEK_MODEL` and `DEEPSEEK_BASE_URL` are also honored.

## Programmatic use

```python
from pathlib import Path
from llm_vision import run_vision

response = run_vision(
    image_path=Path("20260526124321.jpg"),
    prompt="这张图片里有什么？",
)
print(response.choices[0].message.content)
```

## Development

```bash
make check   # ruff + mypy + pytest
```
