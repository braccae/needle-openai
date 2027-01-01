# needle-openai

Minimal OpenAI-compatible HTTP API wrapper for [Cactus Needle 3](https://huggingface.co/Cactus-Compute/needle3), designed for fast local tool calling and structured extraction inside agent pipelines (no web UI).

> **Note on PyPI package**: `cactus-needle==3.2.10` fails to download the Needle 3 engine wheel from `Cactus-Compute/needle3` (404 because Cactus moved the runtime binaries to `Cactus-Compute/cactus`). This repo uses its official successor, **`cactus-compute>=4.4.0`**, which exports the same `Cactus`/`Needle` API and loads `needle3.cact`.

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check and active model/variant metadata |
| `GET` | `/v1/models` | Lists the configured model (default `needle3`) |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat completions (`messages`, `tools`, `tool_choice`, `stream`) |

## Agent safeguards

- **Fluff stripping**: removes bloated XML wrappers (`<system-reminder>`, `<environment>`, `<tools>`, etc.), fenced tool-schema dumps, and common LLM system boilerplate before calling Needle 3.
- **Multi-turn `role="tool"` support**: returns a concise status/summary message without re-invoking Needle 3 when the last message is a tool execution result.
- **Canned fallbacks**: returns valid OpenAI `chat.completion` responses (never 500) when no tools are provided, `tool_choice="none"`, no tool matches, or the payload is malformed.
- **SSE streaming**: supports `stream: true` with standard `chat.completion.chunk` events and `data: [DONE]`.

## Local development

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r requirements-dev.txt
.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run tests:

```bash
.venv/bin/pytest -v
```

## Container image & variants

Images are built and pushed via GitHub Actions to `ghcr.io/braccae/needle-openai` (`:base` and `:latest` on `main`).

To add a fine-tuned variant (e.g. `home-assistant` or `model-router`), uncomment or add an entry to the matrix in [.github/workflows/build.yml](.github/workflows/build.yml) with `MODEL_VARIANT`, `MODEL_REPO`, and `MODEL_FILE`.

## Deploying into `n8n.pod`

See [deploy/needle-openai.container](deploy/needle-openai.container). Inside `n8n.pod`, point OpenAI-compatible nodes/agents at:

- **Base URL**: `http://127.0.0.1:8000/v1`
- **Model**: `needle3`
- **API key**: any non-empty placeholder (no auth enforced inside the pod)
