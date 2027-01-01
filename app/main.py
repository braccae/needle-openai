"""Minimal OpenAI-compatible FastAPI wrapper for Cactus Needle 3.

Uses `cactus-compute` (the successor PyPI package to `cactus-needle`, which
fetches Needle 3 weights and runtime binaries from Hugging Face).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Any, Iterator

os.environ.setdefault("CACTUS_TELEMETRY", "0")

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

logger = logging.getLogger("needle-openai")
logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

MODEL_VARIANT = os.environ.get("MODEL_VARIANT", "base").strip() or "base"
_default_model_name = "needle3" if MODEL_VARIANT == "base" else f"needle3-{MODEL_VARIANT}"
MODEL_NAME = os.environ.get("MODEL_NAME", _default_model_name).strip() or _default_model_name
MODEL_REPO = os.environ.get("MODEL_REPO", "Cactus-Compute/needle3").strip()
MODEL_WEIGHTS_PATH = os.environ.get("MODEL_WEIGHTS_PATH", "").strip() or None
DEFAULT_SYSTEM_PROMPT = os.environ.get(
    "NEEDLE_SYSTEM_PROMPT",
    "Select the single best tool and extract exact grounded arguments from the user request.",
).strip()
DEFAULT_MAX_NEW_TOKENS = int(os.environ.get("NEEDLE_MAX_NEW_TOKENS", "512"))
MAX_SYSTEM_CHARS = int(os.environ.get("NEEDLE_MAX_SYSTEM_CHARS", "1200"))


def _parse_tool_name_set(raw: str) -> set[str]:
    return {item.strip().lower() for item in raw.split(",") if item.strip()}


def _get_tool_deny_set() -> set[str]:
    return _parse_tool_name_set(os.environ.get("NEEDLE_DENY_TOOLS", ""))


def _get_tool_allow_set() -> set[str]:
    return _parse_tool_name_set(os.environ.get("NEEDLE_ALLOW_TOOLS", ""))


def _get_max_system_chars() -> int:
    raw = os.environ.get("NEEDLE_MAX_SYSTEM_CHARS", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return MAX_SYSTEM_CHARS

_XML_DROP_BLOCKS = (
    "system-reminder",
    "system_reminder",
    "environment",
    "env",
    "available_tools",
    "tools",
    "tool_definitions",
    "tool_schemas",
    "instructions",
    "metadata",
    "user_info",
    "context",
    "additional_metadata",
    "current_date",
    "workspace_context",
)

_DROP_BLOCK_RE = re.compile(
    r"<(" + "|".join(re.escape(tag) for tag in _XML_DROP_BLOCKS) + r")(?:\s[^>]*)?>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
_XML_TAG_RE = re.compile(r"</?[a-zA-Z_][\w:.-]*(?:\s[^>]*)?/?>")
_CODE_FENCE_RE = re.compile(r"```(?:json|xml|yaml|tool_call|tool_calls|function_call)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BOILERPLATE_LINE_RE = re.compile(
    r"^\s*(?:"
    r"you are (?:a |an )?(?:helpful|autonomous|expert|ai|friendly|capable)\b|"
    r"you have access to the following tools\b|"
    r"when you need to call a tool\b|"
    r"to call a tool\b|"
    r"always respond with valid json\b|"
    r"do not fabricate\b|"
    r"remember to follow\b|"
    r"available tools:\s*$"
    r")",
    re.IGNORECASE,
)


def _extract_text_content(content: Any) -> str:
    """Extract plain text from OpenAI message content (str, list of parts, or other)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") in (None, "text", "input_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
        return "\n".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def _strip_tool_schema_fences(text: str) -> str:
    """Drop fenced blocks that clearly contain tool-call schemas/boilerplate."""

    def _replace(match: re.Match[str]) -> str:
        body = match.group(1).strip()
        if not body:
            return ""
        # Drop fenced JSON that looks like a tool schema dump or tool_call wrapper
        if (
            '"parameters"' in body
            and ('"properties"' in body or '"function"' in body)
        ) or ('"tool_calls"' in body and '"function"' in body):
            return ""
        return body

    return _CODE_FENCE_RE.sub(_replace, text)


def strip_agent_fluff(text: str) -> str:
    """Strip bloated agent wrappers, XML blocks, and tool-call boilerplate."""
    if not text:
        return ""
    cleaned = _DROP_BLOCK_RE.sub(" ", text)
    cleaned = _strip_tool_schema_fences(cleaned)
    cleaned = _XML_TAG_RE.sub(" ", cleaned)

    kept_lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _BOILERPLATE_LINE_RE.match(line):
            continue
        # Strip leading markdown header markers that add noise for tiny models
        line = re.sub(r"^#{1,6}\s+", "", line)
        # Drop pure horizontal rules
        if re.fullmatch(r"[-*_]{3,}", line):
            continue
        kept_lines.append(line)

    result = "\n".join(kept_lines)
    result = re.sub(r"[ \t]{2,}", " ", result)
    result = re.sub(r"\n{3,}", "\n\n", result)
    return result.strip()


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate text cleanly at a whitespace boundary."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    cutoff = text[: max_chars - 3].rstrip()
    if " " in cutoff:
        cutoff = cutoff.rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cutoff or text[: max_chars - 3].rstrip()) + "..."


def _compact_system_prompt(messages: list[dict[str, Any]], max_chars: int | None = None) -> str:
    """Build a short, clean system prompt suitable for Needle 3."""
    system_parts: list[str] = []
    for msg in messages:
        if msg.get("role") in ("system", "developer"):
            cleaned = strip_agent_fluff(_extract_text_content(msg.get("content")))
            if cleaned:
                system_parts.append(cleaned)
    if not system_parts:
        return DEFAULT_SYSTEM_PROMPT
    joined = " ".join(system_parts)
    limit = max_chars if max_chars is not None else _get_max_system_chars()
    if len(joined) > limit:
        return _truncate_text(joined, limit)
    return joined


def _compile_tools(
    tools: Any,
    functions: Any = None,
    tool_choice: Any = None,
    deny_tools: set[str] | None = None,
    allow_tools: set[str] | None = None,
) -> tuple[list[dict[str, Any]], bool, list[str]]:
    """Compile OpenAI tool definitions into Needle 3 schema dicts.

    Returns (compiled_tools, disabled_by_choice, dropped_tool_names).
    """
    if tool_choice == "none":
        return [], True, []

    forced_name: str | None = None
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            forced_name = fn["name"]
        elif isinstance(tool_choice.get("name"), str):
            forced_name = tool_choice["name"]

    deny_set = deny_tools if deny_tools is not None else _get_tool_deny_set()
    allow_set = allow_tools if allow_tools is not None else _get_tool_allow_set()

    raw_items: list[Any] = []
    if isinstance(tools, list):
        raw_items.extend(tools)
    if isinstance(functions, list):
        raw_items.extend(functions)

    compiled: list[dict[str, Any]] = []
    dropped: list[str] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
        elif isinstance(item.get("function"), dict):
            fn = item["function"]
        else:
            fn = item

        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        if forced_name and name != forced_name:
            continue

        name_lower = name.lower()
        if name_lower in deny_set or (allow_set and name_lower not in allow_set):
            dropped.append(name)
            continue

        params = fn.get("parameters")
        if not isinstance(params, dict):
            params = {"type": "object", "properties": {}}

        compiled.append(
            {
                "name": name,
                "description": str(fn.get("description") or f"Call {name}"),
                "parameters": params,
            }
        )

    return compiled, False, dropped


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _summarize_single_tool_output(msg: dict[str, Any]) -> str:
    """Turn a single role='tool' message into a concise status line."""
    name = msg.get("name") or msg.get("tool_name") or "tool"
    raw = _extract_text_content(msg.get("content")).strip()
    if not raw:
        return f"{name}: completed (no output)."

    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        snippet = raw if len(raw) <= 240 else raw[:237] + "..."
        return f"{name}: {snippet}"

    if isinstance(parsed, dict):
        is_error = (
            bool(parsed.get("error"))
            or parsed.get("ok") is False
            or parsed.get("success") is False
            or str(parsed.get("status", "")).lower() in ("error", "failed", "failure")
        )
        prefix = f"{name} failed" if is_error else f"{name} succeeded"
        if isinstance(parsed.get("message"), str) and parsed["message"].strip():
            return f"{prefix}: {parsed['message'].strip()}"
        if isinstance(parsed.get("error"), str) and parsed["error"].strip():
            return f"{prefix}: {parsed['error'].strip()}"
        summary = json.dumps(parsed, ensure_ascii=False)
        if len(summary) > 240:
            summary = summary[:237] + "..."
        return f"{prefix}: {summary}"

    if isinstance(parsed, list):
        preview = json.dumps(parsed, ensure_ascii=False)
        if len(preview) > 240:
            preview = preview[:237] + "..."
        return f"{name} returned {len(parsed)} item(s): {preview}"

    return f"{name}: {parsed}"


def _build_tool_followup_summary(messages: list[dict[str, Any]]) -> str:
    """Summarize trailing role='tool' messages without re-invoking Needle 3."""
    trailing: list[dict[str, Any]] = []
    for msg in reversed(messages):
        if msg.get("role") == "tool":
            trailing.append(msg)
        else:
            break
    trailing.reverse()

    if not trailing:
        return "Tool execution completed."
    if len(trailing) == 1:
        return _summarize_single_tool_output(trailing[0])
    lines = [f"- {_summarize_single_tool_output(m)}" for m in trailing]
    return "Tool execution complete:\n" + "\n".join(lines)


def _format_completion(
    *,
    model: str,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = "stop",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    completion_id: str | None = None,
    created: int | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": completion_id or f"chatcmpl-{uuid.uuid4().hex[:24]}",
        "object": "chat.completion",
        "created": created or int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _sse_stream_from_completion(completion: dict[str, Any]) -> Iterator[str]:
    """Convert a chat.completion dict into minimal OpenAI SSE chunks."""
    comp_id = completion["id"]
    created = completion["created"]
    model = completion["model"]
    choice = completion["choices"][0]
    message = choice["message"]
    finish_reason = choice["finish_reason"]

    def _chunk(delta: dict[str, Any], finish: str | None = None, usage: dict[str, int] | None = None) -> str:
        payload: dict[str, Any] = {
            "id": comp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }
            ],
        }
        if usage is not None:
            payload["usage"] = usage
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    yield _chunk({"role": "assistant", "content": ""})

    if message.get("tool_calls"):
        for idx, tc in enumerate(message["tool_calls"]):
            yield _chunk(
                {
                    "tool_calls": [
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": {
                                "name": tc["function"]["name"],
                                "arguments": tc["function"]["arguments"],
                            },
                        }
                    ]
                }
            )
    elif message.get("content"):
        yield _chunk({"content": message["content"]})

    yield _chunk({}, finish=finish_reason, usage=completion.get("usage"))
    yield "data: [DONE]\n\n"


class NeedleEngine:
    """Thread-safe wrapper around cactus.Cactus (Needle 3)."""

    def __init__(self, weights_path: str | None = None) -> None:
        self._weights_path = weights_path
        self._lock = threading.Lock()
        self._agent: Any = None
        self._cache_key: tuple[str, str, str | None] | None = None
        self._threads_configured = False

    def _ensure_threads(self, cactus_mod: Any) -> None:
        if self._threads_configured:
            return
        threads = os.environ.get("NEEDLE_THREADS", "").strip()
        if threads.isdigit() and int(threads) > 0 and hasattr(cactus_mod, "set_threads"):
            cactus_mod.set_threads(int(threads))
        self._threads_configured = True

    def complete(
        self,
        prompt: str,
        tools: list[dict[str, Any]],
        system: str,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> dict[str, Any]:
        import cactus

        self._ensure_threads(cactus)
        tools_json = json.dumps(tools, sort_keys=True, ensure_ascii=False)
        key = (tools_json, system, self._weights_path)

        with self._lock:
            if self._agent is None or self._cache_key != key:
                if self._agent is not None:
                    try:
                        self._agent.close()
                    except Exception:
                        pass
                self._agent = cactus.Cactus(
                    tools=tools,
                    system=system,
                    weights=self._weights_path,
                    stateless=True,
                )
                self._cache_key = key
            return self._agent.complete(prompt, max_new_tokens=max_new_tokens)

    def close(self) -> None:
        with self._lock:
            if self._agent is not None:
                try:
                    self._agent.close()
                except Exception:
                    pass
                self._agent = None
                self._cache_key = None


engine = NeedleEngine(weights_path=MODEL_WEIGHTS_PATH)

app = FastAPI(
    title="needle-openai",
    version="0.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "variant": MODEL_VARIANT,
        "model_repo": MODEL_REPO,
        "runtime": "cactus-compute",
        "custom_weights": MODEL_WEIGHTS_PATH is not None,
    }


@app.get("/v1/models")
def list_models() -> dict[str, Any]:
    created = int(time.time())
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_NAME,
                "object": "model",
                "created": created,
                "owned_by": "braccae",
                "metadata": {
                    "variant": MODEL_VARIANT,
                    "repo": MODEL_REPO,
                },
            }
        ],
    }


def _respond(completion: dict[str, Any], stream: bool) -> Any:
    if stream:
        return StreamingResponse(
            _sse_stream_from_completion(completion),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    return JSONResponse(content=completion)


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Any:
    try:
        payload = await request.json()
    except Exception:
        return _respond(
            _format_completion(
                model=MODEL_NAME,
                content="Invalid JSON request body. Expected an OpenAI chat completion payload with messages and tools.",
                finish_reason="stop",
            ),
            stream=False,
        )

    if not isinstance(payload, dict):
        return _respond(
            _format_completion(
                model=MODEL_NAME,
                content="Invalid request payload. Expected a JSON object.",
                finish_reason="stop",
            ),
            stream=False,
        )

    model = str(payload.get("model") or MODEL_NAME)
    stream = bool(payload.get("stream", False))
    raw_messages = payload.get("messages")
    messages = [m for m in raw_messages if isinstance(m, dict)] if isinstance(raw_messages, list) else []

    if not messages:
        return _respond(
            _format_completion(
                model=model,
                content="No messages were provided. Send a user prompt with OpenAI tool definitions to invoke Needle 3.",
                finish_reason="stop",
            ),
            stream=stream,
        )

    # Safeguard 1: Multi-turn agent loop where the latest message is role="tool".
    if messages[-1].get("role") == "tool":
        summary = _build_tool_followup_summary(messages)
        prompt_text = _extract_text_content(messages[-1].get("content"))
        return _respond(
            _format_completion(
                model=model,
                content=summary,
                finish_reason="stop",
                prompt_tokens=_estimate_tokens(prompt_text),
                completion_tokens=_estimate_tokens(summary),
            ),
            stream=stream,
        )

    # Find the latest user message and strip agent fluff.
    user_text = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            user_text = strip_agent_fluff(_extract_text_content(msg.get("content")))
            if user_text:
                break

    if not user_text:
        return _respond(
            _format_completion(
                model=model,
                content="No actionable user message found after cleaning the prompt.",
                finish_reason="stop",
            ),
            stream=stream,
        )

    prompt_tokens = _estimate_tokens(user_text)

    # Compile OpenAI tools into Needle 3 schema format.
    compiled_tools, disabled, dropped_tools = _compile_tools(
        payload.get("tools"),
        functions=payload.get("functions"),
        tool_choice=payload.get("tool_choice"),
    )

    compiled_names = [t["name"] for t in compiled_tools]
    logger.info(
        "chat_completions request: model=%s stream=%s tools_kept=%d (%s) tools_dropped=%d (%s) user_chars=%d",
        model,
        stream,
        len(compiled_names),
        ", ".join(compiled_names) if compiled_names else "none",
        len(dropped_tools),
        ", ".join(dropped_tools) if dropped_tools else "none",
        len(user_text),
    )

    if disabled:
        fallback = "Tool calling was disabled for this request (tool_choice='none'). Needle 3 only supports tool calling and structured extraction."
        return _respond(
            _format_completion(
                model=model,
                content=fallback,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=_estimate_tokens(fallback),
            ),
            stream=stream,
        )

    if not compiled_tools:
        if dropped_tools:
            fallback = (
                f"All incoming tools ({', '.join(dropped_tools)}) were filtered out by "
                "NEEDLE_DENY_TOOLS/NEEDLE_ALLOW_TOOLS. Expose at least one allowed tool to invoke Needle 3."
            )
        else:
            fallback = (
                "No tools were provided. Needle 3 is a specialized tool-calling and "
                "structured-extraction model and does not handle freeform chat."
            )
        return _respond(
            _format_completion(
                model=model,
                content=fallback,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=_estimate_tokens(fallback),
            ),
            stream=stream,
        )

    system_prompt = _compact_system_prompt(messages)
    logger.debug(
        "chat_completions cleaned prompt: system_chars=%d system=%r user=%r",
        len(system_prompt),
        system_prompt,
        user_text,
    )
    max_tokens_raw = payload.get("max_tokens") or payload.get("max_completion_tokens") or DEFAULT_MAX_NEW_TOKENS
    try:
        max_new_tokens = max(16, min(int(max_tokens_raw), 1024))
    except (TypeError, ValueError):
        max_new_tokens = DEFAULT_MAX_NEW_TOKENS

    try:
        result = engine.complete(
            prompt=user_text,
            tools=compiled_tools,
            system=system_prompt,
            max_new_tokens=max_new_tokens,
        )
    except Exception as exc:
        logger.exception("Needle 3 inference failed: %s", exc)
        fallback = "Needle 3 could not process this request right now. Please retry with a simpler prompt and tool schema."
        return _respond(
            _format_completion(
                model=model,
                content=fallback,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=_estimate_tokens(fallback),
            ),
            stream=stream,
        )

    raw_calls = result.get("function_calls") if isinstance(result, dict) else None
    suppressed = result.get("suppressed_calls") if isinstance(result, dict) else None
    confidence = result.get("confidence") if isinstance(result, dict) else None
    validation = result.get("validation") if isinstance(result, dict) else None
    logger.info(
        "Needle 3 result: calls=%d suppressed=%d confidence=%s",
        len(raw_calls) if isinstance(raw_calls, list) else 0,
        len(suppressed) if isinstance(suppressed, list) else 0,
        f"{confidence:.3f}" if isinstance(confidence, (int, float)) else confidence,
    )
    logger.debug("Needle 3 raw result: %s", result)

    if not raw_calls:
        reason = ""
        if isinstance(result, dict) and isinstance(result.get("reasoning"), str):
            reason = result["reasoning"].strip()

        diag_parts: list[str] = []
        if isinstance(suppressed, list) and suppressed:
            suppressed_names = [
                str(c.get("name"))
                for c in suppressed
                if isinstance(c, dict) and c.get("name")
            ]
            if suppressed_names:
                diag_parts.append(f"suppressed={', '.join(suppressed_names)}")
            else:
                diag_parts.append(f"suppressed_count={len(suppressed)}")
        if isinstance(confidence, (int, float)):
            diag_parts.append(f"confidence={confidence:.2f}")
        if isinstance(validation, dict) and validation.get("ungrounded"):
            ungrounded = validation["ungrounded"]
            if isinstance(ungrounded, list):
                diag_parts.append(f"ungrounded={', '.join(str(u) for u in ungrounded)}")
            else:
                diag_parts.append(f"ungrounded={ungrounded}")

        diag_suffix = f" [{'; '.join(diag_parts)}]" if diag_parts else ""
        if reason:
            fallback = f"No matching tool call found for this request.{diag_suffix} {reason}".strip()
        elif diag_suffix:
            fallback = f"No matching tool call found for this request.{diag_suffix}"
        else:
            fallback = "No matching tool call found for this request. Please clarify which action you want to perform."
        return _respond(
            _format_completion(
                model=model,
                content=fallback,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=_estimate_tokens(fallback),
            ),
            stream=stream,
        )

    tool_calls: list[dict[str, Any]] = []
    args_text_parts: list[str] = []
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        fn_name = str(call.get("name") or "").strip()
        if not fn_name:
            continue
        args = call.get("arguments")
        if not isinstance(args, dict):
            args = {}
        args_json = json.dumps(args, ensure_ascii=False)
        args_text_parts.append(fn_name + args_json)
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": args_json,
                },
            }
        )

    if not tool_calls:
        fallback = "No valid tool call could be constructed from the model output."
        return _respond(
            _format_completion(
                model=model,
                content=fallback,
                finish_reason="stop",
                prompt_tokens=prompt_tokens,
                completion_tokens=_estimate_tokens(fallback),
            ),
            stream=stream,
        )

    completion_tokens = _estimate_tokens("".join(args_text_parts))
    return _respond(
        _format_completion(
            model=model,
            content=None,
            tool_calls=tool_calls,
            finish_reason="tool_calls",
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        ),
        stream=stream,
    )
