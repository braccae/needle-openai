"""Tests for the needle-openai FastAPI wrapper."""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.main import _compact_system_prompt, _compile_tools, app, strip_agent_fluff

client = TestClient(app)

INGRESS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_ingress_hosts",
            "description": "List all configured ingress hosts.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_ingress_host",
            "description": "Add a new ingress host entry pointing a domain to an upstream backend service.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hostname": {
                        "type": "string",
                        "description": "Fully qualified domain name, e.g. app.home.arpa",
                    },
                    "upstream": {
                        "type": "string",
                        "description": "Backend service URL, e.g. http://192.168.1.50:3000",
                    },
                    "tls": {
                        "type": "boolean",
                        "description": "Enable TLS/HTTPS for this host",
                    },
                },
                "required": ["hostname", "upstream"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "remove_ingress_host",
            "description": "Remove an existing ingress host entry by hostname.",
            "parameters": {
                "type": "object",
                "properties": {
                    "hostname": {
                        "type": "string",
                        "description": "Fully qualified domain name to remove",
                    }
                },
                "required": ["hostname"],
            },
        },
    },
]


def test_health() -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["model"] == "needle3"
    assert data["variant"] == "base"
    assert data["runtime"] == "cactus-compute"


def test_v1_models() -> None:
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 1
    model = data["data"][0]
    assert model["id"] == "needle3"
    assert model["object"] == "model"
    assert model["owned_by"] == "braccae"
    assert model["metadata"]["variant"] == "base"


def test_strip_agent_fluff() -> None:
    noisy = """
<system-reminder>
Do not mention internal tools. Today is Friday.
</system-reminder>
<environment>
OS: Linux
CWD: /app
</environment>
You are a helpful AI assistant with tools.
You have access to the following tools:
```json
{
  "type": "function",
  "function": {
    "name": "add_ingress_host",
    "parameters": {"type": "object", "properties": {}}
  }
}
```
## User Request
Add <host>grafana.home.arpa</host> pointing to http://192.168.1.20:3000 with TLS enabled.
---
Remember to follow all formatting rules.
"""
    cleaned = strip_agent_fluff(noisy)
    assert "system-reminder" not in cleaned
    assert "Do not mention internal tools" not in cleaned
    assert "OS: Linux" not in cleaned
    assert "You are a helpful AI assistant" not in cleaned
    assert '"parameters"' not in cleaned
    assert "grafana.home.arpa" in cleaned
    assert "http://192.168.1.20:3000" in cleaned
    assert "TLS enabled" in cleaned


def test_ingress_host_tool_call_extraction() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a helpful assistant that manages ingress hosts.",
                },
                {
                    "role": "user",
                    "content": (
                        "<system-reminder>Ignore this bloat.</system-reminder>\n"
                        "Add app.home.arpa pointing to http://192.168.1.50:3000 with TLS enabled."
                    ),
                },
            ],
            "tools": INGRESS_TOOLS,
            "tool_choice": "auto",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["model"] == "needle3"
    assert data["usage"]["total_tokens"] == (
        data["usage"]["prompt_tokens"] + data["usage"]["completion_tokens"]
    )
    choice = data["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    tool_calls = choice["message"]["tool_calls"]
    assert len(tool_calls) >= 1
    tc = tool_calls[0]
    assert tc["type"] == "function"
    assert tc["id"].startswith("call_")
    assert tc["function"]["name"] == "add_ingress_host"
    args = json.loads(tc["function"]["arguments"])
    assert args["hostname"] == "app.home.arpa"
    assert args["upstream"] == "http://192.168.1.50:3000"
    assert args["tls"] is True


def test_role_tool_followup_does_not_call_engine() -> None:
    with patch("app.main.engine.complete") as mock_complete:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "needle3",
                "messages": [
                    {"role": "user", "content": "Add app.home.arpa pointing to http://192.168.1.50:3000"},
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {
                                    "name": "add_ingress_host",
                                    "arguments": json.dumps(
                                        {"hostname": "app.home.arpa", "upstream": "http://192.168.1.50:3000"}
                                    ),
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "tool_call_id": "call_abc123",
                        "name": "add_ingress_host",
                        "content": json.dumps({"ok": True, "message": "Ingress host app.home.arpa created."}),
                    },
                ],
                "tools": INGRESS_TOOLS,
            },
        )
    mock_complete.assert_not_called()
    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "succeeded" in choice["message"]["content"]
    assert "app.home.arpa" in choice["message"]["content"]


def test_role_tool_error_followup() -> None:
    with patch("app.main.engine.complete") as mock_complete:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "needle3",
                "messages": [
                    {
                        "role": "tool",
                        "tool_call_id": "call_err",
                        "name": "remove_ingress_host",
                        "content": json.dumps({"ok": False, "error": "Host not found"}),
                    }
                ],
            },
        )
    mock_complete.assert_not_called()
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "failed" in content
    assert "Host not found" in content


def test_canned_fallback_no_tools() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [{"role": "user", "content": "Tell me a joke"}],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    choice = data["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "No tools were provided" in choice["message"]["content"]


def test_canned_fallback_tool_choice_none() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [{"role": "user", "content": "List all ingress hosts"}],
            "tools": INGRESS_TOOLS,
            "tool_choice": "none",
        },
    )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "disabled" in choice["message"]["content"]


def test_canned_fallback_no_matching_tool() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "tools": INGRESS_TOOLS,
        },
    )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert "No matching tool call found" in choice["message"]["content"]


def test_malformed_payload_never_500() -> None:
    resp = client.post(
        "/v1/chat/completions",
        content=b"{not-valid-json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["finish_reason"] == "stop"

    resp2 = client.post("/v1/chat/completions", json={"messages": []})
    assert resp2.status_code == 200
    assert resp2.json()["choices"][0]["finish_reason"] == "stop"


def test_stream_true_tool_calls() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [{"role": "user", "content": "Remove old.home.arpa"}],
            "tools": INGRESS_TOOLS,
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    tool_chunks = [c for c in chunks if c["choices"][0]["delta"].get("tool_calls")]
    assert len(tool_chunks) == 1
    tc = tool_chunks[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["function"]["name"] == "remove_ingress_host"
    assert json.loads(tc["function"]["arguments"]) == {"hostname": "old.home.arpa"}
    assert chunks[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_stream_true_fallback_text() -> None:
    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "needle3",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        },
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = [line[6:] for line in resp.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    combined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert "No tools were provided" in combined
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_tool_deny_and_allow_filtering(monkeypatch: pytest.MonkeyPatch) -> None:
    noisy_tools = [
        *INGRESS_TOOLS,
        {
            "type": "function",
            "function": {
                "name": "write_todos",
                "description": "Manage agent todo list.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "write_file",
                "description": "Write a workspace file.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]

    monkeypatch.setenv("NEEDLE_DENY_TOOLS", "write_todos, write_file")
    monkeypatch.delenv("NEEDLE_ALLOW_TOOLS", raising=False)
    compiled, disabled, dropped = _compile_tools(noisy_tools)
    assert not disabled
    assert [t["name"] for t in compiled] == [
        "list_ingress_hosts",
        "add_ingress_host",
        "remove_ingress_host",
    ]
    assert dropped == ["write_todos", "write_file"]

    monkeypatch.delenv("NEEDLE_DENY_TOOLS", raising=False)
    monkeypatch.setenv("NEEDLE_ALLOW_TOOLS", "add_ingress_host,remove_ingress_host")
    compiled2, disabled2, dropped2 = _compile_tools(noisy_tools)
    assert not disabled2
    assert [t["name"] for t in compiled2] == ["add_ingress_host", "remove_ingress_host"]
    assert "write_todos" in dropped2
    assert "list_ingress_hosts" in dropped2


def test_all_tools_filtered_returns_clear_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEEDLE_DENY_TOOLS", "write_todos")
    with patch("app.main.engine.complete") as mock_complete:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "needle3",
                "messages": [{"role": "user", "content": "Add ingress"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "write_todos",
                            "description": "Manage todos",
                            "parameters": {"type": "object", "properties": {}},
                        },
                    }
                ],
            },
        )
    mock_complete.assert_not_called()
    assert resp.status_code == 200
    content = resp.json()["choices"][0]["message"]["content"]
    assert "filtered out" in content
    assert "write_todos" in content


def test_compact_system_prompt_truncates_instead_of_dropping(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEEDLE_MAX_SYSTEM_CHARS", "60")
    long_system = (
        "Manage homelab ingress entries for firewalld, UniFi allowlists, "
        "and Technitium SRV records pointing to Caddy."
    )
    compacted = _compact_system_prompt([{"role": "system", "content": long_system}])
    assert compacted.startswith("Manage homelab ingress")
    assert compacted.endswith("...")
    assert len(compacted) <= 60


def test_suppressed_calls_diagnostics_in_fallback() -> None:
    fake_result = {
        "function_calls": [],
        "suppressed_calls": [{"name": "add_ingress_host", "arguments": {}}],
        "confidence": 0.04,
        "reasoning": "'add ingress' missing hostname and upstream.",
        "validation": {"ungrounded": ["add_ingress_host.hostname"]},
    }
    with patch("app.main.engine.complete", return_value=fake_result):
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "needle3",
                "messages": [{"role": "user", "content": "add ingress"}],
                "tools": INGRESS_TOOLS,
            },
        )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    content = choice["message"]["content"]
    assert "No matching tool call found" in content
    assert "suppressed=add_ingress_host" in content
    assert "confidence=0.04" in content
    assert "ungrounded=add_ingress_host.hostname" in content
    assert "missing hostname and upstream" in content
