"""Tests for swf/backends/anthropic_backend.py with a mocked HTTP transport (no network).

The backend always streams, so the fake server answers with server-sent events.
"""

import json
import threading
import time
from collections.abc import Callable

import anthropic
import httpx2
import pytest

from swf.backends import AnthropicBackend, BatchGenerationError, make_backend
from swf.types import ChatRequest

MODEL = "claude-opus-5-5"


def sse_events(
    text_chunks: list[str],
    thinking: str | None = None,
    stop_reason: str = "end_turn",
    output_tokens: int = 50,
) -> list[dict]:
    events: list[dict] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        }
    ]
    idx = 0
    if thinking is not None:
        events += [
            {
                "type": "content_block_start",
                "index": idx,
                "content_block": {"type": "thinking", "thinking": "", "signature": ""},
            },
            {"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": thinking}},
            {"type": "content_block_delta", "index": idx, "delta": {"type": "signature_delta", "signature": "sig"}},
            {"type": "content_block_stop", "index": idx},
        ]
        idx += 1
    events.append({"type": "content_block_start", "index": idx, "content_block": {"type": "text", "text": ""}})
    events += [
        {"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": c}} for c in text_chunks
    ]
    events += [
        {"type": "content_block_stop", "index": idx},
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": output_tokens},
        },
        {"type": "message_stop"},
    ]
    return events


def sse_response(events: list[dict]) -> httpx2.Response:
    body = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


class Server:
    """Fake /v1/messages endpoint; records request bodies and headers."""

    def __init__(self, answer: Callable[[dict], httpx2.Response]) -> None:
        self.answer = answer
        self.bodies: list[dict] = []
        self.versions: list[str | None] = []
        self.lock = threading.Lock()

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        assert request.url.path == "/v1/messages"
        body = json.loads(request.content)
        with self.lock:
            self.bodies.append(body)
            self.versions.append(request.headers.get("anthropic-version"))
        return self.answer(body)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


def backend(server: Server, **kw: object) -> AnthropicBackend:
    args = {
        "model": MODEL,
        "max_output_tokens": 128_000,
        "http_client": httpx2.Client(transport=httpx2.MockTransport(server)),
        "sleep": lambda s: None,
    }
    args.update(kw)
    return AnthropicBackend(**args)


def req(i: int = 0, **kw: object) -> ChatRequest:
    args = {
        "request_id": f"story{i}|claude|draft",
        "system": "SYS",
        "user": f"USER {i}",
        "temperature": None,
        "top_p": None,
    }
    args.update(kw)
    return ChatRequest(**args)


# ---------------------------------------------------------------- request mapping
def test_request_mapping_full_limit_no_sampling() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    [res] = backend(server, effort="high", thinking_display="summarized").generate([req()])
    [body] = server.bodies
    assert body["model"] == MODEL
    assert body["max_tokens"] == 128_000
    assert body["system"] == "SYS"
    assert body["messages"] == [{"role": "user", "content": "USER 0"}]
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "high"}
    assert body["stream"] is True
    for p in ("temperature", "top_p", "top_k", "seed", "fallbacks"):
        assert p not in body
    assert server.versions == ["2026-10-21"]
    assert "temperature" not in res.extra["sent_params"]


def test_temperature_or_top_p_is_rejected_not_dropped() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    b = backend(server)
    for bad in ({"temperature": 1.2}, {"top_p": 0.95}):
        with pytest.raises(ValueError, match="rejects temperature"):
            b.build_kwargs(req(**bad))
    assert server.bodies == []


def test_defaults_send_no_thinking_or_effort() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    backend(server).generate([req(system=None)])
    [body] = server.bodies
    assert "thinking" not in body and "output_config" not in body and "system" not in body


def test_make_backend_uses_registered_limit() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    b = make_backend(MODEL, http_client=httpx2.Client(transport=httpx2.MockTransport(server)))
    b.generate([req()])
    assert server.bodies[0]["max_tokens"] == 128_000


def test_seed_is_rejected_not_ignored() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    with pytest.raises(BatchGenerationError) as ei:
        backend(server).generate([req(seed=7)])
    assert isinstance(ei.value.errors[req().request_id], ValueError)
    assert server.bodies == []


def test_bad_effort_rejected() -> None:
    with pytest.raises(ValueError):
        backend(Server(lambda b: sse_response(sse_events(["x"]))), effort="extreme")


# ---------------------------------------------------------------- order under concurrency
def test_results_in_request_order_under_concurrency() -> None:
    def answer(body: dict) -> httpx2.Response:
        i = int(body["messages"][0]["content"].split()[-1])
        time.sleep(0.002 * ((i * 3) % 4))
        return sse_response(sse_events([f"story {i}"]))

    reqs = [req(i) for i in range(16)]
    out = backend(Server(answer), max_concurrency=5).generate(reqs)
    assert [r.request_id for r in out] == [r.request_id for r in reqs]
    assert [r.text for r in out] == [f"story {i}" for i in range(16)]


# ---------------------------------------------------------------- retries
def test_retry_on_429_then_success(caplog: pytest.LogCaptureFixture) -> None:
    n = {"calls": 0}

    def answer(body: dict) -> httpx2.Response:
        n["calls"] += 1
        if n["calls"] == 1:
            return httpx2.Response(
                429, json={"type": "error", "error": {"type": "rate_limit_error", "message": "slow"}}
            )
        return sse_response(sse_events(["ok"]))

    [res] = backend(Server(answer)).generate([req()])
    assert res.text == "ok" and n["calls"] == 2
    assert any("transient error" in r.getMessage() for r in caplog.records)


def test_retry_on_529_overloaded() -> None:
    n = {"calls": 0}

    def answer(body: dict) -> httpx2.Response:
        n["calls"] += 1
        if n["calls"] == 1:
            return httpx2.Response(
                529, json={"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}
            )
        return sse_response(sse_events(["ok"]))

    [res] = backend(Server(answer)).generate([req()])
    assert res.text == "ok" and n["calls"] == 2


def test_no_retry_on_400() -> None:
    n = {"calls": 0}

    def answer(body: dict) -> httpx2.Response:
        n["calls"] += 1
        return httpx2.Response(
            400, json={"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}
        )

    with pytest.raises(BatchGenerationError) as ei:
        backend(Server(answer)).generate([req()])
    assert n["calls"] == 1
    assert isinstance(ei.value.errors[req().request_id], anthropic.BadRequestError)


# ---------------------------------------------------------------- results
def test_max_tokens_stop_becomes_length() -> None:
    server = Server(lambda body: sse_response(sse_events(["Once ", "upon"], stop_reason="max_tokens")))
    [res] = backend(server).generate([req()])
    assert res.finish_reason == "length"
    assert res.extra["stop_reason_raw"] == "max_tokens"
    assert res.text == "Once upon"


def test_end_turn_becomes_stop_and_refusal_kept() -> None:
    [ok] = backend(Server(lambda b: sse_response(sse_events(["x"])))).generate([req()])
    assert ok.finish_reason == "stop"
    [ref] = backend(Server(lambda b: sse_response(sse_events([""], stop_reason="refusal")))).generate([req()])
    assert ref.finish_reason == "refusal"


def test_thinking_captured_separately() -> None:
    server = Server(lambda body: sse_response(sse_events(["The story."], thinking="Plan: a twist.")))
    [res] = backend(server, thinking_display="summarized").generate([req()])
    assert res.reasoning == "Plan: a twist."
    assert res.text == "The story."
    assert res.extra["n_thinking_blocks"] == 1 and res.extra["reasoning_is_summary"] is True
    assert res.prompt_tokens == 10 and res.completion_tokens == 50


def test_omitted_thinking_gives_none() -> None:
    server = Server(lambda body: sse_response(sse_events(["The story."], thinking="")))
    [res] = backend(server).generate([req()])
    assert res.reasoning is None
    assert res.extra["n_thinking_blocks"] == 1


def test_new_sampling_parameters_are_rejected() -> None:
    server = Server(lambda body: sse_response(sse_events(["ok"])))
    b = backend(server)
    for bad in ({"top_k": 20}, {"min_p": 0.0}, {"presence_penalty": 1.5}, {"repetition_penalty": 1.0}):
        with pytest.raises(ValueError, match="not supported"):
            b.build_kwargs(req(**bad))
    assert server.bodies == []
