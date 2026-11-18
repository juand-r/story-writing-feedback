"""Tests for swf/backends/openai_compatible.py with a mocked HTTP transport (no network)."""

import json
import threading
import time
from collections.abc import Callable

import httpx2
import openai
import pytest

from swf.backends import BatchGenerationError, OpenAICompatibleBackend, ThinkingInTextError, make_backend
from swf.backends.base import RetryPolicy
from swf.types import ChatRequest

VLLM_URL = "http://vllm.test/v1"
MODEL = "Qwen/Qwen3.8-27B"
MAX_MODEL_LEN = 32768


def models_response(model: str = MODEL, max_model_len: int | None = MAX_MODEL_LEN) -> httpx2.Response:
    entry = {"id": model, "object": "model", "created": 0, "owned_by": "vllm", "root": f"/weights/{model}"}
    if max_model_len is not None:
        entry["max_model_len"] = max_model_len
    return httpx2.Response(200, json={"object": "list", "data": [entry]})


def chat_response(
    content: str | None = "answer",
    finish_reason: str = "stop",
    model: str = MODEL,
    **message_extra: object,
) -> httpx2.Response:
    message = {"role": "assistant", "content": content, **message_extra}
    return httpx2.Response(
        200,
        json={
            "id": "cmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": model,
            "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
        },
    )


class Server:
    """A fake server: records every chat request body and answers with `chat`."""

    def __init__(self, chat: Callable[[dict], httpx2.Response], models: httpx2.Response | None = None) -> None:
        self.chat = chat
        self.models = models or models_response()
        self.bodies: list[dict] = []
        self.lock = threading.Lock()

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.url.path.endswith("/models"):
            return self.models
        assert request.url.path.endswith("/chat/completions")
        body = json.loads(request.content)
        with self.lock:
            self.bodies.append(body)
        return self.chat(body)


def vllm_backend(server: Server, **kw: object) -> OpenAICompatibleBackend:
    args = {
        "model": MODEL,
        "base_url": VLLM_URL,
        "max_output_tokens": None,
        "api_key_env": None,
        "http_client": httpx2.Client(transport=httpx2.MockTransport(server)),
        "sleep": lambda s: None,
    }
    args.update(kw)
    return OpenAICompatibleBackend(**args)


def req(i: int = 0, **kw: object) -> ChatRequest:
    args = {"request_id": f"story{i}|m|draft", "system": "SYS", "user": f"USER {i}", "temperature": 0.7, "top_p": 0.8}
    args.update(kw)
    return ChatRequest(**args)


# ---------------------------------------------------------------- request mapping
def test_vllm_request_mapping_omits_max_tokens_and_sends_sampling() -> None:
    server = Server(lambda body: chat_response())
    b = vllm_backend(server, extra_body={"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20})
    [res] = b.generate([req(seed=1234)])
    [body] = server.bodies
    assert body["model"] == MODEL
    assert body["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER 0"}]
    assert body["temperature"] == 0.7 and body["top_p"] == 0.8 and body["seed"] == 1234 and body["n"] == 1
    assert "max_tokens" not in body and "max_completion_tokens" not in body  # vLLM fills in the full limit
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["top_k"] == 20
    assert res.extra["server_max_model_len"] == MAX_MODEL_LEN
    assert res.extra["sent_params"]["temperature"] == 0.7
    assert res.prompt_tokens == 11 and res.completion_tokens == 22
    assert res.backend == "openai_compatible" and res.model == MODEL and res.text == "answer"


def test_no_system_message_when_system_is_none() -> None:
    server = Server(lambda body: chat_response())
    vllm_backend(server).generate([req(system=None)])
    assert server.bodies[0]["messages"] == [{"role": "user", "content": "USER 0"}]


def test_openai_mode_sends_full_limit_and_no_sampling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    server = Server(
        lambda body: chat_response(model="gpt-5.5-2026-04-23"), models=models_response("gpt-5.5-2026-04-23", None)
    )
    b = make_backend(
        "gpt-5.5-2026-04-23",
        reasoning_effort="high",
        base_url="http://openai.test/v1",
        http_client=httpx2.Client(transport=httpx2.MockTransport(server)),
    )
    [res] = b.generate([req(temperature=None, top_p=None)])
    [body] = server.bodies
    assert body["max_completion_tokens"] == 128_000
    assert body["reasoning_effort"] == "high"
    assert "temperature" not in body and "top_p" not in body and "seed" not in body
    assert res.reasoning is None  # Chat Completions returns no reasoning text


def test_explicit_max_tokens_is_sent_and_checked() -> None:
    server = Server(lambda body: chat_response())
    vllm_backend(server).generate([req(max_tokens=500)])
    assert server.bodies[0]["max_completion_tokens"] == 500
    b = vllm_backend(server, max_output_tokens=1000)
    with pytest.raises(ValueError, match="exceeds"):
        b.build_kwargs(req(max_tokens=2000))


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        OpenAICompatibleBackend(model="x", max_output_tokens=10)


def test_full_limit_needs_server_max_model_len() -> None:
    server = Server(lambda body: chat_response(), models=models_response(max_model_len=None))
    with pytest.raises(BatchGenerationError) as ei:
        vllm_backend(server).generate([req()])
    assert isinstance(ei.value.errors[req().request_id], RuntimeError)
    assert server.bodies == []  # nothing was generated


def test_model_not_served_raises() -> None:
    server = Server(lambda body: chat_response(), models=models_response(model="other/model"))
    with pytest.raises(BatchGenerationError, match="does not serve"):
        vllm_backend(server).generate([req()])


# ---------------------------------------------------------------- order under concurrency
def test_results_in_request_order_under_concurrency() -> None:
    def chat(body: dict) -> httpx2.Response:
        i = int(body["messages"][-1]["content"].split()[-1])
        time.sleep(0.002 * ((i * 7) % 5))  # later requests often finish first
        return chat_response(content=f"answer {i}")

    server = Server(chat)
    reqs = [req(i) for i in range(25)]
    out = vllm_backend(server, max_concurrency=6).generate(reqs)
    assert [r.request_id for r in out] == [r.request_id for r in reqs]
    assert [r.text for r in out] == [f"answer {i}" for i in range(25)]
    assert [r.request for r in out] == reqs


# ---------------------------------------------------------------- retries
def test_retry_on_429_then_success(caplog: pytest.LogCaptureFixture) -> None:
    n = {"calls": 0}

    def chat(body: dict) -> httpx2.Response:
        n["calls"] += 1
        if n["calls"] == 1:
            return httpx2.Response(429, json={"error": {"message": "slow down"}})
        return chat_response()

    sleeps: list[float] = []
    [res] = vllm_backend(Server(chat), sleep=sleeps.append).generate([req()])
    assert res.text == "answer"
    assert n["calls"] == 2 and len(sleeps) == 1
    assert any("transient error" in r.getMessage() and "RateLimitError" in r.getMessage() for r in caplog.records)


def test_retry_on_5xx_and_connection_error() -> None:
    n = {"calls": 0}

    def chat(body: dict) -> httpx2.Response:
        n["calls"] += 1
        if n["calls"] == 1:
            return httpx2.Response(503, json={"error": {"message": "unavailable"}})
        if n["calls"] == 2:
            raise httpx2.ConnectError("connection reset by peer")
        return chat_response()

    [res] = vllm_backend(Server(chat)).generate([req()])
    assert res.text == "answer" and n["calls"] == 3


def test_no_retry_on_400() -> None:
    n = {"calls": 0}

    def chat(body: dict) -> httpx2.Response:
        n["calls"] += 1
        return httpx2.Response(400, json={"error": {"message": "temperature not supported"}})

    with pytest.raises(BatchGenerationError) as ei:
        vllm_backend(Server(chat)).generate([req()])
    assert n["calls"] == 1
    assert isinstance(ei.value.errors[req().request_id], openai.BadRequestError)


def test_gives_up_after_max_attempts() -> None:
    n = {"calls": 0}

    def chat(body: dict) -> httpx2.Response:
        n["calls"] += 1
        return httpx2.Response(500, json={"error": {"message": "boom"}})

    with pytest.raises(BatchGenerationError):
        vllm_backend(Server(chat), retry=RetryPolicy(max_attempts=3)).generate([req()])
    assert n["calls"] == 3


# ---------------------------------------------------------------- results
def test_finish_reason_length_preserved() -> None:
    [res] = vllm_backend(Server(lambda body: chat_response(finish_reason="length"))).generate([req()])
    assert res.finish_reason == "length"


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_reasoning_captured(field: str) -> None:
    server = Server(lambda body: chat_response(content="final story", **{field: "let me think"}))
    [res] = vllm_backend(server).generate([req()])
    assert res.reasoning == "let me think"
    assert res.text == "final story"
    assert res.extra["reasoning_field"] == field


def test_cut_off_while_thinking_gives_empty_text_and_length() -> None:
    server = Server(lambda body: chat_response(content=None, finish_reason="length", reasoning="still thinking..."))
    [res] = vllm_backend(server).generate([req()])
    assert res.text == "" and res.extra["content_was_null"] is True
    assert res.finish_reason == "length" and res.reasoning == "still thinking..."


def test_think_tags_in_text_without_parser_raise() -> None:
    server = Server(lambda body: chat_response(content="<think>hmm</think>\n\nstory"))
    with pytest.raises(BatchGenerationError) as ei:
        vllm_backend(server).generate([req()])
    assert isinstance(ei.value.errors[req().request_id], ThinkingInTextError)


# ------------------------------------------- Qwen's recommended settings (added 2026-11-18)
QWEN_REC = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5,
    "repetition_penalty": 1.0,
}


def test_vllm_sends_top_k_min_p_repetition_in_body_and_presence_penalty() -> None:
    server = Server(lambda body: chat_response())
    b = vllm_backend(server, extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    [res] = b.generate([req(seed=1, **QWEN_REC)])
    [body] = server.bodies
    assert body["temperature"] == 0.7 and body["top_p"] == 0.8 and body["presence_penalty"] == 1.5
    assert body["top_k"] == 20 and body["min_p"] == 0.0 and body["repetition_penalty"] == 1.0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    sent = res.extra["sent_params"]
    assert sent["presence_penalty"] == 1.5
    assert sent["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False},
        "top_k": 20,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
    }
    # min_p = 0.0 is a real value and is sent, not dropped as "unset".
    assert "min_p" in body


def test_unset_new_parameters_are_not_sent() -> None:
    server = Server(lambda body: chat_response())
    vllm_backend(server).generate([req()])
    [body] = server.bodies
    for name in ("top_k", "min_p", "presence_penalty", "repetition_penalty", "extra_body"):
        assert name not in body


def test_top_k_in_both_extra_body_and_request_is_refused() -> None:
    server = Server(lambda body: chat_response())
    b = vllm_backend(server, extra_body={"top_k": 20})
    with pytest.raises(ValueError, match="set it in one place"):
        b.build_kwargs(req(top_k=20))


def test_vllm_only_parameters_refused_for_openai_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    b = OpenAICompatibleBackend(model="gpt-5.5", max_output_tokens=128_000)
    for bad in ({"top_k": 20}, {"presence_penalty": 1.5}):
        with pytest.raises(ValueError, match="vLLM servers only"):
            b.build_kwargs(req(**bad))
