"""One Chat Completions client for a local vLLM server and for the OpenAI API.

The same code talks to both; only `base_url`, the API key and a few options differ:

- vLLM: base_url="http://localhost:8000/v1", api_key_env=None, max_output_tokens=None.
  With max_output_tokens=None the request omits max_tokens, and vLLM then allows
  max_model_len - prompt_length output tokens (vllm/entrypoints/utils.py get_max_tokens).
  The backend asks the server (GET /v1/models) for max_model_len and records it; if the
  server does not report one (i.e. it is not vLLM) it refuses to run.
- OpenAI: base_url=None (the SDK default), api_key_env="OPENAI_API_KEY",
  max_output_tokens=128_000 for GPT-5.5 (see models.py).

Reasoning text: vLLM's reasoning parsers put it in `message.reasoning` (vLLM 0.17.1 and
0.19.0; older versions used `reasoning_content`). The OpenAI Chat Completions API does not
return reasoning text, so `ChatResult.reasoning` is None there and only the reasoning token
count is recorded in `extra["reasoning_tokens"]`.
"""

import logging
import os
import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import httpx2
import openai

from swf.backends.base import (
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_TIMEOUT_S,
    VLLM_BODY_PARAMS,
    RetryPolicy,
    call_with_retry,
    is_transient,
    run_concurrently,
    vllm_extra_body,
)
from swf.types import ChatRequest, ChatResult

logger = logging.getLogger(__name__)

BACKEND_NAME = "openai_compatible"
NO_AUTH_API_KEY = "EMPTY"  # vLLM started without --api-key accepts any key
REASONING_FIELDS = ("reasoning", "reasoning_content")  # vLLM >= 0.10 / older vLLM
THINK_MARKERS = ("<think>", "</think>")


class ThinkingInTextError(RuntimeError):
    """The answer text contains thinking tags: the server is missing --reasoning-parser."""


class OpenAICompatibleBackend:
    """Chat Completions backend for vLLM servers and the OpenAI API.

    Args:
        model: Model id sent in every request (for vLLM: the --served-model-name).
        max_output_tokens: Output limit used when ChatRequest.max_tokens is None. None is
            allowed only for a vLLM server (see module docstring).
        base_url: API root, e.g. "http://localhost:8000/v1". None = OpenAI's default.
        api_key_env: Environment variable holding the API key. None = no key (local vLLM).
        reasoning_effort: Sent as `reasoning_effort` if not None (OpenAI reasoning models).
        extra_body: Extra JSON fields sent with every request, e.g.
            {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 20} for vLLM.
        revision: Model weights revision (commit hash) to record with each result.
        max_concurrency: Maximum requests in flight.
        timeout_s: Per-request HTTP timeout.
        retry: Retry policy for transient errors.
        http_client: Injected for tests (an httpx2.Client with a mock transport).
        sleep: Injected for tests.
    """

    name = BACKEND_NAME

    def __init__(
        self,
        *,
        model: str,
        max_output_tokens: int | None,
        base_url: str | None = None,
        api_key_env: str | None = "OPENAI_API_KEY",
        reasoning_effort: str | None = None,
        extra_body: dict[str, Any] | None = None,
        revision: str | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        retry: RetryPolicy | None = None,
        http_client: httpx2.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be positive or None, got {max_output_tokens}")
        if api_key_env is None:
            api_key = NO_AUTH_API_KEY
        else:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise RuntimeError(f"environment variable {api_key_env} is not set")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.base_url = base_url
        self.reasoning_effort = reasoning_effort
        self.extra_body = dict(extra_body) if extra_body else None
        self.revision = revision
        self.max_concurrency = max_concurrency
        self.retry = retry or RetryPolicy()
        self._sleep = sleep
        self._client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_s,
            max_retries=0,  # our own retry loop logs every retry
            http_client=http_client,
        )
        self._server_info: dict[str, Any] | None = None
        self._server_info_lock = threading.Lock()

    # ------------------------------------------------------------------ server info
    def server_info(self) -> dict[str, Any]:
        """What the server says about the model (GET /v1/models), fetched once.

        Returns:
            {"max_model_len": int | None, "root": str | None, "owned_by": str | None}.

        Raises:
            RuntimeError: If the server does not serve `self.model`, or if
                max_output_tokens is None and the server reports no max_model_len.
        """
        with self._server_info_lock:
            if self._server_info is None:
                self._server_info = self._fetch_server_info()
            return self._server_info

    def _fetch_server_info(self) -> dict[str, Any]:
        page = call_with_retry(
            lambda: self._client.models.list(),
            request_id="GET /models",
            policy=self.retry,
            transient=self._is_transient,
            sleep=self._sleep,
        )
        entries = {m.id: m for m in page.data}
        if self.model not in entries:
            raise RuntimeError(f"server at {self.base_url} does not serve {self.model!r}; it serves {sorted(entries)}")
        extra = entries[self.model].model_extra or {}
        info = {
            "max_model_len": extra.get("max_model_len"),
            "root": extra.get("root"),
            "owned_by": entries[self.model].owned_by,
        }
        if self.max_output_tokens is None and info["max_model_len"] is None:
            raise RuntimeError(
                f"max_output_tokens=None needs a vLLM server that reports max_model_len; {self.base_url} does not. "
                "Pass the model's output limit explicitly."
            )
        return info

    # ------------------------------------------------------------------ requests
    @staticmethod
    def _is_transient(exc: BaseException) -> bool:
        return is_transient(exc, openai.APIStatusError, openai.APIConnectionError)

    def build_kwargs(self, req: ChatRequest) -> dict[str, Any]:
        """Map a ChatRequest to Chat Completions keyword arguments (exactly what is sent)."""
        messages: list[dict[str, str]] = []
        if req.system is not None:
            messages.append({"role": "system", "content": req.system})
        messages.append({"role": "user", "content": req.user})
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages, "n": 1}
        # temperature/top_p are sent only when set; None leaves the provider's default.
        if req.temperature is not None:
            kwargs["temperature"] = req.temperature
        if req.top_p is not None:
            kwargs["top_p"] = req.top_p
        if req.presence_penalty is not None:
            kwargs["presence_penalty"] = req.presence_penalty
        # Only open models (vLLM) use these here; refuse them for the OpenAI API so a config
        # mistake cannot change GPT-5.5's settings (its design is: API defaults).
        vllm_only = [name for name in (*VLLM_BODY_PARAMS, "presence_penalty") if getattr(req, name) is not None]
        if vllm_only and self.base_url is None:
            raise ValueError(f"{req.request_id}: {vllm_only} are for vLLM servers only, not the OpenAI API")
        if req.seed is not None:
            kwargs["seed"] = req.seed
        if req.max_tokens is not None:
            if self.max_output_tokens is not None and req.max_tokens > self.max_output_tokens:
                raise ValueError(
                    f"{req.request_id}: max_tokens={req.max_tokens} exceeds the model limit {self.max_output_tokens}"
                )
            kwargs["max_completion_tokens"] = req.max_tokens
        elif self.max_output_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_output_tokens
        # else: omitted on purpose; vLLM fills in max_model_len - prompt_length.
        if self.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.reasoning_effort
        extra_body = vllm_extra_body(self.extra_body, req)
        if extra_body:
            kwargs["extra_body"] = extra_body
        return kwargs

    def _one(self, req: ChatRequest) -> ChatResult:
        server = self.server_info()
        kwargs = self.build_kwargs(req)
        resp = call_with_retry(
            lambda: self._client.chat.completions.create(**kwargs),
            request_id=req.request_id,
            policy=self.retry,
            transient=self._is_transient,
            sleep=self._sleep,
        )
        return self._to_result(req, kwargs, resp, server)

    def _to_result(self, req: ChatRequest, kwargs: dict[str, Any], resp: Any, server: dict[str, Any]) -> ChatResult:
        if len(resp.choices) != 1:
            raise RuntimeError(f"{req.request_id}: expected 1 choice, got {len(resp.choices)}")
        choice = resp.choices[0]
        if choice.finish_reason is None:
            raise RuntimeError(f"{req.request_id}: response has no finish_reason")
        if resp.usage is None:
            raise RuntimeError(f"{req.request_id}: response has no usage block")
        msg = choice.message
        msg_extra = msg.model_extra or {}
        found = {f: msg_extra[f] for f in REASONING_FIELDS if msg_extra.get(f) is not None}
        if len(set(found.values())) > 1:
            raise RuntimeError(f"{req.request_id}: reasoning fields disagree: {sorted(found)}")
        reasoning = next(iter(found.values()), None)
        text = msg.content if msg.content is not None else ""
        if reasoning is None and any(m in text for m in THINK_MARKERS):
            raise ThinkingInTextError(
                f"{req.request_id}: answer contains {THINK_MARKERS} but no reasoning field; "
                "start the vLLM server with the model's --reasoning-parser"
            )
        details = getattr(resp.usage, "completion_tokens_details", None)
        sent = {k: v for k, v in kwargs.items() if k != "messages"}
        return ChatResult(
            request_id=req.request_id,
            model=resp.model,
            text=text,
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            prompt_tokens=resp.usage.prompt_tokens,
            completion_tokens=resp.usage.completion_tokens,
            request=req,
            backend=self.name,
            extra={
                "base_url": self.base_url,
                "revision": self.revision,
                "sent_params": sent,
                "server_max_model_len": server["max_model_len"],
                "server_model_root": server["root"],
                "response_id": resp.id,
                "system_fingerprint": resp.system_fingerprint,
                "reasoning_field": next(iter(found), None),
                "reasoning_tokens": getattr(details, "reasoning_tokens", None) if details else None,
                "content_was_null": msg.content is None,
            },
        )

    def generate(self, requests: Sequence[ChatRequest]) -> list[ChatResult]:
        """Run every request (bounded concurrency) and return results in request order."""
        return run_concurrently(requests, self._one, self.max_concurrency)
