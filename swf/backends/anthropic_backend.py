"""Anthropic Messages API backend (target model: claude-opus-5-5).

Facts this module relies on (claude-api skill, cached 2026-11-03; anthropic SDK 2.10.0):

- The SDK sends API version 2026-10-21, on which temperature, top_p and top_k return
  HTTP 400 on every model, and the SDK's messages.stream() no longer accepts them. A
  ChatRequest with temperature or top_p set is therefore rejected (set them to None);
  the model samples at the API's fixed defaults.
- Claude Opus 5.5 always thinks ("disabled" returns 400). Depth is set with
  output_config.effort (low|medium|high|xhigh|max; API default "medium"). Thinking text
  is "omitted" (empty strings) by default; display="summarized" returns a summary. The raw
  chain of thought is never returned.
- Max output 128K tokens; such requests must stream (SDK refuses long non-streaming calls),
  so every call streams and keeps only the final message.
- There is no seed parameter: a ChatRequest with a seed is rejected, not silently ignored.
- stop_reason "max_tokens" (and "model_context_window_exceeded") is recorded as
  finish_reason "length", so the pipeline's cut-off check catches it; the raw stop_reason
  is kept in extra. A safety decline is finish_reason "refusal".
- Server-side refusal fallbacks (beta "fallbacks") are NOT enabled: they would let a
  different model write the answer, which breaks "the same model writes, edits and revises".
"""

import logging
import os
import time
from collections.abc import Callable, Sequence
from typing import Any

import anthropic
import httpx2
from anthropic._constants import ANTHROPIC_API_VERSION

from swf.backends.base import (
    DEFAULT_MAX_CONCURRENCY,
    DEFAULT_TIMEOUT_S,
    RetryPolicy,
    call_with_retry,
    is_transient,
    run_concurrently,
)
from swf.types import ChatRequest, ChatResult

logger = logging.getLogger(__name__)

BACKEND_NAME = "anthropic"
API_KEY_ENV = "ANTHROPIC_API_KEY"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
THINKING_DISPLAYS = ("omitted", "summarized")

# Anthropic stop_reason -> pipeline finish_reason. Anything not listed raises.
STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "refusal": "refusal",
}


class AnthropicBackend:
    """Messages API backend.

    Args:
        model: Model id, e.g. "claude-opus-5-5".
        max_output_tokens: Output limit used when ChatRequest.max_tokens is None
            (128_000 for Opus 5.5, see models.py).
        effort: output_config.effort; None = not sent (API default, "medium" on Opus 5.5).
        thinking_display: None = thinking parameter not sent (API default: adaptive,
            display "omitted", i.e. empty thinking text); "summarized" returns a summary.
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
        max_output_tokens: int,
        effort: str | None = None,
        thinking_display: str | None = None,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        retry: RetryPolicy | None = None,
        http_client: httpx2.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_output_tokens < 1:
            raise ValueError(f"max_output_tokens must be positive, got {max_output_tokens}")
        if effort is not None and effort not in EFFORT_LEVELS:
            raise ValueError(f"effort must be one of {EFFORT_LEVELS} or None, got {effort!r}")
        if thinking_display is not None and thinking_display not in THINKING_DISPLAYS:
            raise ValueError(f"thinking_display must be one of {THINKING_DISPLAYS} or None, got {thinking_display!r}")
        api_key = os.environ.get(API_KEY_ENV)
        if not api_key:
            raise RuntimeError(f"environment variable {API_KEY_ENV} is not set")
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.effort = effort
        self.thinking_display = thinking_display
        self.max_concurrency = max_concurrency
        self.retry = retry or RetryPolicy()
        self._sleep = sleep
        self._client = anthropic.Anthropic(
            api_key=api_key,
            timeout=timeout_s,
            max_retries=0,  # our own retry loop logs every retry
            http_client=http_client,
        )

    @staticmethod
    def _is_transient(exc: BaseException) -> bool:
        return is_transient(exc, anthropic.APIStatusError, anthropic.APIConnectionError)

    def build_kwargs(self, req: ChatRequest) -> dict[str, Any]:
        """Map a ChatRequest to messages.stream() keyword arguments (exactly what is sent).

        Raises:
            ValueError: If the request carries a seed (the API has none) or asks for more
                tokens than the model allows.
        """
        if req.seed is not None:
            raise ValueError(f"{req.request_id}: the Anthropic API has no seed parameter; pass seed=None")
        if req.temperature is not None or req.top_p is not None:
            raise ValueError(
                f"{req.request_id}: the Anthropic API rejects temperature/top_p; set both to None in the config"
            )
        unsupported = [
            name
            for name in ("top_k", "min_p", "presence_penalty", "repetition_penalty")
            if getattr(req, name) is not None
        ]
        if unsupported:
            raise ValueError(f"{req.request_id}: not supported by this backend: {unsupported}; leave them unset")
        max_tokens = self.max_output_tokens if req.max_tokens is None else req.max_tokens
        if max_tokens > self.max_output_tokens:
            raise ValueError(
                f"{req.request_id}: max_tokens={max_tokens} exceeds the model limit {self.max_output_tokens}"
            )
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": req.user}],
        }
        if req.system is not None:
            kwargs["system"] = req.system
        if self.thinking_display is not None:
            kwargs["thinking"] = {"type": "adaptive", "display": self.thinking_display}
        if self.effort is not None:
            kwargs["output_config"] = {"effort": self.effort}
        return kwargs

    def _call(self, kwargs: dict[str, Any]) -> Any:
        with self._client.messages.stream(**kwargs) as stream:
            return stream.get_final_message()

    def _one(self, req: ChatRequest) -> ChatResult:
        kwargs = self.build_kwargs(req)
        msg = call_with_retry(
            lambda: self._call(kwargs),
            request_id=req.request_id,
            policy=self.retry,
            transient=self._is_transient,
            sleep=self._sleep,
        )
        return self._to_result(req, kwargs, msg)

    def _to_result(self, req: ChatRequest, kwargs: dict[str, Any], msg: Any) -> ChatResult:
        texts: list[str] = []
        thoughts: list[str] = []
        n_thinking = 0
        n_redacted = 0
        for block in msg.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "thinking":
                n_thinking += 1
                if block.thinking:
                    thoughts.append(block.thinking)
            elif block.type == "redacted_thinking":
                n_redacted += 1
            else:
                raise RuntimeError(f"{req.request_id}: unexpected content block type {block.type!r}")
        if msg.stop_reason not in STOP_REASON_MAP:
            raise RuntimeError(f"{req.request_id}: unexpected stop_reason {msg.stop_reason!r}")
        u = msg.usage
        cache_create = u.cache_creation_input_tokens or 0
        cache_read = u.cache_read_input_tokens or 0
        stop_details = getattr(msg, "stop_details", None)
        sent = {k: v for k, v in kwargs.items() if k not in ("messages", "system")}
        return ChatResult(
            request_id=req.request_id,
            model=msg.model,
            text="".join(texts),
            reasoning="\n\n".join(thoughts) if thoughts else None,
            finish_reason=STOP_REASON_MAP[msg.stop_reason],
            prompt_tokens=u.input_tokens + cache_create + cache_read,
            completion_tokens=u.output_tokens,
            request=req,
            backend=self.name,
            extra={
                "stop_reason_raw": msg.stop_reason,
                "stop_details": stop_details.model_dump() if stop_details is not None else None,
                "sent_params": sent,
                "thinking_display": self.thinking_display,
                "n_thinking_blocks": n_thinking,
                "n_redacted_thinking_blocks": n_redacted,
                "reasoning_is_summary": self.thinking_display == "summarized",
                "usage_input_tokens": u.input_tokens,
                "usage_cache_creation_input_tokens": cache_create,
                "usage_cache_read_input_tokens": cache_read,
                "response_id": msg.id,
                "anthropic_api_version": ANTHROPIC_API_VERSION,
                "sdk_version": anthropic.__version__,
            },
        )

    def generate(self, requests: Sequence[ChatRequest]) -> list[ChatResult]:
        """Run every request (bounded concurrency) and return results in request order."""
        return run_concurrently(requests, self._one, self.max_concurrency)
