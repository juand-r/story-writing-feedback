"""Shared pieces of every backend: the Backend protocol, retries and bounded concurrency.

Retry rule (one rule for all backends): only transient failures are retried, i.e.
HTTP 429 (rate limit), HTTP 5xx (server error, including Anthropic's 529 "overloaded"),
and connection failures (connection reset, refused, timed out). Every retry is
logged at WARNING level with the request id, the attempt number and the error.
Everything else (400, 401, 403, 404, 422, a malformed response, a bug) raises at once.
The SDKs' own built-in retries are switched off (max_retries=0) so that this is the
only retry policy and every retry shows up in the log.
"""

import logging
import random
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from swf.types import ChatRequest, ChatResult

logger = logging.getLogger(__name__)

RATE_LIMIT_STATUS = 429
SERVER_ERROR_MIN_STATUS = 500

DEFAULT_MAX_ATTEMPTS = 8
DEFAULT_BASE_DELAY_S = 2.0
DEFAULT_MAX_DELAY_S = 120.0
DEFAULT_JITTER_FRACTION = 0.25

# One hour. A full-length reasoning answer (up to 128K tokens) can take tens of
# minutes; the SDK default (10 minutes) would cut such calls off.
DEFAULT_TIMEOUT_S = 3600.0
DEFAULT_MAX_CONCURRENCY = 8


@runtime_checkable
class Backend(Protocol):
    """Anything that turns ChatRequests into ChatResults, one result per request, in order."""

    name: str

    def generate(self, requests: Sequence[ChatRequest]) -> list[ChatResult]:
        """Run every request and return the results in the same order as the requests."""
        ...


@dataclass(frozen=True)
class RetryPolicy:
    """Exponential backoff for transient errors.

    Attributes:
        max_attempts: Total tries per request, including the first one.
        base_delay_s: Wait before the first retry; doubles on every further retry.
        max_delay_s: Upper bound on a single wait.
        jitter_fraction: Each wait is multiplied by a random factor in [1, 1 + jitter_fraction],
            so that concurrent requests that failed together do not retry together.
    """

    max_attempts: int = DEFAULT_MAX_ATTEMPTS
    base_delay_s: float = DEFAULT_BASE_DELAY_S
    max_delay_s: float = DEFAULT_MAX_DELAY_S
    jitter_fraction: float = DEFAULT_JITTER_FRACTION

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")

    def delay_s(self, retry_index: int) -> float:
        """Wait before retry number `retry_index` (0 = first retry)."""
        base = min(self.base_delay_s * (2**retry_index), self.max_delay_s)
        return base * (1.0 + random.uniform(0.0, self.jitter_fraction))


class BatchGenerationError(RuntimeError):
    """Raised when at least one request of a batch failed.

    The requests that finished are kept in `completed` (request_id -> ChatResult), so that
    the caller can save them before stopping. `errors` maps request_id -> exception.
    Requests that had not started when the first failure happened are not run; their
    ids are in `not_run`.
    """

    def __init__(
        self,
        completed: dict[str, ChatResult],
        errors: dict[str, BaseException],
        not_run: list[str],
    ) -> None:
        self.completed = completed
        self.errors = errors
        self.not_run = not_run
        first_id, first_err = next(iter(errors.items()))
        super().__init__(
            f"{len(errors)} request(s) failed, {len(completed)} completed, {len(not_run)} not run. "
            f"First failure: {first_id}: {type(first_err).__name__}: {first_err}"
        )


def is_transient(exc: BaseException, status_error: type, connection_error: type) -> bool:
    """Decide whether an SDK exception is worth retrying.

    Args:
        exc: The exception raised by the SDK call.
        status_error: The SDK's APIStatusError class (has `.status_code`).
        connection_error: The SDK's APIConnectionError class (timeouts are a subclass).

    Returns:
        True for HTTP 429, HTTP >= 500 and connection failures; False otherwise.
    """
    if isinstance(exc, status_error):
        status = exc.status_code
        return status == RATE_LIMIT_STATUS or status >= SERVER_ERROR_MIN_STATUS
    return isinstance(exc, connection_error)


def call_with_retry[T](
    fn: Callable[[], T],
    *,
    request_id: str,
    policy: RetryPolicy,
    transient: Callable[[BaseException], bool],
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call `fn`, retrying transient failures with exponential backoff.

    Args:
        fn: The call to make. Takes no arguments.
        request_id: Used only in log messages.
        policy: How often and how long to retry.
        transient: Returns True if an exception should be retried.
        sleep: Injected for tests.

    Returns:
        Whatever `fn` returns.

    Raises:
        The last exception, if it is not transient or the attempts are used up.
    """
    for attempt in range(1, policy.max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            if not transient(exc):
                raise
            if attempt == policy.max_attempts:
                logger.error(
                    "request %s: giving up after %d attempts; last error %s: %s",
                    request_id,
                    attempt,
                    type(exc).__name__,
                    exc,
                )
                raise
            delay = policy.delay_s(attempt - 1)
            logger.warning(
                "request %s: transient error on attempt %d/%d (%s: %s); retrying in %.1f s",
                request_id,
                attempt,
                policy.max_attempts,
                type(exc).__name__,
                exc,
                delay,
            )
            sleep(delay)
    raise AssertionError("unreachable: the loop either returns or raises")


def run_concurrently(
    requests: Sequence[ChatRequest],
    one: Callable[[ChatRequest], ChatResult],
    max_concurrency: int,
) -> list[ChatResult]:
    """Run `one` on every request with at most `max_concurrency` in flight.

    Results come back in request order. On the first failure, requests that have not
    started are cancelled, requests already running are allowed to finish, and a
    BatchGenerationError carrying the finished results is raised.

    Args:
        requests: The requests; their request_ids must be unique.
        one: Runs one request (including its retries).
        max_concurrency: Maximum number of requests in flight.

    Returns:
        One ChatResult per request, same order.

    Raises:
        ValueError: If request ids repeat or max_concurrency < 1.
        BatchGenerationError: If any request failed.
    """
    if max_concurrency < 1:
        raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
    ids = [r.request_id for r in requests]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"duplicate request_ids in one batch: {dupes}")
    if not requests:
        return []

    with ThreadPoolExecutor(max_workers=max_concurrency) as pool:
        futures = {pool.submit(one, r): r.request_id for r in requests}
        done, pending = wait(futures, return_when=FIRST_EXCEPTION)
        failed = any(f.exception() is not None for f in done)
        if failed:
            not_run = [futures[f] for f in pending if f.cancel()]
            wait([f for f in pending if not f.cancelled()])
        else:
            not_run = []

    completed: dict[str, ChatResult] = {}
    errors: dict[str, BaseException] = {}
    for fut, rid in futures.items():
        if fut.cancelled():
            continue
        exc = fut.exception()
        if exc is not None:
            errors[rid] = exc
        else:
            completed[rid] = fut.result()
    if errors:
        raise BatchGenerationError(completed, errors, not_run)
    return [completed[rid] for rid in ids]


# Sampling parameters vLLM accepts in the request body but the OpenAI API does not have.
VLLM_BODY_PARAMS = ("top_k", "min_p", "repetition_penalty")


def vllm_extra_body(extra_body: dict[str, Any] | None, sampling: Any) -> dict[str, Any] | None:
    """The request body extras actually sent: the configured extra_body plus every vLLM-only
    sampling parameter that is set on `sampling` (a ChatRequest or a SamplingConfig).

    Raises:
        ValueError: If extra_body already sets one of those parameters (two sources of truth).
    """
    merged = dict(extra_body) if extra_body else {}
    for name in VLLM_BODY_PARAMS:
        value = getattr(sampling, name)
        if value is None:
            continue
        if name in merged:
            raise ValueError(f"{name} is set both in extra_body and in the sampling settings; set it in one place")
        merged[name] = value
    return merged or None
