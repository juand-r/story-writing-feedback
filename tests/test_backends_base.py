"""Tests for swf/backends/base.py: retry rule and bounded, ordered concurrency."""

import random
import threading
import time

import pytest

from swf.backends.base import BatchGenerationError, RetryPolicy, call_with_retry, run_concurrently
from swf.types import ChatRequest, ChatResult


class Transient(Exception):
    pass


class Fatal(Exception):
    pass


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, Transient)


def _req(i: int) -> ChatRequest:
    return ChatRequest(request_id=f"r{i}", system=None, user=f"u{i}", temperature=1.0, top_p=1.0)


def _result(req: ChatRequest) -> ChatResult:
    return ChatResult(
        request_id=req.request_id,
        model="m",
        text=req.user.upper(),
        reasoning=None,
        finish_reason="stop",
        prompt_tokens=1,
        completion_tokens=1,
        request=req,
        backend="fake",
    )


def test_retry_policy_delays_grow_and_are_capped() -> None:
    p = RetryPolicy(base_delay_s=1.0, max_delay_s=5.0, jitter_fraction=0.0)
    assert [p.delay_s(i) for i in range(5)] == [1.0, 2.0, 4.0, 5.0, 5.0]


def test_retry_policy_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


def test_transient_then_success_is_retried_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    calls = []
    sleeps: list[float] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise Transient("busy")
        return "ok"

    out = call_with_retry(fn, request_id="r1", policy=RetryPolicy(), transient=_is_transient, sleep=sleeps.append)
    assert out == "ok"
    assert len(calls) == 3
    assert len(sleeps) == 2
    retry_logs = [r for r in caplog.records if "transient error" in r.getMessage()]
    assert len(retry_logs) == 2 and all("r1" in r.getMessage() for r in retry_logs)


def test_non_transient_raises_without_retry() -> None:
    calls = []

    def fn() -> str:
        calls.append(1)
        raise Fatal("bad request")

    with pytest.raises(Fatal):
        call_with_retry(fn, request_id="r1", policy=RetryPolicy(), transient=_is_transient, sleep=lambda s: None)
    assert len(calls) == 1


def test_gives_up_after_max_attempts() -> None:
    calls = []

    def fn() -> str:
        calls.append(1)
        raise Transient("still busy")

    with pytest.raises(Transient):
        call_with_retry(
            fn, request_id="r1", policy=RetryPolicy(max_attempts=4), transient=_is_transient, sleep=lambda s: None
        )
    assert len(calls) == 4


def test_results_come_back_in_request_order_and_concurrency_is_bounded() -> None:
    reqs = [_req(i) for i in range(30)]
    rng = random.Random(0)
    delays = {r.request_id: rng.uniform(0.0, 0.02) for r in reqs}
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    def one(r: ChatRequest) -> ChatResult:
        nonlocal in_flight, peak
        with lock:
            in_flight += 1
            peak = max(peak, in_flight)
        time.sleep(delays[r.request_id])
        with lock:
            in_flight -= 1
        return _result(r)

    out = run_concurrently(reqs, one, max_concurrency=4)
    assert [o.request_id for o in out] == [r.request_id for r in reqs]
    assert [o.text for o in out] == [r.user.upper() for r in reqs]
    assert 1 < peak <= 4


def test_duplicate_request_ids_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        run_concurrently([_req(1), _req(1)], _result, max_concurrency=2)


def test_failure_raises_batch_error_with_completed_results() -> None:
    reqs = [_req(i) for i in range(3)]

    def one(r: ChatRequest) -> ChatResult:
        if r.request_id == "r1":
            raise Fatal("boom")
        return _result(r)

    with pytest.raises(BatchGenerationError) as ei:
        run_concurrently(reqs, one, max_concurrency=1)
    err = ei.value
    assert isinstance(err.errors["r1"], Fatal)
    assert "r0" in err.completed
    # r2 is either cancelled before it starts or allowed to finish; never lost.
    assert ("r2" in err.not_run) != ("r2" in err.completed)


def test_empty_batch() -> None:
    assert run_concurrently([], _result, max_concurrency=2) == []
