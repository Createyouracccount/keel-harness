"""Deterministic guards: output truncation and per-hook timeouts.

These exist so no single tool result or stuck hook can blow up the context
window or hang the loop.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from typing import Any, Callable, TypeVar

# Default mirrors the source analysis's bash-output cap (30k chars).
DEFAULT_MAX_OUTPUT_CHARS = 30_000

T = TypeVar("T")


def truncate_output(text: str, limit: int = DEFAULT_MAX_OUTPUT_CHARS) -> str:
    """Cap tool output before it reaches the model.

    WHY keep the head and announce the elision: the model must know output was
    cut (so it can re-query more narrowly) rather than treating a truncated
    result as complete.
    """
    if len(text) <= limit:
        return text
    elided = len(text) - limit
    return text[:limit] + f"\n... [output truncated: {elided} characters elided]"


def call_with_timeout(fn: Callable[..., T], timeout_s: float, *args: Any) -> T:
    """Run fn(*args) with a wall-clock timeout; raises TimeoutError.

    WHY a thread per call: Python can't kill a running function. The worker
    thread may linger after timeout (daemonized via shutdown(wait=False)),
    which is the accepted cost of never letting a hook hang the agent loop.
    """
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(fn, *args)
        try:
            return future.result(timeout=timeout_s)
        except FutureTimeoutError:
            raise TimeoutError(f"call timed out after {timeout_s}s") from None
    finally:
        executor.shutdown(wait=False)
