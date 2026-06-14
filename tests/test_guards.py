"""Pattern 7: truncation and timeout guards."""

from __future__ import annotations

import time

import pytest

from agent_harness.guards import call_with_timeout, truncate_output


def test_truncation_announces_elision():
    text = "x" * 100
    out = truncate_output(text, limit=40)
    assert out.startswith("x" * 40)
    assert "output truncated: 60 characters elided" in out


def test_short_output_untouched():
    assert truncate_output("short", limit=40) == "short"


def test_call_with_timeout_returns_value():
    assert call_with_timeout(lambda a, b: a + b, 1.0, 2, 3) == 5


def test_call_with_timeout_raises():
    with pytest.raises(TimeoutError):
        call_with_timeout(time.sleep, 0.05, 0.5)
