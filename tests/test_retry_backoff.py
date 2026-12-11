"""Focused unit tests for the internal retry backoff engine (Phase 5A.3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from email.utils import format_datetime

import pytest

from slimstack._retry import (
    _apply_jitter,
    _compute_backoff,
    _compute_retry_delay,
    _parse_retry_after,
)
from slimstack.models import RetryPolicy


def test_exponential_backoff_progression_and_cap() -> None:
    policy = RetryPolicy(
        max_attempts=6,
        initial_delay=0.5,
        max_delay=5.0,
        backoff_factor=2.0,
        jitter=0.0,
    )
    assert _compute_backoff(policy, 0) == 0.5
    assert _compute_backoff(policy, 1) == 1.0
    assert _compute_backoff(policy, 2) == 2.0
    assert _compute_backoff(policy, 3) == 4.0
    assert _compute_backoff(policy, 4) == 5.0
    assert _compute_backoff(policy, 5) == 5.0


def test_exponential_backoff_zero_initial_and_large_index() -> None:
    zero_policy = RetryPolicy(initial_delay=0.0, max_delay=10.0, jitter=0.0)
    assert _compute_backoff(zero_policy, 0) == 0.0
    assert _compute_backoff(zero_policy, 10) == 0.0

    large_policy = RetryPolicy(initial_delay=1.0, max_delay=30.0, backoff_factor=2.0)
    assert _compute_backoff(large_policy, 10_000) == 30.0

    with pytest.raises(ValueError, match="non-negative"):
        _compute_backoff(large_policy, -1)


def test_jitter_boundaries_and_determinism() -> None:
    policy = RetryPolicy(initial_delay=2.0, max_delay=2.5, jitter=0.25)

    # Zero jitter is deterministic
    assert _apply_jitter(2.0, 0.0, rng=lambda: 0.99) == 2.0

    # Minimum jitter bound (u=0.0 -> delay * (1 - 0.25) = 1.5)
    assert _compute_retry_delay(policy, 0, rng=lambda: 0.0) == pytest.approx(1.5)

    # Midpoint jitter (u=0.5 -> delay * 1.0 = 2.0)
    assert _compute_retry_delay(policy, 0, rng=lambda: 0.5) == pytest.approx(2.0)

    # Maximum jitter bound (u=1.0 -> 2.0 * 1.25 = 2.5, capped at max_delay=2.5)
    assert _compute_retry_delay(policy, 0, rng=lambda: 1.0) == pytest.approx(2.5)

    # Capped even when jittered value would exceed max_delay
    tight_policy = RetryPolicy(initial_delay=2.4, max_delay=2.5, jitter=0.5)
    assert _compute_retry_delay(tight_policy, 0, rng=lambda: 1.0) == 2.5

    # Non-negative even with jitter=1.0 and u=0.0
    full_jitter = RetryPolicy(initial_delay=2.0, max_delay=10.0, jitter=1.0)
    assert _compute_retry_delay(full_jitter, 0, rng=lambda: 0.0) == 0.0


def test_retry_after_parsing_variants() -> None:
    now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)

    # Integer seconds
    assert _parse_retry_after("12", now=now) == 12.0
    assert _parse_retry_after(" 0 ", now=now) == 0.0

    # Valid future HTTP-date
    future = now + timedelta(seconds=15)
    assert _parse_retry_after(format_datetime(future, usegmt=True), now=now) == pytest.approx(15.0)

    # Past HTTP-date clamps to 0.0
    past = now - timedelta(seconds=10)
    assert _parse_retry_after(format_datetime(past, usegmt=True), now=now) == 0.0

    # Missing or malformed values return None (never silently 0)
    assert _parse_retry_after(None, now=now) is None
    assert _parse_retry_after("", now=now) is None
    assert _parse_retry_after("-3", now=now) is None
    assert _parse_retry_after("not-a-date", now=now) is None


def test_retry_after_integration_with_respect_flag_and_max_delay() -> None:
    now = datetime(2026, 12, 11, 12, 0, 0, tzinfo=timezone.utc)
    policy = RetryPolicy(
        initial_delay=1.0,
        max_delay=10.0,
        jitter=0.0,
        respect_retry_after=True,
    )

    # Honors integer Retry-After within max_delay
    assert _compute_retry_delay(policy, 0, retry_after="4", now=now) == 4.0

    # Caps Retry-After at max_delay
    assert _compute_retry_delay(policy, 0, retry_after="60", now=now) == 10.0

    # Malformed Retry-After falls back to calculated backoff
    assert _compute_retry_delay(policy, 1, retry_after="garbage", now=now) == 2.0

    # Missing Retry-After falls back to calculated backoff
    assert _compute_retry_delay(policy, 1, retry_after=None, now=now) == 2.0

    # respect_retry_after=False ignores valid Retry-After and uses backoff
    ignored_policy = RetryPolicy(
        initial_delay=1.0,
        max_delay=10.0,
        jitter=0.0,
        respect_retry_after=False,
    )
    assert _compute_retry_delay(ignored_policy, 0, retry_after="8", now=now) == 1.0
