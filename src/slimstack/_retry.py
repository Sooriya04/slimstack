"""Internal retry backoff, jitter, and Retry-After calculation helpers."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from slimstack.models import RetryPolicy


def _compute_backoff(policy: RetryPolicy, retry_index: int) -> float:
    """Compute uncapped-jitter exponential backoff for ``retry_index`` (0-based)."""
    if retry_index < 0:
        raise ValueError("retry_index must be a non-negative integer.")
    if policy.initial_delay == 0.0 or policy.max_delay == 0.0:
        return 0.0
    if policy.backoff_factor == 1.0:
        return min(policy.initial_delay, policy.max_delay)

    try:
        delay = policy.initial_delay * (policy.backoff_factor ** retry_index)
    except OverflowError:
        return policy.max_delay

    if not math.isfinite(delay) or delay >= policy.max_delay:
        return policy.max_delay
    return delay


def _apply_jitter(
    delay: float,
    jitter: float,
    rng: Callable[[], float] | None = None,
) -> float:
    """Apply symmetric bounded jitter ``delay * (1 + jitter * (2 * u - 1))``."""
    if delay <= 0.0 or jitter <= 0.0:
        return max(0.0, delay)
    sample = (rng or random.random)()
    factor = 1.0 + jitter * (2.0 * sample - 1.0)
    return max(0.0, delay * factor)


def _parse_retry_after(
    header_value: str | None,
    now: datetime | None = None,
) -> float | None:
    """Parse an HTTP ``Retry-After`` header (integer seconds or HTTP-date).

    Returns a non-negative delay in seconds, or ``None`` if missing/malformed.
    Valid past HTTP-dates return ``0.0``.
    """
    if header_value is None:
        return None
    raw = header_value.strip()
    if not raw:
        return None

    try:
        seconds = int(raw)
    except ValueError:
        seconds = None

    if seconds is not None:
        return float(seconds) if seconds >= 0 else None

    try:
        parsed = parsedate_to_datetime(raw)
    except (TypeError, ValueError, IndexError, OverflowError):
        return None

    if parsed is None:
        return None

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)

    ref_now = now if now is not None else datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    delta = (parsed.astimezone(timezone.utc) - ref_now.astimezone(timezone.utc)).total_seconds()
    return max(0.0, delta)


def _compute_retry_delay(
    policy: RetryPolicy,
    retry_index: int,
    retry_after: str | None = None,
    *,
    rng: Callable[[], float] | None = None,
    now: datetime | None = None,
) -> float:
    """Compute final retry delay in seconds, honoring jitter, Retry-After, and max_delay."""
    if policy.respect_retry_after and retry_after is not None:
        parsed_ra = _parse_retry_after(retry_after, now=now)
        if parsed_ra is not None:
            return min(policy.max_delay, max(0.0, parsed_ra))

    base = _compute_backoff(policy, retry_index)
    jittered = _apply_jitter(base, policy.jitter, rng=rng)
    return min(policy.max_delay, max(0.0, jittered))
