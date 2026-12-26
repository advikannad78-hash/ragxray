"""Outbound HTTP retry and circuit-breaker policy for Aurora webhooks."""

from __future__ import annotations

import random
import time

DEFAULT_BASE_DELAY_SEC = 1.0
DEFAULT_MAX_DELAY_SEC = 300.0
DEFAULT_MAX_ATTEMPTS = 6
CIRCUIT_FAILURE_THRESHOLD = 10
CIRCUIT_COOLDOWN_SEC = 60.0


def compute_backoff_delay(
    attempt: int,
    base_delay: float = DEFAULT_BASE_DELAY_SEC,
    max_delay: float = DEFAULT_MAX_DELAY_SEC,
    jitter: bool = True,
) -> float:
    """Compute exponential backoff delay with optional full jitter.

    Full jitter spreads retry bursts uniformly across ``[0, capped_delay]`` to
    prevent synchronized thundering-herd retries after downstream outages.
    """
    exp = min(max_delay, base_delay * (2 ** max(0, attempt - 1)))
    if not jitter:
        return exp
    return random.uniform(0.0, exp)


class TenantCircuitBreaker:
    """Per-tenant circuit breaker tripping after consecutive outbound failures."""

    def __init__(
        self,
        failure_threshold: int = CIRCUIT_FAILURE_THRESHOLD,
        cooldown_sec: float = CIRCUIT_COOLDOWN_SEC,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def allow_request(self, tenant_id: str, now: float | None = None) -> bool:
        ts = time.monotonic() if now is None else now
        opened = self._opened_at.get(tenant_id)
        if opened is None:
            return True
        if ts - opened >= self.cooldown_sec:
            # Transition to half-open probe
            self._opened_at.pop(tenant_id, None)
            self._failures[tenant_id] = 0
            return True
        return False

    def record_result(self, tenant_id: str, success: bool, now: float | None = None) -> None:
        if success:
            self._failures[tenant_id] = 0
            self._opened_at.pop(tenant_id, None)
            return
        count = self._failures.get(tenant_id, 0) + 1
        self._failures[tenant_id] = count
        if count >= self.failure_threshold:
            self._opened_at[tenant_id] = time.monotonic() if now is None else now
