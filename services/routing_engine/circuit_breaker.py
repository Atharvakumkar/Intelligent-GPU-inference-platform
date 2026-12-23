import time
from enum import StrEnum

from shared.schemas import ModelTier


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class TierCircuitBreaker:
    """Tracks consecutive endpoint failures per tier and temporarily isolates failing tiers."""

    def __init__(self, failure_threshold: int = 3, recovery_timeout_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_timeout_seconds = recovery_timeout_seconds
        self._failure_counts: dict[ModelTier, int] = {}
        self._opened_at: dict[ModelTier, float] = {}

    def get_state(self, tier: ModelTier) -> CircuitState:
        """Return current circuit state for a model tier."""
        opened_time = self._opened_at.get(tier)
        if opened_time is None:
            return CircuitState.CLOSED

        elapsed = time.monotonic() - opened_time
        if elapsed >= self.recovery_timeout_seconds:
            return CircuitState.HALF_OPEN
        return CircuitState.OPEN

    def is_available(self, tier: ModelTier) -> bool:
        """Return True if requests may be routed to this tier."""
        return self.get_state(tier) != CircuitState.OPEN

    def record_success(self, tier: ModelTier) -> None:
        """Reset failure count and close the circuit after a successful call."""
        self._failure_counts[tier] = 0
        self._opened_at.pop(tier, None)

    def record_failure(self, tier: ModelTier) -> CircuitState:
        """Increment failure count and trip the circuit if threshold is reached."""
        count = self._failure_counts.get(tier, 0) + 1
        self._failure_counts[tier] = count
        if count >= self.failure_threshold:
            self._opened_at[tier] = time.monotonic()
            return CircuitState.OPEN
        return CircuitState.CLOSED

    def reset(self) -> None:
        """Reset all circuit states (useful for testing)."""
        self._failure_counts.clear()
        self._opened_at.clear()
