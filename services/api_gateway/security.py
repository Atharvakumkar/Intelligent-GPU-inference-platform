import secrets
import time
from collections import defaultdict, deque
from typing import Annotated

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from shared.config import Settings, get_settings

bearer_scheme = HTTPBearer(auto_error=False)


class SlidingWindowRateLimiter:
    """In-memory per-API-key sliding-window rate limiter (upgraded to Redis in Phase 6)."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._requests: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, client_key: str, max_requests: int) -> tuple[bool, int]:
        """Record a request if under limit; returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        timestamps = self._requests[client_key]

        while timestamps and timestamps[0] <= cutoff:
            timestamps.popleft()

        if len(timestamps) >= max_requests:
            retry_after = max(1, int(self.window_seconds - (now - timestamps[0])) + 1)
            return False, retry_after

        timestamps.append(now)
        return True, 0

    def reset(self) -> None:
        """Clear all tracked request windows (used in unit tests)."""
        self._requests.clear()


rate_limiter = SlidingWindowRateLimiter(window_seconds=60)


def _is_valid_api_key(candidate: str, valid_keys: set[str]) -> bool:
    return any(secrets.compare_digest(candidate, valid_key) for valid_key in valid_keys)


def verify_api_key_and_rate_limit(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer_scheme)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> str:
    """Validate Bearer API key and enforce per-key rate limits."""
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide 'Authorization: Bearer <API_KEY>'.",
        )

    api_key = credentials.credentials
    if not _is_valid_api_key(api_key, settings.api_key_set):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    allowed, retry_after = rate_limiter.check_and_record(
        client_key=api_key,
        max_requests=settings.rate_limit_requests_per_minute,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )

    return api_key
