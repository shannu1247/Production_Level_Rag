"""
In-memory sliding window rate limiter for the FastAPI REST API.

Tracks request timestamps per API key and rejects requests
that exceed the configured limit within a 60-second window.
"""

import time
from collections import defaultdict

from app.config.settings import RATE_LIMIT_PER_MINUTE
from app.exceptions import RateLimitError


class RateLimiter:
    """
    Sliding window rate limiter.

    Stores request timestamps per client key in memory.
    Not suitable for multi-process deployments — use Redis
    for distributed rate limiting.
    """

    def __init__(self, max_requests: int = RATE_LIMIT_PER_MINUTE, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def check(self, client_key: str) -> None:
        """
        Check if the client is within rate limits.

        Raises RateLimitError if the limit is exceeded.
        """
        now = time.time()
        window_start = now - self.window_seconds

        # Remove expired timestamps
        self._requests[client_key] = [
            ts for ts in self._requests[client_key]
            if ts > window_start
        ]

        if len(self._requests[client_key]) >= self.max_requests:
            # Calculate when the oldest request in the window expires
            oldest = self._requests[client_key][0]
            retry_after = int(oldest + self.window_seconds - now) + 1
            raise RateLimitError(retry_after=max(retry_after, 1))

        self._requests[client_key].append(now)


# Singleton instance
rate_limiter = RateLimiter()
