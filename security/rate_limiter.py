from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict


@dataclass
class RateLimitDecision:
    """Result of a rate-limit check."""
    allowed: bool
    remaining_requests: int
    retry_after_seconds: float


class SlidingWindowRateLimiter:
    """
    Thread-safe in-memory sliding-window rate limiter per client key
    (e.g., user_id, api_key_hash, or IP).

    Note: For multi-instance deployments, move this state to Redis (Lua script
    or atomic counters) so limits stay consistent across workers.
    """

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        if max_requests <= 0 or window_seconds <= 0:
            raise ValueError("max_requests and window_seconds must be positive.")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check_and_consume(self, client_key: str) -> RateLimitDecision:
        """
        Records a request for client_key if under quota; otherwise rejects it.
        """
        key = client_key.strip() or "anonymous"
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            bucket = self._buckets[key]

            # Evict timestamps outside the sliding window
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.max_requests:
                retry_after = max(0.0, (bucket[0] + self.window_seconds) - now)
                return RateLimitDecision(
                    allowed=False,
                    remaining_requests=0,
                    retry_after_seconds=round(retry_after, 2),
                )

            bucket.append(now)
            remaining = self.max_requests - len(bucket)
            return RateLimitDecision(
                allowed=True,
                remaining_requests=remaining,
                retry_after_seconds=0.0,
            )


rate_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)