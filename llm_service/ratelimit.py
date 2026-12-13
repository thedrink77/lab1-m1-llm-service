"""Bounded per-client sliding-window rate limiter for LLM endpoints."""

from __future__ import annotations

import time
from collections import OrderedDict, deque


class RateLimiter:
    """In-memory per-key sliding-window rate limiter with LRU client cap."""

    def __init__(
        self,
        max_requests: int = 30,
        window_s: float = 60.0,
        *,
        max_clients: int = 4096,
    ) -> None:
        self.max_requests = max(0, int(max_requests))
        self.window_s = max(1.0, float(window_s))
        self.max_clients = max(16, int(max_clients))
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()

    @property
    def enabled(self) -> bool:
        return self.max_requests > 0

    def allow(self, key: str, *, now: float | None = None) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""

        if not self.enabled:
            return True, 0

        timestamp = time.monotonic() if now is None else float(now)
        cutoff = timestamp - self.window_s
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = deque()
            self._buckets[key] = bucket
        else:
            self._buckets.move_to_end(key)

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, int(bucket[0] + self.window_s - timestamp) + 1)
            return False, retry_after

        bucket.append(timestamp)
        while len(self._buckets) > self.max_clients:
            self._buckets.popitem(last=False)
        return True, 0
