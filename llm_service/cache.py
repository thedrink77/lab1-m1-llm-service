"""Small in-memory TTL cache used by /chat and /extract."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class CacheEntry:
    value: str
    provider: str
    created_at: float


class TTLCache:
    """Bounded TTL cache with simple hit/miss counters.

    The service usually runs as a single Render worker, so an in-process cache
    is enough.  Entries disappear on restart, which is acceptable for the lab.
    """

    def __init__(self, ttl_s: float = 3600.0, max_entries: int = 512) -> None:
        self.ttl_s = max(0.0, float(ttl_s))
        self.max_entries = max(1, int(max_entries))
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.ttl_s > 0

    def get(self, key: str) -> CacheEntry | None:
        if not self.enabled:
            self.misses += 1
            return None
        entry = self._data.get(key)
        if entry is None:
            self.misses += 1
            return None
        if time.monotonic() - entry.created_at > self.ttl_s:
            self._data.pop(key, None)
            self.misses += 1
            return None
        self._data.move_to_end(key)
        self.hits += 1
        return entry

    def set(self, key: str, value: str, provider: str) -> None:
        if not self.enabled:
            return
        self._data[key] = CacheEntry(
            value=value,
            provider=provider,
            created_at=time.monotonic(),
        )
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)

    def clear(self) -> int:
        count = len(self._data)
        self._data.clear()
        return count

    def stats(self) -> dict[str, int | float | bool]:
        total = self.hits + self.misses
        return {
            "enabled": self.enabled,
            "entries": len(self._data),
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 3) if total else 0.0,
            "ttl_seconds": self.ttl_s,
            "max_entries": self.max_entries,
        }
