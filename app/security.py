"""Step 8: who may call the API, and how often."""
from __future__ import annotations

import hashlib
import hmac
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence


def key_id(key: str) -> str:
    """A short public label for a key, safe to log: it cannot be turned back into the key."""
    return "key-" + hashlib.sha256(key.encode()).hexdigest()[:6]


class ApiKeys:
    def __init__(self, keys: Sequence[str]):
        self._keys = tuple(keys)

    @property
    def enabled(self) -> bool:
        return bool(self._keys)

    def check(self, presented: str | None) -> str | None:
        """Returns the key's id if it matches, else None. Compares against every key, in constant time."""
        if not presented:
            return None
        match = None
        for key in self._keys:
            if hmac.compare_digest(presented.encode(), key.encode()):
                match = key_id(key)
        return match


class RateLimiter:
    """Sliding window: at most `limit` units per `window` seconds for each client. limit 0 turns it off."""

    def __init__(self, limit_per_minute: int, clock: Callable[[], float] = time.monotonic,
                 window: float = 60.0, max_clients: int = 10_000):
        self._limit, self._clock, self._window, self._max = limit_per_minute, clock, window, max_clients
        self._clients: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def check(self, client: str, cost: int = 1) -> float:
        """0.0 means allowed (and the use is recorded). Otherwise: seconds to wait before retrying."""
        if self._limit <= 0:
            return 0.0
        with self._lock:
            now = self._clock()
            stamps = self._clients.setdefault(client, deque())
            self._clients.move_to_end(client)
            while stamps and now - stamps[0] >= self._window:
                stamps.popleft()
            if cost > self._limit:
                return self._window
            if len(stamps) + cost > self._limit:
                must_expire = len(stamps) + cost - self._limit            # how many old uses must age out
                return max(0.001, stamps[must_expire - 1] + self._window - now)
            stamps.extend([now] * cost)
            while len(self._clients) > self._max:                          # bound memory: forget the longest idle
                self._clients.popitem(last=False)
            return 0.0