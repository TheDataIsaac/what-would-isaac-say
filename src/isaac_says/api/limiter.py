"""A simple rate limiter that keeps its counts in memory."""

import time
from collections import OrderedDict, deque


class SlidingWindowLimiter:
    """Allow at most `limit` requests per visitor in `window` seconds.

    Counts are kept in memory, so this only works for a single server process.
    """

    def __init__(self, limit: int, window: float = 60.0, max_clients: int = 10_000) -> None:
        if max_clients < 1:
            raise ValueError("max_clients must be at least 1")
        self.limit = limit
        self.window = window
        self.max_clients = max_clients
        # OrderedDict tracks recency in O(1) so least-recently-seen clients evict when full.
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._next_cleanup = 0.0

    def check(self, client: str) -> float:
        """Count a request. Returns 0 if it is allowed, or how many seconds to wait if not."""
        now = time.monotonic()
        if now >= self._next_cleanup:  # once per window, so most requests skip this work
            self._forget_idle_clients(now)
            self._next_cleanup = now + self.window
        hits = self._hits.get(client)
        if hits is None:
            if len(self._hits) >= self.max_clients:
                self._forget_idle_clients(now)
                while len(self._hits) >= self.max_clients:
                    self._hits.popitem(last=False)
            self._hits[client] = deque([now])
            return 0.0
        while hits and now - hits[0] > self.window:  # forget requests that are too old
            hits.popleft()
        self._hits.move_to_end(client)
        if len(hits) >= self.limit:
            return self.window - (now - hits[0])
        hits.append(now)
        return 0.0

    def _forget_idle_clients(self, now: float) -> None:
        """Drop visitors with no recent request, or every address ever seen would stay in memory."""
        idle = [
            client
            for client, hits in self._hits.items()
            if not hits or now - hits[-1] > self.window
        ]
        for client in idle:
            del self._hits[client]
