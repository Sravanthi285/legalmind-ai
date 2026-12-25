from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any, Optional

from app.core.config import get_settings


class TTLCache:
    """Lightweight Redis-compatible cache.

    Why this design?
    - On an 8 GB RAM student laptop, you get instant caching with zero Docker/Redis install.
    - When you're ready to deploy, set `REDIS_URL` (e.g. Upstash free tier) and this
      class transparently switches to Redis while exposing the exact same `get/set/invalidate`.
    """

    def __init__(self, ttl_seconds: int = 300, max_items: int = 256, redis_url: str = ""):
        self.ttl_seconds = ttl_seconds
        self.max_items = max_items
        self._lock = threading.Lock()
        self._memory: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._redis = None
        self.backend = "memory"

        if redis_url:
            try:
                import redis  # type: ignore

                client = redis.from_url(redis_url, decode_responses=True)
                client.ping()
                self._redis = client
                self.backend = "redis"
            except Exception:
                # Fall back cleanly to local memory cache so dev never breaks
                self._redis = None
                self.backend = "memory"

    @staticmethod
    def make_key(namespace: str, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
        return f"legalmind:{namespace}:{digest}"

    def get(self, key: str) -> Optional[dict[str, Any]]:
        if self._redis is not None:
            raw = self._redis.get(key)
            return json.loads(raw) if raw else None

        with self._lock:
            entry = self._memory.get(key)
            if not entry:
                return None
            expires_at, raw = entry
            if time.monotonic() > expires_at:
                del self._memory[key]
                return None
            self._memory.move_to_end(key)
            return json.loads(raw)

    def set(self, key: str, value: dict[str, Any], ttl: Optional[int] = None) -> None:
        raw = json.dumps(value, ensure_ascii=False)
        ttl_s = ttl if ttl is not None else self.ttl_seconds

        if self._redis is not None:
            self._redis.setex(key, ttl_s, raw)
            return

        with self._lock:
            self._memory[key] = (time.monotonic() + ttl_s, raw)
            self._memory.move_to_end(key)
            while len(self._memory) > self.max_items:
                self._memory.popitem(last=False)

    def clear(self) -> None:
        """Invalidate cached answers whenever documents are added or deleted."""
        if self._redis is not None:
            for key in self._redis.scan_iter("legalmind:*"):
                self._redis.delete(key)
            return

        with self._lock:
            self._memory.clear()


_cache_instance: Optional[TTLCache] = None


def get_cache() -> TTLCache:
    global _cache_instance
    if _cache_instance is None:
        settings = get_settings()
        _cache_instance = TTLCache(
            ttl_seconds=settings.cache_ttl_seconds,
            redis_url=settings.redis_url,
        )
    return _cache_instance
