from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
import uuid
from collections import deque
from contextlib import suppress
from typing import Any

from fastapi import Depends, HTTPException, Request

from backend.auth import AuthenticatedUser, get_current_user
from backend.config import settings

logger = logging.getLogger(__name__)


class SlidingWindowRateLimiter:
    """Sliding-window rate limiter backed by Redis sorted sets with in-memory fallback."""

    def __init__(self) -> None:
        self._buckets: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._redis_client: Any = None
        self._redis_url: str = ""
        self._redis_loop: asyncio.AbstractEventLoop | None = None

    def _get_redis_client(self) -> Any:
        url = settings.redis_url.strip()
        if not url:
            return None
        loop = asyncio.get_running_loop()
        if (
            self._redis_client is None
            or self._redis_url != url
            or self._redis_loop is not loop
        ):
            import redis.asyncio as redis_async

            self._redis_client = redis_async.from_url(
                url,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
            self._redis_url = url
            self._redis_loop = loop
        return self._redis_client

    def _check_memory(
        self,
        key: str,
        limit: int,
        window_seconds: int,
        now: float | None = None,
    ) -> tuple[bool, int, int]:
        current = time.time() if now is None else now
        cutoff = current - window_seconds
        with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = deque()
                self._buckets[key] = bucket
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= limit:
                oldest = bucket[0]
                retry_after = max(1, int(math.ceil((oldest + window_seconds) - current)))
                return False, 0, retry_after
            bucket.append(current)
            remaining = max(0, limit - len(bucket))
            return True, remaining, 0

    async def _check_redis(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int, int]:
        client = self._get_redis_client()
        redis_key = f"ratelimit:{key}"
        now = time.time()
        cutoff = now - window_seconds

        pipe = client.pipeline(transaction=True)
        pipe.zremrangebyscore(redis_key, "-inf", cutoff)
        pipe.zcard(redis_key)
        pipe.zrange(redis_key, 0, 0, withscores=True)
        _, count, oldest = await pipe.execute()

        count_int = int(count)
        if count_int >= limit:
            retry_after = max(1, int(math.ceil(window_seconds)))
            if oldest:
                oldest_score = float(oldest[0][1])
                retry_after = max(1, int(math.ceil((oldest_score + window_seconds) - now)))
            return False, 0, retry_after

        member = f"{now:.6f}:{uuid.uuid4().hex[:8]}"
        pipe2 = client.pipeline(transaction=True)
        pipe2.zadd(redis_key, {member: now})
        pipe2.expire(redis_key, max(1, int(math.ceil(window_seconds)) + 1))
        await pipe2.execute()

        remaining = max(0, limit - count_int - 1)
        return True, remaining, 0

    async def check_rate_limit(
        self,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        if limit <= 0:
            return False, 0, max(1, int(window_seconds))
        if window_seconds <= 0:
            return True, limit, 0

        if settings.redis_url.strip():
            try:
                return await self._check_redis(key, limit, window_seconds)
            except Exception as exc:
                logger.warning("Redis rate limiter error; falling back to in-memory: %s", exc)

        return self._check_memory(key, limit, window_seconds)

    def reset(self) -> None:
        """Clear in-memory sliding window buckets and cached Redis handle (for tests)."""
        with self._lock:
            self._buckets.clear()
        self._redis_client = None
        self._redis_url = ""
        self._redis_loop = None

    async def close(self) -> None:
        client = self._redis_client
        self._redis_client = None
        self._redis_url = ""
        self._redis_loop = None
        if client is not None:
            with suppress(Exception):
                await client.aclose()


class WebSocketConnectionLimiter:
    """Tracks active WebSocket connections per user and globally."""

    def __init__(
        self,
        max_per_user: int | None = None,
        max_global: int | None = None,
    ) -> None:
        self._max_per_user = max_per_user
        self._max_global = max_global
        self._per_user: dict[str, int] = {}
        self._total: int = 0
        self._lock = threading.Lock()

    def _effective_limits(self) -> tuple[int, int]:
        per_user = (
            self._max_per_user
            if self._max_per_user is not None
            else settings.ws_max_connections_per_user
        )
        global_cap = (
            self._max_global
            if self._max_global is not None
            else settings.ws_max_connections_global
        )
        return per_user, global_cap

    def acquire(self, user_id: str) -> bool:
        """Reserve a WebSocket connection slot; return False if per-user or global cap is reached."""
        per_user_cap, global_cap = self._effective_limits()
        with self._lock:
            current_user = self._per_user.get(user_id, 0)
            if current_user >= per_user_cap or self._total >= global_cap:
                return False
            self._per_user[user_id] = current_user + 1
            self._total += 1
            return True

    def release(self, user_id: str) -> None:
        """Release a previously acquired WebSocket connection slot."""
        with self._lock:
            current_user = self._per_user.get(user_id, 0)
            if current_user <= 1:
                self._per_user.pop(user_id, None)
            else:
                self._per_user[user_id] = current_user - 1
            if self._total > 0:
                self._total -= 1

    def active_count(self, user_id: str | None = None) -> int:
        with self._lock:
            if user_id is None:
                return self._total
            return self._per_user.get(user_id, 0)

    def reset(self) -> None:
        with self._lock:
            self._per_user.clear()
            self._total = 0


rate_limiter = SlidingWindowRateLimiter()
ws_limiter = WebSocketConnectionLimiter()


async def check_rate_limit(
    key: str,
    limit: int,
    window_seconds: int,
) -> tuple[bool, int, int]:
    """Module-level convenience wrapper around the shared SlidingWindowRateLimiter."""
    return await rate_limiter.check_rate_limit(key, limit, window_seconds)


def _extract_client_ip(request: Request) -> str:
    forwarded = (request.headers.get("x-forwarded-for") or "").strip()
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def enforce_llm_rate_limit(
    request: Request,
    user: AuthenticatedUser = Depends(get_current_user),
) -> None:
    """FastAPI dependency enforcing sliding-window rate limits on LLM endpoints."""
    if not settings.rate_limit_enabled:
        return

    limit = settings.rate_limit_llm_requests
    window = settings.rate_limit_window_seconds
    key = (
        f"user:{user.user_id}"
        if (user is not None and user.user_id)
        else f"ip:{_extract_client_ip(request)}"
    )

    allowed, _remaining, retry_after = await rate_limiter.check_rate_limit(
        key=key,
        limit=limit,
        window_seconds=window,
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={
                "Retry-After": str(retry_after),
                "X-RateLimit-Limit": str(limit),
                "X-RateLimit-Remaining": "0",
            },
        )
