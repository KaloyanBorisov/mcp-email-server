from __future__ import annotations

import asyncio
import atexit
import hashlib
import os
import time
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import aioimaplib

from mcp_email_server.config import EmailServer
from mcp_email_server.log import logger

_POOL_TTL_ENV = "MCP_EMAIL_SERVER_IMAP_POOL_TTL_SECONDS"
_POOL_MAX_PER_ACCOUNT_ENV = "MCP_EMAIL_SERVER_IMAP_POOL_MAX_PER_ACCOUNT"
_DEFAULT_MAX_PER_ACCOUNT = 4
_NOOP_IDLE_THRESHOLD_SECONDS = 3.0
_NOOP_TIMEOUT_SECONDS = 5.0


def imap_pool_ttl_seconds() -> float:
    """Return configured idle TTL for pooled IMAP connections (0 disables pooling)."""
    raw = os.environ.get(_POOL_TTL_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if value > 0 else 0.0


def imap_pool_max_per_account() -> int:
    """Return max idle IMAP connections retained per account key."""
    raw = os.environ.get(_POOL_MAX_PER_ACCOUNT_ENV, "").strip()
    if not raw:
        return _DEFAULT_MAX_PER_ACCOUNT
    try:
        value = int(raw)
    except ValueError:
        return _DEFAULT_MAX_PER_ACCOUNT
    return max(1, min(value, 16))


ImapConn = aioimaplib.IMAP4_SSL | aioimaplib.IMAP4
_PoolKey = tuple[int, str, int, str, bool, bool, bool, str]


def _pool_key(loop: asyncio.AbstractEventLoop, server: EmailServer) -> _PoolKey:
    password = server.password.get_secret_value()
    password_digest = hashlib.sha256(password.encode("utf-8")).hexdigest()
    return (
        id(loop),
        server.host.lower(),
        server.port,
        server.user_name,
        server.use_ssl,
        server.start_ssl,
        server.verify_ssl,
        password_digest,
    )


def _transport_alive(imap: Any) -> bool:
    protocol = getattr(imap, "protocol", None)
    if protocol is None:
        return False
    transport = getattr(protocol, "transport", None)
    if transport is None:
        return False
    is_closing = getattr(transport, "is_closing", None)
    return not (callable(is_closing) and is_closing())


async def _close_imap_quietly(imap: Any) -> None:
    with suppress(Exception):
        async with asyncio.timeout(_NOOP_TIMEOUT_SECONDS):
            await imap.logout()
    protocol = getattr(imap, "protocol", None)
    transport = getattr(protocol, "transport", None) if protocol is not None else None
    if transport is not None:
        with suppress(Exception):
            transport.close()
    client_task = getattr(imap, "_client_task", None)
    if isinstance(client_task, asyncio.Future) and not client_task.done():
        client_task.cancel()
        with suppress(asyncio.CancelledError, Exception):
            await client_task


@dataclass
class _IdleEntry:
    imap: ImapConn
    last_used: float


class ImapConnectionPool:
    """Process-scoped LIFO pool of authenticated IMAP connections per account."""

    def __init__(self) -> None:
        self._idle: dict[_PoolKey, list[_IdleEntry]] = {}

    async def acquire(
        self,
        server: EmailServer,
        *,
        connect_fn: Callable[[], Awaitable[ImapConn]],
        login_fn: Callable[[ImapConn], Awaitable[None]],
        id_fn: Callable[[ImapConn], Awaitable[None]],
        ttl_seconds: float | None = None,
    ) -> tuple[ImapConn, bool]:
        """Acquire an authenticated IMAP connection.

        Returns ``(imap, reused)`` where ``reused`` is True when checked out
        from the idle pool (already logged in with IMAP ID sent).
        """
        ttl = imap_pool_ttl_seconds() if ttl_seconds is None else ttl_seconds
        if ttl > 0:
            loop = asyncio.get_running_loop()
            key = _pool_key(loop, server)
            bucket = self._idle.get(key)
            now = time.monotonic()
            while bucket:
                entry = bucket.pop()
                if not bucket:
                    self._idle.pop(key, None)
                age = now - entry.last_used
                if age > ttl or not _transport_alive(entry.imap):
                    await _close_imap_quietly(entry.imap)
                    continue
                if age >= _NOOP_IDLE_THRESHOLD_SECONDS:
                    try:
                        async with asyncio.timeout(_NOOP_TIMEOUT_SECONDS):
                            response = await entry.imap.noop()
                        result = getattr(response, "result", None)
                        if result is None and isinstance(response, tuple) and response:
                            result = response[0]
                        if str(result).upper() != "OK":
                            await _close_imap_quietly(entry.imap)
                            continue
                    except Exception:
                        await _close_imap_quietly(entry.imap)
                        continue
                logger.debug(f"Reused pooled IMAP connection for {server.user_name}@{server.host} (idle {age:.1f}s)")
                return entry.imap, True

        imap = await connect_fn()
        try:
            await login_fn(imap)
            await id_fn(imap)
        except BaseException:
            await _close_imap_quietly(imap)
            raise
        return imap, False

    async def release(
        self,
        server: EmailServer,
        imap: ImapConn,
        *,
        healthy: bool,
        ttl_seconds: float | None = None,
        max_per_account: int | None = None,
    ) -> bool:
        """Return a healthy connection to the pool, or close it if ineligible.

        Returns True if the connection was kept in the pool, False if closed.
        """
        ttl = imap_pool_ttl_seconds() if ttl_seconds is None else ttl_seconds
        limit = imap_pool_max_per_account() if max_per_account is None else max_per_account
        if ttl > 0 and healthy and _transport_alive(imap):
            loop = asyncio.get_running_loop()
            key = _pool_key(loop, server)
            now = time.monotonic()
            bucket = self._idle.setdefault(key, [])
            expired = [entry for entry in bucket if (now - entry.last_used) > ttl or not _transport_alive(entry.imap)]
            if expired:
                bucket[:] = [entry for entry in bucket if entry not in expired]
                for entry in expired:
                    await _close_imap_quietly(entry.imap)
            if len(bucket) < limit:
                bucket.append(_IdleEntry(imap=imap, last_used=now))
                return True
        await _close_imap_quietly(imap)
        return False

    async def close_all(self) -> None:
        """Close all idle pooled IMAP connections across all accounts."""
        entries: list[_IdleEntry] = []
        for bucket in self._idle.values():
            entries.extend(bucket)
        self._idle.clear()
        for entry in entries:
            await _close_imap_quietly(entry.imap)

    def close_transports_sync(self) -> None:
        """Best-effort synchronous transport close for process exit."""
        entries: list[_IdleEntry] = []
        for bucket in self._idle.values():
            entries.extend(bucket)
        self._idle.clear()
        for entry in entries:
            protocol = getattr(entry.imap, "protocol", None)
            transport = getattr(protocol, "transport", None) if protocol is not None else None
            if transport is not None:
                with suppress(Exception):
                    transport.close()


_GLOBAL_IMAP_POOL = ImapConnectionPool()
atexit.register(_GLOBAL_IMAP_POOL.close_transports_sync)


def get_imap_pool() -> ImapConnectionPool:
    """Return the process-scoped IMAP connection pool."""
    return _GLOBAL_IMAP_POOL
