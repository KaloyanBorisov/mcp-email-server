from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from mcp_email_server.adapters.reads import ClassicReadProvider
from mcp_email_server.app import _application_lifespan
from mcp_email_server.application.reads import GetEmailContentQuery, ReadAccountSnapshot
from mcp_email_server.config import EmailServer, EmailSettings
from mcp_email_server.emails.classic import ClassicEmailHandler, EmailClient
from mcp_email_server.emails.imap_pool import ImapConnectionPool, get_imap_pool, imap_pool_ttl_seconds


def _server(user_name: str = "user@example.test") -> EmailServer:
    return EmailServer(
        user_name=user_name,
        password=SecretStr("secret-password"),
        host="imap.example.test",
        port=993,
        use_ssl=True,
    )


def _mock_imap(*, transport_closing: bool = False) -> MagicMock:
    imap = MagicMock()
    imap.protocol = MagicMock()
    imap.protocol.transport = MagicMock()
    imap.protocol.transport.is_closing.return_value = transport_closing
    imap._client_task = None
    imap.login = AsyncMock(return_value=MagicMock(result="OK", lines=[]))
    imap.id = AsyncMock(return_value=MagicMock(result="OK", lines=[]))
    imap.select = AsyncMock(return_value=("OK", [b"3 EXISTS"]))
    imap.noop = AsyncMock(return_value=MagicMock(result="OK", lines=[]))
    imap.logout = AsyncMock(return_value=("OK", [b"BYE"]))
    imap.uid = AsyncMock()
    return imap


@pytest.mark.asyncio
async def test_imap_pool_reuses_healthy_connection_without_relogin() -> None:
    pool = ImapConnectionPool()
    server = _server()
    conn1 = _mock_imap()
    connect_fn = AsyncMock(return_value=conn1)
    login_fn = AsyncMock()
    id_fn = AsyncMock()

    imap1, reused1 = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    assert imap1 is conn1
    assert reused1 is False
    assert connect_fn.await_count == 1
    assert login_fn.await_count == 1
    assert id_fn.await_count == 1

    kept = await pool.release(server, imap1, healthy=True, ttl_seconds=60.0)
    assert kept is True
    assert conn1.logout.await_count == 0

    imap2, reused2 = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    assert imap2 is conn1
    assert reused2 is True
    assert connect_fn.await_count == 1
    assert login_fn.await_count == 1
    assert id_fn.await_count == 1

    await pool.release(server, imap2, healthy=True, ttl_seconds=60.0)
    await pool.close_all()
    assert conn1.logout.await_count == 1


@pytest.mark.asyncio
async def test_imap_pool_discards_unhealthy_and_expired_connections() -> None:
    pool = ImapConnectionPool()
    server = _server()
    conn1 = _mock_imap()
    conn2 = _mock_imap()
    conn3 = _mock_imap()
    connect_fn = AsyncMock(side_effect=[conn1, conn2, conn3])
    login_fn = AsyncMock()
    id_fn = AsyncMock()

    # Unhealthy release closes immediately and does not pool.
    imap1, _ = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    kept = await pool.release(server, imap1, healthy=False, ttl_seconds=60.0)
    assert kept is False
    assert conn1.logout.await_count == 1

    # Expired connection is evicted on next acquire.
    imap2, reused2 = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    assert imap2 is conn2
    assert reused2 is False
    await pool.release(server, imap2, healthy=True, ttl_seconds=60.0)

    # Simulate entry older than TTL.
    for bucket in pool._idle.values():
        for entry in bucket:
            entry.last_used -= 120.0

    imap3, reused3 = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    assert imap3 is conn3
    assert reused3 is False
    assert conn2.logout.await_count == 1
    await pool.close_all()


@pytest.mark.asyncio
async def test_imap_pool_noop_probe_replaces_dead_idle_connection() -> None:
    pool = ImapConnectionPool()
    server = _server()
    stale = _mock_imap()
    stale.noop = AsyncMock(side_effect=OSError("connection reset"))
    fresh = _mock_imap()
    connect_fn = AsyncMock(side_effect=[stale, fresh])
    login_fn = AsyncMock()
    id_fn = AsyncMock()

    imap1, _ = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    await pool.release(server, imap1, healthy=True, ttl_seconds=60.0)
    for bucket in pool._idle.values():
        for entry in bucket:
            entry.last_used -= 10.0  # past NOOP threshold, within TTL

    imap2, reused2 = await pool.acquire(server, connect_fn=connect_fn, login_fn=login_fn, id_fn=id_fn, ttl_seconds=60.0)
    assert imap2 is fresh
    assert reused2 is False
    assert stale.noop.await_count == 1
    await pool.close_all()


def test_imap_pool_disabled_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MCP_EMAIL_SERVER_IMAP_POOL_TTL_SECONDS", raising=False)
    assert imap_pool_ttl_seconds() == 0.0
    monkeypatch.setenv("MCP_EMAIL_SERVER_IMAP_POOL_TTL_SECONDS", "90")
    assert imap_pool_ttl_seconds() == 90.0


@pytest.mark.asyncio
async def test_get_emails_content_reuses_single_imap_session_across_batch() -> None:
    server = _server()
    settings = EmailSettings(
        account_name="work",
        full_name="Test User",
        email_address="user@example.test",
        incoming=server,
        outgoing=server,
    )
    handler = ClassicEmailHandler(settings)
    imap = _mock_imap()

    def _raw_msg(uid: str) -> bytes:
        return (
            f"From: sender@example.test\r\n"
            f"To: user@example.test\r\n"
            f"Subject: Message {uid}\r\n"
            f"Date: Wed, 16 Dec 2026 10:00:00 +0000\r\n"
            f"Message-ID: <msg-{uid}@example.test>\r\n"
            f"\r\n"
            f"Hello from {uid}"
        ).encode()

    async def fake_uid(_cmd: str, uid: str, _fetch_format: str):
        raw = _raw_msg(uid)
        return "OK", [
            f"1 FETCH (UID {uid} FLAGS (\\Seen) BODY[] {{{len(raw)}}}".encode(),
            bytearray(raw),
            b")",
        ]

    imap.uid.side_effect = fake_uid

    with patch.object(handler.incoming_client, "_connect_imap", AsyncMock(return_value=imap)) as mock_connect:
        provider = ClassicReadProvider(handler)
        account = ReadAccountSnapshot(
            account_name="work",
            mode="legacy",
            allowed_senders=(),
            enable_attachment_download=False,
            enable_pgp_decryption=False,
        )
        response = await provider.get_content(
            GetEmailContentQuery(account_name="work", email_ids=("101", "102", "103"), mailbox="INBOX"),
            account,
        )

    assert response.retrieved_count == 3
    assert [email.email_id for email in response.emails] == ["101", "102", "103"]
    assert mock_connect.await_count == 1
    assert imap.login.await_count == 1
    assert imap.select.await_count == 1
    assert imap.uid.await_count == 3
    assert imap.logout.await_count == 1


@pytest.mark.asyncio
async def test_batch_fetch_headers_parses_header_fields_response() -> None:
    client = EmailClient(_server())
    imap = _mock_imap()
    raw_headers = (
        b"From: alice@example.test\r\n"
        b"To: bob@example.test\r\n"
        b"Cc: carol@example.test\r\n"
        b"Subject: Selective Headers\r\n"
        b"Date: Wed, 16 Dec 2026 12:00:00 +0000\r\n"
        b"Message-ID: <sel-1@example.test>\r\n\r\n"
    )
    imap.uid.return_value = (
        "OK",
        [
            f"1 FETCH (UID 42 FLAGS (\\Seen) BODY[HEADER.FIELDS (FROM TO CC SUBJECT DATE MESSAGE-ID)]<0> {{{len(raw_headers)}}}".encode(),
            bytearray(raw_headers),
            b")",
        ],
    )

    result = await client._batch_fetch_headers(imap, ["42"], include_flags=True)

    assert "42" in result
    assert result["42"]["subject"] == "Selective Headers"
    assert result["42"]["from"] == "alice@example.test"
    assert result["42"]["message_id"] == "<sel-1@example.test>"
    assert result["42"]["_flags"] == ["\\Seen"]
    imap.uid.assert_awaited_once_with(
        "fetch",
        "42",
        "(FLAGS BODY.PEEK[HEADER.FIELDS (FROM TO CC SUBJECT DATE MESSAGE-ID)]<0.65537>)",
    )


@pytest.mark.asyncio
async def test_application_lifespan_preserves_imap_pool_in_stateless_http_mode() -> None:
    pool = get_imap_pool()
    await pool.close_all()
    server = _server()
    conn = _mock_imap()
    await pool.release(server, conn, healthy=True, ttl_seconds=60.0)

    stateless_mcp = MagicMock()
    stateless_mcp.settings.stateless_http = True
    async with _application_lifespan(stateless_mcp):
        pass
    assert conn.logout.await_count == 0
    assert len(pool._idle) == 1

    stateful_mcp = MagicMock()
    stateful_mcp.settings.stateless_http = False
    async with _application_lifespan(stateful_mcp):
        pass
    assert conn.logout.await_count == 1
    assert len(pool._idle) == 0
