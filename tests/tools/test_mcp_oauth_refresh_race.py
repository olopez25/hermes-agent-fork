"""Cross-process refresh serialization for rotating MCP OAuth grants.

Covers the failure Linear produces when two Hermes processes refresh one grant
at the same moment: the loser replays a spent refresh token, the provider
revokes the family, and every later attempt returns 400 until a human
re-authorizes. See ``tools/mcp_oauth_manager`` for the full history.
"""

import os
import time
import types

import pytest

from tools import mcp_oauth, mcp_oauth_manager


# ---------------------------------------------------------------------------
# The lock file itself
# ---------------------------------------------------------------------------


class TestRefreshLock:
    def test_lock_path_sits_beside_the_tokens(self, tmp_path):
        tokens = tmp_path / "linear.json"
        assert mcp_oauth_manager._refresh_lock_path(tokens) == (
            tmp_path / "linear.refresh.lock"
        )

    def test_second_holder_is_excluded(self, tmp_path):
        lock = tmp_path / "linear.refresh.lock"
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is True
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is False

    def test_release_lets_the_next_holder_in(self, tmp_path):
        lock = tmp_path / "linear.refresh.lock"
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is True
        mcp_oauth_manager.release_refresh_lock(lock)
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is True

    def test_release_is_safe_when_not_held(self, tmp_path):
        mcp_oauth_manager.release_refresh_lock(tmp_path / "absent.refresh.lock")

    def test_a_crashed_holder_does_not_wedge_refresh(self, tmp_path):
        """A lock left behind by a killed process must not be permanent."""
        lock = tmp_path / "linear.refresh.lock"
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is True
        stale = time.time() - (mcp_oauth_manager._REFRESH_LOCK_STALE_SECONDS + 60)
        os.utime(lock, (stale, stale))
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1) is True

    def test_timeout_does_not_raise(self, tmp_path):
        """A missed refresh is a certain outage; an unserialized one is a risk."""
        lock = tmp_path / "linear.refresh.lock"
        mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.1)
        assert mcp_oauth_manager.acquire_refresh_lock(lock, timeout=0.2) is False


# ---------------------------------------------------------------------------
# Adopting the winner's tokens instead of replaying a spent one
# ---------------------------------------------------------------------------


def _token(refresh: str, expires_in: int = 3600):
    return types.SimpleNamespace(refresh_token=refresh, expires_in=expires_in)


def _provider(disk_token, memory_token):
    """A provider stub carrying only what ``_adopt_disk_tokens_if_newer`` reads."""
    cls = getattr(mcp_oauth_manager, "HermesMCPOAuthProvider", None)
    if cls is None:  # pragma: no cover — SDK required in CI
        pytest.skip("MCP SDK OAuth module unavailable")

    class _Storage:
        async def get_tokens(self):
            return disk_token

    provider = cls.__new__(cls)
    provider._hermes_server_name = "linear"
    provider.context = types.SimpleNamespace(
        storage=_Storage(),
        current_tokens=memory_token,
        update_token_expiry=lambda tokens: None,
    )
    return provider


class TestAdoptDiskTokens:
    @pytest.mark.asyncio
    async def test_adopts_when_another_process_rotated(self):
        disk = _token("rotated-by-the-winner")
        provider = _provider(disk, _token("already-spent"))
        assert await provider._adopt_disk_tokens_if_newer() is True
        assert provider.context.current_tokens is disk

    @pytest.mark.asyncio
    async def test_leaves_memory_alone_when_disk_matches(self):
        memory = _token("same-token")
        provider = _provider(_token("same-token"), memory)
        assert await provider._adopt_disk_tokens_if_newer() is False
        assert provider.context.current_tokens is memory

    @pytest.mark.asyncio
    async def test_no_tokens_on_disk_is_not_an_adoption(self):
        memory = _token("in-memory-only")
        provider = _provider(None, memory)
        assert await provider._adopt_disk_tokens_if_newer() is False
        assert provider.context.current_tokens is memory

    @pytest.mark.asyncio
    async def test_survives_unreadable_storage(self):
        """Bookkeeping must never be the reason a refresh fails."""
        cls = getattr(mcp_oauth_manager, "HermesMCPOAuthProvider", None)
        if cls is None:  # pragma: no cover — SDK required in CI
            pytest.skip("MCP SDK OAuth module unavailable")

        class _Broken:
            async def get_tokens(self):
                raise OSError("token file is locked")

        provider = cls.__new__(cls)
        provider._hermes_server_name = "linear"
        provider.context = types.SimpleNamespace(
            storage=_Broken(),
            current_tokens=_token("kept"),
            update_token_expiry=lambda tokens: None,
        )
        assert await provider._adopt_disk_tokens_if_newer() is False


# ---------------------------------------------------------------------------
# Browser tab throttle
# ---------------------------------------------------------------------------


class TestBrowserThrottle:
    @pytest.fixture(autouse=True)
    def _tokens_in_tmp(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mcp_oauth, "_get_token_dir", lambda *a, **k: tmp_path)
        monkeypatch.delenv(
            "HERMES_MCP_OAUTH_BROWSER_THROTTLE_SECONDS", raising=False
        )

    def test_first_open_is_allowed(self):
        assert mcp_oauth._should_open_browser_now("https://mcp.linear.app/authorize")

    def test_retry_storm_is_suppressed(self):
        url = "https://mcp.linear.app/authorize"
        assert mcp_oauth._should_open_browser_now(url) is True
        for _ in range(20):
            assert mcp_oauth._should_open_browser_now(url) is False

    def test_hosts_are_throttled_independently(self):
        assert mcp_oauth._should_open_browser_now("https://mcp.linear.app/authorize")
        assert mcp_oauth._should_open_browser_now("https://mcp.figma.com/authorize")

    def test_window_reopens_once_it_lapses(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HERMES_MCP_OAUTH_BROWSER_THROTTLE_SECONDS", "600")
        url = "https://mcp.linear.app/authorize"
        assert mcp_oauth._should_open_browser_now(url) is True
        stamp = next(tmp_path.glob("*.browser-open"))
        lapsed = time.time() - 601
        os.utime(stamp, (lapsed, lapsed))
        assert mcp_oauth._should_open_browser_now(url) is True

    def test_zero_disables_the_throttle(self, monkeypatch):
        monkeypatch.setenv("HERMES_MCP_OAUTH_BROWSER_THROTTLE_SECONDS", "0")
        url = "https://mcp.linear.app/authorize"
        assert mcp_oauth._should_open_browser_now(url) is True
        assert mcp_oauth._should_open_browser_now(url) is True

    def test_unparseable_override_falls_back_to_the_default(self, monkeypatch):
        monkeypatch.setenv("HERMES_MCP_OAUTH_BROWSER_THROTTLE_SECONDS", "soon")
        assert mcp_oauth._browser_open_throttle_seconds() == 600
