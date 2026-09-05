"""Shared ``OAuthClientProvider`` customizations for Hermes MCP OAuth.

Two code paths build an SDK provider — ``tools.mcp_oauth.build_oauth_auth`` (legacy public
API) and ``tools.mcp_oauth_manager.MCPOAuthManager`` — and both need the same real-world
fixes and config → constructor-kwargs plumbing. This module holds that core once; the origin
modules keep their own subclass (logger name, disk-watch hooks) on top of it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    from tools.mcp_oauth import HermesTokenStorage
logger = logging.getLogger(__name__)


class HermesProviderMixin:
    """Token-endpoint fixes layered over the SDK's ``OAuthClientProvider`` (must precede it in
    the MRO; subclasses set ``_hermes_logger`` to keep their own logger name).

    - Supabase-style dynamic registration returns a ``client_secret`` but omits
      ``token_endpoint_auth_method``; the SDK then treats the client as public and the token
      endpoint rejects the exchange (looping the browser page) — coerce ``client_secret_post``.
    - ``token_user_agent`` (``oauth.user_agent``) is stamped onto token-endpoint requests only
      (some authorization servers/WAFs reject httpx's default).
    - Any 2xx token/refresh response is accepted; token bodies never leak into errors/logs."""

    _hermes_logger: logging.Logger = logger

    def __init__(self, *args: Any, token_user_agent: str | None = None, **kwargs: Any):
        super().__init__(*args, **kwargs)
        # oauth.user_agent — stamped onto token-endpoint requests only; some authorization servers/WAFs
        # reject httpx's default (#75576).
        self._hermes_token_user_agent = token_user_agent
        # Set while this provider holds the cross-process refresh lock, so the
        # response handler releases exactly what the request handler took and a
        # non-holder never deletes someone else's lock.
        self._hermes_refresh_lock: "Path | None" = None

    # -- cross-process refresh serialization -------------------------------
    #
    # Rotating providers revoke the whole grant family when a spent refresh
    # token is replayed. Hermes runs several processes against one token file,
    # so they must serialize here and re-read after acquiring. Full rationale:
    # ``tools.mcp_oauth_manager``.

    def _hermes_tokens_path(self) -> "Path | None":
        name = getattr(self, "_hermes_server_name", "")
        if not name:
            return None
        try:
            from tools.mcp_oauth import _get_token_dir, _safe_filename

            home = getattr(self, "_hermes_home", "") or None
            return _get_token_dir(home) / f"{_safe_filename(name)}.json"
        except Exception:  # pragma: no cover — defensive
            return None

    def _hermes_take_refresh_lock(self) -> None:
        tokens_path = self._hermes_tokens_path()
        if tokens_path is None:
            return
        # Imported lazily: the manager imports this module at class-definition time.
        from tools.mcp_oauth_manager import _refresh_lock_path, acquire_refresh_lock

        lock_path = _refresh_lock_path(tokens_path)
        if acquire_refresh_lock(lock_path):
            self._hermes_refresh_lock = lock_path

    def _hermes_drop_refresh_lock(self) -> None:
        lock_path = getattr(self, "_hermes_refresh_lock", None)  # tests build via __new__
        if lock_path is None:
            return
        from tools.mcp_oauth_manager import release_refresh_lock

        self._hermes_refresh_lock = None
        release_refresh_lock(lock_path)

    async def _adopt_disk_tokens_if_newer(self) -> bool:
        """Adopt the token file's tokens when they differ from ours.

        Called while holding the refresh lock. If another process rotated while
        we queued, the refresh token we are about to send has already been
        spent — sending it revokes the whole grant. The copy on disk is the live
        one, so take it and refresh from there instead.

        Also called after a rejected refresh: by then the winner has usually
        landed its tokens, so adopting recovers the session rather than dropping
        the user into a browser re-authorization.

        Returns True if in-memory tokens were replaced.
        """
        storage = getattr(self.context, "storage", None)
        if storage is None:
            return False
        try:
            disk = await storage.get_tokens()
        except Exception as exc:  # pragma: no cover — defensive
            self._hermes_logger.debug("MCP OAuth: could not re-read tokens: %s", exc)
            return False
        if disk is None:
            return False
        disk_refresh = getattr(disk, "refresh_token", None)
        if not disk_refresh:
            return False
        current = self.context.current_tokens
        if disk_refresh == (getattr(current, "refresh_token", None) if current else None):
            return False
        self.context.current_tokens = disk
        self.context.update_token_expiry(disk)
        self._hermes_logger.info(
            "MCP OAuth '%s': another process rotated the refresh token; "
            "adopted the copy from disk instead of replaying a spent one",
            getattr(self, "_hermes_server_name", ""),
        )
        return True

    def _prepare_token_request(self, request):
        """Stamp the configured User-Agent onto a token/refresh request."""
        ua = getattr(self, "_hermes_token_user_agent", None)  # tests build via __new__
        if ua:
            request.headers["User-Agent"] = ua
        return request

    def _coerce_client_secret_post(self) -> None:
        """Same rule as ``HermesTokenStorage._coerce_secret_auth_method``, applied to the
        in-memory client info BEFORE the SDK builds a token-endpoint request from it."""
        info = self.context.client_info
        if not info:
            return
        from mcp.shared.auth import OAuthClientInformationFull
        from tools.mcp_oauth import HermesTokenStorage
        data = info.model_dump(mode="json", exclude_none=True)
        if HermesTokenStorage._coerce_secret_auth_method(data):
            self.context.client_info = OAuthClientInformationFull.model_validate(data)

    async def _exchange_token_authorization_code(self, *args: Any, **kwargs: Any):
        self._coerce_client_secret_post()
        return self._prepare_token_request(await super()._exchange_token_authorization_code(*args, **kwargs))

    async def _refresh_token(self):
        self._coerce_client_secret_post()
        # Serialize against other Hermes processes, then re-read: holding the
        # lock is only half the fix, because a process that queued behind the
        # winner still has the spent token in memory.
        self._hermes_take_refresh_lock()
        try:
            await self._adopt_disk_tokens_if_newer()
            request = await super()._refresh_token()
        except BaseException:
            # The response handler is the normal release point; it never runs if
            # we fail before the request goes out.
            self._hermes_drop_refresh_lock()
            raise
        return self._prepare_token_request(request)

    async def _store_tokens(self, token_response) -> None:
        self.context.current_tokens = token_response
        self.context.update_token_expiry(token_response)
        await self.context.storage.set_tokens(token_response)

    async def _handle_token_response(self, response):
        """Accept any 2xx token response; never echo the body into errors."""
        from mcp.client.auth.oauth2 import OAuthTokenError
        if not (200 <= response.status_code < 300):
            raise OAuthTokenError(f"Token exchange failed ({response.status_code})")
        from httpx import HTTPError
        from mcp.client.auth.utils import handle_token_response_scopes
        try:
            token_response = await handle_token_response_scopes(response)
        except (HTTPError, OAuthTokenError):
            raise OAuthTokenError("Invalid token response") from None
        await self._store_tokens(token_response)

    async def _handle_refresh_response(self, response) -> bool:
        """Accept any 2xx refresh response; never log the body."""
        try:
            if not (200 <= response.status_code < 300):
                self._hermes_logger.warning("Token refresh failed: %s", response.status_code)
                # A rotating provider rejects a spent refresh token and may revoke
                # the grant family with it. Before discarding the session and
                # forcing a browser re-authorization, check whether another
                # process has since written a live token.
                if await self._adopt_disk_tokens_if_newer():
                    return True
                self.context.clear_tokens()
                return False
            from httpx import HTTPError
            from mcp.shared.auth import OAuthToken
            from pydantic import ValidationError
            try:
                token_response = OAuthToken.model_validate_json(await response.aread())
            except (HTTPError, ValidationError):
                self._hermes_logger.warning("Invalid refresh response: %s", response.status_code)
                if await self._adopt_disk_tokens_if_newer():
                    return True
                self.context.clear_tokens()
                return False
            await self._store_tokens(token_response)
            return True
        finally:
            # Release only after the rotated tokens are on disk, so the next
            # process in line re-reads the new pair rather than the old one.
            self._hermes_drop_refresh_lock()


def prepare_oauth_config(server_name: str, server_url: str, oauth_config: dict | None) -> tuple[dict, "HermesTokenStorage"]:
    """Copy the ``oauth:`` block, apply provider defaults, open its token storage. The copy
    matters: later steps record ``_resolved_port`` / ``_cimd_url`` in the dict, which must
    never leak back into the caller's config."""
    from tools import mcp_oauth as mo
    cfg = dict(oauth_config or {})
    mo.apply_oauth_provider_defaults(cfg, server_name=server_name, server_url=server_url)
    return cfg, mo.HermesTokenStorage(server_name)


def build_provider_kwargs(cfg: dict, storage: "HermesTokenStorage", *, ssh_proxy_hint: bool) -> dict[str, Any]:
    """Resolve the callback port and return the shared provider constructor kwargs. Order
    matters: metadata needs the resolved port, pre-registration needs the metadata.
    ``ssh_proxy_hint`` lets the redirect handler tailor its remote-session hint to a configured
    proxy ``redirect_uri``. Helpers are looked up on ``tools.mcp_oauth`` so tests can patch them."""
    from tools import mcp_oauth as mo
    port = mo._configure_callback_port(cfg, storage)
    client_metadata = mo._build_client_metadata(cfg)
    mo._maybe_preregister_client(storage, cfg, client_metadata)
    redirect_uri = (cfg.get("redirect_uri") or None) if ssh_proxy_hint else None
    return {
        "client_metadata": client_metadata,
        "storage": storage,
        "redirect_handler": mo._make_redirect_handler(port, redirect_uri=redirect_uri),
        # mcp 2.0 dropped OAuthClientProvider's own `timeout`; the configured
        # `oauth.timeout` bounds the callback waiter's poll loop instead.
        "callback_handler": mo._make_callback_waiter(port, cfg.get("_cimd_url"), timeout=float(cfg.get("timeout", 300))),
        "token_user_agent": mo.token_request_user_agent(cfg),
        **mo.cimd_provider_kwargs(cfg)}
