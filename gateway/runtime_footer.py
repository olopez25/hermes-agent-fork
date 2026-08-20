"""Gateway runtime-metadata footer.

Renders a compact footer showing runtime state (model, context %, cwd) and
appends it to the FINAL message of an agent turn when enabled.  Off by default
to keep replies minimal.

Config (``~/.hermes/config.yaml``)::

    display:
      runtime_footer:
        enabled: true                       # off by default
        fields: [model, context_pct, cwd]   # order shown; drop any to hide

Available fields:
    model        — bare model id, vendor prefix dropped (``gpt-5.4``)
    context_pct  — last-call context occupancy as a percent (``5%``)
    latency      — wall-clock duration of the turn (``22s``, ``1m05s``)
    cwd          — home-relative working dir (``~``)
    session_card — rich multi-line context, usage, model, and fallback card

``latency`` is opt-in: it is NOT in the default field set, so a footer whose
``fields`` are unset renders exactly as before.

Per-platform overrides live under ``display.platforms.<platform>.runtime_footer``.
Users can toggle the global setting with ``/footer on|off`` from both the CLI
and any gateway platform.

The footer is appended to the final response text in ``gateway/run.py`` right
before returning the response to the adapter send path — so it only lands on
the final message a user sees, not on tool-progress updates or streaming
partials.  When streaming is on and the final text has already been delivered
piecemeal, the footer is sent as a separate trailing message via
``send_trailing_footer()``.
"""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

_DEFAULT_FIELDS: tuple[str, ...] = ("model", "context_pct", "cwd")
_SEP = " · "
_SUBSCRIPTION_PROVIDERS = {
    "copilot",
    "github-copilot",
    "nous",
    "openai-codex",
    "qwen-oauth",
}


def _home_relative_cwd(cwd: str) -> str:
    """Return *cwd* with ``$HOME`` collapsed to ``~``.  Empty string if unset."""
    if not cwd:
        return ""
    try:
        # Respect HOME in tests and POSIX-style gateway environments. Windows'
        # expanduser() prefers USERPROFILE and otherwise ignores a temporary
        # HOME, while abspath() also rewrites an intentional /var/data path.
        home = os.environ.get("HOME") or os.path.expanduser("~")
        p = str(cwd).replace("\\", "/")
        home_norm = str(home).replace("\\", "/").rstrip("/") if home else ""
        if home_norm and (p == home_norm or p.startswith(home_norm + "/")):
            return "~" + p[len(home_norm):]
        return p
    except Exception:
        return cwd


def _model_short(model: Optional[str]) -> str:
    """Drop ``vendor/`` prefix for readability (``openai/gpt-5.4`` → ``gpt-5.4``)."""
    if not model:
        return ""
    return str(model).rsplit("/", 1)[-1]


def resolve_footer_config(
    user_config: dict[str, Any] | None,
    platform_key: str | None = None,
) -> dict[str, Any]:
    """Resolve effective runtime-footer config for *platform_key*.

    Merge order (later wins):
        1. Built-in defaults (enabled=False)
        2. ``display.runtime_footer``
        3. ``display.platforms.<platform_key>.runtime_footer``
    """
    resolved = {"enabled": False, "fields": list(_DEFAULT_FIELDS)}
    cfg = (user_config or {}).get("display") or {}

    global_cfg = cfg.get("runtime_footer")
    if isinstance(global_cfg, dict):
        if "enabled" in global_cfg:
            resolved["enabled"] = bool(global_cfg.get("enabled"))
        if isinstance(global_cfg.get("fields"), list) and global_cfg["fields"]:
            resolved["fields"] = [str(f) for f in global_cfg["fields"]]

    if platform_key:
        platforms = cfg.get("platforms") or {}
        plat_cfg = platforms.get(platform_key)
        if isinstance(plat_cfg, dict):
            plat_footer = plat_cfg.get("runtime_footer")
            if isinstance(plat_footer, dict):
                if "enabled" in plat_footer:
                    resolved["enabled"] = bool(plat_footer.get("enabled"))
                if isinstance(plat_footer.get("fields"), list) and plat_footer["fields"]:
                    resolved["fields"] = [str(f) for f in plat_footer["fields"]]

    return resolved


def _format_latency(seconds: float) -> str:
    """Humanize a turn duration: ``<1s``, ``22s``, ``1m05s``."""
    if seconds < 1:
        return "<1s"
    total = int(round(seconds))
    if total < 60:
        return f"{total}s"
    m, sec = divmod(total, 60)
    return f"{m}m{sec:02d}s"


def _context_percent(context_tokens: int, context_length: Optional[int]) -> Optional[int]:
    try:
        used = int(context_tokens or 0)
        total = int(context_length or 0)
    except (TypeError, ValueError):
        return None
    if used < 0 or total <= 0:
        return None
    return max(0, min(100, round((used / total) * 100)))


def _context_icon(
    context_tokens: int,
    context_length: Optional[int],
    threshold_tokens: Optional[int],
) -> str:
    """Color context pressure relative to the configured compression trigger."""
    try:
        used = int(context_tokens or 0)
        trigger = int(threshold_tokens or 0)
        total = int(context_length or 0)
    except (TypeError, ValueError):
        return "🟢"
    denominator = trigger if trigger > 0 else total
    pressure = (used / denominator) * 100 if denominator > 0 else 0
    if pressure <= 50:
        return "🟢"
    if pressure <= 75:
        return "🟡"
    if pressure <= 95:
        return "🟠"
    return "🔴"


def _format_token_pair(used: int, total: Optional[int]) -> str:
    try:
        used_i = max(0, int(used or 0))
    except (TypeError, ValueError):
        used_i = 0
    try:
        total_i = int(total or 0)
    except (TypeError, ValueError):
        total_i = 0
    if total_i > 0:
        return f"{used_i:,}/{total_i:,} tokens"
    return f"{used_i:,} tokens"


def _format_cost(provider: Optional[str], estimated_cost_usd: Optional[float]) -> str:
    if (provider or "").strip().lower() in _SUBSCRIPTION_PROVIDERS:
        return "subscription / no per-token bill"
    try:
        cost = float(estimated_cost_usd) if estimated_cost_usd is not None else None
    except (TypeError, ValueError):
        cost = None
    if cost is not None and cost > 0:
        return f"${cost:.4f} session"
    return "n/a"


def format_runtime_footer(
    *,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    turn_seconds: Optional[float] = None,
    fields: Iterable[str] = _DEFAULT_FIELDS,
    provider: Optional[str] = None,
    estimated_cost_usd: Optional[float] = None,
    threshold_tokens: Optional[int] = None,
    primary_model: Optional[str] = None,
    primary_provider: Optional[str] = None,
    fallback_active: bool = False,
    rate_limited: bool = False,
) -> str:
    """Render the footer line or opt-in rich session card."""
    fields_list = [str(field) for field in fields]
    pct = _context_percent(context_tokens, context_length)

    if "session_card" in fields_list:
        lines = ["—", "📊 Session"]
        compact = ""
        try:
            if threshold_tokens and context_length:
                compact_pct = round((int(threshold_tokens) / int(context_length)) * 100)
                compact = f" / compact @ {compact_pct}%"
        except (TypeError, ValueError, ZeroDivisionError):
            compact = ""
        context_label = _format_token_pair(context_tokens, context_length)
        if pct is None:
            lines.append(f"Context: {context_label}{compact}")
        else:
            icon = _context_icon(context_tokens, context_length, threshold_tokens)
            lines.append(f"Context: {icon} {pct}% ({context_label}){compact}")

        lines.append(f"Usage: {_format_cost(provider or primary_provider, estimated_cost_usd)}")
        model_label = _model_short(model)
        provider_label = provider or ""
        if model_label or provider_label:
            suffix = f" ({provider_label})" if provider_label else ""
            lines.append(f"Model: {model_label}{suffix}")

        if turn_seconds is not None and turn_seconds >= 0:
            lines.append(f"Latency: {_format_latency(turn_seconds)}")

        if fallback_active or rate_limited:
            primary_model_label = _model_short(primary_model)
            primary_provider_label = primary_provider or ""
            if primary_model_label or primary_provider_label:
                reason = " hit rate limit" if rate_limited else " fallback active"
                provider_suffix = (
                    f" ({primary_provider_label})" if primary_provider_label else ""
                )
                lines.append(
                    f"Fallback: primary {primary_model_label}{provider_suffix}{reason}"
                )
        return "\n".join(lines)

    parts: list[str] = []
    for field in fields_list:
        if field == "model":
            m = _model_short(model)
            if m:
                parts.append(m)
        elif field == "context_pct":
            if pct is not None:
                parts.append(f"{pct}%")
        elif field == "context_bar":
            if pct is not None:
                parts.append(
                    f"{_context_icon(context_tokens, context_length, threshold_tokens)} {pct}%"
                )
        elif field == "usage":
            parts.append(_format_cost(provider or primary_provider, estimated_cost_usd))
        elif field == "latency":
            # Wall-clock turn duration. Skipped when the caller supplied no
            # timing (call sites that don't measure) or the value is negative.
            if turn_seconds is not None and turn_seconds >= 0:
                parts.append(_format_latency(turn_seconds))
        elif field == "cwd":
            rel = _home_relative_cwd(cwd or os.environ.get("TERMINAL_CWD", ""))
            if rel:
                parts.append(rel)
        # Unknown field names are silently ignored.

    if not parts:
        return ""
    return _SEP.join(parts)


def build_footer_line(
    *,
    user_config: dict[str, Any] | None,
    platform_key: str | None,
    model: Optional[str],
    context_tokens: int,
    context_length: Optional[int],
    cwd: Optional[str] = None,
    turn_seconds: Optional[float] = None,
    provider: Optional[str] = None,
    estimated_cost_usd: Optional[float] = None,
    threshold_tokens: Optional[int] = None,
    primary_model: Optional[str] = None,
    primary_provider: Optional[str] = None,
    fallback_active: bool = False,
    rate_limited: bool = False,
) -> str:
    """Top-level entry point used by gateway/run.py.

    Returns the footer text (empty string when disabled or no data).  Callers
    append this to the final response themselves, preserving a single blank
    line of separation.

    ``turn_seconds`` is the wall-clock duration of the agent run, measured by
    the caller with ``time.monotonic()``.  Callers that don't measure it leave
    it ``None`` and the ``latency`` field is skipped.
    """
    cfg = resolve_footer_config(user_config, platform_key)
    if not cfg.get("enabled"):
        return ""
    return format_runtime_footer(
        model=model,
        provider=provider,
        context_tokens=context_tokens,
        context_length=context_length,
        cwd=cwd,
        turn_seconds=turn_seconds,
        fields=cfg.get("fields") or _DEFAULT_FIELDS,
        estimated_cost_usd=estimated_cost_usd,
        threshold_tokens=threshold_tokens,
        primary_model=primary_model,
        primary_provider=primary_provider,
        fallback_active=fallback_active,
        rate_limited=rate_limited,
    )
