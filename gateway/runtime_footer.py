"""Gateway runtime-metadata footer (model · context % · cwd), with the rich session card as
the default. Config: ``display.runtime_footer: {enabled: bool, fields: [session_card]}``
(order shown; drop any to hide), per-platform override ``display.platforms.<p>.runtime_footer``,
toggled by ``/footer on|off``. Fields: ``model`` (vendor prefix dropped), ``context_pct`` (last-call
occupancy), ``latency`` (turn wall-clock; shown by the default rich session card but opt-in for
compact field lists), ``cwd`` (home-relative), ``session_card`` (rich multi-line context,
usage, model, effort and fallback card). ``gateway/run_turn.py`` appends the footer to the
final response only (never to tool-progress or streaming partials); when streaming already
delivered the text, it goes out as a trailing message via ``send_trailing_footer()``."""

from __future__ import annotations

import os
from typing import Any, Iterable, Optional

_DEFAULT_FIELDS: tuple[str, ...] = ("model", "context_pct", "cwd")
_DEFAULT_CONFIG_FIELDS: tuple[str, ...] = ("session_card",)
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
    """Drop ``vendor/`` prefix (``openai/gpt-5.4`` → ``gpt-5.4``)."""
    return model.rsplit("/", 1)[-1] if model else ""


def _env_cwd() -> str:
    try:
        from tools.terminal_scope import terminal_env
    except ImportError:
        return os.environ.get("TERMINAL_CWD", "")
    return terminal_env("TERMINAL_CWD", "")


def resolve_footer_config(user_config: dict[str, Any] | None, platform_key: str | None = None) -> dict[str, Any]:
    """Resolve effective footer config: defaults (enabled=True) <
    ``display.runtime_footer`` < ``display.platforms.<platform_key>.runtime_footer``."""
    resolved = {"enabled": True, "fields": list(_DEFAULT_CONFIG_FIELDS)}
    cfg = (user_config or {}).get("display") or {}
    plat_cfg = (cfg.get("platforms") or {}).get(platform_key) if platform_key else None
    sections = [cfg.get("runtime_footer"), plat_cfg.get("runtime_footer") if isinstance(plat_cfg, dict) else None]
    for section in sections:
        if not isinstance(section, dict):
            continue
        if "enabled" in section:
            resolved["enabled"] = bool(section.get("enabled"))
        if isinstance(section.get("fields"), list) and section["fields"]:
            resolved["fields"] = [str(f) for f in section["fields"]]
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
    reasoning_effort: Optional[str] = None,
    estimated_cost_usd: Optional[float] = None,
    threshold_tokens: Optional[int] = None,
    primary_model: Optional[str] = None,
    primary_provider: Optional[str] = None,
    fallback_active: bool = False,
    rate_limited: bool = False,
) -> str:
    """Render the footer line — or, when ``fields`` contains ``session_card``, the rich
    multi-line card. Returns "" if no field has data. Fields whose data is missing (and
    unknown field names) are skipped silently — a partial footer beats ``?%`` or empty slots."""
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
        if reasoning_effort:
            lines.append(f"Effort: {reasoning_effort}")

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
            rel = _home_relative_cwd(cwd or _env_cwd())
            if rel:
                parts.append(rel)
        # Unknown field names are silently ignored.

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
    reasoning_effort: Optional[str] = None,
    estimated_cost_usd: Optional[float] = None,
    threshold_tokens: Optional[int] = None,
    primary_model: Optional[str] = None,
    primary_provider: Optional[str] = None,
    fallback_active: bool = False,
    rate_limited: bool = False,
) -> str:
    """Entry point for gateway/run_turn.py: footer text, or "" when disabled / no data. Callers
    append it to the final response themselves, preserving a single blank line of separation.
    ``turn_seconds`` is the caller-measured (``time.monotonic()``) run duration; ``None`` skips the
    ``latency`` field."""
    cfg = resolve_footer_config(user_config, platform_key)
    if not cfg.get("enabled"):
        return ""
    return format_runtime_footer(
        model=model,
        provider=provider,
        reasoning_effort=reasoning_effort,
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
