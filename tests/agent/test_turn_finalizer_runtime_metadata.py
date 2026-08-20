"""Runtime-footer metadata exported by the turn finalizer."""

from __future__ import annotations

import time

from tests.agent.test_turn_finalizer_cleanup_guard import _StubAgent, _run


def test_finalizer_exports_context_and_active_fallback_metadata():
    agent = _StubAgent(raise_in=())
    agent.model = "openrouter/z-ai/glm-5.2"
    agent.provider = "openrouter"
    agent.context_compressor.last_prompt_tokens = 168_640
    agent.context_compressor.context_length = 272_000
    agent.context_compressor.threshold_tokens = 231_200
    agent._primary_runtime = {
        "model": "openai/gpt-5.6-sol",
        "provider": "openai-codex",
    }
    agent._fallback_activated = True
    agent._rate_limited_until = time.monotonic() + 60
    agent.reasoning_config = {"enabled": True, "effort": "high"}

    result = _run(agent)

    assert result["context_length"] == 272_000
    assert result["threshold_tokens"] == 231_200
    assert result["primary_model"] == "openai/gpt-5.6-sol"
    assert result["primary_provider"] == "openai-codex"
    assert result["reasoning_effort"] == "high"
    assert result["fallback_active"] is True
    assert result["rate_limited"] is True


def test_finalizer_does_not_report_fallback_when_primary_is_active():
    agent = _StubAgent(raise_in=())
    agent._primary_runtime = {
        "model": agent.model,
        "provider": agent.provider,
    }
    agent._fallback_activated = False
    agent._rate_limited_until = 0

    result = _run(agent)

    assert result["fallback_active"] is False
    assert result["rate_limited"] is False


def test_finalizer_reports_native_threshold_as_effective_compaction_boundary():
    agent = _StubAgent(raise_in=())
    agent.model = "gpt-5.6-sol"
    agent.provider = "openai-codex"
    agent.context_compressor.context_length = 900_000
    agent.context_compressor.threshold_tokens = 450_000
    agent.codex_responses_native_compaction = True
    agent.codex_responses_compact_threshold = 250_000

    result = _run(agent)

    assert result["local_threshold_tokens"] == 450_000
    assert result["threshold_tokens"] == 250_000
