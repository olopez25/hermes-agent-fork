"""Finalized runtime metadata must survive the gateway result boundary."""

import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from hermes_constants import resolve_reasoning_config
from tests.agent.test_turn_finalizer_cleanup_guard import _StubAgent, _run


@pytest.mark.parametrize("response", ["Done.", ""])
def test_run_sync_preserves_finalized_runtime_metadata(monkeypatch, response):
    agent = _StubAgent(raise_in=())
    agent.provider = "openai-codex"
    agent.model = "gpt-5.6-sol"
    agent.reasoning_config = resolve_reasoning_config(
        {"agent": {"reasoning_effort": "medium"}}, agent.model,
    )
    agent.context_compressor.context_length = 900_000
    agent.context_compressor.threshold_tokens = 450_000
    agent.codex_responses_native_compaction = True
    agent.codex_responses_compact_threshold = 250_000
    # realistic fallback metadata so assertions don't pass trivially on None
    agent._primary_runtime = {
        "model": "openai/gpt-5.6-sol",
        "provider": "openai-codex",
    }
    agent._fallback_activated = True
    agent._rate_limited_until = time.monotonic() + 60
    finalized = _run(agent, final_response=response)
    metadata = {
        key: finalized[key] for key in (
            "provider", "reasoning_effort", "estimated_cost_usd",
            "threshold_tokens", "local_threshold_tokens", "primary_model",
            "primary_provider", "fallback_active", "rate_limited",
        )
    }
    assert metadata["provider"] == agent.provider
    assert metadata["reasoning_effort"] == agent.reasoning_config["effort"]
    assert metadata["primary_model"] == "openai/gpt-5.6-sol"
    assert metadata["primary_provider"] == "openai-codex"
    assert metadata["fallback_active"] is True
    assert metadata["rate_limited"] is True
    ctx = TurnContext(
        source=SessionSource(platform=Platform.LOCAL, chat_id="test"),
        message="finish", agent_holder=[agent],
    )
    gateway = SimpleNamespace(
        _provider_routing={},
        _resolve_session_agent_runtime=lambda **kw: (agent.model, {"provider": agent.provider}),
        _resolve_session_reasoning_config=lambda **kw: agent.reasoning_config,
        _resolve_session_service_tier=lambda **kw: None,
        _resolve_turn_agent_config=lambda *args: {},
    )
    runner = TurnRunner(gateway, ctx)
    for name, value in {
        "_combined_ephemeral_prompt": "",
        "_setup_stream_consumer": (None, None, None, False),
        "_resolve_turn_agent": (agent, True),
        "_wire_turn_agent_callbacks": None,
        "_load_turn_history": ([], None, []),
        "_prepare_turn_message": ("finish", None),
        "_run_conversation_with_approval": finalized,
        "_finish_stream_consumer": None,
        "_sync_session_after_run": (False, agent.session_id, 0),
        "_append_auto_media_tags": response,
    }.items():
        monkeypatch.setattr(runner, name, Mock(return_value=value))

    result = runner.run_sync()

    assert {key: result.get(key) for key in metadata} == metadata
