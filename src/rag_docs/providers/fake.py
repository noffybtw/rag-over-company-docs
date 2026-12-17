"""fake provider: deterministic replies wrapped in the key structure of a live CLI success envelope.

ENVELOPE follows tests/fixtures/captured/claude-cli-success.synthetic.json key by key (a contract
test compares their key paths and types); every value is invented.
"""

from __future__ import annotations

import copy
from collections.abc import Callable

from .base import Completion, model_cost, reported_model

ENVELOPE = {
    "duration_api_ms": 0,
    "stop_reason": "end_turn",
    "session_id": "f1e2d3c4-b5a6-4978-8a6b-5c4d3e2f1a0b",
    "total_cost_usd": 0.0,
    "usage": {
        "input_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
        "output_tokens": 0,
        "output_tokens_details": {"thinking_tokens": 0},
        "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0},
        "service_tier": "standard",
        "cache_creation": {"ephemeral_1h_input_tokens": 0, "ephemeral_5m_input_tokens": 0},
        "inference_geo": "invented-geo",
        "iterations": [
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_creation": {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0},
                "type": "invented-iteration",
            }
        ],
        "speed": "standard",
        "fallback_credit": None,
    },
    "modelUsage": {},
    "permission_denials": [],
    "terminal_reason": "completed",
    "fast_mode_state": "off",
    "fast_mode_disabled_reason": "invented-reason",
    "subagent_stats": {
        "spawned": 0,
        "requested": {"background": 0, "foreground": 0, "unset": 0},
        "started_in_background": 0,
        "max_depth": 0,
        "spawned_by_subagents": 0,
        "completed": 0,
        "failed": 0,
        "killed": {"parent": 0, "user": 0, "system": 0},
        "refused": {"depth_limit": 0, "concurrency_limit": 0, "budget": 0},
        "by_type": {},
    },
    "safety_stops": 0,
    "is_error": False,
    "num_turns": 1,
    "subtype": "success",
    "api_error_status": None,
    "result": "",
    "ttft_ms": 0,
    "type": "result",
    "duration_ms": 0,
    "uuid": "0b1a2f3e-4d5c-4b6a-8879-6a5b4c3d2e1f",
    "ttft_stream_ms": 0,
    "time_to_request_ms": 0,
    "first_content_frame_ms": 0,
    "queued_turn_count": 0,
    "result_index": 0,
}


def model_usage_entry(model: str, input_tokens: int, output_tokens: int) -> dict:
    return {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "cacheReadInputTokens": 0,
        "cacheCreationInputTokens": 0,
        "webSearchRequests": 0,
        "costUSD": 0.0,
        "contextWindow": 0,
        "maxOutputTokens": 0,
        "thinkingTokens": 0,
        "cacheCreationEphemeral5mInputTokens": 0,
        "cacheCreationEphemeral1hInputTokens": 0,
        "canonicalModel": model,
        "provider": "invented-provider",
        "costBasis": "invented-basis",
    }


class FakeProvider:
    """Calls respond(system, user) and returns its text; cost 0, no process, no network."""

    name = "fake"

    def __init__(self, respond: Callable[[str, str], str], model: str = "fake-model"):
        self.respond = respond
        self.model = model
        self.calls: list[tuple[str, str, str]] = []

    def complete(self, system: str, user: str, kind: str = "call", item: str = "") -> Completion:
        self.calls.append((kind, item, user))
        text = self.respond(system, user)
        env = copy.deepcopy(ENVELOPE)
        env["result"] = text
        env["usage"]["input_tokens"] = len(user.split())
        env["usage"]["output_tokens"] = len(text.split())
        env["modelUsage"] = {
            self.model: model_usage_entry(self.model, len(user.split()), len(text.split()))
        }
        model = reported_model(env, self.model)
        return Completion(text, self.model, model, model_cost(env, model), 0, env)
