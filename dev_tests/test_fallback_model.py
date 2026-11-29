"""Offline unit tests for dev_tests/fallback_model.py (zero network, zero real keys)."""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import openai  # noqa: E402

from agent.model import MAX_CALLS_PER_CASE, MAX_OUTPUT_TOKENS, ModelLimitError  # noqa: E402
from dev_tests.fallback_model import (  # noqa: E402
    FallbackModel,
    FallbackOpenAIClient,
    ProviderSpec,
    load_providers_from_env,
)


def _fake_response(text: str, prompt_tokens: int = 50, completion_tokens: int = 20):
    msg = SimpleNamespace(content=text, tool_calls=None)
    choice = SimpleNamespace(message=msg)
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_details": {"cached_tokens": 10},
    }
    return SimpleNamespace(choices=[choice], usage=usage)


def _make_rate_limit_error() -> openai.RateLimitError:
    req = httpx.Request("POST", "https://example.invalid/chat/completions")
    res = httpx.Response(429, request=req)
    return openai.RateLimitError("rate limited", response=res, body=None)


def _make_quota_error() -> openai.APIStatusError:
    req = httpx.Request("POST", "https://example.invalid/chat/completions")
    res = httpx.Response(402, request=req)
    return openai.APIStatusError("quota exceeded", response=res, body=None)


class _StubOpenAI:
    def __init__(self, handler):
        self.calls: list[dict] = []
        self._handler = handler
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self._handler(kwargs)


class FallbackModelTests(unittest.TestCase):
    def test_placeholder_keys_skipped_and_secondary_buckets_loaded(self) -> None:
        env = {
            "MODEL_URL": "https://api.groq.com/openai/v1",
            "MODEL_KEY": "PASTE_GROQ_API_KEY_HERE",
            "MODEL_NAME": "qwen/qwen3.8-27b",
            "GEMINI_URL": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "GEMINI_API_KEY": "real-gemini-test-key",
            "GEMINI_MODEL": "gemini-3.1-flash-lite",
            "GITHUB_MODELS_URL": "https://models.github.ai/inference",
            "GITHUB_TOKEN": "PASTE_GITHUB_TOKEN_HERE",
            "GITHUB_MODELS_MODEL": "openai/gpt-4o-mini",
        }
        with patch.dict(os.environ, env, clear=True):
            providers = load_providers_from_env()
        self.assertEqual([p.name for p in providers], ["gemini", "gemini2"])
        self.assertEqual(providers[0].reasoning_effort, "none")
        self.assertEqual(providers[1].model, "gemini-flash-lite-latest")

    def test_failover_chain_and_cooldown_and_limits(self) -> None:
        groq_stub = _StubOpenAI(lambda _kw: (_ for _ in ()).throw(_make_rate_limit_error()))
        gemini_stub = _StubOpenAI(lambda _kw: (_ for _ in ()).throw(_make_quota_error()))
        github_stub = _StubOpenAI(lambda kw: _fake_response("ok from github", 100, 35))

        p1 = ProviderSpec("groq", "https://groq", "k1", "qwen/qwen3.8-27b")
        p2 = ProviderSpec("gemini", "https://gemini", "k2", "gemini-3.1-flash-lite", reasoning_effort="none")
        p3 = ProviderSpec("github", "https://github", "k3", "openai/gpt-4o-mini")
        p1._client = groq_stub  # type: ignore[assignment]
        p2._client = gemini_stub  # type: ignore[assignment]
        p3._client = github_stub  # type: ignore[assignment]

        logs: list[str] = []
        client = FallbackOpenAIClient([p1, p2, p3], cooldown_seconds=60.0, log=logs.append)
        model = FallbackModel(client=client, name="test-chain")
        model.start_case("case-01")

        msg = model.chat([{"role": "user", "content": "hi"}], max_tokens=500)
        self.assertEqual(msg.content, "ok from github")
        self.assertEqual(github_stub.calls[0]["temperature"], 0)
        self.assertEqual(github_stub.calls[0]["max_tokens"], MAX_OUTPUT_TOKENS)
        self.assertEqual(gemini_stub.calls[0]["reasoning_effort"], "none")
        self.assertEqual(model.case.calls, 1)
        self.assertEqual(model.case.output_tokens, 35)
        self.assertEqual(client.case_provider_label("case-01"), "github")
        self.assertEqual(client.failover_events, 2)

        # Second call skips groq & gemini during cooldown and goes straight to github
        model.chat([{"role": "user", "content": "hi again"}])
        self.assertEqual(len(groq_stub.calls), 1)
        self.assertEqual(len(gemini_stub.calls), 1)
        self.assertEqual(len(github_stub.calls), 2)
        self.assertEqual(model.case.calls, 2)
        self.assertEqual(model.case.output_tokens, 70)

        for _ in range(MAX_CALLS_PER_CASE - 2):
            model.chat([{"role": "user", "content": "ping"}])
        with self.assertRaises(ModelLimitError):
            model.chat([{"role": "user", "content": "too many"}])

        joined_logs = "\n".join(logs)
        for secret in ("k1", "k2", "k3"):
            self.assertNotIn(secret, joined_logs)

    def test_transient_cooldown_retry_recovers_without_crashing(self) -> None:
        state = {"n": 0}

        def _flaky(_kw):
            state["n"] += 1
            if state["n"] == 1:
                raise _make_rate_limit_error()
            return _fake_response("recovered after short cooldown", 30, 10)

        p1 = ProviderSpec("groq", "https://groq", "k1", "qwen/qwen3.8-27b")
        p1._client = _StubOpenAI(_flaky)  # type: ignore[assignment]
        client = FallbackOpenAIClient([p1], cooldown_seconds=0.05, max_wait_seconds=0.1)
        model = FallbackModel(client=client, name="flaky")
        model.start_case("case-retry")

        msg = model.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(msg.content, "recovered after short cooldown")


if __name__ == "__main__":
    unittest.main()
