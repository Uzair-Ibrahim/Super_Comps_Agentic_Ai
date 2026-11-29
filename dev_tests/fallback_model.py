"""Local 3-provider automatic failover client for development runs ONLY.

Strictly lives in dev_tests/ (outside agent/). Never imported by agent/.
Wraps the real agent.model.Model so all competition constraints remain identical:
  - temperature = 0
  - max_tokens <= 150
  - max 10 model calls per case (ModelLimitError)
  - exact model.case.calls and model.case.output_tokens accounting

Priority order:
  1. Groq          (https://api.groq.com/openai/v1, llama-3.3-70b-versatile)
  2. Google Gemini (https://generativelanguage.googleapis.com/v1beta/openai/, gemini-2.5-flash)
  3. GitHub Models (https://models.github.ai/inference, openai/gpt-4o-mini)
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
import openai
from openai import OpenAI

from agent.model import Model

DEFAULT_COOLDOWN_SECONDS = 60.0
DEFAULT_REQUEST_TIMEOUT = 25.0

_PLACEHOLDER_PREFIXES = ("PASTE_", "YOUR_", "REPLACE_")


def _is_real_key(value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    upper = stripped.upper()
    return not any(upper.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _should_failover(exc: Exception) -> tuple[bool, str]:
    """Return (should_failover, sanitized_reason). Never includes API keys."""
    if isinstance(exc, openai.RateLimitError):
        return True, "429 rate limit"
    if isinstance(exc, openai.PermissionDeniedError):
        return True, "403 permission/quota"
    if isinstance(exc, openai.AuthenticationError):
        return True, "401 auth error"
    if isinstance(exc, openai.NotFoundError):
        return True, "404 model/endpoint not found"
    if isinstance(exc, openai.InternalServerError):
        return True, f"{getattr(exc, 'status_code', 500)} server error"
    if isinstance(exc, openai.APITimeoutError):
        return True, "timeout"
    if isinstance(exc, openai.APIConnectionError):
        return True, "connection error"
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", 0) or 0
        if code in (401, 402, 403, 404, 408, 429) or code >= 500:
            return True, f"HTTP {code}"
        return False, f"HTTP {code}"
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return True, "timeout"
    if isinstance(exc, (httpx.HTTPError, ConnectionError)):
        return True, "network error"
    if isinstance(exc, ValueError) and "invalid response" in str(exc).lower():
        return True, "invalid non-JSON response"
    return False, type(exc).__name__


@dataclass
class ProviderSpec:
    name: str
    url: str
    key: str
    model: str
    reasoning_effort: str | None = None
    extra_body: dict[str, Any] | None = None
    timeout: float = DEFAULT_REQUEST_TIMEOUT
    cooldown_until: float = 0.0
    calls: int = 0
    failures: int = 0
    _client: OpenAI | None = field(default=None, repr=False)

    def client(self) -> OpenAI:
        if self._client is None:
            # max_retries=0 ensures instant failover instead of blocking inside one provider
            self._client = OpenAI(
                base_url=self.url,
                api_key=self.key,
                max_retries=0,
                timeout=self.timeout,
            )
        return self._client

    def in_cooldown(self, now: float) -> bool:
        return now < self.cooldown_until

    def remaining_cooldown(self, now: float) -> float:
        return max(0.0, self.cooldown_until - now)


def load_providers_from_env(only: list[str] | None = None) -> list[ProviderSpec]:
    """Build ordered provider specs from environment variables (Groq -> Gemini -> GitHub)."""
    wanted = [p.strip().lower() for p in only] if only else ["groq", "gemini", "github"]

    groq_key = os.environ.get("GROQ_API_KEY") or os.environ.get("MODEL_KEY") or ""
    groq_url = os.environ.get("GROQ_URL") or os.environ.get("MODEL_URL") or "https://api.groq.com/openai/v1"
    groq_model = os.environ.get("GROQ_MODEL") or os.environ.get("MODEL_NAME") or "qwen/qwen3.8-27b"
    groq_extra = _parse_json_env("GROQ_EXTRA_BODY") or _parse_json_env("MODEL_EXTRA_BODY")

    gemini_key = os.environ.get("GEMINI_API_KEY") or ""
    gemini_url = os.environ.get("GEMINI_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model = os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    gemini_effort = os.environ.get("GEMINI_REASONING_EFFORT", "none").strip() or None
    gemini_extra = _parse_json_env("GEMINI_EXTRA_BODY")

    github_key = os.environ.get("GITHUB_TOKEN") or ""
    github_url = os.environ.get("GITHUB_MODELS_URL") or "https://models.github.ai/inference"
    github_model = os.environ.get("GITHUB_MODELS_MODEL") or "openai/gpt-4o-mini"
    github_extra = _parse_json_env("GITHUB_MODELS_EXTRA_BODY")

    catalog = {
        "groq": ProviderSpec(
            name="groq",
            url=groq_url.strip(),
            key=groq_key.strip(),
            model=groq_model.strip(),
            extra_body=groq_extra,
        ),
        "gemini": ProviderSpec(
            name="gemini",
            url=gemini_url.strip(),
            key=gemini_key.strip(),
            model=gemini_model.strip(),
            reasoning_effort=gemini_effort,
            extra_body=gemini_extra,
        ),
        "github": ProviderSpec(
            name="github",
            url=github_url.strip(),
            key=github_key.strip(),
            model=github_model.strip(),
            extra_body=github_extra,
        ),
    }

    providers: list[ProviderSpec] = []
    for name in wanted:
        spec = catalog.get(name)
        if spec is None:
            raise ValueError(f"unknown provider '{name}'; valid providers: groq, gemini, github")
        if _is_real_key(spec.key):
            providers.append(spec)
    return providers


def _parse_json_env(var_name: str) -> dict[str, Any] | None:
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return None
    return json.loads(raw)


class _CompletionsProxy:
    def __init__(self, parent: "FallbackOpenAIClient"):
        self._parent = parent

    def create(self, **body: Any) -> Any:
        return self._parent._create_completion(**body)


class _ChatProxy:
    def __init__(self, parent: "FallbackOpenAIClient"):
        self.completions = _CompletionsProxy(parent)


class FallbackOpenAIClient:
    """Drop-in OpenAI client proxy with ordered provider failover and per-provider cooldown."""

    def __init__(
        self,
        providers: list[ProviderSpec],
        *,
        cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
        log: Callable[[str], None] | None = None,
    ):
        if not providers:
            raise RuntimeError(
                "No valid provider API keys found in .env. "
                "Paste at least one real key for MODEL_KEY (Groq), GEMINI_API_KEY, or GITHUB_TOKEN."
            )
        self.providers = providers
        self.cooldown_seconds = cooldown_seconds
        self._log = log or (lambda _msg: None)
        self.chat = _ChatProxy(self)
        self._case_id: str | None = None
        self.case_providers: dict[str, list[str]] = {}
        self.failover_events: int = 0

    def set_case(self, case_id: str | None) -> None:
        self._case_id = case_id

    def case_provider_label(self, case_id: str) -> str:
        used = self.case_providers.get(case_id, [])
        if not used:
            return "-"
        # Preserve transition order without duplicates (e.g. groq or groq->gemini)
        chain: list[str] = []
        for name in used:
            if not chain or chain[-1] != name:
                chain.append(name)
        return "->".join(chain)

    def summary(self) -> dict[str, Any]:
        return {
            "providers": {
                p.name: {"model": p.model, "calls": p.calls, "failures": p.failures}
                for p in self.providers
            },
            "failovers": self.failover_events,
        }

    def _ordered_candidates(self) -> list[ProviderSpec]:
        now = time.monotonic()
        ready = [p for p in self.providers if not p.in_cooldown(now)]
        if ready:
            return ready
        # All providers are cooling down: wait briefly (up to 10s) for the soonest one, then try in order
        soonest = min(self.providers, key=lambda p: p.cooldown_until)
        wait_s = min(soonest.remaining_cooldown(now), 10.0)
        if wait_s > 0:
            self._log(
                f"  [fallback] all providers cooling down; waiting {wait_s:.1f}s "
                f"for '{soonest.name}'"
            )
            time.sleep(wait_s)
        return sorted(self.providers, key=lambda p: p.cooldown_until)

    def _call_provider(self, provider: ProviderSpec, body: dict[str, Any]) -> Any:
        req = dict(body)
        req["model"] = provider.model
        req.pop("extra_body", None)
        req.pop("reasoning_effort", None)
        if provider.reasoning_effort:
            req["reasoning_effort"] = provider.reasoning_effort
        if provider.extra_body:
            req["extra_body"] = dict(provider.extra_body)

        try:
            response = provider.client().chat.completions.create(**req)
        except openai.BadRequestError:
            # If provider rejects optional reasoning_effort/extra_body, retry once without them
            if "reasoning_effort" in req or "extra_body" in req:
                req.pop("reasoning_effort", None)
                req.pop("extra_body", None)
                response = provider.client().chat.completions.create(**req)
            else:
                raise
        if not hasattr(response, "choices") or not response.choices:
            raise ValueError("invalid response from provider (missing choices)")
        return response

    def _create_completion(self, **body: Any) -> Any:
        candidates = self._ordered_candidates()
        last_exc: Exception | None = None

        for idx, provider in enumerate(candidates):
            try:
                response = self._call_provider(provider, body)
                provider.calls += 1
                if self._case_id is not None:
                    self.case_providers.setdefault(self._case_id, []).append(provider.name)
                return response
            except Exception as exc:
                last_exc = exc
                failover, reason = _should_failover(exc)
                if not failover:
                    raise
                provider.failures += 1
                provider.cooldown_until = time.monotonic() + self.cooldown_seconds
                has_next = idx + 1 < len(candidates)
                if has_next:
                    self.failover_events += 1
                    nxt = candidates[idx + 1]
                    self._log(
                        f"  [fallback] {provider.name} failed ({reason}); "
                        f"cooling down {self.cooldown_seconds:.0f}s -> switching to {nxt.name}"
                    )
                else:
                    self._log(
                        f"  [fallback] {provider.name} failed ({reason}); "
                        f"no remaining providers"
                    )

        assert last_exc is not None
        raise last_exc


class FallbackModel(Model):
    """Subclass of agent.model.Model that keeps competition limits identical while tracking
    which fallback provider served each case."""

    def start_case(self, case_id: str) -> None:
        super().start_case(case_id)
        if isinstance(self.client, FallbackOpenAIClient):
            self.client.set_case(case_id)

    def finish(self) -> dict[str, Any]:
        if isinstance(self.client, FallbackOpenAIClient):
            self.client.set_case(None)
        return super().finish()


def build_fallback_model(
    *,
    only_providers: list[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> tuple[FallbackModel, FallbackOpenAIClient]:
    cooldown = float(os.environ.get("FALLBACK_COOLDOWN_SECONDS", str(DEFAULT_COOLDOWN_SECONDS)))
    providers = load_providers_from_env(only=only_providers)
    client = FallbackOpenAIClient(providers, cooldown_seconds=cooldown, log=log)
    label = " -> ".join(f"{p.name}({p.model})" for p in providers)
    model = FallbackModel(client=client, name=label)
    return model, client
