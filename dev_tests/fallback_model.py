"""Local multi-provider automatic failover client for development runs ONLY.

Strictly lives in dev_tests/ (outside agent/). Never imported by agent/.
Wraps the real agent.model.Model so all competition constraints remain identical:
  - temperature = 0
  - max_tokens <= 150
  - max 10 model calls per case (ModelLimitError)
  - exact model.case.calls and model.case.output_tokens accounting

Default verified priority chain:
  0. openrouter  -> OPENROUTER_MODEL (DeepSeek-calibration bucket, reasoning off; only if key+model set)
  1. groq       -> Groq qwen/qwen3.8-27b      (reasoning_effort=none, 8k TPM bucket #1)
  2. groq_oss120 -> Groq openai/gpt-oss-120b   (reasoning_effort=low,  8k TPM bucket #2)
  3. groq_oss20  -> Groq openai/gpt-oss-20b    (reasoning_effort=low,  8k TPM bucket #3)
  4. gemini      -> Gemini gemini-3.1-flash-lite    (reasoning_effort=none + thought_signature)
  5. gemini2     -> Gemini gemini-flash-lite-latest (reasoning_effort=none + thought_signature)
  6. local       -> Auto-detected Ollama (11434) or LM Studio (1234) if running locally

Features:
  - Fail-fast daily RPD/TPD exhaustion detection (retires exhausted bucket for rest of run)
  - Retry-after parsing on per-minute RPM/TPM 429s (never spins indefinitely)
  - Gentle inter-request pacing (default 1.5s) to prevent free-tier burst 429s
  - Never logs or prints API keys
"""

from __future__ import annotations

import copy
import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
import openai
from openai import OpenAI

from agent.model import Model

DEFAULT_TPM_COOLDOWN_SECONDS = 20.0
DEFAULT_COOLDOWN_SECONDS = 60.0
DAILY_EXHAUSTED_COOLDOWN_SECONDS = 86400.0
MAX_ALL_COOLDOWN_SLEEP_SECONDS = 18.0
DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_PACE_SECONDS = 1.5

_PLACEHOLDER_PREFIXES = ("PASTE_", "YOUR_", "REPLACE_")

_DAILY_QUOTA_RE = re.compile(
    r"(?i)(per[\s_-]?day|\brpd\b|\btpd\b|daily\s+(?:limit|quota)|requestsperday|"
    r"generaterequestsperday|free_tier_requests|check\s+your\s+plan\s+and\s+billing|"
    r"quota\s+exceeded\s+for\s+metric)"
)
_RETRY_AFTER_TEXT_RE = re.compile(r"(?i)try\s+again\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|m)\b")


class AllProvidersExhaustedError(RuntimeError):
    """Raised immediately when every configured provider is persistently/daily exhausted."""


def _is_real_key(value: str | None) -> bool:
    if not value:
        return False
    stripped = value.strip()
    if not stripped:
        return False
    upper = stripped.upper()
    return not any(upper.startswith(p) for p in _PLACEHOLDER_PREFIXES)


def _extract_error_detail(exc: Exception) -> tuple[str, float | None]:
    """Extract sanitized text and optional retry-after seconds from an OpenAI/HTTP error."""
    parts = [str(exc)]
    retry_s: float | None = None
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            headers = getattr(resp, "headers", {}) or {}
            ra = headers.get("retry-after") or headers.get("Retry-After")
            if ra is not None:
                retry_s = float(ra)
        except (TypeError, ValueError):
            pass
        try:
            body_text = getattr(resp, "text", "") or ""
            if body_text:
                parts.append(body_text[:500])
        except Exception:
            pass

    combined = " ".join(parts)
    if retry_s is None:
        m = _RETRY_AFTER_TEXT_RE.search(combined)
        if m:
            val = float(m.group(1))
            unit = m.group(2).lower()
            if unit == "ms":
                retry_s = val / 1000.0
            elif unit == "m":
                retry_s = val * 60.0
            else:
                retry_s = val
    return combined, retry_s


def _classify_error(exc: Exception) -> tuple[bool, bool, bool, str, float | None]:
    """Return (should_failover, is_transient, is_daily_exhausted, reason, retry_after_s)."""
    detail, retry_s = _extract_error_detail(exc)

    if isinstance(exc, openai.RateLimitError):
        if _DAILY_QUOTA_RE.search(detail):
            return True, False, True, "429 daily quota exhausted", None
        return True, True, False, "429 per-minute rate limit", retry_s
    if isinstance(exc, openai.PermissionDeniedError):
        return True, False, True, "403 permission/quota", None
    if isinstance(exc, openai.AuthenticationError):
        return True, False, True, "401 auth error", None
    if isinstance(exc, openai.NotFoundError):
        return True, False, True, "404 model/endpoint not found", None
    if isinstance(exc, openai.InternalServerError):
        return True, True, False, f"{getattr(exc, 'status_code', 500)} server error", None
    if isinstance(exc, openai.APITimeoutError):
        return True, True, False, "timeout", None
    if isinstance(exc, openai.APIConnectionError):
        return True, True, False, "connection error", None
    if isinstance(exc, openai.BadRequestError):
        if "tool_use_failed" in detail.lower() or "failed to call a function" in detail.lower():
            return True, True, False, "400 tool_use_failed", 2.0
        return False, False, False, "HTTP 400", None
    if isinstance(exc, openai.APIStatusError):
        code = getattr(exc, "status_code", 0) or 0
        if code == 429:
            if _DAILY_QUOTA_RE.search(detail):
                return True, False, True, "429 daily quota exhausted", None
            return True, True, False, "429 per-minute rate limit", retry_s
        if code in (408,) or code >= 500:
            return True, True, False, f"HTTP {code}", None
        if code in (401, 402, 403, 404):
            return True, False, True, f"HTTP {code}", None
        return False, False, False, f"HTTP {code}", None
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return True, True, False, "timeout", None
    if isinstance(exc, (httpx.HTTPError, ConnectionError)):
        return True, True, False, "network error", None
    if isinstance(exc, ValueError) and "invalid response" in str(exc).lower():
        return True, False, True, "invalid non-JSON response", None
    return False, False, False, type(exc).__name__, None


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
    exhausted_for_run: bool = False
    last_error_reason: str = ""
    calls: int = 0
    failures: int = 0
    _client: OpenAI | None = field(default=None, repr=False)

    def client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                base_url=self.url,
                api_key=self.key,
                max_retries=0,
                timeout=self.timeout,
            )
        return self._client

    def in_cooldown(self, now: float) -> bool:
        return self.exhausted_for_run or (now < self.cooldown_until)

    def remaining_cooldown(self, now: float) -> float:
        if self.exhausted_for_run:
            return DAILY_EXHAUSTED_COOLDOWN_SECONDS
        return max(0.0, self.cooldown_until - now)


def _parse_json_env(var_name: str) -> dict[str, Any] | None:
    raw = (os.environ.get(var_name) or "").strip()
    if not raw:
        return None
    return json.loads(raw)


def detect_local_llm_provider() -> ProviderSpec | None:
    """Auto-detect a running local Ollama or LM Studio OpenAI-compatible server."""
    candidates = [
        ("ollama", os.environ.get("OLLAMA_URL", "http://localhost:11434/v1"), os.environ.get("OLLAMA_MODEL")),
        ("lmstudio", os.environ.get("LMSTUDIO_URL", "http://localhost:1234/v1"), os.environ.get("LMSTUDIO_MODEL")),
    ]
    for name, url, pinned_model in candidates:
        base = url.rstrip("/")
        try:
            r = httpx.get(f"{base}/models", timeout=1.5)
            if r.status_code != 200:
                continue
            data = r.json().get("data") or []
            model_ids = [m.get("id") for m in data if isinstance(m, dict) and m.get("id")]
            chosen = pinned_model or (model_ids[0] if model_ids else None)
            if chosen:
                return ProviderSpec(
                    name=name,
                    url=base,
                    key="local-no-key",
                    model=chosen,
                    timeout=40.0,
                )
        except Exception:
            continue
    return None


def load_providers_from_env(
    only: list[str] | None = None,
    *,
    probe_local: bool = False,
) -> list[ProviderSpec]:
    """Build ordered provider specs from environment variables."""
    wanted = (
        [p.strip().lower() for p in only]
        if only
        else ["openrouter", "groq", "groq_oss120", "groq_oss20", "gemini", "gemini2"]
    )

    groq_key = os.environ.get("GROQ_API_KEY") or os.environ.get("MODEL_KEY") or ""
    groq_url = os.environ.get("GROQ_URL") or os.environ.get("MODEL_URL") or "https://api.groq.com/openai/v1"
    groq_model = os.environ.get("GROQ_MODEL") or os.environ.get("MODEL_NAME") or "qwen/qwen3.8-27b"
    groq_extra = _parse_json_env("GROQ_EXTRA_BODY") or _parse_json_env("MODEL_EXTRA_BODY") or {"reasoning_effort": "none"}

    gemini_key = os.environ.get("GEMINI_API_KEY") or ""
    gemini_url = os.environ.get("GEMINI_URL") or "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model = os.environ.get("GEMINI_MODEL") or "gemini-3.1-flash-lite"
    gemini_effort = os.environ.get("GEMINI_REASONING_EFFORT", "none").strip() or None
    gemini_extra = _parse_json_env("GEMINI_EXTRA_BODY")
    gemini2_model = os.environ.get("GEMINI_SECONDARY_MODEL") or "gemini-flash-lite-latest"
    gemini2_effort = os.environ.get("GEMINI_SECONDARY_REASONING_EFFORT", "none").strip() or None

    # OpenRouter DeepSeek-calibration bucket (reasoning disabled via OPENROUTER_EXTRA_BODY)
    openrouter_key = os.environ.get("OPENROUTER_API_KEY") or ""
    openrouter_url = os.environ.get("OPENROUTER_URL") or "https://openrouter.ai/api/v1"
    openrouter_model = os.environ.get("OPENROUTER_MODEL") or ""
    openrouter_extra = _parse_json_env("OPENROUTER_EXTRA_BODY") or {"reasoning": {"effort": "none"}}

    github_key = os.environ.get("GITHUB_TOKEN") or ""
    github_url = os.environ.get("GITHUB_MODELS_URL") or "https://models.github.ai/inference"
    github_model = os.environ.get("GITHUB_MODELS_MODEL") or "openai/gpt-4o-mini"
    github_extra = _parse_json_env("GITHUB_MODELS_EXTRA_BODY")

    catalog: dict[str, ProviderSpec] = {
        "openrouter": ProviderSpec(
            name="openrouter",
            url=openrouter_url.strip(),
            key=openrouter_key.strip() if openrouter_model.strip() else "",
            model=openrouter_model.strip(),
            extra_body=openrouter_extra,
            timeout=40.0,
        ),
        "groq": ProviderSpec(
            name="groq",
            url=groq_url.strip(),
            key=groq_key.strip(),
            model=groq_model.strip(),
            extra_body=groq_extra,
        ),
        "groq_oss120": ProviderSpec(
            name="groq_oss120",
            url=groq_url.strip(),
            key=groq_key.strip(),
            model=os.environ.get("GROQ_OSS120_MODEL", "openai/gpt-oss-120b").strip(),
            extra_body={"reasoning_effort": "low"},
        ),
        "groq_oss20": ProviderSpec(
            name="groq_oss20",
            url=groq_url.strip(),
            key=groq_key.strip(),
            model=os.environ.get("GROQ_OSS20_MODEL", "openai/gpt-oss-20b").strip(),
            extra_body={"reasoning_effort": "low"},
        ),
        "gemini": ProviderSpec(
            name="gemini",
            url=gemini_url.strip(),
            key=gemini_key.strip(),
            model=gemini_model.strip(),
            reasoning_effort=gemini_effort,
            extra_body=gemini_extra,
        ),
        "gemini2": ProviderSpec(
            name="gemini2",
            url=gemini_url.strip(),
            key=gemini_key.strip(),
            model=gemini2_model.strip(),
            reasoning_effort=gemini2_effort,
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
    seen_pairs: set[tuple[str, str]] = set()
    for name in wanted:
        if name == "local":
            loc = detect_local_llm_provider()
            if loc:
                providers.append(loc)
            continue
        spec = catalog.get(name)
        if spec is None:
            raise ValueError(f"unknown provider '{name}'; valid providers: {sorted(catalog) + ['local']}")
        pair = (spec.url, spec.model)
        if _is_real_key(spec.key) and pair not in seen_pairs:
            providers.append(spec)
            seen_pairs.add(pair)

    if probe_local and only is None:
        loc = detect_local_llm_provider()
        if loc is not None:
            providers.append(loc)

    return providers


class _CompletionsProxy:
    def __init__(self, parent: "FallbackOpenAIClient"):
        self._parent = parent

    def create(self, **body: Any) -> Any:
        return self._parent._create_completion(**body)


class _ChatProxy:
    def __init__(self, parent: "FallbackOpenAIClient"):
        self.completions = _CompletionsProxy(parent)


class FallbackOpenAIClient:
    """Drop-in OpenAI client proxy with ordered multi-bucket failover, fail-fast daily
    exhaustion detection, and gentle inter-request pacing."""

    def __init__(
        self,
        providers: list[ProviderSpec],
        *,
        cooldown_seconds: float = DEFAULT_TPM_COOLDOWN_SECONDS,
        max_wait_seconds: float = MAX_ALL_COOLDOWN_SLEEP_SECONDS,
        pace_seconds: float = 0.0,
        log: Callable[[str], None] | None = None,
    ):
        if not providers:
            raise RuntimeError(
                "No valid provider API keys found in .env. "
                "Paste at least one real key for MODEL_KEY (Groq) or GEMINI_API_KEY."
            )
        self.providers = providers
        self.cooldown_seconds = cooldown_seconds
        self.max_wait_seconds = max_wait_seconds
        self.pace_seconds = max(0.0, float(pace_seconds))
        self._log = log or (lambda _msg: None)
        self.chat = _ChatProxy(self)
        self._case_id: str | None = None
        self.case_providers: dict[str, list[str]] = {}
        self.failover_events: int = 0
        self.max_output_tokens_per_call: int = 0
        self._last_request_mono: float = 0.0

    def set_case(self, case_id: str | None) -> None:
        self._case_id = case_id

    def case_provider_label(self, case_id: str) -> str:
        used = self.case_providers.get(case_id, [])
        if not used:
            return "-"
        chain: list[str] = []
        for name in used:
            if not chain or chain[-1] != name:
                chain.append(name)
        return "->".join(chain)

    def summary(self) -> dict[str, Any]:
        return {
            "providers": {
                p.name: {
                    "model": p.model,
                    "calls": p.calls,
                    "failures": p.failures,
                    "exhausted": p.exhausted_for_run,
                    "last_err": p.last_error_reason,
                }
                for p in self.providers
            },
            "failovers": self.failover_events,
            "max_output_tokens_per_call": self.max_output_tokens_per_call,
        }

    def all_exhausted(self) -> bool:
        return all(p.exhausted_for_run for p in self.providers)

    def _apply_pacing(self) -> None:
        if self.pace_seconds <= 0 or self._last_request_mono <= 0:
            return
        elapsed = time.monotonic() - self._last_request_mono
        if elapsed < self.pace_seconds:
            time.sleep(self.pace_seconds - elapsed)

    def _ordered_candidates(self) -> list[ProviderSpec]:
        now = time.monotonic()
        active = [p for p in self.providers if not p.exhausted_for_run]
        if not active:
            status_str = ", ".join(f"{p.name}({p.last_error_reason or 'exhausted'})" for p in self.providers)
            raise AllProvidersExhaustedError(
                f"All configured providers are exhausted/unavailable: {status_str}"
            )

        ready = [p for p in active if not p.in_cooldown(now)]
        if ready:
            return ready

        # All active providers are in short per-minute cooldown: wait briefly for soonest one
        soonest = min(active, key=lambda p: p.cooldown_until)
        wait_s = min(soonest.remaining_cooldown(now), self.max_wait_seconds)
        if wait_s > 0:
            self._log(
                f"  [fallback] all active buckets cooling down; waiting {wait_s:.1f}s for '{soonest.name}'"
            )
            time.sleep(wait_s)
        return sorted(active, key=lambda p: p.cooldown_until)

    def _prepare_messages_for_provider(
        self, provider: ProviderSpec, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not provider.name.startswith("gemini"):
            return messages
        patched = copy.deepcopy(messages)
        for msg in patched:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                if msg.get("content") == "":
                    msg["content"] = None
                for tc in msg["tool_calls"]:
                    if isinstance(tc, dict) and "extra_content" not in tc:
                        tc["extra_content"] = {
                            "google": {"thought_signature": "skip_thought_signature_validator"}
                        }
        return patched

    def _call_provider(self, provider: ProviderSpec, body: dict[str, Any]) -> Any:
        req = dict(body)
        req["model"] = provider.model
        if "messages" in req:
            req["messages"] = self._prepare_messages_for_provider(provider, req["messages"])
        req.pop("extra_body", None)
        req.pop("reasoning_effort", None)
        if provider.reasoning_effort:
            req["reasoning_effort"] = provider.reasoning_effort
        if provider.extra_body:
            req["extra_body"] = dict(provider.extra_body)

        try:
            response = provider.client().chat.completions.create(**req)
        except openai.BadRequestError:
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
        last_exc: Exception | None = None

        for attempt in range(4):
            candidates = self._ordered_candidates()
            saw_transient = False

            for idx, provider in enumerate(candidates):
                self._apply_pacing()
                self._last_request_mono = time.monotonic()
                try:
                    response = self._call_provider(provider, body)
                    provider.calls += 1
                    provider.last_error_reason = ""
                    usage = getattr(response, "usage", None)
                    if usage is not None:
                        comp = (
                            usage.get("completion_tokens", 0)
                            if isinstance(usage, dict)
                            else (getattr(usage, "completion_tokens", 0) or 0)
                        )
                        if comp > self.max_output_tokens_per_call:
                            self.max_output_tokens_per_call = int(comp)
                    if self._case_id is not None:
                        self.case_providers.setdefault(self._case_id, []).append(provider.name)
                    return response
                except Exception as exc:
                    last_exc = exc
                    failover, is_transient, is_daily, reason, retry_s = _classify_error(exc)
                    if not failover:
                        raise
                    provider.failures += 1
                    provider.last_error_reason = reason
                    if is_daily:
                        provider.exhausted_for_run = True
                        provider.cooldown_until = time.monotonic() + DAILY_EXHAUSTED_COOLDOWN_SECONDS
                        cd_label = "disabled for run"
                    else:
                        saw_transient = True
                        cd = (
                            min(max(retry_s + 1.0, 10.0), 60.0)
                            if retry_s is not None
                            else self.cooldown_seconds
                        )
                        provider.cooldown_until = time.monotonic() + cd
                        cd_label = f"cooling down {cd:.0f}s"

                    has_next = idx + 1 < len(candidates)
                    if has_next:
                        self.failover_events += 1
                        nxt = candidates[idx + 1]
                        self._log(
                            f"  [fallback] {provider.name} failed ({reason}); "
                            f"{cd_label} -> switching to {nxt.name}"
                        )
                    else:
                        self._log(
                            f"  [fallback] {provider.name} failed ({reason}); {cd_label}"
                        )

            if self.all_exhausted():
                status_str = ", ".join(f"{p.name}({p.last_error_reason})" for p in self.providers)
                raise AllProvidersExhaustedError(
                    f"All configured providers are exhausted: {status_str}"
                ) from last_exc
            if not saw_transient or attempt == 3:
                break

        assert last_exc is not None
        raise last_exc


class FallbackModel(Model):
    """Subclass of agent.model.Model preserving exact competition limits while tracking providers."""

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
    pace_seconds: float = DEFAULT_PACE_SECONDS,
    probe_local: bool = True,
    log: Callable[[str], None] | None = None,
) -> tuple[FallbackModel, FallbackOpenAIClient]:
    cooldown = float(os.environ.get("FALLBACK_TPM_COOLDOWN_SECONDS", str(DEFAULT_TPM_COOLDOWN_SECONDS)))
    providers = load_providers_from_env(only=only_providers, probe_local=probe_local)
    client = FallbackOpenAIClient(
        providers,
        cooldown_seconds=cooldown,
        pace_seconds=pace_seconds,
        log=log,
    )
    label = " -> ".join(f"{p.name}({p.model})" for p in providers)
    model = FallbackModel(client=client, name=label)
    return model, client
