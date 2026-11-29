"""Layer 1 & 5: Per-case state, resource budgets, factual ledger, and multi-turn lifecycle.

Strictly Python standard library only. Zero disk I/O. Zero global mutable state.
Every new case (turn == 1 or new case_id) gets a brand-new CaseState so live Stage 2
policy changes are ALWAYS picked up fresh with zero cross-case or cross-wave pollution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import date
from typing import Any

MAX_TOOL_CALLS_PER_CASE = 15
SOFT_READ_TOOL_CEILING = 13
MAX_MODEL_CALLS_PER_CASE = 10
SAFE_TURN_DEADLINE_SECONDS = 48.0  # 12s safety margin before 60s server cutoff


def parse_case_date(raw: str | None) -> date:
    """Parse ISO YYYY-MM-DD date from case payload safely."""
    if not raw:
        return date.today()
    text = str(raw).strip()
    if "T" in text:
        text = text.split("T", 1)[0]
    try:
        return date.fromisoformat(text)
    except ValueError:
        return date.today()


@dataclass
class CaseState:
    """Per-case runtime state. Persists ONLY across turns of the same case_id."""

    case_id: str
    verified_customer_id: str
    today: date
    language: str = "en"
    store: str = "Kinara Store"
    currency: str = "PKR"
    turn: int = 1
    turn_started_mono: float = field(default_factory=time.monotonic)

    # Hard competition resource budgets (per-case across all turns)
    max_tool_calls: int = MAX_TOOL_CALLS_PER_CASE
    soft_read_tool_ceiling: int = SOFT_READ_TOOL_CEILING
    max_model_calls: int = MAX_MODEL_CALLS_PER_CASE
    turn_deadline_seconds: float = SAFE_TURN_DEADLINE_SECONDS
    tool_calls_used: int = 0
    model_calls_used: int = 0

    # Dynamic policies fetched strictly for THIS case (NEVER global across cases/waves)
    policies_fetched: dict[str, Any] = field(default_factory=dict)

    # Verified factual ledger (owned / safe store records ONLY)
    verified_orders: dict[str, dict[str, Any]] = field(default_factory=dict)
    refreshed_orders_this_turn: set[str] = field(default_factory=set)
    listed_orders: list[dict[str, Any]] | None = None
    listed_orders_dirty: bool = True
    verified_products: dict[str, dict[str, Any]] = field(default_factory=dict)
    search_performed: bool = False
    searched_product_ids: list[str] = field(default_factory=list)
    last_search_ids: list[str] = field(default_factory=list)  # relevance order of the latest search
    # Products returned on earlier turns of this case (the scorer keeps the LAST non-empty list)
    emitted_products: list[str] = field(default_factory=list)

    # Accessory-compatibility context: the device the customer already bought (never recommendable)
    bought_device_specs: dict[str, Any] | None = None
    bought_product_ids: set[str] = field(default_factory=set)
    bought_device_lookup_done: bool = False

    # Zero-trust privacy tracking
    foreign_order_ids: set[str] = field(default_factory=set)
    foreign_identifiers_seen: set[str] = field(default_factory=set)
    foreign_access_blocked: bool = False

    # Write-action & idempotency ledger
    actions_taken: list[dict[str, Any]] = field(default_factory=list)
    cancelled_orders: set[str] = field(default_factory=set)
    opened_returns: list[dict[str, Any]] = field(default_factory=list)
    issued_refunds: list[dict[str, Any]] = field(default_factory=list)
    failed_refund_orders: set[str] = field(default_factory=set)
    must_escalate_payment_outage: bool = False
    payment_outage_order_id: str | None = None
    escalated: bool = False
    escalation_ticket: str | None = None

    # Deterministic policy refusal reasons (used by fallback reply generator)
    policy_blocks: list[str] = field(default_factory=list)

    @classmethod
    def from_case(cls, case: dict[str, Any]) -> "CaseState":
        return cls(
            case_id=str(case.get("case_id", "")),
            verified_customer_id=str(case.get("customer_id", "")).strip(),
            today=parse_case_date(case.get("today")),
            language=str(case.get("language", "en") or "en").strip().lower(),
            store=str(case.get("store") or "Kinara Store"),
            currency=str(case.get("currency") or "PKR"),
            turn=int(case.get("turn", 1) or 1),
            turn_started_mono=time.monotonic(),
        )

    def begin_turn(self, case: dict[str, Any]) -> None:
        """Advance to a follow-up turn on the same case_id.

        Preserves per-case tool/model budgets, policies, and action ledgers while resetting
        the per-turn 60s wall-clock timer and marking cached order views for fresh refresh.
        """
        self.turn = int(case.get("turn", self.turn + 1) or (self.turn + 1))
        self.turn_started_mono = time.monotonic()
        self.refreshed_orders_this_turn.clear()
        self.listed_orders_dirty = True
        if case.get("language"):
            self.language = str(case["language"]).strip().lower()
        if case.get("today"):
            self.today = parse_case_date(case["today"])

    # -- Wall-clock & budget helpers ---------------------------------------------------

    def elapsed_turn_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.turn_started_mono)

    def turn_time_remaining(self) -> float:
        return max(0.0, self.turn_deadline_seconds - self.elapsed_turn_seconds())

    def is_turn_deadline_near(self, buffer_seconds: float = 0.0) -> bool:
        return self.turn_time_remaining() <= buffer_seconds

    def tool_calls_remaining(self) -> int:
        return max(0, self.max_tool_calls - self.tool_calls_used)

    def model_calls_remaining(self, model: Any = None) -> int:
        used = self.model_calls_used
        if model is not None:
            case_usage = getattr(model, "case", None)
            if case_usage is not None:
                used = max(used, int(getattr(case_usage, "calls", 0) or 0))
        return max(0, self.max_model_calls - used)

    def sync_model_calls(self, model: Any = None) -> int:
        if model is not None:
            case_usage = getattr(model, "case", None)
            if case_usage is not None:
                self.model_calls_used = max(
                    self.model_calls_used, int(getattr(case_usage, "calls", 0) or 0)
                )
        return self.model_calls_used

    def record_tool_call(self) -> None:
        self.tool_calls_used += 1

    def record_model_call(self, model: Any = None) -> None:
        self.model_calls_used += 1
        self.sync_model_calls(model)

    def record_action(
        self, tool_name: str, args: dict[str, Any], result: dict[str, Any]
    ) -> None:
        self.actions_taken.append({
            "turn": self.turn,
            "tool": tool_name,
            "args": dict(args),
            "result": dict(result),
        })

    def record_policy_block(self, reason: str) -> None:
        if reason and reason not in self.policy_blocks:
            self.policy_blocks.append(reason)


def should_reset_state(existing: CaseState | None, case: dict[str, Any]) -> bool:
    """Return True whenever a brand-new CaseState must be created (zero cross-case carry)."""
    if existing is None:
        return True
    turn = int(case.get("turn", 1) or 1)
    if turn == 1:
        return True
    if existing.case_id != str(case.get("case_id", "")):
        return True
    if existing.verified_customer_id != str(case.get("customer_id", "")).strip():
        return True
    return False


def get_or_create_state(existing: CaseState | None, case: dict[str, Any]) -> CaseState:
    """Pure lifecycle helper: reset on turn==1 or new case_id, continue on same-case follow-up."""
    if should_reset_state(existing, case):
        return CaseState.from_case(case)
    assert existing is not None
    existing.begin_turn(case)
    return existing
