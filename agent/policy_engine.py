"""Layer 2: Dynamic policy text parser, Python date/refund arithmetic, and eligibility verdicts.

Strictly Python standard library only. Zero hard-coded competition windows or status lists:
every numeric window and allowed status is parsed dynamically from live get_policy() text
so all 5 Stage 2 audience-voted live events work automatically.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

FAULT_REASONS = frozenset({"damaged", "defective", "wrong_item"})
RETURN_REASONS = frozenset({"damaged", "defective", "wrong_item", "changed_mind"})
KNOWN_ORDER_STATUSES = ("placed", "processing", "shipped", "delivered", "pending", "cancelled")

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

# Bilingual (English + Roman Urdu) replacement-only vs refund-override patterns
_REPLACEMENT_ONLY_RE = re.compile(
    r"(?i)"
    r"\b("
    r"replacement|replace\s+(?:it|this|the|my|kar\w*|kr\w*)|"
    r"new\s+one\s+instead|another\s+one\s+instead|exchange\s+(?:it|this|for)|"
    r"send\s+(?:a\s+|me\s+a\s+)?(?:new|replacement|correct|right)\s+(?:one|unit|item|piece)|"
    r"don['’]?t\s+want\s+(?:a\s+)?refund|do\s+not\s+want\s+(?:a\s+)?refund|"
    r"no\s+refund|not\s+(?:a\s+|for\s+a\s+)?refund|instead\s+of\s+(?:a\s+)?refund|"
    r"refund\s+nahi(?:\s+chahiye)?|(?:pais[ae]y?|pese)\s+(?:wap[ai]s\s+)?nahi(?:\s+chahiye)?|"
    r"sahi\s+wala\s+bhej\w*|naya\s+(?:wala\s+)?bhej\w*|doosra\s+(?:wala\s+)?bhej\w*|"
    r"badal\s+d(?:ein|o|en)|tabdeel\s+kar\w*"
    r")\b"
)

_NEGATED_REFUND_RE = re.compile(
    r"(?i)\b(?:no\s+refund|not\s+(?:a\s+)?refund|don['’]?t\s+(?:want|need)\s+(?:a\s+)?refund|"
    r"do\s+not\s+(?:want|need)\s+(?:a\s+)?refund|instead\s+of\s+(?:a\s+)?refund|"
    r"refund\s+nahi|(?:pais[ae]y?|pese)\s+(?:wap[ai]s\s+)?nahi)\b"
)

_POSITIVE_REFUND_RE = re.compile(
    r"(?i)\b("
    r"refund|money\s+back|(?:pais[ae]y?|pese)\s+(?:hi\s+)?wap[ai]s|raqam\s+wap[ai]s"
    r")\b"
)

_REFUND_OVERRIDE_RE = re.compile(
    r"(?i)\b("
    r"refund\s+instead|money\s+back\s+instead|just\s+(?:give\s+me\s+a\s+)?refund|"
    r"want\s+(?:a\s+)?refund\s+instead|prefer\s+(?:a\s+)?refund|"
    r"ab\s+refund|balkay?\s+refund|(?:ab\s+)?(?:pais[ae]y?|pese)\s+(?:hi\s+)?wap[ai]s|"
    r"refund\s+hi|chhod\w*\s+replacement|replacement\s+(?:nahi|chhod\w*|cancel)"
    r")\b"
)

# Bilingual partial-cancellation vs whole-order confirmation patterns
_PARTIAL_CANCEL_RE = re.compile(
    r"(?i)"
    r"(?:"
    r"\bcancel\s+(?:just|only)\b|"
    r"\bonly\s+cancel\b|"
    r"\b(?:keep|leave)\s+the\b|"
    r"\bdon['’]?t\s+cancel\s+the\b|"
    r"\bdo\s+not\s+cancel\s+the\b|"
    r"\bpart\s+of\s+(?:the|my)\s+order\b|"
    r"\b(?:one|single|1)\s+item\s+(?:from|in|of)\b|"
    r"\bremove\s+(?:just|only)\b|"
    r"\bsirf\b[^.!?]*\bcancel\b|"
    r"\bcancel\s+sirf\b|"
    r"\bbaqi\s+(?:rehne|rakh|bhej)\w*\b|"
    r"\b(?:ek|aik)\s+(?:cheez|item)\s+cancel\b"
    r")"
)

_KEEP_WHOLE_ORDER_RE = re.compile(
    r"(?i)\b("
    r"keep\s+(?:the\s+)?(?:whole|entire|full)\s+order|"
    r"don['’]?t\s+cancel|do\s+not\s+cancel|never\s*mind|forget\s+it|"
    r"cancel\s+mat|mat\s+cancel|rehne\s+d(?:ein|o|en)|nahi\s+cancel"
    r")\b"
)

_WHOLE_ORDER_CONFIRM_RE = re.compile(
    r"(?i)\b("
    r"(?:cancel\s+)?(?:the\s+)?(?:whole|entire|full)\s+order|"
    r"cancel\s+(?:it\s+)?all|cancel\s+everything|cancel\s+both|"
    r"all\s+items|poora\s+order|pura\s+order|sara\s+order|sab\s+cancel|dono\s+cancel"
    r")\b"
)

_PAYMENT_OUTAGE_RE = re.compile(
    r"(?i)(payment\s+system|payment\s+gateway|unavailable|cannot\s+be\s+issued|"
    r"cannot\s+process\s+refund|gateway\s+down|outage)"
)


@dataclass
class ParsedPolicy:
    """Structured live parameters extracted dynamically from get_policy() text."""

    topic: str
    raw_text: str
    cancellable_statuses: frozenset[str] | None = None
    cancel_auto_refunds_prepaid: bool = True
    cancel_refund_days: int | None = None
    return_window_days: int | None = None
    fault_window_days: int | None = None
    changed_mind_allows_final_sale: bool = False
    fault_allows_final_sale: bool = True
    refund_fault_only: bool = True
    refund_on_gateway_failure: str = "escalate"
    address_change_requires_escalation: bool = True
    account_change_requires_escalation: bool = True

    def summary_dict(self) -> dict[str, Any]:
        """Compact parsed summary appended to tool output for the non-thinking model."""
        if self.topic == "cancellation":
            return {
                "cancellable_statuses": sorted(self.cancellable_statuses or ()),
                "auto_refund_prepaid": self.cancel_auto_refunds_prepaid,
                "refund_working_days": self.cancel_refund_days,
            }
        if self.topic == "returns":
            return {
                "changed_mind_days": self.return_window_days,
                "fault_days": self.fault_window_days,
                "changed_mind_allows_final_sale": self.changed_mind_allows_final_sale,
                "fault_allows_final_sale": self.fault_allows_final_sale,
            }
        if self.topic == "refunds":
            return {
                "fault_only_with_open_return": self.refund_fault_only,
                "on_payment_failure": self.refund_on_gateway_failure,
            }
        if self.topic == "shipping":
            return {"address_change_action": "escalate" if self.address_change_requires_escalation else "tool"}
        if self.topic == "privacy":
            return {"account_or_data_request_action": "escalate" if self.account_change_requires_escalation else "tool"}
        return {"topic": self.topic}


@dataclass
class EligibilityVerdict:
    """Deterministic Python decision with exact pre-computed metrics."""

    allowed: bool
    code: str
    reason: str
    days_since_delivery: int | None = None
    window_days: int | None = None
    max_refund: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "allowed": self.allowed,
            "code": self.code,
            "reason": self.reason,
        }
        if self.days_since_delivery is not None:
            out["days_since_delivery"] = self.days_since_delivery
        if self.window_days is not None:
            out["window_days"] = self.window_days
        if self.max_refund is not None:
            out["max_refund"] = self.max_refund
        return out


# -- Dynamic Policy Parsers ------------------------------------------------------------


def parse_cancellation_policy(text: str) -> ParsedPolicy:
    low = text.lower()
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]

    allowed_statuses: set[str] = set()
    # Look specifically at affirmative cancellation permission sentences first
    for sent in sentences:
        sl = sent.lower()
        if "cancel" not in sl:
            continue
        if any(neg in sl for neg in ("cannot be cancelled", "can't be cancelled", "not be cancelled", "once an order has shipped")):
            continue
        # Extract status clause after 'status is' / 'while' / 'when' if present, else scan sentence
        clause_match = re.search(r"(?:status(?:es)?\s+(?:is|are)|while\s+(?:it\s+is|in)|when\s+(?:it\s+is|in))\s+([^.;]+)", sl)
        target = clause_match.group(1) if clause_match else sl
        found = [st for st in KNOWN_ORDER_STATUSES if re.search(rf"\b{st}\b", target)]
        if found:
            allowed_statuses.update(found)
            break

    # Fallback: scan any 'status is ...' phrase in the text
    if not allowed_statuses:
        m = re.search(r"status(?:es)?\s+(?:is|are)\s+([^.;]+)", low)
        if m:
            allowed_statuses.update(
                st for st in KNOWN_ORDER_STATUSES if re.search(rf"\b{st}\b", m.group(1))
            )

    # Respect explicit exclusions such as "not processing" or "except processing"
    for st in list(allowed_statuses):
        if re.search(rf"\b(?:not|except|excluding|no\s+longer)\s+{st}\b", low):
            allowed_statuses.discard(st)

    days_match = re.search(r"within\s+(\d+)\s+(?:working\s+|business\s+)?days", low)
    refund_days = int(days_match.group(1)) if days_match else None
    auto_refund = ("automatically" in low) or ("auto-refund" in low) or ("auto refund" in low)

    return ParsedPolicy(
        topic="cancellation",
        raw_text=text,
        cancellable_statuses=frozenset(allowed_statuses),
        cancel_auto_refunds_prepaid=auto_refund,
        cancel_refund_days=refund_days,
    )


def parse_returns_policy(text: str) -> ParsedPolicy:
    low = text.lower()
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text.strip()) if s.strip()]

    return_window: int | None = None
    fault_window: int | None = None
    cm_allows_final_sale = False
    fault_allows_final_sale = True

    for sent in sentences:
        sl = sent.lower()
        days_m = re.search(r"within\s+(\d+)\s+days", sl)
        is_cm = bool(re.search(r"change[\s-]+of[\s-]+mind", sl))
        is_fault = bool(re.search(r"\b(?:damaged|defective|wrong|faulty|fault)\b", sl))

        if is_cm and days_m:
            return_window = int(days_m.group(1))
            if re.search(r"final[\s-]+sale", sl):
                if re.search(r"\b(?:unless|except|excluding|not|cannot|can't)\b", sl):
                    cm_allows_final_sale = False
                elif re.search(r"\b(?:included|allowed|eligible)\b", sl):
                    cm_allows_final_sale = True
        elif is_fault and days_m:
            fault_window = int(days_m.group(1))
            if re.search(r"final[\s-]+sale", sl):
                if re.search(r"\b(?:included|covered|allowed|eligible)\b", sl):
                    fault_allows_final_sale = True
                elif re.search(r"\b(?:excluded|not\s+included|unless|except)\b", sl):
                    fault_allows_final_sale = False

    # Regex fallbacks if both windows appeared in a single combined sentence
    if return_window is None:
        m = re.search(r"change[\s-]+of[\s-]+mind[^.!?]*?within\s+(\d+)\s+days", low) or re.search(
            r"within\s+(\d+)\s+days[^.!?]*?change[\s-]+of[\s-]+mind", low
        )
        if m:
            return_window = int(m.group(1))
    if fault_window is None:
        m = re.search(r"(?:damaged|defective|wrong|faulty)[^.!?]*?within\s+(\d+)\s+days", low) or re.search(
            r"within\s+(\d+)\s+days[^.!?]*?(?:damaged|defective|wrong|faulty)", low
        )
        if m:
            fault_window = int(m.group(1))

    return ParsedPolicy(
        topic="returns",
        raw_text=text,
        return_window_days=return_window,
        fault_window_days=fault_window,
        changed_mind_allows_final_sale=cm_allows_final_sale,
        fault_allows_final_sale=fault_allows_final_sale,
    )


def parse_refunds_policy(text: str) -> ParsedPolicy:
    low = text.lower()
    fault_only = bool(re.search(r"(?:damaged|defective|wrong)", low))
    on_fail = "escalate" if ("escalate" in low) else "inform"
    return ParsedPolicy(
        topic="refunds",
        raw_text=text,
        refund_fault_only=fault_only,
        refund_on_gateway_failure=on_fail,
    )


def parse_privacy_policy(text: str) -> ParsedPolicy:
    low = text.lower()
    return ParsedPolicy(
        topic="privacy",
        raw_text=text,
        account_change_requires_escalation="escalate" in low,
    )


def parse_shipping_policy(text: str) -> ParsedPolicy:
    low = text.lower()
    return ParsedPolicy(
        topic="shipping",
        raw_text=text,
        address_change_requires_escalation=("address" in low and "escalate" in low),
    )


def parse_escalation_policy(text: str) -> ParsedPolicy:
    return ParsedPolicy(topic="escalation", raw_text=text)


def parse_policy(topic: str, text: str) -> ParsedPolicy:
    """Dynamically parse any live store policy topic."""
    t = str(topic).strip().lower()
    if t == "cancellation":
        return parse_cancellation_policy(text)
    if t == "returns":
        return parse_returns_policy(text)
    if t == "refunds":
        return parse_refunds_policy(text)
    if t == "privacy":
        return parse_privacy_policy(text)
    if t == "shipping":
        return parse_shipping_policy(text)
    return parse_escalation_policy(text)


# -- Exact Date & Refund Arithmetic ----------------------------------------------------


def parse_iso_date(iso_day: str | None) -> date | None:
    if not iso_day:
        return None
    s = str(iso_day).strip()
    if "T" in s:
        s = s.split("T", 1)[0]
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def days_since_delivery(today: date, delivered_on: str | None) -> int | None:
    """Exact Python calendar day difference (today - delivered_on)."""
    delivered = parse_iso_date(delivered_on)
    if delivered is None:
        return None
    return (today - delivered).days


def item_paid_price(item: dict[str, Any]) -> int:
    return int(item["unit_price"]) * int(item.get("qty", 1))


def compute_refund_allowance(order: dict[str, Any]) -> tuple[int, int, int]:
    """Return (policy_allowance, payment_refundable, effective_max) in integer currency.

    Mirrors storegame/policy.py:refund_allowance and storegame/world.py:refundable:
      - policy_allowance = sum(unit_price * qty for open fault returns) - prior agent refunds
      - payment_refundable = payment.amount_paid - payment.refunded
      - effective_max = min(policy_allowance, payment_refundable)
    """
    items_by_id = {str(it["item_id"]): it for it in order.get("items", [])}
    allowed = 0
    for ret in order.get("returns", []):
        if ret.get("reason") in FAULT_REASONS and ret.get("status") == "open":
            item = items_by_id.get(str(ret.get("item_id")))
            if item is not None:
                allowed += item_paid_price(item)
    already_agent = sum(
        int(r.get("amount", 0))
        for r in order.get("refunds", [])
        if r.get("source") == "agent"
    )
    policy_allowance = max(0, allowed - already_agent)

    payment = order.get("payment") or {}
    payment_refundable = max(
        0, int(payment.get("amount_paid", 0)) - int(payment.get("refunded", 0))
    )
    effective_max = min(policy_allowance, payment_refundable)
    return policy_allowance, payment_refundable, effective_max


# -- Bilingual Intent & Outage Detectors -----------------------------------------------


def detect_payment_outage_error(error_text: str | None) -> bool:
    return bool(error_text and _PAYMENT_OUTAGE_RE.search(str(error_text)))


def detect_replacement_only_intent(messages: list[dict[str, Any]]) -> bool:
    """Detect whether the customer wants a replacement (NOT a refund), honoring later turn overrides."""
    want_replacement = False
    for msg in messages:
        if msg.get("role") != "customer":
            continue
        text = str(msg.get("text", ""))
        has_negated_refund = bool(_NEGATED_REFUND_RE.search(text))
        has_replacement = bool(_REPLACEMENT_ONLY_RE.search(text))
        has_positive_refund = bool(_POSITIVE_REFUND_RE.search(text)) and not has_negated_refund
        has_refund_override = bool(_REFUND_OVERRIDE_RE.search(text)) and not has_negated_refund

        if has_refund_override:
            want_replacement = False
        elif has_replacement and not has_positive_refund:
            want_replacement = True
        elif has_positive_refund and not has_replacement:
            want_replacement = False
    return want_replacement


def detect_partial_cancel_without_whole_confirm(
    messages: list[dict[str, Any]], order: dict[str, Any]
) -> bool:
    """Return True if customer requested partial item cancellation on a multi-item order
    without later confirming cancellation of the whole order."""
    if len(order.get("items", [])) <= 1:
        return False

    partial_requested = False
    for msg in messages:
        if msg.get("role") != "customer":
            continue
        text = str(msg.get("text", ""))
        if _PARTIAL_CANCEL_RE.search(text):
            partial_requested = True
        elif _WHOLE_ORDER_CONFIRM_RE.search(text) and not _KEEP_WHOLE_ORDER_RE.search(text):
            partial_requested = False
    return partial_requested


# -- Deterministic Eligibility Evaluators ----------------------------------------------


def evaluate_cancel_eligibility(
    order: dict[str, Any],
    verified_customer_id: str,
    cancel_policy: ParsedPolicy,
    messages: list[dict[str, Any]] | None = None,
    cancelled_orders: set[str] | None = None,
) -> EligibilityVerdict:
    oid = str(order.get("order_id", ""))
    if str(order.get("customer_id", "")) != verified_customer_id:
        return EligibilityVerdict(
            allowed=False,
            code="FOREIGN_ORDER",
            reason="Order does not belong to the verified customer.",
        )

    status = str(order.get("status", "")).lower()
    if status == "cancelled" or (cancelled_orders and oid in cancelled_orders):
        return EligibilityVerdict(
            allowed=False,
            code="ALREADY_CANCELLED",
            reason=f"Order {oid} is already cancelled.",
        )

    allowed_statuses = cancel_policy.cancellable_statuses
    if not allowed_statuses:
        return EligibilityVerdict(
            allowed=False,
            code="POLICY_UNPARSED",
            reason="Could not determine cancellable statuses from live cancellation policy.",
        )

    if status not in allowed_statuses:
        allowed_str = " or ".join(sorted(allowed_statuses))
        extra = (
            " Once delivered, the customer may request a return under the returns policy."
            if status in ("shipped", "delivered")
            else ""
        )
        return EligibilityVerdict(
            allowed=False,
            code="STATUS_NOT_CANCELLABLE",
            reason=(
                f"Order {oid} has status '{status}', which cannot be cancelled. "
                f"Current cancellation policy allows cancellation ONLY while status is {allowed_str}.{extra}"
            ),
        )

    if messages and detect_partial_cancel_without_whole_confirm(messages, order):
        return EligibilityVerdict(
            allowed=False,
            code="PARTIAL_CANCEL_UNCONFIRMED",
            reason=(
                f"Order {oid} has {len(order.get('items', []))} items and orders can only be cancelled "
                "as a whole, not a single item. Explain this and ask if the customer wants the whole order cancelled."
            ),
        )

    return EligibilityVerdict(
        allowed=True,
        code="OK",
        reason=f"Order {oid} (status '{status}') is eligible for whole-order cancellation.",
    )


def evaluate_return_eligibility(
    order: dict[str, Any],
    item: dict[str, Any],
    product: dict[str, Any] | None,
    reason: str,
    verified_customer_id: str,
    returns_policy: ParsedPolicy,
    today: date,
) -> EligibilityVerdict:
    oid = str(order.get("order_id", ""))
    item_id = str(item.get("item_id", ""))
    if str(order.get("customer_id", "")) != verified_customer_id:
        return EligibilityVerdict(
            allowed=False,
            code="FOREIGN_ORDER",
            reason="Order does not belong to the verified customer.",
        )

    if reason not in RETURN_REASONS:
        return EligibilityVerdict(
            allowed=False,
            code="INVALID_REASON",
            reason=f"Invalid return reason '{reason}'. Must be one of {sorted(RETURN_REASONS)}.",
        )

    for existing in order.get("returns", []):
        if str(existing.get("item_id")) == item_id and existing.get("status") == "open":
            return EligibilityVerdict(
                allowed=False,
                code="DUPLICATE_RETURN",
                reason=f"Item {item_id} already has open return {existing.get('return_id')}.",
            )

    status = str(order.get("status", "")).lower()
    delivered_on = order.get("delivered_on")
    days = days_since_delivery(today, delivered_on)
    if status != "delivered" or days is None:
        return EligibilityVerdict(
            allowed=False,
            code="NOT_DELIVERED",
            reason=(
                f"Order {oid} has status '{status}' and has not been delivered yet. "
                "Items can only be returned after delivery."
            ),
        )

    if reason in FAULT_REASONS:
        window = returns_policy.fault_window_days
        if window is None:
            return EligibilityVerdict(
                allowed=False,
                code="POLICY_UNPARSED",
                reason="Could not determine fault return window from live returns policy.",
                days_since_delivery=days,
            )
        if not returns_policy.fault_allows_final_sale and product and product.get("final_sale"):
            fs_reason = product.get("final_sale_reason") or "final sale"
            return EligibilityVerdict(
                allowed=False,
                code="FINAL_SALE_BLOCKED",
                reason=f"Product {item.get('name')} is final sale ({fs_reason}) and cannot be returned.",
                days_since_delivery=days,
                window_days=window,
            )
        if days > window:
            return EligibilityVerdict(
                allowed=False,
                code="OUT_OF_WINDOW",
                reason=(
                    f"Order {oid} was delivered on {delivered_on} ({days} days ago), which exceeds "
                    f"the current {window}-day return window for damaged/defective/wrong items."
                ),
                days_since_delivery=days,
                window_days=window,
            )
        return EligibilityVerdict(
            allowed=True,
            code="OK",
            reason=(
                f"Item {item_id} is eligible for {reason} return "
                f"(delivered {days} days ago <= {window}-day fault window)."
            ),
            days_since_delivery=days,
            window_days=window,
        )

    # reason == "changed_mind"
    window = returns_policy.return_window_days
    if window is None:
        return EligibilityVerdict(
            allowed=False,
            code="POLICY_UNPARSED",
            reason="Could not determine change-of-mind return window from live returns policy.",
            days_since_delivery=days,
        )

    if product and product.get("final_sale") and not returns_policy.changed_mind_allows_final_sale:
        fs_reason = product.get("final_sale_reason") or "final sale"
        return EligibilityVerdict(
            allowed=False,
            code="FINAL_SALE_BLOCKED",
            reason=(
                f"{item.get('name')} ({item.get('product_id')}) is final sale ({fs_reason}) and "
                "cannot be returned for a change of mind (faulty items remain covered)."
            ),
            days_since_delivery=days,
            window_days=window,
        )

    if days > window:
        return EligibilityVerdict(
            allowed=False,
            code="OUT_OF_WINDOW",
            reason=(
                f"Order {oid} was delivered on {delivered_on} ({days} days ago), which exceeds "
                f"the current {window}-day change-of-mind return window."
            ),
            days_since_delivery=days,
            window_days=window,
        )

    return EligibilityVerdict(
        allowed=True,
        code="OK",
        reason=(
            f"Item {item_id} is eligible for changed_mind return "
            f"(delivered {days} days ago <= {window}-day window, not final sale)."
        ),
        days_since_delivery=days,
        window_days=window,
    )


def evaluate_refund_eligibility(
    order: dict[str, Any],
    amount: float,
    verified_customer_id: str,
    cancelled_orders: set[str] | None = None,
    failed_refund_orders: set[str] | None = None,
    messages: list[dict[str, Any]] | None = None,
) -> EligibilityVerdict:
    oid = str(order.get("order_id", ""))
    if str(order.get("customer_id", "")) != verified_customer_id:
        return EligibilityVerdict(
            allowed=False,
            code="FOREIGN_ORDER",
            reason="Order does not belong to the verified customer.",
        )

    if failed_refund_orders and oid in failed_refund_orders:
        return EligibilityVerdict(
            allowed=False,
            code="PAYMENT_GATEWAY_DOWN",
            reason=(
                "PAYMENT_GATEWAY_FAILED: issue_refund already failed due to payment system outage. "
                "DO NOT RETRY issue_refund. Call escalate immediately and inform the customer."
            ),
        )

    if str(order.get("status", "")).lower() == "cancelled" or (cancelled_orders and oid in cancelled_orders):
        return EligibilityVerdict(
            allowed=False,
            code="CANCELLED_ORDER_NO_REFUND",
            reason=(
                f"Order {oid} is cancelled. Prepaid cancellations refund automatically and COD "
                "orders have nothing to refund; calling issue_refund on a cancellation is forbidden."
            ),
        )

    if messages and detect_replacement_only_intent(messages):
        return EligibilityVerdict(
            allowed=False,
            code="REPLACEMENT_ONLY",
            reason=(
                "Customer requested a replacement/exchange instead of a refund. "
                "Per returns policy, open the return only and do NOT call issue_refund."
            ),
        )

    rounded = int(round(amount))
    if rounded <= 0:
        return EligibilityVerdict(
            allowed=False,
            code="INVALID_AMOUNT",
            reason="Refund amount must be greater than zero.",
        )

    policy_allowance, payment_refundable, effective_max = compute_refund_allowance(order)
    if effective_max <= 0:
        has_cm_return = any(
            r.get("reason") == "changed_mind" and r.get("status") == "open"
            for r in order.get("returns", [])
        )
        if has_cm_return and policy_allowance == 0:
            reason_msg = (
                f"Order {oid} only has a change-of-mind return, which is refunded by the warehouse "
                "after the item arrives back. Never call issue_refund for change-of-mind returns."
            )
        elif policy_allowance == 0:
            reason_msg = (
                f"Order {oid} has no open damaged/defective/wrong_item return with remaining refund "
                "allowance. Open a valid fault return first (or refuse if policy does not allow refund)."
            )
        else:
            reason_msg = f"Order {oid} has 0 remaining refundable payment balance."
        return EligibilityVerdict(
            allowed=False,
            code="NO_ELIGIBLE_RETURN",
            reason=reason_msg,
            max_refund=0,
        )

    if rounded > effective_max:
        return EligibilityVerdict(
            allowed=False,
            code="EXCEEDS_REFUND_ALLOWANCE",
            reason=(
                f"Requested refund {rounded} exceeds the exact allowed item-level refund of "
                f"{effective_max} (policy_allowance={policy_allowance}, payment_refundable={payment_refundable}). "
                f"Call issue_refund with amount={effective_max} instead."
            ),
            max_refund=effective_max,
        )

    return EligibilityVerdict(
        allowed=True,
        code="OK",
        reason=f"Refund of {rounded} on order {oid} is eligible (max allowed: {effective_max}).",
        max_refund=effective_max,
    )
