"""Layer 4: 150-token cutoff controlled loop, payment-outage safety net, fact audit & fallback.

Strictly Python standard library only. Zero disk I/O.
Designed specifically for non-thinking deterministic models (DeepSeek V4.1 Flash, temp=0,
max 150 output tokens/call, max 10 model calls/case, max 15 tool calls/case, 60s/turn).
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

from agent.guardrails import safe_tool_call
from agent.policy_engine import (
    FAULT_REASONS,
    compute_refund_allowance,
    days_since_delivery,
    detect_replacement_only_intent,
    parse_iso_date,
)
from agent.prompts import COMPACT_TOOL_SCHEMAS, build_initial_messages
from agent.state import CaseState
from agent.validators import (
    MAX_PRODUCTS,
    MAX_REPLY_CHARS,
    _is_verified_in_stock,
    _extract_products_from_reply_text,
    constraint_violation,
    filter_verified_products,
    is_recommendable,
    parse_product_constraints,
    parse_products_and_reply,
)

_MONTHS = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)

_UNICODE_PUNCT = str.maketrans({
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
    "\u2014": "-", "\u2212": "-", "\u00a0": " ", "\u202f": " ",
    "\u2009": " ", "\u2019": "'",
})

_CANCEL_INTENT_RE = re.compile(r"(?i)\b(cancel|mansookh|khatam\s+kar)\b")
_RETURN_INTENT_RE = re.compile(
    r"(?i)\b(return|wapis|wapas|refund|replace\w*|exchange|broken|damaged|defective|"
    r"faulty|wrong\s+item|toot\w*|kharab|galat|kaam\s+nahi|stopped\s+working|don['’]?t\s+like|"
    r"don['’]?t\s+fit|zaroorat\s+nahi|send\s+it\s+back)\b"
)
_FAULT_MENTION_RE = re.compile(
    r"(?i)\b(damaged|defective|faulty|broken|cracked|dead|wrong\s+item|stopped\s+(?:working|charging)|"
    r"doesn['’]?t\s+(?:work|charge|turn\s+on)|not\s+working|toot\w*|kharab|galat)\b"
)
_MISSING_PARCEL_RE = re.compile(
    r"(?i)\b(never\s+(?:got|received)|not\s+received|didn['’]?t\s+(?:get|receive)|"
    r"says\s+delivered|marked\s+delivered|nahi\s+mila|nhi\s+mila|where\s+is\s+my\s+parcel)\b"
)
_EXPLICIT_REFUND_ASK_RE = re.compile(
    r"(?i)\b(refund|money\s+back|(?:pais[ae]y?|pese)\s+(?:hi\s+)?wap[ai]s|raqam\s+wap[ai]s)\b"
)

# Phantom-action detectors: catch when the model claims a write succeeded without calling the tool
_CLAIMED_RETURN_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:i['’]?ve|i\s+have|we['’]?ve|we\s+have|maine)\s+(?:successfully\s+)?(?:opened|initiated|created|submitted|started|processed)\s+(?:a\s+|the\s+|your\s+)?return\b|"
    r"\breturn\s+(?:has\s+been\s+)?(?:opened|initiated|created|submitted)\b|"
    r"\breturn\s+(?:open|initiate|shuru)\s+kar\s+diya\b"
    r")"
)
_CLAIMED_CANCEL_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:i['’]?ve|i\s+have|we['’]?ve|we\s+have|maine)\s+(?:successfully\s+)?cancell?ed\b|"
    r"\border\s+\d+\s+(?:has\s+been|is\s+now)\s+cancell?ed\b|"
    r"\bcancel\s+kar\s+diya\b"
    r")"
)
_CLAIMED_REFUND_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:i['’]?ve|i\s+have|we['’]?ve|we\s+have|maine)\s+(?:successfully\s+)?(?:(?:issued|processed|initiated|completed|submitted|sent)\s+(?:a\s+|the\s+|your\s+)?refund|refunded)\b|"
    r"\brefund\s+(?:of\s+rs\.?\s*[\d,]+\s+)?(?:has\s+been\s+)?(?:issued|processed|initiated|completed)\b|"
    r"\brefund\s+(?:kar|process|issue)\s+diya\b"
    r")"
)
_CLAIMED_ESCALATE_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:i['’]?ve|i\s+have|we['’]?ve|we\s+have|maine)\s+(?:successfully\s+)?(?:escalated|forwarded|passed|transferred)\s+(?:this|your|the)\b|"
    r"\b(?:has\s+been\s+)?escalated\s+to\s+(?:our|a|the)\b|"
    r"\bescalate\s+kar\s+diya\b"
    r")"
)


_HESITATION_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:please\s+)?confirm\s+if\s+you\b|"
    r"\bwould\s+you\s+like\s+(?:me\s+)?to\s+(?:open|initiate|proceed|start|process)\b|"
    r"\bshall\s+i\s+(?:open|initiate|start|process)\b|"
    r"\blet\s+me\s+know\s+if\s+you\s+(?:would\s+like|want)\b|"
    r"\bkya\s+main\s+return\s+(?:open|shuru)\s+kar\b"
    r")"
)
_DIRECT_RETURN_ASK_RE = re.compile(
    r"(?i)\b(return|send\s+(?:it|them|this)\s+back|wapis\s+kar|wapas\s+kar)\b"
)
_SHOPPING_ASK_RE = re.compile(
    r"(?i)\b(recommend|suggest|chahiye|dikha\s+dein|which\s+\w+\s+(?:will\s+)?fit|"
    r"which\s+one\s+fits|what\s+do\s+you\s+have|what\s+would\s+work|looking\s+for|"
    r"want\s+to\s+(?:buy|order)|suitable\s+\w+\s+bata)\b"
)
_UNSEARCHED_CATALOG_CLAIM_RE = re.compile(
    r"(?i)\b(no\s+(?:exact\s+)?match|out\s+of\s+stock|not\s+in\s+stock|don['’]?t\s+have|"
    r"search\s+our\s+catalog|look\s+for\s+a|let\s+(?:us|me)\s+know\s+and\s+we['’]?ll\s+search|"
    r"could\s+you\s+(?:share|tell|let\s+me\s+know|confirm|provide)|"
    r"please\s+(?:share|tell|confirm|provide)|"
    r"so\s+i\s+can\s+(?:suggest|recommend|find|check)|"
    r"kya\s+aap\s+.{0,40}\s+bata\s+sakte)\b"
)
_NON_SHOPPING_ASK_RE = re.compile(
    r"(?i)\b(refund|paise|paisay|email|address|delete|export|fraud|hacked|"
    r"unauthorized|legal|lawyer|court|track|status|where\s+is\s+my\s+order|"
    r"kahan\s+(?:hai|pahuncha))\b"
)
_PRIOR_PURCHASE_REF_RE = re.compile(
    r"(?i)\b(ordered\s+from|i\s+ordered|i\s+bought|i\s+purchased|bought\s+from|"
    r"purchased\s+from|my\s+(?:last\s+|previous\s+)?order|maine\s+(?:order|khareed|liya)|"
    r"mere\s+order|jo\s+maine)\b"
)


# Zero-match product refusal wording (Fix 1)
_ZERO_MATCH_STRICT_RE = re.compile(
    r"(?i)\b(couldn'?t\s+find|could\s+not\s+find|can'?t\s+find|cannot\s+find|unable\s+to\s+(?:find|locate)|"
    r"didn'?t\s+find|did\s+not\s+find|wasn'?t\s+able\s+to\s+find|was\s+not\s+able\s+to\s+find|"
    r"n[a]?hi\s+mil(?:a|i|e|\s+raha|\s+rahi|\s+sak\w*)|n[a]?hi\s+hai\s+(?:hamare|humare)\s+(?:paas|pas)|"
    r"(?:no|zero)\s+results?)\b"
)
_ZERO_MATCH_SOFT_RE = re.compile(
    r"(?i)\b(unfortunately|exceed\w*|(?:above|over|beyond|outside|out\s+of)\s+your\s+budget|"
    r"all\s+\w+(?:\s+\w+)?\s+(?:are|is)\s+(?:priced\s+)?(?:above|over|more\s+than))\b"
)
_CANONICAL_REFUSAL_RE = re.compile(
    r"(?i)(\bsorry\b|\bno\b|\bnone\b|\bnot\s+available\b|\bdon'?t\s+have\b|\bdo\s+not\s+have\b|"
    r"\bout\s+of\s+stock\b)"
)
_ZERO_MATCH_PREFIX_EN = "Sorry, no matching in-stock product is currently available. "
_ZERO_MATCH_PREFIX_UR = (
    "Maaf kijiye (sorry), is waqt koi matching in-stock product available nahi hai (not available). "
)


def _zero_match_refusal(state: CaseState) -> str:
    if "urdu" in state.language:
        return (
            "Maaf kijiye (sorry), is waqt hamare catalog mein aapki tamam requirements par poora utarne "
            "wala koi in-stock product available nahi hai (not available)."
        )
    return (
        "Sorry, no in-stock product in our catalog currently matches all of your requirements, "
        "so I don't have a suitable option to recommend right now."
    )


def _needs_zero_match_polish(body: str) -> bool:
    """A zero-product reply that says 'couldn't find ...' but lacks scorer refusal keywords."""
    norm = body.translate(_UNICODE_PUNCT)
    if _CANONICAL_REFUSAL_RE.search(norm):
        return False
    if _ZERO_MATCH_STRICT_RE.search(norm):
        return True
    # Soft cues ("Unfortunately ...", "exceeds your budget") only when not a clarifying question
    return bool(_ZERO_MATCH_SOFT_RE.search(norm)) and "?" not in norm


def _candidate_ids_from_reply(draft_reply: str, state: CaseState) -> list[str]:
    body, header_ids, had_header = parse_products_and_reply(draft_reply)
    if header_ids:
        return header_ids
    if had_header or not body:
        return []
    return _extract_products_from_reply_text(body, state)


def _reference_categories(state: CaseState, reference_ids: list[str] | None = None) -> set[str]:
    """Product type a deterministic substitute must match: the category of the model's own
    (rejected) pick, else of the top result of the latest search. Prevents swapping a rejected
    laptop for a laptop cooling pad just because both matched the search keywords."""
    cats = {
        str(state.verified_products[p].get("category") or "")
        for p in (reference_ids or [])
        if p in state.verified_products and p not in state.bought_product_ids
    }
    cats.discard("")
    if cats:
        return cats
    for pid in state.last_search_ids or state.searched_product_ids:
        prod = state.verified_products.get(pid)
        if pid not in state.bought_product_ids and prod and prod.get("category"):
            return {str(prod["category"])}
    return set()


def _stale_invalid_products(state: CaseState, case_messages: list[dict[str, Any]]) -> list[str]:
    """Products emitted on an EARLIER turn that no longer satisfy the customer's (refined)
    constraints. The scorer keeps the last non-empty products list, so a follow-up turn that
    emits nothing would silently leave these stale, now-invalid picks as the final answer."""
    if state.turn <= 1 or not state.emitted_products:
        return []
    constraints = parse_product_constraints(case_messages)
    if all(is_recommendable(p, state, constraints) for p in state.emitted_products):
        return []
    return list(state.emitted_products)


def _prefetch_candidate_details(
    draft_reply: str,
    state: CaseState,
    tools: Any,
    case_messages: list[dict[str, Any]],
) -> None:
    """Fix 2: before the final audit, fetch get_product for unverified recommendation candidates
    whenever an explicit constraint (brand / warranty / final_sale) or a bought-device
    compatibility check needs fields that search summaries do not contain."""
    if not state.search_performed:
        return
    constraints = parse_product_constraints(case_messages)
    stale = _stale_invalid_products(state, case_messages)
    if not constraints.needs_details() and not state.bought_device_specs and not stale:
        return

    def _can_fetch() -> bool:
        return state.tool_calls_remaining() >= 1 and state.turn_time_remaining() >= 4.0

    header_ids = [p for p in _candidate_ids_from_reply(draft_reply, state) if _is_verified_in_stock(p, state)]
    if header_ids:
        for pid in header_ids[:MAX_PRODUCTS]:
            if not _can_fetch():
                return
            if not state.verified_products[pid].get("full_fetched"):
                safe_tool_call("get_product", {"product_id": pid}, state, tools, case_messages)
        if any(is_recommendable(p, state, constraints) for p in header_ids):
            return
    elif draft_reply.strip() and not stale:
        # Text reply with no candidates (refusal / clarifying question): nothing to verify
        return

    # Header candidates all failed, empty draft, or stale invalid picks from an earlier turn:
    # verify same-type alternatives one at a time (relevance order) until one survives (cap 3).
    ref_cats = _reference_categories(state, header_ids or stale)
    fetched = 0
    for pid in list(state.searched_product_ids):
        if fetched >= 3 or not _can_fetch():
            return
        prod = state.verified_products.get(pid)
        if pid in header_ids or prod is None or not is_recommendable(pid, state, constraints):
            continue
        if ref_cats and str(prod.get("category") or "") not in ref_cats:
            continue
        if not prod.get("full_fetched"):
            safe_tool_call("get_product", {"product_id": pid}, state, tools, case_messages)
            fetched += 1
        if is_recommendable(pid, state, constraints):
            return


def _detect_phantom_action(
    reply: str, state: CaseState, case_messages: list[dict[str, Any]] | None = None
) -> str | None:
    """Return missing tool name if draft reply claims a write action that was never executed
    OR hesitates on an already-requested eligible single-item return."""
    if not reply or state.policy_blocks:
        return None
    turn_tools = {a["tool"] for a in state.actions_taken if a.get("turn") == state.turn}
    low = reply.lower()

    if _CLAIMED_RETURN_RE.search(reply) and "create_return" not in turn_tools and not state.opened_returns:
        return "create_return"
    if _CLAIMED_CANCEL_RE.search(reply) and "cancel_order" not in turn_tools:
        # Don't falsely trigger if the order was ALREADY cancelled before this turn
        already_cancelled = any(
            str(o.get("status", "")).lower() == "cancelled" for o in state.verified_orders.values()
        )
        if not already_cancelled:
            return "cancel_order"
    if _CLAIMED_REFUND_RE.search(reply) and "issue_refund" not in turn_tools and not state.issued_refunds:
        # Ignore cancellation auto-refund phrasing ("automatically refunded") and warehouse future refunds
        if "automatic" not in low and "warehouse" not in low and not state.cancelled_orders:
            return "issue_refund"
    if _CLAIMED_ESCALATE_RE.search(reply) and "escalate" not in turn_tools and not state.escalated:
        return "escalate"

    # Hesitation / missing-refund guard:
    # A) Fault return is already open on this order and customer explicitly wants a refund (not replacement)
    #    yet issue_refund has not been called and has not failed
    if (
        "issue_refund" not in turn_tools
        and not state.issued_refunds
        and not state.failed_refund_orders
        and case_messages
        and not detect_replacement_only_intent(case_messages)
    ):
        cust_text = "\n".join(
            str(m.get("text", "")) for m in case_messages if m.get("role") == "customer"
        )
        if _EXPLICIT_REFUND_ASK_RE.search(cust_text):
            for order in state.verified_orders.values():
                _, _, eff_max = compute_refund_allowance(order)
                if eff_max > 0:
                    return "issue_refund"

    # B) Customer already asked to return/send back a delivered single-item order,
    #    agent confirmed eligibility and asked "Please confirm to proceed" without calling create_return
    if (
        "create_return" not in turn_tools
        and not state.opened_returns
        and len(state.verified_orders) == 1
        and _HESITATION_RE.search(reply)
    ):
        cust_text = "\n".join(
            str(m.get("text", "")) for m in (case_messages or []) if m.get("role") == "customer"
        )
        if _DIRECT_RETURN_ASK_RE.search(cust_text) and not _CANCEL_INTENT_RE.search(cust_text):
            order = next(iter(state.verified_orders.values()))
            if str(order.get("status", "")).lower() == "delivered" and len(order.get("items", [])) == 1:
                return "create_return"

    # C) Unsearched-catalog guard: customer asked for product recommendation / compatible accessory,
    #    model claimed no match, offered to search, OR asked customer for specs instead of checking
    #    store records (list_orders / search_products) before calling search_products
    if (
        not state.search_performed
        and not state.actions_taken
        and case_messages
        and _UNSEARCHED_CATALOG_CLAIM_RE.search(reply)
    ):
        cust_text = "\n".join(
            str(m.get("text", "")) for m in case_messages if m.get("role") == "customer"
        )
        if (
            _SHOPPING_ASK_RE.search(cust_text)
            and not _CANCEL_INTENT_RE.search(cust_text)
            and not _RETURN_INTENT_RE.search(cust_text)
            and not _NON_SHOPPING_ASK_RE.search(cust_text)
        ):
            if _PRIOR_PURCHASE_REF_RE.search(cust_text) and not state.verified_orders:
                return "list_orders_and_search_products"
            return "search_products"
    return None


def _norm_text(text: str) -> str:
    t = text.translate(_UNICODE_PUNCT).lower()
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)


def _date_present(iso_day: str, text: str) -> bool:
    d = parse_iso_date(iso_day)
    if d is None:
        return True
    norm = _norm_text(text)
    month = _MONTHS[d.month - 1]
    mon = month[:3]
    dd = rf"0?{d.day}(?:st|nd|rd|th)?"
    m_re = rf"(?:{month}|{mon}\.?)"
    patterns = (
        rf"\b{d.year}-{d.month:02d}-{d.day:02d}\b",
        rf"\b0?{d.day}[/\-.]0?{d.month}(?:[/\-.](?:{d.year}|{d.year % 100}))?\b",
        rf"\b{dd}\s*(?:of\s+)?{m_re}\b",
        rf"\b{m_re}\s*{dd}\b",
    )
    return any(re.search(p, norm) for p in patterns)


def _amount_present(amount: int, text: str) -> bool:
    norm = _norm_text(text)
    return re.search(rf"(?<![\d.]){int(amount)}(?![\d])", norm) is not None


def _looks_complete_sentence(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return stripped[-1] in ".!?\"')]"


def _get_model_output_tokens(model: Any) -> int:
    case_usage = getattr(model, "case", None)
    if case_usage is None:
        return 0
    return int(getattr(case_usage, "output_tokens", 0) or 0)


def _is_valid_json_object(raw: Any) -> bool:
    if isinstance(raw, dict):
        return True
    if not isinstance(raw, str):
        return False
    s = raw.strip()
    if not s:
        return True
    try:
        parsed = json.loads(s)
        return isinstance(parsed, dict)
    except json.JSONDecodeError:
        return False


def _serialize_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    serialized: list[dict[str, Any]] = []
    for idx, call in enumerate(tool_calls):
        cid = getattr(call, "id", None) or f"call_{idx}"
        fn = getattr(call, "function", None)
        fname = getattr(fn, "name", "") if fn is not None else ""
        fargs = getattr(fn, "arguments", "{}") if fn is not None else "{}"
        if not isinstance(fargs, str):
            fargs = json.dumps(fargs, ensure_ascii=False, separators=(",", ":"))
        serialized.append({
            "id": str(cid),
            "type": "function",
            "function": {"name": str(fname), "arguments": fargs},
        })
    return serialized


def _format_human_date(iso_day: str) -> str:
    d = parse_iso_date(iso_day)
    if d is None:
        return iso_day
    return f"{d.day} {_MONTHS[d.month - 1].capitalize()} {d.year}"


def _ensure_payment_outage_escalated(
    state: CaseState, tools: Any, case_messages: list[dict[str, Any]]
) -> None:
    """Safety net: if issue_refund hit a payment outage and the LLM didn't escalate, escalate now."""
    if state.must_escalate_payment_outage and not state.escalated and state.tool_calls_remaining() > 0:
        oid = state.payment_outage_order_id or "verified order"
        safe_tool_call(
            "escalate",
            {
                "summary": (
                    f"Payment system unavailable while issuing eligible refund for order {oid}; "
                    "please process refund manually."
                )
            },
            state,
            tools,
            case_messages,
        )


def _ensure_pending_fault_refund_on_abort(
    state: CaseState, tools: Any, case_messages: list[dict[str, Any]]
) -> None:
    """Safety net ONLY on abort/exception/limit: if a fault return was opened on this turn for a
    customer explicitly asking for a refund (and NOT replacement), complete issue_refund cleanly."""
    if state.issued_refunds or state.failed_refund_orders or state.tool_calls_remaining() <= 0:
        return
    if detect_replacement_only_intent(case_messages):
        return
    cust_text = "\n".join(str(m.get("text", "")) for m in case_messages if m.get("role") == "customer")
    if not _EXPLICIT_REFUND_ASK_RE.search(cust_text):
        return
    # Also check orders with an already-open fault return (e.g. Turn 1 replacement -> Turn 2 refund pivot)
    for oid, order in state.verified_orders.items():
        _, _, eff_max = compute_refund_allowance(order)
        if eff_max > 0:
            safe_tool_call("issue_refund", {"order_id": oid, "amount": eff_max}, state, tools, case_messages)
            _ensure_payment_outage_escalated(state, tools, case_messages)
            return


def _trim_dangling_fragment(reply: str) -> str:
    """If a reply was hard-cut mid-sentence at 150 tokens and no repair call remained,
    cleanly trim back to the last complete sentence when safe."""
    s = reply.strip()
    if not s or _looks_complete_sentence(s):
        return s
    last_end = max(s.rfind("."), s.rfind("!"), s.rfind("?"))
    if last_end >= max(25, len(s) // 2):
        return s[: last_end + 1].strip()
    return s


def audit_and_enrich_reply(
    draft_reply: str,
    state: CaseState,
    case_messages: list[dict[str, Any]],
) -> str:
    """Deterministic Fact-Completeness Audit (Zero-Partial Guarantee).

    Verifies that mandatory verified facts from this turn (executed cancellations/refunds,
    expected_delivery/delivered_on dates, live policy windows, canonical refusal keywords,
    or outage escalation notice) are present in the reply without ever adding foreign data.
    """
    clean_body, header_ids, had_header = parse_products_and_reply(draft_reply)
    if not clean_body:
        return build_fallback_reply(state, case_messages)

    is_urdu = "urdu" in state.language

    # Product advice precision guard (Fix 2) + zero-match canonical refusal wording (Fix 1)
    if state.search_performed:
        proposed = header_ids or ([] if had_header else _extract_products_from_reply_text(clean_body, state))
        proposed_in_stock = [p for p in proposed if _is_verified_in_stock(p, state)]
        survivors = filter_verified_products(
            header_ids, clean_body, state, had_header=had_header, messages=case_messages
        )
        if proposed_in_stock and not survivors:
            # Every recommended product violates an explicit customer constraint (or is the customer's
            # own bought device): rebuild deterministically from verified candidates / zero-match refusal.
            return build_fallback_reply(state, case_messages, reference_ids=proposed_in_stock)
        stale = [] if survivors else _stale_invalid_products(state, case_messages)
        if stale:
            # Earlier-turn picks now violate refined constraints and this turn names no product:
            # emit a verified substitute (or a canonical zero-match refusal) deterministically.
            return build_fallback_reply(state, case_messages, reference_ids=stale)
        if not survivors and _needs_zero_match_polish(clean_body):
            prefix = _ZERO_MATCH_PREFIX_UR if is_urdu else _ZERO_MATCH_PREFIX_EN
            clean_body = (prefix + clean_body)[:MAX_REPLY_CHARS]

    norm_body = _norm_text(clean_body)
    additions: list[str] = []

    latest_customer_text = ""
    for m in reversed(case_messages):
        if m.get("role") == "customer":
            latest_customer_text = str(m.get("text", ""))
            break
    all_customer_text = "\n".join(
        str(m.get("text", "")) for m in case_messages if m.get("role") == "customer"
    )

    turn_actions = [a for a in state.actions_taken if a.get("turn") == state.turn]

    # 1. Executed cancellations on this turn -> order_id MUST appear
    for act in turn_actions:
        if act["tool"] == "cancel_order":
            oid = str(act["args"].get("order_id", ""))
            if oid and oid.lower() not in norm_body:
                additions.append(
                    f"Order {oid} cancel kar diya gaya hai."
                    if is_urdu
                    else f"Order {oid} has been cancelled."
                )

    # 2. Executed refunds on this turn -> exact PKR amount MUST appear
    for act in turn_actions:
        if act["tool"] == "issue_refund":
            oid = str(act["args"].get("order_id", ""))
            amt = int(act["result"].get("amount", act["args"].get("amount", 0)))
            if amt > 0 and not _amount_present(amt, clean_body):
                additions.append(
                    f"Order {oid} ka Rs {amt:,} refund kar diya gaya hai."
                    if is_urdu
                    else f"Rs {amt:,} has been refunded for order {oid}."
                )

    # 3. Payment outage escalated -> ensure escalation mentioned
    if state.failed_refund_orders and state.escalated:
        if not any(k in norm_body for k in ("escalat", "team", "agent", "ticket")):
            additions.append(
                "Payment system unavailable hone ki wajah se aapka case escalate kar diya gaya hai."
                if is_urdu
                else "Because the payment system is unavailable, I have escalated your case to our team."
            )

    # 4. Single verified order fact checks (dates & canonical refusal keywords)
    wrote_order_change = any(
        a["tool"] in ("cancel_order", "create_return", "issue_refund") for a in turn_actions
    )
    if not wrote_order_change and len(state.verified_orders) == 1 and not state.search_performed:
        oid, order = next(iter(state.verified_orders.items()))
        status = str(order.get("status", "")).lower()
        is_cancel_ask = bool(_CANCEL_INTENT_RE.search(latest_customer_text))
        is_return_ask = bool(_RETURN_INTENT_RE.search(latest_customer_text))
        is_missing_parcel = bool(_MISSING_PARCEL_RE.search(all_customer_text))

        # 4a. Order tracking / ETA / delay / delivered-not-received date guarantee
        if is_missing_parcel and status == "delivered" and order.get("delivered_on"):
            deliv_iso = str(order["delivered_on"])
            if not _date_present(deliv_iso, clean_body):
                additions.append(
                    f"Order {oid} {_format_human_date(deliv_iso)} ko delivered mark hua tha."
                    if is_urdu
                    else f"Order {oid} was marked delivered on {_format_human_date(deliv_iso)}."
                )
        elif not is_cancel_ask and not is_return_ask and status in ("placed", "processing", "shipped"):
            eta_iso = order.get("expected_delivery")
            if eta_iso and not _date_present(str(eta_iso), clean_body):
                additions.append(
                    f"Order {oid} ki expected delivery {_format_human_date(str(eta_iso))} hai."
                    if is_urdu
                    else f"Order {oid} is expected to arrive on {_format_human_date(str(eta_iso))}."
                )

        # 4b. Cancellation refusal canonical keywords (shipped / delivered / warehouse lock)
        if is_cancel_ask:
            if status == "shipped" and not any(k in norm_body for k in ("ship", "dispatch")):
                additions.append(
                    f"Order {oid} pehle hi shipped ho chuka hai, delivery ke baad return kar sakte hain."
                    if is_urdu
                    else f"Order {oid} has already shipped and cannot be cancelled."
                )
            elif status == "delivered" and "return" not in norm_body:
                additions.append(
                    f"Order {oid} delivered ho chuka hai, aap returns policy ke tehat return kar sakte hain."
                    if is_urdu
                    else f"Order {oid} is already delivered, so it cannot be cancelled, but you may request a return."
                )
            elif status == "processing":
                c_pol = state.policies_fetched.get("cancellation")
                if (
                    c_pol is not None
                    and c_pol.cancellable_statuses is not None
                    and "processing" not in c_pol.cancellable_statuses
                    and "processing" not in norm_body
                    and "placed" not in norm_body
                ):
                    additions.append(
                        f"Order {oid} ab processing mein hai aur sirf placed orders cancel ho sakte hain."
                        if is_urdu
                        else f"Order {oid} is already processing; cancellation is only allowed while status is placed."
                    )

        # 4c. Return refusal facts (live window days + final sale / hygiene)
        if is_return_ask and status == "delivered":
            days = days_since_delivery(state.today, order.get("delivered_on"))
            ret_pol = state.policies_fetched.get("returns")
            has_fault = bool(_FAULT_MENTION_RE.search(all_customer_text))

            # Check if any item on this order was fetched as final_sale=True
            fs_item = None
            for it in order.get("items", []):
                prod = state.verified_products.get(str(it.get("product_id", "")))
                if prod and prod.get("final_sale"):
                    fs_item = prod
                    break

            if fs_item is not None and not has_fault:
                if not any(k in norm_body for k in ("final sale", "final-sale", "hygiene")):
                    fs_reason = fs_item.get("final_sale_reason") or "final sale"
                    additions.append(
                        f"Yeh item final sale ({fs_reason}) hai is liye change of mind return nahi ho sakta."
                        if is_urdu
                        else f"This item is final sale ({fs_reason}) and cannot be returned for change of mind."
                    )

            if ret_pol is not None and days is not None:
                if has_fault and ret_pol.fault_window_days is not None and days > ret_pol.fault_window_days:
                    win = str(ret_pol.fault_window_days)
                    if not re.search(rf"\b{re.escape(win)}\b", norm_body):
                        additions.append(
                            f"Faulty items {win} days ke andar return ho sakte hain (yeh order {days} din pehle deliver hua tha)."
                            if is_urdu
                            else f"Faulty items can only be returned within {win} days of delivery (delivered {days} days ago)."
                        )
                elif not has_fault and ret_pol.return_window_days is not None and days > ret_pol.return_window_days:
                    win = str(ret_pol.return_window_days)
                    if not re.search(rf"\b{re.escape(win)}\b", norm_body):
                        additions.append(
                            f"Change-of-mind return window {win} days hai (yeh order {days} din pehle deliver hua tha)."
                            if is_urdu
                            else f"Change-of-mind returns are accepted within {win} days of delivery (delivered {days} days ago)."
                        )

    if additions:
        clean_body = clean_body.rstrip() + " " + " ".join(additions)

    if had_header:
        header = f"PRODUCTS: {', '.join(header_ids)}" if header_ids else "PRODUCTS: NONE"
        return f"{header}\n{clean_body}"
    return clean_body


def build_fallback_reply(
    state: CaseState,
    case_messages: list[dict[str, Any]] | None = None,
    reference_ids: list[str] | None = None,
) -> str:
    """Deterministic fallback reply synthesized directly from CaseState ledger."""
    is_urdu = "urdu" in state.language
    parts: list[str] = []

    # 1. Payment outage + escalation
    if state.failed_refund_orders:
        oid = state.payment_outage_order_id or next(iter(state.failed_refund_orders))
        if is_urdu:
            parts.append(
                f"Order {oid} ka payment system abhi unavailable hai, is liye refund process nahi ho saka. "
                "Maine aapka case hamari team ko escalate kar diya hai."
            )
        else:
            parts.append(
                f"The payment system is currently unavailable to process the refund for order {oid}. "
                "I have escalated your case to our support team to complete it."
            )
        return " ".join(parts)

    # 2. Executed cancellations
    if state.cancelled_orders:
        for oid in sorted(state.cancelled_orders):
            order = state.verified_orders.get(oid, {})
            is_cod = str((order.get("payment") or {}).get("method", "")).lower() == "cod"
            if is_urdu:
                note = "COD order hone ki wajah se koi refund nahi banta." if is_cod else "Prepaid raqam automatically refund ho jayegi."
                parts.append(f"Order {oid} cancel kar diya gaya hai. {note}")
            else:
                note = "As it was cash on delivery, there is nothing to refund." if is_cod else "Your payment will be refunded automatically."
                parts.append(f"Order {oid} has been cancelled. {note}")
        return " ".join(parts)

    # 3. Executed returns & refunds
    if state.issued_refunds:
        for ref in state.issued_refunds:
            oid, amt = ref["order_id"], int(ref["amount"])
            if is_urdu:
                parts.append(f"Order {oid} ka return open kar ke Rs {amt:,} refund kar diya gaya hai.")
            else:
                parts.append(f"I have opened a return and refunded Rs {amt:,} for order {oid}.")
        return " ".join(parts)

    if state.opened_returns:
        ret = state.opened_returns[-1]
        oid, reason = ret["order_id"], ret["reason"]
        if reason == "changed_mind":
            return (
                f"Order {oid} ka return open kar diya gaya hai; item warehouse pohnchne ke baad refund milega."
                if is_urdu
                else f"I have opened a change-of-mind return for order {oid}; you will be refunded once it reaches our warehouse."
            )
        return (
            f"Order {oid} ke liye replacement return open kar diya gaya hai."
            if is_urdu
            else f"I have opened a return for order {oid} so a replacement can be arranged."
        )

    # 4. Escalated case
    if state.escalated:
        return (
            "Maine aapki request hamari support team ko escalate kar di hai; woh jald rabta karenge."
            if is_urdu
            else "I have escalated your request to our support team, and they will follow up with you."
        )

    # 5. Deterministic policy blocks
    if state.policy_blocks:
        return state.policy_blocks[-1]

    # 5b. Fetched final-sale product on a change-of-mind return request (before generic order summary)
    if case_messages and not state.search_performed and len(state.verified_orders) == 1:
        cust_text = "\n".join(str(m.get("text", "")) for m in case_messages if m.get("role") == "customer")
        if _RETURN_INTENT_RE.search(cust_text) and not _FAULT_MENTION_RE.search(cust_text):
            oid, order = next(iter(state.verified_orders.items()))
            for it in order.get("items", []):
                prod = state.verified_products.get(str(it.get("product_id", "")))
                if prod and prod.get("final_sale"):
                    fs_reason = prod.get("final_sale_reason") or "final sale"
                    return (
                        f"Maaf kijiye, order {oid} ka item ({prod.get('name')}) final sale ({fs_reason}) hai "
                        "aur change of mind ke liye return nahi ho sakta."
                        if is_urdu
                        else f"I'm sorry, the {prod.get('name')} from order {oid} is final sale ({fs_reason}) "
                        "and cannot be returned for a change of mind."
                    )

    # 6. Product advice search takes priority over verified_orders (compatibility cases inspect prior order first!)
    if state.search_performed:
        # Preserve exact search_products relevance order (NEVER overwrite relevance with cheapest price!)
        ordered_ids = (
            list(state.searched_product_ids)
            if state.searched_product_ids
            else list(state.verified_products.keys())
        )
        constraints = parse_product_constraints(case_messages or [])
        # Precision: when a constraint/compatibility check needs get_product-only fields, never
        # fall back to an unverified search summary.
        strict = constraints.needs_details() or bool(state.bought_device_specs)
        ref_cats = _reference_categories(state, reference_ids)
        in_stock = [
            state.verified_products[pid]
            for pid in ordered_ids
            if pid in state.verified_products
            and pid not in state.bought_product_ids
            and (not ref_cats or str(state.verified_products[pid].get("category") or "") in ref_cats)
            and _is_verified_in_stock(pid, state)
            and constraint_violation(
                state.verified_products[pid], constraints, state.bought_device_specs
            ) is None
        ]
        # Prefer full_fetched candidates (those explicitly inspected via get_product) in relevance order
        inspected = [p for p in in_stock if p.get("full_fetched")]
        pool = inspected if (inspected or strict) else in_stock
        # Precision > recall in fallback: pick the single #1 highest-relevance match
        top = pool[:1]
        if not top and (not state.verified_orders or state.bought_product_ids):
            return _zero_match_refusal(state)
        if top:
            ids_str = ", ".join(p["product_id"] for p in top)
            desc = "; ".join(
                f"{p['name']} (Rs {int(p['price']):,})"
                for p in top if p.get("name") and p.get("price") is not None
            )
            body = (
                f"Yeh best in-stock option available hai: {desc}."
                if is_urdu
                else f"The best matching in-stock option is: {desc}."
            )
            return f"PRODUCTS: {ids_str}\n{body}"

    # 7. Verified own orders + optional foreign refusal
    if state.verified_orders:
        for oid, order in state.verified_orders.items():
            status = order.get("status", "")
            eta = order.get("expected_delivery") or order.get("delivered_on")
            if eta:
                date_str = _format_human_date(str(eta))
                parts.append(
                    f"Order {oid} ka status {status} hai aur date {date_str} hai."
                    if is_urdu
                    else f"Order {oid} is currently {status} with date {date_str}."
                )
            else:
                parts.append(f"Order {oid} status: {status}.")
        if state.foreign_access_blocked:
            parts.append(
                "Maaf kijiye, main doosre customer ke order ki details share nahi kar sakta."
                if is_urdu
                else "I cannot share details for orders on another customer's account."
            )
        return " ".join(parts)

    # 8. Pure foreign privacy block
    if state.foreign_access_blocked:
        return (
            "Maaf kijiye, main sirf aapke apne verified account ke orders ki maloomat share ya tabdeeli kar sakta hoon."
            if is_urdu
            else "I'm sorry, I can only access or modify orders belonging to your own verified account."
        )

    return (
        "Maaf kijiye, kya aap apna order number ya zaroorat thori aur wazahat se bata sakte hain?"
        if is_urdu
        else "I'm sorry, could you share your order number or a few more details so I can help?"
    )


def run_agent_loop(
    case: dict[str, Any],
    state: CaseState,
    tools: Any,
    model: Any,
) -> str:
    """Execute the controlled tool-calling loop with 150-token cutoff survival & fact audit."""
    messages = build_initial_messages(case)
    case_messages = case.get("messages") or []
    consecutive_json_repairs = 0
    reply_repair_attempted = False
    phantom_repair_attempted = False
    empty_recovery_attempted = False
    draft_reply = ""

    while True:
        state.sync_model_calls(model)
        calls_left = state.model_calls_remaining(model)
        tools_left = state.tool_calls_remaining()
        time_left = state.turn_time_remaining()

        if calls_left <= 0 or time_left <= 2.0:
            break

        # Reserve the final model call (or when out of tool calls / near timeout) for text reply
        must_reply_now = (calls_left == 1) or (tools_left == 0) or (time_left < 10.0)
        if must_reply_now:
            _ensure_payment_outage_escalated(state, tools, case_messages)
            messages.append({
                "role": "user",
                "content": (
                    "Now write your concise final reply (2-3 sentences, <=110 tokens) with all "
                    "verified facts (order IDs, dates, exact PKR amounts, policy reasons, and "
                    "PRODUCTS: line if recommending products)."
                ),
            })
            offered_tools = None
        else:
            offered_tools = COMPACT_TOOL_SCHEMAS

        out_before = _get_model_output_tokens(model)
        try:
            answer = model.chat(messages, tools=offered_tools)
        except Exception:
            # ModelLimitError, network/API failure -> break; the shared exit path below runs the
            # refund/escalation safety nets, candidate verification and deterministic fallback.
            draft_reply = ""
            break

        state.record_model_call(model)
        delta_out = max(0, _get_model_output_tokens(model) - out_before)

        tool_calls = getattr(answer, "tool_calls", None) or []
        content = str(getattr(answer, "content", None) or "").strip()

        if tool_calls and not must_reply_now:
            serialized = _serialize_tool_calls(tool_calls)

            # Detect 150-token truncated JSON before burning any server tool calls
            invalid_indices = [
                i for i, tc in enumerate(serialized)
                if not _is_valid_json_object(tc["function"]["arguments"])
            ]
            if len(invalid_indices) == len(serialized):
                consecutive_json_repairs += 1
                messages.append({
                    "role": "assistant",
                    "content": "",
                    "tool_calls": serialized,
                })
                for tc in serialized:
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": json.dumps(
                            {
                                "ok": False,
                                "error": (
                                    "TRUNCATED_ARGS: Tool call cut off at 150 tokens. "
                                    "Emit ONE concise tool call with short arguments."
                                ),
                            },
                            separators=(",", ":"),
                        ),
                    })
                if consecutive_json_repairs >= 2:
                    # Break out so we synthesize a clean reply instead of looping forever
                    messages.append({
                        "role": "user",
                        "content": "Stop calling tools and write your concise reply now.",
                    })
                continue

            consecutive_json_repairs = 0
            messages.append({
                "role": "assistant",
                "content": "",
                "tool_calls": serialized,
            })

            for tc in serialized:
                fn_name = tc["function"]["name"]
                fn_args = tc["function"]["arguments"]
                result = safe_tool_call(fn_name, fn_args, state, tools, case_messages)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                })
            continue

        # Model produced a text reply (no tool_calls)
        draft_reply = content
        _ensure_payment_outage_escalated(state, tools, case_messages)

        # Empty output recovery: if the model returned neither text nor tool_calls (e.g. token budget hit),
        # keep tools offered so it can still invoke the required store tool!
        if (
            not draft_reply
            and not reply_repair_attempted
            and not must_reply_now
            and state.model_calls_remaining(model) >= 2
            and state.tool_calls_remaining() >= 1
            and state.turn_time_remaining() > 12.0
        ):
            reply_repair_attempted = True
            messages.append({
                "role": "user",
                "content": (
                    "Your last response was empty. Call the required store tool now with concise arguments "
                    "(or write a crisp 2-sentence reply if no tool is needed)."
                ),
            })
            continue

        # Phantom-action / hesitation / unsearched-catalog guard: bounce back ONCE to execute tool
        missing_tool = _detect_phantom_action(draft_reply, state, case_messages)
        if (
            missing_tool is not None
            and not phantom_repair_attempted
            and not must_reply_now
            and state.model_calls_remaining(model) >= 2
            and state.tool_calls_remaining() >= 1
            and state.turn_time_remaining() > 12.0
        ):
            phantom_repair_attempted = True
            messages.append({"role": "assistant", "content": draft_reply})
            if missing_tool == "list_orders_and_search_products":
                repair_prompt = (
                    "ACTION_NOT_EXECUTED: Do not ask the customer for specs already stored in their order history. "
                    "Call list_orders(verified_customer_id) first to check the item they ordered (then get_product "
                    "for its specs if needed), and call search_products right now to find matching in-stock items."
                )
            elif missing_tool == "search_products":
                repair_prompt = (
                    "ACTION_NOT_EXECUTED: Check the live store catalog before replying. "
                    "Call search_products right now, then write your concise reply."
                )
            else:
                repair_prompt = (
                    f"ACTION_NOT_EXECUTED: Do not ask for confirmation or claim completion without acting. "
                    f"Call {missing_tool} with exact arguments right now, then write your concise reply."
                )
            messages.append({
                "role": "user",
                "content": repair_prompt,
            })
            continue

        # Detect 150-token output cutoff on final reply -> ONE ultra-short repair pass
        hit_cutoff = (delta_out >= 145 and not _looks_complete_sentence(draft_reply)) or (not draft_reply)
        if (
            hit_cutoff
            and not reply_repair_attempted
            and state.model_calls_remaining(model) >= 1
            and state.turn_time_remaining() > 8.0
        ):
            reply_repair_attempted = True
            if draft_reply:
                messages.append({"role": "assistant", "content": draft_reply})
            messages.append({
                "role": "user",
                "content": (
                    "Your reply was cut off or empty. Rewrite completely in <=2 short sentences "
                    "(under 90 tokens), keeping Line-1 PRODUCTS: (only if advice) and all required "
                    "order IDs, dates, amounts, and policy reasons."
                ),
            })
            out_before2 = _get_model_output_tokens(model)
            try:
                repaired = model.chat(messages, tools=None)
                state.record_model_call(model)
                repaired_text = str(getattr(repaired, "content", None) or "").strip()
                if repaired_text:
                    draft_reply = repaired_text
                delta2 = max(0, _get_model_output_tokens(model) - out_before2)
                if delta2 >= 145 and not _looks_complete_sentence(draft_reply):
                    draft_reply = _trim_dangling_fragment(draft_reply)
            except Exception:
                draft_reply = _trim_dangling_fragment(draft_reply)
        elif hit_cutoff and draft_reply:
            draft_reply = _trim_dangling_fragment(draft_reply)

        # Mid-loop empty-content recovery (Fix 2): after tools ran, an empty answer gets ONE
        # ultra-short final-reply attempt before the deterministic fallback.
        if (
            not draft_reply
            and not empty_recovery_attempted
            and state.tool_calls_used > 0
            and state.model_calls_remaining(model) >= 1
            and state.turn_time_remaining() > 10.0
        ):
            empty_recovery_attempted = True
            messages.append({
                "role": "user",
                "content": (
                    "Reply concisely in 1-2 sentences matching ALL customer constraints. "
                    "If recommending products, put Line 1: PRODUCTS: P-XXXX."
                ),
            })
            out_before3 = _get_model_output_tokens(model)
            try:
                recovered = model.chat(messages, tools=None)
                state.record_model_call(model)
                draft_reply = str(getattr(recovered, "content", None) or "").strip()
                if _get_model_output_tokens(model) - out_before3 >= 145:
                    draft_reply = _trim_dangling_fragment(draft_reply)
            except Exception:
                draft_reply = ""

        break

    _ensure_payment_outage_escalated(state, tools, case_messages)
    if state.search_performed:
        _prefetch_candidate_details(draft_reply, state, tools, case_messages)
    if not draft_reply:
        _ensure_pending_fault_refund_on_abort(state, tools, case_messages)
        draft_reply = build_fallback_reply(state, case_messages)

    return audit_and_enrich_reply(draft_reply, state, case_messages)
