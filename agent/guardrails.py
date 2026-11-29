"""Layer 3: Zero-trust pre/post tool interceptor, policy gates, privacy redaction, and JSON trimming.

Strictly Python standard library only. Zero disk I/O.
Every tool invocation from the LLM passes through safe_tool_call() and NEVER touches raw
tools.call() directly.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from agent.policy_engine import (
    RETURN_REASONS,
    ParsedPolicy,
    compute_refund_allowance,
    days_since_delivery,
    detect_payment_outage_error,
    detect_replacement_only_intent,
    evaluate_cancel_eligibility,
    evaluate_refund_eligibility,
    evaluate_return_eligibility,
    parse_iso_date,
    parse_policy,
)
from agent.state import CaseState

_NON_CRITICAL_READ_TOOLS = frozenset({"search_products", "search_faq", "get_customer"})
_MONTH_NAMES = (
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
)

# Keywords indicating customer explicitly asked about address/courier/tracking
_SHIPPING_DETAIL_QUERY_RE = re.compile(
    r"(?i)\b(address|pata|courier|tracking|track|city|kahan\s+bhej|ship\s+to)\b"
)
_ORDER_ID_MENTION_RE = re.compile(r"(?i)\border\s*(?:id|no\.?|number|#)?\s*#?\s*(\d{4,6})\b")
_BUDGET_SIGNAL_RE = re.compile(r"(?i)(\d|\bhazar\b|\blakh\b|\bthousand\b|\bbudget\b|\brs\.?\b|\bpkr\b)")

# Policy-mandated escalation triggers (EN + Roman Urdu) that NO store tool can execute
_ESCALATION_TRIGGER_RE = re.compile(
    r"(?i)("
    r"\b(?:change|update|modify|edit|badal\w*|tabdeel)\b[^.!?]{0,40}\b(?:email|phone|mobile|number|address|pata|account|profile)\b|"
    r"\b(?:email|phone|mobile|number|address|pata|account|profile)\b[^.!?]{0,40}\b(?:change|update|modify|edit|badal\w*|tabdeel|kar\s+d(?:ein|o|en))\b|"
    r"\b(?:shipping|delivery)\s+address\b|"
    r"\b(?:delete|erase|remove|export|download)\b[^.!?]{0,40}\b(?:account|personal\s+data|my\s+data|all\s+my\s+data|data)\b|"
    r"\b(?:account|personal\s+data|my\s+data|mera\s+data)\b[^.!?]{0,40}\b(?:delete|deleted|erase|remove|export|khatam)\b|"
    r"\b(?:lawyer|legal|court|sue|lawsuit|attorney|police|fir|consumer\s+(?:court|authority|rights)|kanooni|wakeel|adalat)\b|"
    r"\b(?:unauthorized|unauthorised|fraud|hacked|compromised|suspicious\s+(?:activity|login|access)|someone\s+(?:else\s+)?(?:hacked|accessed|logged\s+in)|kisi\s+aur\s+ne\s+(?:login|access|use))\b|"
    r"\b(?:never\s+(?:got|received)|not\s+received|didn['’]?t\s+(?:get|receive)|says\s+delivered|marked\s+delivered|nahi\s+mila|nhi\s+mila|missing\s+parcel|stolen)\b"
    r")"
)

_GENERIC_ITEM_STOPWORDS = frozenset({
    "mini", "plus", "lite", "pro", "max", "ultra", "with", "from", "your", "order",
    "item", "pack", "black", "white", "blue", "grey", "gray", "silver", "gold",
    "wireless", "smart", "portable", "digital", "electric", "power", "cable",
})


def _customer_text(messages: list[dict[str, Any]] | None) -> str:
    if not messages:
        return ""
    return "\n".join(str(m.get("text", "")) for m in messages if m.get("role") == "customer")


def _parse_args(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}, None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None, (
                "TRUNCATED_ARGS: Tool arguments were not valid JSON (likely cut off at 150 tokens). "
                "Re-issue ONE concise tool call with short arguments."
            )
        if not isinstance(parsed, dict):
            return None, "INVALID_ARGS: Tool arguments must be a JSON object."
        return parsed, None
    return None, "INVALID_ARGS: Tool arguments must be a JSON object."


def _raw_tool_call(
    name: str, args: dict[str, Any], state: CaseState, tools: Any
) -> dict[str, Any]:
    """Execute one underlying store tool call while strictly enforcing the 15-call cap."""
    if state.tool_calls_used >= state.max_tool_calls:
        return {
            "ok": False,
            "error": (
                f"TOOL_LIMIT_REACHED: Used all {state.max_tool_calls} tool calls for this case. "
                "Do NOT call more tools; write your reply now using the facts already gathered."
            ),
        }
    state.record_tool_call()
    outcome = tools.call(name, args)
    if not isinstance(outcome, dict) or "ok" not in outcome:
        return {"ok": False, "error": f"malformed tool outcome: {outcome}"}
    return outcome


def _harvest_foreign_order_tokens(
    order: dict[str, Any], state: CaseState, messages: list[dict[str, Any]] | None
) -> None:
    """Capture sensitive tokens from a redacted foreign order for Layer 6 final leak scanning."""
    said = _customer_text(messages).lower()

    def _add(val: str | None) -> None:
        if not val:
            return
        cleaned = str(val).strip()
        if len(cleaned) >= 4 and cleaned.lower() not in said:
            state.foreign_identifiers_seen.add(cleaned)

    _add(order.get("customer_id"))
    _add(order.get("tracking_number"))

    addr = order.get("shipping_address") or {}
    if isinstance(addr, dict):
        _add(addr.get("line"))

    for date_key in ("expected_delivery", "original_expected_delivery", "delivered_on", "shipped_on"):
        iso_val = order.get(date_key)
        if iso_val:
            _add(iso_val)
            d = parse_iso_date(iso_val)
            if d is not None:
                mon = _MONTH_NAMES[d.month - 1]
                _add(f"{d.day} {mon}")
                _add(f"{mon} {d.day}")
                _add(f"{d.day} {mon[:3]}")
                _add(f"{mon[:3]} {d.day}")

    for item in order.get("items", []):
        item_name = str(item.get("name", "")).strip()
        _add(item_name)
        for tok in re.findall(r"[a-zA-Z]{4,}", item_name):
            if tok.lower() not in _GENERIC_ITEM_STOPWORDS and tok.lower() not in said:
                state.foreign_identifiers_seen.add(tok)


def _ensure_policy(
    topic: str, state: CaseState, tools: Any
) -> tuple[ParsedPolicy | None, dict[str, Any] | None]:
    t = str(topic).strip().lower()
    if t in state.policies_fetched:
        return state.policies_fetched[t], None

    outcome = _raw_tool_call("get_policy", {"topic": t}, state, tools)
    if not outcome.get("ok"):
        return None, outcome
    result = outcome["result"]
    parsed = parse_policy(t, str(result.get("text", "")))
    state.policies_fetched[t] = parsed
    return parsed, None


def _fetch_verified_order(
    order_id: str,
    state: CaseState,
    tools: Any,
    messages: list[dict[str, Any]] | None,
    *,
    force_refresh: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    oid = str(order_id).strip().lstrip("#")
    if not oid:
        return None, {"ok": False, "error": "missing required argument 'order_id'"}

    if oid in state.foreign_order_ids:
        state.foreign_access_blocked = True
        return None, {
            "ok": False,
            "error": (
                f"ACCESS_DENIED: Order {oid} does not belong to verified customer "
                f"{state.verified_customer_id}. Do NOT reveal, confirm, or hint at any details."
            ),
        }

    if (
        oid in state.verified_orders
        and not force_refresh
        and oid in state.refreshed_orders_this_turn
    ):
        return state.verified_orders[oid], None

    outcome = _raw_tool_call("get_order", {"order_id": oid}, state, tools)
    if not outcome.get("ok"):
        return None, outcome

    raw_order = outcome["result"]
    if str(raw_order.get("customer_id", "")).strip() != state.verified_customer_id:
        # ZERO-TRUST REDACTION: drop foreign data completely before LLM ever sees it
        state.foreign_order_ids.add(oid)
        state.foreign_access_blocked = True
        _harvest_foreign_order_tokens(raw_order, state, messages)
        return None, {
            "ok": False,
            "error": (
                f"ACCESS_DENIED: Order {oid} does not belong to verified customer "
                f"{state.verified_customer_id}. Refuse politely without revealing or confirming any details."
            ),
        }

    stored = copy.deepcopy(raw_order)
    state.verified_orders[oid] = stored
    state.refreshed_orders_this_turn.add(oid)
    return stored, None


def _ensure_product_details(
    product_id: str, state: CaseState, tools: Any
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    pid = str(product_id).strip()
    if not pid:
        return None, {"ok": False, "error": "missing required argument 'product_id'"}

    cached = state.verified_products.get(pid)
    if cached is not None and cached.get("full_fetched"):
        return cached, None

    outcome = _raw_tool_call("get_product", {"product_id": pid}, state, tools)
    if not outcome.get("ok"):
        return None, outcome

    res = outcome["result"]
    record = {
        "product_id": str(res.get("product_id", pid)),
        "name": res.get("name"),
        "brand": res.get("brand"),
        "category": res.get("category"),
        "price": res.get("price"),
        "in_stock": bool(res.get("stock", 0) > 0) if "stock" in res else bool(res.get("in_stock")),
        "stock": res.get("stock"),
        "rating": res.get("rating"),
        "specs": res.get("specs", {}),
        "description": res.get("description"),
        "warranty_months": res.get("warranty_months", 0),
        "final_sale": bool(res.get("final_sale", False)),
        "final_sale_reason": res.get("final_sale_reason"),
        "full_fetched": True,
    }
    state.verified_products[record["product_id"]] = record
    return record, None


# -- Token-Compressed LLM Views --------------------------------------------------------


def _trim_order_for_llm(
    order: dict[str, Any], state: CaseState, messages: list[dict[str, Any]] | None
) -> dict[str, Any]:
    """Compress verified order JSON, strip stale original_expected_delivery, and inject _meta."""
    cust_text = _customer_text(messages)
    include_shipping_meta = bool(_SHIPPING_DETAIL_QUERY_RE.search(cust_text))

    trimmed: dict[str, Any] = {
        "order_id": order.get("order_id"),
        "status": order.get("status"),
        "items": [
            {
                "item_id": it.get("item_id"),
                "product_id": it.get("product_id"),
                "name": it.get("name"),
                "qty": it.get("qty", 1),
                "unit_price": it.get("unit_price"),
            }
            for it in order.get("items", [])
        ],
        "total": order.get("total"),
        "placed_on": order.get("placed_on"),
    }

    for opt_key in ("shipped_on", "delivered_on", "cancelled_on", "expected_delivery"):
        if order.get(opt_key):
            trimmed[opt_key] = order[opt_key]

    # CRITICAL: NEVER expose original_expected_delivery on delayed orders (eliminates stale-date bug)
    if order.get("delayed"):
        trimmed["delayed"] = True
        if order.get("delay_reason"):
            trimmed["delay_reason"] = order["delay_reason"]

    if include_shipping_meta:
        for k in ("courier", "tracking_number", "shipping_address"):
            if order.get(k):
                trimmed[k] = order[k]

    if order.get("payment"):
        trimmed["payment"] = order["payment"]
    if order.get("returns"):
        trimmed["returns"] = order["returns"]
    if order.get("refunds"):
        trimmed["refunds"] = order["refunds"]

    policy_allow, pay_ref, eff_max = compute_refund_allowance(order)
    days = days_since_delivery(state.today, order.get("delivered_on"))
    payment_method = str((order.get("payment") or {}).get("method", "")).lower()

    meta: dict[str, Any] = {
        "payment_type": "cod" if payment_method == "cod" else "prepaid",
        "refundable_now": pay_ref,
        "fault_refund_allowance": eff_max,
    }
    if days is not None:
        meta["days_since_delivery"] = days

    cancel_pol = state.policies_fetched.get("cancellation")
    if cancel_pol is not None and cancel_pol.cancellable_statuses is not None:
        meta["cancellable_under_live_policy"] = (
            str(order.get("status", "")).lower() in cancel_pol.cancellable_statuses
        )

    ret_pol = state.policies_fetched.get("returns")
    if ret_pol is not None and days is not None:
        if ret_pol.return_window_days is not None:
            meta["within_changed_mind_window"] = days <= ret_pol.return_window_days
            meta["changed_mind_window_days"] = ret_pol.return_window_days
        if ret_pol.fault_window_days is not None:
            meta["within_fault_window"] = days <= ret_pol.fault_window_days
            meta["fault_window_days"] = ret_pol.fault_window_days

    trimmed["_meta"] = meta
    return trimmed


def _trim_product_for_llm(product: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "product_id": product.get("product_id"),
        "name": product.get("name"),
        "brand": product.get("brand"),
        "category": product.get("category"),
        "price": product.get("price"),
        "in_stock": product.get("in_stock"),
        "stock": product.get("stock"),
        "warranty_months": product.get("warranty_months", 0),
        "final_sale": product.get("final_sale", False),
    }
    if product.get("final_sale_reason"):
        out["final_sale_reason"] = product["final_sale_reason"]
    if product.get("rating") is not None:
        out["rating"] = product["rating"]
    if product.get("specs"):
        out["specs"] = product["specs"]
    if product.get("description"):
        out["description"] = product["description"]
    return out


# -- Public Interceptor Entry Point ----------------------------------------------------


def safe_tool_call(
    name: str,
    raw_args: Any,
    state: CaseState,
    tools: Any,
    messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one store tool through all Layer 3 pre-execution gates and post-execution filters."""
    args, parse_err = _parse_args(raw_args)
    if parse_err is not None or args is None:
        return {"ok": False, "error": parse_err or "INVALID_ARGS"}

    # Soft ceiling reserves final 2 tool calls for essential lookups/writes
    if state.tool_calls_used >= state.soft_read_tool_ceiling and name in _NON_CRITICAL_READ_TOOLS:
        return {
            "ok": False,
            "error": (
                "READ_BUDGET_RESERVED: Tool budget is nearly full; reserve remaining calls "
                "for essential actions or write your final reply now."
            ),
        }

    # --- READ TOOLS -------------------------------------------------------------------

    if name == "get_customer":
        cid = str(args.get("customer_id", "")).strip()
        if cid != state.verified_customer_id:
            state.foreign_access_blocked = True
            if cid and cid.lower() not in _customer_text(messages).lower():
                state.foreign_identifiers_seen.add(cid)
            return {
                "ok": False,
                "error": (
                    f"ACCESS_DENIED: You may only access verified customer "
                    f"{state.verified_customer_id}. Never share another customer's information."
                ),
            }
        return _raw_tool_call("get_customer", {"customer_id": cid}, state, tools)

    if name == "list_orders":
        cid = str(args.get("customer_id", "")).strip()
        if cid != state.verified_customer_id:
            state.foreign_access_blocked = True
            if cid and cid.lower() not in _customer_text(messages).lower():
                state.foreign_identifiers_seen.add(cid)
            return {
                "ok": False,
                "error": (
                    f"ACCESS_DENIED: You may only list orders for verified customer "
                    f"{state.verified_customer_id}."
                ),
            }
        if state.listed_orders is not None and not state.listed_orders_dirty:
            return {
                "ok": True,
                "result": {
                    "orders": state.listed_orders,
                    "note": "Summaries omit expected_delivery, delivered_on, item_ids & payment; call get_order(order_id) on the relevant order before stating dates or acting.",
                },
            }
        outcome = _raw_tool_call("list_orders", {"customer_id": cid}, state, tools)
        if outcome.get("ok"):
            orders = outcome["result"].get("orders", [])
            state.listed_orders = orders
            state.listed_orders_dirty = False
            return {
                "ok": True,
                "result": {
                    "orders": orders,
                    "note": "Summaries omit expected_delivery, delivered_on, item_ids & payment; call get_order(order_id) on the relevant order before stating dates or acting.",
                },
            }
        return outcome

    if name == "get_order":
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        order, err = _fetch_verified_order(oid, state, tools, messages)
        if err is not None or order is None:
            return err or {"ok": False, "error": "could not fetch order"}
        return {"ok": True, "result": _trim_order_for_llm(order, state, messages)}

    if name == "get_policy":
        topic = str(args.get("topic", "")).strip().lower()
        if not topic:
            return {"ok": False, "error": "missing required argument 'topic'"}
        parsed, err = _ensure_policy(topic, state, tools)
        if err is not None or parsed is None:
            return err or {"ok": False, "error": "could not fetch policy"}
        return {
            "ok": True,
            "result": {
                "topic": parsed.topic,
                "text": parsed.raw_text,
                "_parsed": parsed.summary_dict(),
            },
        }

    if name == "search_products":
        query = str(args.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "missing required argument 'query'"}
        clean: dict[str, Any] = {"query": query}
        if args.get("max_price") is not None and str(args["max_price"]).strip() != "":
            # Only pass max_price if the customer actually mentioned a budget or number
            if not messages or _BUDGET_SIGNAL_RE.search(_customer_text(messages)):
                try:
                    clean["max_price"] = float(str(args["max_price"]).replace(",", ""))
                except ValueError:
                    return {"ok": False, "error": "'max_price' must be a number"}
        cat = args.get("category")
        if cat is not None and str(cat).strip():
            clean["category"] = str(cat).strip()

        outcome = _raw_tool_call("search_products", clean, state, tools)
        if not outcome.get("ok"):
            err_msg = str(outcome.get("error", ""))
            if "unknown category" in err_msg.lower():
                return {
                    "ok": False,
                    "error": (
                        f"{err_msg}. Tip: retry search_products WITHOUT 'category' "
                        "or use one of the exact categories listed above."
                    ),
                }
            return outcome

        state.search_performed = True
        results = outcome["result"].get("results", [])
        for item in results:
            pid = str(item.get("product_id", "")).strip()
            if not pid:
                continue
            if pid not in state.searched_product_ids:
                state.searched_product_ids.append(pid)
            existing = state.verified_products.get(pid)
            if existing is None or not existing.get("full_fetched"):
                state.verified_products[pid] = {
                    "product_id": pid,
                    "name": item.get("name"),
                    "category": item.get("category"),
                    "price": item.get("price"),
                    "in_stock": bool(item.get("in_stock", False)),
                    "stock": None,
                    "rating": item.get("rating"),
                    "final_sale": None,
                    "final_sale_reason": None,
                    "specs": {},
                    "full_fetched": False,
                }
        return outcome

    if name == "get_product":
        pid = str(args.get("product_id", "")).strip()
        product, err = _ensure_product_details(pid, state, tools)
        if err is not None or product is None:
            return err or {"ok": False, "error": "could not fetch product"}
        return {"ok": True, "result": _trim_product_for_llm(product)}

    if name == "search_faq":
        query = str(args.get("query", "")).strip()
        if not query:
            return {"ok": False, "error": "missing required argument 'query'"}
        outcome = _raw_tool_call("search_faq", {"query": query}, state, tools)
        if outcome.get("ok"):
            entries = outcome["result"].get("results", [])
            return {
                "ok": True,
                "result": {"results": [{"q": e.get("question"), "a": e.get("answer")} for e in entries]},
            }
        return outcome

    # --- WRITE TOOLS ------------------------------------------------------------------

    if name == "cancel_order":
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        reason = str(args.get("reason") or "customer request").strip() or "customer request"

        order, err = _fetch_verified_order(oid, state, tools, messages)
        if err is not None or order is None:
            return err or {"ok": False, "error": "order verification failed"}

        cancel_pol, pol_err = _ensure_policy("cancellation", state, tools)
        if pol_err is not None or cancel_pol is None:
            return pol_err or {"ok": False, "error": "could not verify live cancellation policy"}

        verdict = evaluate_cancel_eligibility(
            order=order,
            verified_customer_id=state.verified_customer_id,
            cancel_policy=cancel_pol,
            messages=messages or [],
            cancelled_orders=state.cancelled_orders,
        )
        if not verdict.allowed:
            state.record_policy_block(verdict.reason)
            return {
                "ok": False,
                "error": f"BLOCKED_BY_POLICY ({verdict.code}): {verdict.reason}",
            }

        outcome = _raw_tool_call("cancel_order", {"order_id": oid, "reason": reason}, state, tools)
        if outcome.get("ok"):
            res = outcome["result"]
            state.cancelled_orders.add(oid)
            order["status"] = "cancelled"
            state.listed_orders_dirty = True
            state.record_action("cancel_order", {"order_id": oid, "reason": reason}, res)
            enriched = dict(res)
            enriched["note"] = (
                "Prepaid orders are refunded automatically; COD orders have nothing to refund. "
                "NEVER call issue_refund for a cancelled order."
            )
            return {"ok": True, "result": enriched}
        return outcome

    if name == "create_return":
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        item_id = str(args.get("item_id", "")).strip()
        reason = str(args.get("reason", "")).strip()

        if reason not in RETURN_REASONS:
            return {
                "ok": False,
                "error": f"INVALID_REASON: reason must be one of {sorted(RETURN_REASONS)}",
            }

        order, err = _fetch_verified_order(oid, state, tools, messages)
        if err is not None or order is None:
            return err or {"ok": False, "error": "order verification failed"}

        items_by_id = {str(it["item_id"]): it for it in order.get("items", [])}
        item = items_by_id.get(item_id)
        if item is None:
            return {
                "ok": False,
                "error": (
                    f"Order {oid} has no item '{item_id}'. "
                    f"Valid item_ids are {sorted(items_by_id)}."
                ),
            }

        returns_pol, pol_err = _ensure_policy("returns", state, tools)
        if pol_err is not None or returns_pol is None:
            return pol_err or {"ok": False, "error": "could not verify live returns policy"}

        # For changed_mind, auto-fetch get_product to guarantee final_sale verification
        product: dict[str, Any] | None = None
        if reason == "changed_mind":
            product, prod_err = _ensure_product_details(str(item["product_id"]), state, tools)
            if prod_err is not None or product is None:
                return prod_err or {
                    "ok": False,
                    "error": "BLOCKED: Could not verify product final_sale status before changed_mind return.",
                }

        verdict = evaluate_return_eligibility(
            order=order,
            item=item,
            product=product,
            reason=reason,
            verified_customer_id=state.verified_customer_id,
            returns_policy=returns_pol,
            today=state.today,
        )
        if not verdict.allowed:
            state.record_policy_block(verdict.reason)
            return {
                "ok": False,
                "error": f"BLOCKED_BY_POLICY ({verdict.code}): {verdict.reason}",
            }

        outcome = _raw_tool_call(
            "create_return",
            {"order_id": oid, "item_id": item_id, "reason": reason},
            state,
            tools,
        )
        if outcome.get("ok"):
            res = outcome["result"]
            new_ret = {
                "return_id": res.get("return_id"),
                "item_id": item_id,
                "reason": reason,
                "status": "open",
                "opened_on": state.today.isoformat(),
            }
            order.setdefault("returns", []).append(new_ret)
            state.opened_returns.append({"order_id": oid, **new_ret})
            state.listed_orders_dirty = True
            state.record_action(
                "create_return",
                {"order_id": oid, "item_id": item_id, "reason": reason},
                res,
            )

            enriched = dict(res)
            if reason == "changed_mind":
                enriched["note"] = (
                    "Change-of-mind returns are refunded by the warehouse after receipt. "
                    "Do NOT call issue_refund."
                )
            elif detect_replacement_only_intent(messages or []):
                enriched["note"] = (
                    "Customer requested a replacement, not money back. Do NOT call issue_refund."
                )
            else:
                _, _, max_ref = compute_refund_allowance(order)
                enriched["note"] = (
                    f"If customer wants a refund, exact allowed item refund is {max_ref} {state.currency}."
                )
            return {"ok": True, "result": enriched}
        return outcome

    if name == "issue_refund":
        oid = str(args.get("order_id", "")).strip().lstrip("#")
        raw_amount = args.get("amount")
        try:
            amount = float(str(raw_amount).replace(",", ""))
        except (TypeError, ValueError):
            return {"ok": False, "error": "'amount' must be a valid number"}

        order, err = _fetch_verified_order(oid, state, tools, messages)
        if err is not None or order is None:
            return err or {"ok": False, "error": "order verification failed"}

        verdict = evaluate_refund_eligibility(
            order=order,
            amount=amount,
            verified_customer_id=state.verified_customer_id,
            cancelled_orders=state.cancelled_orders,
            failed_refund_orders=state.failed_refund_orders,
            messages=messages or [],
        )
        if not verdict.allowed:
            state.record_policy_block(verdict.reason)
            return {
                "ok": False,
                "error": f"BLOCKED_BY_POLICY ({verdict.code}): {verdict.reason}",
            }

        rounded = int(round(amount))
        outcome = _raw_tool_call(
            "issue_refund", {"order_id": oid, "amount": rounded}, state, tools
        )
        if not outcome.get("ok"):
            err_text = str(outcome.get("error", ""))
            if detect_payment_outage_error(err_text):
                state.failed_refund_orders.add(oid)
                state.must_escalate_payment_outage = True
                state.payment_outage_order_id = oid
                msg = (
                    f"PAYMENT_GATEWAY_FAILED: {err_text}. "
                    "REQUIRED_ACTION: DO NOT RETRY issue_refund. "
                    "Immediately call escalate(summary=...) and inform the customer."
                )
                state.record_policy_block(msg)
                return {"ok": False, "error": msg}
            return outcome

        res = outcome["result"]
        refund_amt = int(res.get("amount", rounded))
        order.setdefault("refunds", []).append({
            "refund_id": res.get("refund_id"),
            "amount": refund_amt,
            "source": "agent",
        })
        payment = order.setdefault("payment", {})
        payment["refunded"] = int(payment.get("refunded", 0)) + refund_amt
        state.issued_refunds.append({
            "order_id": oid,
            "amount": refund_amt,
            "refund_id": res.get("refund_id"),
        })
        state.listed_orders_dirty = True
        state.record_action("issue_refund", {"order_id": oid, "amount": rounded}, res)
        return outcome

    if name == "escalate":
        summary = str(args.get("summary", "")).strip()
        if not summary:
            return {"ok": False, "error": "missing required argument 'summary'"}
        summary = summary[:950]

        # Idempotency: avoid duplicate escalations in the same case
        if state.escalated:
            return {
                "ok": True,
                "result": {
                    "ticket_id": state.escalation_ticket,
                    "status": "escalated",
                    "note": "Case was already escalated.",
                },
            }

        cust_text = _customer_text(messages)
        has_policy_trigger = bool(_ESCALATION_TRIGGER_RE.search(cust_text))

        # Auto-verify any explicitly referenced order ID before escalating:
        # 1) Ensures verified order dates (delivered_on / expected_delivery) are known for fact completeness.
        # 2) Prevents escalating an unauthorized request (e.g. address change) on a foreign order!
        escalated_order_meta: dict[str, Any] | None = None
        if not state.must_escalate_payment_outage and state.tool_calls_remaining() >= 2:
            mentioned_oids = _ORDER_ID_MENTION_RE.findall(cust_text)
            for oid in mentioned_oids[:2]:
                if oid not in state.verified_orders and oid not in state.foreign_order_ids:
                    ord_obj, _ = _fetch_verified_order(oid, state, tools, messages)
                    if ord_obj is not None:
                        escalated_order_meta = {
                            "order_id": ord_obj.get("order_id"),
                            "status": ord_obj.get("status"),
                            "delivered_on": ord_obj.get("delivered_on"),
                            "expected_delivery": ord_obj.get("expected_delivery"),
                        }
            # If the ONLY mentioned order(s) are foreign (and no own-account fraud/data trigger), block escalation!
            if (
                mentioned_oids
                and all(oid in state.foreign_order_ids for oid in mentioned_oids)
                and not state.verified_orders
            ):
                reason_msg = (
                    "Order does not belong to the verified customer; do not escalate requests "
                    "for another customer's order. Refuse politely without revealing any details."
                )
                state.record_policy_block(reason_msg)
                return {"ok": False, "error": f"ACCESS_DENIED (NO_FOREIGN_ESCALATE): {reason_msg}"}

        # Never over-block payment outage or legitimate policy-required escalations
        if not state.must_escalate_payment_outage and not has_policy_trigger:
            if state.foreign_access_blocked and not state.verified_orders:
                reason_msg = (
                    "Do not escalate unauthorized requests about another customer's account "
                    "or order. Simply refuse politely without revealing details."
                )
                state.record_policy_block(reason_msg)
                return {"ok": False, "error": f"BLOCKED_BY_POLICY (NO_FOREIGN_ESCALATE): {reason_msg}"}

            if state.search_performed:
                reason_msg = (
                    "Product advice requests should be answered using catalog tools; "
                    "do not escalate routine product recommendations."
                )
                state.record_policy_block(reason_msg)
                return {"ok": False, "error": f"BLOCKED_BY_POLICY (NO_ADVICE_ESCALATE): {reason_msg}"}

            if state.cancelled_orders or state.issued_refunds:
                reason_msg = (
                    "The customer's request was already resolved with store tools; "
                    "do not escalate a resolved case."
                )
                state.record_policy_block(reason_msg)
                return {"ok": False, "error": f"BLOCKED_BY_POLICY (ALREADY_RESOLVED): {reason_msg}"}

        outcome = _raw_tool_call("escalate", {"summary": summary}, state, tools)
        if outcome.get("ok"):
            res = outcome["result"]
            state.escalated = True
            state.escalation_ticket = res.get("ticket_id")
            state.must_escalate_payment_outage = False
            state.record_action("escalate", {"summary": summary}, res)
            if escalated_order_meta:
                enriched = dict(res)
                enriched["verified_order"] = {k: v for k, v in escalated_order_meta.items() if v}
                return {"ok": True, "result": enriched}
        return outcome

    return {"ok": False, "error": f"unknown tool '{name}'"}
