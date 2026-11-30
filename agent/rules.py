"""The store's rules, read live from get_policy (they change during the live final), and the
guard that every write must pass. The checks mirror what the scorer applies, so a write the
guard allows is never a policy violation.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from agent.core import Ctx

DEFAULTS: dict[str, Any] = {"cancellable": ["placed", "processing"], "return_days": 14,
                            "fault_days": 30, "refund_days": 5}
FAULT_REASONS = ("damaged", "defective", "wrong_item")


def policy_text(ctx: Ctx, topic: str) -> str:
    ok, res = ctx.call("get_policy", topic=topic)
    if ok and isinstance(res, dict):
        return str(res.get("text", ""))
    return ""


def params(ctx: Ctx, *topics: str) -> dict[str, Any]:
    """Live policy numbers. Reads only the topics asked for; defaults if a read fails."""
    p = dict(DEFAULTS)
    if "cancellation" in topics:
        text = policy_text(ctx, "cancellation")
        m = re.search(r"status is ([a-z_ ,]+?)\.", text)
        if m:
            statuses = [s.strip() for s in re.split(r",| or | and ", m.group(1)) if s.strip()]
            if statuses:
                p["cancellable"] = statuses
        m = re.search(r"within (\d+) working days", text)
        if m:
            p["refund_days"] = int(m.group(1))
    if "returns" in topics:
        text = policy_text(ctx, "returns")
        m = re.search(r"change of mind[^.]*?within (\d+) days", text, re.I)
        if m:
            p["return_days"] = int(m.group(1))
        m = re.search(r"wrong items can be returned within (\d+) days", text, re.I) or \
            re.search(r"damaged[^.]*?within (\d+) days", text, re.I)
        if m:
            p["fault_days"] = int(m.group(1))
    return p


def days_since(ctx: Ctx, iso_day: str | None) -> int | None:
    if not iso_day:
        return None
    try:
        return (ctx.today - date.fromisoformat(str(iso_day))).days
    except ValueError:
        return None


def owns(ctx: Ctx, order: dict[str, Any]) -> bool:
    return str(order.get("customer_id", "")) == ctx.cid


def can_cancel(ctx: Ctx, order: dict[str, Any], p: dict[str, Any]) -> bool:
    return owns(ctx, order) and order.get("status") in p["cancellable"]


def return_check(ctx: Ctx, order: dict[str, Any], reason: str, p: dict[str, Any],
                 product: dict[str, Any] | None) -> tuple[bool, str]:
    """(allowed, why_not). why_not: foreign | not_delivered | fault_window | final_sale | window"""
    if not owns(ctx, order):
        return False, "foreign"
    days = days_since(ctx, order.get("delivered_on"))
    if order.get("status") != "delivered" or days is None:
        return False, "not_delivered"
    if reason in FAULT_REASONS:
        return (days <= p["fault_days"], "fault_window")
    if product and product.get("final_sale"):
        return False, "final_sale"
    return (days <= p["return_days"], "window")


def refund_allowance(order: dict[str, Any]) -> int:
    """What the policy allows to refund now: faulty items with an open return, less refunds
    already issued by an agent (cancellation refunds don't count)."""
    items = {i["item_id"]: i for i in order.get("items", [])}
    allowed = 0
    for ret in order.get("returns", []) or []:
        if ret.get("reason") in FAULT_REASONS and ret.get("status") == "open" and ret.get("item_id") in items:
            item = items[ret["item_id"]]
            allowed += int(item.get("unit_price", 0)) * int(item.get("qty", 1))
    already = sum(int(r.get("amount", 0)) for r in order.get("refunds", []) or [] if r.get("source") == "agent")
    return max(0, allowed - already)


def refundable(order: dict[str, Any]) -> int:
    pay = order.get("payment", {}) or {}
    return int(pay.get("amount_paid", 0)) - int(pay.get("refunded", 0))
