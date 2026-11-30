"""Finding the order (and item) a customer means, and keeping other customers' orders out.

An order number in the text is fetched and checked against the verified customer. Without a
number, the customer's own orders are matched by item words, then by a catalogue search for
the item type ("watch" finds "Pulse Classic"), then narrowed by what the request needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterator

from agent.core import Ctx
from agent.rules import owns

STOP = {"my", "the", "a", "an", "order", "from", "of", "for", "and", "with", "mera", "meri", "mere",
        "wala", "wali", "jo", "ka", "ki", "ke", "item", "items", "product", "one", "it", "this",
        "that", "your", "store", "new", "set", "pack", "pair"}


@dataclass
class Found:
    owned: list[dict[str, Any]] = field(default_factory=list)
    foreign: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    choices: list[dict[str, Any]] = field(default_factory=list)   # ambiguous: ask which
    none: bool = False                                               # customer has no orders
    reason: str | None = None                                        # kept for the follow-up turn
    want: str | None = None


def get_order(ctx: Ctx, oid: str) -> dict[str, Any] | None:
    ok, res = ctx.call("get_order", order_id=str(oid))
    return res if ok and isinstance(res, dict) else None


def list_orders(ctx: Ctx) -> list[dict[str, Any]]:
    ok, res = ctx.call("list_orders", customer_id=ctx.cid)
    if ok and isinstance(res, dict):
        return [o for o in res.get("orders", []) if isinstance(o, dict)]
    return []


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in STOP and len(w) > 1]


def _pref(a: str, b: str) -> bool:
    """Same word, or one is a prefix/suffix of the other: blender~blend, earbuds~buds, watch~smartwatch."""
    if a == b:
        return True
    return len(a) >= 4 and len(b) >= 4 and (a.startswith(b) or b.startswith(a) or a.endswith(b) or b.endswith(a))


def name_match(query: str, name: str) -> float:
    """Share of the item words that match the product name. Two words may also match one
    compound name word ("air fryer" ~ "AirFry")."""
    q, n = _words(query), _words(name)
    if not q or not n:
        return 0.0
    hit = [any(_pref(w, x) for x in n) for w in q]
    for i in range(len(q) - 1):
        pair = q[i] + q[i + 1]
        if any(x.isalpha() and len(x) >= 5 and _pref(pair, x) for x in n):
            hit[i] = hit[i + 1] = True
    return sum(hit) / len(q)


def name_in_text(name: str, text: str) -> float:
    """Share of a product name's words that the customer wrote ("Sonik Boom Mini" in the text)."""
    words = [w for w in re.findall(r"[a-z]+", (name or "").lower()) if len(w) >= 3]
    said = set(re.findall(r"[a-z]+", (text or "").lower()))
    if not words:
        return 0.0
    hits = sum(1 for w in words if any(w == s or (len(s) >= 4 and len(w) >= 4 and (w.startswith(s) or s.startswith(w)))
                                       for s in said))
    return hits / len(words)


def _item_score(item: str | None, name: str, text: str, text_min: float = 0.6) -> float:
    in_text = name_in_text(name, text)
    return max(name_match(item, name) if item else 0.0, in_text if in_text >= text_min else 0.0)


def match_orders(ctx: Ctx, orders: list[dict[str, Any]], item: str | None,
                 text: str | None = None) -> list[dict[str, Any]]:
    """Orders whose items fit the item words or the product names the customer wrote; a
    catalogue search covers type words ("watch" finds "Pulse Classic")."""
    text = ctx.latest if text is None else text
    scored = [(max((_item_score(item, n, text) for n in o.get("items", []) if isinstance(n, str)), default=0.0), o)
              for o in orders]
    best = max((s for s, _ in scored), default=0.0)
    if best >= 0.5:
        return [o for s, o in scored if s >= best - 1e-9 or s >= 0.99]
    if not item:
        return []
    # type words: search the catalogue and intersect product names with the customer's items
    for group in type_search(ctx, item):   # "phone" means the phone, not the phone case
        names = {str(p.get("name", "")).lower() for p in group}
        hits = [o for o in orders if any(str(n).lower() in names for n in o.get("items", []))]
        if hits:
            return hits
    return []


def _category_of(item: str | None) -> str | None:
    from agent.products import guess_category   # late import: products imports this module
    return guess_category(str(item or "")) if item else None


def type_search(ctx: Ctx, item: str) -> Iterator[list[dict[str, Any]]]:
    """Catalogue results for a type word: first inside the type's own category (a plain search
    for "phone" ranks the cheap phone accessories first and can miss the phones), then plain.
    Lazy, so the second search only runs when the first one didn't settle it."""
    cat = _category_of(item)
    if cat:
        ok, res = ctx.call("search_products", query=str(item)[:80], category=cat)
        if ok and isinstance(res, dict):
            yield [p for p in res.get("results", []) if isinstance(p, dict)]
    ok, res = ctx.call("search_products", query=str(item)[:80])
    if ok and isinstance(res, dict):
        yield [p for p in res.get("results", []) if isinstance(p, dict)]


PREFER = {
    "track": ("placed", "processing", "shipped"),
    "not_received": ("delivered",),
    "arrival": ("placed", "processing", "shipped"),   # "not received yet": on its way first, else delivered
    "cancel": ("placed", "processing"),
    "return": ("delivered",),
    "refund": ("delivered", "cancelled"),
}


def resolve(ctx: Ctx, nlu: dict[str, Any], purpose: str) -> Found:
    found = Found(reason=nlu.get("reason"), want=nlu.get("want"))
    ids = list(nlu.get("orders") or [])
    if not ids and ctx.prev_orders and (nlu.get("confirm") or not nlu.get("item")):
        ids = list(ctx.prev_orders[-1:])   # follow-up turn: the order we were discussing
    if ids:
        for oid in ids[:3]:
            order = get_order(ctx, oid)
            if order is None:
                found.missing.append(oid)
            elif owns(ctx, order):
                found.owned.append(order)
            else:
                found.foreign.append(str(order.get("order_id", oid)))
        _remember(ctx, found.owned)
        return found
    summaries = list_orders(ctx)
    if not summaries:
        found.none = True
        return found
    cands = summaries
    item = nlu.get("item")
    matched = match_orders(ctx, summaries, item, nlu.get("_text")) if (item or nlu.get("_text") or ctx.latest) else []
    if matched:
        cands = matched          # the item they named always narrows first
    narrowed: list[dict[str, Any]] = []
    if nlu.get("which") == "last":
        cands = cands[:1]        # newest first, among the matching orders
    else:
        prefer = PREFER.get(purpose, ())
        narrowed = [o for o in cands if o.get("status") in prefer]
        if narrowed:
            cands = narrowed
    if len(cands) > 1 and purpose == "return" and nlu.get("item") and matched:
        cands = cands[:1]   # same item bought twice: a complaint is about the most recent one
    if len(cands) > 1 and purpose != "track" and not (purpose == "arrival" and narrowed):
        found.choices = cands[:5]
        return found
    for summary in cands[:3]:
        order = get_order(ctx, summary["order_id"])
        if order is not None and owns(ctx, order):
            found.owned.append(order)
    _remember(ctx, found.owned)
    return found


def _remember(ctx: Ctx, orders: list[dict[str, Any]]) -> None:
    for o in orders:
        oid = str(o.get("order_id"))
        if oid in ctx.mem["orders"]:
            ctx.mem["orders"].remove(oid)
        ctx.mem["orders"].append(oid)


def pick_item(order: dict[str, Any], item: str | None, text: str = "") -> dict[str, Any] | None:
    items = order.get("items", []) or []
    if len(items) == 1:
        return items[0]
    scored = sorted(((_item_score(item, i.get("name", ""), text, 0.3), i) for i in items), key=lambda s: -s[0])
    if scored and scored[0][0] >= 0.3 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
        return scored[0][1]
    return None


def pick_item_by_search(ctx: Ctx, order: dict[str, Any], item: str | None) -> dict[str, Any] | None:
    """A type word the item names don't contain ("phone" for "Zentra Max 12"): search the
    catalogue and take the one order item it finds, preferring the item type's category."""
    if not item:
        return None
    items = order.get("items", []) or []
    for group in type_search(ctx, item):
        ids = {p.get("product_id") for p in group}
        names = {str(p.get("name", "")).lower() for p in group}
        hits = [i for i in items if i.get("product_id") in ids or str(i.get("name", "")).lower() in names]
        if len(hits) == 1:
            return hits[0]
        if hits:
            return None   # two items fit: ask which
    return None


def describe(summaries: list[dict[str, Any]]) -> str:
    parts = []
    for o in summaries:
        items = o.get("items", [])
        names = ", ".join(i if isinstance(i, str) else i.get("name", "") for i in items)
        parts.append(f"{o.get('order_id')} ({names}, {o.get('status')})")
    return "; ".join(parts)
