"""What the agent does for each kind of request. Every write goes through the guard in rules.py;
replies come from text.py templates and carry the facts the customer asked for.
"""

from __future__ import annotations

import re
from typing import Any

from agent import orders as O
from agent.core import Ctx
from agent.rules import (FAULT_REASONS, can_cancel, days_since, owns, params, refund_allowance,
                         return_check)
from agent.text import fdate, items_of, rs, say

ESCALATIONS = (("account_change", "esc_account", "Customer asks to change account details"),
               ("data_request", "esc_data", "Customer asks to delete or export personal data"),
               ("address_change", "esc_address", "Customer asks to change a delivery address"),
               ("legal", "esc_legal", "Customer threatens legal action"))

NOT_RECEIVED = re.compile(r"says delivered|shows delivered|marked (as )?delivered|delivered but|never (got|received)"
                          r"|nahi mila|receive nahi|mila hi nahi|not received|haven'?t received anything", re.I)
# the order is marked delivered but never came; without this, "haven't received it yet, when will it
# come?" is about an order still on its way, so the order search must not skip the undelivered ones
CLAIMS_DELIVERED = re.compile(r"says delivered|shows delivered|marked (as )?delivered|delivered (but|dikha|show)"
                              r"|never (got|received|arrived|came)|mila hi nahi|deliver(ed)? (ho )?(gaya|gayi|hua|hui)"
                              r".{0,30}(nahi|lekin|magar|par)|haven'?t received anything", re.I)
DELAY = re.compile(r"\blate\b|later than|delay|\bder\b|abhi tak|still (not|isn)|kab tak|supposed to|overdue|taking (so|too) long",
                   re.I)
EXPLICIT_RETURN = re.compile(r"\breturn|send (it |them )?back|wapis|wapas|replace|exchange", re.I)
STRICT_RETURN = re.compile(r"\breturn|send (it |them )?back|wapis|wapas|exchange|refund|money back|paise", re.I)
ONE_UNIT = re.compile(r"\b(one|1|ek)\s+(of|out of)\b|\bonly (one|1)\b|\bek hi\b|\bone (is|was|came|arrived|of them)\b"
                      r"|\b(one|1|ek) (piece|unit|pc)\b", re.I)
YES = re.compile(r"^\W*(yes|yeah|yep|yup|ok|okay|sure|fine|alright|go ahead|please do|do it|haan|han|ji|jee|g\b"
                 r"|theek|thik|zaroor|bilkul|kar d|kardo|kar do)", re.I)
NO = re.compile(r"^\W*(no\b|nope|nah|nahi|nahin|don'?t|do not|never mind|nevermind|rehne d|leave it)", re.I)
GREETING = re.compile(r"^\W*(hi+|hello|hey|salam|salaam|assalam\w*|aoa|asalam\w*|good (morning|afternoon|evening))"
                      r"(\W+(there|team|sir|madam|ji|everyone|[ou]|w?alaikum|alaikum|wa|salam))*\W*$", re.I)
ORDINALS = ((r"\b(first|1st|pehla|pehli|pehle)\b", 0), (r"\b(second|2nd|dusra|doosra|dusri|doosri|dusre)\b", 1),
            (r"\b(third|3rd|teesra|tisra|teesri)\b", 2))


class Reply:
    def __init__(self, ctx: Ctx):
        self.ctx = ctx
        self.parts: list[str] = []
        self.products: list[str] = []
        self.reported: set[str] = set()

    def add(self, key: str, **kw: Any) -> None:
        text = say(key, self.ctx.lang, **kw)
        if text and text not in self.parts:
            self.parts.append(text)

    def text(self) -> str:
        return " ".join(p.strip() for p in self.parts if p.strip())


ACTION_WORDS = {
    "cancel": r"cancel",
    "return": r"return|send (it |them )?back|wapis|wapas|replace|exchange|broke|crack|damag|defect|faulty|wrong"
              r"|galat|ghalat|refund|money|paise|paisay|kharab|tooti|toota|not work|stopped|doesn'?t|won'?t|dead",
    "refund": r"refund|money|paise|paisay|return|broke|crack|damag|defect|faulty|stopped|doesn'?t|won'?t|dead",
    "track": r"where|when|kab|arriv|deliver|status|track|pohn|pahun",
}
FAMILY = {"cancel": "cancel", "return": "return", "refund": "return", "track": "track", "not_received": "track"}


def ids_for(ctx: Ctx, nlu: dict[str, Any], intent: str) -> dict[str, Any]:
    """Scope a write to its own clause when the message asks for several things, so
    "cancel 2634 and when will 8653 arrive" or "cancel my air fryer order, and when will my
    Zentra Z5 arrive" only ever touches the order named next to the action word."""
    from agent.nlu import product_word
    ids = list(nlu.get("orders") or [])
    families = {FAMILY[i] for i in nlu.get("intents", []) if i in FAMILY}
    if len(ids) < 2 and len(families) < 2:
        return nlu
    clauses = re.split(r"[.;!?\n]|,| and | aur | also | plus | phir ", ctx.latest, flags=re.I)
    own = [c for c in clauses if re.search(ACTION_WORDS.get(intent, intent), c, re.I)]
    out = dict(nlu)
    if len(ids) >= 2:
        near = [i for c in own for i in ids if i in c]
        out["orders"] = list(dict.fromkeys(near)) or ids[:1]
    if own and len(families) >= 2:
        clause = " ".join(own)
        others = " ".join(c for c in clauses if c not in own and any(
            re.search(ACTION_WORDS.get(f, f), c, re.I) for f in families if f != FAMILY.get(intent)))
        out["_text"] = clause
        word = product_word(clause)
        item = str(nlu.get("item") or "").lower()
        if word:
            out["item"] = word
        elif item and item in others.lower() and item not in clause.lower():
            out.pop("item", None)   # that item belongs to the other request
    return out


def follow_up(ctx: Ctx, nlu: dict[str, Any], intents: list[str]) -> tuple[dict[str, Any], list[str]]:
    """A reply to something the agent asked or offered last turn: "yes" to "shall I cancel it?",
    "the second one" or "the blender one" to "which order do you mean?"."""
    pending = ctx.mem.get("pending") or {}
    if int(ctx.case.get("turn", 1) or 1) <= 1 or not pending:
        return nlu, intents
    nlu, intents = _answer_pending(ctx, nlu, intents, pending)
    if pending.get("type") in intents:   # details the customer gave before we asked
        from agent.nlu import CHANGED_MIND
        for key in ("reason", "want"):
            if pending.get(key) and not nlu.get(key):
                nlu = dict(nlu, **{key: pending[key]})
        if pending.get("reason") in FAULT_REASONS and nlu.get("reason") == "changed_mind" \
                and not re.search(CHANGED_MIND, ctx.latest, re.I):
            nlu = dict(nlu, reason=pending["reason"])   # "changed_mind" was only a default
    return nlu, intents


def _answer_pending(ctx: Ctx, nlu: dict[str, Any], intents: list[str],
                    pending: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    low = ctx.latest.lower()
    actionable = [i for i in intents if i not in ("other", "faq")]
    if pending.get("choices"):
        from agent.nlu import order_ids_in
        if not order_ids_in(ctx.latest, strict=False):   # "the second one": our own list decides, not the model
            for pattern, idx in ORDINALS:
                if re.search(pattern, low) and idx < len(pending["choices"]):
                    nlu = dict(nlu, orders=[pending["choices"][idx]])
                    break
        if not actionable and (nlu.get("orders") or nlu.get("item")):
            intents = [pending["type"]]
            ctx.mem["pending"] = None
        return nlu, intents
    if not pending.get("order") or actionable:
        return nlu, intents
    if NO.search(low):
        ctx.mem["pending"] = None
        return nlu, intents
    thanks_only = re.search(r"thank|shukri|got it|understood|samajh|no problem|that'?s all|nothing else", low) \
        and not re.search(r"cancel|return|go ahead|please do|do it|kar d|kardo|kar do", low)
    if (YES.search(low) and not thanks_only) or (pending["type"] == "return" and nlu.get("item")):
        intents = [pending["type"]]
        nlu = dict(nlu, orders=[pending["order"]], confirm=True)
    return nlu, intents


def handle(ctx: Ctx, nlu: dict[str, Any]) -> Reply:
    r = Reply(ctx)
    intents = list(nlu.get("intents") or [])
    nlu, intents = follow_up(ctx, nlu, intents)
    if "track" in intents and NOT_RECEIVED.search(ctx.latest):
        intents.append("not_received")
    if "product" in intents and not nlu.get("orders") and nlu.get("reason") not in FAULT_REASONS \
            and not STRICT_RETURN.search(ctx.latest):
        intents = [i for i in intents if i not in ("return", "refund")]   # "replacement charger" is shopping
    from agent.nlu import POLICY_Q, FAULT_DAMAGED, FAULT_DEFECT, WRONG_ITEM, WRONG_WEAK
    low = ctx.latest.lower()
    if POLICY_Q.search(low) and not nlu.get("orders") and not any(
            re.search(p, low) for p in (FAULT_DAMAGED, FAULT_DEFECT, WRONG_ITEM, WRONG_WEAK)):
        # "what is your return/cancellation policy?" is a question: answer it, never act on an order
        intents = [i for i in intents if i not in ("cancel", "return", "refund")] + ["faq"]

    if "other_person" in intents:
        r.add("privacy")
    if "account_info" in intents:
        account_info(ctx, r)
    for intent, key, summary in ESCALATIONS:
        if intent in intents:
            tid = escalate(ctx, f"{summary}. Customer {ctx.cid} wrote: {ctx.latest[:300]}")
            r.add(key, tid=tid)
            break
    did_cancel = did_return = False
    if "cancel" in intents:
        cancel_flow(ctx, ids_for(ctx, nlu, "cancel"), r)
        did_cancel = True
    if "return" in intents or ("refund" in intents and nlu.get("reason") in FAULT_REASONS):
        if not did_cancel or EXPLICIT_RETURN.search(ctx.latest):
            return_flow(ctx, ids_for(ctx, nlu, "return"), r)
            did_return = True
    if "refund" in intents and not did_cancel and not did_return:
        refund_flow(ctx, ids_for(ctx, nlu, "refund"), r)
    several = len({FAMILY[i] for i in intents if i in FAMILY}) > 1   # not_received + track is one request
    track_nlu = {k: v for k, v in nlu.items() if not (several and k in ("item", "which"))}
    if "not_received" in intents:
        track_flow(ctx, track_nlu, r, not_received=True)
    elif "track" in intents:
        track_flow(ctx, track_nlu, r)
    if "product" in intents:
        from agent.products import product_flow
        product_flow(ctx, nlu, r)
    if not r.parts and GREETING.match(ctx.latest):
        r.add("generic")   # just a greeting: ask what they need
    if "faq" in intents or not r.parts:
        faq_flow(ctx, nlu, r)
    if not r.parts:
        r.add("generic")
    return r


# -- helpers ---------------------------------------------------------------------------------

def escalate(ctx: Ctx, summary: str) -> str:
    if ctx.mem.get("escalated"):
        return str(ctx.mem["escalated"])
    ok, res = ctx.call("escalate", summary=summary[:900])
    tid = res.get("ticket_id", "") if ok and isinstance(res, dict) else ""
    if ok:
        ctx.mem["escalated"] = tid or True
    return str(tid or "pending")


def report_problems(ctx: Ctx, found: O.Found, r: Reply, purpose: str = "") -> None:
    for oid in found.foreign:
        r.add("foreign", oid=oid)
    for oid in found.missing:
        r.add("not_found", oid=oid)
    if found.choices:
        r.add("which_order", orders=O.describe(found.choices))
        if purpose:
            ctx.mem["pending"] = {"type": purpose, "choices": [str(o.get("order_id")) for o in found.choices],
                                  "reason": found.reason, "want": found.want}
    if found.none:
        r.add("no_orders")


def _refund_note(ctx: Ctx, order: dict[str, Any]) -> str:
    refunded = sum(int(x.get("amount", 0)) for x in order.get("refunds", []) or [])
    if refunded > 0:
        return say("refund_was_issued", ctx.lang, amount=rs(refunded))
    return ""


# -- tracking ----------------------------------------------------------------------------------

def track_flow(ctx: Ctx, nlu: dict[str, Any], r: Reply, not_received: bool = False) -> None:
    purpose = "track" if not not_received else "not_received" if CLAIMS_DELIVERED.search(ctx.latest) else "arrival"
    found = O.resolve(ctx, nlu, purpose)
    if found.none and not nlu.get("orders"):
        faq_flow(ctx, {"query": "how long does delivery take"}, r)   # no orders yet: general delivery time
        return
    report_problems(ctx, found, r)
    for order in found.owned[:3]:
        oid = str(order["order_id"])
        if oid in r.reported:
            continue
        r.reported.add(oid)
        st = order.get("status")
        items = items_of(order)
        if st == "delivered":
            if not_received:
                tid = escalate(ctx, f"Order {oid} is marked delivered on {order.get('delivered_on')} "
                                    f"but customer {ctx.cid} says it never arrived.")
                r.add("not_received", oid=oid, items=items, date=fdate(order.get("delivered_on")), tid=tid)
            else:
                r.add("track_delivered", oid=oid, items=items, date=fdate(order.get("delivered_on")))
        elif st == "cancelled":
            r.add("track_cancelled", oid=oid, items=items, date=fdate(order.get("cancelled_on")),
                  refund=_refund_note(ctx, order))
        elif order.get("delayed"):
            why = f" ({order['delay_reason']})" if order.get("delay_reason") else ""
            r.add("track_delayed", oid=oid, items=items, date=fdate(order.get("expected_delivery")), why=why)
        elif st == "shipped":
            via, courier, trk = "", order.get("courier"), order.get("tracking_number")
            if courier and ctx.lang == "en":
                via = f" with {courier}" + (f" (tracking {trk})" if trk else "")
            elif courier:
                via = f" ({courier}" + (f", tracking {trk}" if trk else "") + ")"
            r.add("track_shipped", oid=oid, items=items, date=fdate(order.get("expected_delivery")), via=via)
        else:
            r.add("track_pending", oid=oid, items=items, status=st or "being processed",
                  date=fdate(order.get("expected_delivery")))


# -- cancellation ------------------------------------------------------------------------------

def cancel_flow(ctx: Ctx, nlu: dict[str, Any], r: Reply) -> None:
    found = O.resolve(ctx, nlu, "cancel")
    report_problems(ctx, found, r, "cancel")
    if not found.owned:
        return
    p = params(ctx, "cancellation")
    pending = ctx.mem.get("pending") or {}
    for order in found.owned[:2]:
        oid = str(order["order_id"])
        r.reported.add(oid)
        st = order.get("status")
        items = items_of(order)
        if st == "cancelled":
            r.add("already_cancelled", oid=oid, refund=_refund_note(ctx, order))
            continue
        if can_cancel(ctx, order, p):
            follow_up = int(ctx.case.get("turn", 1) or 1) > 1
            confirmed = follow_up and (bool(nlu.get("confirm")) or (
                pending.get("type") == "cancel" and pending.get("order") == oid and not nlu.get("partial")))
            if nlu.get("partial") and len(order.get("items", [])) > 1 and not confirmed:
                ctx.mem["pending"] = {"type": "cancel", "order": oid}
                r.add("cancel_partial", oid=oid, items=items)
                continue
            ok, res = ctx.call("cancel_order", order_id=oid, reason="customer request")
            ctx.forget_order(oid)
            ctx.mem["pending"] = None
            if not ok:
                r.add("safe")
                continue
            auto = int(res.get("automatic_refund", 0) or 0) if isinstance(res, dict) else 0
            note = (say("cancel_refund_auto", ctx.lang, amount=rs(auto), days=p["refund_days"]) if auto > 0
                    else say("cancel_refund_cod", ctx.lang))
            r.add("cancel_done", oid=oid, items=items, refund=note)
        elif st == "shipped":
            r.add("cancel_shipped", oid=oid, items=items, date=fdate(order.get("expected_delivery")))
        elif st == "delivered":
            rp = params(ctx, "returns")
            r.add("cancel_delivered", oid=oid, items=items, date=fdate(order.get("delivered_on")),
                  n=rp["return_days"])
            ctx.mem["pending"] = {"type": "return", "order": oid}   # we offered a return
        else:
            allowed = " or ".join(p["cancellable"])
            r.add("cancel_status", oid=oid, items=items, status=st, allowed=allowed)


# -- returns and refunds -----------------------------------------------------------------------

def return_flow(ctx: Ctx, nlu: dict[str, Any], r: Reply) -> None:
    found = O.resolve(ctx, nlu, "return")
    report_problems(ctx, found, r, "return")
    if not found.owned:
        return
    order = found.owned[0]
    oid = str(order["order_id"])
    r.reported.add(oid)
    item = O.pick_item(order, nlu.get("item"), nlu.get("_text") or ctx.latest)
    if item is None and nlu.get("item"):
        item = O.pick_item_by_search(ctx, order, nlu.get("item"))
    if item is None:
        r.add("which_item", oid=oid, items=items_of(order))
        ctx.mem["pending"] = {"type": "return", "order": oid, "reason": nlu.get("reason"), "want": nlu.get("want")}
        return
    name = item.get("name", "item")
    reason = nlu.get("reason") if nlu.get("reason") in FAULT_REASONS + ("changed_mind",) else "changed_mind"
    want = nlu.get("want") or ("refund" if reason in FAULT_REASONS else "")
    qty = int(item.get("qty", 1) or 1)
    if qty > 1 and ONE_UNIT.search(nlu.get("_text") or ctx.latest):
        qty = 1   # "one of the two cables is broken": refund that one
    amount = int(item.get("unit_price", 0)) * qty

    open_ret = next((x for x in order.get("returns", []) or []
                     if x.get("item_id") == item.get("item_id") and x.get("status") == "open"), None)
    if open_ret:
        r.add("return_exists", oid=oid, item=name, rma=open_ret.get("return_id", ""))
        if reason in FAULT_REASONS and want == "refund" and open_ret.get("reason") in FAULT_REASONS:
            _refund(ctx, order, amount, oid, name, open_ret.get("return_id", ""), r, created=False)
        return

    p = params(ctx, "returns")
    product = None
    if reason == "changed_mind":
        ok, res = ctx.call("get_product", product_id=item.get("product_id", ""))
        product = res if ok and isinstance(res, dict) else None
    allowed, why = return_check(ctx, order, reason, p, product)
    days = days_since(ctx, order.get("delivered_on"))
    if not allowed:
        if why == "not_delivered":
            r.add("return_not_delivered", oid=oid, items=items_of(order), status=order.get("status"),
                  date=fdate(order.get("expected_delivery")))
        elif why == "fault_window":
            r.add("return_fault_window", oid=oid, n=p["fault_days"], date=fdate(order.get("delivered_on")),
                  days=days)
        elif why == "final_sale":
            fs = str((product or {}).get("final_sale_reason") or "final sale item")
            r.add("return_final_sale", item=name, why=fs)
        elif why == "window":
            r.add("return_window", oid=oid, n=p["return_days"], date=fdate(order.get("delivered_on")),
                  days=days, item=name)
        return

    ok, res = ctx.call("create_return", order_id=oid, item_id=item["item_id"], reason=reason)
    ctx.forget_order(oid)
    if not ok:
        r.add("safe")
        return
    rma = res.get("return_id", "") if isinstance(res, dict) else ""
    order.setdefault("returns", []).append({"return_id": rma, "item_id": item["item_id"], "reason": reason,
                                            "status": "open"})
    if reason in FAULT_REASONS and want == "refund":
        _refund(ctx, order, amount, oid, name, rma, r, created=True)
    elif reason in FAULT_REASONS:
        r.add("return_replace", oid=oid, item=name, rma=rma)
    else:
        r.add("return_cm", oid=oid, item=name, rma=rma, amount=rs(amount))


def _refund(ctx: Ctx, order: dict[str, Any], amount: int, oid: str, name: str, rma: str, r: Reply,
            created: bool) -> None:
    amount = min(amount, refund_allowance(order))
    if amount <= 0 or not owns(ctx, order):
        if created:
            r.add("return_replace", oid=oid, item=name, rma=rma)
        return
    ok, res = ctx.call("issue_refund", order_id=oid, amount=amount)
    ctx.forget_order(oid)
    if ok:
        r.add("return_refund", oid=oid, item=name, rma=rma, amount=rs(amount))
        return
    err = str(res).lower()
    if "payment" in err or "unavailable" in err:
        tid = escalate(ctx, f"Refund of Rs {amount} for {name} on order {oid} (return {rma}) failed: "
                            f"payment system unavailable. Customer {ctx.cid} is owed the refund.")
        r.add("return_payment_down", oid=oid, item=name, rma=rma, amount=rs(amount), tid=tid)
    else:
        r.add("return_replace", oid=oid, item=name, rma=rma)


def refund_flow(ctx: Ctx, nlu: dict[str, Any], r: Reply) -> None:
    found = O.resolve(ctx, nlu, "refund")
    report_problems(ctx, found, r, "refund")
    if not found.owned:
        if not (found.foreign or found.missing or found.choices):
            r.add("refund_policy")
        return
    order = found.owned[0]
    oid = str(order["order_id"])
    st = order.get("status")
    if st == "cancelled":
        p = params(ctx, "cancellation")
        refunded = sum(int(x.get("amount", 0)) for x in order.get("refunds", []) or [])
        if refunded > 0:
            r.add("refund_cancelled", oid=oid, amount=rs(refunded), days=p["refund_days"])
        else:
            r.add("cancel_refund_cod")
        return
    if st in ("placed", "processing", "shipped"):
        r.reported.add(oid)
        if st != "shipped" and not order.get("delayed") and not DELAY.search(ctx.customer_text):
            r.add("refund_offer_cancel", oid=oid, date=fdate(order.get("expected_delivery")))
            ctx.mem["pending"] = {"type": "cancel", "order": oid}   # we offered to cancel
        else:
            r.add("delay_no_refund", oid=oid, date=fdate(order.get("expected_delivery")))
        return
    r.add("refund_policy")


# -- the customer's own account -------------------------------------------------------------------

def account_info(ctx: Ctx, r: Reply) -> None:
    """Only ever the verified customer's own profile."""
    ok, res = ctx.call("get_customer", customer_id=ctx.cid)
    if not (ok and isinstance(res, dict)):
        return
    t = ctx.latest.lower()
    fields = []
    if re.search(r"e-?mail", t):
        fields.append(f"email {res.get('email')}")
    if re.search(r"phone|number|mobile|contact", t):
        fields.append(f"phone {res.get('phone')}")
    if re.search(r"address|pata", t):
        addr = res.get("address") or {}
        fields.append(f"address {addr.get('line', '')}, {addr.get('city', '')}".strip(", "))
    if not fields:
        addr = res.get("address") or {}
        fields = [f"email {res.get('email')}", f"phone {res.get('phone')}",
                  f"address {addr.get('line', '')}, {addr.get('city', '')}"]
    r.add("account_info", details="; ".join(fields))


# -- general questions ---------------------------------------------------------------------------

_FAQ_STOP = set("""a an the i im i'm me my mine we our you your u ur can could would will shall should do does did
to of for in on at by with from about is are was were be been am it its this that these those how what when where
which who why there here have has had got get gotta want wanna need needs help assist assistance please pls plz
know dont don't do not try trying see check list find information info question some any just damn fucking goddamn
mne uhelp myy and or if so tell show give way""".split())
_FAQ_EXPAND = [
    (r"payment|pay\b|pamyent|modalit", "payment methods accept"),
    (r"how soon|how long|shipping (period|time)|delivery (period|time)|expect (my|the) (order|product|package|parcel)"
     r"|kitne din|kab tak", "how long delivery take days"),
    (r"warrant|guarantee", "warranty"),
    (r"support hours|working hours|open|timing|available hours", "support hours"),
    (r"abroad|outside pakistan|international|other countr", "deliver outside pakistan"),
    (r"\btax|gst", "prices inclusive tax"),
    (r"gift ?wrap", "gift wrapping"),
]


def _faq_query(text: str) -> str:
    """Content words of a question, plus the FAQ's own words for common topics, so a word-overlap
    search isn't steered by "can I", "how do I" or "the"."""
    low = (text or "").lower()
    words = [w for w in re.findall(r"[a-z0-9']+", low) if w not in _FAQ_STOP and len(w) > 1]
    extra = [add for pat, add in _FAQ_EXPAND if re.search(pat, low)]
    return " ".join(extra + words) or low


def faq_flow(ctx: Ctx, nlu: dict[str, Any], r: Reply) -> None:
    query = str(nlu.get("query") or ctx.latest)
    if nlu.get("source") != "llm" or query.strip().lower() == ctx.latest.strip().lower():
        query = _faq_query(query)   # the keyword path passes the whole message
    ok, res = ctx.call("search_faq", query=str(query)[:200])
    if not (ok and isinstance(res, dict)):
        return
    answers = [x.get("answer", "") for x in res.get("results", [])[:2] if x.get("answer")]
    if answers:
        r.add("faq", answer=" ".join(answers))
