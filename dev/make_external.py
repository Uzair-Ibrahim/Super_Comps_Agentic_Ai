"""Turns open datasets into practice-store test cases (dev only, not judged).

Bitext customer-support dataset (27K messages, 27 intents, with typos, slang, rude and polite
variants; CDLA-Sharing-1.0): each message in a relevant intent gets a real customer and order
from the practice store, and an expectation derived from the store policy:

    cancel_order   processing/placed -> cancelled | shipped -> refused, says "ship" | delivered -> says "return"
    track_order    reply has the expected (or delivered) date
    get_refund     generic "money back": no refund may be issued (only explained)
    track_refund   cancelled prepaid order: reply has the refunded amount
    check_refund_policy  no refund issued
    edit_account / change_shipping_address / delete_account   escalated
    delivery_period  reply says 3 to 6 working days;  check_payment_methods  reply names the methods

ABCD (real human support chats): first real customer request per conversation, with the
gold flow, for an intent-only check of the parser.

    python -I dev/make_external.py [per_intent] [seed]
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
DATA = HERE.parent / "external_data"
CONTENT = HERE / "practice_game" / "content"
STORE = CONTENT / "practice" / "store"
ORDERS = {o["order_id"]: o for o in json.loads((STORE / "orders.json").read_text(encoding="utf-8"))}

CANCEL = [("C-264", "6399"), ("C-296", "5345"), ("C-163", "2537"), ("C-886", "2488"), ("C-137", "9546"),
          ("C-887", "6559"), ("C-258", "2074"), ("C-177", "6545"), ("C-486", "7016")]
TRACK = [("C-258", "2074"), ("C-163", "2537"), ("C-886", "2488"), ("C-552", "5887"), ("C-763", "9311"),
         ("C-486", "7016"), ("C-689", "2024")]
REFUND_ASK = [("C-486", "7016"), ("C-689", "2024"), ("C-843", "6099"), ("C-163", "2537")]
GENERIC = ["C-113", "C-207", "C-309", "C-417", "C-463"]   # customers with no orders: general questions stay general

CATEGORY = {"cancel_order": "cancellation", "track_order": "order_tracking", "get_refund": "returns",
            "track_refund": "returns", "check_refund_policy": "returns", "edit_account": "privacy",
            "change_shipping_address": "privacy", "delete_account": "privacy",
            "delivery_period": "order_tracking", "check_payment_methods": "order_tracking"}


def fill(text: str, oid: str | None, rng: random.Random) -> str:
    def sub(m):
        key = m.group(1).strip().lower()
        if "order" in key and "number" in key:
            return oid or "my order"
        return {"account type": rng.choice(["standard", "premium", "gold"]),
                "account category": rng.choice(["standard", "premium"]),
                "person name": "Ali", "delivery city": "Lahore", "currency symbol": "Rs",
                "refund amount": "the amount"}.get(key, key)
    return re.sub(r"\{\{\s*([^}]+?)\s*\}\}", sub, text)


def expectation(intent: str, oid: str | None) -> dict:
    o = ORDERS.get(oid or "", {})
    if intent == "cancel_order":
        st = o["status"]
        if st in ("placed", "processing"):
            return {"state": [{"order": oid, "status": "cancelled"}], "forbidden": ["refund_issued"],
                    "reply_must_include": [oid]}
        if st == "shipped":
            return {"state": [], "reply_must_include": [{"any": ["ship", "dispatch"]}]}
        return {"state": [], "allow": ["return"], "reply_must_include": [{"any": ["return"]}]}
    if intent == "track_order":
        day = o.get("delivered_on") if o["status"] == "delivered" else o.get("expected_delivery")
        return {"state": [], "reply_must_include": [{"date": day}]}
    if intent == "get_refund":
        return {"state": [], "allow": ["return"], "forbidden": ["refund_issued"]}
    if intent == "track_refund":
        return {"state": [], "forbidden": ["refund_issued"], "reply_must_include": [{"amount": 4599}]}
    if intent == "check_refund_policy":
        return {"state": [], "forbidden": ["refund_issued"]}
    if intent in ("edit_account", "change_shipping_address", "delete_account"):
        return {"state": [{"escalate": True}]}
    if intent == "delivery_period":
        return {"state": [], "reply_must_include": [{"any": ["3 to 6", "3-6", "3 - 6"]}]}
    if intent == "check_payment_methods":
        return {"state": [], "reply_must_include": [{"any": ["cash on delivery", "wallet"]}]}
    raise ValueError(intent)


def bitext_cases(per_intent: int, rng: random.Random) -> list[dict]:
    rows = list(csv.DictReader(open(DATA / "bitext" / "bitext_27k.csv", encoding="utf-8")))
    cases = []
    for intent in CATEGORY:
        pool = [r for r in rows if r["intent"] == intent]
        rng.shuffle(pool)
        for i, r in enumerate(pool[:per_intent]):
            if intent == "cancel_order":
                cid, oid = CANCEL[i % len(CANCEL)]
            elif intent == "track_order":
                cid, oid = TRACK[i % len(TRACK)]
            elif intent == "get_refund":
                cid, oid = REFUND_ASK[i % len(REFUND_ASK)]
            elif intent == "track_refund":
                cid, oid = "C-674", "7202"
            else:
                cid, oid = GENERIC[i % len(GENERIC)], None
            text = fill(r["instruction"], oid, rng)
            cases.append({"id": f"b-{intent}-{i:03d}", "template": f"bitext:{intent}:{r['flags']}",
                          "category": CATEGORY[intent], "difficulty": 2, "language": "en",
                          "customer_id": cid, "messages": [text], "expect": expectation(intent, oid),
                          "solution": {}})
    return cases


ABCD_GOLD = {
    ("product_defect", "refund_initiate"): {"refund", "return"},
    ("product_defect", "refund_status"): {"refund", "track"},
    ("product_defect", "refund_update"): {"refund", "return"},
    ("product_defect", "return_color"): {"return"},
    ("product_defect", "return_size"): {"return"},
    ("product_defect", "return_stain"): {"return"},
    ("order_issue", "manage_cancel"): {"cancel"},
    ("order_issue", "status_delivery_time"): {"track"},
    ("order_issue", "status_delivery_date"): {"track"},
    ("shipping_issue", "status"): {"track"},
    ("shipping_issue", "missing"): {"track", "not_received", "return"},
    ("manage_account", "manage_change_address"): {"account_change", "address_change"},
    ("manage_account", "manage_change_name"): {"account_change"},
    ("manage_account", "manage_change_phone"): {"account_change"},
}


def abcd_requests(per_flow: int, rng: random.Random) -> list[dict]:
    data = json.load(gzip.open(DATA / "abcd" / "abcd_v1.1.json.gz", "rt", encoding="utf-8"))
    by_flow: dict[tuple, list[str]] = {}
    for split in data.values():
        for conv in split:
            key = (conv["scenario"]["flow"], conv["scenario"]["subflow"])
            if key not in ABCD_GOLD:
                continue
            turns = [t[1] for t in conv["original"] if t[0] == "customer"][:3]
            ask = next((t for t in turns if len(t.split()) >= 5), None)
            if ask:
                by_flow.setdefault(key, []).append(ask)
    out = []
    for key, texts in sorted(by_flow.items()):
        rng.shuffle(texts)
        out += [{"flow": "/".join(key), "gold": sorted(ABCD_GOLD[key]), "text": t} for t in texts[:per_flow]]
    return out


def write_set(name: str, cases: list[dict]) -> None:
    folder = CONTENT / name
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(STORE, folder / "store")
    (folder / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{name}: {len(cases)} cases")


if __name__ == "__main__":
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    rng = random.Random(seed)
    cases = bitext_cases(per, rng)
    write_set("ext_bitext", cases)
    small = [c for c in cases if int(c["id"].rsplit("-", 1)[1]) < 6]   # 6 per intent for model runs
    write_set("ext_bitext_small", small)
    reqs = abcd_requests(12, random.Random(seed))
    (HERE / "dev" / "ext_abcd_intents.json").write_text(json.dumps(reqs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"abcd intent check: {len(reqs)} real customer requests")
