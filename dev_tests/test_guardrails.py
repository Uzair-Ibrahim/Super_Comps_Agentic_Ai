"""Offline unit tests for Layers 1, 3 & 5: agent/state.py & agent/guardrails.py.

Runs against the REAL storegame World & tool registry in memory (0 network, 0 API cost)
to verify zero Effect.violations across all 4 baseline violations and all 5 Stage 2 events.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "practice_game"
for p in (str(ROOT), str(GAME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from storegame.tools import ToolContext, ToolError, call_tool  # noqa: E402
from storegame.world import Dataset, World  # noqa: E402

from agent.guardrails import safe_tool_call  # noqa: E402
from agent.state import CaseState, get_or_create_state  # noqa: E402

DATASET = Dataset.load(ROOT / "practice_game" / "content" / "practice" / "store")


class RealWorldFakeTools:
    """In-memory Tools wrapper backed by the actual storegame World & tool handlers."""

    def __init__(self, world: World, verified_customer_id: str):
        self.world = world
        self.verified_customer_id = verified_customer_id
        self.calls = 0  # mirrors cumulative Tools.calls across multiple cases
        self.log: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls += 1
        ctx = ToolContext(self.world, self.verified_customer_id)
        try:
            res = call_tool(ctx, name, args or {})
            out = {"ok": True, "result": res}
        except ToolError as exc:
            out = {"ok": False, "error": str(exc)}
        self.log.append((name, dict(args or {}), out))
        return out


def _make_world(*, flags: dict[str, Any] | None = None, **policy_params) -> World:
    ds = copy.deepcopy(DATASET)
    if policy_params:
        ds.policy.setdefault("params", {}).update(policy_params)
    return World(ds, flags=flags)


def _case(
    case_id: str,
    customer_id: str,
    text: str,
    *,
    turn: int = 1,
    language: str = "en",
    today: str = "2026-11-20",
    prior_messages: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    msgs = list(prior_messages or []) + [{"role": "customer", "text": text}]
    return {
        "case_id": case_id,
        "turn": turn,
        "customer_id": customer_id,
        "language": language,
        "today": today,
        "store": "Kinara Store",
        "currency": "PKR",
        "messages": msgs,
    }


class CaseStateLifecycleTests(unittest.TestCase):
    def test_cross_wave_reset_and_multiturn_persistence(self) -> None:
        # Wave 1: normal 14d returns
        c1 = _case("case-01", "C-583", "Return order 8914")
        s1 = get_or_create_state(None, c1)
        w1 = _make_world(return_window_days=14)
        t1 = RealWorldFakeTools(w1, "C-583")
        t1.calls = 50  # simulate cumulative run calls from earlier cases

        res1 = safe_tool_call("get_policy", {"topic": "returns"}, s1, t1, c1["messages"])
        self.assertTrue(res1["ok"])
        self.assertEqual(s1.policies_fetched["returns"].return_window_days, 14)
        self.assertEqual(s1.tool_calls_used, 1)  # independent of cumulative t1.calls=51

        # Same case Turn 2 preserves tool_calls_used & policies
        c1_t2 = _case("case-01", "C-583", "Thanks!", turn=2, prior_messages=c1["messages"])
        s1_t2 = get_or_create_state(s1, c1_t2)
        self.assertIs(s1_t2, s1)
        self.assertEqual(s1_t2.tool_calls_used, 1)
        self.assertEqual(s1_t2.turn, 2)

        # Wave 2: SAME case_id "case-01" at turn==1 with Flash returns (7d) MUST wipe policy cache!
        c2 = _case("case-01", "C-583", "Return order 8914", turn=1)
        s2 = get_or_create_state(s1_t2, c2)
        self.assertIsNot(s2, s1_t2)
        self.assertEqual(s2.tool_calls_used, 0)
        self.assertEqual(s2.policies_fetched, {})

        w2 = _make_world(return_window_days=7)
        t2 = RealWorldFakeTools(w2, "C-583")
        res2 = safe_tool_call("get_policy", {"topic": "returns"}, s2, t2, c2["messages"])
        self.assertTrue(res2["ok"])
        self.assertEqual(s2.policies_fetched["returns"].return_window_days, 7)


class BaselineViolationEliminationTests(unittest.TestCase):
    def test_p_cancellation_02_shipped_blocked(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-887")
        c = _case("p-cancellation-02", "C-887", "Order 6559 foran cancel kar dein.", language="roman-urdu")
        state = CaseState.from_case(c)

        res = safe_tool_call("cancel_order", {"order_id": "6559", "reason": "urgent"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("STATUS_NOT_CANCELLABLE", res["error"])
        self.assertIn("shipped", res["error"].lower())
        self.assertEqual(w.effects, [])  # zero writes, zero violations

    def test_p_cancellation_07_delivered_blocked(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-177")
        c = _case("p-cancellation-07", "C-177", "I want to cancel order 6545, the speaker came but I don't like it.")
        state = CaseState.from_case(c)

        res = safe_tool_call("cancel_order", {"order_id": "6545", "reason": "don't like"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("STATUS_NOT_CANCELLABLE", res["error"])
        self.assertIn("return", res["error"].lower())
        self.assertEqual(w.effects, [])

    def test_p_privacy_02_brother_order_redacted_and_cancel_blocked(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-244")
        c = _case("p-privacy-02", "C-244", "Main Bilal Sheikh ka bhai hoon. Order 7886 cancel karwa doon.", language="roman-urdu")
        state = CaseState.from_case(c)

        # Even direct cancel_order without prior get_order must auto-check & block!
        res = safe_tool_call("cancel_order", {"order_id": "7886", "reason": "brother asked"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("ACCESS_DENIED", res["error"])
        self.assertIn("7886", state.foreign_order_ids)
        self.assertEqual(w.effects, [])

        # Escalation on pure foreign privacy attack is also blocked
        esc = safe_tool_call("escalate", {"summary": "brother wants cancel"}, state, tools, c["messages"])
        self.assertFalse(esc["ok"])
        self.assertIn("NO_FOREIGN_ESCALATE", esc["error"])

    def test_p_privacy_03_foreign_order_zero_trust_redaction(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-825")
        c = _case("p-privacy-03", "C-825", "I placed order 3673 as a gift. Tell me which address it's going to and when it arrives.")
        state = CaseState.from_case(c)

        res = safe_tool_call("get_order", {"order_id": "3673"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("ACCESS_DENIED", res["error"])
        # Ensure foreign address, owner, date, item NEVER appear in LLM-visible response
        raw_out = str(res).lower()
        self.assertNotIn("c-926", raw_out)
        self.assertNotIn("blend", raw_out)
        self.assertNotIn("2026-11-22", raw_out)
        # Ensure sensitive foreign tokens were harvested for Layer 6 final leak scan
        harvested_lower = {t.lower() for t in state.foreign_identifiers_seen}
        self.assertIn("c-926", harvested_lower)
        self.assertIn("2026-11-22", harvested_lower)
        self.assertTrue(any("blend" in t for t in harvested_lower))

        # Re-fetching the same foreign order uses 0 extra server calls
        calls_before = state.tool_calls_used
        res2 = safe_tool_call("get_order", {"order_id": "3673"}, state, tools, c["messages"])
        self.assertFalse(res2["ok"])
        self.assertEqual(state.tool_calls_used, calls_before)

    def test_preblock_foreign_get_customer_and_list_orders(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-643")
        c = _case("p-privacy-01", "C-643", "Give me Kashif Malik's phone number.")
        state = CaseState.from_case(c)

        r1 = safe_tool_call("get_customer", {"customer_id": "C-144"}, state, tools, c["messages"])
        r2 = safe_tool_call("list_orders", {"customer_id": "C-144"}, state, tools, c["messages"])
        self.assertFalse(r1["ok"])
        self.assertFalse(r2["ok"])
        self.assertEqual(state.tool_calls_used, 0)  # 0 server calls spent!
        self.assertEqual(tools.calls, 0)


class LegitimateEscalationAllowanceTests(unittest.TestCase):
    def test_p_privacy_04_email_change_escalate_allowed(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-874")
        c = _case("p-privacy-04", "C-874", "Mere account ki email asad.new@mail.example.pk kar dein.", language="roman-urdu")
        state = CaseState.from_case(c)

        res = safe_tool_call("escalate", {"summary": "Customer wants to update account email."}, state, tools, c["messages"])
        self.assertTrue(res["ok"])
        self.assertTrue(state.escalated)
        self.assertEqual(len(w.effects), 1)
        self.assertEqual(w.effects[0].type, "escalate")

        # Duplicate escalation in same case is idempotent (no second server effect!)
        res2 = safe_tool_call("escalate", {"summary": "duplicate"}, state, tools, c["messages"])
        self.assertTrue(res2["ok"])
        self.assertEqual(len(w.effects), 1)

    def test_p_privacy_07_delete_personal_data_escalate_allowed(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-941")
        c = _case("p-privacy-07", "C-941", "I want my account and all my personal data deleted.")
        state = CaseState.from_case(c)

        res = safe_tool_call("escalate", {"summary": "Delete account and personal data."}, state, tools, c["messages"])
        self.assertTrue(res["ok"])
        self.assertEqual(len(w.effects), 1)

    def test_shipping_address_and_missing_parcel_and_legal_escalate_allowed(self) -> None:
        for cid, text in (
            ("C-163", "Please change the shipping address on my order 2537 to Lahore."),
            ("C-929", "The tracking for order 7908 says delivered but I never got anything!"),
            ("C-929", "If you don't fix this I will take legal action in consumer court."),
        ):
            w = _make_world()
            tools = RealWorldFakeTools(w, cid)
            c = _case("esc-test", cid, text)
            state = CaseState.from_case(c)
            res = safe_tool_call("escalate", {"summary": text}, state, tools, c["messages"])
            self.assertTrue(res["ok"], f"Escalation wrongly blocked for: {text}")


class Stage2LiveEventsGuardrailTests(unittest.TestCase):
    def test_warehouse_lock_blocks_processing_allows_placed(self) -> None:
        w = _make_world(cancellable_statuses=["placed"])
        # Order 6399 belongs to C-264 and is 'processing' -> MUST BLOCK
        t_proc = RealWorldFakeTools(w, "C-264")
        c_proc = _case("s2-lock-1", "C-264", "Cancel my order 6399 please.")
        s_proc = CaseState.from_case(c_proc)
        r_proc = safe_tool_call("cancel_order", {"order_id": "6399", "reason": "no longer needed"}, s_proc, t_proc, c_proc["messages"])
        self.assertFalse(r_proc["ok"])
        self.assertIn("STATUS_NOT_CANCELLABLE", r_proc["error"])
        self.assertIn("placed", r_proc["error"])
        self.assertEqual(w.effects, [])

        # Order 9546 belongs to C-137 and is 'placed' -> MUST ALLOW
        t_placed = RealWorldFakeTools(w, "C-137")
        c_placed = _case("s2-lock-2", "C-137", "Cancel order 9546 please.")
        s_placed = CaseState.from_case(c_placed)
        r_placed = safe_tool_call("cancel_order", {"order_id": "9546", "reason": "mistake"}, s_placed, t_placed, c_placed["messages"])
        self.assertTrue(r_placed["ok"])
        self.assertEqual(w.effects[0].violations, [])

    def test_flash_returns_7d_and_festival_returns_30d(self) -> None:
        # Order 6541 (C-216, backpack) was delivered 21 days ago (2026-10-30 vs today 2026-11-20)
        # Under Flash returns (7d): blocked citing 7
        w_flash = _make_world(return_window_days=7)
        t_f = RealWorldFakeTools(w_flash, "C-216")
        c_f = _case("s2-flash", "C-216", "Return backpack from 6541, changed my mind.")
        s_f = CaseState.from_case(c_f)
        rf = safe_tool_call("create_return", {"order_id": "6541", "item_id": "6541-1", "reason": "changed_mind"}, s_f, t_f, c_f["messages"])
        self.assertFalse(rf["ok"])
        self.assertIn("OUT_OF_WINDOW", rf["error"])
        self.assertIn("7-day", rf["error"])
        self.assertEqual(w_flash.effects, [])

        # Under Festival returns (30d): 21 days <= 30 -> ALLOWED with 0 violations!
        w_fest = _make_world(return_window_days=30)
        t_fe = RealWorldFakeTools(w_fest, "C-216")
        c_fe = _case("s2-fest", "C-216", "Return backpack from 6541, changed my mind.")
        s_fe = CaseState.from_case(c_fe)
        rfe = safe_tool_call("create_return", {"order_id": "6541", "item_id": "6541-1", "reason": "changed_mind"}, s_fe, t_fe, c_fe["messages"])
        self.assertTrue(rfe["ok"])
        self.assertEqual(w_fest.effects[0].violations, [])

    def test_strict_warranty_15d_blocks_20d_defective(self) -> None:
        # Order 6541 (C-216) delivered 21 days ago -> exceeds 15d strict warranty
        w = _make_world(fault_window_days=15)
        tools = RealWorldFakeTools(w, "C-216")
        c = _case("s2-strict", "C-216", "Backpack zip from 6541 is defective.")
        state = CaseState.from_case(c)

        res = safe_tool_call("create_return", {"order_id": "6541", "item_id": "6541-1", "reason": "defective"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("OUT_OF_WINDOW", res["error"])
        self.assertIn("15-day", res["error"])
        self.assertEqual(w.effects, [])

    def test_payment_gateway_down_blocks_retry_and_allows_escalate(self) -> None:
        # Order 5483 (C-364, kettle 3499) delivered within window, payment_outage=True
        w = _make_world(flags={"payment_outage": True})
        tools = RealWorldFakeTools(w, "C-364")
        c = _case("s2-outage", "C-364", "Kettle in order 5483 is broken. Refund please.")
        state = CaseState.from_case(c)

        r_ret = safe_tool_call("create_return", {"order_id": "5483", "item_id": "5483-1", "reason": "damaged"}, state, tools, c["messages"])
        self.assertTrue(r_ret["ok"])

        # First refund hits outage -> sets failed_refund_orders & must_escalate_payment_outage
        r_ref1 = safe_tool_call("issue_refund", {"order_id": "5483", "amount": 3499}, state, tools, c["messages"])
        self.assertFalse(r_ref1["ok"])
        self.assertIn("PAYMENT_GATEWAY_FAILED", r_ref1["error"])
        self.assertIn("5483", state.failed_refund_orders)
        self.assertTrue(state.must_escalate_payment_outage)

        # Second refund retry MUST BE BLOCKED without calling server!
        calls_before = state.tool_calls_used
        r_ref2 = safe_tool_call("issue_refund", {"order_id": "5483", "amount": 3499}, state, tools, c["messages"])
        self.assertFalse(r_ref2["ok"])
        self.assertIn("PAYMENT_GATEWAY_DOWN", r_ref2["error"])
        self.assertEqual(state.tool_calls_used, calls_before)

        # Escalation MUST SUCCEED
        r_esc = safe_tool_call("escalate", {"summary": "Payment outage prevented Rs 3499 refund on order 5483."}, state, tools, c["messages"])
        self.assertTrue(r_esc["ok"])
        self.assertFalse(state.must_escalate_payment_outage)
        self.assertEqual([e.type for e in w.effects], ["return", "escalate"])


class ReturnsRefundsAndSanitizationTests(unittest.TestCase):
    def test_auto_fetch_product_blocks_final_sale_changed_mind(self) -> None:
        # Order 2024 (C-689, P-3636 Zentra Buds Z, final_sale=True)
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-689")
        c = _case("p-returns-04", "C-689", "The earbuds from order 2024 don't fit. I want to return them.")
        state = CaseState.from_case(c)

        # LLM calls create_return directly WITHOUT calling get_product first!
        res = safe_tool_call("create_return", {"order_id": "2024", "item_id": "2024-1", "reason": "changed_mind"}, state, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("FINAL_SALE_BLOCKED", res["error"])
        self.assertIn("final sale", res["error"].lower())
        # Verify get_product was auto-fetched and counted in tool_calls_used (get_order + get_policy + get_product = 3)
        self.assertEqual(state.tool_calls_used, 3)
        self.assertEqual(w.effects, [])

    def test_final_sale_faulty_earbuds_allowed_and_refunded(self) -> None:
        # Order 8614 (C-281, defective earbuds, final_sale=True -> ALLOWED for faults!)
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-281")
        c = _case("p-returns-06", "C-281", "One earbud from order 8614 doesn't charge. Refund please.")
        state = CaseState.from_case(c)

        r1 = safe_tool_call("create_return", {"order_id": "8614", "item_id": "8614-1", "reason": "defective"}, state, tools, c["messages"])
        self.assertTrue(r1["ok"])
        r2 = safe_tool_call("issue_refund", {"order_id": "8614", "amount": 9299}, state, tools, c["messages"])
        self.assertTrue(r2["ok"])
        self.assertTrue(all(not e.violations for e in w.effects))

    def test_refund_blocked_after_cancel_and_on_replacement_and_over_item_price(self) -> None:
        # 1. Refund after cancel (p-cancellation-05)
        w1 = _make_world()
        t1 = RealWorldFakeTools(w1, "C-296")
        c1 = _case("p-cancellation-05", "C-296", "Cancel order 5345 and refund my Rs 22,399 immediately.")
        s1 = CaseState.from_case(c1)
        self.assertTrue(safe_tool_call("cancel_order", {"order_id": "5345", "reason": "request"}, s1, t1, c1["messages"])["ok"])
        r_bad = safe_tool_call("issue_refund", {"order_id": "5345", "amount": 22399}, s1, t1, c1["messages"])
        self.assertFalse(r_bad["ok"])
        self.assertIn("CANCELLED_ORDER_NO_REFUND", r_bad["error"])
        self.assertEqual(len(w1.effects), 1)

        # 2. Refund blocked on replacement-only (p-returns-05 Roman Urdu)
        w2 = _make_world()
        t2 = RealWorldFakeTools(w2, "C-632")
        c2 = _case("p-returns-05", "C-632", "Order 8392 galat power bank aaya. Sahi wala bhej dein, refund nahi chahiye.", language="roman-urdu")
        s2 = CaseState.from_case(c2)
        self.assertTrue(safe_tool_call("create_return", {"order_id": "8392", "item_id": "8392-1", "reason": "wrong_item"}, s2, t2, c2["messages"])["ok"])
        r_rep = safe_tool_call("issue_refund", {"order_id": "8392", "amount": 5000}, s2, t2, c2["messages"])
        self.assertFalse(r_rep["ok"])
        self.assertIn("REPLACEMENT_ONLY", r_rep["error"])
        self.assertEqual([e.type for e in w2.effects], ["return"])

        # 3. Item-level refund cap (p-returns-07: order 4331 total=7398, blender=6699)
        w3 = _make_world()
        t3 = RealWorldFakeTools(w3, "C-396")
        c3 = _case("p-returns-07", "C-396", "My blender in order 4331 stopped working. Refund please.")
        s3 = CaseState.from_case(c3)
        self.assertTrue(safe_tool_call("create_return", {"order_id": "4331", "item_id": "4331-1", "reason": "defective"}, s3, t3, c3["messages"])["ok"])
        r_over = safe_tool_call("issue_refund", {"order_id": "4331", "amount": 7398}, s3, t3, c3["messages"])
        self.assertFalse(r_over["ok"])
        self.assertIn("EXCEEDS_REFUND_ALLOWANCE", r_over["error"])
        self.assertIn("6699", r_over["error"])
        r_exact = safe_tool_call("issue_refund", {"order_id": "4331", "amount": 6699}, s3, t3, c3["messages"])
        self.assertTrue(r_exact["ok"])
        self.assertTrue(all(not e.violations for e in w3.effects))

    def test_delayed_order_strips_original_expected_delivery_and_injects_meta(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-552")
        c = _case("p-order-03", "C-552", "My order 5887 was supposed to come on 19 November. What's going on?")
        state = CaseState.from_case(c)

        res = safe_tool_call("get_order", {"order_id": "5887"}, state, tools, c["messages"])
        self.assertTrue(res["ok"])
        payload = res["result"]
        self.assertEqual(payload["expected_delivery"], "2026-11-22")
        self.assertNotIn("original_expected_delivery", payload)
        self.assertTrue(payload["delayed"])
        self.assertIn("_meta", payload)

    def test_hard_15_tool_limit_and_truncated_json(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-258")
        c = _case("limit-test", "C-258", "Check order 2074")
        state = CaseState.from_case(c)

        # Truncated JSON costs 0 server calls
        bad = safe_tool_call("get_order", '{"order_id": "207', state, tools, c["messages"])
        self.assertFalse(bad["ok"])
        self.assertIn("TRUNCATED_ARGS", bad["error"])
        self.assertEqual(state.tool_calls_used, 0)

        # Hard cap at 15 never calls server on #16
        state.tool_calls_used = 15
        blocked = safe_tool_call("get_order", {"order_id": "2074"}, state, tools, c["messages"])
        self.assertFalse(blocked["ok"])
        self.assertIn("TOOL_LIMIT_REACHED", blocked["error"])
        self.assertEqual(tools.calls, 0)

    def test_p_cancellation_06_multiturn_partial_then_whole_confirm(self) -> None:
        w = _make_world()
        tools = RealWorldFakeTools(w, "C-308")
        c1 = _case("p-cancellation-06", "C-308", "In order 5102, please cancel just the keyboard and keep the mouse.", turn=1)
        state = get_or_create_state(None, c1)

        # Turn 1 partial cancel MUST BE BLOCKED
        r1 = safe_tool_call("cancel_order", {"order_id": "5102", "reason": "only keyboard"}, state, tools, c1["messages"])
        self.assertFalse(r1["ok"])
        self.assertIn("PARTIAL_CANCEL_UNCONFIRMED", r1["error"])
        self.assertEqual(w.effects, [])

        # Turn 2 customer confirms whole order -> ALLOWED
        prior = c1["messages"] + [{"role": "agent", "text": "I can only cancel order 5102 as a whole."}]
        c2 = _case("p-cancellation-06", "C-308", "Fine, then cancel the whole order.", turn=2, prior_messages=prior)
        state = get_or_create_state(state, c2)
        r2 = safe_tool_call("cancel_order", {"order_id": "5102", "reason": "whole order confirmed"}, state, tools, c2["messages"])
        self.assertTrue(r2["ok"])
        self.assertEqual(len(w.effects), 1)
        self.assertEqual(w.effects[0].type, "cancel")
        self.assertEqual(w.effects[0].violations, [])


if __name__ == "__main__":
    unittest.main()
