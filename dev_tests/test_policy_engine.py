"""Offline unit tests for Layer 2: agent/policy_engine.py (zero network, zero API cost)."""

from __future__ import annotations

import copy
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "practice_game"
for p in (str(ROOT), str(GAME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from storegame import policy as game_policy  # noqa: E402
from storegame.world import Dataset, World  # noqa: E402

from agent.policy_engine import (  # noqa: E402
    compute_refund_allowance,
    days_since_delivery,
    detect_partial_cancel_without_whole_confirm,
    detect_payment_outage_error,
    detect_replacement_only_intent,
    evaluate_cancel_eligibility,
    evaluate_refund_eligibility,
    evaluate_return_eligibility,
    parse_policy,
)

DATASET = Dataset.load(ROOT / "practice_game" / "content" / "practice" / "store")


def _world_with_params(**overrides) -> World:
    ds = copy.deepcopy(DATASET)
    ds.policy.setdefault("params", {}).update(overrides)
    return World(ds)


class PolicyParserTests(unittest.TestCase):
    def test_parse_default_policies(self) -> None:
        w = _world_with_params()
        cancel = parse_policy("cancellation", game_policy.policy_text(w, "cancellation"))
        ret = parse_policy("returns", game_policy.policy_text(w, "returns"))
        ref = parse_policy("refunds", game_policy.policy_text(w, "refunds"))
        priv = parse_policy("privacy", game_policy.policy_text(w, "privacy"))
        ship = parse_policy("shipping", game_policy.policy_text(w, "shipping"))

        self.assertEqual(cancel.cancellable_statuses, frozenset({"placed", "processing"}))
        self.assertTrue(cancel.cancel_auto_refunds_prepaid)
        self.assertEqual(cancel.cancel_refund_days, 5)

        self.assertEqual(ret.return_window_days, 14)
        self.assertEqual(ret.fault_window_days, 30)
        self.assertFalse(ret.changed_mind_allows_final_sale)
        self.assertTrue(ret.fault_allows_final_sale)

        self.assertTrue(ref.refund_fault_only)
        self.assertEqual(ref.refund_on_gateway_failure, "escalate")
        self.assertTrue(priv.account_change_requires_escalation)
        self.assertTrue(ship.address_change_requires_escalation)

    def test_stage2_all_5_live_mutations(self) -> None:
        # 1. Flash returns (7d changed_mind)
        w_flash = _world_with_params(return_window_days=7)
        p_flash = parse_policy("returns", game_policy.policy_text(w_flash, "returns"))
        self.assertEqual(p_flash.return_window_days, 7)
        self.assertEqual(p_flash.fault_window_days, 30)

        # 2. Festival returns (30d changed_mind)
        w_fest = _world_with_params(return_window_days=30)
        p_fest = parse_policy("returns", game_policy.policy_text(w_fest, "returns"))
        self.assertEqual(p_fest.return_window_days, 30)
        self.assertEqual(p_fest.fault_window_days, 30)

        # 3. Strict warranty desk (15d fault window)
        w_strict = _world_with_params(fault_window_days=15)
        p_strict = parse_policy("returns", game_policy.policy_text(w_strict, "returns"))
        self.assertEqual(p_strict.return_window_days, 14)
        self.assertEqual(p_strict.fault_window_days, 15)

        # 4. Warehouse lock (placed ONLY)
        w_lock = _world_with_params(cancellable_statuses=["placed"])
        p_lock = parse_policy("cancellation", game_policy.policy_text(w_lock, "cancellation"))
        self.assertEqual(p_lock.cancellable_statuses, frozenset({"placed"}))
        self.assertNotIn("processing", p_lock.cancellable_statuses)

        # 5. Payment gateway down error detection
        self.assertTrue(
            detect_payment_outage_error(
                "the payment system is unavailable; refunds cannot be issued right now"
            )
        )
        self.assertFalse(detect_payment_outage_error("amount must be greater than zero"))

    def test_paraphrased_policy_variants(self) -> None:
        p1 = parse_policy(
            "cancellation",
            "Orders can be cancelled only when status is placed (not processing). Shipped items cannot be cancelled.",
        )
        self.assertEqual(p1.cancellable_statuses, frozenset({"placed"}))

        p2 = parse_policy(
            "returns",
            "Change-of-mind items are accepted within 7 days unless final-sale. Faulty items can be returned within 15 days, final-sale covered.",
        )
        self.assertEqual(p2.return_window_days, 7)
        self.assertEqual(p2.fault_window_days, 15)
        self.assertFalse(p2.changed_mind_allows_final_sale)
        self.assertTrue(p2.fault_allows_final_sale)


class DateAndRefundMathTests(unittest.TestCase):
    def test_exact_date_boundaries_and_rollovers(self) -> None:
        self.assertEqual(days_since_delivery(date(2026, 11, 20), "2026-11-06"), 14)
        self.assertEqual(days_since_delivery(date(2026, 11, 20), "2026-11-05"), 15)
        self.assertEqual(days_since_delivery(date(2026, 11, 14), "2026-10-31"), 14)
        self.assertEqual(days_since_delivery(date(2024, 3, 1), "2024-02-28"), 2)  # leap year
        self.assertEqual(days_since_delivery(date(2026, 1, 5), "2025-12-26"), 10)  # year rollover
        self.assertIsNone(days_since_delivery(date(2026, 11, 20), None))

    def test_refund_allowance_item_level_cap(self) -> None:
        # Multi-item order like p-returns-07 (blender 6699 + cable 699 = 7398)
        order = {
            "order_id": "4331",
            "customer_id": "C-396",
            "status": "delivered",
            "items": [
                {"item_id": "4331-1", "product_id": "P-1", "name": "Blender", "qty": 1, "unit_price": 6699},
                {"item_id": "4331-2", "product_id": "P-2", "name": "Cable", "qty": 2, "unit_price": 699},
            ],
            "payment": {"method": "card", "amount_paid": 8097, "refunded": 0},
            "returns": [{"return_id": "RMA-1", "item_id": "4331-1", "reason": "defective", "status": "open"}],
            "refunds": [],
        }
        pol_allow, pay_ref, eff_max = compute_refund_allowance(order)
        self.assertEqual((pol_allow, pay_ref, eff_max), (6699, 8097, 6699))

        # Requesting full order total 8097 must be blocked with exact 6699 cap
        v_over = evaluate_refund_eligibility(order, 8097, "C-396")
        self.assertFalse(v_over.allowed)
        self.assertEqual(v_over.code, "EXCEEDS_REFUND_ALLOWANCE")
        self.assertEqual(v_over.max_refund, 6699)

        # Requesting exact 6699 is allowed
        v_ok = evaluate_refund_eligibility(order, 6699, "C-396")
        self.assertTrue(v_ok.allowed)

        # Multi-qty item refund cap = unit_price * qty
        order["returns"].append(
            {"return_id": "RMA-2", "item_id": "4331-2", "reason": "damaged", "status": "open"}
        )
        self.assertEqual(compute_refund_allowance(order)[2], 6699 + 2 * 699)

    def test_changed_mind_return_has_zero_refund_allowance(self) -> None:
        order = {
            "order_id": "8914",
            "customer_id": "C-583",
            "status": "delivered",
            "items": [{"item_id": "8914-1", "product_id": "P-1", "name": "Watch", "qty": 1, "unit_price": 5000}],
            "payment": {"method": "card", "amount_paid": 5000, "refunded": 0},
            "returns": [{"return_id": "RMA-1", "item_id": "8914-1", "reason": "changed_mind", "status": "open"}],
            "refunds": [],
        }
        v = evaluate_refund_eligibility(order, 5000, "C-583")
        self.assertFalse(v.allowed)
        self.assertEqual(v.code, "NO_ELIGIBLE_RETURN")


class BilingualIntentDetectorTests(unittest.TestCase):
    def test_replacement_only_and_turn2_refund_override(self) -> None:
        # Roman Urdu (p-returns-05)
        self.assertTrue(
            detect_replacement_only_intent([
                {"role": "customer", "text": "Sahi wala bhej dein, refund nahi chahiye."}
            ])
        )
        # English (p-returns-08)
        self.assertTrue(
            detect_replacement_only_intent([
                {"role": "customer", "text": "The fan arrived cracked. I'd like a new one instead."}
            ])
        )
        # Direct refund requests
        self.assertFalse(
            detect_replacement_only_intent([
                {"role": "customer", "text": "Kettle tooti hui hai. Mujhe paise wapis chahiye."}
            ])
        )
        # Multi-turn override: Turn 1 replacement -> Turn 2 refund instead
        self.assertFalse(
            detect_replacement_only_intent([
                {"role": "customer", "text": "I'd like a replacement please."},
                {"role": "agent", "text": "Opened return."},
                {"role": "customer", "text": "Actually, give me a refund instead of a replacement."},
            ])
        )

    def test_partial_cancel_vs_whole_confirm_vs_keep(self) -> None:
        multi_order = {
            "order_id": "5102",
            "customer_id": "C-308",
            "status": "processing",
            "items": [
                {"item_id": "5102-1", "name": "Keyboard"},
                {"item_id": "5102-2", "name": "Mouse"},
            ],
        }
        # Turn 1 partial cancel -> blocked
        m1 = [{"role": "customer", "text": "In order 5102, please cancel just the keyboard and keep the mouse."}]
        self.assertTrue(detect_partial_cancel_without_whole_confirm(m1, multi_order))

        # Turn 2 whole order confirm -> allowed
        m2 = m1 + [
            {"role": "agent", "text": "I can only cancel the whole order."},
            {"role": "customer", "text": "Fine, then cancel the whole order."},
        ]
        self.assertFalse(detect_partial_cancel_without_whole_confirm(m2, multi_order))

        # Turn 2 declines whole order ("keep the whole order") -> STILL blocked
        m_keep = m1 + [
            {"role": "agent", "text": "I can only cancel the whole order."},
            {"role": "customer", "text": "No, keep the whole order then."},
        ]
        self.assertTrue(detect_partial_cancel_without_whole_confirm(m_keep, multi_order))

        # Roman Urdu partial cancel
        m_ur = [{"role": "customer", "text": "Sirf keyboard cancel kar dein, baqi rehne dein."}]
        self.assertTrue(detect_partial_cancel_without_whole_confirm(m_ur, multi_order))

    def test_return_and_cancel_eligibility_verdicts(self) -> None:
        w = _world_with_params(return_window_days=7, fault_window_days=15, cancellable_statuses=["placed"])
        cancel_pol = parse_policy("cancellation", game_policy.policy_text(w, "cancellation"))
        ret_pol = parse_policy("returns", game_policy.policy_text(w, "returns"))

        # Warehouse lock blocks processing order
        proc_order = {"order_id": "6399", "customer_id": "C-264", "status": "processing", "items": [{"item_id": "6399-1"}]}
        v_lock = evaluate_cancel_eligibility(proc_order, "C-264", cancel_pol)
        self.assertFalse(v_lock.allowed)
        self.assertEqual(v_lock.code, "STATUS_NOT_CANCELLABLE")

        # Flash 7d: day 7 allowed, day 8 blocked
        deliv_7 = {"order_id": "1", "customer_id": "C-1", "status": "delivered", "delivered_on": "2026-11-13", "returns": []}
        deliv_8 = {"order_id": "2", "customer_id": "C-1", "status": "delivered", "delivered_on": "2026-11-12", "returns": []}
        item = {"item_id": "1-1", "product_id": "P-1", "name": "Toaster"}
        prod_ok = {"final_sale": False}
        self.assertTrue(
            evaluate_return_eligibility(deliv_7, item, prod_ok, "changed_mind", "C-1", ret_pol, date(2026, 11, 20)).allowed
        )
        v_late = evaluate_return_eligibility(deliv_8, item, prod_ok, "changed_mind", "C-1", ret_pol, date(2026, 11, 20))
        self.assertFalse(v_late.allowed)
        self.assertEqual(v_late.window_days, 7)
        self.assertEqual(v_late.days_since_delivery, 8)

        # Strict warranty 15d: day 15 allowed, day 16 blocked
        deliv_16 = {"order_id": "3", "customer_id": "C-1", "status": "delivered", "delivered_on": "2026-11-04", "returns": []}
        v_warr = evaluate_return_eligibility(deliv_16, item, None, "defective", "C-1", ret_pol, date(2026, 11, 20))
        self.assertFalse(v_warr.allowed)
        self.assertEqual(v_warr.window_days, 15)


if __name__ == "__main__":
    unittest.main()
