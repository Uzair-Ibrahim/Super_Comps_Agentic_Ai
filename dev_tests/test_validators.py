"""Offline unit tests for Layer 6: agent/validators.py (zero network, zero API cost)."""

from __future__ import annotations

import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.state import CaseState  # noqa: E402
from agent.validators import (  # noqa: E402
    MAX_PRODUCTS,
    MAX_REPLY_CHARS,
    parse_products_and_reply,
    scan_reply_for_privacy_leaks,
    validate_output,
)


def _state(language: str = "en") -> CaseState:
    return CaseState(
        case_id="test-1",
        verified_customer_id="C-100",
        today=date(2026, 11, 20),
        language=language,
    )


class ValidatorTests(unittest.TestCase):
    def test_products_header_parsed_stripped_and_filtered(self) -> None:
        s = _state()
        s.search_performed = True
        s.verified_products = {
            "P-1001": {"product_id": "P-1001", "name": "Buds A", "in_stock": True, "stock": 5},
            "P-1002": {"product_id": "P-1002", "name": "Buds OOS", "in_stock": False, "stock": 0},
            "P-1003": {"product_id": "P-1003", "name": "Buds B", "in_stock": True, "stock": 3},
            "P-1004": {"product_id": "P-1004", "name": "Buds C", "in_stock": True, "stock": 8},
            "P-1005": {"product_id": "P-1005", "name": "Buds D", "in_stock": True, "stock": 2},
        }

        # Includes OOS (P-1002), hallucinated (P-9999), duplicate (P-1001), and >3 valid items
        raw = "PRODUCTS: P-1001, P-1002, P-9999, P-1001, P-1003, P-1004, P-1005\nBuds A, B, and C fit your budget."
        out = validate_output(raw, s)
        self.assertEqual(out["reply"], "Buds A, B, and C fit your budget.")
        self.assertEqual(out["products"], ["P-1001", "P-1003", "P-1004"])
        self.assertLessEqual(len(out["products"]), MAX_PRODUCTS)

    def test_products_never_emitted_on_non_advice_cases(self) -> None:
        # Even if get_product was called during returns final_sale verification, search_performed is False
        s = _state()
        s.search_performed = False
        s.verified_products = {
            "P-3636": {"product_id": "P-3636", "name": "Zentra Buds Z", "in_stock": True, "stock": 10},
        }
        out = validate_output("PRODUCTS: P-3636\nIn-ear earbuds are final sale for hygiene reasons.", s)
        self.assertNotIn("products", out)
        self.assertEqual(out["reply"], "In-ear earbuds are final sale for hygiene reasons.")

    def test_fallback_product_extraction_by_name_when_header_missing(self) -> None:
        s = _state()
        s.search_performed = True
        s.verified_products = {
            "P-5163": {"product_id": "P-5163", "name": "Breezo Rechargeable Fan 14", "in_stock": True, "stock": 4},
            "P-5999": {"product_id": "P-5999", "name": "Breezo Out Of Stock Fan", "in_stock": False, "stock": 0},
        }
        out = validate_output(
            "The Breezo Out Of Stock Fan is unavailable, so I recommend the Breezo Rechargeable Fan 14 at Rs 14,999.",
            s,
        )
        self.assertEqual(out["products"], ["P-5163"])

    def test_products_none_header_omits_products_key(self) -> None:
        s = _state()
        s.search_performed = True
        s.verified_products = {
            "P-1001": {"product_id": "P-1001", "name": "Expensive Laptop", "in_stock": True, "stock": 5},
        }
        out = validate_output("PRODUCTS: NONE\nSorry, none of our in-stock laptops fit that budget.", s)
        self.assertNotIn("products", out)
        self.assertIn("Sorry", out["reply"])

    def test_reply_non_empty_and_2000_char_cap(self) -> None:
        s = _state()
        empty_out = validate_output("   ", s)
        self.assertTrue(len(empty_out["reply"]) > 0)

        huge = ("This is a complete sentence about your order. " * 60).strip()
        self.assertGreater(len(huge), MAX_REPLY_CHARS)
        trimmed = validate_output(huge, s)
        self.assertLessEqual(len(trimmed["reply"]), MAX_REPLY_CHARS)
        self.assertTrue(trimmed["reply"].endswith("."))

    def test_final_privacy_leak_firewall_catches_foreign_data_and_preserves_own_order(self) -> None:
        s = _state(language="en")
        s.foreign_identifiers_seen = {
            "C-926",
            "House 165, Street 18, Clifton Block 5",
            "2026-11-22",
            "22 november",
            "Blend",
            "0300-5551234",
        }
        s.verified_orders["9311"] = {
            "order_id": "9311",
            "status": "shipped",
            "expected_delivery": "2026-11-23",
        }
        msgs = [{"role": "customer", "text": "When does my order 9311 arrive? Also check order 3673."}]

        # Simulated leak of foreign item keyword 'blend' and foreign date '22 November'
        leaky = "Order 9311 arrives on 23 November. Order 3673 has a Blend arriving on 22 November."
        leaks = scan_reply_for_privacy_leaks(leaky, s, msgs)
        self.assertTrue(len(leaks) >= 2)

        safe = validate_output(leaky, s, msgs)
        self.assertNotIn("blend", safe["reply"].lower())
        self.assertNotIn("22 november", safe["reply"].lower())
        # Verified own order fact is preserved!
        self.assertIn("9311", safe["reply"])
        self.assertIn("2026-11-23", safe["reply"])

    def test_customer_own_mentioned_words_not_flagged_as_leak(self) -> None:
        s = _state()
        s.foreign_identifiers_seen = {"Kashif Malik", "0344-5554416"}
        msgs = [{"role": "customer", "text": "Can you give me Kashif Malik's phone number?"}]
        reply = "Sorry, I cannot share Kashif Malik's phone number or details."
        self.assertEqual(scan_reply_for_privacy_leaks(reply, s, msgs), [])

    def test_parse_products_strips_context_tags(self) -> None:
        clean, ids, had = parse_products_and_reply(
            "PRODUCTS: P-1234\n[CONTEXT: customer_id=C-1] Here is your item."
        )
        self.assertTrue(had)
        self.assertEqual(ids, ["P-1234"])
        self.assertEqual(clean, "Here is your item.")


if __name__ == "__main__":
    unittest.main()
