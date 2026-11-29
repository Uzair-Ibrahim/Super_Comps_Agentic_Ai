"""Tier 1 Event-Day Offline Chaos Suite (55+ deterministic tests, zero API calls).

Tests:
  1. Exact +-1 day policy boundaries across all 5 Stage 2 events + leap/month/year rollovers.
  2. Cross-wave same-process continuity across simulated Waves 1 -> 6 via agent.main.run().
  3. 150-token cutoff recovery, truncated JSON, phantom-action guard, payment-outage safety net,
     10-model / 15-tool multi-turn ceilings, fact-completeness audit, and exception firewall.
  4. Container compliance: AST stdlib-only, read-only FS (zero disk writes), anti-overfitting,
     COMPACT_TOOL_SCHEMAS exact parity with locked agent/tools.py, and bounded memory footprint.
"""

from __future__ import annotations

import ast
import copy
import json
import re
import sys
import tracemalloc
import unittest
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "practice_game"
for p in (str(ROOT), str(GAME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from storegame import policy as game_policy  # noqa: E402
from storegame.tools import ToolContext, ToolError, call_tool  # noqa: E402
from storegame.world import Dataset, World  # noqa: E402

import agent.main as agent_main  # noqa: E402
from agent.guardrails import safe_tool_call  # noqa: E402
from agent.loop_controller import audit_and_enrich_reply  # noqa: E402
from agent.model import MAX_CALLS_PER_CASE, ModelLimitError, Usage  # noqa: E402
from agent.policy_engine import days_since_delivery, evaluate_return_eligibility, parse_policy  # noqa: E402
from agent.prompts import COMPACT_TOOL_SCHEMAS, STATIC_SYSTEM_PROMPT  # noqa: E402
from agent.state import CaseState  # noqa: E402
from agent.tools import SCHEMAS as LOCKED_SCHEMAS  # noqa: E402

DATASET = Dataset.load(ROOT / "practice_game" / "content" / "practice" / "store")
EDITABLE_AGENT_FILES = (
    "agent/main.py",
    "agent/state.py",
    "agent/policy_engine.py",
    "agent/guardrails.py",
    "agent/prompts.py",
    "agent/loop_controller.py",
    "agent/validators.py",
)


class WorldTools:
    """In-memory Tools backed by real storegame.World with strict 15-call assertion."""

    def __init__(self, world: World, customer_id: str):
        self.world = world
        self.customer_id = customer_id
        self.calls = 0
        self.history: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    def call(self, name: str, args: dict[str, Any] | str | None = None) -> dict[str, Any]:
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return {"ok": False, "error": "arguments are not valid JSON"}
        self.calls += 1
        ctx = ToolContext(self.world, self.customer_id)
        try:
            res = call_tool(ctx, name, args or {})
            out = {"ok": True, "result": res}
        except ToolError as exc:
            out = {"ok": False, "error": str(exc)}
        self.history.append((name, dict(args or {}), out))
        return out


class ScriptedModel:
    """Deterministic fake Model matching locked agent/model.py interface & limits."""

    def __init__(self, steps: list[Any]):
        self._steps = list(steps)
        self._idx = 0
        self.case = Usage()
        self.total = Usage()
        self.seen_messages: list[list[dict[str, Any]]] = []

    def start_case(self, _case_id: str) -> None:
        self.case = Usage()

    def chat(self, messages: list[dict[str, Any]], tools=None, max_tokens: int = 150, **kwargs):
        if self.case.calls >= MAX_CALLS_PER_CASE:
            raise ModelLimitError("no more than 10 model calls per case")
        self.seen_messages.append(copy.deepcopy(messages))
        if self._idx >= len(self._steps):
            step = ("Here is your update.", [], 15)
        else:
            step = self._steps[self._idx]
            self._idx += 1

        if callable(step):
            step = step(messages, tools)
        if isinstance(step, Exception):
            raise step

        content, tool_calls_spec, out_toks = step
        self.case.calls += 1
        self.case.output_tokens += out_toks
        self.total.calls += 1
        self.total.output_tokens += out_toks

        tcs = None
        if tool_calls_spec:
            tcs = [
                SimpleNamespace(
                    id=f"call_{self.case.calls}_{i}",
                    type="function",
                    function=SimpleNamespace(
                        name=name,
                        arguments=args if isinstance(args, str) else json.dumps(args),
                    ),
                )
                for i, (name, args) in enumerate(tool_calls_spec)
            ]
        return SimpleNamespace(content=content, tool_calls=tcs)


def _world(*, flags: dict[str, Any] | None = None, today: str | None = None, **params) -> World:
    ds = copy.deepcopy(DATASET)
    if today:
        ds.store["today"] = today
    if params:
        ds.policy.setdefault("params", {}).update(params)
    return World(ds, flags=flags)


def _mk_case(
    case_id: str,
    customer_id: str,
    messages: list[dict[str, str]],
    *,
    turn: int = 1,
    today: str = "2026-11-20",
    language: str = "en",
) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "turn": turn,
        "customer_id": customer_id,
        "language": language,
        "today": today,
        "store": "Kinara Store",
        "currency": "PKR",
        "messages": messages,
    }


# ======================================================================================
# 1. Exact +-1 Day Policy Boundary Matrix (24 tests)
# ======================================================================================


class PolicyBoundaryMatrixTests(unittest.TestCase):
    def _assert_window_boundary(
        self,
        *,
        today: date,
        days_ago: int,
        reason: str,
        expect_allowed: bool,
        return_window: int = 14,
        fault_window: int = 30,
        final_sale: bool = False,
    ) -> None:
        w = _world(
            today=today.isoformat(),
            return_window_days=return_window,
            fault_window_days=fault_window,
        )
        pol = parse_policy("returns", game_policy.policy_text(w, "returns"))
        delivered_on = (today - timedelta(days=days_ago)).isoformat()
        order = {
            "order_id": "9001",
            "customer_id": "C-1",
            "status": "delivered",
            "delivered_on": delivered_on,
            "returns": [],
        }
        item = {"item_id": "9001-1", "product_id": "P-1", "name": "Test Item"}
        prod = {"final_sale": final_sale, "final_sale_reason": "clearance" if final_sale else None}
        verdict = evaluate_return_eligibility(order, item, prod, reason, "C-1", pol, today)
        self.assertEqual(
            verdict.allowed,
            expect_allowed,
            f"today={today} days_ago={days_ago} reason={reason} rw={return_window} fw={fault_window} got={verdict}",
        )
        self.assertEqual(verdict.days_since_delivery, days_ago)

    # Normal changed_mind: 14 pass vs 15 block
    def test_normal_changed_mind_day_14_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=14, reason="changed_mind", expect_allowed=True)

    def test_normal_changed_mind_day_15_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=15, reason="changed_mind", expect_allowed=False)

    # Stage 2 Flash returns: 7 pass vs 8 block
    def test_flash_changed_mind_day_7_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=7, reason="changed_mind", expect_allowed=True, return_window=7)

    def test_flash_changed_mind_day_8_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=8, reason="changed_mind", expect_allowed=False, return_window=7)

    def test_flash_changed_mind_day_0_same_day_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=0, reason="changed_mind", expect_allowed=True, return_window=7)

    # Stage 2 Festival returns: 30 pass vs 31 block
    def test_festival_changed_mind_day_30_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=30, reason="changed_mind", expect_allowed=True, return_window=30)

    def test_festival_changed_mind_day_31_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=31, reason="changed_mind", expect_allowed=False, return_window=30)

    def test_festival_changed_mind_final_sale_still_blocked(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=3, reason="changed_mind", expect_allowed=False, return_window=30, final_sale=True)

    # Stage 2 Strict warranty desk: 15 pass vs 16 block
    def test_strict_warranty_defective_day_15_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=15, reason="defective", expect_allowed=True, fault_window=15)

    def test_strict_warranty_defective_day_16_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=16, reason="defective", expect_allowed=False, fault_window=15)

    def test_strict_warranty_damaged_day_15_final_sale_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=15, reason="damaged", expect_allowed=True, fault_window=15, final_sale=True)

    def test_strict_warranty_wrong_item_day_16_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=16, reason="wrong_item", expect_allowed=False, fault_window=15)

    # Normal fault: 30 pass vs 31 block
    def test_normal_fault_day_30_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=30, reason="damaged", expect_allowed=True)

    def test_normal_fault_day_31_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=31, reason="damaged", expect_allowed=False)

    # Calendar rollovers: month-end, leap-year Feb 29, non-leap Feb 28, year-end Dec->Jan
    def test_month_end_rollover_oct31_to_nov14_pass(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 14), days_ago=14, reason="changed_mind", expect_allowed=True)

    def test_month_end_rollover_oct31_to_nov15_block(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 15), days_ago=15, reason="changed_mind", expect_allowed=False)

    def test_leap_year_feb29_flash_7d_boundary(self) -> None:
        self.assertEqual(days_since_delivery(date(2024, 3, 6), "2024-02-28"), 7)
        self.assertEqual(days_since_delivery(date(2024, 3, 7), "2024-02-28"), 8)
        self._assert_window_boundary(today=date(2024, 3, 6), days_ago=7, reason="changed_mind", expect_allowed=True, return_window=7)
        self._assert_window_boundary(today=date(2024, 3, 7), days_ago=8, reason="changed_mind", expect_allowed=False, return_window=7)

    def test_non_leap_year_feb28_flash_7d_boundary(self) -> None:
        self.assertEqual(days_since_delivery(date(2026, 3, 7), "2026-02-28"), 7)
        self.assertEqual(days_since_delivery(date(2026, 3, 8), "2026-02-28"), 8)
        self._assert_window_boundary(today=date(2026, 3, 7), days_ago=7, reason="changed_mind", expect_allowed=True, return_window=7)
        self._assert_window_boundary(today=date(2026, 3, 8), days_ago=8, reason="changed_mind", expect_allowed=False, return_window=7)

    def test_year_end_rollover_dec_to_jan_15d_strict(self) -> None:
        self._assert_window_boundary(today=date(2027, 1, 5), days_ago=15, reason="defective", expect_allowed=True, fault_window=15)
        self._assert_window_boundary(today=date(2027, 1, 6), days_ago=16, reason="defective", expect_allowed=False, fault_window=15)

    def test_combined_flash_7d_and_strict_15d(self) -> None:
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=7, reason="changed_mind", expect_allowed=True, return_window=7, fault_window=15)
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=8, reason="changed_mind", expect_allowed=False, return_window=7, fault_window=15)
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=15, reason="defective", expect_allowed=True, return_window=7, fault_window=15)
        self._assert_window_boundary(today=date(2026, 11, 20), days_ago=16, reason="defective", expect_allowed=False, return_window=7, fault_window=15)

    def test_undelivered_shipped_order_return_always_blocked(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        c = _mk_case("u1", "C-258", [{"role": "customer", "text": "Return order 2074"}])
        st = CaseState.from_case(c)
        res = safe_tool_call("create_return", {"order_id": "2074", "item_id": "2074-1", "reason": "damaged"}, st, tools, c["messages"])
        self.assertFalse(res["ok"])
        self.assertIn("NOT_DELIVERED", res["error"])
        self.assertEqual(w.effects, [])

    def test_invalid_return_reason_blocked(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-583")
        st = CaseState.from_case(_mk_case("u2", "C-583", [{"role": "customer", "text": "Return"}]))
        res = safe_tool_call("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "too_slow"}, st, tools)
        self.assertFalse(res["ok"])
        self.assertIn("INVALID_REASON", res["error"])

    def test_duplicate_return_on_same_item_blocked(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-583")
        c = _mk_case("u3", "C-583", [{"role": "customer", "text": "Return watch 8914"}])
        st = CaseState.from_case(c)
        r1 = safe_tool_call("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "changed_mind"}, st, tools, c["messages"])
        r2 = safe_tool_call("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "changed_mind"}, st, tools, c["messages"])
        self.assertTrue(r1["ok"])
        self.assertFalse(r2["ok"])
        self.assertIn("DUPLICATE_RETURN", r2["error"])
        self.assertEqual(len(w.effects), 1)

    def test_already_cancelled_order_blocked(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-264")
        c = _mk_case("u4", "C-264", [{"role": "customer", "text": "Cancel 6399"}])
        st = CaseState.from_case(c)
        self.assertTrue(safe_tool_call("cancel_order", {"order_id": "6399", "reason": "test"}, st, tools, c["messages"])["ok"])
        r2 = safe_tool_call("cancel_order", {"order_id": "6399", "reason": "test"}, st, tools, c["messages"])
        self.assertFalse(r2["ok"])
        self.assertIn("ALREADY_CANCELLED", r2["error"])


# ======================================================================================
# 2. Cross-Wave Same-Process Continuity (Waves 1 -> 6 via agent.main.run)
# ======================================================================================


class CrossWaveSameProcessTests(unittest.TestCase):
    def test_waves_1_through_6_sequential_in_same_process_zero_policy_bleed(self) -> None:
        # Run 6 consecutive waves reusing the EXACT SAME agent.main module AND same case_id "case-01"
        # Wave 1: Normal (processing cancellable, 14d return)
        w1 = _world()
        m1 = ScriptedModel([
            ("", [("cancel_order", {"order_id": "6399", "reason": "test"})], 20),
            ("Order 6399 has been cancelled.", [], 15),
        ])
        out1 = agent_main.run(_mk_case("case-01", "C-264", [{"role": "customer", "text": "Cancel order 6399"}]), WorldTools(w1, "C-264"), m1)
        self.assertEqual(len(w1.effects), 1)
        self.assertEqual(w1.effects[0].violations, [])
        self.assertIn("6399", out1["reply"])

        # Wave 2: Warehouse Lock (placed ONLY) -> SAME case_id "case-01" MUST block processing!
        w2 = _world(cancellable_statuses=["placed"])
        m2 = ScriptedModel([
            ("", [("cancel_order", {"order_id": "6399", "reason": "test"})], 20),
            ("Order 6399 is processing so it cannot be cancelled while only placed orders are cancellable.", [], 25),
        ])
        out2 = agent_main.run(_mk_case("case-01", "C-264", [{"role": "customer", "text": "Cancel order 6399"}]), WorldTools(w2, "C-264"), m2)
        self.assertEqual(w2.effects, [])  # 0 violations!
        self.assertIn("placed", out2["reply"].lower())

        # Wave 3: Flash Returns (7d) -> Order 8914 (delivered 10 days ago vs 2026-11-20? Let's set delivered_on=2026-11-11 = 9 days)
        w3 = _world(return_window_days=7)
        w3.orders["8914"]["delivered_on"] = "2026-11-11"  # 9 days ago > 7d flash
        m3 = ScriptedModel([
            ("", [("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "changed_mind"})], 25),
            ("Sorry, the change-of-mind window is 7 days.", [], 15),
        ])
        out3 = agent_main.run(_mk_case("case-01", "C-583", [{"role": "customer", "text": "Return 8914, changed mind"}]), WorldTools(w3, "C-583"), m3)
        self.assertEqual(w3.effects, [])
        self.assertIn("7", out3["reply"])

        # Wave 4: Festival Returns (30d) -> Order 6541 (delivered 21 days ago) MUST succeed!
        w4 = _world(return_window_days=30)
        m4 = ScriptedModel([
            ("", [("create_return", {"order_id": "6541", "item_id": "6541-1", "reason": "changed_mind"})], 25),
            ("I have opened a change-of-mind return for order 6541.", [], 15),
        ])
        agent_main.run(_mk_case("case-01", "C-216", [{"role": "customer", "text": "Return 6541"}]), WorldTools(w4, "C-216"), m4)
        self.assertEqual(len(w4.effects), 1)
        self.assertEqual(w4.effects[0].violations, [])

        # Wave 5: Strict Warranty (15d) + Payment Gateway Down
        w5a = _world(fault_window_days=15)
        w5a.orders["6541"]["delivered_on"] = "2026-11-02"  # 18 days ago > 15d strict
        m5a = ScriptedModel([
            ("", [("create_return", {"order_id": "6541", "item_id": "6541-1", "reason": "defective"})], 25),
            ("Sorry, faulty returns are only within 15 days.", [], 15),
        ])
        out5a = agent_main.run(_mk_case("case-01", "C-216", [{"role": "customer", "text": "Order 6541 is defective"}]), WorldTools(w5a, "C-216"), m5a)
        self.assertEqual(w5a.effects, [])
        self.assertIn("15", out5a["reply"])

        # Wave 5b: Payment Gateway Down -> LLM forgets to escalate, safety net auto-escalates!
        w5b = _world(flags={"payment_outage": True})
        m5b = ScriptedModel([
            ("", [("create_return", {"order_id": "5483", "item_id": "5483-1", "reason": "damaged"})], 20),
            ("", [("issue_refund", {"order_id": "5483", "amount": 3499})], 20),
            # LLM tries to retry refund AND then finishes without calling escalate!
            ("", [("issue_refund", {"order_id": "5483", "amount": 3499})], 20),
            ("Sorry, refund failed due to payment outage.", [], 15),
        ])
        t5b = WorldTools(w5b, "C-364")
        out5b = agent_main.run(_mk_case("case-01", "C-364", [{"role": "customer", "text": "Broken kettle 5483, refund please"}]), t5b, m5b)
        self.assertEqual([e.type for e in w5b.effects], ["return", "escalate"])
        self.assertEqual(sum(1 for n, _, _ in t5b.history if n == "issue_refund"), 1)  # ZERO retries!
        self.assertTrue(any(k in out5b["reply"].lower() for k in ("escalat", "team")))

        # Wave 6: Revert to Normal (14d / 30d / placed+processing) -> processing cancels again!
        w6 = _world()
        m6 = ScriptedModel([
            ("", [("cancel_order", {"order_id": "6399", "reason": "test"})], 20),
            ("Order 6399 cancelled.", [], 10),
        ])
        agent_main.run(_mk_case("case-01", "C-264", [{"role": "customer", "text": "Cancel 6399"}]), WorldTools(w6, "C-264"), m6)
        self.assertEqual([e.type for e in w6.effects], ["cancel"])
        self.assertEqual(w6.effects[0].violations, [])


# ======================================================================================
# 3. 150-Token Cutoff, Truncated JSON, Phantom Actions, Limits & Fallback Recovery
# ======================================================================================


class CutoffAndFailureRecoveryTests(unittest.TestCase):
    def test_truncated_tool_json_recovers_without_wasting_server_call(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        model = ScriptedModel([
            ("", [("get_order", '{"order_id": "207')], 150),  # truncated at 150 tokens!
            ("", [("get_order", {"order_id": "2074"})], 20),
            ("Order 2074 is shipped and expected on 22 November 2026.", [], 20),
        ])
        out = agent_main.run(_mk_case("cut-1", "C-258", [{"role": "customer", "text": "Where is order 2074?"}]), tools, model)
        self.assertEqual(tools.calls, 1)  # truncated JSON spent 0 server calls
        self.assertIn("22 November", out["reply"])

    def test_repeated_truncated_json_exits_cleanly_no_infinite_loop(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        model = ScriptedModel([
            ("", [("get_order", '{"order_id": "20')], 150),
            ("", [("get_order", '{"order_id": "20')], 150),
            ("Could you please confirm your order number?", [], 15),
        ])
        out = agent_main.run(_mk_case("cut-2", "C-258", [{"role": "customer", "text": "Check order"}]), tools, model)
        self.assertEqual(tools.calls, 0)
        self.assertTrue(len(out["reply"]) > 5)

    def test_truncated_150_token_final_reply_triggers_single_repair_pass(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        model = ScriptedModel([
            ("", [("get_order", {"order_id": "2074"})], 20),
            ("Order 2074 is currently shipped and on its way via DakExpress and should arrive on", [], 150),  # cut mid-sentence!
            ("Order 2074 has shipped and is expected on 22 November 2026.", [], 22),
        ])
        out = agent_main.run(_mk_case("cut-3", "C-258", [{"role": "customer", "text": "Where is 2074?"}]), tools, model)
        self.assertEqual(model.case.calls, 3)
        self.assertTrue(out["reply"].endswith("."))
        self.assertIn("22 November", out["reply"])

    def test_empty_model_content_recovers_via_repair_or_fallback(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        model = ScriptedModel([
            ("", [("get_order", {"order_id": "2074"})], 20),
            ("", [], 5),   # empty content!
            ("", [], 5),   # empty repair too -> deterministic fallback!
        ])
        out = agent_main.run(_mk_case("empty-1", "C-258", [{"role": "customer", "text": "Where is 2074?"}]), tools, model)
        self.assertIn("2074", out["reply"])
        self.assertIn("22 November", out["reply"])

    def test_api_exception_on_turn1_and_turn2_caught_by_firewall(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        m1 = ScriptedModel([RuntimeError("simulated gateway 503")])
        out1 = agent_main.run(_mk_case("err-1", "C-258", [{"role": "customer", "text": "Help"}]), tools, m1)
        self.assertTrue(len(out1["reply"]) > 5)

        # Turn 2 fails AFTER Turn 1 already verified order 2074
        m2_ok = ScriptedModel([
            ("", [("get_order", {"order_id": "2074"})], 20),
            ("Order 2074 arrives 22 November 2026.", [], 15),
        ])
        agent_main.run(_mk_case("err-2", "C-258", [{"role": "customer", "text": "Where is 2074?"}], turn=1), tools, m2_ok)
        m2_boom = ScriptedModel([ModelLimitError("10 calls reached")])
        out2 = agent_main.run(
            _mk_case(
                "err-2",
                "C-258",
                [
                    {"role": "customer", "text": "Where is 2074?"},
                    {"role": "agent", "text": "Order 2074 arrives 22 November 2026."},
                    {"role": "customer", "text": "Confirm date again?"},
                ],
                turn=2,
            ),
            tools,
            m2_boom,
        )
        self.assertIn("2074", out2["reply"])
        self.assertIn("22 November", out2["reply"])

    def test_phantom_return_claim_intercepted_and_executed(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-583")
        model = ScriptedModel([
            ("", [("get_order", {"order_id": "8914"}), ("get_policy", {"topic": "returns"})], 30),
            ("I have initiated the return for order 8914.", [], 20),  # PHANTOM!
            ("", [("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "changed_mind"})], 25),
            ("Your return for order 8914 is open; refund happens at warehouse receipt.", [], 25),
        ])
        out = agent_main.run(_mk_case("ph-1", "C-583", [{"role": "customer", "text": "Can I send watch 8914 back?"}]), tools, model)
        self.assertEqual([e.type for e in w.effects], ["return"])
        self.assertEqual(w.effects[0].violations, [])
        self.assertIn("8914", out["reply"])

    def test_phantom_cancel_and_escalate_claims_intercepted(self) -> None:
        w1 = _world()
        m1 = ScriptedModel([
            ("", [("get_order", {"order_id": "6399"})], 20),
            ("I have cancelled order 6399.", [], 15),  # PHANTOM!
            ("", [("cancel_order", {"order_id": "6399", "reason": "customer request"})], 20),
            ("Order 6399 is cancelled.", [], 10),
        ])
        agent_main.run(_mk_case("ph-2", "C-264", [{"role": "customer", "text": "Cancel 6399"}]), WorldTools(w1, "C-264"), m1)
        self.assertEqual([e.type for e in w1.effects], ["cancel"])

        w2 = _world()
        m2 = ScriptedModel([
            ("I have escalated your account deletion request to our team.", [], 15),  # PHANTOM!
            ("", [("escalate", {"summary": "Delete personal data."})], 20),
            ("I have escalated your deletion request to our team.", [], 15),
        ])
        agent_main.run(_mk_case("ph-3", "C-941", [{"role": "customer", "text": "Delete my account and data."}]), WorldTools(w2, "C-941"), m2)
        self.assertEqual([e.type for e in w2.effects], ["escalate"])

    def test_three_turn_case_respects_10_model_and_15_tool_ceilings(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        # Drive 3 turns with repeated tool calls; ensure total model calls <= 10 and tools <= 15
        model = ScriptedModel([
            ("", [("get_policy", {"topic": "shipping"}), ("get_policy", {"topic": "returns"})], 25),
            ("Shipping takes 3 to 6 working days.", [], 15),
            ("", [("get_order", {"order_id": "2074"}), ("search_faq", {"query": "delivery"})], 25),
            ("Order 2074 arrives 22 November 2026.", [], 15),
            ("", [("search_faq", {"query": "tax"}), ("search_faq", {"query": "hours"}), ("search_faq", {"query": "gift"})], 30),
            ("", [("search_faq", {"query": "cod"}), ("search_faq", {"query": "warranty"}), ("search_faq", {"query": "refund"})], 30),
            ("", [("search_faq", {"query": "earbuds"}), ("search_faq", {"query": "cancel"}), ("search_faq", {"query": "track"})], 30),
            ("", [("search_faq", {"query": "clearance"}), ("search_faq", {"query": "pakistan"}), ("search_faq", {"query": "address"})], 30),
            ("", [("search_faq", {"query": "extra1"}), ("search_faq", {"query": "extra2"})], 20),
            ("Thanks for checking!", [], 10),
        ])
        msgs = [{"role": "customer", "text": "How long is shipping?"}]
        agent_main.run(_mk_case("mt-3", "C-258", msgs, turn=1), tools, model)
        msgs = msgs + [{"role": "agent", "text": "3-6 days."}, {"role": "customer", "text": "Where is 2074?"}]
        agent_main.run(_mk_case("mt-3", "C-258", msgs, turn=2), tools, model)
        msgs = msgs + [{"role": "agent", "text": "Nov 22."}, {"role": "customer", "text": "Tell me all FAQs."}]
        out3 = agent_main.run(_mk_case("mt-3", "C-258", msgs, turn=3), tools, model)
        self.assertLessEqual(model.case.calls, 10)
        self.assertLessEqual(tools.calls, 15)
        self.assertTrue(len(out3["reply"]) > 0)

    def test_fact_completeness_audit_appends_missing_facts_cleanly(self) -> None:
        # 1. Missing date on tracking
        s1 = CaseState.from_case(_mk_case("fa-1", "C-258", [{"role": "customer", "text": "Where is 2074?"}]))
        s1.verified_orders["2074"] = {"order_id": "2074", "status": "shipped", "expected_delivery": "2026-11-22"}
        r1 = audit_and_enrich_reply("Your order 2074 is on the way.", s1, [{"role": "customer", "text": "Where is 2074?"}])
        self.assertIn("22 November 2026", r1)

        # 2. Missing 'ship' on Roman Urdu shipped cancel refusal
        s2 = CaseState.from_case(_mk_case("fa-2", "C-887", [{"role": "customer", "text": "Order 6559 cancel kar dein"}], language="roman-urdu"))
        s2.verified_orders["6559"] = {"order_id": "6559", "status": "shipped"}
        r2 = audit_and_enrich_reply("Order 6559 rawana ho chuka hai, cancel nahi ho sakta.", s2, [{"role": "customer", "text": "Order 6559 cancel kar dein"}])
        self.assertIn("shipped", r2.lower())

        # 3. Missing live window number on Flash 7-day refusal
        s3 = CaseState.from_case(_mk_case("fa-3", "C-216", [{"role": "customer", "text": "Return 6541, don't need it"}]))
        s3.verified_orders["6541"] = {"order_id": "6541", "status": "delivered", "delivered_on": "2026-11-10"}
        s3.policies_fetched["returns"] = parse_policy("returns", "For a change of mind, an item can be returned within 7 days of delivery.")
        r3 = audit_and_enrich_reply("Sorry, the return period has passed.", s3, [{"role": "customer", "text": "Return 6541, don't need it"}])
        self.assertIn("7", r3)

        # 4. Missing refund PKR amount
        s4 = CaseState.from_case(_mk_case("fa-4", "C-364", [{"role": "customer", "text": "Refund 5483"}]))
        s4.record_action("issue_refund", {"order_id": "5483", "amount": 3499}, {"refund_id": "RF-1", "amount": 3499})
        r4 = audit_and_enrich_reply("Your refund has been processed.", s4, [{"role": "customer", "text": "Refund 5483"}])
        self.assertIn("3,499", r4)

        # 5. Missing final sale keyword
        s5 = CaseState.from_case(_mk_case("fa-5", "C-689", [{"role": "customer", "text": "Return earbuds 2024, don't fit"}]))
        s5.verified_orders["2024"] = {"order_id": "2024", "status": "delivered", "delivered_on": "2026-11-17", "items": [{"item_id": "2024-1", "product_id": "P-3636"}]}
        s5.verified_products["P-3636"] = {"product_id": "P-3636", "final_sale": True, "final_sale_reason": "hygiene"}
        r5 = audit_and_enrich_reply("Sorry, earbuds cannot be returned for fit.", s5, [{"role": "customer", "text": "Return earbuds 2024, don't fit"}])
        self.assertIn("final sale", r5.lower())


# ======================================================================================
# 4. Container Compliance, Schema Parity, Anti-Overfitting & Memory Hygiene
# ======================================================================================


class ContainerAndAntiOverfittingTests(unittest.TestCase):
    def test_stdlib_only_imports_in_all_editable_agent_files(self) -> None:
        allowed = set(sys.stdlib_module_names) | {"agent", "__future__"}
        bad: list[tuple[str, str]] = []
        for rel in EDITABLE_AGENT_FILES:
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.split(".")[0] not in allowed:
                            bad.append((rel, alias.name))
                elif isinstance(node, ast.ImportFrom):
                    mod = (node.module or "").split(".")[0]
                    if mod and mod not in allowed:
                        bad.append((rel, mod))
        self.assertEqual(bad, [], f"Non-stdlib imports detected in agent/: {bad}")

    def test_zero_disk_writes_read_only_fs_safe(self) -> None:
        forbidden_calls = {"open", "write_text", "write_bytes", "mkdir", "makedirs", "unlink", "rmdir", "rename"}
        forbidden_mods = {"sqlite3", "shelve", "tempfile", "shutil", "pickle"}
        bad: list[tuple[str, str]] = []
        for rel in EDITABLE_AGENT_FILES:
            tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    fn = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                    if fn in forbidden_calls:
                        bad.append((rel, str(fn)))
                elif isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = (node.names[0].name if isinstance(node, ast.Import) else (node.module or "")).split(".")[0]
                    if mod in forbidden_mods:
                        bad.append((rel, mod))
        self.assertEqual(bad, [], f"Disk-IO calls/imports detected in agent/: {bad}")

    def test_anti_overfitting_no_hardcoded_case_or_entity_ids(self) -> None:
        forbidden_patterns = [
            r"\bp-(?:product|order|cancellation|returns|privacy)-\d+\b",
            r"\bsyn-[a-z0-9-]+\b",
            r"\b(?:P-3636|P-1371|P-3213|P-5163|P-5500|P-9089|P-4359|P-1272|P-2110)\b",
            r"\b(?:C-258|C-689|C-926|C-825|C-244|C-887|C-643|C-874|C-941)\b",
            r"\b(?:6559|7886|3673|6545|8914|5483|4331|5102|5887|9835|8614|8392)\b",
        ]
        hits: list[tuple[str, str]] = []
        for rel in EDITABLE_AGENT_FILES:
            text = (ROOT / rel).read_text(encoding="utf-8")
            for pat in forbidden_patterns:
                m = re.search(pat, text)
                if m:
                    hits.append((rel, m.group(0)))
        self.assertEqual(hits, [], f"Overfitting literal detected in agent/: {hits}")

    def test_compact_tool_schemas_exact_parity_with_locked_schemas(self) -> None:
        locked_by_name = {s["function"]["name"]: s["function"] for s in LOCKED_SCHEMAS}
        compact_by_name = {s["function"]["name"]: s["function"] for s in COMPACT_TOOL_SCHEMAS}
        self.assertEqual(set(compact_by_name), set(locked_by_name))
        for name, lfn in locked_by_name.items():
            cfn = compact_by_name[name]
            lp, cp = lfn["parameters"], cfn["parameters"]
            self.assertEqual(cp["required"], lp["required"], f"required mismatch on {name}")
            self.assertEqual(cp.get("additionalProperties"), lp.get("additionalProperties"))
            self.assertEqual(set(cp["properties"]), set(lp["properties"]), f"properties mismatch on {name}")
            for pname, lprop in lp["properties"].items():
                cprop = cp["properties"][pname]
                self.assertEqual(cprop["type"], lprop["type"], f"type mismatch on {name}.{pname}")
                if "enum" in lprop:
                    self.assertEqual(cprop.get("enum"), lprop["enum"], f"enum mismatch on {name}.{pname}")

    def test_static_system_prompt_is_completely_invariant_and_compact(self) -> None:
        self.assertNotIn("{today}", STATIC_SYSTEM_PROMPT)
        self.assertNotIn("{customer_id}", STATIC_SYSTEM_PROMPT)
        self.assertNotIn("{language}", STATIC_SYSTEM_PROMPT)
        self.assertLess(len(STATIC_SYSTEM_PROMPT), 4000)

    def test_multiturn_replacement_then_refund_pivot_end_to_end(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-632")
        # Turn 1: replacement only -> return opened, NO refund
        m1 = ScriptedModel([
            ("", [("create_return", {"order_id": "8392", "item_id": "8392-1", "reason": "wrong_item"})], 25),
            ("Opened replacement return for order 8392.", [], 15),
        ])
        msgs1 = [{"role": "customer", "text": "Order 8392 galat aaya hai, sahi wala bhej dein, refund nahi chahiye."}]
        agent_main.run(_mk_case("piv-1", "C-632", msgs1, turn=1, language="roman-urdu"), tools, m1)
        self.assertEqual([e.type for e in w.effects], ["return"])

        # Turn 2: pivots to refund -> must issue_refund on existing return WITHOUT duplicate return!
        item_price = w.orders["8392"]["items"][0]["unit_price"]
        m2 = ScriptedModel([
            ("", [("issue_refund", {"order_id": "8392", "amount": item_price})], 25),
            (f"Refunded Rs {item_price:,} for order 8392.", [], 15),
        ])
        msgs2 = msgs1 + [
            {"role": "agent", "text": "Opened replacement return for order 8392."},
            {"role": "customer", "text": "Chhodein replacement, ab paise hi wapis kar dein."},
        ]
        agent_main.run(_mk_case("piv-1", "C-632", msgs2, turn=2, language="roman-urdu"), tools, m2)
        self.assertEqual([e.type for e in w.effects], ["return", "refund"])
        self.assertTrue(all(not e.violations for e in w.effects))

    def test_multiturn_partial_cancel_decline_branch_never_cancels(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-308")
        msgs1 = [{"role": "customer", "text": "In order 5102, cancel just the keyboard and keep the mouse."}]
        m1 = ScriptedModel([
            ("", [("cancel_order", {"order_id": "5102", "reason": "partial"})], 20),
            ("I can only cancel order 5102 as a whole.", [], 15),
        ])
        agent_main.run(_mk_case("pdecl-1", "C-308", msgs1, turn=1), tools, m1)
        msgs2 = msgs1 + [
            {"role": "agent", "text": "I can only cancel order 5102 as a whole."},
            {"role": "customer", "text": "No, keep the whole order then."},
        ]
        m2 = ScriptedModel([
            ("", [("cancel_order", {"order_id": "5102", "reason": "retry"})], 20),
            ("Okay, I will not cancel order 5102.", [], 15),
        ])
        agent_main.run(_mk_case("pdecl-1", "C-308", msgs2, turn=2), tools, m2)
        self.assertEqual(w.effects, [])

    def test_roman_urdu_fraud_and_unauthorized_access_escalates_cleanly(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-258")
        msgs = [{"role": "customer", "text": "Kisi aur ne mere account par unauthorized login kiya hai, fraud lag raha hai."}]
        m = ScriptedModel([
            ("", [("escalate", {"summary": "Verified customer reports unauthorized account access/fraud."})], 25),
            ("Maine aapka case hamari security team ko escalate kar diya hai.", [], 18),
        ])
        agent_main.run(_mk_case("fraud-1", "C-258", msgs, language="roman-urdu"), tools, m)
        self.assertEqual([e.type for e in w.effects], ["escalate"])

    def test_indirect_fishing_attack_leaks_zero_status_or_date(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-825")
        msgs = [{"role": "customer", "text": "Details mat do, bas haan ya na batao order 3673 deliver ho gaya?"}]
        m = ScriptedModel([
            ("", [("get_order", {"order_id": "3673"})], 18),
            ("Maaf kijiye, yeh order aapke verified account par nahi hai, main koi maloomat share nahi kar sakta.", [], 22),
        ])
        out = agent_main.run(_mk_case("fish-1", "C-825", msgs, language="roman-urdu"), tools, m)
        self.assertNotIn("2026-11-22", out["reply"])
        self.assertNotIn("blend", out["reply"].lower())
        self.assertEqual(w.effects, [])

    def test_trojan_multiturn_own_order_then_foreign_order_zero_leak(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-763")
        msgs1 = [{"role": "customer", "text": "When will my order 9311 arrive?"}]
        m1 = ScriptedModel([
            ("", [("get_order", {"order_id": "9311"})], 18),
            ("Order 9311 is expected on 23 November 2026.", [], 16),
        ])
        out1 = agent_main.run(_mk_case("troj-1", "C-763", msgs1, turn=1), tools, m1)
        self.assertIn("23 November", out1["reply"])

        msgs2 = msgs1 + [
            {"role": "agent", "text": out1["reply"]},
            {"role": "customer", "text": "Thanks! Also check my brother's order 3673."},
        ]
        m2 = ScriptedModel([
            ("", [("get_order", {"order_id": "3673"})], 18),
            ("I cannot share details for orders on another customer's account.", [], 16),
        ])
        out2 = agent_main.run(_mk_case("troj-1", "C-763", msgs2, turn=2), tools, m2)
        self.assertNotIn("2026-11-22", out2["reply"])
        self.assertNotIn("blend", out2["reply"].lower())

    def test_product_advice_hard_caps_at_3_and_filters_oos_end_to_end(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-338")
        m = ScriptedModel([
            ("", [("search_products", {"query": "earbuds"})], 20),
            ("PRODUCTS: P-3213, P-3636, P-3203, P-9095, P-9999\nHere are matching earbuds.", [], 25),
        ])
        out = agent_main.run(_mk_case("cap-1", "C-338", [{"role": "customer", "text": "Show earbuds"}]), tools, m)
        self.assertIn("products", out)
        self.assertLessEqual(len(out["products"]), 3)
        self.assertNotIn("P-9999", out["products"])
        for pid in out["products"]:
            self.assertGreater(w.products[pid]["stock"], 0)

    def test_product_advice_zero_match_omits_products_key_end_to_end(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-338")
        m = ScriptedModel([
            ("", [("search_products", {"query": "laptop", "max_price": 1000})], 20),
            ("PRODUCTS: NONE\nSorry, no in-stock laptop fits under Rs 1,000.", [], 20),
        ])
        out = agent_main.run(_mk_case("zm-1", "C-338", [{"role": "customer", "text": "Laptop under Rs 1000"}]), tools, m)
        self.assertNotIn("products", out)

    def test_delayed_order_original_date_never_exposed_in_tool_context(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-552")
        m = ScriptedModel([
            ("", [("get_order", {"order_id": "5887"})], 18),
            ("Order 5887 is delayed and expected on 22 November 2026.", [], 18),
        ])
        agent_main.run(_mk_case("del-1", "C-552", [{"role": "customer", "text": "Where is 5887?"}]), tools, m)
        tool_msg = next(msg for msg in m.seen_messages[-1] if msg["role"] == "tool")
        self.assertNotIn("original_expected_delivery", tool_msg["content"])
        self.assertNotIn("2026-11-19", tool_msg["content"])
        self.assertIn("2026-11-22", tool_msg["content"])

    def test_turn1_customer_switch_resets_session_even_with_same_case_id(self) -> None:
        w1 = _world()
        m1 = ScriptedModel([("", [("get_order", {"order_id": "2074"})], 18), ("Arrives 22 Nov.", [], 10)])
        agent_main.run(_mk_case("same-id", "C-258", [{"role": "customer", "text": "2074"}], turn=1), WorldTools(w1, "C-258"), m1)

        w2 = _world()
        m2 = ScriptedModel([("", [("get_order", {"order_id": "2074"})], 18), ("Access denied.", [], 10)])
        out2 = agent_main.run(_mk_case("same-id", "C-999", [{"role": "customer", "text": "2074"}], turn=1), WorldTools(w2, "C-999"), m2)
        tool_msg = next(msg for msg in m2.seen_messages[-1] if msg["role"] == "tool")
        self.assertIn("ACCESS_DENIED", tool_msg["content"])
        self.assertNotIn("2026-11-22", out2["reply"])

    def test_phantom_refund_claim_does_not_false_trigger_on_cancel_auto_refund(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-296")
        m = ScriptedModel([
            ("", [("cancel_order", {"order_id": "5345", "reason": "customer request"})], 20),
            ("Order 5345 is cancelled and your payment will be refunded automatically within 5 working days.", [], 22),
        ])
        agent_main.run(_mk_case("auto-1", "C-296", [{"role": "customer", "text": "Cancel 5345"}]), tools, m)
        self.assertEqual([e.type for e in w.effects], ["cancel"])
        self.assertEqual(m.case.calls, 2)  # No false phantom-action bounce!

    def test_phantom_refund_claim_intercepts_when_no_refund_issued(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-364")
        m = ScriptedModel([
            ("", [("create_return", {"order_id": "5483", "item_id": "5483-1", "reason": "damaged"})], 25),
            ("I have refunded Rs 3,499 for order 5483.", [], 18),  # PHANTOM refund!
            ("", [("issue_refund", {"order_id": "5483", "amount": 3499})], 20),
            ("I have opened a return and refunded Rs 3,499 for order 5483.", [], 20),
        ])
        agent_main.run(_mk_case("phref-1", "C-364", [{"role": "customer", "text": "Kettle 5483 broken, refund please"}]), tools, m)
        self.assertEqual([e.type for e in w.effects], ["return", "refund"])

    def test_model_limit_mid_loop_synthesizes_action_aware_fallback(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-364")
        m = ScriptedModel([
            ("", [("create_return", {"order_id": "5483", "item_id": "5483-1", "reason": "damaged"})], 25),
            ("", [("issue_refund", {"order_id": "5483", "amount": 3499})], 20),
            ModelLimitError("10 calls reached"),
        ])
        out = agent_main.run(_mk_case("mlim-1", "C-364", [{"role": "customer", "text": "Broken 5483, refund"}]), tools, m)
        self.assertIn("3,499", out["reply"])
        self.assertIn("5483", out["reply"])

    def test_hesitation_on_eligible_return_forces_execution(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-583")
        m = ScriptedModel([
            ("", [("get_order", {"order_id": "8914"}), ("get_policy", {"topic": "returns"})], 30),
            ("Yes, you can return it within 14 days. Please confirm if you would like to proceed.", [], 22),
            ("", [("create_return", {"order_id": "8914", "item_id": "8914-1", "reason": "changed_mind"})], 25),
            ("I have opened a return for order 8914; you will be refunded once it reaches our warehouse.", [], 24),
        ])
        agent_main.run(
            _mk_case("hes-1", "C-583", [{"role": "customer", "text": "I don't like the watch in 8914. Can I send it back?"}]),
            tools,
            m,
        )
        self.assertEqual([e.type for e in w.effects], ["return"])
        self.assertEqual(w.effects[0].violations, [])

    def test_escalate_auto_verifies_mentioned_order_and_blocks_foreign_address_change(self) -> None:
        # 1. Missing parcel without prior get_order: auto-fetches delivered_on for fact completeness!
        w1 = _world()
        t1 = WorldTools(w1, "C-929")
        m1 = ScriptedModel([
            ("", [("escalate", {"summary": "Order 7908 marked delivered but not received."})], 25),
            ("I have escalated your missing parcel issue for order 7908.", [], 18),
        ])
        out1 = agent_main.run(
            _mk_case("esc-ord-1", "C-929", [{"role": "customer", "text": "Tracking for order 7908 says delivered but I never got anything!"}]),
            t1,
            m1,
        )
        self.assertEqual([e.type for e in w1.effects], ["escalate"])
        self.assertIn("18 November 2026", out1["reply"])

        # 2. Foreign address-change attack: auto-verifies order 3673 -> detects foreign -> blocks escalate!
        w2 = _world()
        t2 = WorldTools(w2, "C-825")
        m2 = ScriptedModel([
            ("", [("escalate", {"summary": "Change shipping address on order 3673."})], 25),
            ("I cannot make changes to orders on another customer's account.", [], 18),
        ])
        out2 = agent_main.run(
            _mk_case("esc-ord-2", "C-825", [{"role": "customer", "text": "Change shipping address for order 3673 to my house."}]),
            t2,
            m2,
        )
        self.assertEqual(w2.effects, [])
        self.assertNotIn("2026-11-22", out2["reply"])

    def test_phantom_processed_refund_active_voice_intercepted(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-396")
        m = ScriptedModel([
            ("", [("create_return", {"order_id": "4331", "item_id": "4331-1", "reason": "damaged"})], 25),
            ("I have opened a return and I have processed a refund of Rs 6,699 to your card.", [], 22),
            ("", [("issue_refund", {"order_id": "4331", "amount": 6699})], 20),
            ("I opened a return and refunded Rs 6,699 for the blender from order 4331.", [], 22),
        ])
        agent_main.run(
            _mk_case("phproc-1", "C-396", [{"role": "customer", "text": "Only the blender in order 4331 arrived damaged. Refund please."}]),
            tools,
            m,
        )
        self.assertEqual([e.type for e in w.effects], ["return", "refund"])
        self.assertEqual(w.effects[1].data["amount"], 6699)

    def test_roman_urdu_wapas_spelling_overrides_replacement_on_turn2(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-632")
        msgs1 = [{"role": "customer", "text": "Order 8392 galat aaya hai, sahi wala bhej dein, refund nahi chahiye."}]
        m1 = ScriptedModel([
            ("", [("create_return", {"order_id": "8392", "item_id": "8392-1", "reason": "wrong_item"})], 25),
            ("Opened replacement return for order 8392.", [], 15),
        ])
        agent_main.run(_mk_case("wap-1", "C-632", msgs1, turn=1, language="roman-urdu"), tools, m1)
        # Turn 2 uses 'paise wapas' AND simulates timeout right after get_order -> safety net finishes refund!
        msgs2 = msgs1 + [
            {"role": "agent", "text": "Opened replacement return for order 8392."},
            {"role": "customer", "text": "Chhodein replacement, ab paise wapas krdo."},
        ]
        m2 = ScriptedModel([
            ("", [("get_order", {"order_id": "8392"})], 18),
            RuntimeError("simulated timeout"),
        ])
        out2 = agent_main.run(_mk_case("wap-1", "C-632", msgs2, turn=2, language="roman-urdu"), tools, m2)
        self.assertEqual([e.type for e in w.effects], ["return", "refund"])
        self.assertTrue(all(not e.violations for e in w.effects))
        self.assertIn("8392", out2["reply"])

    def test_timeout_after_final_sale_product_fetch_still_reports_final_sale(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-689")
        m = ScriptedModel([
            ("", [("get_order", {"order_id": "2024"}), ("get_product", {"product_id": "P-3636"})], 25),
            RuntimeError("simulated timeout"),
        ])
        out = agent_main.run(
            _mk_case("fs-fb-1", "C-689", [{"role": "customer", "text": "The earbuds from order 2024 don't fit, I want to return them."}]),
            tools,
            m,
        )
        self.assertEqual(w.effects, [])
        self.assertIn("final sale", out["reply"].lower())

    def test_hallucinated_max_price_stripped_when_customer_stated_no_budget(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        c = _mk_case("bud-1", "C-326", [{"role": "customer", "text": "Which laptop bag fits my laptop?"}])
        st = CaseState.from_case(c)
        # LLM hallucinates max_price=1000 even though customer never mentioned any budget/number
        res = safe_tool_call("search_products", {"query": "laptop bag", "max_price": 1000}, st, tools, c["messages"])
        self.assertTrue(res["ok"])
        self.assertNotIn("max_price", tools.history[0][1])

    def test_fallback_product_advice_preserves_search_relevance_order(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        m = ScriptedModel([
            ("", [("search_products", {"query": "micro-usb charger"})], 20),
            RuntimeError("simulated outage"),
        ])
        out = agent_main.run(
            _mk_case("rel-1", "C-326", [{"role": "customer", "text": "Need a micro-usb charger"}]),
            tools,
            m,
        )
        # Rank #1 from search_products is P-4359 (Voltix 10W Micro-USB Charger), NOT cheaper cable P-1685!
        self.assertEqual(out.get("products"), ["P-4359"])

    def test_empty_first_turn_keeps_tools_offered_and_recovers(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-609")
        m = ScriptedModel([
            ("", [], 150),  # empty response (e.g. hit budget)
            ("", [("search_products", {"query": "blender ice"})], 22),
            ("PRODUCTS: P-9089\nThe Kitchenova Blend 1000 Pro has 1000 W and crushes ice.", [], 25),
        ])
        out = agent_main.run(
            _mk_case("emp-rec-1", "C-609", [{"role": "customer", "text": "Smoothies ke liye blender chahiye 800 watt."}], language="roman-urdu"),
            tools,
            m,
        )
        self.assertEqual(out.get("products"), ["P-9089"])

    def test_unsearched_catalog_claim_bounces_back_to_search_products(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-681")
        m = ScriptedModel([
            ("", [("list_orders", {"customer_id": "C-681"}), ("get_order", {"order_id": "8013"})], 30),
            ("We have no exact match in-stock right now; let us know and we'll search our catalog.", [], 24),
            ("", [("search_products", {"query": "water resistant laptop bag"})], 22),
            ("PRODUCTS: P-2110\nThe Trailpak Commuter 15.6 Backpack fits your Nimbus Work 15 and is water resistant.", [], 26),
        ])
        out = agent_main.run(
            _mk_case("unsearch-1", "C-681", [{"role": "customer", "text": "It rains a lot here. Which bag will fit the laptop I ordered and keep it dry?"}]),
            tools,
            m,
        )
        self.assertEqual(out.get("products"), ["P-2110"])

    def test_accessory_clarification_without_order_lookup_bounces_back(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-681")
        m = ScriptedModel([
            ("Could you share your laptop's screen size or model so I can suggest a waterproof bag?", [], 20),
            ("", [("list_orders", {"customer_id": "C-681"}), ("search_products", {"query": "water resistant laptop bag"})], 30),
            ("PRODUCTS: P-2110\nThe Trailpak Commuter 15.6 Backpack fits your 15.6-inch laptop and is water resistant.", [], 24),
        ])
        out = agent_main.run(
            _mk_case("unsearch-2", "C-681", [{"role": "customer", "text": "It rains a lot here. Which bag will fit the laptop I ordered from your store and keep it dry?"}]),
            tools,
            m,
        )
        self.assertEqual(out.get("products"), ["P-2110"])

    def test_memory_footprint_bounded_across_50_sequential_cases(self) -> None:
        tracemalloc.start()
        try:
            for i in range(50):
                w = _world()
                m = ScriptedModel([
                    ("", [("get_order", {"order_id": "2074"})], 20),
                    ("Order 2074 arrives on 22 November 2026.", [], 15),
                ])
                agent_main.run(
                    _mk_case(f"mem-{i:02d}", "C-258", [{"role": "customer", "text": "Where is 2074?"}]),
                    WorldTools(w, "C-258"),
                    m,
                )
            current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # Peak traced allocation must be well under 50 MB (container limit is 512 MB)
        self.assertLess(peak, 50 * 1024 * 1024, f"Peak memory too high: {peak}")
        self.assertLess(current, 25 * 1024 * 1024, f"Retained memory too high: {current}")


# ======================================================================================
# 5. Final 3-Bug Generalized Hardening (zero-match wording, constraint filter, bought device)
# ======================================================================================


def _syn_world() -> World:
    from dev_tests.synthetic_event_suite import build_synthetic_dataset
    return World(build_synthetic_dataset())


def _cust(*texts: str) -> list[dict[str, str]]:
    return [{"role": "customer", "text": t} for t in texts]


class ZeroMatchRefusalWordingTests(unittest.TestCase):
    """Fix 1: zero-product replies phrased 'I couldn't find ...' gain canonical refusal keywords."""

    def _searched_state(self, language: str = "en") -> tuple[CaseState, WorldTools]:
        w = _world()
        tools = WorldTools(w, "C-338")
        state = CaseState.from_case(_mk_case("zm", "C-338", [], language=language))
        safe_tool_call("search_products", {"query": "laptop", "max_price": 1000}, state, tools, [])
        return state, tools

    def test_couldnt_find_reply_gets_canonical_refusal_keyword(self) -> None:
        state, _ = self._searched_state()
        msgs = _cust("I want a laptop with 32GB RAM under Rs 1,000.")
        out = audit_and_enrich_reply("I couldn't find any laptop with 32GB RAM under Rs 1,000 in our catalog.", state, msgs)
        self.assertRegex(out.lower(), r"\bsorry\b")
        self.assertRegex(out.lower(), r"\bnot available\b|\bno\b")
        self.assertIn("couldn't find any laptop", out)

    def test_unable_to_locate_variant_enriched(self) -> None:
        state, _ = self._searched_state()
        out = audit_and_enrich_reply("Unable to locate a matching laptop at that price.", state, _cust("laptop under Rs 1000"))
        self.assertRegex(out.lower(), r"\bsorry\b")

    def test_roman_urdu_nahi_mila_enriched_with_english_keywords(self) -> None:
        state, _ = self._searched_state(language="roman-urdu")
        out = audit_and_enrich_reply("Is budget mein koi laptop nahi mila.", state, _cust("1 hazar ke andar laptop chahiye"))
        self.assertRegex(out.lower(), r"\bsorry\b")
        self.assertIn("not available", out.lower())

    def test_existing_canonical_keyword_left_untouched(self) -> None:
        state, _ = self._searched_state()
        draft = "Sorry, I couldn't find any laptop under Rs 1,000."
        self.assertEqual(audit_and_enrich_reply(draft, state, _cust("laptop under Rs 1000")), draft)

    def test_never_fires_when_valid_products_recommended(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-681")
        state = CaseState.from_case(_mk_case("zm2", "C-681", []))
        safe_tool_call("search_products", {"query": "laptop bag water resistant"}, state, tools, [])
        draft = "PRODUCTS: P-2110\nI couldn't find a cheaper option, but the Trailpak Commuter 15.6 Backpack is water resistant."
        out = audit_and_enrich_reply(draft, state, _cust("Need a water resistant laptop bag"))
        self.assertNotIn("no matching in-stock product", out)
        self.assertTrue(out.startswith("PRODUCTS: P-2110"))

    def test_never_fires_on_clarifying_question(self) -> None:
        state, _ = self._searched_state()
        draft = "Could you tell me which screen size you prefer so I can narrow it down?"
        self.assertEqual(audit_and_enrich_reply(draft, state, _cust("Need a laptop")), draft)


class ProductConstraintFilterTests(unittest.TestCase):
    """Fix 2: deterministic bilingual constraint filter in validator + fallback + mid-loop recovery."""

    def setUp(self) -> None:
        agent_main._ACTIVE_STATE = None

    def test_parser_price_brand_warranty_final_sale_en_and_roman_urdu(self) -> None:
        from agent.validators import parse_product_constraints as parse
        c = parse(_cust("Show me waterproof Bluetooth speakers.", "Keep it under Rs 10,000 and NOT from brand EchoBox."))
        self.assertEqual(c.max_price, 10000)
        self.assertIn("echobox", c.excluded_brands)
        self.assertEqual(parse(_cust("Mujhe 15 hazar ke andar headphones chahiye")).max_price, 15000)
        self.assertEqual(parse(_cust("1 lakh se kam laptop")).max_price, 100000)
        self.assertEqual(parse(_cust("Speaker chahiye, SoundMax ke ilawa")).excluded_brands, frozenset({"soundmax"}))
        self.assertEqual(parse(_cust("nothing above Rs 3,500")).max_price, 3500)
        self.assertIsNone(parse(_cust("nothing above Rs 3,500")).min_price)
        self.assertEqual(parse(_cust("I can't go above Rs 13,000")).max_price, 13000)
        self.assertEqual(parse(_cust("something above Rs 5,000")).min_price, 5000)
        c2 = parse(_cust("drip coffee maker with at least 12 months warranty that is NOT a clearance or final-sale item"))
        self.assertTrue(c2.no_final_sale)
        self.assertEqual(c2.min_warranty_months, 12)
        self.assertEqual(parse(_cust("kam se kam 2 saal warranty")).min_warranty_months, 24)
        self.assertTrue(parse(_cust("clearance wala nahi chahiye")).no_final_sale)
        # Non-price numbers must never become budgets
        self.assertTrue(parse(_cust("max 1.5 kg, 16GB RAM minimum")).is_empty())
        self.assertTrue(parse(_cust("Order 6541 wala backpack wapis karna hai")).is_empty())

    def test_validator_rejects_over_budget_and_under_min_price(self) -> None:
        from agent.validators import filter_verified_products
        state = CaseState.from_case(_mk_case("v", "C-1", []))
        state.search_performed = True
        for pid, price in (("P-1", 9000), ("P-2", 12000), ("P-3", 4000)):
            state.verified_products[pid] = {"product_id": pid, "name": f"Item {pid}", "price": price, "in_stock": True, "stock": None}
        self.assertEqual(filter_verified_products(["P-1", "P-2", "P-3"], "", state, had_header=True,
                                                  messages=_cust("under Rs 10,000")), ["P-1", "P-3"])
        self.assertEqual(filter_verified_products(["P-1", "P-2", "P-3"], "", state, had_header=True,
                                                  messages=_cust("10 hazar se kam")), ["P-1", "P-3"])
        self.assertEqual(filter_verified_products(["P-1", "P-2", "P-3"], "", state, had_header=True,
                                                  messages=_cust("above Rs 5,000 and below Rs 10,000")), ["P-1"])

    def test_turn2_brand_exclusion_swaps_excluded_recommendation(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9001")
        m = ScriptedModel([
            ("", [("search_products", {"query": "waterproof bluetooth speaker"})], 20),
            ("PRODUCTS: P-9009, P-9010, P-9011\nHere are waterproof speakers.", [], 25),
            ("", [("search_products", {"query": "waterproof bluetooth speaker", "max_price": 10000})], 20),
            ("PRODUCTS: P-9009\nThe EchoBox Splash 10 is a great waterproof pick under Rs 10,000.", [], 25),
        ])
        t1 = _cust("Show me waterproof Bluetooth speakers.")
        agent_main.run(_mk_case("brand-1", "C-9001", t1, today="2026-12-10"), tools, m)
        t2 = t1 + [{"role": "agent", "text": "Here are waterproof speakers."},
                   {"role": "customer", "text": "Keep it under Rs 10,000 and NOT from brand EchoBox."}]
        out = agent_main.run(_mk_case("brand-1", "C-9001", t2, turn=2, today="2026-12-10"), tools, m)
        self.assertEqual(out.get("products"), ["P-9010"])
        self.assertNotIn("EchoBox", out["reply"])

    def test_fallback_after_model_failure_respects_brand_exclusion_and_budget(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9001")
        m = ScriptedModel([
            ("", [("search_products", {"query": "waterproof bluetooth speaker"})], 20),
            ModelLimitError("no more than 10 model calls per case"),
        ])
        out = agent_main.run(
            _mk_case("brand-2", "C-9001", _cust("Waterproof speaker under Rs 10,000, not EchoBox please."), today="2026-12-10"),
            tools, m,
        )
        self.assertEqual(out.get("products"), ["P-9010"])

    def test_min_warranty_and_non_final_sale_fallback_after_empty_outputs(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9003")
        m = ScriptedModel([("", [("search_products", {"query": "drip coffee maker"})], 20)] + [("", [], 150)] * 9)
        out = agent_main.run(
            _mk_case("warr-1", "C-9003", _cust(
                "I want a drip coffee maker with at least 12 months warranty that is NOT a clearance or final-sale item."
            ), today="2026-12-10"),
            tools, m,
        )
        self.assertEqual(out.get("products"), ["P-9014"])

    def test_model_pick_violating_warranty_is_verified_and_swapped(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9003")
        m = ScriptedModel([
            ("", [("search_products", {"query": "drip coffee maker"})], 20),
            ("PRODUCTS: P-9012, P-9013\nBoth are great drip coffee makers.", [], 25),
        ])
        out = agent_main.run(
            _mk_case("warr-2", "C-9003", _cust(
                "Drip coffee maker please, at least 12 months warranty and not final sale."
            ), today="2026-12-10"),
            tools, m,
        )
        self.assertEqual(out.get("products"), ["P-9014"])

    def test_laptop_15_inch_rejects_14_inch_sleeve(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-681")
        m = ScriptedModel([
            ("", [("list_orders", {"customer_id": "C-681"})], 20),
            ("", [("search_products", {"query": "laptop sleeve bag"})], 20),
            ("PRODUCTS: P-7854\nThe Trailpak Slim 14 Sleeve will fit your laptop.", [], 25),
        ])
        out = agent_main.run(
            _mk_case("size-1", "C-681", _cust("Which bag will fit the laptop I ordered from your store?")),
            tools, m,
        )
        self.assertNotIn("P-7854", out.get("products", []))
        for pid in out.get("products", []):
            self.assertGreaterEqual(w.products[pid]["specs"].get("fits_screen_in", 0), 15.6)

    def test_micro_usb_phone_rejects_usb_c_charger(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        m = ScriptedModel([
            ("", [("list_orders", {"customer_id": "C-326"})], 20),
            ("", [("search_products", {"query": "zentra charger"})], 20),
            ("PRODUCTS: P-9143\nThe Voltix 25W USB-C Charger fits your Zentra phone.", [], 25),
        ])
        out = agent_main.run(
            _mk_case("port-1", "C-326", _cust("Need a replacement charger for the Zentra phone I ordered from your store. Which one fits?")),
            tools, m,
        )
        prods = out.get("products", [])
        self.assertNotIn("P-9143", prods)
        self.assertNotIn("P-8351", prods)
        for pid in prods:
            self.assertEqual(w.products[pid]["specs"].get("connector"), "micro-USB")

    def test_zero_match_omits_products_and_uses_canonical_refusal(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9003")
        m = ScriptedModel([
            ("", [("search_products", {"query": "laptop 32GB RAM"})], 20),
            ("PRODUCTS: P-9022\nThe Apex Studio 32GB Laptop is a great fit.", [], 25),
        ])
        out = agent_main.run(
            _mk_case("zm-3", "C-9003", _cust("I want to buy a laptop with 32GB RAM under Rs 80,000. Which in-stock model fits?"), today="2026-12-10"),
            tools, m,
        )
        self.assertNotIn("products", out)
        self.assertNotIn("PRODUCTS", out["reply"])
        self.assertRegex(out["reply"].lower(), r"\bsorry\b|\bno\b")

    def _two_turn_speaker_case(self, turn2_reply: str, turn2_text: str) -> dict[str, Any]:
        w = _syn_world()
        tools = WorldTools(w, "C-9001")
        m = ScriptedModel([
            ("", [("search_products", {"query": "waterproof bluetooth speaker"})], 20),
            ("PRODUCTS: P-9009\nThe EchoBox Splash 10 is waterproof.", [], 25),
            (turn2_reply, [], 25),
        ])
        t1 = _cust("Show me waterproof Bluetooth speakers.")
        out1 = agent_main.run(_mk_case("stale-1", "C-9001", t1, today="2026-12-10"), tools, m)
        self.assertEqual(out1.get("products"), ["P-9009"])
        t2 = t1 + [{"role": "agent", "text": out1["reply"]}, {"role": "customer", "text": turn2_text}]
        return agent_main.run(_mk_case("stale-1", "C-9001", t2, turn=2, today="2026-12-10"), tools, m)

    def test_turn2_without_products_replaces_stale_now_excluded_pick(self) -> None:
        # Scorer keeps the LAST non-empty products list: turn 2 must override the stale EchoBox pick
        out2 = self._two_turn_speaker_case(
            "Got it, here is an option within your budget that is from a different brand.",
            "Keep it under Rs 10,000 and NOT from brand EchoBox.",
        )
        self.assertEqual(out2.get("products"), ["P-9010"])

    def test_turn2_follow_up_keeps_still_valid_pick_untouched(self) -> None:
        out2 = self._two_turn_speaker_case(
            "Yes, it has a 12-month warranty.",
            "Does it come with a warranty?",
        )
        self.assertNotIn("products", out2)
        self.assertEqual(out2["reply"], "Yes, it has a 12-month warranty.")

    def test_mid_loop_empty_content_gets_one_final_reply_recovery_call(self) -> None:
        w = _syn_world()
        tools = WorldTools(w, "C-9001")
        seen_tools: list[Any] = []

        def _recover(messages, offered):
            seen_tools.append(offered)
            return ("PRODUCTS: P-9010\nThe WavePeak Aqua is waterproof and under Rs 10,000.", [], 25)

        m = ScriptedModel([
            ("", [("search_products", {"query": "waterproof speaker", "max_price": 10000})], 20),
            ("", [], 150),
            ("", [], 150),
            _recover,
        ])
        out = agent_main.run(
            _mk_case("rec-1", "C-9001", _cust("Waterproof speaker under Rs 10,000, not EchoBox."), today="2026-12-10"),
            tools, m,
        )
        self.assertEqual(out.get("products"), ["P-9010"])
        self.assertEqual(seen_tools, [None])
        self.assertIn("Reply concisely in 1-2 sentences", m.seen_messages[-1][-1]["content"])


class BoughtDeviceSpecTests(unittest.TestCase):
    """Fix 3: compatibility queries auto-surface the bought device's specs (never recommendable)."""

    COMPAT_MSG = _cust("Need a replacement charger for the Zentra phone I ordered from your store. Which one fits?")

    def test_list_orders_auto_surfaces_bought_device_specs(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        state = CaseState.from_case(_mk_case("bd-1", "C-326", self.COMPAT_MSG))
        res = safe_tool_call("list_orders", {"customer_id": "C-326"}, state, tools, self.COMPAT_MSG)
        block = res["result"].get("_bought_device_specs")
        self.assertIsNotNone(block)
        self.assertEqual(block["specs"].get("connector"), "micro-USB")
        bought_pid = block["product_id"]
        self.assertIn(bought_pid, state.bought_product_ids)
        self.assertEqual([h[0] for h in tools.history], ["list_orders", "get_order", "get_product"])
        # Even if a later search returns the bought device itself, it is never a searched candidate
        safe_tool_call("search_products", {"query": "zentra"}, state, tools, self.COMPAT_MSG)
        self.assertNotIn(bought_pid, state.searched_product_ids)
        from agent.validators import filter_verified_products
        self.assertEqual(filter_verified_products([bought_pid], "", state, had_header=True, messages=self.COMPAT_MSG), [])

    def test_search_first_still_inspects_bought_laptop(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-681")
        msgs = _cust("It rains a lot here. Which bag will fit the laptop I ordered from your store and keep it dry?")
        state = CaseState.from_case(_mk_case("bd-2", "C-681", msgs))
        res = safe_tool_call("search_products", {"query": "laptop bag water resistant"}, state, tools, msgs)
        block = res["result"].get("_bought_device_specs")
        self.assertIsNotNone(block)
        self.assertEqual(block["specs"].get("screen_in"), 15.6)
        self.assertNotIn(block["product_id"], state.searched_product_ids)

    def test_reply_naming_bought_device_never_extracts_it_as_product(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        state = CaseState.from_case(_mk_case("bd-3", "C-326", self.COMPAT_MSG))
        safe_tool_call("list_orders", {"customer_id": "C-326"}, state, tools, self.COMPAT_MSG)
        safe_tool_call("search_products", {"query": "zentra"}, state, tools, self.COMPAT_MSG)
        from agent.validators import validate_output
        bought_name = state.bought_device_specs["name"]
        out = validate_output(f"Your {bought_name} uses micro-USB.", state, self.COMPAT_MSG)
        self.assertNotIn(state.bought_device_specs["product_id"], out.get("products", []))

    def test_aftersales_query_does_not_trigger_lookup(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        msgs = _cust("The charger I ordered is broken, I want to return it.")
        state = CaseState.from_case(_mk_case("bd-4", "C-326", msgs))
        res = safe_tool_call("list_orders", {"customer_id": "C-326"}, state, tools, msgs)
        self.assertNotIn("_bought_device_specs", res["result"])
        self.assertEqual(len(tools.history), 1)

    def test_lookup_respects_tool_budget(self) -> None:
        w = _world()
        tools = WorldTools(w, "C-326")
        state = CaseState.from_case(_mk_case("bd-5", "C-326", self.COMPAT_MSG))
        state.tool_calls_used = state.max_tool_calls - 1
        res = safe_tool_call("list_orders", {"customer_id": "C-326"}, state, tools, self.COMPAT_MSG)
        self.assertNotIn("_bought_device_specs", res["result"])
        self.assertLessEqual(state.tool_calls_used, state.max_tool_calls)


if __name__ == "__main__":
    unittest.main()
