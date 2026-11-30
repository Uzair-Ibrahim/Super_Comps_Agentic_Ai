"""Robustness checks (not judged): the agent must always answer in time, never crash, and keep
scoring when the model misbehaves (garbage, truncated JSON, hangs, errors)."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "practice_game"))
os.environ["AGENT_TURN_SECONDS"] = "20"

from dev.harness import LocalTools  # noqa: E402
from storegame.runs import CaseSet  # noqa: E402
from storegame.scorer import score_case  # noqa: E402
from storegame.world import World  # noqa: E402

from agent.core import parse_json  # noqa: E402
from agent.main import run  # noqa: E402


class FakeModel:
    def __init__(self, mode):
        self.mode = mode

    def chat(self, messages, tools=None, max_tokens=150, **kw):
        if self.mode == "hang":
            time.sleep(60)
        if self.mode == "error":
            raise RuntimeError("502 bad gateway")
        if self.mode == "garbage":
            return SimpleNamespace(content="Sure! Here is what the customer wants: they want help.", tool_calls=None)
        if self.mode == "truncated":
            return SimpleNamespace(content='{"intents":["return","refund"],"orders":["5483"],"item":"ket', tool_calls=None)
        if self.mode == "empty":
            return SimpleNamespace(content=None, tool_calls=None)
        raise AssertionError(self.mode)


def play(mode: str, ids: list[str]) -> None:
    cs = CaseSet.load(HERE / "practice_game" / "content" / "practice")
    by_id = {c["id"]: c for c in cs.cases}
    total, got, worst = 0, 0.0, 0.0
    for cid in ids:
        case = by_id[cid]
        world = World(cs.dataset)
        tools = LocalTools(world, case["customer_id"], [])
        turns = []
        for i, msg in enumerate(case["messages"]):
            turns.append({"role": "customer", "text": msg})
            started = time.monotonic()
            out = run({"case_id": f"{mode}-{cid}", "turn": i + 1, "customer_id": case["customer_id"],
                       "language": case["language"], "today": cs.dataset.store["today"],
                       "messages": [{"role": t["role"], "text": t["text"]} for t in turns]}, tools, FakeModel(mode))
            worst = max(worst, time.monotonic() - started)
            assert isinstance(out.get("reply"), str) and out["reply"].strip(), out
            turns.append({"role": "agent", "text": out["reply"], "products": out.get("products", [])})
        res = score_case(case, world, turns)
        total += res.points
        got += res.earned - res.penalty
        assert not res.violations, (cid, res.violations)
    print(f"{mode:9s} {got:5.1f}/{total} pts, slowest turn {worst:4.1f}s (limit 20s here)")


class StrictSignature:
    """A model.chat that takes no extra keyword arguments and returns a plain dict."""
    calls = 0

    def chat(self, messages, tools=None, max_tokens=150):
        StrictSignature.calls += 1
        return {"content": 'Sure: {"intents":"tracking","orders":4471} done'}


def signature_checks() -> None:
    from agent import core
    from agent.core import Ctx
    saved = dict(core._FLAGS)
    ctx = Ctx({"case_id": "sig-1", "turn": 1, "customer_id": "C-1", "today": "2026-11-20",
               "messages": [{"role": "customer", "text": "where is order 4471"}]}, None, StrictSignature())
    out = ctx.ask_json("sys", "user")
    assert out == {"intents": "tracking", "orders": 4471}, out
    assert ctx.mem["llm"] == 1 and StrictSignature.calls == 1, (ctx.mem["llm"], StrictSignature.calls)
    from agent.nlu import keyword_parse, merge
    m = merge(out, keyword_parse("where is order 4471", "where is order 4471"), "where is order 4471",
              "where is order 4471")
    assert m["intents"] == ["track"] and m["orders"] == ["4471"], m
    core._FLAGS.update(saved)
    print("signature OK (no-kwargs chat, dict reply, string intents, numeric order id)")


if __name__ == "__main__":
    assert parse_json('{"intents":["track"],"orders":["12') == {"intents": ["track"]}
    assert parse_json('```json\n{"ids":["P-1"]}\n```') == {"ids": ["P-1"]}
    assert parse_json('{"intents":["cancel"],"orders":["5102"],"confirm":tr') == {"intents": ["cancel"], "orders": ["5102"]}
    assert parse_json('{"ids":["P-1"]} because it fits {best}') == {"ids": ["P-1"]}
    signature_checks()
    sample = ["p-returns-01", "p-cancellation-06", "p-order-02", "p-privacy-05", "p-product-02"]
    for mode in ("garbage", "truncated", "empty", "error", "hang"):
        play(mode, sample if mode != "hang" else sample[:2])
    print("robustness OK")
