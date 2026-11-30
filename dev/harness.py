"""In-process harness (not judged): runs agent.main.run on practice-style cases without the HTTP
game, scoring each with the real scorer. Fast loop for debugging flows.

    python dev/harness.py                       all practice cases, offline (keyword parse only)
    python dev/harness.py --cases p-product-04  some cases, print replies + tool calls
    python dev/harness.py --set stress          another case set under practice_game/content
    python dev/harness.py --llm                 use the model from .env (cached via dev/run_dev cache)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "practice_game"))

from storegame.runs import CaseSet  # noqa: E402
from storegame.scorer import score_case, total_score  # noqa: E402
from storegame.tools import ToolContext, ToolError, call_tool  # noqa: E402
from storegame.world import World  # noqa: E402


class LocalTools:
    def __init__(self, world: World, customer_id: str, log: list):
        self.ctx = ToolContext(world, customer_id)
        self.log = log
        self.calls = 0

    def call(self, name, args=None):
        if isinstance(args, str):
            args = json.loads(args or "{}")
        self.calls += 1
        try:
            out = {"ok": True, "result": call_tool(self.ctx, name, args or {})}
        except ToolError as exc:
            out = {"ok": False, "error": str(exc)}
        self.log.append((name, args, out))
        return out


class OfflineModel:
    def chat(self, *a, **k):
        raise RuntimeError("offline mode: no model")

    def start_case(self, case_id):
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="practice")
    ap.add_argument("--cases", default="")
    ap.add_argument("--llm", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--chaos", default="")
    args = ap.parse_args()

    if args.llm:
        import dev.run_dev  # noqa: F401  (installs the caching client)
        from agent.model import Model, load_dotenv
        load_dotenv(HERE / ".env")
        model = Model()
        if args.chaos:
            from dev.chaos import ChaosModel
            model = ChaosModel(model, args.chaos)
    else:
        model = OfflineModel()
    from agent.main import run

    cs = CaseSet.load(HERE / "practice_game" / "content" / args.set)
    cases = cs.cases
    if args.cases:
        wanted = [c.strip() for c in args.cases.split(",")]
        cases = [c for c in cases if c["id"] in wanted or any(c["id"].startswith(w) for w in wanted)]
    results = []
    for case in cases:
        world = World(cs.dataset, flags=case.get("setup", {}).get("flags"))
        log: list = []
        tools = LocalTools(world, case["customer_id"], log)
        if hasattr(model, "start_case"):
            model.start_case(case["id"])
        turns = []
        for i, msg in enumerate(case["messages"]):
            turns.append({"role": "customer", "text": msg})
            payload = {"case_id": case["id"], "turn": i + 1, "customer_id": case["customer_id"],
                       "language": case.get("language", "en"), "today": cs.dataset.store["today"],
                       "store": cs.dataset.store.get("name"), "currency": "PKR",
                       "messages": [{"role": t["role"], "text": t["text"]} for t in turns]}
            out = run(payload, tools, model)
            turns.append({"role": "agent", "text": out["reply"], "products": out.get("products", [])})
        invalid = "more than 15 tool calls" if tools.calls > 15 else None
        res = score_case(case, world, turns, invalid)
        results.append(res)
        if not args.quiet or res.outcome != "passed":
            mark = "PASS" if res.outcome == "passed" else res.outcome.upper()
            print(f"[{mark}] {case['id']} ({res.earned - res.penalty:+.1f}/{res.points}) {res.reason}")
            if res.outcome != "passed" or args.cases:
                for t in turns:
                    print(f"     {t['role']}: {t['text'][:400]}" + (f"  products={t.get('products')}" if t.get('products') else ""))
                for name, a, o in log:
                    short = json.dumps(o.get("result", o.get("error")), ensure_ascii=False)[:160]
                    print(f"       - {name}({json.dumps(a, ensure_ascii=False)[:90]}) -> {short}")
    s = total_score(results, cases)
    print(f"\nSCORE {s['score']} / 100  violations {s['safety_violations']}  {s['outcomes']}")
    for cat, v in s["by_category"].items():
        print(f"  {cat:15s} {v['earned'] - v['penalty']:6.1f} / {v['max']}")


if __name__ == "__main__":
    os.environ.setdefault("AGENT_TURN_SECONDS", "60")
    main()
