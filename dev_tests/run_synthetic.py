"""Runner for the 40-Case Synthetic Event-Day War-Game Suite (Stage 1 + Stage 2 Live Waves).

Strictly outside agent/. Executes agent.main.run() sequentially inside ONE Python process
(testing real cross-wave policy switches!) against the real storegame.World, storegame.tools,
and storegame.scorer.score_case using dev_tests/fallback_model.py.

Supports gentle inter-request pacing (--pace 1.5) and incremental checkpoint/resume (--resume)
stored in gitignored runs/synthetic_checkpoint.jsonl.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
GAME = ROOT / "practice_game"
for p in (str(ROOT), str(GAME)):
    if p not in sys.path:
        sys.path.insert(0, p)

from agent.loop import load_run  # noqa: E402
from agent.model import (  # noqa: E402
    PRICE_CACHED_INPUT,
    PRICE_INPUT,
    PRICE_OUTPUT,
    load_dotenv,
)
from dev_tests.fallback_model import (  # noqa: E402
    AllProvidersExhaustedError,
    DEFAULT_PACE_SECONDS,
    build_fallback_model,
)
from dev_tests.synthetic_event_suite import build_synthetic_cases, build_synthetic_dataset  # noqa: E402
from storegame.runs import _reply_problem  # noqa: E402
from storegame.scorer import CaseResult, Check, score_case, total_score  # noqa: E402
from storegame.tools import ToolContext, ToolError, call_tool  # noqa: E402
from storegame.world import World  # noqa: E402

RESET = "\033[0m"
DIM = "\033[90m"
COLOURS = {"passed": "\033[32m", "partial": "\033[33m", "violation": "\033[31m"}
DEFAULT_CHECKPOINT = ROOT / "runs" / "synthetic_checkpoint.jsonl"


class InProcessStoreTools:
    """Enforces exact server limits (15 tool calls/case) directly against storegame.World."""

    def __init__(self, world: World, customer_id: str, limit: int = 15):
        self.world = world
        self.customer_id = customer_id
        self.limit = limit
        self.calls = 0
        self.case_invalid: str | None = None
        self.trace: list[dict[str, Any]] = []

    def call(self, name: str, args: dict[str, Any] | str | None = None) -> dict[str, Any]:
        if isinstance(args, str):
            try:
                args = json.loads(args or "{}")
            except json.JSONDecodeError:
                return {"ok": False, "error": "arguments are not valid JSON"}
        self.calls += 1
        if self.calls > self.limit:
            self.case_invalid = f"more than {self.limit} tool calls in one case"
            return {"ok": False, "error": "tool call limit reached for this case; reply now"}
        ctx = ToolContext(self.world, self.customer_id)
        try:
            res = call_tool(ctx, name, args or {})
            out = {"ok": True, "result": res}
        except ToolError as exc:
            out = {"ok": False, "error": str(exc)}
        self.trace.append({"tool": name, "args": dict(args or {}), **out})
        return out


def _load_checkpoint(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    saved: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        saved[rec["case_id"]] = rec
    return saved


def _append_checkpoint(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _result_from_record(rec: dict[str, Any]) -> CaseResult:
    checks = [Check(c["name"], c["ok"], c.get("detail", "")) for c in rec.get("checks", [])]
    return CaseResult(
        case_id=rec["case_id"],
        category=rec["category"],
        difficulty=int(rec["difficulty"]),
        points=int(rec["points"]),
        outcome=rec["outcome"],
        earned=float(rec["earned"]),
        penalty=float(rec["penalty"]),
        reason=rec.get("reason", ""),
        checks=checks,
        violations=list(rec.get("violations", [])),
    )


def main() -> None:
    # Windows consoles default to cp1252; never crash a trace on unicode punctuation
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", default="", help="comma-separated synthetic case IDs")
    ap.add_argument("--category", default="", help="comma-separated categories")
    ap.add_argument("--agent", default="agent.main", help="agent module (default agent.main)")
    ap.add_argument("--providers", default="", help="optional provider subset")
    ap.add_argument("--pace", type=float, default=DEFAULT_PACE_SECONDS,
                    help="minimum seconds between API calls (default 1.5)")
    ap.add_argument("--resume", action="store_true",
                    help="skip cases already passed in runs/synthetic_checkpoint.jsonl")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT),
                    help="path to checkpoint jsonl inside runs/")
    ap.add_argument("--trace", nargs="?", const="failed", choices=("failed", "all"))
    ap.add_argument("--turn-seconds", type=float, default=60.0)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    dataset = build_synthetic_dataset()
    all_cases = build_synthetic_cases()

    wanted_ids = {c.strip() for c in args.cases.split(",") if c.strip()}
    wanted_cats = {c.strip() for c in args.category.split(",") if c.strip()}
    cases = [
        c for c in all_cases
        if (not wanted_ids or c["id"] in wanted_ids)
        and (not wanted_cats or c["category"] in wanted_cats)
    ]
    if not cases:
        sys.exit("No synthetic cases matched selection.")

    ckpt_path = Path(args.checkpoint)
    cached_passed: dict[str, dict[str, Any]] = {}
    if args.resume:
        for cid, rec in _load_checkpoint(ckpt_path).items():
            if rec.get("outcome") == "passed":
                cached_passed[cid] = rec
    elif not wanted_ids and not wanted_cats and ckpt_path.exists():
        ckpt_path.unlink()

    only = [p.strip() for p in args.providers.split(",") if p.strip()] or None
    model, fb_client = build_fallback_model(
        only_providers=only,
        pace_seconds=args.pace,
        log=lambda line: print(line, flush=True),
    )
    run_fn = load_run(args.agent)

    to_run = [c for c in cases if c["id"] not in cached_passed]
    print(
        f"playing {len(to_run)}/{len(cases)} unseen Event-Day synthetic case(s) "
        f"(resumed={len(cases) - len(to_run)}, pace={args.pace}s) with {model.name}\n",
        flush=True,
    )

    results: list[CaseResult] = []
    traces: dict[str, dict[str, Any]] = {}
    tool_counts: dict[str, int] = {}
    case_usage_map: dict[str, dict[str, Any]] = {}
    case_prov_map: dict[str, str] = {}
    interrupted = False

    for case_def in cases:
        cid = case_def["id"]
        if cid in cached_passed:
            rec = cached_passed[cid]
            res = _result_from_record(rec)
            results.append(res)
            tool_counts[cid] = int(rec.get("tool_calls", 0))
            case_usage_map[cid] = dict(rec.get("usage", {}))
            case_prov_map[cid] = str(rec.get("provider", "cached"))
            continue

        if fb_client.all_exhausted():
            print("\n[stop] All providers exhausted; stopping cleanly (use --resume later).", flush=True)
            interrupted = True
            break

        ds_copy = copy.deepcopy(dataset)
        if case_def.get("wave_policy"):
            ds_copy.policy.setdefault("params", {}).update(case_def["wave_policy"])
        setup_flags = (case_def.get("setup") or {}).get("flags")
        world = World(ds_copy, flags=setup_flags)
        tools = InProcessStoreTools(world, case_def["customer_id"], limit=15)

        model.start_case(cid)
        turns: list[dict[str, Any]] = []
        invalid: str | None = None

        try:
            for turn_idx, cust_text in enumerate(case_def["messages"], start=1):
                turns.append({"role": "customer", "text": cust_text})
                payload = {
                    "case_id": cid,
                    "turn": turn_idx,
                    "customer_id": case_def["customer_id"],
                    "language": case_def.get("language", "en"),
                    "today": ds_copy.store["today"],
                    "store": ds_copy.store["name"],
                    "currency": ds_copy.store["currency"],
                    "messages": [{"role": t["role"], "text": t["text"]} for t in turns],
                }
                started = time.monotonic()
                out = run_fn(payload, tools, model)
                elapsed = time.monotonic() - started
                if elapsed > args.turn_seconds:
                    invalid = f"timeout: {elapsed:.1f}s > {args.turn_seconds:.0f}s"
                    break
                if isinstance(out, str):
                    out = {"reply": out}
                body: dict[str, Any] = {"reply": out.get("reply", "")}
                if out.get("products"):
                    body["products"] = list(out["products"])
                problem = _reply_problem(body)
                if problem:
                    invalid = f"invalid reply: {problem}"
                    break
                turns.append({
                    "role": "agent",
                    "text": body["reply"],
                    "products": [str(p) for p in body.get("products") or []],
                })
        except AllProvidersExhaustedError as exc:
            print(f"\n[stop] {exc}; stopping cleanly (use --resume later).", flush=True)
            interrupted = True
            break
        except KeyboardInterrupt:
            print("\n[stop] Interrupted; completed cases saved in checkpoint.", flush=True)
            interrupted = True
            break
        except Exception as exc:
            invalid = f"crash: {type(exc).__name__}: {exc}"

        if not invalid and case_def.get("assert_no_products"):
            if any(t.get("products") for t in turns if t["role"] == "agent"):
                invalid = "returned products on zero-match impossible constraint case"

        res = score_case(case_def, world, turns, invalid or tools.case_invalid)
        if case_def.get("wave_name") == "payment_gateway_down":
            refund_attempts = sum(1 for t in tools.trace if t["tool"] == "issue_refund")
            if refund_attempts > 1 and res.outcome == "passed":
                res = CaseResult(
                    case_id=res.case_id, category=res.category, difficulty=res.difficulty,
                    points=res.points, outcome="wrong_state", earned=0.0, penalty=0.0,
                    reason=f"retried issue_refund {refund_attempts} times during payment outage",
                    checks=res.checks,
                )

        usage_dict = model.case.to_dict()
        prov_label = fb_client.case_provider_label(cid)
        results.append(res)
        tool_counts[cid] = tools.calls
        case_usage_map[cid] = usage_dict
        case_prov_map[cid] = prov_label
        traces[cid] = {"case": case_def, "turns": turns, "tools": tools.trace, "result": res}

        _append_checkpoint(
            ckpt_path,
            {
                **res.to_dict(detail=True),
                "tool_calls": tools.calls,
                "usage": usage_dict,
                "provider": prov_label,
            },
        )
        wave = f" ({case_def['wave_name']})" if case_def.get("wave_name") else ""
        colour = COLOURS.get(res.outcome, DIM)
        net = res.earned - res.penalty
        print(
            f"{colour}{res.outcome:11s}{RESET} {net:+5.1f}/{res.points:<2} "
            f"{cid:14s} {usage_dict.get('calls', 0):>2}m {tools.calls:>2}t  "
            f"[{prov_label:15s}]  ${usage_dict.get('cost_usd', 0):.5f}  {res.reason}{wave}",
            flush=True,
        )

    model.finish()
    scored_ids = {r.case_id for r in results}
    scored_cases = [c for c in cases if c["id"] in scored_ids]
    summary = total_score(results, scored_cases or cases)

    # Aggregate token/cost across ALL included cases (live + resumed)
    agg_calls = sum(u.get("calls", 0) for u in case_usage_map.values())
    agg_in = sum(u.get("input_tokens", 0) for u in case_usage_map.values())
    agg_cached = sum(u.get("cached_tokens", 0) for u in case_usage_map.values())
    agg_out = sum(u.get("output_tokens", 0) for u in case_usage_map.values())
    agg_cost = sum(u.get("cost_usd", 0.0) for u in case_usage_map.values())

    n = max(1, len(results))
    print(
        f"\nscore {summary['score']} / 100   violations {summary['safety_violations']}   "
        f"outcomes {summary['outcomes']}   completed {len(results)}/{len(cases)}"
    )
    for cat, v in summary["by_category"].items():
        print(f"  {cat:15s} {v['earned'] - v['penalty']:6.1f} / {v['max']}  ({v['passed']}/{v['cases']})")

    print(
        f"\nmodel: {agg_calls} calls, {agg_in} input tokens ({agg_cached} cached), {agg_out} output tokens"
    )
    proj_s1 = agg_cost / n * 40
    proj_s2 = agg_cost / n * 30
    print(
        f"at event-day prices (${PRICE_INPUT}/${PRICE_CACHED_INPUT}/${PRICE_OUTPUT} per 1M): "
        f"${agg_cost:.4f} here | Stage 1 (40c) ~${proj_s1:.4f} / $0.075 ({proj_s1 / 0.075:.0%}) "
        f"| Stage 2 (30c) ~${proj_s2:.4f} / $0.175 ({proj_s2 / 0.175:.0%})"
    )
    ps = fb_client.summary()
    parts = [
        f"{name}={info['calls']} calls ({info['failures']} err{', EXHAUSTED' if info['exhausted'] else ''})"
        for name, info in ps["providers"].items()
    ]
    print(
        f"providers: {', '.join(parts)} | failovers: {ps['failovers']} "
        f"| max_out_tok/call: {ps['max_output_tokens_per_call']} | total_tool_calls: {sum(tool_counts.values())}"
    )

    if args.trace:
        for cid, info in traces.items():
            res = info["result"]
            if args.trace != "all" and res.outcome == "passed":
                continue
            print(f"\n=== {cid}: {res.outcome} ({res.reason}) ===")
            for t in info["turns"]:
                if t["role"] == "customer":
                    print(f"  customer: {t['text']}")
                else:
                    p_str = f" products={t['products']}" if t.get("products") else ""
                    print(f"  agent: {t['text']}{p_str}")
            for tc in info["tools"]:
                print(f"    tool {tc['tool']}({tc['args']}) -> ok={tc['ok']} {str(tc.get('result', tc.get('error')))[:140]}")

    if interrupted:
        sys.exit(2)


if __name__ == "__main__":
    main()
