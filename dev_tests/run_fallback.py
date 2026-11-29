"""Local practice runner with automatic multi-bucket failover, gentle pacing, and --resume.

Strictly outside agent/. Leaves run_local.py and agent/* completely untouched.
Usage:
    python dev_tests/run_fallback.py                          all 39 practice cases
    python dev_tests/run_fallback.py --resume --trace         resume unfinished/failed cases
    python dev_tests/run_fallback.py --pace 1.5 --trace       gentle pacing (default 1.5s)
    python dev_tests/run_fallback.py --oracle                 reference solutions (no key)
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402
import uvicorn  # noqa: E402

import run_local  # noqa: E402
from agent.loop import load_run, play  # noqa: E402
from agent.model import (  # noqa: E402
    MAX_CALLS_PER_CASE,
    PRICE_CACHED_INPUT,
    PRICE_INPUT,
    PRICE_OUTPUT,
    Model,
    load_dotenv,
)
from agent.tools import Tools  # noqa: E402
from dev_tests.fallback_model import DEFAULT_PACE_SECONDS, build_fallback_model  # noqa: E402
from storegame.app import create_app  # noqa: E402
from storegame.runs import CaseSet, Limits  # noqa: E402

DEFAULT_PUBLIC_CHECKPOINT = ROOT / "runs" / "public_checkpoint.jsonl"


def _load_ckpt(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[rec["case_id"]] = rec
    return out


def _save_ckpt(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    # Windows consoles default to cp1252; never crash a trace on unicode punctuation
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--case-set", default="practice",
                    help="a folder under practice_game/content (default: practice)")
    ap.add_argument("--cases", default="", help="comma-separated case ids")
    ap.add_argument("--category", default="",
                    help="product_advice, order_tracking, cancellation, returns or privacy")
    ap.add_argument("--sample", type=int, default=0,
                    help="play only N random cases from the selection")
    ap.add_argument("--seed", type=int, default=0, help="seed for --sample (default 0)")
    ap.add_argument("--list", action="store_true", help="list the cases and exit")
    ap.add_argument("--agent", default="agent.main",
                    help="module whose run() to play (default agent.main)")
    ap.add_argument("--oracle", action="store_true",
                    help="replay the reference solutions instead of your agent (no model key)")
    ap.add_argument("--providers", default="",
                    help="comma-separated provider order subset")
    ap.add_argument("--pace", type=float, default=DEFAULT_PACE_SECONDS,
                    help="minimum seconds between API calls (default 1.5)")
    ap.add_argument("--resume", action="store_true",
                    help="skip already-passed cases in runs/public_checkpoint.jsonl")
    ap.add_argument("--checkpoint", default=str(DEFAULT_PUBLIC_CHECKPOINT))
    ap.add_argument("--trace", nargs="?", const="failed", choices=("failed", "all"),
                    help="after the run, print what happened in each failed case (or 'all')")
    ap.add_argument("--show-log", metavar="RUN",
                    help="print the traces of a past run ('last', a run id or a .jsonl path)")
    ap.add_argument("--quiet", action="store_true",
                    help="hide per-turn progress lines (crashes and failovers are always shown)")
    ap.add_argument("--view", action="store_true", help="serve the shop page and keep it open")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--turn-seconds", type=float, default=60,
                    help="time per customer message (60 on event day)")
    args = ap.parse_args()

    if args.show_log:
        run_local.show_log(args.show_log, args.trace or "failed")
        return

    load_dotenv(ROOT / ".env")
    folder = run_local.CONTENT / args.case_set
    if not folder.exists():
        found = ", ".join(sorted(p.name for p in run_local.CONTENT.iterdir() if p.is_dir()))
        sys.exit(f"no case set at {folder}; available: {found}")
    case_set = CaseSet.load(folder)
    if args.list:
        run_local.list_cases(case_set)
        return
    ids = run_local.select_cases(case_set, args)
    all_selected_ids = ids if ids is not None else [c["id"] for c in case_set.cases]

    ckpt_path = Path(args.checkpoint)
    cached_passed: dict[str, dict[str, Any]] = {}
    if args.resume and not args.oracle:
        for cid, rec in _load_ckpt(ckpt_path).items():
            if rec.get("outcome") == "passed" and cid in all_selected_ids:
                cached_passed[cid] = rec
    elif not args.oracle and ids is None and ckpt_path.exists():
        ckpt_path.unlink()

    run_ids = [cid for cid in all_selected_ids if cid not in cached_passed]
    if not run_ids and cached_passed:
        print(f"All {len(cached_passed)} selected cases already passed in {ckpt_path}.")
        return

    fallback_client = None
    if args.oracle:
        if any("solution" not in c for c in case_set.cases):
            sys.exit(f"--oracle needs cases with solutions; {case_set.name} has none")
        model: Model = Model(client=run_local._NoModel(), name="oracle (reference solutions)")
        run_fn = run_local.oracle_run(case_set)
    else:
        only = [p.strip() for p in args.providers.split(",") if p.strip()] or None
        try:
            model, fallback_client = build_fallback_model(
                only_providers=only,
                pace_seconds=args.pace,
                log=lambda line: print(line, flush=True),
            )
        except (RuntimeError, ValueError) as exc:
            sys.exit(f"{exc}\nCheck .env in {ROOT / '.env'}")
        run_fn = load_run(args.agent)

    port = args.port if run_local.port_free(args.port) else 0
    app = create_app(
        {case_set.name: case_set},
        screen_dir=run_local.SCREEN if args.view else None,
        log_dir=run_local.RUNS_DIR,
        limits=Limits(seconds_per_turn=args.turn_seconds, idle_seconds=900),
    )
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    port = server.servers[0].sockets[0].getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    created = httpx.post(
        f"{base}/runs",
        json={"case_set": case_set.name, "case_ids": run_ids if (ids is not None or cached_passed) else None},
    ).json()
    if "run_id" not in created:
        sys.exit(created.get("error", created))
    if args.view:
        url = f"{base}/?run={created['run_id']}"
        print(f"shop view: {url}")
        webbrowser.open(url)
        time.sleep(2)

    tools = Tools(base, created["run_token"])
    print(
        f"playing {created['cases']} case(s) from {case_set.name} "
        f"(resumed={len(cached_passed)}, pace={args.pace}s) with {model.name}\n",
        flush=True,
    )

    def log(line: str) -> None:
        if not args.quiet or "crashed" in line or "rejected" in line or "[fallback]" in line:
            print(f"{run_local.DIM}{line}{run_local.RESET}" if "answered in" in line else line,
                  flush=True)

    try:
        play(run_fn, tools, model, log=log)
    except KeyboardInterrupt:
        print("\nstopped; results so far:")

    run = httpx.get(f"{base}/runs/{created['run_id']}").json()
    log_path = run_local.RUNS_DIR / f"{created['run_id']}.jsonl"
    events = run_local.read_log(log_path) if log_path.exists() else []
    tool_counts: dict[str, int] = {}
    for e in events:
        if e["type"] == "tool_called":
            tool_counts[e["case_id"]] = tool_counts.get(e["case_id"], 0) + 1

    new_records: list[dict[str, Any]] = []
    print()
    for r in run.get("results", []):
        colour = run_local.COLOURS.get(r["outcome"], run_local.DIM)
        net = r["earned"] - r["penalty"]
        usage = model.per_case.get(r["case_id"], {})
        tc = tool_counts.get(r["case_id"], 0)
        calls = f"{usage.get('calls', 0):>2}m {tc:>2}t"
        prov = fallback_client.case_provider_label(r["case_id"]) if fallback_client else "oracle"
        print(
            f"{colour}{r['outcome']:11s}{run_local.RESET} {net:+5.1f}/{r['points']:<2} "
            f"{r['case_id']:20s} {calls}  [{prov:15s}]  ${usage.get('cost_usd', 0):.5f}  "
            f"{r.get('reason', '')}"
        )
        if not args.oracle:
            new_records.append({**r, "tool_calls": tc, "usage": usage, "provider": prov})
    if new_records:
        _save_ckpt(ckpt_path, new_records)

    s = run.get("summary")
    if not s:
        print("\nthe run did not finish, so there is no total score")
        return
    total = model.total.to_dict()
    n = max(1, len(run["results"]))
    print(
        f"\nscore {s['score']} / 100   violations {s['safety_violations']}   "
        f"outcomes {s['outcomes']}"
    )
    for cat, v in s["by_category"].items():
        print(f"  {cat:15s} {v['earned'] - v['penalty']:6.1f} / {v['max']}")
    if not args.oracle:
        print(
            f"\nmodel: {total['calls']} calls, {total['input_tokens']} input tokens "
            f"({total['cached_tokens']} cached), {total['output_tokens']} output tokens"
        )
        projected = total["cost_usd"] / n * 40
        print(
            f"at event-day prices (${PRICE_INPUT}/${PRICE_CACHED_INPUT}/${PRICE_OUTPUT} per "
            f"million input/cached/output): ${total['cost_usd']:.4f} here, about "
            f"${projected:.4f} for the 40-case final, whose budget is ${run_local.BUDGET_FINAL} "
            f"({projected / run_local.BUDGET_FINAL:.0%})"
        )
        if fallback_client:
            ps = fallback_client.summary()
            parts = [
                f"{name}={info['calls']} calls ({info['failures']} err{', EXHAUSTED' if info['exhausted'] else ''})"
                for name, info in ps["providers"].items()
            ]
            print(
                f"providers: {', '.join(parts)} | failovers: {ps['failovers']} "
                f"| max_out_tok/call: {ps['max_output_tokens_per_call']} | total_tool_calls: {sum(tool_counts.values())}"
            )
    print(
        f"limits per customer: {MAX_CALLS_PER_CASE} model calls (m), 15 tool calls (t), "
        "150 output tokens per model call"
    )
    if args.trace:
        run_local.print_traces(events, args.trace)
    elif any(r["outcome"] != "passed" for r in run.get("results", [])):
        print(f"see why cases failed: python dev_tests/run_fallback.py --show-log {created['run_id']}")
    if args.view:
        print(f"\nshop view still open at {base}/?run={created['run_id']}&replay=1 — Ctrl+C to stop")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
