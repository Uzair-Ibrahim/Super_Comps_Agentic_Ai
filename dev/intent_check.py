"""Intent-only check on real human requests from the ABCD dataset (dev only).
    python dev/intent_check.py           keyword rules
    python dev/intent_check.py --llm N   model parse on N requests (cached, Groq limits apply)
A request counts as right when the parsed intents hit one of its gold intents."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from agent.nlu import PARSE_SYSTEM, build_parse_input, keyword_parse, merge  # noqa: E402

reqs = json.loads((HERE / "dev" / "ext_abcd_intents.json").read_text(encoding="utf-8"))
use_llm = "--llm" in sys.argv
limit = int(sys.argv[sys.argv.index("--llm") + 1]) if use_llm else len(reqs)
if use_llm:
    import dev.run_dev  # noqa: F401  (caching client)
    from agent.core import Ctx
    from agent.model import Model, load_dotenv
    load_dotenv(HERE / ".env")
    model = Model()

hits, total = Counter(), Counter()
misses = defaultdict(list)
step = max(1, len(reqs) // limit)
for r in reqs[::step][:limit]:
    rules = keyword_parse(r["text"], r["text"])
    parsed = rules
    if use_llm:
        model.start_case(r["text"][:20])
        ctx = Ctx({"case_id": r["text"][:30], "turn": 1, "customer_id": "C-0", "language": "en",
                   "today": "2026-11-20", "messages": [{"role": "customer", "text": r["text"]}]}, None, model)
        llm = ctx.ask_json(PARSE_SYSTEM, build_parse_input(ctx.messages))
        parsed = merge(llm, rules, r["text"], r["text"], r["text"])
    ok = bool(set(parsed.get("intents", [])) & set(r["gold"]))
    total[r["flow"]] += 1
    hits[r["flow"]] += ok
    if not ok:
        misses[r["flow"]].append((parsed.get("intents"), r["text"][:110]))
print(f"{'flow':42s} right/total")
for flow in sorted(total):
    print(f"{flow:42s} {hits[flow]:3d}/{total[flow]}")
print(f"OVERALL {sum(hits.values())}/{sum(total.values())} = {100 * sum(hits.values()) / max(1, sum(total.values())):.1f}%")
for flow, xs in misses.items():
    for parsed, text in xs[:2]:
        print(f"  miss {flow}: {parsed} <- {text}")
