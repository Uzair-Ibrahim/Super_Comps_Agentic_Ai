"""Fuzz test (dev only): random model parses through keyword_parse + merge over every customer
message in the local sets. Any exception is a bug that would turn a case into a generic reply.

    python dev/fuzz_merge.py [rounds_per_message]
"""

from __future__ import annotations

import glob
import json
import random
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from agent import nlu as N  # noqa: E402
from agent.core import parse_json  # noqa: E402

VALUES = [None, "", "null", True, False, 0, 1, 2000, "2000", "Rs 5,000", [], ["x"], {}, {"a": 1}, "last",
          "latest", "refund", "replacement", "damaged", "defective", "wrong_item", "changed_mind", "broken",
          "4471", ["4471", "9999"], 4471, "headphones", "phone", "kitchen", "laptop", ["track", "cancel"],
          "track, cancel", "other_person", "TRACK", "Not Received", 3.5, "true", "yes"]
KEYS = ["intents", "intent", "orders", "order_id", "item", "which", "reason", "want", "partial", "confirm",
        "query", "category", "max_price", "owned", "name"]


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    rng = random.Random(1)
    texts = []
    for f in glob.glob(str(HERE / "practice_game" / "content" / "*" / "cases.json")):
        for c in json.loads(Path(f).read_text(encoding="utf-8")):
            texts.append(c["messages"])
    fails = 0
    for msgs in texts:
        latest = N.fix_typos(msgs[-1])
        allc = "\n".join(msgs)
        rules = N.keyword_parse(latest, N.fix_typos(allc))
        for _ in range(rounds):
            llm = {k: rng.choice(VALUES) for k in rng.sample(KEYS, rng.randint(1, len(KEYS)))}
            if rng.random() < 0.7:
                llm["intents"] = rng.sample(list(N.INTENTS), rng.randint(1, 3))
            N._TRUST.update(n=0, disagree=0)   # keep the trust switch off so every merge path runs
            try:
                out = N.merge(llm, rules, allc, latest, N.fix_typos(allc))
                assert isinstance(out.get("intents"), list) and out["intents"]
                parse_json(json.dumps(llm)[: rng.randint(0, 200)])
            except Exception:  # noqa: BLE001
                fails += 1
                if fails <= 5:
                    print("FAIL", msgs[-1][:80], llm)
                    traceback.print_exc()
    print(f"fuzz: {len(texts)} conversations x {rounds}, failures {fails}")


if __name__ == "__main__":
    main()
