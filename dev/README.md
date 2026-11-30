# Dev tools (not judged; only `agent/` is)

## Agent layout (`agent/`)

| File | Role |
|---|---|
| `main.py` | `run()`: parse, then `flows.handle()`, then the reply. Never raises. |
| `core.py` | Per-case memory across turns, tool budget (14 of 15), model budget (9 of 10), deadline-safe model calls, tolerant JSON |
| `nlu.py` | One model call that turns the conversation into compact JSON. Keyword rules double-check it and take over if the model fails |
| `rules.py` | Live policy parsing from `get_policy` (windows, cancellable statuses, refund days) and the write guard (mirrors the scorer) |
| `orders.py` | Finds the order and item a customer means (id, item words, product names, catalogue search). Rejects other customers' orders |
| `flows.py` | Track, cancel (partial → confirm), return/refund (fault vs changed mind, final sale, windows, payment outage → escalate), privacy, escalations, own-account info, FAQ |
| `products.py` | Search, specs, hard filters (budget, stock, features, numbers, fit with owned device), model picks among the rest, one product returned |
| `text.py` | English + Roman Urdu templates, fact-dense (ids, dates as "22 November 2026 (2026-11-22)", Rs amounts, policy numbers) |

## Commands (run from `starter-kit/`)

```sh
.venv\Scripts\python dev\harness.py                      # all practice cases in-process, no model (keyword path)
.venv\Scripts\python dev\harness.py --set stress         # 55 new cases; also stress_flash/_festival/_strict/_lock
.venv\Scripts\python dev\harness.py --llm --set practice # with the model from .env (responses cached in dev/.cache)
.venv\Scripts\python dev\run_dev.py --sample 5 --trace   # the real HTTP game loop with model + cache
.venv\Scripts\python dev\run_dev.py --offline            # real game loop, no model
.venv\Scripts\python dev\test_robust.py                  # garbage / truncated / empty / error / hanging model
.venv\Scripts\python dev\make_stress.py                  # rebuild the stress case sets
.venv\Scripts\python dev\harness.py --llm --set stress --chaos mixed   # model replies reshaped (see below)
.venv\Scripts\python dev\fuzz_merge.py 8                 # random model parses through merge(): must never raise
```

`--chaos MODE` (dev/chaos.py) wraps the cached model and reshapes each reply the way another model
might: `prose`, `fence`, `think`, `pretty`, `string_intent`, `wrapped`, `trunc`, `empty`,
`single_quote`, `upper_keys`, `trailing`, `mixed` (format noise), and `add_refund`, `flip_reason`,
`add_confirm`, `drop_fields`, `invent`, `random` (wrong but well-formed parses). Format noise should
score the same as clean replies; wrong parses must never cause a violation.

Fresh unseen wording sets: `para_qwen` (Qwen-written ramble/angry/Urdu rewrites,
`PARA_MODEL=qwen/qwen3.8-27b PARA_OUT=para_qwen python dev/make_paraphrase.py 50 ramble,angry,urdu`),
`ext_fresh` / `ext_fresh2` (Bitext samples with seeds 99 and 123, `make_external.py 40 99`).

Set `AGENT_DEBUG=1` to print each turn's parse (intents, orders, item, reason, tool and model counts).
On Groq's free tier (8k tokens/min) add `--turn-seconds 300` to `run_dev.py` runs.
