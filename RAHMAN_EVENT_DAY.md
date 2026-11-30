# Event day runbook: SuperComp 26 Agentic AI (team Tafreeh)

Mon 30 Nov 2026. Check-in 09:00, round 09:30–12:30 PKT, Bahria University Karachi.
Bring: original CNIC, student ID, each member's QR pass (approval email), laptops + chargers, power bank.

## What we submit

Only `agent/` is judged. Copy these files from `starter-kit/agent/` into the team repo's `agent/`:

```
main.py  core.py  nlu.py  rules.py  orders.py  flows.py  products.py  text.py
```

Do **not** replace `loop.py`, `tools.py`, `model.py` in the team repo. Use the server's own copies.
Ours are untouched kit copies anyway. `agent/requirements.txt` needs nothing beyond `openai` and `httpx`.
Never commit `.env`, `dev/.cache/`, `runs/` or `.venv/`.

## Before leaving home (5 min)

```sh
cd starter-kit
.venv\Scripts\python dev\harness.py --quiet                    # expect SCORE 100.0, violations 0
.venv\Scripts\python dev\harness.py --set stress --quiet       # expect 100.0, violations 0
.venv\Scripts\python dev\test_robust.py                        # expect "robustness OK"
.venv\Scripts\python dev\fuzz_merge.py 4                       # expect "failures 0"
```

Groq's daily token quota for gpt-oss-20b was used up overnight (it is a rolling 24 hours). `--llm`
runs still work from the cache, but new prompts may get rate-limited. The event uses the
organisers' DeepSeek gateway, so this doesn't affect the event.

## At the event

1. **Portal:** sign in with the team login from the approval email. Find the Git repo URL and which phase is open.
2. **Push early:** clone the team repo, copy the 8 files, commit, push. Tie-break 6 is the earlier push of the frozen commit.
3. **Hosted practice** (if offered): run it and expect about the same as local. If a case crashes, the run log shows the traceback.
4. **Checkpoint 1** (15 hidden cases, one attempt): read the category scores.
   - If one category is weak, look for the cause in that flow. Change only with a clear, general fix and re-run
     `dev/harness.py` on all sets before pushing again.
   - Don't chase a single case. Hidden cases are new situations.
5. **Checkpoint 2**: same. Then stop changing code well before the **freeze**.
6. **Stage 1 final** (40 hidden cases) and **Stage 2** live waves run automatically from the frozen commit.
   Stage-2 rule changes (7/30/15-day windows, warehouse lock, payment outage) are read live from
   `get_policy` and tool errors, so no code changes are needed.

## If something breaks on the server

- `run()` never raises. The worst case is a safe generic reply. A crash means a bug in our files: check the traceback.
- If the gateway rejects JSON mode, the agent switches to plain prompts by itself.
- If the model is slow or down, keyword rules take over, with replies inside about 30 s.
- Platform failure: report it at the help desk **within 15 minutes** of the run.

## Where we stand (overnight run, finished ~04:55 PKT on 30 Nov)

| Test set | Model off (keyword rules) | gpt-oss-20b | Qwen 3.8 27B (thinking off) |
|---|---|---|---|
| Practice, 39 cases | 100 | 100 | 100 |
| Stress, 55 new cases | 100 | 100 | 100 |
| Multi-turn, 16 | 100 | 100 | 100 |
| Fresh wordings, 16 | 100 | 100 | 100 |
| Auto paraphrases by gpt-oss-120b (terse, Urdu), 185 | 100 | 100 | 100 |
| Unseen paraphrases by Qwen (ramble, angry, Urdu), 150 | 100 | 100 | 100 |
| Unseen paraphrases by gpt-oss-120b (ramble, angry), 117 | 100 | quota ran out | quota ran out |
| Bitext real-style messages, 3 samples (300 / 400 / 600) | 100 / 100 / 99.2 | | |
| Stage-2 rule changes, 8 | 100 | 100 | |
| Rule violations, every set | 0 | 0 | 0 |

**What this tests for DeepSeek.** We have no DeepSeek access, so the overnight work made the result
independent of how DeepSeek behaves:
- **Other model families:** Qwen (non-thinking, closest to DeepSeek with thinking off) scores the
  same as gpt-oss.
- **Reply format noise** (`dev/harness.py --chaos <mode>`): prose around the JSON, code fences,
  `<think>` blocks, pretty-printed or single-quoted JSON, capitalised keys, `{"result": {...}}`
  wrappers, trailing commas, truncated or empty replies. All read correctly, or fall back to the
  rules with no loss.
- **Wrong but well-formed parses from the model:**
  - a refund added to a replacement request, a flipped fault reason, a confirmation the customer
    never gave, every field but the intents dropped, an invented order, item or "latest": all
    score 100 with 0 violations (dropped fields 93.5 on one set);
  - completely random parses: 0 crashes and 0 violations, because the policy guard decides and
    the model only parses.
- `dev/fuzz_merge.py`: random parses over about 1,900 real messages, 0 exceptions.
- **Broken-model switch (new):** over a run, the agent counts turns where the rules saw a clear
  request and the model's intents share no family with it. A working model disagrees on 0-2% of
  these turns. After 6 such turns, if more than 40% disagree, the rules lead. A random-garbage
  model then scores 70-98 instead of 19-42; a normal model is unaffected (100).

The keyword rules alone now score 100 on unseen wording too, so even if DeepSeek fails or the
gateway breaks, the agent still answers well.

Fallback copies of `agent/` are in `agent_snapshots/` (timestamped).

## Numbers to know

- Budget: $0.025 per checkpoint, $0.075 Stage 1, $0.175 Stage 2. Our estimate is about $0.01 for 40 cases.
- Limits per case: 15 tool calls (we cap at 14), 10 model calls (we cap at 9), 60 s per message.
- Tie-breaks: score, then fewer violations, then fewer tokens.
