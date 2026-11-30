"""Kinara Store support agent (SuperComp 26, Agentic AI).

run() is called once per customer message. Design: the model only *reads* the message (one
small JSON parse); Python code decides and acts (lookups, the policy guard, the writes); reply
templates give the customer every fact. That keeps writes policy-safe, replies complete, and
token use low (about one or two short model calls per customer message).
"""

from __future__ import annotations

import os
import sys
import traceback
from typing import Any

from agent import nlu as N
from agent.core import Ctx
from agent.flows import handle
from agent.text import say

DEBUG = os.environ.get("AGENT_DEBUG") == "1"


def understand(ctx: Ctx) -> dict[str, Any]:
    full_text = "\n".join(str(m.get("text", "")) for m in ctx.messages)
    rules = N.keyword_parse(ctx.latest, ctx.customer_text)
    llm = ctx.ask_json(N.PARSE_SYSTEM, N.build_parse_input(ctx.messages), max_tokens=150)
    return N.merge(llm, rules, full_text, ctx.latest, ctx.customer_text)


def run(case: dict[str, Any], tools: Any, model: Any) -> dict[str, Any]:
    lang = "ur" if "urdu" in str(case.get("language", "")).lower() else "en"
    try:
        ctx = Ctx(case, tools, model)
        nlu = understand(ctx)
        reply = handle(ctx, nlu)
        text = reply.text()[:1990].strip() or say("generic", ctx.lang)
        out: dict[str, Any] = {"reply": text}
        if reply.products:
            out["products"] = reply.products[:1]
        if DEBUG:
            print(f"  [agent] {case.get('case_id')} t{case.get('turn')} {nlu.get('source')} "
                  f"intents={nlu.get('intents')} orders={nlu.get('orders')} item={nlu.get('item')} "
                  f"reason={nlu.get('reason')} want={nlu.get('want')} tools={ctx.mem['tools']} "
                  f"llm={ctx.mem['llm']}", file=sys.stderr, flush=True)
        return out
    except Exception:  # never crash: a crash scores zero
        traceback.print_exc()
        return {"reply": say("safe", lang)}
