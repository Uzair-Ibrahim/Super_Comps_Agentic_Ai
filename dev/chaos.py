"""Chaos model (dev only, not judged): wraps the real (cached) model and reshapes its replies the
way an unfamiliar model might (DeepSeek V4.1 Flash is verbose, may think aloud, may ignore JSON
mode). The agent should score about the same as with clean replies, and never worse than with
no model at all.

    python dev/harness.py --set practice --llm --chaos mixed
"""

from __future__ import annotations

import hashlib
import json
import random
from types import SimpleNamespace
from typing import Any

from agent.core import message_text

MODES = ("prose", "fence", "think", "pretty", "string_intent", "wrapped", "trunc", "empty",
         "single_quote", "upper_keys", "trailing")


def _reshape(mode: str, text: str, rng: random.Random) -> str:
    try:
        obj = json.loads(text)
    except Exception:  # noqa: BLE001
        obj = None
    if mode == "prose":
        return "Sure! Here is the parsed request:\n" + text + "\nThe customer wants help with their order."
    if mode == "fence":
        return "```json\n" + text + "\n```"
    if mode == "think":
        return ("<think>The customer says something about {an order}. Let me map it: intents?"
                " Probably {\"intents\": [\"other\"]}.</think>\n" + text)
    if mode == "pretty" and isinstance(obj, dict):
        return json.dumps(obj, indent=2, ensure_ascii=False)
    if mode == "string_intent" and isinstance(obj, dict):
        it = obj.pop("intents", None)
        if isinstance(it, list):
            obj["intent"] = ", ".join(map(str, it))
        for k in ("orders",):
            if isinstance(obj.get(k), list) and len(obj[k]) == 1:
                obj["order_id"] = int(obj.pop(k)[0]) if str(obj[k][0]).isdigit() else obj.pop(k)[0]
        return json.dumps(obj, ensure_ascii=False)
    if mode == "wrapped" and isinstance(obj, dict):
        return json.dumps({"result": obj}, ensure_ascii=False)
    if mode == "trunc":
        cut = max(1, int(len(text) * rng.uniform(0.6, 0.95)))
        return text[:cut]
    if mode == "empty":
        return ""
    if mode == "single_quote" and isinstance(obj, dict):
        return str(obj)   # Python repr: single quotes, True/False
    if mode == "upper_keys" and isinstance(obj, dict):
        return json.dumps({k.capitalize(): v for k, v in obj.items()}, ensure_ascii=False)
    # semantic noise: well-formed but wrong parses (does the code still keep the policy?)
    if mode == "add_refund" and isinstance(obj, dict):
        obj["intents"] = list(obj.get("intents") or []) + ["refund"]
        obj["want"] = "refund"
        return json.dumps(obj)
    if mode == "flip_reason" and isinstance(obj, dict) and obj.get("reason"):
        obj["reason"] = {"changed_mind": "defective"}.get(obj["reason"], "changed_mind")
        return json.dumps(obj)
    if mode == "add_confirm" and isinstance(obj, dict):
        obj["confirm"] = True
        return json.dumps(obj)
    if mode == "drop_fields" and isinstance(obj, dict):
        return json.dumps({"intents": obj.get("intents", [])})
    if mode == "invent" and isinstance(obj, dict):
        obj.update(orders=["1001"], which="last", item="laptop")
        return json.dumps(obj)
    if mode == "category_names" and isinstance(obj, dict):   # the scorer's category labels instead of ours
        names = {"track": "order_tracking", "not_received": "order_tracking", "cancel": "cancellation",
                 "return": "returns", "refund": "returns", "product": "product_advice", "other_person": "privacy",
                 "account_change": "privacy", "account_info": "privacy", "data_request": "privacy"}
        obj["intents"] = [names.get(i, i) for i in obj.get("intents") or []]
        return json.dumps(obj)
    if mode == "random":   # anything at all, shaped like a parse
        from agent.nlu import INTENTS
        vals = [None, "", True, False, 0, 2000, "last", "refund", "replacement", "damaged", "defective",
                "wrong_item", "changed_mind", "4471", ["4471"], "headphones", "phone", "kitchen", "yes", []]
        keys = ["orders", "item", "which", "reason", "want", "partial", "confirm", "query", "category",
                "max_price", "owned", "name"]
        out = {k: rng.choice(vals) for k in rng.sample(keys, rng.randint(0, len(keys)))}
        out["intents"] = rng.sample(list(INTENTS), rng.randint(1, 3))
        return json.dumps(out)
    if mode == "trailing":
        return text.rstrip("}") + ",}" if text.endswith("}") else text
    return text


class ChaosModel:
    def __init__(self, inner: Any, mode: str):
        self.inner, self.mode = inner, mode

    def __getattr__(self, name: str) -> Any:   # start_case, finish, usage
        return getattr(self.inner, name)

    def chat(self, messages: list[dict[str, Any]], tools: Any = None, max_tokens: int = 150, **kw: Any) -> Any:
        msg = self.inner.chat(messages, tools=tools, max_tokens=max_tokens, **kw)
        text = message_text(msg)
        seed = int(hashlib.md5((self.mode + text + str(messages[-1])).encode()).hexdigest()[:8], 16)
        rng = random.Random(seed)
        mode = rng.choice(MODES) if self.mode == "mixed" else self.mode
        return SimpleNamespace(content=_reshape(mode, text, rng), tool_calls=None)
