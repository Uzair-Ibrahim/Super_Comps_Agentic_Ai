"""Shared plumbing: per-case context, budgeted tool calls, deadline-safe model calls, JSON parsing.

Limits on the server are per case (all turns together): 15 tool calls, 10 model calls, 150
output tokens per call, 60 seconds per customer message. Everything here stays inside them.
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import re
import time
from datetime import date
from typing import Any

from agent.model import ModelLimitError
from agent.nlu import fix_typos

TOOL_CAP = 14   # hard limit 15 per case; one spare
MODEL_CAP = 9   # hard limit 10 per case; one spare
READ_TOOLS = {"search_products", "get_product", "get_customer", "list_orders", "get_order",
              "get_policy", "search_faq"}

_POOL = cf.ThreadPoolExecutor(max_workers=4)
_CASES: dict[str, dict[str, Any]] = {}       # per-case memory that survives between turns
_FLAGS = {"json_mode": True,                   # off once the gateway rejects response_format
          "timeout_kw": True}                  # off if the server's model.chat takes no timeout


def _turn_seconds() -> float:
    try:
        return float(os.environ.get("AGENT_TURN_SECONDS", "60"))
    except ValueError:
        return 60.0


class Ctx:
    """Everything one run() call needs, plus memory carried across turns of the same case."""

    def __init__(self, case: dict[str, Any], tools: Any, model: Any):
        self.case = case
        self.tools = tools
        self.model = model
        self.cid = str(case.get("customer_id", ""))
        lang = str(case.get("language", "en")).lower()
        self.lang = "ur" if ("urdu" in lang or lang in ("ur", "ru")) else "en"
        try:
            self.today = date.fromisoformat(str(case.get("today")))
        except (TypeError, ValueError):
            self.today = date.today()
        self.start = time.monotonic()
        budget = _turn_seconds()
        self.deadline = self.start + max(8.0, min(budget - 12.0, budget * 0.8))
        key = str(case.get("case_id", "?"))
        if int(case.get("turn", 1) or 1) <= 1 or key not in _CASES:
            _CASES[key] = {"tools": 0, "llm": 0, "memo": {}, "pending": None, "orders": [],
                           "escalated": False, "done": []}
        self.mem = _CASES[key]
        self.prev_orders = list(self.mem["orders"])   # orders discussed in earlier turns only
        self.messages = [m for m in case.get("messages", []) if isinstance(m, dict)]
        # the model reads the raw messages; the rules and flows read them with common typos fixed
        customer = [fix_typos(str(m.get("text", ""))) for m in self.messages if m.get("role") == "customer"]
        self.latest = customer[-1] if customer else ""
        self.customer_text = "\n".join(customer)

    # -- time ---------------------------------------------------------------------------

    def left(self) -> float:
        return self.deadline - time.monotonic()

    # -- tools ----------------------------------------------------------------------------

    def call(self, name: str, **args: Any) -> tuple[bool, Any]:
        """Runs a store tool. Returns (ok, result or error text). Read results are memoised."""
        args = {k: v for k, v in args.items() if v is not None}
        key = name + json.dumps(args, sort_keys=True, default=str)
        memo = self.mem["memo"]
        if name in READ_TOOLS and key in memo:
            return memo[key]
        if self.mem["tools"] >= TOOL_CAP:
            return False, "tool budget used up"
        if self.left() < 1.0:
            return False, "out of time"
        self.mem["tools"] += 1
        try:
            out = self.tools.call(name, args)
        except Exception as exc:  # tools.call should never raise; be safe anyway
            return False, str(exc)
        ok = bool(out.get("ok"))
        res = out.get("result") if ok else str(out.get("error", "error"))
        if name in READ_TOOLS and (ok or "no order" in str(res) or "no product" in str(res)):
            memo[key] = (ok, res)
        return ok, res

    def forget_order(self, order_id: str) -> None:
        memo = self.mem["memo"]
        for key in list(memo):
            if key.startswith("get_order") and f'"{order_id}"' in key:
                del memo[key]
            elif key.startswith("list_orders"):
                del memo[key]

    def tools_left(self) -> int:
        return TOOL_CAP - self.mem["tools"]

    # -- model ----------------------------------------------------------------------------

    def ask_json(self, system: str, user: str, max_tokens: int = 150) -> dict[str, Any] | None:
        """One model call that should answer with a JSON object. None on any failure."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        for _ in range(3):
            if self.mem["llm"] >= MODEL_CAP:
                return None
            wait = min(max(30.0, _turn_seconds() / 2), self.left() - 1.5)
            if wait < 3.0:
                return None
            kwargs: dict[str, Any] = {}
            if _FLAGS["timeout_kw"]:
                kwargs["timeout"] = max(2.0, wait - 0.5)
            json_mode = _FLAGS["json_mode"]
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            self.mem["llm"] += 1
            future = _POOL.submit(self.model.chat, messages, tools=None, max_tokens=max_tokens, **kwargs)
            try:
                msg = future.result(timeout=wait)
            except cf.TimeoutError:
                return None
            except ModelLimitError:
                self.mem["llm"] = MODEL_CAP
                return None
            except TypeError as exc:
                # a model.chat that does not take these keyword arguments: drop them and retry
                text = str(exc)
                if "argument" not in text:
                    return None
                if "timeout" in text and _FLAGS["timeout_kw"]:
                    _FLAGS["timeout_kw"] = False
                elif json_mode:
                    _FLAGS["json_mode"] = False
                else:
                    return None
                self.mem["llm"] -= 1   # the call never reached the model
                continue
            except Exception as exc:  # noqa: BLE001 - provider errors vary
                text = str(exc).lower()
                if json_mode and ("response_format" in text or "json" in text or "400" in text):
                    _FLAGS["json_mode"] = False   # gateway rejects JSON mode: plain prompts
                    self.mem["llm"] -= 1 if "response_format" in text else 0
                    continue
                return None
            out = parse_json(message_text(msg))
            if out is None:   # a thinking model that spent the token cap thinking: use its draft
                draft = _reasoning_text(msg)
                out = parse_json(draft) if '"intents"' in draft else None
            return out
        return None


def _reasoning_text(msg: Any) -> str:
    for name in ("reasoning_content", "reasoning"):
        val = msg.get(name) if isinstance(msg, dict) else getattr(msg, name, None)
        if isinstance(val, str) and val:
            return val
    extra = getattr(msg, "model_extra", None)
    if isinstance(extra, dict):
        for name in ("reasoning_content", "reasoning"):
            if isinstance(extra.get(name), str):
                return extra[name]
    return ""


def message_text(msg: Any) -> str:
    """The text of a chat reply, whatever shape the client returns (object, dict, string, parts)."""
    if msg is None:
        return ""
    if isinstance(msg, str):
        return msg
    content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
    if isinstance(content, list):   # content parts
        content = "".join(p.get("text", "") if isinstance(p, dict) else str(getattr(p, "text", p))
                          for p in content)
    return content if isinstance(content, str) else ""


# -- JSON parsing -------------------------------------------------------------------------

_WRAPPERS = ("result", "results", "output", "json", "response", "data", "parsed", "answer", "parse")


def _tidy(obj: Any) -> dict[str, Any] | None:
    """Lower-case keys and unwrap {"result": {...}}, so other models' shapes read the same."""
    if not isinstance(obj, dict):
        return None
    obj = {str(k).strip().lower(): v for k, v in obj.items()}
    if "intents" not in obj and "intent" not in obj and len(obj) == 1:
        (key, inner), = obj.items()
        if isinstance(inner, dict) and (key in _WRAPPERS or "intents" in {str(k).lower() for k in inner}):
            return _tidy(inner)
    return obj


def _has_intents(obj: dict[str, Any] | None) -> bool:
    return isinstance(obj, dict) and ("intents" in obj or "intent" in obj)


def parse_json(text: str) -> dict[str, Any] | None:
    """The JSON object in a model reply. Skips thinking text and prose, prefers the object that
    carries "intents", reads single-quoted (Python-style) objects, and repairs a reply cut off
    by the token cap where it can."""
    if not text:
        return None
    text = text.strip()
    text = re.sub(r"<think>.*?</think>", " ", text, flags=re.S | re.I)
    if re.search(r"<think>", text, re.I):   # thinking never closed: look after its last line
        text = text[re.search(r"<think>", text, re.I).end():]
    text = re.sub(r"```(?:json)?", " ", text).strip()
    starts = [m.start() for m in re.finditer(r"\{", text)]
    if not starts:
        return None
    decoder = json.JSONDecoder()
    found: list[dict[str, Any]] = []
    for start in starts[:30]:   # every complete object, ignoring prose around it
        try:
            out, _ = decoder.raw_decode(text[start:])
        except json.JSONDecodeError:
            continue
        out = _tidy(out)
        if out is not None:
            if _has_intents(out):
                return out
            found.append(out)
    body = text[starts[0]:]
    end = body.rfind("}")
    if end >= 0:
        try:
            out = _tidy(json.loads(body[: end + 1]))
            if out is not None:
                return out
        except json.JSONDecodeError:
            pass
        out = _python_literal(body[: end + 1])
        if out is not None:
            return out
    if found:
        return found[0]
    return _tidy(_repair(body))


def _python_literal(body: str) -> dict[str, Any] | None:
    """{'intents': ['track'], 'confirm': True}: a Python dict printed instead of JSON."""
    import ast
    try:
        out = ast.literal_eval(body)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        try:   # JSON with a trailing comma, or true/false/null mixed with single quotes
            fixed = re.sub(r",\s*([}\]])", r"\1", body)
            fixed = re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", fixed)))
            out = ast.literal_eval(fixed)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None
    return _tidy(out)


def _repair(body: str) -> dict[str, Any] | None:
    """Closes a truncated object: cut back to the last complete value, then close brackets."""
    cuts = [i for i, ch in enumerate(body) if ch in ",]}"] + [len(body)]
    for cut in reversed(cuts[-40:]):
        prefix = body[:cut] if body[cut - 1:cut] != "," else body[: cut - 1]
        if cut < len(body) and body[cut] in "]}":
            prefix = body[: cut + 1]
        stack, in_str, esc = [], False, False
        for ch in prefix:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "[{":
                stack.append("]" if ch == "[" else "}")
            elif ch in "]}" and stack:
                stack.pop()
        if in_str:
            continue
        candidate = prefix.rstrip().rstrip(",:") + "".join(reversed(stack))
        try:
            out = json.loads(candidate)
            if isinstance(out, dict):
                return out
        except json.JSONDecodeError:
            continue
    return None
