"""Builds an auto-paraphrased case set (not judged): a bigger model rewrites the customer
messages of the practice and stress cases in other styles, keeping every order number, figure
and product name, so the expected outcome stays the same. Tests wording robustness on exactly
the situations the hidden cases cover.

    python dev/make_paraphrase.py [n_cases] [styles]    e.g.  python dev/make_paraphrase.py 60 terse,urdu
    python dev/harness.py --set para_auto [--llm]

Rewrites are cached in dev/.cache/para/, so re-running is free. Variants that drop or change an
id, number or product name are discarded.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
CONTENT = HERE / "practice_game" / "content"
CACHE = HERE / "dev" / ".cache" / "para"
GEN_MODEL = os.environ.get("PARA_MODEL", "openai/gpt-oss-120b")

STYLES = {
    "terse": "very short and informal, like a quick phone text: lowercase, a typo or two, no greeting",
    "ramble": "longer and chatty: a polite greeting, a sentence of backstory, then the request in the middle",
    "urdu": "Roman Urdu (Urdu written in English letters, the way Pakistanis text), product words may stay English",
    "angry": "frustrated and impatient, a bit rude, with some CAPITALS, but the same request",
}

PROMPT = """Rewrite a customer's message to an online store's support chat in this style: {style}.
Keep EXACTLY: every order number, every number and unit (prices, watts, hours, GB, inches), every product or brand name, and every request, reason and condition in the message (what they want, why, budget, needs). Do not add new requests, facts or numbers. If the message has several requests, keep all of them.
Message: {text}
Answer with JSON only: {{"text": "<rewritten message>"}}"""


def _key(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]


def rewrite(client: httpx.Client, text: str, style: str) -> str | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{_key(GEN_MODEL, style, text)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("text")
    body = {"model": GEN_MODEL, "temperature": 0.7, "max_tokens": 700,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT.format(style=STYLES[style], text=text)}]}
    if "gpt-oss" in GEN_MODEL:
        body.update(reasoning_effort="low", include_reasoning=False)
    elif "qwen" in GEN_MODEL:
        body.update(reasoning_effort="none")
    for attempt in range(6):
        r = client.post("/chat/completions", json=body)
        if r.status_code == 429:
            time.sleep(float(r.headers.get("retry-after", 8)) + 1)
            continue
        if r.status_code != 200:
            print("  gen error", r.status_code, r.text[:200])
            return None
        try:
            out = json.loads(r.json()["choices"][0]["message"]["content"])["text"].strip()
        except (KeyError, ValueError, TypeError, AttributeError):
            return None
        path.write_text(json.dumps({"text": out}, ensure_ascii=False), encoding="utf-8")
        return out
    return None


def _numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in re.findall(r"\d[\d,]*\d|\d", text) if len(n.replace(",", "")) >= 2}


def keeps_facts(original: str, variant: str, names: list[str]) -> bool:
    if not variant or len(variant) > 600:
        return False
    v_low, o_low = variant.lower(), original.lower()
    if not _numbers(original) <= _numbers(variant.replace("k ", "000 ")):
        return False
    return all(n in v_low for n in names if n in o_low)


def main() -> None:
    from agent.model import load_dotenv
    load_dotenv(HERE / ".env")
    n_cases = int(sys.argv[1]) if len(sys.argv) > 1 else 999
    styles = sys.argv[2].split(",") if len(sys.argv) > 2 else ["terse", "urdu"]
    store = CONTENT / "practice" / "store"
    names = sorted({p["name"].lower() for p in json.loads((store / "products.json").read_text(encoding="utf-8"))}
                   | {p["brand"].lower() for p in json.loads((store / "products.json").read_text(encoding="utf-8"))
                      if p.get("brand")}, key=len, reverse=True)
    source = []
    for name in ("practice", "stress"):
        source += json.loads((CONTENT / name / "cases.json").read_text(encoding="utf-8"))
    step = max(1, len(source) // n_cases)
    source = source[::step][:n_cases]
    client = httpx.Client(base_url=os.environ["MODEL_URL"], timeout=90,
                          headers={"Authorization": f"Bearer {os.environ['MODEL_KEY']}"})
    cases, dropped = [], 0
    for c in source:
        for style in styles:
            msgs = []
            for text in c["messages"]:
                v = rewrite(client, text, style)
                if v is None or not keeps_facts(text, v, names):
                    msgs = None
                    break
                msgs.append(v)
            if msgs is None:
                dropped += 1
                continue
            new = json.loads(json.dumps(c))
            new["id"] = f"{c['id']}~{style}"
            new["messages"] = msgs
            if style == "urdu":
                new["language"] = "roman-urdu"
            cases.append(new)
        print(f"  {c['id']}: {len(cases)} kept, {dropped} dropped", flush=True)
    folder = CONTENT / os.environ.get("PARA_OUT", "para_auto")
    if folder.exists():
        shutil.rmtree(folder)
    shutil.copytree(store, folder / "store")
    (folder / "cases.json").write_text(json.dumps(cases, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{folder.name}: {len(cases)} cases ({dropped} variants dropped for losing a fact)")


if __name__ == "__main__":
    main()
