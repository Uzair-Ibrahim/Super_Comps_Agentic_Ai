"""Dev runner (not judged): run_local.py plus two helpers that save Groq quota.

    python dev/run_dev.py [run_local args...]            cache model responses on disk
    python dev/run_dev.py --offline [run_local args...]  no model at all: every call fails, so the
                                                          agent's keyword fallback is exercised
    python dev/run_dev.py --no-cache [...]               always call the model

Identical requests (same model, messages and settings; temperature is 0) are answered from
dev/.cache/, so re-running unchanged cases costs nothing. Also sets AGENT_TURN_SECONDS from
--turn-seconds so the agent's own deadline matches the local game's.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
CACHE = HERE / "dev" / ".cache"

OFFLINE = "--offline" in sys.argv
NO_CACHE = "--no-cache" in sys.argv
sys.argv = [a for a in sys.argv if a not in ("--offline", "--no-cache")]

if "--turn-seconds" in sys.argv:
    os.environ["AGENT_TURN_SECONDS"] = sys.argv[sys.argv.index("--turn-seconds") + 1]
if OFFLINE:
    os.environ["MODEL_URL"] = "http://offline.invalid/v1"
    os.environ["MODEL_KEY"] = "offline"
    os.environ["MODEL_NAME"] = "offline"

import agent.model as agent_model  # noqa: E402
from openai import OpenAI  # noqa: E402
from openai.types.chat import ChatCompletion  # noqa: E402


class _CachedCompletions:
    def __init__(self, real):
        self.real = real

    def create(self, **body):
        if OFFLINE:
            raise RuntimeError("offline mode: no model")
        keyed = {k: v for k, v in body.items() if k != "timeout"}
        key = hashlib.sha256(json.dumps(keyed, sort_keys=True, default=str).encode()).hexdigest()[:32]
        path = CACHE / f"{key}.json"
        if path.exists() and not NO_CACHE:
            data = json.loads(path.read_text(encoding="utf-8"))
            data.pop("service_tier", None)   # Groq says "on_demand", which the strict model rejects
            return ChatCompletion.model_validate(data)
        resp = self.real.chat.completions.create(**body)
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_text(resp.model_dump_json(), encoding="utf-8")
        return resp


class _CachedChat:
    def __init__(self, real):
        self.completions = _CachedCompletions(real)


class CachedOpenAI:
    def __init__(self, **kwargs):
        self._real = OpenAI(**kwargs)
        self.chat = _CachedChat(self._real)


agent_model.OpenAI = CachedOpenAI  # Model() builds its client from this name

import run_local  # noqa: E402

if __name__ == "__main__":
    run_local.main()
