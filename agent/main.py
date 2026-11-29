"""SuperComp '26 Kinara Store Agent — Entry Point (6-Layer Deterministic Harness).

Strictly Python standard library only. Zero disk I/O. Zero global policy/order caching across
cases or Stage 2 waves: CaseState resets cleanly on turn == 1 or any case_id change.
Wrapped in a top-level exception firewall so run() never crashes and never forfeits a case.
"""

from __future__ import annotations

from typing import Any

from agent.loop_controller import build_fallback_reply, run_agent_loop
from agent.state import CaseState, get_or_create_state
from agent.validators import validate_output

# Single active-case reference strictly for multi-turn continuity within the SAME case_id.
# Wiped completely whenever case["turn"] == 1 or case_id/customer_id changes.
_ACTIVE_STATE: CaseState | None = None


def run(case: dict[str, Any], tools: Any, model: Any) -> dict[str, Any]:
    """Handle one customer turn and return {'reply': str} (+ optional 'products': list[str])."""
    global _ACTIVE_STATE

    state: CaseState | None = None
    messages = case.get("messages") or []
    try:
        state = get_or_create_state(_ACTIVE_STATE, case)
        _ACTIVE_STATE = state
        raw_reply = run_agent_loop(case, state, tools, model)
        out = validate_output(raw_reply, state, messages)
    except Exception:
        # Top-level exception firewall: NEVER crash the container or return 0 from an exception
        fallback_state = state if state is not None else CaseState.from_case(case)
        fallback_text = build_fallback_reply(fallback_state, messages)
        out = validate_output(fallback_text, fallback_state, messages)
        state = fallback_state
    if out.get("products"):
        state.emitted_products = list(out["products"])
    return out
