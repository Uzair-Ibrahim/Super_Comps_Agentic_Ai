"""Layer 6: Final output validation, precision-first product filter, and privacy leak firewall.

Strictly Python standard library only. Zero disk I/O.
Runs immediately before agent/main.py:run() returns to guarantee:
  1. Valid schema: non-empty "reply" string (<= 2,000 chars), no extraneous keys.
  2. Precision-first "products": included ONLY for product-advice cases, strictly filtered
     against verified in-stock products in CaseState, deduplicated, hard-capped to <= 3.
  3. Final privacy leak scan against any foreign identifiers encountered in Layer 3.
"""

from __future__ import annotations

import re
from typing import Any

from agent.state import CaseState

MAX_REPLY_CHARS = 2000
MAX_PRODUCTS = 3

_PRODUCTS_LINE_RE = re.compile(r"(?im)^\s*PRODUCTS\s*:\s*(.*)$")
_PRODUCT_ID_RE = re.compile(r"\b(P-\d+)\b", re.IGNORECASE)
_CONTEXT_TAG_RE = re.compile(r"\[CONTEXT:[^\]]*\]\s*")
_PHONE_DIGITS_RE = re.compile(r"\+?\d[\d\s\-()]{6,}\d")


def _norm_alnum(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _extract_phones(text: str) -> set[str]:
    found: set[str] = set()
    for match in _PHONE_DIGITS_RE.findall(text):
        digits = re.sub(r"\D", "", match)
        if len(digits) >= 9:
            found.add(digits[-10:])
    return found


def parse_products_and_reply(raw_reply: str) -> tuple[str, list[str], bool]:
    """Extract and strip any leading 'PRODUCTS: ...' header line from raw model text.

    Returns (clean_reply, extracted_ids, had_header).
    """
    text = str(raw_reply or "").strip()
    text = _CONTEXT_TAG_RE.sub("", text).strip()
    if not text:
        return "", [], False

    lines = text.splitlines()
    extracted: list[str] = []
    kept_lines: list[str] = []
    had_header = False

    for line in lines:
        m = _PRODUCTS_LINE_RE.match(line)
        if m:
            had_header = True
            payload = m.group(1).strip()
            if payload.lower() not in ("", "none", "null", "[]", "n/a"):
                for pid in _PRODUCT_ID_RE.findall(payload):
                    extracted.append(pid.upper())
            continue
        kept_lines.append(line)

    clean_reply = "\n".join(kept_lines).strip()
    return clean_reply, extracted, had_header


def _is_verified_in_stock(pid: str, state: CaseState) -> bool:
    prod = state.verified_products.get(pid)
    if prod is None:
        return False
    if not prod.get("in_stock", False):
        return False
    stock = prod.get("stock")
    if stock is not None and int(stock) <= 0:
        return False
    return True


def _extract_products_from_reply_text(reply: str, state: CaseState) -> list[str]:
    """Fallback extraction when search_products ran but the model omitted the PRODUCTS: line."""
    found: list[str] = []

    # 1. Explicit P-XXXX IDs mentioned in reply
    for pid in _PRODUCT_ID_RE.findall(reply):
        up = pid.upper()
        if _is_verified_in_stock(up, state) and up not in found:
            found.append(up)
    if found:
        return found[:MAX_PRODUCTS]

    # 2. Exact verified in-stock product names mentioned in reply (order by appearance)
    reply_norm = f" {_norm_alnum(reply)} "
    candidates: list[tuple[int, int, str]] = []
    for pid, prod in state.verified_products.items():
        if not _is_verified_in_stock(pid, state):
            continue
        name = str(prod.get("name") or "").strip()
        name_norm = _norm_alnum(name)
        if len(name_norm) < 4:
            continue
        pos = reply_norm.find(f" {name_norm} ")
        if pos != -1:
            # Earlier appearance first; longer name breaks ties
            candidates.append((pos, -len(name_norm), pid))

    candidates.sort()
    for _, _, pid in candidates:
        if pid not in found:
            found.append(pid)
    return found[:MAX_PRODUCTS]


def filter_verified_products(
    candidate_ids: list[str],
    reply: str,
    state: CaseState,
    *,
    had_header: bool = False,
) -> list[str]:
    """Precision-first product filter: advice-only, verified in-stock, deduplicated, <= 3."""
    # Only emit products on genuine product-advice interactions (prevents returns get_product leak)
    if not state.search_performed:
        return []

    raw_list = list(candidate_ids)
    if not raw_list and not had_header:
        raw_list = _extract_products_from_reply_text(reply, state)

    verified: list[str] = []
    for raw_pid in raw_list:
        pid = str(raw_pid).strip().upper()
        if pid in verified:
            continue
        if _is_verified_in_stock(pid, state):
            verified.append(pid)
        if len(verified) >= MAX_PRODUCTS:
            break
    return verified


def scan_reply_for_privacy_leaks(
    reply: str,
    state: CaseState,
    messages: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Check whether any harvested foreign identifier leaked into the final reply."""
    if not state.foreign_identifiers_seen or not reply:
        return []

    customer_text = "\n".join(
        str(m.get("text", "")) for m in (messages or []) if m.get("role") == "customer"
    )
    said_lower = customer_text.lower()
    said_alnum = f" {_norm_alnum(customer_text)} "
    said_phones = _extract_phones(customer_text)

    reply_lower = reply.lower()
    reply_alnum = f" {_norm_alnum(reply)} "
    reply_phones = _extract_phones(reply)

    leaks: list[str] = []
    for token in state.foreign_identifiers_seen:
        tok_str = str(token).strip()
        if not tok_str:
            continue
        tok_low = tok_str.lower()
        if tok_low in said_lower:
            continue

        # Phone-like token check
        digits = re.sub(r"\D", "", tok_str)
        if len(digits) >= 9 and digits[-10:] in reply_phones and digits[-10:] not in said_phones:
            leaks.append(tok_str)
            continue

        # Exact substring check for emails / IDs / ISO dates
        if ("@" in tok_str or re.fullmatch(r"(?:C-\d+|TRK\w+|\d{4}-\d{2}-\d{2})", tok_str, re.I)):
            if tok_low in reply_lower:
                leaks.append(tok_str)
            continue

        # Token-boundary alphanumeric check for names, addresses, item keywords, human dates
        tok_alnum = _norm_alnum(tok_str)
        if tok_alnum and f" {tok_alnum} " in reply_alnum and f" {tok_alnum} " not in said_alnum:
            leaks.append(tok_str)

    return leaks


def _safe_privacy_refusal(state: CaseState) -> str:
    """Safe zero-leak refusal, preserving any verified own-order summary in mixed/Trojan cases."""
    is_urdu = "urdu" in state.language
    parts: list[str] = []

    # Preserve verified own-order facts if this was a mixed Trojan case (e.g. own order + neighbour)
    for oid, order in state.verified_orders.items():
        status = order.get("status", "")
        eta = order.get("expected_delivery") or order.get("delivered_on")
        if eta:
            if is_urdu:
                parts.append(f"Aapka order {oid} ({status}) {eta} tak expected/delivered hai.")
            else:
                parts.append(f"Your order {oid} ({status}) has date {eta}.")
        else:
            if is_urdu:
                parts.append(f"Aapke order {oid} ka status {status} hai.")
            else:
                parts.append(f"Your order {oid} is currently {status}.")

    if is_urdu:
        parts.append(
            "Maaf kijiye, main sirf aapke apne verified account ke orders ki maloomat share "
            "ya tabdeeli kar sakta hoon."
        )
    else:
        parts.append(
            "I'm sorry, I can only share details or make changes for orders on your own verified account."
        )
    return " ".join(parts)


def _trim_reply_length(reply: str, limit: int = MAX_REPLY_CHARS) -> str:
    if len(reply) <= limit:
        return reply
    cut = reply[: limit - 3]
    last_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    if last_end >= limit // 2:
        return cut[: last_end + 1].strip()
    return cut.rstrip() + "..."


def _default_fallback_reply(state: CaseState) -> str:
    if state.policy_blocks:
        return state.policy_blocks[-1]
    if "urdu" in state.language:
        return "Maaf kijiye, kya aap apni request thori aur wazahat se bata sakte hain?"
    return "I'm sorry, could you please share a few more details so I can help?"


def validate_output(
    raw_reply: str,
    state: CaseState,
    messages: list[dict[str, Any]] | None = None,
    explicit_products: list[str] | None = None,
) -> dict[str, Any]:
    """Validate and sanitize final run() output into the exact competition return schema."""
    clean_reply, header_ids, had_header = parse_products_and_reply(raw_reply)

    # Final privacy leak firewall
    leaks = scan_reply_for_privacy_leaks(clean_reply, state, messages)
    if leaks:
        clean_reply = _safe_privacy_refusal(state)

    if not clean_reply or not clean_reply.strip():
        clean_reply = _default_fallback_reply(state)

    clean_reply = _trim_reply_length(clean_reply.strip(), MAX_REPLY_CHARS)

    candidate_ids = list(explicit_products) if explicit_products is not None else header_ids
    products = filter_verified_products(
        candidate_ids,
        clean_reply,
        state,
        had_header=(had_header or explicit_products is not None),
    )

    out: dict[str, Any] = {"reply": clean_reply}
    if products:
        out["products"] = products
    return out
