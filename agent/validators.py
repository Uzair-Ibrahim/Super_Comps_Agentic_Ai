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
from dataclasses import dataclass, field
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


# -- Deterministic bilingual product-constraint filter (EN + Roman Urdu) ---------------
# Parses ONLY explicit customer-stated constraints. Brand exclusions are free-text tokens that
# are later matched against each candidate's own brand / leading name token, so no brand names
# are ever hard-coded here.

_NUM = r"(\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?)"
_MULT = r"\s*(k\b|thousand\b|hazaa?r\b|hzar\b|lakh\b|lac\b)?"
_CUR = r"(?:rs\.?|pkr|rupees?|rupay\w*)"
_NOT_UNIT = (
    r"(?!\s*(?:kg|g\b|gb|tb|mah|w\b|watts?\b|inch|in\b|\"|cm|mm|m\b|months?|years?|yrs?|hours?|"
    r"hrs?|days?|din\b|mahin\w*|saal|sal\b|%|cups?|lit(?:re|er)s?|l\b|fps|mp\b|hz|ram|storage))"
)
_MAX_PRICE_EN_RE = re.compile(
    r"(?i)\b(?:under|below|less\s+than|cheaper\s+than|max(?:imum)?|within|up\s*to|upto|"
    r"not\s+more\s+than|no\s+more\s+than|at\s+most|budget(?:\s+(?:of|is|hai))?:?)\s*(?:of\s+)?"
    rf"({_CUR})?\s*{_NUM}{_MULT}\s*({_CUR})?{_NOT_UNIT}"
)
_MAX_PRICE_UR_RE = re.compile(
    rf"(?i)({_CUR})?\s*{_NUM}{_MULT}\s*({_CUR})?\s*"
    r"(?:ke\s+andar|ke\s+under|tak\b|se\s+kam|se\s+neeche|se\s+zyada\s+nahi|max\b)"
)
_MIN_PRICE_EN_RE = re.compile(
    r"(?i)\b(?:above|over|more\s+than|at\s+least|minimum|min\.?|starting\s+(?:from|at))\s*"
    rf"({_CUR})?\s*{_NUM}{_MULT}\s*({_CUR})?{_NOT_UNIT}"
)
_MIN_PRICE_UR_RE = re.compile(
    rf"(?i)({_CUR})?\s*{_NUM}{_MULT}\s*({_CUR})?\s*se\s+(?:zyada|ziada|upar|oopar)\b(?!\s+nahi)"
)
_BETWEEN_PRICE_RE = re.compile(
    rf"(?i)\bbetween\s*({_CUR})?\s*{_NUM}{_MULT}\s*(?:and|to|-)\s*({_CUR})?\s*{_NUM}{_MULT}{_NOT_UNIT}"
)

_BRAND_EXCLUDE_EN_RE = re.compile(
    r"(?i)\b(?:not\s+(?:from\s+)?(?:the\s+)?(?:brand\s+)?|no\s+(?:brand\s+)?|except\s+(?:for\s+)?|"
    r"avoid(?:ing)?\s+|exclud(?:e|ing)\s+|other\s+than\s+|anything\s+but\s+|apart\s+from\s+|"
    r"instead\s+of\s+|but\s+not\s+)"
    r"([a-z][\w\-]*(?:\s*(?:,|/|\bor\b|\band\b|\bnor\b)\s*[a-z][\w\-]*){0,3})"
)
_BRAND_EXCLUDE_UR_RE = re.compile(
    r"(?i)\b([a-z][\w\-]*)\s+(?:ke\s+(?:ilawa|alawa|siwa)|(?:brand|company)\s+(?:ka\s+|ki\s+)?nahi|"
    r"(?:wala|wali|wale)\s+nahi|nahi\s+chahiye)"
)
# "nothing above Rs X", "can't go above Rs X", "not over Rs X" => maximum, not minimum
_NEGATED_MIN_CUE_RE = re.compile(
    r"(?i)(?:\bnothing|\bnot|\bno|n't|\bnever|\bwithout|\bnahi)\s+(?:\w+\s+){0,2}$"
)
_BRAND_TOKEN_STOPWORDS = frozenset({
    "a", "an", "the", "it", "this", "that", "one", "any", "more", "than", "too", "very", "so",
    "from", "brand", "final", "clearance", "sale", "item", "items", "product", "products",
    "cheap", "expensive", "costly", "used", "refurbished", "need", "want", "chahiye", "mujhe",
    "koi", "bhi", "hai", "ho", "is", "ka", "ki", "ke", "warranty", "returns", "return",
    "refund", "replacement", "ab", "abhi", "ya", "on", "off", "yaad", "zaroorat", "istemal",
})

_NO_FINAL_SALE_RE = re.compile(
    r"(?i)(\b(?:not|no|non|never|without|exclud\w*|avoid\w*)\s*[\-\s]?(?:a\s+|an\s+|any\s+)?"
    r"(?:clearance|final[\s\-]?sale)\b|"
    r"\b(?:clearance|final[\s\-]?sale)\s+(?:wala\s+|wali\s+|item\s+|product\s+)?nahi\b|"
    r"\breturnable\b)"
)
_WARRANTY_UNIT = r"(months?|mahine|mahina|mah|years?|yrs?|saal|sal)\b"
_MIN_WARRANTY_RES = (
    re.compile(
        rf"(?i)\b(?:at\s*least|atleast|minimum|min\.?|kam\s+se\s+kam)\s*(\d{{1,2}})\s*[\-\s]?{_WARRANTY_UNIT}"
        r"[^.!?\n]{0,25}?\b(?:warranty|guarantee)"
    ),
    re.compile(
        r"(?i)\b(?:warranty|guarantee)\s+(?:of\s+|period\s+of\s+)?(?:at\s*least|atleast|minimum|min\.?|"
        rf"kam\s+se\s+kam)\s*(\d{{1,2}})\s*[\-\s]?{_WARRANTY_UNIT}"
    ),
    re.compile(
        rf"(?i)\b(\d{{1,2}})\s*\+?\s*[\-\s]?{_WARRANTY_UNIT}\s*(?:or\s+more\s+|\+\s*|ki\s+|ka\s+|of\s+)?"
        r"(?:warranty|guarantee)"
    ),
)


@dataclass(frozen=True)
class ProductConstraints:
    """Explicit customer constraints parsed from the whole conversation (later turns refine)."""

    max_price: float | None = None
    min_price: float | None = None
    excluded_brands: frozenset[str] = field(default_factory=frozenset)
    no_final_sale: bool = False
    min_warranty_months: int | None = None

    def needs_details(self) -> bool:
        """True when verifying requires fields only get_product returns (brand/warranty/final_sale)."""
        return bool(self.excluded_brands or self.no_final_sale or self.min_warranty_months)

    def is_empty(self) -> bool:
        return (
            self.max_price is None
            and self.min_price is None
            and not self.needs_details()
        )


def _price_value(cur_a: str | None, num: str, mult: str | None, cur_b: str | None) -> float | None:
    try:
        value = float(num.replace(",", ""))
    except ValueError:
        return None
    m = (mult or "").lower()
    if m in ("k", "thousand", "hazar", "hazaar", "hzar"):
        value *= 1000
    elif m in ("lakh", "lac"):
        value *= 100000
    # Bare numbers only count as prices when clearly monetary (currency, multiplier, or >= 500)
    if not (cur_a or cur_b or m) and value < 500:
        return None
    return value


def _warranty_months(num: str, unit: str) -> int:
    n = int(num)
    return n * 12 if unit.lower().startswith(("y", "s")) else n


def parse_product_constraints(messages: list[dict[str, Any]] | None) -> ProductConstraints:
    """Parse explicit price / brand-exclusion / non-final-sale / min-warranty constraints."""
    max_price: float | None = None
    min_price: float | None = None
    excluded: set[str] = set()
    no_final_sale = False
    min_warranty: int | None = None

    for msg in messages or []:
        if msg.get("role") != "customer":
            continue
        text = str(msg.get("text", "")).replace("’", "'")

        for m in _BETWEEN_PRICE_RE.finditer(text):
            lo = _price_value(m.group(1), m.group(2), m.group(3), None)
            hi = _price_value(m.group(4), m.group(5), m.group(6), None)
            if lo is not None and hi is not None and lo <= hi:
                min_price, max_price = lo, hi
        for rx in (_MAX_PRICE_EN_RE, _MAX_PRICE_UR_RE):
            for m in rx.finditer(text):
                val = _price_value(m.group(1), m.group(2), m.group(3), m.group(4))
                if val is not None:
                    max_price = val
        for rx in (_MIN_PRICE_EN_RE, _MIN_PRICE_UR_RE):
            for m in rx.finditer(text):
                # Minimum prices need an explicit currency/multiplier (avoid "at least 12 months")
                if not (m.group(1) or m.group(3) or m.group(4)):
                    continue
                val = _price_value(m.group(1), m.group(2), m.group(3), m.group(4))
                if val is None:
                    continue
                if rx is _MIN_PRICE_EN_RE and _NEGATED_MIN_CUE_RE.search(text[max(0, m.start() - 30): m.start()]):
                    max_price = val
                else:
                    min_price = val

        for m in _BRAND_EXCLUDE_EN_RE.finditer(text):
            for tok in re.split(r"\s*(?:,|/|\bor\b|\band\b|\bnor\b)\s*", m.group(1), flags=re.I):
                norm = _norm_alnum(tok)
                if len(norm) >= 2 and norm not in _BRAND_TOKEN_STOPWORDS:
                    excluded.add(norm)
        for m in _BRAND_EXCLUDE_UR_RE.finditer(text):
            norm = _norm_alnum(m.group(1))
            if len(norm) >= 2 and norm not in _BRAND_TOKEN_STOPWORDS:
                excluded.add(norm)

        if _NO_FINAL_SALE_RE.search(text):
            no_final_sale = True

        for rx in _MIN_WARRANTY_RES:
            for m in rx.finditer(text):
                months = _warranty_months(m.group(1), m.group(2))
                if months > 0:
                    min_warranty = max(min_warranty or 0, months)

    if max_price is not None and min_price is not None and min_price > max_price:
        min_price = None
    return ProductConstraints(
        max_price=max_price,
        min_price=min_price,
        excluded_brands=frozenset(excluded),
        no_final_sale=no_final_sale,
        min_warranty_months=min_warranty,
    )


def _to_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    m = re.search(r"\d+(?:\.\d+)?", str(value))
    return float(m.group(0)) if m else None


def _port_families(value: Any) -> set[str]:
    vals = value if isinstance(value, (list, tuple, set)) else [value]
    fams: set[str] = set()
    for v in vals:
        s = str(v or "").lower()
        if not s:
            continue
        if "micro" in s:
            fams.add("micro-usb")
        elif re.search(r"usb[\s\-]?c|type[\s\-]?c", s):
            fams.add("usb-c")
        elif "lightning" in s:
            fams.add("lightning")
    return fams


def _device_port_families(specs: dict[str, Any]) -> set[str]:
    fams: set[str] = set()
    for key in ("connector", "charging_port", "port", "charging_connector"):
        if key in specs:
            fams |= _port_families(specs[key])
    if not fams and isinstance(specs.get("usb_c_charging"), bool):
        fams.add("usb-c" if specs["usb_c_charging"] else "non-usb-c")
    return fams


def _device_screen_in(specs: dict[str, Any]) -> float | None:
    for key in ("screen_in", "screen_size_in", "display_in", "screen_inches", "screen_size"):
        if key in specs:
            return _to_float(specs[key])
    return None


def _accessory_max_screen_in(specs: dict[str, Any]) -> float | None:
    for key, val in specs.items():
        k = key.lower()
        if "screen" in k and any(t in k for t in ("fit", "max", "up_to", "upto")):
            return _to_float(val)
    return None


def _device_min_watts(specs: dict[str, Any]) -> float | None:
    for key, val in specs.items():
        k = key.lower()
        if "min" in k and ("watt" in k or k.endswith("_w")):
            return _to_float(val)
    return None


def _accessory_watts(specs: dict[str, Any]) -> float | None:
    for key in ("output_w", "wattage", "watts", "power_w", "output_watts", "max_output_w"):
        if key in specs:
            return _to_float(specs[key])
    return None


def compatibility_violation(product: dict[str, Any], bought: dict[str, Any] | None) -> str | None:
    """Return a reason if a fully-fetched accessory is incompatible with the customer's bought device."""
    if not bought or not product.get("full_fetched"):
        return None
    cand = product.get("specs") or {}
    dev = bought.get("specs") or {}
    if not isinstance(cand, dict) or not isinstance(dev, dict):
        return None

    dev_screen = _device_screen_in(dev)
    max_screen = _accessory_max_screen_in(cand)
    if dev_screen is not None and max_screen is not None and max_screen + 0.05 < dev_screen:
        return "screen_size"

    dev_ports = _device_port_families(dev)
    cand_ports: set[str] = set()
    for key in ("connector", "charging_port", "port", "plug"):
        if key in cand:
            cand_ports |= _port_families(cand[key])
    if dev_ports and cand_ports and not (dev_ports & cand_ports):
        return "connector"

    min_w = _device_min_watts(dev)
    cand_w = _accessory_watts(cand)
    if min_w is not None and cand_w is not None and cand_w + 0.01 < min_w:
        return "wattage"

    compat = cand.get("compatible_with")
    dev_name = str(bought.get("name") or "").strip().lower()
    if isinstance(compat, (list, tuple)) and compat and dev_name:
        for entry in compat:
            e = str(entry).strip().lower()
            if not e:
                continue
            if e in dev_name or dev_name in e:
                return None
            if dev_ports and (_port_families(e) & dev_ports):
                return None
        return "compatible_with"
    return None


def constraint_violation(
    product: dict[str, Any],
    constraints: ProductConstraints,
    bought: dict[str, Any] | None = None,
) -> str | None:
    """Return the first KNOWN violated constraint for a product record (unknown fields pass)."""
    price = _to_float(product.get("price"))
    if price is not None:
        if constraints.max_price is not None and price > constraints.max_price + 0.5:
            return "max_price"
        if constraints.min_price is not None and price + 0.5 < constraints.min_price:
            return "min_price"

    if constraints.excluded_brands:
        brand = _norm_alnum(str(product.get("brand") or ""))
        name_tokens = _norm_alnum(str(product.get("name") or "")).split()
        lead = name_tokens[0] if name_tokens else ""
        for tok in constraints.excluded_brands:
            if (brand and (tok == brand or tok == brand.replace(" ", ""))) or (lead and tok == lead):
                return "excluded_brand"

    if constraints.no_final_sale and product.get("final_sale") is True:
        return "final_sale"

    if constraints.min_warranty_months and product.get("full_fetched"):
        wm = _to_float(product.get("warranty_months"))
        if wm is not None and wm < constraints.min_warranty_months:
            return "warranty"

    return compatibility_violation(product, bought)


def is_recommendable(
    pid: str,
    state: CaseState,
    constraints: ProductConstraints | None = None,
) -> bool:
    """Verified in stock, not the customer's own bought device, and no known constraint violation."""
    if pid in getattr(state, "bought_product_ids", set()):
        return False
    if not _is_verified_in_stock(pid, state):
        return False
    if constraints is None:
        return compatibility_violation(state.verified_products[pid], state.bought_device_specs) is None
    return constraint_violation(state.verified_products[pid], constraints, state.bought_device_specs) is None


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
    bought = getattr(state, "bought_product_ids", set())
    for pid in _PRODUCT_ID_RE.findall(reply):
        up = pid.upper()
        if up in bought:
            continue
        if _is_verified_in_stock(up, state) and up not in found:
            found.append(up)
    if found:
        return found[:MAX_PRODUCTS]

    # 2. Exact verified in-stock product names mentioned in reply (order by appearance)
    reply_norm = f" {_norm_alnum(reply)} "
    candidates: list[tuple[int, int, str]] = []
    for pid, prod in state.verified_products.items():
        if pid in bought or not _is_verified_in_stock(pid, state):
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
    messages: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Precision-first product filter: advice-only, verified in-stock, deduplicated, <= 3,
    never the customer's own bought device, and never violating an explicit customer constraint."""
    # Only emit products on genuine product-advice interactions (prevents returns get_product leak)
    if not state.search_performed:
        return []

    raw_list = list(candidate_ids)
    if not raw_list and not had_header:
        raw_list = _extract_products_from_reply_text(reply, state)

    constraints = parse_product_constraints(messages) if messages else None
    verified: list[str] = []
    for raw_pid in raw_list:
        pid = str(raw_pid).strip().upper()
        if pid in verified:
            continue
        if is_recommendable(pid, state, constraints):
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
        messages=messages,
    )

    out: dict[str, Any] = {"reply": clean_reply}
    if products:
        out["products"] = products
    return out
