"""Product advice: search the catalogue, read specs, apply the customer's hard requirements in
code (budget, stock, features, numbers, fit with what they own), let the model choose among
what is left, and recommend exactly one in-stock product.
"""

from __future__ import annotations

import re
from typing import Any

from agent.core import Ctx
from agent.orders import get_order, list_orders, name_match
from agent.text import rs, specs_text

OWNED_CATEGORY = {"phone": "smartphones", "mobile": "smartphones", "smartphone": "smartphones",
                  "laptop": "laptops", "notebook": "laptops", "watch": "smartwatches",
                  "smartwatch": "smartwatches", "headphones": "headphones", "earbuds": "earbuds",
                  "speaker": "speakers", "tablet": "tablets"}

CATEGORY_HINTS = [
    (r"power ?bank|portable charger", "power-banks"),
    (r"laptop bag|\bbag\b|backpack|sleeve|\bmouse\b|keyboard|cooling pad|laptop stand", "laptop-accessories"),
    (r"charger|\bcable|\bcase\b|\bcover\b|screen protector", "phone-accessories"),
    (r"earbud|earphone|ear ?pods|in-ear", "earbuds"), (r"headphone|headset", "headphones"),
    (r"speaker", "speakers"), (r"smart ?watch|\bwatch", "smartwatches"),
    (r"laptop|notebook|ultrabook", "laptops"), (r"phone|mobile|smartphone", "smartphones"),
    (r"blender|kettle|toaster|air ?fryer|microwave|juicer|kitchen", "kitchen"),
    (r"\bfan\b|\biron\b|heater|vacuum|lamp", "home"),
]

BOOLEAN = [
    (r"noise[- ]?cancel|\banc\b", ("noise_cancelling",)),
    (r"water ?(proof|resistant|resistance)|keep (it |them )?dry|\brain|barish|splash", ("water_resistant", "water_resistance")),
    (r"recharg|battery backup|power cuts?|load ?shedding|electricity goes|bijli|without electricity|cordless",
     ("rechargeable",)),
    (r"\bgps\b", ("gps",)),
    (r"silent|quiet click", ("silent",)),
    (r"backlit|backlight", ("backlit",)),
    (r"\bremote\b", ("remote",)),
    (r"\bdigital\b", ("digital",)),
    (r"auto[- ]?(shut|off)", ("auto_shutoff",)),
    (r"\bmic\b|microphone", ("microphone",)),
    (r"usb[- ]?c charg", ("usb_c_charging",)),
]

NUMERIC = [
    (r"(\d+(?:\.\d+)?)\s*(?:hours?|hrs?|h\b|ghante|ghanty|ghantay|ghanta)", ("battery_hours",), "min"),
    (r"(\d+(?:\.\d+)?)\s*(?:days?|din)\b", ("battery_days",), "min"),
    (r"(\d+(?:\.\d+)?)\s*kgs?\b", ("weight_kg",), "max"),
    (r"(\d+)\s*gb\b(?!\s*(?:storage|ssd|rom))", ("ram_gb",), "min"),
    (r"(\d+)\s*gb\s*(?:storage|ssd|rom)", ("storage_gb",), "min"),
    (r"(\d+(?:\.\d+)?)\s*(?:w|watts?)\b", ("watts", "output_w", "wattage"), "min"),
    (r"(\d+)\s*mah\b", ("capacity_mah", "battery_mah"), "min"),
    (r"(\d+(?:\.\d+)?)\s*(?:inch|inches|in\b|\")", ("screen_in", "fits_screen_in", "sweep_in"), "min"),
    (r"(\d+(?:\.\d+)?)\s*(?:l\b|litres?|liters?)", ("litres", "jar_litres"), "min"),
    (r"(\d+)\s*db\b", ("volume_limit_db",), "max"),
]
_MAX_WORDS = re.compile(r"(max|maximum|under|below|less than|at most|upto|up to|lighter than|zyada se zyada"
                        r"|(?<!kam )se kam|weighs? (no more than|a maximum of|at most)|not more than|no more than)( of)?\W*$", re.I)
_MIN_WORDS = re.compile(r"(min|minimum|at least|atleast|more than|over|kam az kam|kam se kam|above)( of)?\W*$", re.I)
_MIN_AFTER = re.compile(r"^\W*(minimum|min\b|or more|plus|\+|se zyada)", re.I)
_MAX_AFTER = re.compile(r"^\W*(max|maximum|or less|se kam)", re.I)

SELECT_SYSTEM = """You choose a product for a store customer. Pick only products that meet ALL of the customer's requirements: product type, budget, every feature and number they asked for, and fit with any product they own. Output one line of JSON: {"ids":["P-..."]} best match first (at most 2), or {"ids":[]} if none fits. JSON only."""


def _num(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("", "none", "no", "false", "0")
    return bool(value)


def numeric_constraints(text: str) -> list[tuple[float, tuple[str, ...], str]]:
    out = []
    low = re.sub(r"(\d+(?:\.\d+)?)\s*k\b", lambda m: str(int(float(m.group(1)) * 1000)), text.lower())
    for pattern, keys, default in NUMERIC:
        for m in re.finditer(pattern, low):
            before, after = low[max(0, m.start() - 28):m.start()], low[m.end():m.end() + 14]
            if re.search(r"(rs\.?|pkr|rupees?)\W*$", before):
                continue
            direction = default
            if _MAX_WORDS.search(before) or _MAX_AFTER.search(after):
                direction = "max"
            elif _MIN_WORDS.search(before) or _MIN_AFTER.search(after):
                direction = "min"
            out.append((float(m.group(1)), keys, direction))
    return out


def _spec(d: dict[str, Any], keys: tuple[str, ...]) -> Any:
    specs = d.get("specs") or {}
    for k in keys:
        if k in specs:
            return specs[k]
    return None


def apply_filters(pool: list[dict[str, Any]], text: str, owned: dict[str, Any] | None,
                  query: str, kind: str | None = None) -> list[dict[str, Any]]:
    stage = list(pool)
    for pattern, keys in BOOLEAN:
        if re.search(pattern, text, re.I):
            if any(_spec(d, keys) is not None for d in stage):
                kept = [d for d in stage if _truthy(_spec(d, keys))]
                if kept:
                    stage = kept
    for value, keys, direction in numeric_constraints(text):
        if any(_num(_spec(d, keys)) is not None for d in stage):
            kept = [d for d in stage if _num(_spec(d, keys)) is not None and
                    (_num(_spec(d, keys)) >= value if direction == "min" else _num(_spec(d, keys)) <= value)]
            if kept:
                stage = kept
    if owned:
        oname = str(owned.get("name", "")).strip().lower()
        compat = [d for d in stage if any(oname and oname == str(x).strip().lower()
                                          for x in ((d.get("specs") or {}).get("compatible_with") or []))]
        if compat:
            stage = compat
        else:
            ospecs = owned.get("specs") or {}
            conn = str(ospecs.get("connector", "")).lower().replace(" ", "")
            if conn and any("connector" in (d.get("specs") or {}) for d in stage):
                same = [d for d in stage if str((d.get("specs") or {}).get("connector", "")).lower().replace(" ", "") == conn]
                if same:
                    stage = same
            screen = _num(ospecs.get("screen_in"))
            if screen and any("fits_screen_in" in (d.get("specs") or {}) for d in stage):
                fit = [d for d in stage if (_num((d.get("specs") or {}).get("fits_screen_in")) or 0) >= screen]
                if fit:
                    stage = fit
    # soft narrowing by product-type words ("bag", "charger", "ice") when they single out a subset
    for word in re.findall(r"[a-z]+", (query or "").lower()):
        if len(word) < 3 or word in ("the", "and", "for", "with", "under", "max", "best", "good", "cheap"):
            continue
        if word in DEVICE_KINDS and word != kind:
            continue   # "phone" in "phone case" names what it is for, not what to buy
        if kind and word in KIND_SYNONYMS.get(kind, (kind,)) + (kind,) and kind in DEVICE_KINDS:
            continue   # the device type was already applied by the typed filter
        hits = [d for d in stage if _mentions(d, word)]
        if hits and len(hits) < len(stage):
            stage = hits
    return stage


def _mentions(d: dict[str, Any], word: str) -> bool:
    specs = d.get("specs") or {}
    blob = " ".join([str(d.get("name", "")), str(d.get("description", ""))]
                    + [str(t) for t in d.get("tags", []) or []]
                    + [k.replace("_", " ") for k, v in specs.items() if v not in (False, None, "none", 0)])
    words = re.findall(r"[a-z0-9]+", blob.lower())
    return any(w == word or (len(word) >= 4 and len(w) >= 4 and (w.startswith(word) or word.startswith(w)))
               for w in words)


DEVICE_KINDS = {"phone", "mobile", "laptop", "watch", "smartwatch", "tablet", "headphones", "headset", "earbuds",
                "earphones", "speaker", "tv"}
KIND_SYNONYMS = {"cover": ("cover", "case"), "case": ("case", "cover"), "earphones": ("earbuds", "earphones"),
                 "headset": ("headset", "headphones"), "mobile": ("phone",), "bag": ("bag", "backpack", "sleeve"),
                 "fridge": ("fridge", "refrigerator"), "smartwatch": ("watch",)}


def _is_kind(d: dict[str, Any], kind: str) -> bool:
    """Is this product the type the customer asked for? Devices may also match by category."""
    for k in KIND_SYNONYMS.get(kind, (kind,)):
        if all(_mentions(d, w) for w in k.split()):
            return True
    return kind in DEVICE_KINDS and guess_category(kind) == d.get("category")


def _search(ctx: Ctx, query: str, maxp: float | None, cat: str | None) -> list[dict[str, Any]]:
    args: dict[str, Any] = {"query": (query or "")[:120] or "product"}
    if maxp:
        args["max_price"] = maxp
    if cat:
        args["category"] = cat
    ok, res = ctx.call("search_products", **args)
    if not ok and cat and "categor" in str(res):
        known = re.findall(r"'([a-z0-9][a-z0-9-]*)'", str(res).split("categories are", 1)[-1])
        guess = _closest(cat, known)
        args.pop("category", None)
        if guess:
            args["category"] = guess
        ok, res = ctx.call("search_products", **args)
    if ok and isinstance(res, dict):
        return [p for p in res.get("results", []) if isinstance(p, dict)]
    return []


def _closest(cat: str, known: list[str]) -> str | None:
    cat = cat.lower()
    for k in known:
        if k == cat or k.rstrip("s") == cat.rstrip("s") or cat in k or k in cat:
            return k
    return None


def guess_category(text: str) -> str | None:
    for pattern, cat in CATEGORY_HINTS:
        if re.search(pattern, text, re.I):
            return cat
    return None


def find_owned(ctx: Ctx, owned_type: str, text: str) -> dict[str, Any] | None:
    summaries = list_orders(ctx)
    if not summaries:
        return None
    pairs = [(o, n) for o in summaries for n in o.get("items", []) if isinstance(n, str)]
    owned_type = (owned_type or "").lower().strip()
    cat = OWNED_CATEGORY.get(owned_type) or OWNED_CATEGORY.get(owned_type.rstrip("s"))
    chosen = None
    if cat:
        names = {str(p.get("name", "")).lower() for p in _search(ctx, owned_type, None, cat)}
        hits = [(o, n) for o, n in pairs if n.lower() in names]
        if hits:
            chosen = max(hits, key=lambda h: name_match(text, h[1]) + 0.01 * (h[0] is summaries[0]))
    if chosen is None:
        said = set(re.findall(r"[a-z]{3,}", text.lower()))
        scored = [(sum(1 for w in re.findall(r"[a-z]{3,}", n.lower()) if w in said), o, n) for o, n in pairs]
        scored = [s for s in scored if s[0] > 0]
        if scored:
            _, o, n = max(scored, key=lambda s: s[0])
            chosen = (o, n)
    if chosen is None:
        return None   # never guess: a watch is not "the phone I own"
    order = get_order(ctx, chosen[0]["order_id"])
    if not order:
        return None
    item = next((i for i in order.get("items", []) if i.get("name") == chosen[1]), None)
    if not item:
        return None
    ok, res = ctx.call("get_product", product_id=item.get("product_id", ""))
    return res if ok and isinstance(res, dict) else {"name": chosen[1], "specs": {}}


def _coverage(product_name: str, said: str) -> float:
    """Share of the product name's words (numbers too) that the customer's name gives:
    "Party 50" covers "Sonik Party 50", a bare brand "Zentra" covers no product."""
    words = re.findall(r"[a-z0-9]+", (product_name or "").lower())
    given = re.findall(r"[a-z0-9]+", (said or "").lower())
    if not words:
        return 0.0
    hits = sum(1 for w in words if any(w == g or (len(w) >= 4 and len(g) >= 4 and (w.startswith(g) or g.startswith(w)))
                                       for g in given))
    return hits / len(words)


def find_named(ctx: Ctx, name: str) -> dict[str, Any] | None:
    best, score = None, (0.0, 0.0, 0.0)
    for p in _search(ctx, name, None, None):
        pname = str(p.get("name", ""))
        s = (float(pname.strip().lower() == name.strip().lower()), _coverage(pname, name), name_match(name, pname))
        if s > score:
            best, score = p, s
    if best is None or score[1] < 0.6 or score[2] < 0.6:
        return None
    ok, res = ctx.call("get_product", product_id=best["product_id"])
    return res if ok and isinstance(res, dict) else None


def _line(d: dict[str, Any]) -> str:
    specs = ", ".join(f"{k}={v}" for k, v in (d.get("specs") or {}).items())
    return (f"{d['product_id']} | {d.get('name')} | Rs {d.get('price')} | rating {d.get('rating')} | "
            f"{d.get('category')} | {specs} | {str(d.get('description', ''))[:90]}")


CHEAPEST = re.compile(r"cheapest|lowest pric|least expensive|most affordable|sab se sast|sabse sast|kam se kam (price|qeemat)"
                      r"|minimum price|lowest cost", re.I)
BEST_RATED = re.compile(r"(best|highest|top)[- ]rated|best review|highest rating|best rating|most popular|sab se acch?a rating",
                        re.I)
# "crushes ice", "powerful", "heavy duty": the strongest motor among the products that fit
POWERFUL = re.compile(r"\bice\b|baraf|barf\b|crush|powerful|most power|strong motor|heavy[- ]duty|taqatwar|zabardast power"
                      r"|high power|tough (jobs?|use)", re.I)
POWER_KEYS = ("watts", "wattage")


def llm_choose(ctx: Ctx, options: list[dict[str, Any]], owned: dict[str, Any] | None) -> dict[str, Any] | None:
    customer = " / ".join(m.get("text", "") for m in ctx.messages if m.get("role") == "customer")[-700:]
    owned_line = ""
    if owned:
        owned_line = f"\nCustomer owns: {owned.get('name')} ({owned.get('category')}): " + \
                     ", ".join(f"{k}={v}" for k, v in (owned.get("specs") or {}).items())
    user = (f"Customer: {customer}{owned_line}\nCandidates (all in stock):\n"
            + "\n".join(_line(d) for d in options[:8]) + "\nJSON:")
    data = ctx.ask_json(SELECT_SYSTEM, user, max_tokens=60)
    ids = [str(x).strip() for x in (data or {}).get("ids", []) or []] if isinstance(data, dict) else []
    by_id = {d["product_id"]: d for d in options}
    for pid in ids:
        if pid in by_id:
            return by_id[pid]
    return None


_CHAT_STOP = set("""a an the i im i'm me my mine we our you your u ur can could would will shall should do does did
to of in on at by from about is are was were be been am it its this that these those how what when where who why
there here have has had got get want wanna need needs help assist assistance please pls plz know dont don't not
try trying see check find some any just and or if so tell show give way hello hi hey dear there hope having
wonderful great nice day morning evening thanks thank looking look around finally decided reach out support team
guidance suggest suggestion recommend recommendation advice something someone really very quite also while
been searching search for while all kindly appreciate would like love planning plan time bit little lot
mujhe mera meri mere koi kuch acha achi achha sa si se hai hain ho ka ki ke ko mein main aap aapka aapki
please bhai yaar sir madam kya kaunsa konsa batayein bataye bata dein chahiye""".split())


def content_query(text: str) -> str:
    """Product words, features and numbers of a message, without the greeting and story around them."""
    words = [w for w in re.findall(r"[a-z0-9.,'-]+", (text or "").lower()) if w.strip(".,'-") not in _CHAT_STOP]
    out = " ".join(w.strip(".,'") for w in words if w.strip(".,'-"))
    return out or text


def product_flow(ctx: Ctx, nlu: dict[str, Any], r: Any) -> None:
    from agent.nlu import product_word
    text = ctx.customer_text
    query = str(nlu.get("query") or ctx.latest)
    if nlu.get("source") != "llm" or query.strip().lower() == ctx.latest.strip().lower():
        query = content_query(query)   # the keyword path passes the whole message; keep what describes the product
    maxp = nlu.get("max_price")
    kind = product_word(query) or product_word(ctx.latest)   # "fan", "charger", "bag"...
    kw_cat = guess_category(kind) if kind else None
    cat = (nlu.get("category") or "").lower() or None
    if kw_cat and kw_cat != cat:
        cat = kw_cat   # the product word beats a category label guessed for it
    cat = cat or guess_category(query) or guess_category(ctx.latest)
    owned = find_owned(ctx, str(nlu.get("owned")), text) if nlu.get("owned") else None

    named, named_why = None, ""
    if nlu.get("name"):
        named = find_named(ctx, str(nlu["name"]))
        if named and ((kind and not _is_kind(named, kind)) or
                      (owned and named.get("product_id") == owned.get("product_id"))):
            named = None   # the name was the device they own ("charger for my Z5 Pro"), not the product wanted
        if named:
            in_stock = int(named.get("stock", 0) or 0) > 0
            within = not maxp or float(named.get("price", 0)) <= float(maxp)
            if in_stock and within:
                _recommend(ctx, r, named, "product_named", owned)
                return
            named_why = {(False, True): "out of stock", (True, False): "above your budget"}.get(
                (in_stock, within), "out of stock and above your budget")
            if ctx.lang == "ur":
                named_why = {"out of stock": "abhi out of stock hai", "above your budget": "aap ke budget se upar hai"}.get(
                    named_why, "out of stock aur budget se upar hai")

    def fits(p: dict[str, Any]) -> bool:
        return bool(p.get("in_stock")) and (not maxp or p.get("price", 0) <= maxp)

    results = _search(ctx, query, maxp, cat)
    if not [p for p in results if fits(p)] and kind and cat:
        results = _search(ctx, kind, maxp, cat)            # the words matched nothing: search the type itself
    if not [p for p in results if fits(p)]:
        results = _search(ctx, query, maxp, None)          # wrong category guess: search everything
    if kind and not any(_is_kind(p, kind) for p in results if fits(p)):
        extra = _search(ctx, kind, maxp, None)             # make sure the asked-for type is in the pool
        results = [p for p in extra if _is_kind(p, kind)] + results + extra
    pool_ids = [p["product_id"] for p in results if fits(p)]
    if len(pool_ids) < 2 and cat:
        for p in _search(ctx, cat.replace("-", " ").rstrip("s"), maxp, cat):
            if fits(p) and p["product_id"] not in pool_ids:
                pool_ids.append(p["product_id"])
    pool_ids = list(dict.fromkeys(pool_ids))
    if named:
        pool_ids = [pid for pid in pool_ids if pid != named.get("product_id")]
    details = []
    for pid in pool_ids[:7]:
        if ctx.tools_left() < 2:
            break
        ok, res = ctx.call("get_product", product_id=pid)
        if ok and isinstance(res, dict) and int(res.get("stock", 0) or 0) > 0:
            details.append(res)
    if kind:
        typed = [d for d in details if _is_kind(d, kind)]
        if typed:
            details = typed          # never recommend a kettle for a fan request
    if not details:
        r.add("product_none")
        return
    options = apply_filters(details, text + " " + query, owned, query, kind)
    asked = ctx.latest + " " + query
    if len(options) > 1 and CHEAPEST.search(asked):
        choice = min(options, key=lambda d: (float(d.get("price") or 0), -float(d.get("rating") or 0)))
    elif len(options) > 1 and BEST_RATED.search(asked):
        choice = max(options, key=lambda d: (float(d.get("rating") or 0), -float(d.get("price") or 0)))
    elif len(options) > 1 and POWERFUL.search(asked) and sum(_num(_spec(d, POWER_KEYS)) is not None for d in options) > 1:
        choice = max(options, key=lambda d: (_num(_spec(d, POWER_KEYS)) or 0, float(d.get("rating") or 0)))
    else:
        choice = options[0] if len(options) == 1 else (llm_choose(ctx, options, owned) or options[0])
    if named:
        _recommend(ctx, r, choice, "product_alt", owned, named=named.get("name", nlu["name"]), why=named_why)
    else:
        _recommend(ctx, r, choice, "product_pick", owned)


def _recommend(ctx: Ctx, r: Any, d: dict[str, Any], key: str, owned: dict[str, Any] | None, **kw: Any) -> None:
    specs = specs_text(d)
    if d.get("warranty_months"):
        specs += f"; {d['warranty_months']} months warranty"
    r.add(key, name=d.get("name"), pid=d["product_id"], price=rs(d.get("price")), specs=specs, **kw)
    if owned and owned.get("name"):
        r.parts.append(f"It fits your {owned['name']}." if ctx.lang == "en"
                       else f"Yeh aap ke {owned['name']} ke saath fit hai.")
    r.products = [d["product_id"]]
