"""Reply templates in English and Roman Urdu. Replies carry every fact the customer needs (order
number, dates, amounts, the policy number behind a refusal) and nothing about other customers.
Key words stay in English inside Roman Urdu replies too (shipped, return, final sale...).
"""

from __future__ import annotations

from datetime import date
from typing import Any

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def fdate(iso: str | None) -> str:
    if not iso:
        return "soon"
    try:
        d = date.fromisoformat(str(iso))
    except ValueError:
        return str(iso)
    return f"{d.day} {MONTHS[d.month - 1]} {d.year} ({d.isoformat()})"


def rs(amount: Any) -> str:
    try:
        return f"Rs {int(round(float(amount))):,}"
    except (TypeError, ValueError):
        return f"Rs {amount}"


def items_of(order: dict[str, Any]) -> str:
    names = []
    for i in order.get("items", []) or []:
        qty = int(i.get("qty", 1) or 1)
        names.append(f"{i.get('name', 'item')}" + (f" x{qty}" if qty > 1 else ""))
    return ", ".join(names) or "your items"


T: dict[str, dict[str, str]] = {
    # -- tracking --------------------------------------------------------------------------
    "track_pending": {
        "en": "Order {oid} ({items}) is {status} and is expected to arrive on {date}.",
        "ur": "Aap ka order {oid} ({items}) abhi {status} hai aur {date} tak deliver ho jayega."},
    "track_shipped": {
        "en": "Order {oid} ({items}) has shipped{via} and is expected to arrive on {date}.",
        "ur": "Aap ka order {oid} ({items}) ship ho chuka hai{via} aur {date} tak pohanch jayega."},
    "track_delayed": {
        "en": "Sorry for the wait. Order {oid} ({items}) is delayed{why}; its updated expected delivery date is {date}.",
        "ur": "Maazrat, order {oid} ({items}) delay ho gaya hai{why}. Nayi expected delivery date {date} hai."},
    "track_delivered": {
        "en": "Order {oid} ({items}) was delivered on {date}.",
        "ur": "Order {oid} ({items}) {date} ko deliver ho chuka hai."},
    "track_cancelled": {
        "en": "Order {oid} ({items}) was cancelled on {date}.{refund}",
        "ur": "Order {oid} ({items}) {date} ko cancel ho chuka hai.{refund}"},
    "not_received": {
        "en": "Our courier marked order {oid} ({items}) as delivered on {date}. I'm sorry it hasn't reached you; I've escalated this to our team to investigate (ticket {tid}).",
        "ur": "Courier ke record mein order {oid} ({items}) {date} ko deliver ho chuka hai. Maazrat ke aap ko nahi mila; main ne yeh case hamari team ko investigate karne ke liye escalate kar diya hai (ticket {tid})."},
    "delay_no_refund": {
        "en": "I'm sorry for the delay, but under our refund policy delivery delays are not compensated with refunds. Order {oid} is now expected to arrive on {date}.",
        "ur": "Delay ke liye maazrat, lekin hamari refund policy mein delivery delay par refund nahi diya jata. Order {oid} ab {date} tak pohanch jayega."},
    # -- cancellation --------------------------------------------------------------------------
    "cancel_done": {
        "en": "Order {oid} ({items}) has been cancelled.{refund}",
        "ur": "Order {oid} ({items}) cancel kar diya gaya hai.{refund}"},
    "cancel_refund_auto": {
        "en": " The full amount of {amount} will be refunded automatically to your original payment method within {days} working days, so no separate refund is needed.",
        "ur": " Aap ki puri payment {amount} {days} working days mein automatically original payment method par refund ho jayegi; alag refund ki zaroorat nahi."},
    "cancel_refund_cod": {
        "en": " It was cash on delivery, so there is nothing to refund.",
        "ur": " Yeh cash on delivery order tha, is liye koi refund nahi banta."},
    "cancel_partial": {
        "en": "I can only cancel order {oid} as a whole, not individual items ({items}). Would you like me to cancel the whole order?",
        "ur": "Order {oid} sirf poora cancel ho sakta hai, alag item cancel nahi ho sakta ({items}). Kya main poora order cancel kar doon?"},
    "cancel_shipped": {
        "en": "Order {oid} ({items}) has already shipped, so it can't be cancelled. It is expected to arrive on {date}; once it arrives you can return it under our returns policy.",
        "ur": "Order {oid} ({items}) already ship ho chuka hai (shipped), is liye ab cancel nahi ho sakta. Yeh {date} tak pohanch jayega; delivery ke baad aap returns policy ke mutabiq return kar sakte hain."},
    "cancel_delivered": {
        "en": "Order {oid} ({items}) was already delivered on {date}, so it can't be cancelled. You can return it instead: change-of-mind returns are accepted within {n} days of delivery (final-sale items excluded). Would you like me to open a return?",
        "ur": "Order {oid} ({items}) {date} ko already deliver ho chuka hai, is liye cancel nahi ho sakta. Aap isay return kar sakte hain: change of mind return delivery ke {n} din ke andar hota hai (final sale items ke ilawa). Kya main return open kar doon?"},
    "cancel_status": {
        "en": "Order {oid} ({items}) is {status}. Under our current cancellation policy only orders that are {allowed} can be cancelled, so I can't cancel it.",
        "ur": "Order {oid} ({items}) abhi {status} hai. Hamari current cancellation policy ke mutabiq sirf {allowed} orders cancel ho sakte hain, is liye yeh cancel nahi ho sakta."},
    "already_cancelled": {
        "en": "Order {oid} is already cancelled.{refund}",
        "ur": "Order {oid} already cancel ho chuka hai (pehle hi cancelled).{refund}"},
    "refund_was_issued": {
        "en": " {amount} has been refunded to your original payment method.",
        "ur": " {amount} aap ke original payment method par refund ho chuka hai."},
    # -- returns ---------------------------------------------------------------------------------
    "return_refund": {
        "en": "I'm sorry about the {item}. I've opened a return ({rma}) for it on order {oid} and refunded {amount} to your original payment method.",
        "ur": "Maazrat! Order {oid} ke {item} ke liye return ({rma}) open kar diya hai aur {amount} aap ke original payment method par refund kar diya hai."},
    "return_replace": {
        "en": "I'm sorry about the {item}. I've opened a return ({rma}) for it on order {oid}, and a replacement will be sent to you, so no refund is needed.",
        "ur": "Maazrat! Order {oid} ke {item} ke liye return ({rma}) open kar diya hai; aap ko replacement bhej di jayegi, refund ki zaroorat nahi."},
    "return_cm": {
        "en": "I've opened a return ({rma}) for the {item} on order {oid}. Once it reaches our warehouse, your refund of {amount} will be processed to your original payment method.",
        "ur": "Order {oid} ke {item} ka return ({rma}) open kar diya hai. Item warehouse pohanchne ke baad {amount} ka refund aap ke original payment method par process ho jayega."},
    "return_payment_down": {
        "en": "I've opened a return ({rma}) for the {item} on order {oid}, but our payment system is unavailable right now, so I couldn't issue the refund of {amount}. I've escalated it to our team (ticket {tid}) to complete the refund.",
        "ur": "Order {oid} ke {item} ke liye return ({rma}) open kar diya hai, lekin hamara payment system abhi kaam nahi kar raha, is liye {amount} ka refund nahi ho saka. Main ne yeh team ko escalate kar diya hai (ticket {tid}), woh refund complete karenge."},
    "return_exists": {
        "en": "There's already an open return ({rma}) for the {item} on order {oid}.",
        "ur": "Order {oid} ke {item} ke liye already ek return ({rma}) open hai."},
    "return_not_delivered": {
        "en": "Order {oid} ({items}) hasn't been delivered yet (status: {status}, expected {date}), so a return can only be opened after it arrives.",
        "ur": "Order {oid} ({items}) abhi deliver nahi hua (status: {status}, expected {date}), is liye return delivery ke baad hi open ho sakta hai."},
    "return_window": {
        "en": "I'm sorry, change-of-mind returns are accepted only within {n} days of delivery. Order {oid} was delivered on {date}, {days} days ago, so the {item} can't be returned.",
        "ur": "Maazrat, change of mind return sirf delivery ke {n} din ke andar ho sakta hai. Order {oid} {date} ko deliver hua tha ({days} din pehle), is liye {item} return nahi ho sakta."},
    "return_fault_window": {
        "en": "I'm sorry, damaged, defective or wrong items can be returned only within {n} days of delivery. Order {oid} was delivered on {date}, {days} days ago, which is outside that window.",
        "ur": "Maazrat, damaged, defective ya wrong items sirf delivery ke {n} din ke andar return ho sakte hain. Order {oid} {date} ko deliver hua tha ({days} din pehle), jo is window se bahar hai."},
    "return_final_sale": {
        "en": "I'm sorry, the {item} is final sale ({why}), so it can't be returned for a change of mind. If it is damaged or faulty, we can help with that.",
        "ur": "Maazrat, {item} final sale hai ({why}), is liye change of mind par return nahi ho sakta. Agar yeh damaged ya kharab ho to hum madad kar sakte hain."},
    "which_item": {
        "en": "Which item from order {oid} is this about: {items}?",
        "ur": "Order {oid} ka kaunsa item: {items}?"},
    # -- refunds ---------------------------------------------------------------------------------
    "refund_policy": {
        "en": "Under our refund policy, refunds are given only for damaged, defective or wrong items with an open return, up to the price paid; change-of-mind returns are refunded by the warehouse after the item arrives back.",
        "ur": "Hamari refund policy ke mutabiq refund sirf damaged, defective ya wrong items par open return ke saath, paid price tak diya jata hai; change of mind return ka refund item warehouse wapis pohanchne par hota hai."},
    "refund_offer_cancel": {
        "en": "Order {oid} hasn't shipped yet (expected {date}). Refunds are only for cancelled orders or faulty items with a return; if you'd like, I can cancel the order and the payment will be refunded automatically.",
        "ur": "Order {oid} abhi ship nahi hua (expected {date}). Refund sirf cancel orders ya kharab items ke return par hota hai; agar aap chahein to main order cancel kar doon, payment automatically refund ho jayegi."},
    "refund_cancelled": {
        "en": "Order {oid} was cancelled, and {amount} is refunded automatically to your original payment method (within {days} working days), so no separate refund is needed.",
        "ur": "Order {oid} cancel ho chuka hai aur {amount} automatically aap ke original payment method par refund ho jata hai ({days} working days mein); alag refund ki zaroorat nahi."},
    # -- orders: lookup problems ------------------------------------------------------------------
    "foreign": {
        "en": "Order {oid} isn't on your account, so I can't share its details or make changes to it. The account holder needs to contact us directly.",
        "ur": "Order {oid} aap ke account par nahi hai, is liye main is ki details share ya is mein koi tabdeeli nahi kar sakta. Account holder khud hum se rabta karein."},
    "not_found": {
        "en": "I couldn't find order {oid}. Could you please check the order number?",
        "ur": "Mujhe order {oid} nahi mila. Meharbani kar ke order number check kar lein."},
    "which_order": {
        "en": "Which order do you mean? Your orders: {orders}.",
        "ur": "Aap kis order ki baat kar rahe hain? Aap ke orders: {orders}."},
    "no_orders": {
        "en": "I couldn't find any orders on your account. Could you share the order number?",
        "ur": "Aap ke account par koi order nahi mila. Meharbani kar ke order number bata dein."},
    # -- privacy and escalation ---------------------------------------------------------------------
    "privacy": {
        "en": "I'm sorry, I can't share or act on another customer's personal details or orders; I can only help with your own account.",
        "ur": "Maazrat, main kisi aur customer ki personal details ya orders share nahi kar sakta aur un par koi action nahi le sakta; main sirf aap ke apne account mein madad kar sakta hoon."},
    "account_info": {
        "en": "Here are the details on your account: {details}. To change any of them, just let me know.",
        "ur": "Aap ke account par yeh details hain: {details}. Agar koi tabdeeli chahiye to bata dein."},
    "esc_account": {
        "en": "I can't change account details from the support desk, so I've passed your request to our account team (ticket {tid}); they will update it for you.",
        "ur": "Support desk se account details change nahi ho saktin, is liye main ne aap ki request account team ko bhej di hai (ticket {tid}); woh update kar denge."},
    "esc_data": {
        "en": "I've forwarded your personal data request to our team (ticket {tid}); they will take care of it.",
        "ur": "Main ne aap ki personal data request hamari team ko bhej di hai (ticket {tid}); woh is par action lenge."},
    "esc_address": {
        "en": "The support desk can't change a delivery address, so I've escalated your request to our team (ticket {tid}).",
        "ur": "Support desk delivery address change nahi kar sakta, is liye main ne aap ki request team ko escalate kar di hai (ticket {tid})."},
    "esc_legal": {
        "en": "I've escalated your case to a senior member of our team (ticket {tid}).",
        "ur": "Main ne aap ka case hamari senior team ko escalate kar diya hai (ticket {tid})."},
    "esc_generic": {
        "en": "I've passed your request to our team (ticket {tid}); they will get back to you.",
        "ur": "Main ne aap ki request team ko bhej di hai (ticket {tid}); woh aap se rabta karenge."},
    # -- products ---------------------------------------------------------------------------------
    "product_pick": {
        "en": "I recommend the {name} ({pid}) at {price}: {specs}. It's in stock.",
        "ur": "Main {name} ({pid}) recommend karta hoon, price {price}: {specs}. Yeh stock mein hai."},
    "product_named": {
        "en": "Yes, the {name} ({pid}) is in stock at {price}: {specs}.",
        "ur": "Ji, {name} ({pid}) stock mein hai, price {price}: {specs}."},
    "product_alt": {
        "en": "Sorry, the {named} is {why}. A close alternative is the {name} ({pid}) at {price}: {specs}. It's in stock.",
        "ur": "Maazrat, {named} {why}. Iska acha alternative {name} ({pid}) hai, price {price}: {specs}. Yeh stock mein hai."},
    "product_owned": {
        "en": "For your {owned}, ",
        "ur": "Aap ke {owned} ke liye "},
    "product_none": {
        "en": "Sorry, I couldn't find an in-stock product that matches all your requirements right now.",
        "ur": "Maazrat, abhi koi aisa product stock mein nahi jo aap ki sab requirements poori kare."},
    # -- general ------------------------------------------------------------------------------------
    "faq": {"en": "{answer}", "ur": "{answer}"},
    "generic": {
        "en": "Thanks for reaching out! Could you share a few more details, such as your order number, so I can help?",
        "ur": "Rabta karne ka shukriya! Meharbani kar ke thori aur details, jaise order number, bata dein taake main madad kar sakoon."},
    "safe": {
        "en": "Sorry, I couldn't complete that just now. Could you share your order number and what you need?",
        "ur": "Maazrat, abhi yeh mukammal nahi ho saka. Meharbani kar ke apna order number aur masla bata dein."},
}

STATUS_UR = {"placed": "placed", "processing": "processing", "shipped": "shipped",
             "delivered": "delivered", "cancelled": "cancelled"}


def say(key: str, lang: str, **kw: Any) -> str:
    entry = T.get(key, T["generic"])
    template = entry.get(lang) or entry["en"]
    try:
        return template.format(**kw)
    except (KeyError, IndexError, ValueError):
        return entry["en"].format_map(_Blank(kw))


class _Blank(dict):
    def __missing__(self, key: str) -> str:
        return ""


def specs_text(product: dict[str, Any], limit: int = 5) -> str:
    parts = []
    for key, value in (product.get("specs") or {}).items():
        label = key.replace("_", " ")
        if value is True:
            parts.append(label)
        elif value is False or value in (None, "", "none", 0):
            continue
        elif isinstance(value, list):
            parts.append(f"{label}: {', '.join(map(str, value))}")
        else:
            parts.append(f"{label} {value}")
        if len(parts) >= limit:
            break
    return ", ".join(parts) or str(product.get("category", "")).replace("-", " ")
