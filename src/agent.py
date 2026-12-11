"""Care agent implementing Perceive -> Reason -> Act -> Observe with tools and memory."""

from __future__ import annotations

import re
from typing import Any

from src.llm import MIN_SCORE, REFUSAL_TEXT, build_prompt, mock_llm
from src.memory import Memory
from src.tools import (
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

VALID_ORDER_RE = re.compile(r"\b(ORD\d{6})\b")
ANY_ORDER_TOKEN_RE = re.compile(r"\b(ORD\d+)\b", flags=re.IGNORECASE)

_MEMORY_KEYWORDS = (
    "remind me",
    "what is my name",
    "my name",
    "who am i",
    "where am i from",
    "which order i",
    "did i ask",
    "asked earlier",
    "ask earlier",
    "earlier",
    "before",
    "remember",
)

_LATENESS_COMPENSATION_KEYWORDS = (
    "late",
    "delay",
    "compensation",
    "compensate",
    "credit",
    "for it",
    "that order",
)

_REFUND_RISK_KEYWORDS = (
    "refund risk",
    "risk",
    "escalat",
    "refund",
    "money back",
)


def _find_malformed_order_ids(message: str) -> list[str]:
    """Return any ORD-prefixed numeric tokens that do not match ^ORD\\d{6}$."""
    malformed: list[str] = []
    for tok in ANY_ORDER_TOKEN_RE.findall(message):
        if not re.fullmatch(r"ORD\d{6}", tok):
            malformed.append(tok)
    return malformed


def _is_memory_question(lower_msg: str) -> bool:
    """Return True if the user is asking about prior turns or stored facts."""
    return any(kw in lower_msg for kw in _MEMORY_KEYWORDS)


def _is_greeting_only(lower_msg: str) -> bool:
    """Return True if the message is a pure greeting/introduction without a question."""
    has_intro = ("i am " in lower_msg or "my name is " in lower_msg) and "?" not in lower_msg
    has_question_word = any(
        w in lower_msg for w in ("what", "how", "when", "why", "which", "can ", "will ", "do ", "is ")
    )
    return has_intro and not has_question_word


def _build_memory_history(session: Memory, recalled: list[dict[str, Any]]) -> list[str]:
    """Format key facts, recent buffer view, and recalled turns for build_prompt(history=...)."""
    items: list[str] = []
    name = session.get_fact("name")
    city = session.get_fact("city")
    order_id = session.get_fact("order_id")
    fact_parts = []
    if name:
        fact_parts.append(f"name={name}")
    if city:
        fact_parts.append(f"city={city}")
    if order_id:
        fact_parts.append(f"order_id={order_id}")
    if fact_parts:
        items.append("Key facts " + ", ".join(fact_parts))

    for turn_str in session.history_for_prompt():
        items.append(turn_str)

    for rec in recalled:
        items.append(
            f"Recalled Turn {rec['turn']} (score={rec['score']:.4f}) - {rec['text']}"
        )
    return items


def run_agent(message: str, session: Memory | None = None) -> dict[str, Any]:
    """Run one Perceive -> Reason -> Act -> Observe cycle and return answer + tool trace."""
    if session is None:
        session = Memory()

    trace: list[dict[str, Any]] = []

    # Reject empty messages or malformed order IDs before touching any tools.
    raw_msg = "" if message is None else str(message)
    msg = raw_msg.strip()
    if not msg:
        return {
            "answer": "I'm sorry, I received an empty message. Please let me know how I can help with your order or a policy question.",
            "trace": trace,
        }

    malformed_ids = _find_malformed_order_ids(msg)
    if malformed_ids:
        return {
            "answer": (
                f"I'm sorry, '{malformed_ids[0]}' is not a valid order ID. "
                "Please provide a valid order ID in the format ORD followed by 6 digits (for example, ORD000266)."
            ),
            "trace": trace,
        }

    # Recall past turns before logging the current message so it doesn't match itself.
    recalled = session.recall(msg, k=2)
    session.add_turn("user", msg)

    lower_msg = msg.lower()
    explicit_order_ids = VALID_ORDER_RE.findall(msg)
    remembered_order_id = session.get_fact("order_id")

    chunks: list[dict[str, str]] = []
    history_items = _build_memory_history(session, recalled)

    if _is_memory_question(lower_msg):
        # Put [MEMORY] first so mock_llm answers from stored facts or recalled turns.
        if "ask" in lower_msg or "earlier" in lower_msg or "before" in lower_msg:
            if recalled:
                top_rec = recalled[0]
                mem_text = (
                    f"Earlier in Turn {top_rec['turn']} you asked {top_rec['text']} "
                    f"(similarity {top_rec['score']:.4f})."
                )
            else:
                mem_text = "I do not have an earlier matching question in memory."
        else:
            name = session.get_fact("name", "unknown")
            city = session.get_fact("city", "unknown")
            last_order = session.get_fact("order_id", "none")
            mem_text = (
                f"Your name is {name} from {city}, and the order you complained about is {last_order}."
            )
        chunks = [{"chunk_id": "MEMORY", "text": mem_text}]

    elif _is_greeting_only(lower_msg):
        name = session.get_fact("name", "there")
        city = session.get_fact("city")
        loc = f" from {city}" if city else ""
        chunks = [
            {
                "chunk_id": "MEMORY",
                "text": f"Hello {name}{loc}, how can I assist you with your order today?",
            }
        ]

    elif explicit_order_ids or (
        remembered_order_id
        and any(kw in lower_msg for kw in _LATENESS_COMPENSATION_KEYWORDS)
    ):
        target_order_id = explicit_order_ids[-1] if explicit_order_ids else str(remembered_order_id)

        details_obs = get_order_details(target_order_id)
        trace.append(
            {
                "thought": f"Look up order details for {target_order_id}.",
                "action": "get_order_details",
                "action_input": {"order_id": target_order_id},
                "observation": details_obs,
            }
        )

        if "error" in details_obs:
            answer = (
                f"I'm sorry, I could not find order {target_order_id} in our records. "
                "Please double-check the order ID and try again."
            )
            session.add_turn("AI", answer)
            return {"answer": answer, "trace": trace}

        comp_obs = check_delay_compensation(target_order_id)
        trace.append(
            {
                "thought": f"Check late delivery compensation under Policy P01 for {target_order_id}.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": target_order_id},
                "observation": comp_obs,
            }
        )

        risk_obs: dict[str, Any] | None = None
        if any(kw in lower_msg for kw in _REFUND_RISK_KEYWORDS):
            risk_obs = predict_refund_risk(target_order_id)
            trace.append(
                {
                    "thought": f"Predict refund risk for {target_order_id} using model_v2.",
                    "action": "predict_refund_risk",
                    "action_input": {"order_id": target_order_id},
                    "observation": risk_obs,
                }
            )

        summary_text = (
            f"Order {details_obs['order_id']} in {details_obs['city']} had a delay of "
            f"{details_obs['delay_min']} minutes (promised {details_obs['promised_eta_min']} min, "
            f"actual {details_obs['actual_delivery_min']} min). Under Policy {comp_obs['policy_id']}, "
            f"the delay compensation is {comp_obs['compensation_inr']} INR."
        )
        if risk_obs is not None and "error" not in risk_obs:
            summary_text += (
                f" Refund risk probability is {risk_obs['risk_probability']:.4f} "
                f"(high risk {risk_obs['is_high_risk']})."
            )
        chunks = [{"chunk_id": comp_obs["policy_id"], "text": summary_text}]

    else:
        policy_obs = search_policy(msg)
        trace.append(
            {
                "thought": "Search the Care Policy Handbook for relevant policy rules.",
                "action": "search_policy",
                "action_input": {"query": msg},
                "observation": policy_obs,
            }
        )
        hits = policy_obs.get("results", [])
        if hits and float(hits[0]["score"]) >= MIN_SCORE:
            chunks = [
                {"chunk_id": h["policy_id"], "text": h["text"]}
                for h in hits
            ]
        else:
            chunks = []

    # 3. OBSERVE
    prompt = build_prompt(msg, chunks=chunks, history=history_items)
    answer = mock_llm(prompt)
    if not answer:
        answer = REFUSAL_TEXT

    session.add_turn("AI", answer)
    return {"answer": answer, "trace": trace}
