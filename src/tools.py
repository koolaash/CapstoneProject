"""Tool functions for the Care agent: order lookup, delay compensation, refund risk, and policy search."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.data import CLEAN_ORDERS_PATH
from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")

_ORDERS_DF_CACHE: pd.DataFrame | None = None
_ORDERS_BY_ID_CACHE: dict[str, dict[str, Any]] | None = None


def _load_orders_df(orders_path: str | Path = CLEAN_ORDERS_PATH) -> pd.DataFrame:
    """Load and cache the cleaned orders DataFrame and order_id index."""
    global _ORDERS_DF_CACHE, _ORDERS_BY_ID_CACHE
    if _ORDERS_DF_CACHE is None or Path(orders_path) != CLEAN_ORDERS_PATH:
        df = pd.read_csv(orders_path)
        if Path(orders_path) == CLEAN_ORDERS_PATH:
            _ORDERS_DF_CACHE = df
            _ORDERS_BY_ID_CACHE = {
                row["order_id"]: row for row in df.to_dict(orient="records")
            }
        return df
    return _ORDERS_DF_CACHE


def _validate_order_id(order_id: Any) -> str | None:
    """Return stripped order_id if it matches ^ORD\\d{6}$, else None."""
    if not isinstance(order_id, str):
        return None
    candidate = order_id.strip()
    if ORDER_ID_PATTERN.fullmatch(candidate):
        return candidate
    return None


def _lookup_order_row(
    order_id: str, orders_path: str | Path = CLEAN_ORDERS_PATH
) -> dict[str, Any] | None:
    """Look up a single order row as a dict by exact order_id (O(1) when cached)."""
    df = _load_orders_df(orders_path)
    if Path(orders_path) == CLEAN_ORDERS_PATH and _ORDERS_BY_ID_CACHE is not None:
        return _ORDERS_BY_ID_CACHE.get(order_id)
    matches = df[df["order_id"] == order_id]
    if matches.empty:
        return None
    return matches.iloc[0].to_dict()


def get_order_details(order_id: str) -> dict[str, Any]:
    """Validate order_id (^ORD\\d{6}$) and return core order details from orders_clean.csv."""
    valid_id = _validate_order_id(order_id)
    if valid_id is None:
        return {
            "error": f"Malformed order_id {order_id!r}. Expected format ^ORD\\d{{6}}$ (e.g., ORD000266)."
        }

    row = _lookup_order_row(valid_id)
    if row is None:
        return {"error": f"Order {valid_id} was not found in orders_clean.csv."}

    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    delay_min = actual - promised

    return {
        "order_id": valid_id,
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": delay_min,
        "order_value_inr": float(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply Policy P01 to compute late-delivery compensation for an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details

    delay_min = int(details["delay_min"])
    if delay_min >= 60:
        compensation_inr = 100
    elif delay_min >= 30:
        compensation_inr = 50
    else:
        compensation_inr = 0

    return {
        "order_id": details["order_id"],
        "delay_min": delay_min,
        "compensation_inr": compensation_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Build Part A features and predict refund risk using models/model_v2.pkl via src/predict.py."""
    valid_id = _validate_order_id(order_id)
    if valid_id is None:
        return {
            "error": f"Malformed order_id {order_id!r}. Expected format ^ORD\\d{{6}}$ (e.g., ORD000266)."
        }

    row = _lookup_order_row(valid_id)
    if row is None:
        return {"error": f"Order {valid_id} was not found in orders_clean.csv."}

    prob = float(predict_one(row, version="v2"))
    return {
        "order_id": valid_id,
        "risk_probability": round(prob, 6),
        "threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> dict[str, Any]:
    """Search the Care Policy Handbook via Part D retrieve(query, k=3) and return top-3 results."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "Query must be a non-empty string.", "results": []}

    hits = retrieve(query.strip(), k=3)
    return {
        "query": query.strip(),
        "results": [
            {
                "policy_id": str(cid),
                "text": str(text),
                "score": round(float(score), 6),
            }
            for cid, text, score in hits
        ],
    }
