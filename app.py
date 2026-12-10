"""FastAPI serving application for Swiggy-Style Care AI Capstone (Part F)."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"

app = FastAPI(
    title="Swiggy-Style Care AI API",
    version="1.0.0",
    description="Refund-risk prediction, ticket triage, and policy-grounded care agent.",
)

# In-memory session store mapping session_id -> Memory instance
_SESSIONS: dict[str, Memory] = {}


class OrderRiskRequest(BaseModel):
    """Cleaned-order payload required by src.predict.predict_one."""

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=1)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: str = Field(..., min_length=1)
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: str = Field(..., min_length=1)
    weather: str = Field(..., min_length=1)
    items_count: int = Field(..., gt=0)
    order_value_inr: float = Field(..., ge=0)
    delivery_distance_km: float = Field(..., ge=0)
    promised_eta_min: float = Field(..., gt=0)
    actual_delivery_min: float = Field(..., ge=0)
    restaurant_rating: float = Field(..., ge=0, le=5)
    customer_age: float = Field(..., gt=0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: float = Field(..., ge=0)
    is_high_value_order: bool

    @field_validator(
        "order_id",
        "customer_id",
        "order_date",
        "city",
        "cuisine_category",
        "payment_mode",
        "weather",
    )
    @classmethod
    def _reject_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Field must not be empty or whitespace.")
        return value.strip()


class OrderRiskResponse(BaseModel):
    risk_probability: float
    threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    ticket_text: str

    @field_validator("ticket_text")
    @classmethod
    def _reject_empty_ticket(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("ticket_text must not be empty or whitespace.")
        return value.strip()


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str
    session_id: str = "default"

    @field_validator("message")
    @classmethod
    def _reject_empty_message(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("message must not be empty or whitespace.")
        return value.strip()

    @field_validator("session_id")
    @classmethod
    def _reject_empty_session(cls, value: str) -> str:
        if not value or not value.strip():
            raise ValueError("session_id must not be empty or whitespace.")
        return value.strip()


class AskResponse(BaseModel):
    answer: str
    trace: list[dict[str, Any]]


@app.get("/health")
def health() -> dict[str, str]:
    """Return service health status and active refund-risk model version."""
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk", response_model=OrderRiskResponse)
def predict_risk(payload: OrderRiskRequest) -> OrderRiskResponse:
    """Predict refund risk probability and high-risk flag for a single cleaned order."""
    prob = predict_one(payload.model_dump(), version=MODEL_VERSION)
    return OrderRiskResponse(
        risk_probability=round(float(prob), 6),
        threshold=RISK_THRESHOLD,
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    """Classify a raw customer support ticket into one of 6 care categories."""
    category, confidence = classify_ticket(payload.ticket_text)
    return TriageResponse(
        category=category,
        confidence=round(float(confidence), 6),
    )


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    """Run the care agent with per-session Memory for the given session_id."""
    session = _SESSIONS.get(payload.session_id)
    if session is None:
        session = Memory()
        _SESSIONS[payload.session_id] = session

    result = run_agent(payload.message, session=session)
    return AskResponse(
        answer=result["answer"],
        trace=result["trace"],
    )
