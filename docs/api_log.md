# Part F: FastAPI Serving & Batch vs. Real-Time Benchmark Log

## 1. Server Startup & Shutdown

Start the FastAPI service locally from the repository root:

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

All endpoints below were exercised against the live local `uvicorn` process (`127.0.0.1:8000`), and the server was stopped cleanly after capturing responses and latencies.

---

## 2. Live HTTP Endpoint Tests

### 2.1 `GET /health`

- **Status:** `200 OK`
- **Response Time:** `521.89 ms`
- **Response:**
```json
{
  "status": "ok",
  "model_version": "v2"
}
```

---

### 2.2 `POST /predict-risk`

#### Call 1 — Valid Cleaned Order (`ORD001627`, 24 min delay)
- **Status:** `200 OK`
- **Response Time:** `130.40 ms`
- **Request:**
```json
{
  "order_id": "ORD001627",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 33,
  "actual_delivery_min": 57,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
- **Response:**
```json
{
  "risk_probability": 0.209626,
  "threshold": 0.2,
  "is_high_risk": true
}
```

#### Call 2 — Valid Severely Delayed Order (`ORD999001`, 65 min delay)
- **Status:** `200 OK`
- **Response Time:** `26.60 ms`
- **Request:**
```json
{
  "order_id": "ORD999001",
  "customer_id": "C0878",
  "order_date": "2026-03-16",
  "order_hour": 22,
  "city": "Mumbai",
  "city_tier": "Metro",
  "cuisine_category": "Biryani",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 4,
  "order_value_inr": 864,
  "delivery_distance_km": 3.0,
  "promised_eta_min": 30,
  "actual_delivery_min": 95,
  "restaurant_rating": 3.4,
  "customer_age": 29.0,
  "customer_tenure_days": 654,
  "orders_last_90d": 4,
  "avg_order_value_inr": 766,
  "is_high_value_order": true
}
```
- **Response:**
```json
{
  "risk_probability": 0.690078,
  "threshold": 0.2,
  "is_high_risk": true
}
```

#### Call 3 — Invalid Payload (Blank `order_id` & Missing Required Order Fields)
- **Status:** `422 Unprocessable Entity`
- **Response Time:** `2.69 ms`
- **Request:**
```json
{
  "order_id": "",
  "customer_id": "C0878"
}
```
- **Response (truncated to first two validation errors from FastAPI):**
```json
{
  "detail": [
    {
      "type": "string_too_short",
      "loc": ["body", "order_id"],
      "msg": "String should have at least 1 character",
      "input": "",
      "ctx": {"min_length": 1}
    },
    {
      "type": "missing",
      "loc": ["body", "order_date"],
      "msg": "Field required",
      "input": {"order_id": "", "customer_id": "C0878"}
    }
  ]
}
```

---

### 2.3 `POST /triage`

#### Call 1 — Valid Late Delivery Ticket (includes cold model load)
- **Status:** `200 OK`
- **Response Time:** `1530.28 ms`
- **Request:**
```json
{
  "ticket_text": "My order has not arrived and it is 50 minutes late"
}
```
- **Response:**
```json
{
  "category": "late_delivery",
  "confidence": 0.995462
}
```

#### Call 2 — Valid Payment Failure Ticket (warm model)
- **Status:** `200 OK`
- **Response Time:** `44.58 ms`
- **Request:**
```json
{
  "ticket_text": "UPI payment was deducted from my bank but order was not confirmed"
}
```
- **Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.993247
}
```

#### Call 3 — Invalid Payload (Whitespace-Only `ticket_text`)
- **Status:** `422 Unprocessable Entity`
- **Response Time:** `2.34 ms`
- **Request:**
```json
{
  "ticket_text": "   "
}
```
- **Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "ticket_text"],
      "msg": "Value error, ticket_text must not be empty or whitespace.",
      "input": "   ",
      "ctx": {"error": {}}
    }
  ]
}
```

---

### 2.4 `POST /ask`

#### Call 1 — Valid Order Lookup + Delay Compensation + Refund Risk (`session_id = "sess-demo-1"`)
- **Status:** `200 OK`
- **Response Time:** `101.55 ms`
- **Request:**
```json
{
  "message": "Order ORD000266 is late, what is my compensation and refund risk?",
  "session_id": "sess-demo-1"
}
```
- **Response:**
```json
{
  "answer": "Order ORD000266 in Bengaluru had a delay of 104 minutes (promised 30 min, actual 134 min). Under Policy P01, the delay compensation is 100 INR. Refund risk probability is 0.7843 (high risk True). [P01]",
  "trace": [
    {
      "thought": "Look up order details for ORD000266.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406.0,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Check late delivery compensation under Policy P01 for ORD000266.",
      "action": "check_delay_compensation",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Predict refund risk for ORD000266 using model_v2.",
      "action": "predict_refund_risk",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.784316,
        "threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

#### Call 2 — Valid Multi-Turn Memory Follow-Up (`session_id = "sess-demo-1"`, after intro `"Hello, I am Asha from Pune."`)
- **Status:** `200 OK`
- **Response Time:** `34.39 ms`
- **Request:**
```json
{
  "message": "Remind me what my name and order ID are?",
  "session_id": "sess-demo-1"
}
```
- **Response:**
```json
{
  "answer": "Your name is Asha from Pune, and the order you complained about is ORD000266. [MEMORY]",
  "trace": []
}
```

#### Call 3 — Invalid Payload (Whitespace-Only `message`)
- **Status:** `422 Unprocessable Entity`
- **Response Time:** `1.83 ms`
- **Request:**
```json
{
  "message": "   ",
  "session_id": "sess-demo-1"
}
```
- **Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "message"],
      "msg": "Value error, message must not be empty or whitespace.",
      "input": "   ",
      "ctx": {"error": {}}
    }
  ]
}
```

---

## 3. Batch vs. Real-Time Benchmark (`src/predict.py`)

Evaluated with `model_v2` (`models/model_v2.pkl`) on cleaned orders from `data/processed/orders_clean.csv`:

| Mode | Workload | Total Time | Per-Order Time |
|---|---|---:|---:|
| Real-time (`predict_one`) | 100 sequential single-order calls | 2.5705 s | 25.705 ms |
| Batch (`predict_batch`) | 1 vectorized call over all 4,000 orders | 0.1043 s | 0.0261 ms |

- **Per-order speedup:** Batch inference is **985.5×** faster per order (`0.0261 ms` vs. `25.705 ms`) because `predict_batch` loads `model_v2.pkl` and `customer_segments.csv` once and runs vectorized pandas/XGBoost operations across all rows, whereas `predict_one` repeats artifact loading and single-row DataFrame construction per call.
- **In-memory parity check:** Comparing `predict_batch` against `predict_one` on 20 orders yielded a maximum absolute probability difference of **`0.000e+00`** (strictly `< 1e-9`).

### Care Use Cases by Serving Mode

Real-time mode (`POST /predict-risk`, `POST /triage`, `POST /ask`) should be used for live customer interactions—such as instant ticket routing when a user submits a complaint, live care-agent chat with per-session memory, and on-demand refund-risk checks during active order escalations—because each call returns in tens of milliseconds. Batch mode (`predict_batch`) should be used for scheduled nightly or hourly risk scoring across thousands of completed orders, proactive outreach queues, and operational SLA dashboards, where amortizing model loading and feature engineering delivers nearly 1,000× higher throughput per order.
