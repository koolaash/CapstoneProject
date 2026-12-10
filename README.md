# Swiggy-Style Care AI Capstone

## Overview
End-to-end machine learning, NLP, and policy-grounded customer care assistant built on a synthetic Swiggy-style food delivery orders, support tickets, and care policy dataset.

## Setup
```bash
pip install -r requirements.txt
```

## How to reproduce
1. Generate the raw synthetic dataset (`data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md`):
   ```bash
   python src/generate_data.py
   ```
   Expected shapes: `orders (4080, 21)`, `tickets (900, 4)`.

## Repository layout
- `data/raw/` — Raw synthetic orders, tickets, and care policy handbook
- `data/processed/` — Cleaned datasets and feature artifacts
- `notebooks/` — Exploratory analysis and modeling notebooks
- `src/` — Data generation, training, retrieval, and API source code
- `models/` — Serialized model artifacts
- `prompts/` — Prompt templates for care responses
- `docs/` — Architecture, evaluation, and project documentation

## Versions used
- Python `3.10.11`
- `pandas==2.3.3`
- `numpy==2.2.6`
- `scikit-learn==1.7.2`
- `xgboost==3.2.0`
- `torch==2.9.1+cu128`
- `sentence-transformers==6.3.0`
- `fastapi==0.162.5`
- `uvicorn==0.54.0`
- `joblib==1.5.3`
- `pydantic==2.12.5`
