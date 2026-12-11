# Swiggy-Style Care AI Capstone

## Overview
Swiggy Care Copilot is a local Python system for food-delivery customer care built on a synthetic dataset of orders, support tickets, and care policies. It predicts order refund risk, classifies incoming ticket text into support queues, retrieves matching policy sections, and wraps these tools in a stateful care agent served through FastAPI.

## Setup
```bash
pip install -r requirements.txt
```

## How to reproduce
Run the pipeline from the repository root in order:
1. Generate the raw synthetic dataset (`data/raw/orders.csv`, `data/raw/tickets.csv`, `data/raw/policies.md`):
   ```bash
   python src/generate_data.py
   ```
   Expected shapes: `orders (4080, 21)`, `tickets (900, 4)`.
2. Clean orders, build features, segment customers, and train/evaluate models:
   ```bash
   python -m src.data
   python -m src.features
   python -m src.segments
   python -m src.train
   python -m src.predict
   ```
3. Train ticket classifiers and build the policy retrieval store:
   ```bash
   python -m src.text
   python -m src.rag
   python -m src.llm
   python -m src.agent
   ```
4. Run the verification test suite:
   ```bash
   python -m unittest discover -s tests -v
   ```
5. Start the FastAPI server locally:
   ```bash
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```

## Repository layout
- `data/raw/` — Raw synthetic orders, tickets, and care policy handbook
- `data/processed/` — Cleaned datasets, feature tables, and policy vector store
- `notebooks/` — Optional exploration notebooks
- `src/` — Data pipeline, ML training, text triage, RAG, agent, and memory modules
- `models/` — Saved models and `model_registry.md`
- `prompts/` — Static prompt template for grounded care answers
- `docs/` — Written audit, EDA, modelling, text, RAG, agent, and API reports
- `tests/` — Automated verification tests (`test_copilot.py`)
- `app.py` — FastAPI server (`/health`, `/predict-risk`, `/triage`, `/ask`)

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

## Results summary

### Part B — Refund-Risk Champion (`XGBoost (Tuned)`, `models/model_v2.pkl`)
| Evaluation Setting | ROC AUC | Precision | Recall | F1 | Total Cost (INR) |
|---|---:|---:|---:|---:|---:|
| 5-Fold Stratified CV (Train) | **0.7672 ± 0.0300** | — | — | — | — |
| Test Set (`threshold = 0.50`) | **0.7814** | 1.0000 | 0.2000 | 0.3333 | 8,160 |
| Test Set (`RISK_THRESHOLD = 0.20`) | 0.7814 | 0.3824 | 0.4588 | **0.4171** | **6,465** |

### Part C — Ticket Triage Classifiers (`docs/text_report.md`)
| Classifier | Test Macro-F1 | Test Accuracy |
|---|---:|---:|
| Classifier 1: TF-IDF + LogisticRegression (`models/ticket_tfidf_v1.pkl`) | 0.9500 | 0.9500 |
| Classifier 2: `all-MiniLM-L6-v2` + PyTorch MLP (`models/ticket_mlp_v1.pt`, chosen) | **0.9777** | **0.9778** |

### Part D — Policy Retrieval (`docs/rag_report.md`, 12 In-Scope Queries)
| Method | Hit@1 | Hit@3 |
|---|---:|---:|
| **Section Chunker + `all-MiniLM-L6-v2`** | **12/12 (100.0%)** | **12/12 (100.0%)** |
| Fixed-Size Chunker (200 chars) + `all-MiniLM-L6-v2` | 9/12 (75.0%) | 11/12 (91.7%) |
| Keyword Baseline (stop-word filtered overlap) | 7/12 (58.3%) | 10/12 (83.3%) |

## Model card
- **Intended use:** Support tool for customer care teams: flagging high refund-risk orders (`/predict-risk`), routing incoming support tickets into 6 queues (`/triage`), and answering policy or order-status questions with `[Pxx]` citations (`/ask`).
- **Synthetic data statement:** All orders (`4,080` raw / `4,000` cleaned), support tickets (`900`), and care policies (`P01`–`P12`) are synthetically generated (`src/generate_data.py`) and contain no real customer records.
- **Metrics:** Refund-risk champion `XGBoost (Tuned)` achieves `0.7672 ± 0.0300` 5-fold CV ROC AUC, `0.7814` test ROC AUC, and `6,465` INR minimum test cost at `RISK_THRESHOLD = 0.2` (`0.4588` recall, `0.3824` precision); ticket classifier `all-MiniLM-L6-v2` + MLP achieves `0.9777` test macro-F1; section-based RAG achieves `12/12 (100.0%)` Hit@1 and Hit@3.
- **Part B fairness findings (`docs/modelling_report.md` Section 5):** Evaluated across `city_tier` at `RISK_THRESHOLD = 0.2`: Metro (`n=634`, 67 positives) has demographic parity `0.1136`, recall `0.4328`, precision `0.4028`; Tier-2 (`n=166`, 18 positives) has demographic parity `0.1807`, recall `0.5556`, precision `0.3333` (absolute gaps: `6.72 pp` demographic parity, `12.27 pp` recall, `6.94 pp` precision). Gaps are indicative only due to the small Tier-2 positive count (`18`) and should be mitigated with group-specific threshold or equalized-odds calibration on a validation split.
- **Known limitations:** `RISK_THRESHOLD = 0.2` was selected directly on the test set (optimistic bias); `src/agent.py` uses a deterministic `mock_llm` rather than a live generative LLM; and multi-issue tickets can be misrouted toward the stronger secondary clause.
- **Human-oversight rule:** Predictions where `is_high_risk` is `true` (`risk_probability >= 0.2`) or any automated compensation/refund recommendation from `/ask` are advisory only. A human care specialist must review the order before approving payouts, account blocks, or escalations.

## Monitoring and retraining
| Signal Tracked Over Time | Baseline Reference | Concrete Retraining / Action Trigger |
|---|---|---|
| **Order refund rate & predicted high-risk rate** | `10.69%` train positive rate (`docs/modelling_report.md` Section 2.1) | Rolling 7-day actual refund rate or predicted `is_high_risk` rate shifts by `> ±3.0 pp` from baseline, or calibration error degrades `> 0.05`, triggering `src/train.py` retraining and threshold recalibration. |
| **Delivery delay distribution (`delay_min`, `delay_ratio`)** | Top permutation-importance drivers (`docs/modelling_report.md` Section 4.2) | Population Stability Index (PSI) `> 0.20` or median `delay_min` shift `> 10 min` over 14 days triggers feature/model retraining on recent orders. |
| **Ticket category mix & low-confidence rate** | Balanced 6-class distribution (`16.7%` each, `docs/text_report.md` Section 3) | Any single category share shifts `> ±10 pp` over 14 days, or `> 5%` of `/triage` calls return max softmax confidence `< 0.70`, triggering `src/text.py` retraining with newly labeled tickets. |
| **RAG out-of-scope / refusal rate** | `MIN_SCORE = 0.30` (`docs/rag_report.md` Section 4) | Refusal rate (`No policy found for this question.`) exceeds `15%` of weekly `/ask` queries or `data/raw/policies.md` is updated, triggering immediate re-indexing of policy embeddings. |

## Versioning
- **Tracked in Git:** Source code (`src/*.py`, `app.py`), prompt templates (`prompts/`), documentation (`README.md`, `docs/*.md`), dependency manifests (`requirements.txt`), and lightweight metadata registries (`models/model_registry.md`, `models/ticket_classifier_meta.json`).
- **Tracked in DVC (not raw Git):** Large or mutable data and binary model artifacts—`data/raw/*.csv`, `data/processed/*.csv`, `data/processed/policy_vectors.npy`, and serialized weights (`models/model_v1.pkl`, `models/model_v2.pkl`, `models/segmenter.pkl`, `models/ticket_tfidf_v1.pkl`, `models/ticket_mlp_v1.pt`).
- **Why code alone cannot reproduce a trained model:** Model weights, scalers, K-Means centroids, and feature-column alignments depend on the exact training data snapshot, row ordering, and preprocessing state (`data/processed/orders_model.csv`, `data/raw/tickets.csv`); running identical training code against a different data version yields different learned parameters and decision boundaries.

## Responsible AI checklist
| # | Criterion | Status | Evidence / Reason |
|---:|---|---|---|
| 1 | Data representativeness | `not met` | Dataset is 100% synthetic (`src/generate_data.py`), and Tier-2 has only `166` test orders (`18` positives), so it does not fully represent live production traffic. |
| 2 | Missing data and outliers handled | `met` | Cleaned orders pipeline (`data/processed/orders_clean.csv`, `src/features.py`) enforces zero missing values; `clean_text` (`docs/text_report.md` Section 1) strips noisy URLs, mentions, and digits. |
| 3 | Bias evaluated on all groups | `not met` | Fairness was audited across `city_tier` (`docs/modelling_report.md` Section 5), but not across all sensitive/customer attributes (`customer_age`, `membership_level`, `city`). |
| 4 | Stability under cross-validation | `met` | 5-fold stratified CV ROC AUC (`mean ± std`) is reported for all Part B models (`docs/modelling_report.md` Section 2.2–2.3; champion `0.7672 ± 0.0300`). |
| 5 | Explainability | `met` | L1/L2 feature selection, Random Forest impurity & permutation importance (`docs/modelling_report.md` Section 4), and `[Pxx]` policy citations + tool `trace` (`src/agent.py`, `docs/api_log.md`). |
| 6 | Privacy | `met` | Synthetic data only with no real PII; `clean_text` (`src/text.py`) removes `@mentions`, URLs, and order IDs prior to text embedding. |
| 7 | Human oversight for high-risk decisions | `met` | Documented in `## Model card`: `is_high_risk` (`risk_probability >= 0.2`) and agent compensation outputs are advisory and require human care-agent approval. |
| 8 | Continuous monitoring | `met` | Concrete drift signals and retraining triggers are defined in `## Monitoring and retraining` (automated live telemetry pipeline is pending deployment). |
