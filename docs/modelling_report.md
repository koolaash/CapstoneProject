# Part B Modelling Report: Customer Segmentation & Refund-Risk Prediction

All experiments use `random_state=42`, Indian Rupees (INR) for monetary values, and outputs directly captured from `src/segments.py`, `src/train.py`, and `src/predict.py`.

---

## 1. Customer Segmentation (`src/segments.py`)

### 1.1 Customer-Level Aggregation & K Selection
Aggregating `data/processed/orders_features.csv` (4,000 orders) by `customer_id` produces **1,048** unique customers with `orders_last_90d`, `avg_order_value_inr`, and `customer_tenure_days`. After `StandardScaler` standardisation, K-Means (`random_state=42`, `n_init=10`) was evaluated for $K = 2 \dots 6$:

| $K$ | Inertia | Silhouette Score |
|---:|---:|---:|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7000 |
| 4 | 362.4480 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

**Chosen $K = 3$:** Inertia drops sharply from $K=2$ (1473.63) to $K=3$ (465.91) and flattens for $K \ge 4$, forming a clear elbow. At the same time, $K=3$ achieves the highest silhouette score (**0.7000**), indicating well-separated, cohesive customer clusters.

### 1.2 Segment Profiles

| Segment | Customer Count | Mean `orders_last_90d` | Mean `avg_order_value_inr` (INR) | Mean `customer_tenure_days` | Order-Level Refund Rate |
|---|---:|---:|---:|---:|---:|
| **High-Value** | 270 | 5.12 | 740.00 | 510.99 | 12.78% (0.1278) |
| **Loyal Frequent** | 412 | 14.00 | 278.58 | 704.57 | 9.90% (0.0990) |
| **New Casual** | 366 | 2.22 | 325.95 | 60.99 | 11.41% (0.1141) |

Saved outputs: `data/processed/orders_model.csv` (4000 × 41), `data/processed/customer_segments.csv` (1048 × 2), and `models/segmenter.pkl`.

---

## 2. Refund-Risk Modeling (`src/train.py`)

### 2.1 Train / Test Split & Class Imbalance
`data/processed/orders_model.csv` was split 80/20 (`random_state=42`, stratified on `refund_requested`) with `segment` one-hot encoded (36 model features):

- **Train set (3,200 rows):** `0` (No Refund) = **2,858**, `1` (Refund Requested) = **342** (10.69% positive)
- **Test set (800 rows):** `0` (No Refund) = **715**, `1` (Refund Requested) = **85** (10.63% positive)

**Always-No-Refund Baseline Test Accuracy:** **0.8938** (89.38%).  
Accuracy is a poor metric here because the dataset is heavily imbalanced (~89.4% non-refunds), so a trivial classifier that never predicts a refund scores 89.38% accuracy while catching 0% of actual refund requests. In business terms, missing every refund incurs the full INR 120 false-negative penalty on all 85 test positives (INR 10,200) without flagging a single risky order.

### 2.2 Untuned Baseline Models

**LogisticRegression (Standardised on Train Only) — Test Confusion Matrix:**

| Actual \ Predicted | Predicted 0 (No Refund) | Predicted 1 (Refund) |
|---|---:|---:|
| **Actual 0 (No Refund)** | 713 | 2 |
| **Actual 1 (Refund)** | 67 | 18 |

**Baseline Comparison (Test Threshold = 0.50, 5-Fold Stratified CV on Train):**

| Model | Precision | Recall | F1 | Test ROC AUC | 5-Fold CV ROC AUC (Mean ± Std) | Train ROC AUC | Overfit Gap (Train − Test) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LogisticRegression** | 0.9000 | 0.2118 | 0.3429 | 0.7901 | **0.7636 ± 0.0245** | 0.7867 | -0.0034 |
| **RandomForest** (`oob_score=True`) | 0.9000 | 0.2118 | 0.3429 | 0.7486 | 0.7232 ± 0.0251 | 1.0000 | 0.2514 |
| **XGBoost** | 0.6923 | 0.2118 | 0.3243 | 0.7103 | 0.7032 ± 0.0252 | 1.0000 | 0.2897 |

`LogisticRegression` is the best untuned baseline by 5-fold CV ROC AUC (**0.7636**) and is saved as `models/model_v1.pkl`.

### 2.3 Hyperparameter Tuning & Champion Selection
**Scoring Metric Justification:** We use `roc_auc` for 5-fold stratified CV because refund requests are imbalanced (~10.7% positive) and `roc_auc` evaluates rank-ordering across all probability thresholds independently of class prevalence, allowing us to decouple model discrimination from cost-based threshold selection.

- **RandomForest (`GridSearchCV`, 27 combinations):** `n_estimators` ∈ `[100, 200, 300]`, `max_depth` ∈ `[5, 10, None]`, `min_samples_leaf` ∈ `[1, 3, 5]`.
  - `best_params_`: `{'max_depth': 5, 'min_samples_leaf': 5, 'n_estimators': 100}`
  - 5-Fold CV ROC AUC: **0.7629 ± 0.0295**
  - Test Metrics (at 0.50): Precision = `1.0000`, Recall = `0.1765`, F1 = `0.3000`, Test ROC AUC = `0.7804`
- **XGBoost (`RandomizedSearchCV`, `n_iter=20`):**
  - `best_params_`: `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 4, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`
  - 5-Fold CV ROC AUC: **0.7672 ± 0.0300**
  - Test Metrics (at 0.50): Precision = `1.0000`, Recall = `0.2000`, F1 = `0.3333`, Test ROC AUC = `0.7814`

**Champion Model (selected by CV score):** **XGBoost (Tuned)** (`0.7672 > 0.7629`), saved as `models/model_v2.pkl`.

---

## 3. Cost-Based Decision Threshold (`RISK_THRESHOLD`)

Using `Cost = FP * 15 + FN * 120` (INR) on the test set for the champion (`XGBoost (Tuned)`):

| Threshold | TN | FP | FN | TP | Precision | Recall | F1 | Total Cost (INR) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0.2** | 652 | 63 | 46 | 39 | 0.3824 | 0.4588 | 0.4171 | **6,465** |
| 0.3 | 693 | 22 | 58 | 27 | 0.5510 | 0.3176 | 0.4030 | 7,290 |
| 0.4 | 711 | 4 | 64 | 21 | 0.8400 | 0.2471 | 0.3818 | 7,740 |
| 0.5 | 715 | 0 | 68 | 17 | 1.0000 | 0.2000 | 0.3333 | 8,160 |

**Chosen `RISK_THRESHOLD = 0.2`** (minimum cost of **6,465 INR**), recorded in `src/predict.py`.  
*Limitation:* Selecting `RISK_THRESHOLD` directly on the test set introduces optimistic bias; in production, the threshold should be chosen on a dedicated validation split or out-of-fold CV predictions.

---

## 4. Regularization & Model Interpretation

### 4.1 L2 vs L1 Logistic Regression (`C=0.1`, `solver="liblinear"`)
- **L2 zero coefficients:** **0** of 36
- **L1 zero coefficients:** **24** of 36
- **Features removed by L1 (24):** `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_High-Value`, `segment_Loyal Frequent`, `segment_New Casual`.

### 4.2 Random Forest OOB Score, Impurity & Permutation Importance
- **Untuned Random Forest `oob_score_`:** **0.9044**

| Rank | Feature | Impurity Importance | Test Permutation Importance (ROC AUC, Mean ± Std) |
|---:|---|---:|---:|
| 1 | `delay_ratio` | 0.1101 | 0.0441 ± 0.0153 |
| 2 | `delay_min` | 0.1077 | 0.0457 ± 0.0184 |
| 3 | `actual_delivery_min` | 0.0858 | 0.0235 ± 0.0082 |
| 4 | `value_per_item` | 0.0562 | -0.0097 ± 0.0100 |
| 5 | `order_value_inr` | 0.0552 | -0.0001 ± 0.0081 |
| 6 | `delivery_distance_km` | 0.0546 | -0.0072 ± 0.0070 |
| 7 | `avg_order_value_inr` | 0.0542 | -0.0000 ± 0.0065 |
| 8 | `customer_tenure_days` | 0.0521 | -0.0058 ± 0.0053 |
| 9 | `restaurant_rating` | 0.0516 | 0.0278 ± 0.0101 |
| 10 | `promised_eta_min` | 0.0490 | -0.0041 ± 0.0072 |

**Business Sense:** Delivery lateness (`delay_ratio`, `delay_min`, `actual_delivery_min`) and `restaurant_rating` dominate both impurity and permutation importance, which aligns directly with food-delivery operations where late arrivals and lower-rated kitchens drive customer complaints and refund requests.  
**Features with No Real Signal on Test ROC AUC:** Among the top 10 impurity features, `value_per_item` (-0.0097), `delivery_distance_km` (-0.0072), `customer_tenure_days` (-0.0058), `promised_eta_min` (-0.0041), `order_value_inr` (-0.0001), and `avg_order_value_inr` (-0.0000) have zero or negative permutation importance, showing that impurity importance over-credits continuous high-cardinality variables that do not improve out-of-sample discrimination.

---

## 5. Fairness Audit (`city_tier` at `RISK_THRESHOLD = 0.2`)

| `city_tier` | Test Sample Size | Positive Count | Demographic Parity (Predicted Risky Rate) | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| **Metro** | 634 | 67 | 0.1136 (11.36%) | 0.4328 | 0.4028 |
| **Tier-2** | 166 | 18 | 0.1807 (18.07%) | 0.5556 | 0.3333 |
| **Absolute Gap** | — | — | **0.0672** (6.72 pp) | **0.1227** (12.27 pp) | **0.0694** (6.94 pp) |

**Assessment & Mitigation:** Tier-2 orders are flagged as risky at a higher rate (+6.72 pp) with higher recall (+12.27 pp) and lower precision (-6.94 pp) than Metro orders; while a 12.27 pp recall gap warrants attention, these gaps are **indicative only** because Tier-2 has only 166 test orders and 18 positives. A concrete mitigation is to apply group-specific threshold calibration (or post-processing equalized-odds calibration) across `city_tier` on a validation set so recall and false-positive rates remain balanced without degrading overall cost.

---

## 6. Model Registry & Inference Verification

- **Model Registry:** Saved in `models/model_registry.md` (`v1`: `LogisticRegression`, `v2`: `XGBoost (Tuned)`).
- **Inference Parity (`src/predict.py`):** Verified `predict_batch` and `predict_one` on 20 cleaned orders; maximum absolute probability difference was **`0.000e+00`** (well within `1e-9`).
