# Data Audit & Cleaning Report

## 1. Raw Dataset Audit (`audit_orders(raw_orders)`)

- **Raw shape:** `(4080, 21)` (4,080 rows, 21 columns)
- **Exact duplicate rows:** `80` (removed in `clean_orders()`, leaving `4,000` unique rows with unique `order_id`)

### Column Data Types & Missing Counts

| Column | Dtype | Missing Count |
| :--- | :--- | ---: |
| `order_id` | `object` | 0 |
| `customer_id` | `object` | 0 |
| `order_date` | `object` | 0 |
| `order_hour` | `int64` | 0 |
| `city` | `object` | 0 |
| `city_tier` | `object` | 0 |
| `cuisine_category` | `object` | 0 |
| `membership_level` | `object` | 0 |
| `payment_mode` | `object` | 0 |
| `weather` | `object` | 0 |
| `items_count` | `int64` | 0 |
| `order_value_inr` | `int64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_eta_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 169 |
| `customer_age` | `float64` | 195 |
| `customer_tenure_days` | `int64` | 0 |
| `orders_last_90d` | `int64` | 0 |
| `avg_order_value_inr` | `int64` | 0 |
| `refund_requested` | `int64` | 0 |

### Numeric Summary (`df.describe()`)

| Stat | `order_hour` | `items_count` | `order_value_inr` | `delivery_distance_km` | `promised_eta_min` | `actual_delivery_min` | `restaurant_rating` | `customer_age` | `customer_tenure_days` | `orders_last_90d` | `avg_order_value_inr` | `refund_requested` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `count` | 4080 | 4080 | 4080 | 4080 | 4080 | 4080 | 3911 | 3885 | 4080 | 4080 | 4080 | 4080 |
| `mean` | 17.28 | 3.59 | 397.34 | 4.13 | 36.51 | 50.96 | 4.08 | 40.80 | 557.57 | 10.91 | 370.72 | 0.11 |
| `std` | 3.78 | 1.58 | 370.40 | 2.37 | 9.92 | 18.84 | 0.49 | 13.89 | 293.42 | 5.78 | 184.17 | 0.31 |
| `min` | 10.00 | 1.00 | 95.00 | 0.40 | 15.00 | 13.00 | 2.50 | 18.00 | 3.00 | 1.00 | 156.00 | 0.00 |
| `25%` | 14.00 | 2.00 | 244.75 | 2.40 | 29.00 | 39.00 | 3.70 | 28.00 | 417.75 | 5.00 | 262.00 | 0.00 |
| `50%` | 18.00 | 3.00 | 312.00 | 3.70 | 35.00 | 49.00 | 4.10 | 41.00 | 588.00 | 13.00 | 298.50 | 0.00 |
| `75%` | 20.00 | 5.00 | 430.00 | 5.40 | 42.00 | 59.00 | 4.40 | 53.00 | 755.00 | 15.00 | 355.00 | 0.00 |
| `max` | 23.00 | 9.00 | 8874.00 | 14.00 | 80.00 | 290.00 | 5.00 | 65.00 | 1309.00 | 22.00 | 963.00 | 1.00 |

---

## 2. Cleaning & Feature Engineering Decisions

### Missing-Value Imputation
- **`restaurant_rating` (169 missing):** Imputed with the **median (`4.1`)** because ratings are slightly left-skewed (`skew = -0.1368`) and bounded on `[2.5, 5.0]` in 0.1 increments; the median is robust to low-rating tails and preserves the discrete 0.1-step rating scale.
- **`customer_age` (195 missing):** Imputed with the **median (`41.0`)** because it yields an exact whole-year age (unlike the fractional mean `40.87`) and remains insensitive to age distribution tails.

### Outlier Flagging (`is_high_value_order`)
- Using the `1.5 * IQR` rule on deduplicated `order_value_inr` (`Q1 = 245.0`, `Q3 = 429.0`, `IQR = 184.0`, upper bound `= 705.0`), **410 orders** are flagged as `is_high_value_order = True`.
- These outliers are **flagged rather than deleted** because high-value orders (up to `8,874 INR`) represent legitimate bulk or group orders—deleting them would distort revenue totals, customer average order value, and refund-risk modeling for large baskets.

### `distance_band` Bin Edges
- `delivery_distance_km` spans `0.4 km` to `14.0 km`. Manual edges `[0.0, 2.5, 5.0, 8.0, inf]` with `include_lowest=True` and labels `["Short", "Medium", "Long", "Very Long"]` partition the full range with zero missing values (`Short`: 1,155, `Medium`: 1,668, `Long`: 898, `Very Long`: 279).

### Ordinal Encoding of `membership_level`
Alphabetical integer encoding (e.g., `LabelEncoder`) would assign `Basic = 0`, `Gold = 1`, `Silver = 2`, falsely placing `Silver` above `Gold`. Explicitly mapping `Basic -> 0`, `Silver -> 1`, `Gold -> 2` preserves the true monotonic business hierarchy (`Basic < Silver < Gold`) so linear and tree models interpret tier progression accurately.

### Avoiding Feature Scaling in `build_features`
`build_features()` intentionally does **not** scale numeric features because fitting a scaler (e.g., `StandardScaler`) across all 4,000 rows before splitting would leak test-set mean and variance into training; scaling must be fit exclusively on the training split inside the modeling pipeline. As a known simplification, full-dataset cleaning (median imputation and IQR bounds) and customer-level segmentation are computed across all 4,000 rows prior to train/test splitting.
