# Exploratory Data Analysis (EDA) Findings

Analysis performed on the cleaned dataset (`data/processed/orders_clean.csv`, 4,000 rows, 0 missing values).

## (a) Five-Number Summary & Skewness

| Feature | Min | Q1 (25%) | Median (50%) | Q3 (75%) | Max | Skewness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 95.0 | 245.0 | 311.0 | 429.0 | 8874.0 | 12.5939 |
| `delivery_distance_km` | 0.4 | 2.4 | 3.7 | 5.4 | 14.0 | 1.0649 |
| `actual_delivery_min` | 13.0 | 39.0 | 49.0 | 59.0 | 290.0 | 2.5992 |
| `restaurant_rating` | 2.5 | 3.8 | 4.1 | 4.4 | 5.0 | -0.1438 |

**Most skewed feature:** `order_value_inr` is the most skewed (`skewness = 12.5939`) because most orders cluster around `245–429 INR` while a long right tail of large/group orders extends up to `8,874 INR`.

---

## (b) Outlier Counts by 1.5 * IQR Rule

Bounds computed as `Q1 - 1.5 * IQR` and `Q3 + 1.5 * IQR`:

| Feature | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outlier Count |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 245.0 | 429.0 | 184.0 | -31.0 | 705.0 | 410 |
| `delivery_distance_km` | 2.4 | 5.4 | 3.0 | -2.1 | 9.9 | 105 |
| `actual_delivery_min` | 39.0 | 59.0 | 20.0 | 9.0 | 89.0 | 105 |
| `restaurant_rating` | 3.8 | 4.4 | 0.6 | 2.9 | 5.3 | 23 |

---

## (c) Numeric Correlations with `refund_requested` (Sorted by `|r|`)

| Feature | Correlation (`r`) | `|r|` |
| :--- | ---: | ---: |
| `actual_delivery_min` | 0.3323 | 0.3323 |
| `restaurant_rating` | -0.1200 | 0.1200 |
| `order_hour` | 0.0784 | 0.0784 |
| `items_count` | 0.0503 | 0.0503 |
| `avg_order_value_inr` | 0.0366 | 0.0366 |
| `orders_last_90d` | -0.0364 | 0.0364 |
| `customer_tenure_days` | -0.0175 | 0.0175 |
| `delivery_distance_km` | 0.0161 | 0.0161 |
| `promised_eta_min` | 0.0143 | 0.0143 |
| `customer_age` | -0.0072 | 0.0072 |
| `order_value_inr` | 0.0032 | 0.0032 |

---

## (d) Refund Rate (%) by Group

### By `city_tier`

| `city_tier` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Metro | 3,183 | 320 | 10.05% |
| Tier-2 | 817 | 107 | 13.10% |

### By `payment_mode`

| `payment_mode` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Card | 743 | 80 | 10.77% |
| Cash on Delivery | 694 | 84 | 12.10% |
| UPI | 2,157 | 217 | 10.06% |
| Wallet | 406 | 46 | 11.33% |

### By `weather`

| `weather` | Orders | Refunds | Refund Rate (%) |
| :--- | ---: | ---: | ---: |
| Clear | 3,230 | 314 | 9.72% |
| Rain | 770 | 113 | 14.68% |
