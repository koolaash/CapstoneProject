"""Feature engineering pipeline for cleaned food delivery orders."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data import CLEAN_ORDERS_PATH

FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")

DISTANCE_BINS = [0.0, 2.5, 5.0, 8.0, float("inf")]
DISTANCE_LABELS = ["Short", "Medium", "Long", "Very Long"]
MEMBERSHIP_MAP = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_COLUMNS = ["city_tier", "cuisine_category", "payment_mode", "weather"]


def build_features(
    df: pd.DataFrame,
    output_path: str | Path | None = FEATURES_ORDERS_PATH,
) -> pd.DataFrame:
    """Create temporal, delivery-delay, value, ordinal, and one-hot features.

    Expects a cleaned orders DataFrame (such as the output of ``clean_orders``).
    Does NOT apply feature scaling so downstream train/test splits remain leak-free.
    """
    feat = df.copy()

    order_dt = pd.to_datetime(feat["order_date"])
    feat["order_month"] = order_dt.dt.month
    feat["order_dayofweek"] = order_dt.dt.dayofweek
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    feat["delay_min"] = feat["actual_delivery_min"] - feat["promised_eta_min"]
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"]
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"]

    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
    )
    if feat["distance_band"].isna().any():
        raise ValueError("distance_band contains missing values.")

    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_MAP)
    if feat["membership_level_code"].isna().any():
        raise ValueError("Unrecognized membership_level encountered during encoding.")

    feat = pd.get_dummies(feat, columns=ONE_HOT_COLUMNS, dtype=int)

    required_cols = {"customer_id", "order_id", "refund_requested"}
    missing_req = required_cols - set(feat.columns)
    if missing_req:
        raise ValueError(f"Missing required retained columns: {sorted(missing_req)}")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        feat.to_csv(out_file, index=False)

    return feat


if __name__ == "__main__":
    clean_df = pd.read_csv(CLEAN_ORDERS_PATH)
    features_df = build_features(clean_df)
    print(f"Features shape: {features_df.shape}")
    print("distance_band counts:\n", features_df["distance_band"].value_counts())
    print(f"Total missing values: {int(features_df.isna().sum().sum())}")
