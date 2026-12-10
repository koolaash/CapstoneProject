"""Data loading, auditing, and cleaning utilities for food delivery orders and tickets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

RAW_ORDERS_PATH = Path("data/raw/orders.csv")
RAW_TICKETS_PATH = Path("data/raw/tickets.csv")
CLEAN_ORDERS_PATH = Path("data/processed/orders_clean.csv")


def read_orders(path: str | Path = RAW_ORDERS_PATH) -> pd.DataFrame:
    """Load the orders CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str | Path = RAW_TICKETS_PATH) -> pd.DataFrame:
    """Load the support tickets CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> dict[str, Any]:
    """Return structural and statistical audit metrics for an orders DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_counts": df.isna().sum(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_describe": df.describe(),
    }


def clean_orders(
    df: pd.DataFrame,
    output_path: str | Path | None = CLEAN_ORDERS_PATH,
) -> pd.DataFrame:
    """Clean raw orders, impute missing values, flag high-value outliers, and save CSV.

    Steps:
    1. Drop exact duplicate rows, keeping the first occurrence.
    2. Parse ``order_date`` with explicit ``%d-%m-%Y`` format.
    3. Impute missing ``restaurant_rating`` and ``customer_age`` with their medians.
    4. Flag ``order_value_inr`` outliers using the 1.5 * IQR rule in ``is_high_value_order``.
    """
    cleaned = df.drop_duplicates(keep="first").copy()
    cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")

    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(
        cleaned["restaurant_rating"].median()
    )
    cleaned["customer_age"] = cleaned["customer_age"].fillna(
        cleaned["customer_age"].median()
    )

    q1 = cleaned["order_value_inr"].quantile(0.25)
    q3 = cleaned["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < lower_bound)
        | (cleaned["order_value_inr"] > upper_bound)
    )

    if len(cleaned) != 4000:
        raise ValueError(f"Expected 4000 cleaned rows, got {len(cleaned)}")
    if int(cleaned.isna().sum().sum()) != 0:
        raise ValueError("Cleaned orders DataFrame still contains missing values.")
    if not cleaned["order_id"].is_unique:
        raise ValueError("Cleaned orders DataFrame does not have unique order_id values.")

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out_file, index=False)

    return cleaned


if __name__ == "__main__":
    raw_df = read_orders()
    audit = audit_orders(raw_df)
    print(f"Raw shape: {audit['shape']}")
    print(f"Duplicate rows: {audit['duplicate_rows']}")
    print("Missing counts:\n", audit["missing_counts"][audit["missing_counts"] > 0])
    clean_df = clean_orders(raw_df)
    print(f"Clean shape: {clean_df.shape}")
    print(f"High value orders flagged: {int(clean_df['is_high_value_order'].sum())}")
