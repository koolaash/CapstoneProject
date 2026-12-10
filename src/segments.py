"""Customer segmentation pipeline using K-Means clustering."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES_ORDERS_PATH = Path("data/processed/orders_features.csv")
MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

SEGMENT_FEATURES = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]
RANDOM_STATE = 42
CHOSEN_K = 3


def build_customer_table(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level data to one row per customer_id."""
    cust = (
        df.groupby("customer_id", as_index=False)[SEGMENT_FEATURES]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(
    X_scaled: Any, k_values: range = range(2, 7)
) -> pd.DataFrame:
    """Run K-Means for each K in k_values and record inertia and silhouette score."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append(
            {
                "k": k,
                "inertia": float(km.inertia_),
                "silhouette_score": float(silhouette_score(X_scaled, labels)),
            }
        )
    return pd.DataFrame(rows)


def assign_cluster_names(cust_df: pd.DataFrame) -> dict[int, str]:
    """Map numeric K-Means cluster IDs to short business segment names."""
    means = cust_df.groupby("cluster")[SEGMENT_FEATURES].mean()
    # Identify each cluster deterministically by its dominant business characteristic
    high_value_id = int(means["avg_order_value_inr"].idxmax())
    remaining = [c for c in means.index if c != high_value_id]
    loyal_id = int(means.loc[remaining, "orders_last_90d"].idxmax())
    new_id = int([c for c in remaining if c != loyal_id][0])
    return {
        new_id: "New Casual",
        loyal_id: "Loyal Frequent",
        high_value_id: "High-Value",
    }


def run_segmentation(
    features_path: str | Path = FEATURES_ORDERS_PATH,
    model_orders_path: str | Path = MODEL_ORDERS_PATH,
    customer_segments_path: str | Path = CUSTOMER_SEGMENTS_PATH,
    segmenter_path: str | Path = SEGMENTER_PATH,
) -> dict[str, Any]:
    """Execute full customer segmentation pipeline and save artifacts."""
    orders_df = pd.read_csv(features_path)
    cust_df = build_customer_table(orders_df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(cust_df[SEGMENT_FEATURES])

    k_eval_df = evaluate_k_range(X_scaled, range(2, 7))

    kmeans = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=10)
    cust_df["cluster"] = kmeans.fit_predict(X_scaled)
    cluster_names = assign_cluster_names(cust_df)
    cust_df["segment"] = cust_df["cluster"].map(cluster_names)

    customer_segments = cust_df[["customer_id", "segment"]].copy()
    orders_model = orders_df.merge(customer_segments, on="customer_id", how="left")
    if orders_model["segment"].isna().any():
        raise ValueError("Some orders could not be matched to a customer segment.")

    profile = (
        cust_df.groupby("segment")
        .agg(
            customer_count=("customer_id", "count"),
            orders_last_90d_mean=("orders_last_90d", "mean"),
            avg_order_value_inr_mean=("avg_order_value_inr", "mean"),
            customer_tenure_days_mean=("customer_tenure_days", "mean"),
        )
        .reset_index()
    )
    refund_rates = (
        orders_model.groupby("segment")["refund_requested"]
        .mean()
        .rename("order_refund_rate")
        .reset_index()
    )
    profile = profile.merge(refund_rates, on="segment")

    Path(model_orders_path).parent.mkdir(parents=True, exist_ok=True)
    orders_model.to_csv(model_orders_path, index=False)

    Path(customer_segments_path).parent.mkdir(parents=True, exist_ok=True)
    customer_segments.to_csv(customer_segments_path, index=False)

    Path(segmenter_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "scaler": scaler,
            "kmeans": kmeans,
            "cluster_names": cluster_names,
            "features": SEGMENT_FEATURES,
        },
        segmenter_path,
    )

    return {
        "customer_count": len(cust_df),
        "orders_model_shape": orders_model.shape,
        "k_eval": k_eval_df,
        "profile": profile,
    }


if __name__ == "__main__":
    results = run_segmentation()
    print(f"Customer table rows: {results['customer_count']}")
    print(f"orders_model shape: {results['orders_model_shape']}")
    print("\nK-Means evaluation (K=2..6):")
    print(results["k_eval"].to_string(index=False))
    print("\nSegment profiles:")
    print(results["profile"].to_string(index=False))
