"""Inference utilities for single-order and batch refund-risk prediction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.features import build_features
from src.train import prepare_features

RISK_THRESHOLD = 0.2
MODEL_PATHS = {
    "v1": Path("models/model_v1.pkl"),
    "v2": Path("models/model_v2.pkl"),
}
CUSTOMER_SEGMENTS_PATH = Path("data/processed/customer_segments.csv")
SEGMENTER_PATH = Path("models/segmenter.pkl")

_MODEL_CACHE: dict[str, dict[str, Any]] = {}
_SEGMENT_MAP_CACHE: dict[str, str] | None = None
_SEGMENTER_CACHE: dict[str, Any] | None = None


def load_model(version: str = "v2") -> dict[str, Any]:
    """Load and cache a saved model artifact ('v1' or 'v2') via joblib."""
    if version not in MODEL_PATHS:
        raise ValueError(f"Unsupported model version '{version}'. Choose from {list(MODEL_PATHS)}.")
    if version not in _MODEL_CACHE:
        _MODEL_CACHE[version] = joblib.load(MODEL_PATHS[version])
    return _MODEL_CACHE[version]


def _get_segment_map() -> dict[str, str]:
    """Load and cache customer_id -> segment mapping."""
    global _SEGMENT_MAP_CACHE
    if _SEGMENT_MAP_CACHE is None:
        seg_df = pd.read_csv(CUSTOMER_SEGMENTS_PATH)
        _SEGMENT_MAP_CACHE = dict(zip(seg_df["customer_id"], seg_df["segment"]))
    return _SEGMENT_MAP_CACHE


def _get_segmenter() -> dict[str, Any]:
    """Load and cache the fitted K-Means segmenter bundle."""
    global _SEGMENTER_CACHE
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(SEGMENTER_PATH)
    return _SEGMENTER_CACHE


def _attach_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Attach customer segment by cached lookup in customer_segments.csv (with segmenter fallback)."""
    merged = df.copy()
    seg_map = _get_segment_map()
    merged["segment"] = merged["customer_id"].map(seg_map)

    if merged["segment"].isna().any():
        segmenter = _get_segmenter()
        missing_mask = merged["segment"].isna()
        X_seg = merged.loc[missing_mask, segmenter["features"]]
        X_seg_scaled = segmenter["scaler"].transform(X_seg)
        clusters = segmenter["kmeans"].predict(X_seg_scaled)
        merged.loc[missing_mask, "segment"] = [
            segmenter["cluster_names"][int(c)] for c in clusters
        ]
    return merged


def _build_model_matrix(
    raw_orders: pd.DataFrame, feature_columns: list[str]
) -> pd.DataFrame:
    """Run Part A feature engineering, segment lookup, and column alignment."""
    orders_df = raw_orders.copy()
    if "refund_requested" not in orders_df.columns:
        orders_df["refund_requested"] = 0

    feat_df = build_features(orders_df, output_path=None)
    feat_df = _attach_segments(feat_df)
    return prepare_features(feat_df, feature_columns=feature_columns)


def predict_one(order_dict: dict[str, Any], version: str = "v2") -> float:
    """Predict refund risk probability for a single cleaned order dictionary."""
    artifact = load_model(version)
    df_one = pd.DataFrame([order_dict])
    X = _build_model_matrix(df_one, artifact["feature_columns"])
    prob = float(artifact["model"].predict_proba(X)[:, 1][0])
    return prob


def predict_batch(
    input_csv: str | Path,
    output_csv: str | Path,
    version: str = "v2",
) -> np.ndarray:
    """Predict refund risk probabilities and flags for a CSV of cleaned orders."""
    artifact = load_model(version)
    df = pd.read_csv(input_csv)
    X = _build_model_matrix(df, artifact["feature_columns"])
    probs = artifact["model"].predict_proba(X)[:, 1]
    flags = (probs >= RISK_THRESHOLD).astype(int)

    out_df = df.copy()
    out_df["refund_risk_prob"] = probs
    out_df["risk_flag"] = flags

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
    return probs


if __name__ == "__main__":
    clean_df = pd.read_csv("data/processed/orders_clean.csv").drop(
        columns=["refund_requested"]
    )
    sample_20 = clean_df.head(20).copy()

    tmp_dir = Path("data/processed/_tmp_verify")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    in_csv = tmp_dir / "sample_20.csv"
    out_csv = tmp_dir / "sample_20_preds.csv"
    sample_20.to_csv(in_csv, index=False)

    batch_probs = predict_batch(in_csv, out_csv, version="v2")
    single_probs = np.array(
        [predict_one(row, version="v2") for row in sample_20.to_dict(orient="records")]
    )
    max_diff = float(np.max(np.abs(batch_probs - single_probs)))
    print(f"Verified 20 orders: max |predict_batch - predict_one| = {max_diff:.3e}")
    assert max_diff < 1e-9, f"Parity check failed: {max_diff}"

    # Clean up temporary verification files
    in_csv.unlink()
    out_csv.unlink()
    tmp_dir.rmdir()
    print("Parity check PASSED (< 1e-9).")
