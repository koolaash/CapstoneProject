"""Training, tuning, evaluation, fairness, and registry pipeline for refund-risk models."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

MODEL_ORDERS_PATH = Path("data/processed/orders_model.csv")
MODEL_V1_PATH = Path("models/model_v1.pkl")
MODEL_V2_PATH = Path("models/model_v2.pkl")
REGISTRY_PATH = Path("models/model_registry.md")

RANDOM_STATE = 42
TARGET_COL = "refund_requested"
DROP_COLS = [
    "order_id",
    "customer_id",
    "order_date",
    "city",
    "membership_level",
    "distance_band",
    TARGET_COL,
]
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
FP_COST_INR = 15
FN_COST_INR = 120


def prepare_features(
    df: pd.DataFrame, feature_columns: list[str] | None = None
) -> pd.DataFrame:
    """Prepare numeric model feature matrix from orders_model DataFrame."""
    encoded_df = df.copy()
    if "is_high_value_order" in encoded_df.columns:
        encoded_df["is_high_value_order"] = encoded_df["is_high_value_order"].astype(int)

    if "segment" in encoded_df.columns:
        encoded_df = pd.get_dummies(encoded_df, columns=["segment"], dtype=int)

    cols_to_drop = [c for c in DROP_COLS if c in encoded_df.columns]
    X = encoded_df.drop(columns=cols_to_drop)

    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)

    return X


def evaluate_classifier(
    model: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> dict[str, Any]:
    """Compute test metrics, confusion matrix, and 5-fold CV ROC AUC."""
    y_prob_train = model.predict_proba(X_train)[:, 1]
    y_prob_test = model.predict_proba(X_test)[:, 1]
    y_pred_test = (y_prob_test >= 0.5).astype(int)

    cv_scores = cross_val_score(
        model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
    )
    train_auc = float(roc_auc_score(y_train, y_prob_train))
    test_auc = float(roc_auc_score(y_test, y_prob_test))

    return {
        "confusion_matrix": confusion_matrix(y_test, y_pred_test),
        "precision": float(precision_score(y_test, y_pred_test, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred_test, zero_division=0)),
        "f1": float(f1_score(y_test, y_pred_test, zero_division=0)),
        "train_roc_auc": train_auc,
        "test_roc_auc": test_auc,
        "cv_roc_auc_mean": float(cv_scores.mean()),
        "cv_roc_auc_std": float(cv_scores.std()),
        "overfit_gap_train_test": float(train_auc - test_auc),
        "overfit_gap_cv_test": float(cv_scores.mean() - test_auc),
    }


def threshold_cost_analysis(
    y_true: pd.Series, y_prob: np.ndarray, thresholds: list[float] = THRESHOLDS
) -> pd.DataFrame:
    """Evaluate confusion counts, metrics, and INR cost across decision thresholds."""
    rows = []
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = int(fp * FP_COST_INR + fn * FN_COST_INR)
        rows.append(
            {
                "threshold": thr,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "total_cost_inr": cost,
            }
        )
    return pd.DataFrame(rows)


def fairness_audit(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Compute demographic parity, recall, and precision for Metro vs Tier-2."""
    y_pred = (y_prob >= threshold).astype(int)
    groups = {
        "Metro": X_test["city_tier_Metro"] == 1,
        "Tier-2": X_test["city_tier_Tier-2"] == 1,
    }
    rows = []
    for name, mask in groups.items():
        yt = y_test[mask]
        yp = y_pred[mask]
        rows.append(
            {
                "city_tier": name,
                "sample_size": int(mask.sum()),
                "positive_count": int(yt.sum()),
                "predicted_risky_rate": float(yp.mean()),
                "recall": float(recall_score(yt, yp, zero_division=0)),
                "precision": float(precision_score(yt, yp, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def run_training() -> dict[str, Any]:
    """Run full training, tuning, threshold, interpretation, fairness, and saving."""
    df = pd.read_csv(MODEL_ORDERS_PATH)
    X_all = prepare_features(df)
    y_all = df[TARGET_COL].astype(int)
    feature_columns = list(X_all.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X_all,
        y_all,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_all,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Always-no-refund baseline
    always_zero_acc = float(accuracy_score(y_test, np.zeros_like(y_test)))

    # 2. Untuned baseline models
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    rf_base = RandomForestClassifier(
        oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
    )
    xgb_base = XGBClassifier(
        random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1
    )

    baselines = {
        "LogisticRegression": lr_pipe,
        "RandomForest": rf_base,
        "XGBoost": xgb_base,
    }
    baseline_results = {}
    for name, model in baselines.items():
        model.fit(X_train, y_train)
        baseline_results[name] = evaluate_classifier(
            model, X_train, y_train, X_test, y_test, cv
        )

    best_v1_name = max(
        baseline_results, key=lambda k: baseline_results[k]["cv_roc_auc_mean"]
    )
    best_v1_model = baselines[best_v1_name]

    # 3. Hyperparameter tuning
    rf_param_grid = {
        "n_estimators": [100, 200, 300],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 3, 5],
    }
    rf_grid = GridSearchCV(
        RandomForestClassifier(oob_score=True, random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=rf_param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    rf_grid.fit(X_train, y_train)
    rf_tuned_eval = evaluate_classifier(
        rf_grid.best_estimator_, X_train, y_train, X_test, y_test, cv
    )

    xgb_param_dist = {
        "n_estimators": [100, 200, 300],
        "max_depth": [3, 4, 5, 6],
        "learning_rate": [0.03, 0.05, 0.1, 0.15],
        "subsample": [0.7, 0.8, 1.0],
        "colsample_bytree": [0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5],
    }
    xgb_rand = RandomizedSearchCV(
        XGBClassifier(random_state=RANDOM_STATE, eval_metric="logloss", n_jobs=-1),
        param_distributions=xgb_param_dist,
        n_iter=20,
        scoring="roc_auc",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_rand.fit(X_train, y_train)
    xgb_tuned_eval = evaluate_classifier(
        xgb_rand.best_estimator_, X_train, y_train, X_test, y_test, cv
    )

    # Pick champion by CV score
    if rf_grid.best_score_ >= xgb_rand.best_score_:
        champion_name = "RandomForest (Tuned)"
        champion_model = rf_grid.best_estimator_
        champion_eval = rf_tuned_eval
        champion_params = rf_grid.best_params_
    else:
        champion_name = "XGBoost (Tuned)"
        champion_model = xgb_rand.best_estimator_
        champion_eval = xgb_tuned_eval
        champion_params = xgb_rand.best_params_

    # 4. Decision threshold with cost on test set
    champ_prob_test = champion_model.predict_proba(X_test)[:, 1]
    cost_df = threshold_cost_analysis(y_test, champ_prob_test, THRESHOLDS)
    cheapest_row = cost_df.loc[cost_df["total_cost_inr"].idxmin()]
    risk_threshold = float(cheapest_row["threshold"])

    # 5. Regularization (L2 vs L1) & RF interpretation
    scaler_reg = StandardScaler()
    X_train_scaled = scaler_reg.fit_transform(X_train)

    lr_l2 = LogisticRegression(
        penalty="l2", C=0.1, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_l1 = LogisticRegression(
        penalty="l1", C=0.1, solver="liblinear", max_iter=1000, random_state=RANDOM_STATE
    )
    lr_l2.fit(X_train_scaled, y_train)
    lr_l1.fit(X_train_scaled, y_train)

    l2_coefs = lr_l2.coef_.ravel()
    l1_coefs = lr_l1.coef_.ravel()
    l1_zero_features = [
        col for col, w in zip(feature_columns, l1_coefs) if np.isclose(w, 0.0)
    ]

    # RF OOB, top 10 impurity importances, and test-set permutation importance
    rf_for_interp = rf_base
    imp_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "impurity_importance": rf_for_interp.feature_importances_,
        }
    ).sort_values("impurity_importance", ascending=False)
    top10_imp = imp_df.head(10).copy()

    perm = permutation_importance(
        rf_for_interp,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=10,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    perm_map = dict(zip(feature_columns, perm.importances_mean))
    perm_std_map = dict(zip(feature_columns, perm.importances_std))
    top10_imp["perm_importance_mean"] = top10_imp["feature"].map(perm_map)
    top10_imp["perm_importance_std"] = top10_imp["feature"].map(perm_std_map)

    # 6. Fairness check
    fairness_df = fairness_audit(X_test, y_test, champ_prob_test, risk_threshold)

    # 7. Save models & registry
    MODEL_V1_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": best_v1_model,
            "feature_columns": feature_columns,
            "model_name": best_v1_name,
            "version": "v1",
        },
        MODEL_V1_PATH,
    )
    joblib.dump(
        {
            "model": champion_model,
            "feature_columns": feature_columns,
            "model_name": champion_name,
            "version": "v2",
        },
        MODEL_V2_PATH,
    )

    today_str = date.today().isoformat()
    v1_eval = baseline_results[best_v1_name]
    registry_md = (
        "# Model Registry\n\n"
        "| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |\n"
        "|---|---|---|---|---|---|---|---|\n"
        f"| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | {best_v1_name} | default (`random_state=42`) | {v1_eval['test_roc_auc']:.4f} | {v1_eval['f1']:.4f} | {today_str} |\n"
        f"| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | {champion_name} | `{champion_params}` | {champion_eval['test_roc_auc']:.4f} | {champion_eval['f1']:.4f} | {today_str} |\n"
    )
    REGISTRY_PATH.write_text(registry_md, encoding="utf-8")

    return {
        "train_counts": y_train.value_counts().to_dict(),
        "test_counts": y_test.value_counts().to_dict(),
        "always_zero_acc": always_zero_acc,
        "baseline_results": baseline_results,
        "best_v1_name": best_v1_name,
        "rf_grid_n_combos": len(rf_grid.cv_results_["params"]),
        "rf_grid_best_params": rf_grid.best_params_,
        "rf_grid_best_cv": float(rf_grid.best_score_),
        "rf_tuned_eval": rf_tuned_eval,
        "xgb_rand_n_iter": len(xgb_rand.cv_results_["params"]),
        "xgb_rand_best_params": xgb_rand.best_params_,
        "xgb_rand_best_cv": float(xgb_rand.best_score_),
        "xgb_tuned_eval": xgb_tuned_eval,
        "champion_name": champion_name,
        "cost_df": cost_df,
        "risk_threshold": risk_threshold,
        "l2_zero_count": int(np.sum(np.isclose(l2_coefs, 0.0))),
        "l1_zero_count": int(np.sum(np.isclose(l1_coefs, 0.0))),
        "l1_zero_features": l1_zero_features,
        "rf_oob_score": float(rf_for_interp.oob_score_),
        "top10_imp": top10_imp,
        "fairness_df": fairness_df,
        "feature_columns_count": len(feature_columns),
    }


if __name__ == "__main__":
    res = run_training()
    print(f"Feature columns count: {res['feature_columns_count']}")
    print(f"Train class counts: {res['train_counts']}")
    print(f"Test class counts: {res['test_counts']}")
    print(f"Always-no-refund test accuracy: {res['always_zero_acc']:.4f}")

    print("\n--- Baseline Models (Untuned) ---")
    for name, ev in res["baseline_results"].items():
        print(
            f"{name}: Test Prec={ev['precision']:.4f}, Rec={ev['recall']:.4f}, "
            f"F1={ev['f1']:.4f}, Test AUC={ev['test_roc_auc']:.4f}, "
            f"CV AUC={ev['cv_roc_auc_mean']:.4f} +/- {ev['cv_roc_auc_std']:.4f}, "
            f"Train AUC={ev['train_roc_auc']:.4f}, Gap(Train-Test)={ev['overfit_gap_train_test']:.4f}, "
            f"Gap(CV-Test)={ev['overfit_gap_cv_test']:.4f}"
        )
        print(f"  Confusion Matrix:\n{ev['confusion_matrix']}")

    print(f"\nBest untuned v1: {res['best_v1_name']}")
    print(f"\nRF GridSearchCV ({res['rf_grid_n_combos']} combos): best_params={res['rf_grid_best_params']}, CV AUC={res['rf_grid_best_cv']:.4f}")
    print(f"  RF Tuned Test: {res['rf_tuned_eval']}")
    print(f"\nXGB RandomizedSearchCV ({res['xgb_rand_n_iter']} iters): best_params={res['xgb_rand_best_params']}, CV AUC={res['xgb_rand_best_cv']:.4f}")
    print(f"  XGB Tuned Test: {res['xgb_tuned_eval']}")
    print(f"\nChampion (by CV): {res['champion_name']}")

    print("\n--- Threshold Cost Table ---")
    print(res["cost_df"].to_string(index=False))
    print(f"Chosen RISK_THRESHOLD: {res['risk_threshold']}")

    print("\n--- Regularization (C=0.1, liblinear) ---")
    print(f"L2 zero coeffs: {res['l2_zero_count']}")
    print(f"L1 zero coeffs: {res['l1_zero_count']}")
    print(f"L1 removed features ({len(res['l1_zero_features'])}): {res['l1_zero_features']}")

    print(f"\nRF OOB Score: {res['rf_oob_score']:.4f}")
    print("\n--- Top 10 Impurity & Permutation Importances ---")
    print(res["top10_imp"].to_string(index=False))

    print("\n--- Fairness Audit (city_tier at RISK_THRESHOLD) ---")
    print(res["fairness_df"].to_string(index=False))
