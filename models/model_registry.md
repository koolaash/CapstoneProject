# Model Registry

| Version | File Name | Training Data | Model Type | Key Hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---|---|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` | LogisticRegression | default (`random_state=42`) | 0.7901 | 0.3429 | 2026-12-11 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost (Tuned) | `{'subsample': 0.8, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 4, 'learning_rate': 0.03, 'colsample_bytree': 0.8}` | 0.7814 | 0.3333 | 2026-12-11 |
