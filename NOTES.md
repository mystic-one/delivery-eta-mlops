# Engineering Notes

## Saturday, 28 Nov 2026

- AWS $5 budget alert active & `mlops-eta` CLI profile verified.
- Repo scaffolded with `pyproject.toml`, `ruff`, and `pytest`.
- Canvas baseline MAE: **3.076**

## Saturday, 05 Dec 2026

- Provisioned `restaurant_feature_group` (364 records) and `driver_feature_group` (1,170 records) on `Standard` tier in `ap-southeast-2` via idempotent `create_feature_groups.py`.
- Verified Online Store `get_record` latency: ~173–181 ms p50/p95 from Pune → `ap-southeast-2` (~15–25 ms in-region).
- Built offline training set `data/processed/training_dataset.parquet` (37,918 rows × 19 cols, 0 nulls) and passed all unit tests + Ruff.

## Next Saturday Start Here
- Load `data/processed/training_dataset.parquet` for Saturday 3: Optuna hyperparameter tuning (50+ trials across LightGBM/XGBoost/CatBoost), MLflow tracking with `infer_signature` + Git SHA tags, and registering the `@champion` model.
