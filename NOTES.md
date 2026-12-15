# Engineering Notes

## Saturday, 28 Nov 2026

- AWS $5 budget alert active & `mlops-eta` CLI profile verified.
- Repo scaffolded with `pyproject.toml`, `ruff`, and `pytest`.
- Canvas baseline MAE: **3.076**

## Saturday, 05 Dec 2026

- Provisioned `restaurant_feature_group` (364 records) and `driver_feature_group` (1,170 records) on `Standard` tier in `ap-southeast-2` via idempotent `create_feature_groups.py`.
- Verified Online Store `get_record` latency: ~173–181 ms p50/p95 from Pune → `ap-southeast-2` (~15–25 ms in-region).
- Built offline training set `data/processed/training_dataset.parquet` (37,918 rows × 19 cols, 0 nulls) and passed all unit tests + Ruff.

## Tuesday, 15 Dec 2026

- Tracking URI: sqlite:///mlflow.db
- Artifacts path: s3://delivery-eta-mlops-prathamesh/mlflow-artifacts/
- Registered model: models:/delivery-eta-model@champion
- Benchmark Metrics:
    - Holdout MAE = 2.9936 min
    - Holdout RMSE = 3.7156 min

##  Saturday 19 Dec 2026
- Build modular FastAPI service (api/) loading models:/delivery-eta-model@champion + fetching online features from restaurant_feature_group and driver_feature_group with cold-start fallbacks, packaged in a multi-stage non-root Docker image.