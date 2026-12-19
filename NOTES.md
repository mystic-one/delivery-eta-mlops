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
- Predict Cold latency: ~ 1800 ms
- Predict Warm latency: ~ 400 ms
- ECR URI: https://931110359068.dkr.ecr.ap-southeast-2.amazonaws.com/delivery-eta-api
- Image sizes: 189 MB compressed, 808 MB uncompressed

## next
deploy to ECS Fargate (0.25 vCPU / 0.5 GB RAM, public subnet + public IP, least-privilege Task Role for sagemaker:GetRecord + CloudWatch Logs) and split CI/CD into ci.yml (PR lint + pytest) and cd.yml (main branch build + ECS deploy).