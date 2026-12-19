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

## Saturday 19 Dec 2026S
- Deployed `delivery-eta-api` to **AWS ECS Fargate** (`delivery-eta-cluster` / `delivery-eta-service`, `0.25 vCPU / 0.5 GB`, public subnet + public IP, Security Group port `8000`, CloudWatch `/ecs/delivery-eta-api` with 7-day retention).
- Verified live SageMaker Feature Store lookups (`used_restaurant_fallback: False`, `used_driver_fallback: False`) at **165.8 ms cold / 22.02 ms warm** in-region (`ap-southeast-2`).
- Added GitOps task definition (`deploy/ecs-task-definition.json`) and split GitHub Actions into `ci.yml` (PR `ruff` + `pytest`) and `cd.yml` (`test` gate → `--provenance=false` ECR build/smoke-test/push → ECS deploy with `wait-for-service-stability: true`).
- Verified full PR → merge → ECS Revision 2 rollout, then scaled ECS Desired tasks back to `0` ($0/hr idle).

## Next Start Here (Final Sprint)
- Scale ECS Desired tasks back to `1` temporarily for live testing and recording.
- Build 2-tab **Streamlit** app (`app/app.py`: Live Order Simulator + System/Benchmarks tab) and deploy free on Streamlit Community Cloud.
- Create Excalidraw architecture diagram, record 2–3 min walkthrough demo video, finalize `README.md`, and scale ECS Desired tasks back to `0`.