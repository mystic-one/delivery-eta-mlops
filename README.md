# Real-Time Food Delivery ETA Prediction Platform

An end-to-end, production-grade MLOps platform that predicts food delivery ETAs (`Time_taken_min`) in real time while preventing training-serving skew. The system decouples **Offline Training & Feature Engineering** from **Online Low-Latency Serving**, automated via dual **GitHub Actions CI/CD** pipelines and deployed on **AWS ECS Fargate** with strict FinOps guardrails.

---

## Live Demo & Frontend

* **Live UI (Streamlit Community Cloud):** [Open Delivery ETA Simulator](https://delivery-eta-mlops-c7dmvyyekaqqdhsxnzcptp.streamlit.app/)  
  > **FinOps Note:** To maintain `$0/hr` idle compute cost, the AWS ECS Fargate service is scaled to `0` tasks when not actively demoing. The Streamlit app catches unreachable endpoints gracefully—watch the 2-minute live recording below to see the full AWS stack in action.

* **2-Minute Live Demo (Streamlit UI → CloudWatch Logs → GitHub Actions CI/CD):**  
  [![Watch the Live Demo](https://img.youtube.com/vi/s-2vXN0wMgc/hqdefault.jpg)](https://youtu.be/s-2vXN0wMgc)  
  Direct link: https://youtu.be/s-2vXN0wMgc

---

## Architecture

![System Architecture](docs/architecture.png)

The platform is split into three decoupled layers:

1. **Offline Training & Feature Pipeline:** Raw Kaggle orders (`45,593` rows) pass through a strict **Pandera** data contract (`37,918` clean rows) and are split into historical entity aggregations (**SageMaker Feature Store** Offline S3 Parquet) and live order context. **Optuna** (50 trials, 5-fold CV) and **MLflow** (SQLite + S3 artifacts) benchmark models against a **SageMaker Canvas** baseline and promote the winner to `@champion`.
2. **Automated CI/CD (GitHub Actions):** Pull requests run `ci.yml` (`ruff` + `pytest`). Merges to `main` trigger `cd.yml`, which pulls the `@champion` `model.skops` artifact from S3, builds a multi-stage non-root Docker image, runs an offline container smoke test against `/health` and `/predict`, pushes to **Amazon ECR**, and updates **ECS Fargate** with `wait-for-service-stability: true`.
3. **Online Serving, Observability & UI (`ap-southeast-2`):** **FastAPI** on **ECS Fargate** (`0.25 vCPU / 0.5 GB`) enriches live requests with sub-25 ms `sagemaker:GetRecord` lookups from both Online Feature Groups, falls back to training medians on cold-start IDs, emits structured JSON telemetry to **CloudWatch Logs**, and serves a 2-tab **Streamlit** frontend.

---

## Verified Benchmarks

| Metric | Result | Notes |
| :--- | :--- | :--- |
| **Data Validation** | `45,593` → `37,918` rows | Filtered `7,675` dirty/out-of-bounds rows via Pandera contract (`src/data/validate.py`) |
| **SageMaker Canvas Baseline** | **`3.0760` min MAE** | Quick Build numeric regression benchmark on validated dataset |
| **@champion Model (`HistGBDT`)** | **`2.9936` min MAE** / `3.7156` RMSE | 50-trial Optuna 5-fold CV (LightGBM, XGBoost, HistGBDT) tracked in MLflow |
| **In-Region Serving Latency** | **`165.8 ms` cold → `22.02 ms` warm** | ECS Fargate ↔ SageMaker Online Feature Store (`364` restaurants, `1,170` drivers) |
| **Container Footprint** | **`188.73 MB`** compressed | Multi-stage build, non-root `appuser`, `--provenance=false` in Amazon ECR |

---

## Key Engineering & FinOps Decisions

* **Zero Training-Serving Skew via Feature Store:** Historical entity state (`restaurant_feature_group` via coordinate-derived `REST_{lat:.3f}_{lon:.3f}` IDs and `driver_feature_group`) is computed once and served identically across offline training and live FastAPI inference.
* **Connection Pooling & Latency Optimization:** Initializing `boto3` once inside FastAPI's `lifespan` hook enables `urllib3` persistent HTTP keep-alive connections and cached ECS Task Role STS credentials—dropping in-region `/predict` latency from `165.8 ms` (cold) to `22.02 ms` (warm).
* **Cold-Start Resilience:** Unseen restaurant or driver IDs (or transient Feature Store errors) gracefully fall back to explicit training-set medians while returning `used_restaurant_fallback` and `used_driver_fallback` flags in the API response and `WARNING` logs in CloudWatch.
* **Ablation-Driven Feature Deduplication:** Controlled MLflow ablation identified redundant shift-slot driver attributes (`Delivery_person_Age`, `Vehicle_condition`), keeping the serving payload lean without hurting holdout MAE. *(Note: `Delivery_person_Ratings` in the source Kaggle dataset is an order-level rating retained during benchmarking for apples-to-apples comparison against SageMaker Canvas and aliased from `driver_avg_rating` at serving time.)*
* **Modern Model Governance:** Uses **MLflow Model Registry Aliases** (`@champion` / `@challenger`) instead of deprecated stages, alongside `infer_signature`, `input_example`, Git SHA lineage tags, and an automated promotion gate (`src/training/promote.py`).
* **Least-Privilege IAM Separation:** Separates `DeliveryEtaEcsExecutionRole` (ECR pulls + CloudWatch Logs) from `DeliveryEtaEcsTaskRole` (scoped strictly to `sagemaker:GetRecord` on the two Feature Groups).
* **Near-$0 FinOps Architecture:** Local training + SQLite MLflow metadata with S3 artifacts, Standard-tier Feature Store, zero-ALB / zero-NAT public-subnet Fargate, 3-image ECR lifecycle policy, 7-day CloudWatch log retention, Canvas logout enforcement, and scale-to-`0` idle compute.

---

## Repository Structure

```text
├── .github/workflows/
│   ├── ci.yml                     # PR gate: ruff + pytest
│   └── cd.yml                     # Merge deploy: tests → S3 model → ECR → ECS rollout
├── api/
│   ├── schemas.py                 # Pydantic v2 request/response contracts
│   ├── feature_client.py          # SageMaker Online Store client + cold-start fallbacks
│   ├── model_loader.py            # Startup @champion skops model loader
│   ├── routes.py                  # /health and /predict orchestration
│   └── main.py                    # FastAPI app, lifespan hook, JSON logging & latency middleware
├── app/
│   ├── app.py                     # 2-tab Streamlit simulator & latency/JSON inspector
│   └── requirements.txt           # Isolated lightweight UI dependencies
├── deploy/
│   └── ecs-task-definition.json   # Version-controlled ECS Fargate task definition
├── docs/
│   └── architecture.png           # System architecture diagram
├── src/
│   ├── data/validate.py           # Cleaning + Pandera schema validation
│   ├── features/                  # Feature Group provisioning, ingestion & offline set builder
│   └── training/                  # Optuna + MLflow training (train.py) & promotion gate (promote.py)
├── tests/                         # Unit, validation, training & FastAPI contract tests
├── Dockerfile                     # Multi-stage, non-root production image
└── pyproject.toml                 # Dependencies, ruff & pytest configuration