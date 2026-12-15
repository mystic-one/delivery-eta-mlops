import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import mlflow
import optuna
import pandas as pd
import xgboost as xgb
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT_NAME = "delivery-eta-prediction"
ARTIFACT_LOCATION = "s3://delivery-eta-mlops-prathamesh/mlflow-artifacts"


def setup_mlflow():
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(name=EXPERIMENT_NAME, artifact_location=ARTIFACT_LOCATION)
    mlflow.set_experiment(EXPERIMENT_NAME)


CATEGORICAL_FEATURES = [
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "Festival",
    "City",
]

NUMERICAL_FEATURES = [
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
    "distance_km",
    "multiple_deliveries",
    "order_hour",
    "order_dayofweek",
    "restaurant_avg_prep_time_min",
    "restaurant_order_count",
    "restaurant_multi_delivery_rate",
    "driver_avg_rating",
    "driver_total_orders",
    "driver_multi_delivery_rate",
]

DROP_ID = ["restaurant_id", "Delivery_person_ID"]
TARGET = "Time_taken_min"

TRUSTED_TYPES = {
    "lightgbm": [
        "collections.OrderedDict",
        "lightgbm.basic.Booster",
        "lightgbm.sklearn.LGBMRegressor",
    ],
    "xgboost": [
        "collections.OrderedDict",
        "xgboost.core.Booster",
        "xgboost.sklearn.XGBRegressor",
    ],
    "hist_gbdt": [
        "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    ],
}


def build_preprocessor() -> ColumnTransformer:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def build_model(model_type: str, params: dict) -> Pipeline:
    if model_type == "lightgbm":
        model = lgb.LGBMRegressor(**params)
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])
    if model_type == "xgboost":
        model = xgb.XGBRegressor(**params)
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])
    if model_type == "hist_gbdt":
        model = HistGradientBoostingRegressor(**params)
        pipeline = Pipeline(steps=[("preprocessor", build_preprocessor()), ("model", model)])
    return pipeline


def objective(trial: optuna.Trial, X_train, y_train) -> float:
    model_type = trial.suggest_categorical("model_type", ["lightgbm", "xgboost", "hist_gbdt"])
    if model_type == "lightgbm":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "num_leaves": trial.suggest_int("num_leaves", 31, 256),
            "random_state": 42,
            "verbose": -1,
        }
    elif model_type == "xgboost":
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "random_state": 42,
        }
    elif model_type == "hist_gbdt":
        params = {
            "max_iter": trial.suggest_int("max_iter", 100, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 31, 256),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 50),
            "random_state": 42,
        }

    with mlflow.start_run(run_name=f"{model_type}-{trial.number}", nested=True):
        mlflow.log_params(params)
        start = time.time()
        model = build_model(model_type, params)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error")
        end = time.time()
        mlflow.log_metric("training_time", end - start)
        mlflow.log_metric("cv_mae", -scores.mean())

    return -scores.mean()


def main():
    setup_mlflow()
    df = pd.read_parquet("data/processed/training_dataset.parquet")
    X = df.drop(columns=DROP_ID + [TARGET])
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    with mlflow.start_run():
        study = optuna.create_study(
            direction="minimize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(lambda trial: objective(trial, X_train, y_train), n_trials=50)
        best_model_type = study.best_params["model_type"]
        best_params = {k: v for k, v in study.best_params.items() if k != "model_type"}
        best_params["random_state"] = 42
        if best_model_type == "lightgbm":
            best_params["verbose"] = -1
        mlflow.log_param("model_type", best_model_type)
        mlflow.log_params(best_params)
        mlflow.log_metric("best_cv_mae", study.best_value)

        best_model = build_model(best_model_type, best_params)
        best_model.fit(X_train, y_train)
        y_pred = best_model.predict(X_test)
        holdout_mae = mean_absolute_error(y_test, y_pred)
        holdout_rmse = root_mean_squared_error(y_test, y_pred)
        mlflow.log_metric("holdout_mae", holdout_mae)
        mlflow.log_metric("holdout_rmse", holdout_rmse)
        mlflow.log_metric("canvas_baseline_mae", 3.076)

        residuals = y_test - y_pred
        plt.figure(figsize=(10, 6))
        plt.scatter(y_pred, residuals)
        plt.axhline(y=0, color="r", linestyle="--")
        plt.xlabel("Predicted")
        plt.ylabel("Residuals")
        plt.title("Residuals Plot")
        plt.savefig("residuals.png")
        plt.close()
        mlflow.log_artifact("residuals.png")
        Path("residuals.png").unlink(missing_ok=True)

        perm = permutation_importance(
            best_model,
            X_test,
            y_test,
            n_repeats=5,
            random_state=42,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values()

        plt.figure(figsize=(10, 6))
        importances.plot(kind="barh")
        plt.xlabel("MAE Increase When Shuffled (min)")
        plt.title("Permutation Feature Importance (Holdout Set)")
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        mlflow.log_artifact("feature_importance.png")
        Path("feature_importance.png").unlink(missing_ok=True)

        tags = {
            "git_sha": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
            ).strip(),
            "dataset_version": "v1",
            "canvas_baseline_mae": "3.076",
        }
        mlflow.set_tags(tags)

        signature = infer_signature(X_train, best_model.predict(X_train))

        mlflow.sklearn.log_model(
            best_model,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
            skops_trusted_types=TRUSTED_TYPES[best_model_type],
            tags=tags,
        )
        print(
            f"Best model: {best_model} | "
            f"Holdout MAE: {holdout_mae:.4f} (Canvas: 3.076) | "
            f"Holdout RMSE: {holdout_rmse:.4f}"
        )


if __name__ == "__main__":
    main()
