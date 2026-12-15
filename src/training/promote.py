import mlflow
from mlflow.exceptions import MlflowException

CANVAS_BASELINE_MAE = 3.076
MIN_IMPROVEMENT = 0.05


def should_promote(
    challenger_mae: float,
    champion_mae: float | None,
    baseline_mae: float = CANVAS_BASELINE_MAE,
    min_improvement: float = MIN_IMPROVEMENT,
) -> tuple[bool, str]:
    """Decide whether a candidate model earns the @champion alias."""
    if champion_mae is None:
        if challenger_mae < baseline_mae:
            return (
                True,
                f"First champion: challenger MAE ({challenger_mae:.4f}) beats "
                f"Canvas baseline ({baseline_mae:.4f}).",
            )
        return (
            False,
            f"Rejected: challenger MAE ({challenger_mae:.4f}) did not beat "
            f"Canvas baseline ({baseline_mae:.4f}).",
        )

    improvement = champion_mae - challenger_mae
    if improvement >= min_improvement:
        return (
            True,
            f"Promoted: MAE improved by {improvement:.4f} min "
            f"({champion_mae:.4f} -> {challenger_mae:.4f}, threshold >= {min_improvement:.2f}).",
        )

    return (
        False,
        f"Rejected: improvement {improvement:.4f} min is below threshold "
        f"{min_improvement:.2f} ({champion_mae:.4f} vs {challenger_mae:.4f}).",
    )


def promote_latest_run(run_id: str = None):
    runs = mlflow.search_runs(
        experiment_names=["delivery-eta-prediction"],
        filter_string="metrics.holdout_mae > 0",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs.empty:
        raise RuntimeError("No completed training runs with holdout_mae found.")
    run_id = runs.iloc[0]["run_id"]
    challenger_mae = float(runs.iloc[0]["metrics.holdout_mae"])

    mv = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name="delivery-eta-model",
    )
    client = mlflow.tracking.MlflowClient()
    client.set_registered_model_alias(
        name="delivery-eta-model",
        alias="challenger",
        version=mv.version,
    )

    try:
        champ_mv = client.get_model_version_by_alias(
            name="delivery-eta-model",
            alias="champion",
        )
        champ_run = client.get_run(champ_mv.run_id)
        champion_mae = float(champ_run.data.metrics["holdout_mae"])
    except MlflowException:
        champion_mae = None

    promoted, reason = should_promote(challenger_mae=challenger_mae, champion_mae=champion_mae)

    if promoted:
        client.set_registered_model_alias(
            name="delivery-eta-model",
            alias="champion",
            version=mv.version,
        )
        print(f"[PROMOTED] Version {mv.version} -> @champion | {reason}")
    else:
        print(f"[REJECTED] Version {mv.version} kept at @challenger | {reason}")


def main():
    promote_latest_run()


if __name__ == "__main__":
    main()
