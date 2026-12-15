from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import boto3
import pandas as pd


def compute_restaurant_features(df: pd.DataFrame, event_time: str | None = None) -> pd.DataFrame:
    if event_time is None:
        event_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    ordered = pd.to_timedelta(df["Time_Orderd"].str.strip())
    picked = pd.to_timedelta(df["Time_Order_picked"].str.strip())
    prep_min = (picked - ordered).dt.total_seconds() / 60.0
    prep_min = prep_min.where(prep_min >= 0, prep_min + 1440.0)
    df["prep_min"] = prep_min

    restaurant_features = (
        df.groupby("restaurant_id")
        .agg(
            restaurant_avg_prep_time_min=("prep_min", lambda x: round(x.mean(), 2)),
            restaurant_order_count=("ID", "count"),
            restaurant_multi_delivery_rate=(
                "multiple_deliveries",
                lambda x: round((x > 0).mean(), 4),
            ),
        )
        .reset_index()
    )
    restaurant_features["event_time"] = event_time
    print(f"Computed restaurant features for {len(restaurant_features)} restaurants.")
    return restaurant_features


def compute_driver_features(df: pd.DataFrame, event_time: str | None = None) -> pd.DataFrame:
    if event_time is None:
        event_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    driver_features = (
        df.groupby("Delivery_person_ID")
        .agg(
            driver_avg_rating=("Delivery_person_Ratings", lambda x: round(x.mean(), 2)),
            driver_age=("Delivery_person_Age", lambda x: int(x.max())),
            driver_vehicle_condition=("Vehicle_condition", lambda x: int(x.iloc[-1])),
            driver_total_orders=("ID", "count"),
            driver_multi_delivery_rate=("multiple_deliveries", lambda x: round((x > 0).mean(), 4)),
        )
        .reset_index()
        .rename(columns={"Delivery_person_ID": "delivery_person_id"})
    )
    driver_features["event_time"] = event_time
    print(f"Computed driver features for {len(driver_features)} drivers.")
    return driver_features


def to_feature_record(row: dict) -> list[dict[str, str]]:
    return [
        {"FeatureName": str(f_name), "ValueAsString": str(f_value)}
        for f_name, f_value in row.items()
    ]


def ingest_dataframe(
    fs_client,
    feature_group_name: str,
    df: pd.DataFrame,
    max_workers: int = 10,
) -> None:
    records = [to_feature_record(row) for row in df.to_dict(orient="records")]

    def _put_one(record: list[dict[str, str]]) -> None:
        fs_client.put_record(FeatureGroupName=feature_group_name, Record=record)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_put_one, rec) for rec in records]
        for future in as_completed(futures):
            future.result()  # Raises immediately if any single put_record fails

    print(f"Ingested {len(records)} records into {feature_group_name}.")


def main() -> None:
    root_dir = Path(__file__).parents[2]
    df = pd.read_csv(root_dir / "data" / "processed" / "clean_delivery_data.csv")

    event_time = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    restaurant_df = compute_restaurant_features(df, event_time=event_time)
    driver_df = compute_driver_features(df, event_time=event_time)

    fs_client = boto3.client("sagemaker-featurestore-runtime")
    ingest_dataframe(fs_client, "restaurant_feature_group", restaurant_df)
    ingest_dataframe(fs_client, "driver_feature_group", driver_df)


if __name__ == "__main__":
    main()
