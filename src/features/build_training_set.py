import io
from pathlib import Path

import boto3
import pandas as pd

LIVE_COLS = [
    "restaurant_id",
    "Delivery_person_ID",
    "Delivery_person_Age",
    "Delivery_person_Ratings",
    "Vehicle_condition",
    "Restaurant_latitude",
    "Restaurant_longitude",
    "Delivery_location_latitude",
    "Delivery_location_longitude",
    "distance_km",
    "Weatherconditions",
    "Road_traffic_density",
    "Type_of_order",
    "Type_of_vehicle",
    "multiple_deliveries",
    "Festival",
    "City",
    "Order_Date",
    "Time_Orderd",
    "Time_taken_min",
]


def load_offline_feature_group(sm_client, s3_client, fg_name: str, key_col: str) -> pd.DataFrame:
    desc = sm_client.describe_feature_group(FeatureGroupName=fg_name)
    s3_uri = desc["OfflineStoreConfig"]["S3StorageConfig"]["ResolvedOutputS3Uri"]
    bucket, prefix = s3_uri.replace("s3://", "").split("/", 1)
    prefix = prefix.replace("//", "/")  # Normalize trailing-slash quirk from Feature Store

    paginator = s3_client.get_paginator("list_objects_v2")
    dfs = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".parquet"):
                body = s3_client.get_object(Bucket=bucket, Key=obj["Key"])["Body"].read()
                dfs.append(pd.read_parquet(io.BytesIO(body)))
    if not dfs:
        raise RuntimeError(f"No parquet files found under s3://{bucket}/{prefix}")

    df = pd.concat(dfs, ignore_index=True)
    # Keep latest record per entity and drop SageMaker internal metadata columns
    df = df.sort_values("event_time").drop_duplicates(subset=[key_col], keep="last")
    meta_cols = ["event_time", "write_time", "api_invocation_time", "is_deleted"]
    return df.drop(columns=[c for c in meta_cols if c in df.columns])


def main():
    sm_client = boto3.client("sagemaker")
    s3_client = boto3.client("s3")

    restaurant_fg = "restaurant_feature_group"
    driver_fg = "driver_feature_group"

    restaurant_df = load_offline_feature_group(sm_client, s3_client, restaurant_fg, "restaurant_id")
    driver_df = load_offline_feature_group(sm_client, s3_client, driver_fg, "delivery_person_id")

    print("Restaurant feature group:")
    print(restaurant_df.head())
    print()
    print("Driver feature group:")
    print(driver_df.head())

    root_dir = Path(__file__).parents[2]
    df = pd.read_csv(root_dir / "data" / "processed" / "clean_delivery_data.csv")
    training_df = df[LIVE_COLS].copy()
    order_td = pd.to_timedelta(training_df["Time_Orderd"].str.strip())
    training_df["order_hour"] = order_td.dt.components["hours"]
    order_dt = pd.to_datetime(training_df["Order_Date"].str.strip(), dayfirst=True)
    training_df["order_dayofweek"] = order_dt.dt.dayofweek
    training_df = training_df.drop(columns=["Time_Orderd", "Order_Date"])

    training_df = training_df.merge(restaurant_df, on="restaurant_id", how="left")
    training_df = training_df.merge(
        driver_df,
        left_on="Delivery_person_ID",
        right_on="delivery_person_id",
        how="left",
    )
    if "delivery_person_id" in training_df.columns:
        training_df = training_df.drop(columns=["delivery_person_id"])

    assert training_df.isna().sum().sum() == 0, f"Nulls found:\n{training_df.isna().sum()}"
    training_df.to_parquet(
        root_dir / "data" / "processed" / "training_dataset.parquet",
        index=False,
    )
    print(
        f"Training dataset created with {training_df.shape[0]} rows and "
        f"{training_df.shape[1]} columns"
    )


if __name__ == "__main__":
    main()
