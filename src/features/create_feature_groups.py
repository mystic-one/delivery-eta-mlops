import os
import time

import boto3
from botocore.exceptions import ClientError

ROLE_ARN = os.environ["SAGEMAKER_ROLE_ARN"]
S3_BUCKET = os.environ["S3_BUCKET"]

RESTAURANT_FEATURES = {
    "restaurant_id": "String",
    "event_time": "String",
    "restaurant_avg_prep_time_min": "Fractional",
    "restaurant_order_count": "Integral",
    "restaurant_multi_delivery_rate": "Fractional"
}

DRIVER_FEATURES = {
    "delivery_person_id": "String",
    "event_time": "String",
    "driver_avg_rating": "Fractional",
    "driver_age": "Integral",
    "driver_vehicle_condition": "Integral",
    "driver_total_orders": "Integral",
    "driver_multi_delivery_rate": "Fractional"
}

def feature_group_exists(sm_client, name: str) -> bool:
    try:
        sm_client.describe_feature_group(FeatureGroupName=name)
        return True
    except ClientError as e:
        if e.response['Error']['Code'] == 'ResourceNotFound':
            return False
        else:
            raise


def wait_for_feature_group(sm_client, name: str):
    try:
        while True:
            response = sm_client.describe_feature_group(FeatureGroupName=name)
            status = response['FeatureGroupStatus']
            if status == "Created":
                print(f"Feature group {name} created successfully.")
                break
            if status == "CreateFailed":
                failure_reason = response.get('FailureReason', 'Unknown')
                raise RuntimeError(f"Feature group {name} creation failed: {failure_reason}")
            time.sleep(5)
            print(f"Waiting for feature group {name} to be created...")
    except ClientError as e:
        raise RuntimeError(f"Error while waiting for feature group {name}: {e}")


def create_feature_group_if_missing(sm_client, name: str, record_identifier: str, features: dict):
    if feature_group_exists(sm_client, name):
        print(f"Feature group {name} already exists, skipping creation.")
        return
    sm_client.create_feature_group(
        FeatureGroupName=name,
        RecordIdentifierFeatureName=record_identifier,
        EventTimeFeatureName="event_time",
        FeatureDefinitions=[
            {
                "FeatureName": f_name,
                "FeatureType": f_type
            }
            for f_name, f_type in features.items()
        ],
        OnlineStoreConfig={
            "EnableOnlineStore": True,
            "StorageType": "Standard"
        },
        OfflineStoreConfig={
            "DisableGlueTableCreation": True,
            "S3StorageConfig": {
                "S3Uri": f"s3://{S3_BUCKET}/feature-store/"
            }
        },
        RoleArn=ROLE_ARN
    )
    wait_for_feature_group(sm_client, name)


def main():
    sm_client = boto3.client('sagemaker')
    create_feature_group_if_missing(
        sm_client, "restaurant_feature_group", "restaurant_id", RESTAURANT_FEATURES
    )
    create_feature_group_if_missing(
        sm_client, "driver_feature_group", "delivery_person_id", DRIVER_FEATURES
    )

if __name__ == "__main__":
    main()
