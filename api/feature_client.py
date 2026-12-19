import logging
import os

import boto3
from botocore.exceptions import BotoCoreError, ClientError

logger = logging.getLogger(__name__)

RESTAURANT_FALLBACK_DEFAULTS: dict[str, float | int] = {
    "restaurant_avg_prep_time_min": 9.97,
    "restaurant_order_count": 144,
    "restaurant_multi_delivery_rate": 0.6905,
}

DRIVER_FALLBACK_DEFAULTS: dict[str, float | int] = {
    "driver_avg_rating": 4.63,
    "driver_age": 39,
    "driver_vehicle_condition": 1,
    "driver_total_orders": 50,
    "driver_multi_delivery_rate": 0.6897,
}

class FeatureStoreClient:
    def __init__(self, client=None):
        self.client = client or boto3.client(
            "sagemaker-featurestore-runtime",
            region_name=os.getenv("AWS_REGION", "ap-southeast-2")
        )
        self.restaurant_fg = "restaurant_feature_group"
        self.driver_fg = "driver_feature_group"


    def get_restaurant_features(self,restaurant_id: str) -> tuple[dict[str, float | int], bool]:
        try:
            response = self.client.get_record(
                FeatureGroupName=self.restaurant_fg,
                RecordIdentifierValueAsString=restaurant_id,
            )
            if not response.get("Record"):
                logger.warning("Restaurant with ID %s not found in feature store.", restaurant_id)
                return RESTAURANT_FALLBACK_DEFAULTS.copy(), True
            record = response.get("Record")
            raw = {item["FeatureName"]: item["ValueAsString"] for item in record}
            features = {
                k: int(raw[k]) if isinstance(default, int) else float(raw[k])
                for k, default in RESTAURANT_FALLBACK_DEFAULTS.items()
            }
            return features, False
        except (ClientError, BotoCoreError) as e:
            logger.warning("Error fetching restaurant features for ID %s: %s", restaurant_id, e)
            return RESTAURANT_FALLBACK_DEFAULTS.copy(), True


    def get_driver_features(self, delivery_person_id: str) -> tuple[dict[str, float | int], bool]:
        try:
            response = self.client.get_record(
                FeatureGroupName=self.driver_fg,
                RecordIdentifierValueAsString=delivery_person_id,
            )
            if not response.get("Record"):
                logger.warning("Driver with ID %s not found in feature store.", delivery_person_id)
                return DRIVER_FALLBACK_DEFAULTS.copy(), True
            record = response.get("Record")
            raw = {item["FeatureName"]: item["ValueAsString"] for item in record}
            features = {
                k: int(raw[k]) if isinstance(default, int) else float(raw[k])
                for k, default in DRIVER_FALLBACK_DEFAULTS.items()
            }
            return features, False
        except (ClientError, BotoCoreError) as e:
            logger.warning("Error fetching driver features for ID %s: %s", delivery_person_id, e)
            return DRIVER_FALLBACK_DEFAULTS.copy(), True

