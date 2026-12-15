import pandas as pd

from src.features.ingest import (
    compute_driver_features,
    compute_restaurant_features,
    to_feature_record,
)


def test_compute_restaurant_features():
    df = pd.DataFrame(
        {
            "restaurant_id": ["REST_12.312_77.607", "REST_12.312_77.607"],
            "Time_Orderd": ["23:55:00", "12:00:00"],  # rollover: 23:55 -> 00:10 = 15.0 min
            "Time_Order_picked": ["00:10:00", "12:05:00"],  # normal: 12:00 -> 12:05 = 5.0 min
            "multiple_deliveries": [1, 0],
            "ID": ["ID_1", "ID_2"],
        }
    )

    result = compute_restaurant_features(df, event_time="2026-12-05T12:00:00Z")

    assert len(result) == 1
    row = result.iloc[0]
    assert row["restaurant_id"] == "REST_12.312_77.607"
    assert row["restaurant_avg_prep_time_min"] == 10.0
    assert row["restaurant_order_count"] == 2
    assert row["restaurant_multi_delivery_rate"] == 0.5


def test_compute_driver_features():
    df = pd.DataFrame(
        {
            "Delivery_person_ID": ["ID_1", "ID_1"],
            "Delivery_person_Ratings": [4.0, 5.0],  # normal: 4 and 5 ratings
            "Delivery_person_Age": [35, 36],
            "Vehicle_condition": [2, 3],
            "ID": ["ID_1", "ID_2"],
            "multiple_deliveries": [1, 0],
        }
    )

    result = compute_driver_features(df, event_time="2026-12-05T12:00:00Z")

    assert len(result) == 1
    row = result.iloc[0]
    assert "delivery_person_id" in result.columns
    assert row["driver_age"] == 36
    assert row["driver_total_orders"] == 2
    assert row["driver_avg_rating"] == 4.5
    assert row["driver_vehicle_condition"] == 3
    assert row["driver_multi_delivery_rate"] == 0.5


def test_to_feature_record():
    row = {
        "restaurant_id": "REST_1",
        "restaurant_order_count": 42,
        "restaurant_avg_prep_time_min": 9.5,
    }

    record = to_feature_record(row)

    assert record == [
        {"FeatureName": "restaurant_id", "ValueAsString": "REST_1"},
        {"FeatureName": "restaurant_order_count", "ValueAsString": "42"},
        {"FeatureName": "restaurant_avg_prep_time_min", "ValueAsString": "9.5"},
    ]
    assert all(isinstance(entry["ValueAsString"], str) for entry in record)
