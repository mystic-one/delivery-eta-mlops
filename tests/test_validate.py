import pandas as pd
import pandera.pandas as pa
import pytest

from src.data.validate import get_schema


def test_valid_dataframe_passes():
    df = pd.DataFrame(
        {
            "Delivery_person_Age": [25, 30],
            "Delivery_person_Ratings": [4.5, 3.8],
            "Restaurant_latitude": [10.0, 20.0],
            "Restaurant_longitude": [70.0, 80.0],
            "Delivery_location_latitude": [15.0, 25.0],
            "Delivery_location_longitude": [75.0, 85.0],
            "distance_km": [5.0, 10.0],
            "Time_taken_min": [30, 45],
            "Road_traffic_density": ["Low", "Medium"],
            "Weatherconditions": ["Sunny", "Rainy"],
            "Festival": ["No", "Yes"],
            "City": ["CityA", "CityB"],
        }
    )
    schema = get_schema()
    validated_df = schema.validate(df)
    assert validated_df.equals(df)


def test_invalid_dataframe_fails():
    df = pd.DataFrame(
        {
            "Delivery_person_Age": [25, 30],
            "Delivery_person_Ratings": [4.5, 6.0],  # Invalid rating
            "Restaurant_latitude": [10.0, 20.0],
            "Restaurant_longitude": [70.0, 80.0],
            "Delivery_location_latitude": [15.0, 25.0],
            "Delivery_location_longitude": [75.0, 85.0],
            "distance_km": [5.0, 10.0],
            "Time_taken_min": [30, -5],  # Invalid time
            "Road_traffic_density": ["Low", "Medium"],
            "Weatherconditions": ["Sunny", "Rainy"],
            "Festival": ["No", "Yes"],
            "City": ["CityA", "CityB"],
        }
    )
    schema = get_schema()
    with pytest.raises(pa.errors.SchemaError):
        schema.validate(df)
