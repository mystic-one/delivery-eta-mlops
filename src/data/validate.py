from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa


def clean_raw_data(df: pd.DataFrame) -> pd.DataFrame:
    # Strip leading/trailing whitespace from all string columns and replace literal "NaN" strings
    # with np.nan
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip().replace("NaN", np.nan)

    # Rename column and extract numeric value from Time_taken(min)
    df = df.rename(columns={'Time_taken(min)': 'Time_taken_min'})
    df['Time_taken_min'] = df['Time_taken_min'].str.extract(r'(\d+)').astype('Int64')

    # Strip "conditions " prefix from weather conditions
    df['Weatherconditions'] = df['Weatherconditions'].str.replace('conditions ', '', regex=False)

    # Cast Delivery_person_Age, Delivery_person_Ratings, and multiple_deliveries to numeric types.
    df['Delivery_person_Age'] = (
        pd.to_numeric(df['Delivery_person_Age'], errors='coerce').astype('Int64')
    )
    df['Delivery_person_Ratings'] = pd.to_numeric(df['Delivery_person_Ratings'], errors='coerce')
    df['multiple_deliveries'] = (
        pd.to_numeric(df['multiple_deliveries'], errors='coerce').astype('Int64')
    )

    # Drop rows with missing values.
    df = df.dropna()

    return df


def engineer_base_features(df: pd.DataFrame) -> pd.DataFrame:
    # Compute distance_km between (Restaurant_latitude, Restaurant_longitude) and
    #  (Delivery_location_latitude, Delivery_location_longitude) using the Haversine formula.
    R = 6371  # Earth radius in kilometers
    lat1 = np.radians(df['Restaurant_latitude'])
    lon1 = np.radians(df['Restaurant_longitude'])
    lat2 = np.radians(df['Delivery_location_latitude'])
    lon2 = np.radians(df['Delivery_location_longitude'])

    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    df['distance_km'] = R * c


    # Derive restaurant_id from rounded coordinates (e.g., REST_{lat:.3f}_{lon:.3f}).
    df['restaurant_id'] = (
        'REST_' +
        df['Restaurant_latitude'].round(3).astype(str) + '_' +
        df['Restaurant_longitude'].round(3).astype(str)
    )

    return df

def get_schema() -> pa.DataFrameSchema:
    # Enforce bounds for the schema using pandera checks
    # Define checks for each column to ensure data validity and consistency.
    return pa.DataFrameSchema(
        {
            "Delivery_person_Age": pa.Column(pa.Int, checks=pa.Check.in_range(18, 65)),
            "Delivery_person_Ratings": pa.Column(pa.Float, checks=pa.Check.in_range(1.0, 5.0)),
            "Restaurant_latitude": pa.Column(pa.Float, checks=pa.Check.in_range(6.0, 37.0)),
            "Restaurant_longitude": pa.Column(pa.Float, checks=pa.Check.in_range(68.0, 98.0)),
            "Delivery_location_latitude": pa.Column(pa.Float, checks=pa.Check.in_range(6.0, 37.0)),
            "Delivery_location_longitude": pa.Column(pa.Float, checks=pa.Check.in_range(68.0, 98.0)),  # noqa: E501
            "distance_km": pa.Column(pa.Float, checks=pa.Check.in_range(0.0, 50.0)),
            "Time_taken_min": pa.Column(pa.Int, checks=pa.Check.in_range(1, 180)),
            "Road_traffic_density": pa.Column(pa.String, nullable=False),
            "Weatherconditions": pa.Column(pa.String, nullable=False),
            "Festival": pa.Column(pa.String, nullable=False),
            "City": pa.Column(pa.String, nullable=False),
        }
    )

def main():
    df = pd.read_csv(Path(__file__).parents[2] / "data" / "raw" / "train.csv")
    before = len(df)

    cleaned_df = clean_raw_data(df)
    featured_df = engineer_base_features(cleaned_df)

    schema = get_schema()
    featured_df = featured_df[
                featured_df["Delivery_person_Age"].between(18, 65)
                & featured_df["Delivery_person_Ratings"].between(1.0, 5.0)
                & featured_df["Restaurant_latitude"].between(6.0, 37.0)
                & featured_df["Restaurant_longitude"].between(68.0, 98.0)
                & featured_df["Delivery_location_latitude"].between(6.0, 37.0)
                & featured_df["Delivery_location_longitude"].between(68.0, 98.0)
                & featured_df["distance_km"].between(0.01, 50.0)
                & featured_df["Time_taken_min"].between(1, 180)
            ]
    print(f"Filtered out {before - len(featured_df)} out-of-bounds rows. "
        f"Remaining: {len(featured_df)}")
    validated_df = schema.validate(featured_df, lazy=True)

    output_path = Path(__file__).parents[2] / "data" / "processed" / "clean_delivery_data.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_csv(output_path, index=False)
    print(f"Cleaned and validated data saved to {output_path}")


if __name__ == "__main__":
    main()
