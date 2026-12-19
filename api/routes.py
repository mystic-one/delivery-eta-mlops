import time

import pandas as pd
from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse

from api.schemas import HealthResponse, PredictionRequest, PredictionResponse

router = APIRouter()

FEATURE_MAPPING = {
    "restaurant_latitude": "Restaurant_latitude",
    "restaurant_longitude": "Restaurant_longitude",
    "delivery_location_latitude": "Delivery_location_latitude",
    "delivery_location_longitude": "Delivery_location_longitude",
    "distance_km": "distance_km",
    "multiple_deliveries": "multiple_deliveries",
    "order_hour": "order_hour",
    "order_dayofweek": "order_dayofweek",
    "weather_conditions": "Weatherconditions",
    "road_traffic_density": "Road_traffic_density",
    "type_of_order": "Type_of_order",
    "type_of_vehicle": "Type_of_vehicle",
    "festival": "Festival",
    "city": "City",
}

@router.get("/health", response_model=HealthResponse)
def health(request: Request):
    model = getattr(request.app.state, "model", None)
    version = getattr(request.app.state, "model_version", "unknown")

    if model is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content=HealthResponse(
                status="error",
                model_loaded=False,
                model_version=version,
            ).model_dump(),
        )

    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=version,
    )

@router.post("/predict", response_model=PredictionResponse)
def predict(request: Request, payload: PredictionRequest):
    start = time.perf_counter()

    model = getattr(request.app.state, "model", None)
    version = getattr(request.app.state, "model_version", "unknown")
    feature_client = getattr(request.app.state, "feature_client", None)
    if model is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"error": "Model not loaded"}
        )

    restaurant_hist_features, used_restaurant_fallback = feature_client.get_restaurant_features(
        payload.restaurant_id
    )
    driver_hist_features, used_driver_fallback = feature_client.get_driver_features(
        payload.delivery_person_id
    )

    df = pd.DataFrame([{
        **restaurant_hist_features,
        **driver_hist_features,
        **{
            v: getattr(payload, k)
            for k, v in FEATURE_MAPPING.items()
        },
        "Delivery_person_Age": driver_hist_features.get("driver_age"),
        "Delivery_person_Ratings": driver_hist_features.get("driver_avg_rating"),
        "Vehicle_condition": driver_hist_features.get("driver_vehicle_condition")
    }])

    if hasattr(model, "feature_names_in_"):
        df = df[list(model.feature_names_in_)]

    pred = round(float(model.predict(df)[0]), 2)

    end = time.perf_counter()
    latency = round((end - start) * 1000, 2)

    return PredictionResponse(
        predicted_eta_min=pred,
        model_version=version,
        used_restaurant_fallback=used_restaurant_fallback,
        used_driver_fallback=used_driver_fallback,
        latency_ms=latency
    )
