from typing import Literal

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    restaurant_id: str = Field(min_length=1)
    delivery_person_id: str = Field(min_length=1)
    restaurant_latitude: float = Field(ge=6.0, le=37.0)
    restaurant_longitude: float = Field(ge=68.0, le=98.0)
    delivery_location_latitude: float = Field(ge=6.0, le=37.0)
    delivery_location_longitude: float = Field(ge=68.0, le=98.0)
    distance_km: float = Field(gt=0.0, le=50.0)
    multiple_deliveries: int = Field(ge=0, le=5)
    order_hour: int = Field(ge=0, le=23)
    order_dayofweek: int = Field(ge=0, le=6)
    weather_conditions: Literal["Cloudy", "Fog", "Sandstorms", "Stormy", "Sunny", "Windy"]
    road_traffic_density: Literal["Low", "Medium", "High", "Jam"]
    type_of_order: Literal["Buffet", "Drinks", "Meal", "Snack"]
    type_of_vehicle: Literal["electric_scooter", "motorcycle", "scooter"]
    festival: Literal["Yes", "No"]
    city: Literal["Metropolitian", "Semi-Urban", "Urban"]


class PredictionResponse(BaseModel):
    predicted_eta_min: float
    model_version: str
    used_restaurant_fallback: bool
    used_driver_fallback: bool
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str


