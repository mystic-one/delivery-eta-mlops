from botocore.exceptions import ClientError
from fastapi.testclient import TestClient

from api.feature_client import (
    DRIVER_FALLBACK_DEFAULTS,
    RESTAURANT_FALLBACK_DEFAULTS,
    FeatureStoreClient,
)
from api.main import app

client = TestClient(app)

DATA = {
    "restaurant_id": "1234",
    "delivery_person_id": "d524",
    "restaurant_latitude": 16.6,
    "restaurant_longitude": 77.2,
    "delivery_location_latitude": 12.3,
    "delivery_location_longitude": 75.4,
    "distance_km": 10.5,
    "multiple_deliveries": 2,
    "order_hour": 14,
    "order_dayofweek": 3,
    "weather_conditions": "Sunny",
    "road_traffic_density": "Medium",
    "type_of_order": "Meal",
    "type_of_vehicle": "motorcycle",
    "festival": "No",
    "city": "Urban"
}

def test_health_model_loaded():
    app.state.model = "dummy"
    app.state.model_version = "1"

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "model_loaded": True,
        "model_version": "1"
    }

def test_health_model_not_loaded():
    app.state.model = None
    app.state.model_version = "unknown"
    response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "error",
        "model_loaded": False,
        "model_version": "unknown"
    }

class FakeModel:
    def predict(self, df):
        return [19.5]

class FakeFeatureStoreClient:
    def __init__(
        self,
        restaurant_fallback: bool = False,
        driver_fallback: bool = False,
    ) -> None:
        self.restaurant_fallback = restaurant_fallback
        self.driver_fallback = driver_fallback

    def get_restaurant_features(
        self, restaurant_id: str
    ) -> tuple[dict[str, float | int], bool]:
        return RESTAURANT_FALLBACK_DEFAULTS.copy(), self.restaurant_fallback

    def get_driver_features(
        self, delivery_person_id: str
    ) -> tuple[dict[str, float | int], bool]:
        return DRIVER_FALLBACK_DEFAULTS.copy(), self.driver_fallback

def test_predict_happy_path():
    app.state.model = FakeModel()
    app.state.feature_client = FakeFeatureStoreClient()
    data = DATA.copy()

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["predicted_eta_min"] == 19.5
    assert response_data["used_restaurant_fallback"] is False
    assert response_data["used_driver_fallback"] is False

def test_predict_with_fallbacks():
    app.state.model = FakeModel()
    app.state.feature_client = FakeFeatureStoreClient(
        restaurant_fallback=True,
        driver_fallback=True
    )
    data = DATA.copy()

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["predicted_eta_min"] == 19.5
    assert response_data["used_restaurant_fallback"] is True
    assert response_data["used_driver_fallback"] is True

def test_predict_invalid_data():
    app.state.model = FakeModel()
    app.state.feature_client = FakeFeatureStoreClient()
    data = DATA.copy()
    data["distance_km"] = -5  # Invalid value (distance cannot be negative)

    response = client.post("/predict", json=data)

    assert response.status_code == 422  # Expecting validation error for invalid data


class FakeBotoClient:
    def __init__(self, response: dict | None = None, error: Exception | None = None) -> None:
        self.response = {} if response is None else response
        self.error = error

    def get_record(self, FeatureGroupName: str, RecordIdentifierValueAsString: str) -> dict:
        if self.error:
            raise self.error
        return self.response

def test_feature_client_empty_record_returns_fallback() -> None:
    fs_client = FeatureStoreClient(client=FakeBotoClient(response={}))

    rest_features, rest_fallback = fs_client.get_restaurant_features("UNKNOWN_REST")
    driver_features, driver_fallback = fs_client.get_driver_features("UNKNOWN_DRIVER")

    assert rest_fallback is True
    assert rest_features == RESTAURANT_FALLBACK_DEFAULTS
    assert driver_fallback is True
    assert driver_features == DRIVER_FALLBACK_DEFAULTS

def test_feature_client_client_error_returns_fallback() -> None:
    error = ClientError(
        error_response={"Error": {"Code": "InternalFailure", "Message": "Simulated failure"}},
        operation_name="GetRecord",
    )
    fs_client = FeatureStoreClient(client=FakeBotoClient(error=error))

    rest_features, rest_fallback = fs_client.get_restaurant_features("1234")
    driver_features, driver_fallback = fs_client.get_driver_features("d524")

    assert rest_fallback is True
    assert rest_features == RESTAURANT_FALLBACK_DEFAULTS
    assert driver_fallback is True
    assert driver_features == DRIVER_FALLBACK_DEFAULTS
