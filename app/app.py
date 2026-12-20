import math
import os

import pandas as pd
import requests
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

st.set_page_config(page_title="Delivery ETA Predictor", page_icon="🛵", layout="wide")

WEATHER_OPTIONS = ["Sunny", "Cloudy", "Fog", "Sandstorms", "Stormy", "Windy"]
TRAFFIC_OPTIONS = ["Low", "Medium", "High", "Jam"]
ORDER_TYPES = ["Meal", "Snack", "Drinks", "Buffet"]
VEHICLE_TYPES = ["motorcycle", "scooter", "electric_scooter"]
FESTIVAL_OPTIONS = ["No", "Yes"]
CITY_OPTIONS = ["Metropolitian", "Urban", "Semi-Urban"]

KNOWN_PRESET = {
    "delivery_person_id": "AGRRES04DEL03",
    "restaurant_latitude": 11.021,
    "restaurant_longitude": 76.995,
    "delivery_location_latitude": 11.051,
    "delivery_location_longitude": 77.015,
    "multiple_deliveries": 1,
    "order_hour": 19,
    "order_dayofweek": 5,
    "weather_conditions": "Sunny",
    "road_traffic_density": "High",
    "type_of_order": "Meal",
    "type_of_vehicle": "motorcycle",
    "festival": "No",
    "city": "Urban",
}

COLD_START_PRESET = {
    **KNOWN_PRESET,
    "delivery_person_id": "UNKNOWN_DRIVER",
    "restaurant_latitude": 18.520,
    "restaurant_longitude": 73.856,
    "delivery_location_latitude": 18.540,
    "delivery_location_longitude": 73.876,
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return round(2 * r * math.asin(math.sqrt(a)), 2)


# --- Session State ---
if "history" not in st.session_state:
    st.session_state.history = []
if "form_defaults" not in st.session_state:
    st.session_state.form_defaults = KNOWN_PRESET.copy()

# --- Sidebar: Endpoint Config & Health Check ---
try:
    default_api_url = st.secrets["API_BASE_URL"]
except (StreamlitSecretNotFoundError, KeyError):
    default_api_url = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
with st.sidebar:
    st.header("API Configuration")
    api_base_url = st.text_input("ECS API Base URL", value=default_api_url).rstrip("/")

    if st.button("Check /health", use_container_width=True):
        try:
            r = requests.get(f"{api_base_url}/health", timeout=5)
            r.raise_for_status()
            st.success(f"Healthy: {r.json()}")
        except requests.exceptions.RequestException:
            st.info(
                "ECS API is currently scaled to 0 tasks ($0/hr FinOps mode) or unreachable. "
                "Update the URL above if running locally."
            )

    st.divider()
    st.caption("Model: HistGBDT `@champion` (Holdout MAE: 2.99 min vs. Canvas 3.08 min)")

st.title("🛵 Real-Time Food Delivery ETA Platform")
tab1, tab2 = st.tabs(["Live Order Simulator", "Latency & Feature Inspector"])

# --- TAB 1: Live Order Simulator ---
with tab1:
    col_p1, col_p2, _ = st.columns([1, 1, 2])
    if col_p1.button("Preset: Known Entities (Feature Store)", use_container_width=True):
        st.session_state.form_defaults = KNOWN_PRESET.copy()
        st.rerun()
    if col_p2.button("Preset: Cold-Start (Fallback Test)", use_container_width=True):
        st.session_state.form_defaults = COLD_START_PRESET.copy()
        st.rerun()

    d = st.session_state.form_defaults
    with st.form("order_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            delivery_person_id = st.text_input("Delivery Person ID", value=d["delivery_person_id"])
            weather = st.selectbox(
                "Weather", WEATHER_OPTIONS, index=WEATHER_OPTIONS.index(d["weather_conditions"])
            )
            traffic = st.selectbox(
                "Road Traffic",
                TRAFFIC_OPTIONS,
                index=TRAFFIC_OPTIONS.index(d["road_traffic_density"]),
            )
            city = st.selectbox("City", CITY_OPTIONS, index=CITY_OPTIONS.index(d["city"]))
        with c2:
            rest_lat = st.number_input(
                "Restaurant Lat", value=d["restaurant_latitude"], format="%.4f"
            )
            rest_lon = st.number_input(
                "Restaurant Lon", value=d["restaurant_longitude"], format="%.4f"
            )
            del_lat = st.number_input(
                "Delivery Lat", value=d["delivery_location_latitude"], format="%.4f"
            )
            del_lon = st.number_input(
                "Delivery Lon", value=d["delivery_location_longitude"], format="%.4f"
            )
        with c3:
            order_type = st.selectbox(
                "Order Type", ORDER_TYPES, index=ORDER_TYPES.index(d["type_of_order"])
            )
            vehicle_type = st.selectbox(
                "Vehicle Type", VEHICLE_TYPES, index=VEHICLE_TYPES.index(d["type_of_vehicle"])
            )
            festival = st.selectbox(
                "Festival", FESTIVAL_OPTIONS, index=FESTIVAL_OPTIONS.index(d["festival"])
            )
            multiple_deliveries = st.slider(
                "Multiple Deliveries", 0, 5, int(d["multiple_deliveries"])
            )
            order_hour = st.slider("Order Hour (0-23)", 0, 23, int(d["order_hour"]))
            order_dayofweek = st.slider(
                "Day of Week (0=Mon, 6=Sun)", 0, 6, int(d["order_dayofweek"])
            )

        submitted = st.form_submit_button("Predict ETA", type="primary", use_container_width=True)

    if submitted:
        payload = {
            "restaurant_id": f"REST_{rest_lat:.3f}_{rest_lon:.3f}",
            "delivery_person_id": delivery_person_id,
            "restaurant_latitude": rest_lat,
            "restaurant_longitude": rest_lon,
            "delivery_location_latitude": del_lat,
            "delivery_location_longitude": del_lon,
            "distance_km": max(haversine_km(rest_lat, rest_lon, del_lat, del_lon), 0.1),
            "multiple_deliveries": multiple_deliveries,
            "order_hour": order_hour,
            "order_dayofweek": order_dayofweek,
            "weather_conditions": weather,
            "road_traffic_density": traffic,
            "type_of_order": order_type,
            "type_of_vehicle": vehicle_type,
            "festival": festival,
            "city": city,
        }
        try:
            resp = requests.post(f"{api_base_url}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            result = resp.json()

            st.session_state.history.append({"request": payload, "response": result})

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Predicted ETA", f"{result['predicted_eta_min']:.1f} min")
            m2.metric("API Latency", f"{result['latency_ms']:.1f} ms")
            m3.metric(
                "Restaurant Store", "Fallback" if result["used_restaurant_fallback"] else "Live Hit"
            )
            m4.metric("Driver Store", "Fallback" if result["used_driver_fallback"] else "Live Hit")
        except requests.exceptions.RequestException as exc:
            st.info(
                "Could not reach the ECS Fargate endpoint. For FinOps cost control, "
                "the ECS service is scaled to 0 tasks when idle. Check the URL in the "
                "sidebar or watch the recorded demo in the README."
            )
            st.caption(f"Details: {exc}")

# --- TAB 2: Latency & Feature Inspector ---
with tab2:
    if not st.session_state.history:
        st.info(
            "Run at least one prediction in Tab 1 to populate latency metrics and JSON inspection."
        )
    else:
        latencies = [h["response"]["latency_ms"] for h in st.session_state.history]
        fallbacks = [
            h["response"]["used_restaurant_fallback"] or h["response"]["used_driver_fallback"]
            for h in st.session_state.history
        ]
        s = pd.Series(latencies)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Requests", len(latencies))
        k2.metric("p50 Latency", f"{s.quantile(0.50):.1f} ms")
        k3.metric("p95 Latency", f"{s.quantile(0.95):.1f} ms")
        k4.metric("Fallback Rate", f"{(sum(fallbacks) / len(fallbacks)) * 100:.0f}%")

        st.subheader("API Latency Over Requests (ms)")
        st.line_chart(pd.DataFrame({"latency_ms": latencies}))

        latest = st.session_state.history[-1]
        with st.expander("Latest Request & Response JSON", expanded=True):
            j1, j2 = st.columns(2)
            j1.json(latest["request"])
            j2.json(latest["response"])
