
import streamlit as st
import requests
import pandas as pd
import numpy as np
from datetime import date, timedelta
from sklearn.ensemble import IsolationForest

# =========================================================
# PAGE CONFIG + THEME
# =========================================================
st.set_page_config(
    page_title="AI Disaster Alert & Smart Response",
    page_icon="🌍",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #071525, #102b40);
    color: #F2F7FC;
}
h1, h2, h3, p, label, span, div {
    color: #F2F7FC;
}
[data-testid="stMetric"] {
    background: #16344B;
    border: 1px solid #286078;
    padding: 15px;
    border-radius: 12px;
}
[data-testid="stDataFrame"] {
    background: #16344B;
}
.stAlert {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

st.title("🌍 AI-Based Disaster Alert & Smart Response System")
st.caption("Live Environmental Monitoring • ML Anomaly Detection • Multi-Hazard Assessment")

# =========================================================
# API CONFIGURATION
# =========================================================
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FLOOD_URL = "https://flood-api.open-meteo.com/v1/flood"
USGS_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson"
NASA_URL = "https://eonet.gsfc.nasa.gov/api/v3/events"

HEADERS = {"User-Agent": "DisasterAlertStudentProject/1.0"}

# =========================================================
# API HELPERS
# =========================================================
def get_json(url, params=None):
    response = requests.get(
        url, params=params, headers=HEADERS, timeout=25
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=3600)
def get_location(city):
    data = get_json(
        GEOCODE_URL,
        {"name": city, "count": 1, "language": "en", "format": "json"}
    )
    results = data.get("results", [])
    if not results:
        raise ValueError(f"Location not found: {city}")
    return results[0]


@st.cache_data(ttl=600)
def get_weather(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "auto",
        "forecast_days": 7,
        "current": (
            "temperature_2m,relative_humidity_2m,precipitation,"
            "wind_speed_10m,wind_gusts_10m,surface_pressure"
        ),
        "hourly": (
            "temperature_2m,relative_humidity_2m,precipitation,"
            "wind_speed_10m,surface_pressure"
        ),
        "daily": (
            "temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,precipitation_probability_max,"
            "wind_speed_10m_max"
        )
    }
    return get_json(WEATHER_URL, params)


@st.cache_data(ttl=1800)
def get_historical_weather(lat, lon, start, end):
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start,
        "end_date": end,
        "timezone": "auto",
        "hourly": (
            "temperature_2m,relative_humidity_2m,"
            "precipitation,wind_speed_10m,surface_pressure"
        )
    }
    return get_json(ARCHIVE_URL, params)


@st.cache_data(ttl=1800)
def get_flood_data(lat, lon):
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "river_discharge",
        "past_days": 30,
        "forecast_days": 7,
        "timezone": "GMT",
        "cell_selection": "nearest"
    }
    return get_json(FLOOD_URL, params)


@st.cache_data(ttl=300)
def get_earthquakes():
    return get_json(USGS_URL)


@st.cache_data(ttl=900)
def get_nasa_events():
    params = {
        "status": "open",
        "days": 30,
        "limit": 100,
        "bbox": "68,35,97,6"
    }
    return get_json(NASA_URL, params)


# =========================================================
# AI MODULE: HISTORICAL WEATHER ANOMALY DETECTION
# =========================================================
FEATURES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure"
]


def train_ai_model(lat, lon):
    end = date.today() - timedelta(days=5)
    start = end - timedelta(days=30)

    historical = get_historical_weather(
        lat, lon, start.isoformat(), end.isoformat()
    )

    hourly = historical.get("hourly", {})
    frame = pd.DataFrame(hourly)

    if frame.empty:
        raise ValueError("Historical weather data is unavailable.")

    frame = frame[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    if len(frame) < 100:
        raise ValueError("Not enough historical records to train the model.")

    model = IsolationForest(
        n_estimators=150,
        contamination=0.03,
        random_state=42
    )
    model.fit(frame)

    return model, frame


def detect_anomaly(model, current):
    sample = pd.DataFrame(
        [[current[k] for k in FEATURES]],
        columns=FEATURES
    )

    prediction = model.predict(sample)[0]
    anomaly_score = model.decision_function(sample)[0]

    return {
        "anomaly": prediction == -1,
        "score": round(float(anomaly_score), 4)
    }


# =========================================================
# HAZARD ASSESSMENT ENGINE
# =========================================================
def risk_level(score):
    if score >= 70:
        return "HIGH"
    elif score >= 40:
        return "MEDIUM"
    return "LOW"


def assess_hazards(weather, flood, earthquake_features):
    current = weather["current"]
    daily = weather["daily"]

    temp = float(current["temperature_2m"])
    humidity = float(current["relative_humidity_2m"])
    rain = float(current["precipitation"])
    wind = float(current["wind_speed_10m"])
    gust = float(current["wind_gusts_10m"])
    pressure = float(current["surface_pressure"])

    forecast_rain = max(
        [float(x or 0) for x in daily["precipitation_sum"]]
        or [0]
    )
    forecast_wind = max(
        [float(x or 0) for x in daily["wind_speed_10m_max"]]
        or [0]
    )

    river_values = flood.get("daily", {}).get("river_discharge", [])
    river_values = [
        float(x) for x in river_values if x is not None
    ]

    river_history = river_values[:30]
    river_forecast = river_values[30:]

    river_baseline = (
        float(np.median(river_history))
        if river_history else None
    )
    river_max_forecast = (
        max(river_forecast) if river_forecast else None
    )

    results = {}

    # FLOOD: rainfall + forecast river discharge
    flood_score = 0
    flood_reasons = []

    if forecast_rain >= 100:
        flood_score += 45
        flood_reasons.append("Heavy forecast rainfall")
    elif forecast_rain >= 50:
        flood_score += 25
        flood_reasons.append("Moderate forecast rainfall")

    if river_baseline and river_max_forecast is not None:
        if river_max_forecast >= river_baseline * 2:
            flood_score += 40
            flood_reasons.append("Forecast river discharge is much higher than recent baseline")
        elif river_max_forecast >= river_baseline * 1.5:
            flood_score += 25
            flood_reasons.append("Forecast river discharge is elevated")

    results["Flood"] = (min(flood_score, 100), flood_reasons)

    # CYCLONE / STRONG WIND CONDITIONS
    cyclone_score = 0
    cyclone_reasons = []

    if max(wind, forecast_wind, gust) >= 100:
        cyclone_score += 70
        cyclone_reasons.append("Very high wind or gust values")
    elif max(wind, forecast_wind, gust) >= 60:
        cyclone_score += 40
        cyclone_reasons.append("Strong wind conditions")

    if pressure <= 980:
        cyclone_score += 30
        cyclone_reasons.append("Low surface pressure")

    results["Cyclone / Strong Wind"] = (
        min(cyclone_score, 100), cyclone_reasons
    )

    # WILDFIRE WEATHER CONDITIONS
    fire_score = 0
    fire_reasons = []

    if temp >= 40 and humidity <= 30 and wind >= 40:
        fire_score = 80
        fire_reasons.append("Hot, dry and windy conditions")
    elif temp >= 35 and humidity <= 50:
        fire_score = 50
        fire_reasons.append("Hot and relatively dry conditions")

    results["Wildfire Weather"] = (fire_score, fire_reasons)

    # LANDSLIDE: rainfall indicator only
    landslide_score = 0
    landslide_reasons = []

    if forecast_rain >= 150:
        landslide_score = 80
        landslide_reasons.append("Very heavy forecast rainfall")
    elif forecast_rain >= 75:
        landslide_score = 50
        landslide_reasons.append("Elevated forecast rainfall")

    results["Landslide"] = (landslide_score, landslide_reasons)

    # EXTREME WEATHER
    extreme_score = 0
    extreme_reasons = []

    if temp >= 45 or max(wind, forecast_wind) >= 120:
        extreme_score = 85
        extreme_reasons.append("Extreme temperature or wind indicator")
    elif temp >= 38 or max(wind, forecast_wind) >= 70:
        extreme_score = 50
        extreme_reasons.append("Elevated temperature or wind")

    results["Extreme Weather"] = (extreme_score, extreme_reasons)

    # EARTHQUAKES: observed events, NOT prediction
    magnitude = earthquake_features.get("max_magnitude")
    quake_score = 0
    quake_reasons = []

    if magnitude is not None:
        if magnitude >= 6:
            quake_score = 90
        elif magnitude >= 4:
            quake_score = 55
        elif magnitude >= 2.5:
            quake_score = 20

        quake_reasons.append(
            f"Largest recent India-region recorded event: M{magnitude}"
        )
    else:
        quake_reasons.append("No qualifying recent event found in the feed")

    results["Seismic Activity (Observed)"] = (
        quake_score, quake_reasons
    )

    return results, river_baseline, river_max_forecast


# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.title("⚙️ Monitoring Settings")
city = st.sidebar.text_input("Enter Indian city", "Pune")
refresh = st.sidebar.button("🔄 Refresh live data")

if refresh:
    st.cache_data.clear()
    st.rerun()

st.sidebar.caption(
    "Data refreshes automatically using source-specific cache intervals."
)

# =========================================================
# MAIN APPLICATION
# =========================================================
try:
    location = get_location(city)

    lat = float(location["latitude"])
    lon = float(location["longitude"])
    place = location.get("name", city)
    region = location.get("admin1", "")
    country = location.get("country", "")

    st.subheader(f"📍 Monitoring: {place}, {region}, {country}")

    with st.spinner("Fetching live environmental data..."):
        weather = get_weather(lat, lon)
        flood = get_flood_data(lat, lon)
        quake_data = get_earthquakes()
        nasa_data = get_nasa_events()

    current = weather["current"]

    # India-region earthquake filtering
    india_quakes = []
    for feature in quake_data.get("features", []):
        coords = feature.get("geometry", {}).get("coordinates", [])
        props = feature.get("properties", {})

        if len(coords) < 2:
            continue

        q_lon, q_lat = coords[0], coords[1]
        if 68 <= q_lon <= 97 and 6 <= q_lat <= 36:
            india_quakes.append({
                "place": props.get("place", "Unknown"),
                "magnitude": props.get("mag"),
                "time": pd.to_datetime(
                    props.get("time"), unit="ms", utc=True
                ),
                "latitude": q_lat,
                "longitude": q_lon,
                "url": props.get("url", "")
            })

    india_quakes.sort(
        key=lambda x: x["time"], reverse=True
    )

    valid_magnitudes = [
        float(q["magnitude"])
        for q in india_quakes
        if q["magnitude"] is not None
    ]

    quake_summary = {
        "count": len(india_quakes),
        "max_magnitude": (
            max(valid_magnitudes) if valid_magnitudes else None
        )
    }

    # AI model
    st.subheader("🧠 AI Anomaly Detection")

    try:
        with st.spinner("Training ML model on historical weather..."):
            model, historical_frame = train_ai_model(lat, lon)

        current_values = {
            key: float(current[key]) for key in FEATURES
        }
        ai_result = detect_anomaly(model, current_values)

        if ai_result["anomaly"]:
            st.warning(
                "⚠️ AI detected unusual environmental conditions "
                "compared with the historical weather baseline."
            )
        else:
            st.success(
                "AI found no strong weather anomaly compared "
                "with the historical baseline."
            )

        st.metric("Anomaly score", ai_result["score"])
        st.caption(
            f"Model: Isolation Forest | Training records: "
            f"{len(historical_frame)} hourly observations"
        )

    except Exception as ai_error:
        ai_result = {"anomaly": False, "score": None}
        st.info(f"AI module unavailable: {ai_error}")

    # Hazard engine
    hazards, river_baseline, river_forecast = assess_hazards(
        weather, flood, quake_summary
    )

    st.divider()
    st.subheader("🌦️ Live Environmental Conditions")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Temperature", f"{current['temperature_2m']} °C")
    c2.metric("Humidity", f"{current['relative_humidity_2m']} %")
    c3.metric("Precipitation", f"{current['precipitation']} mm")
    c4.metric("Wind", f"{current['wind_speed_10m']} km/h")
    c5.metric("Pressure", f"{current['surface_pressure']} hPa")

    st.caption(f"Weather observation time: {current.get('time', 'Unavailable')}")

    # Forecast
    st.subheader("📅 7-Day Weather Forecast")
    forecast_df = pd.DataFrame({
        "Date": weather["daily"]["time"],
        "Max Temperature (°C)": weather["daily"]["temperature_2m_max"],
        "Min Temperature (°C)": weather["daily"]["temperature_2m_min"],
        "Rainfall (mm)": weather["daily"]["precipitation_sum"],
        "Rain Probability (%)": weather["daily"]["precipitation_probability_max"],
        "Max Wind (km/h)": weather["daily"]["wind_speed_10m_max"]
    })
    st.dataframe(forecast_df, use_container_width=True, hide_index=True)

    # River discharge
    st.subheader("🌊 River Discharge Forecast (GloFAS)")
    river_daily = flood.get("daily", {})
    river_df = pd.DataFrame({
        "Date": river_daily.get("time", []),
        "River discharge (m³/s)": river_daily.get("river_discharge", [])
    })

    if not river_df.empty:
        st.line_chart(
            river_df.set_index("Date")["River discharge (m³/s)"]
        )
        st.dataframe(river_df, use_container_width=True, hide_index=True)
        st.caption(
            "Modelled river discharge from the nearest selected grid cell. "
            "It may not represent the river nearest to the city."
        )
    else:
        st.info("River discharge data is not available for this location.")

    # Hazard dashboard
    st.divider()
    st.subheader("🚨 Multi-Hazard Risk Assessment")

    columns = st.columns(3)
    for index, (name, (score, reasons)) in enumerate(hazards.items()):
        level = risk_level(score)
        with columns[index % 3]:
            st.metric(name, level, f"Score: {score}/100")
            if reasons:
                for reason in reasons:
                    st.caption("• " + reason)
            else:
                st.caption("No configured risk indicator triggered.")

    # Earthquake records
    st.divider()
    st.subheader("🌏 Recent Earthquake Records — India Region")
    st.metric("Events in USGS monthly feed", quake_summary["count"])

    if india_quakes:
        quake_df = pd.DataFrame(india_quakes)
        st.dataframe(
            quake_df[["place", "magnitude", "time", "latitude", "longitude", "url"]],
            use_container_width=True,
            hide_index=True
        )

        map_df = quake_df[["latitude", "longitude"]].dropna()
        if not map_df.empty:
            st.map(map_df)
    else:
        st.info("No qualifying India-region earthquake events in this feed.")

    st.caption(
        "Earthquake records are observations from USGS. "
        "This application does not predict earthquakes."
    )

    # NASA event monitoring
    st.divider()
    st.subheader("🛰️ NASA Natural Events — India Region")

    nasa_events = nasa_data.get("events", [])
    if nasa_events:
        event_rows = []
        for event in nasa_events:
            categories = [
                c.get("title", "") for c in event.get("categories", [])
            ]
            geometry = event.get("geometry", [])
            latest_date = geometry[-1].get("date") if geometry else None

            event_rows.append({
                "Event": event.get("title", "Unnamed event"),
                "Category": ", ".join(categories),
                "Latest geometry date": latest_date,
                "Status": "Open",
                "Source": ", ".join(
                    s.get("id", "") for s in event.get("sources", [])
                )
            })

        st.dataframe(
            pd.DataFrame(event_rows),
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No open NASA EONET events returned for this region.")

    # Summary
    st.divider()
    st.subheader("📊 System Summary")

    high_count = sum(
        1 for score, _ in hazards.values()
        if risk_level(score) == "HIGH"
    )
    medium_count = sum(
        1 for score, _ in hazards.values()
        if risk_level(score) == "MEDIUM"
    )
    low_count = len(hazards) - high_count - medium_count

    a, b, c = st.columns(3)
    a.metric("HIGH", high_count)
    b.metric("MEDIUM", medium_count)
    c.metric("LOW", low_count)

    st.success("Live monitoring cycle completed.")

except requests.exceptions.RequestException as e:
    st.error(f"Unable to connect to a data source: {e}")
except Exception as e:
    st.error(f"Application error: {e}")

# =========================================================
# DISCLAIMER
# =========================================================
st.divider()
st.caption(
    "Educational prototype only. Risk scores are heuristic indicators, "
    "not official warnings. ML anomaly detection identifies unusual "
    "weather patterns; it does not predict disasters. "
    "Use official government alerts and emergency services for decisions."
)
st.caption(
    "Weather and flood data: Open-Meteo / GloFAS | "
    "Earthquakes: USGS | Natural events: NASA EONET"
)
