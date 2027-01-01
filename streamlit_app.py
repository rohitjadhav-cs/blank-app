
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import folium
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from streamlit_folium import st_folium
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="Disaster Intelligence | Global Monitor",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# THEME
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background:
      radial-gradient(circle at 80% 0%, rgba(23, 91, 122, .18), transparent 28%),
      #08111f;
    color: #e8f0fa;
}
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1600px;
}
h1, h2, h3 {
    font-family: 'Space Grotesk', sans-serif !important;
}
.hero {
    padding: 25px 28px;
    border: 1px solid #24364b;
    border-radius: 18px;
    background: linear-gradient(120deg, #13263a, #101b2c 60%, #142c3a);
    margin-bottom: 20px;
}
.hero-kicker {
    color: #56d6c2;
    letter-spacing: 2px;
    font-size: 11px;
    font-weight: 800;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 31px;
    font-weight: 700;
    color: #f4f8ff;
    margin: 7px 0 4px 0;
}
.hero-sub {
    color: #9db0c6;
    font-size: 14px;
}
.panel {
    background: #101c2d;
    border: 1px solid #24364b;
    border-radius: 15px;
    padding: 17px 18px;
    margin-bottom: 12px;
}
.panel-label {
    color: #8da4bc;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.1px;
    text-transform: uppercase;
}
.panel-value {
    color: #f4f8ff;
    font-size: 27px;
    font-weight: 700;
    margin-top: 7px;
}
.panel-note {
    color: #91a7bd;
    font-size: 12px;
    margin-top: 3px;
}
.section-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 19px;
    font-weight: 700;
    margin: 18px 0 10px 0;
    color: #edf5ff;
}
.alert-card {
    background: #111e30;
    border: 1px solid #2a3c52;
    border-left: 4px solid #4ba3d3;
    border-radius: 12px;
    padding: 14px 16px;
    margin: 9px 0;
}
.alert-card.warning { border-left-color: #e9b44c; }
.alert-card.critical { border-left-color: #e46b6b; }
.alert-card.normal { border-left-color: #48b99b; }
.alert-name { font-weight: 700; color: #f3f7fc; font-size: 15px; }
.alert-desc { color: #a9bbce; font-size: 13px; margin-top: 5px; }
.small-muted { color: #849bb2; font-size: 12px; }
div[data-testid="stMetric"] {
    background: #101c2d;
    border: 1px solid #24364b;
    padding: 15px;
    border-radius: 14px;
}
div[data-testid="stMetricLabel"] { color: #9cb1c7; }
div[data-testid="stMetricValue"] { color: #f4f8ff; }
.stTextInput input {
    background: #101c2d !important;
    color: #f4f8ff !important;
    border: 1px solid #30445c !important;
}
.stButton button {
    border-radius: 9px;
    border: 1px solid #2e7890;
    background: #123b4c;
    color: #eafaff;
    font-weight: 700;
}
.stButton button:hover {
    border-color: #55c7d2;
    color: white;
}
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# API HELPERS
# ---------------------------------------------------------
GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
USGS_URL = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"

@st.cache_data(ttl=900, show_spinner=False)
def search_places(query):
    params = {
        "name": query,
        "count": 10,
        "language": "en",
        "format": "json"
    }
    response = requests.get(GEOCODE_URL, params=params, timeout=15)
    response.raise_for_status()
    return response.json().get("results", [])

@st.cache_data(ttl=600, show_spinner=False)
def get_weather(latitude, longitude):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,relative_humidity_2m,"
            "apparent_temperature,is_day,precipitation,"
            "rain,showers,snowfall,weather_code,"
            "cloud_cover,pressure_msl,surface_pressure,"
            "wind_speed_10m,wind_direction_10m,"
            "wind_gusts_10m"
        ),
        "hourly": (
            "temperature_2m,precipitation_probability,"
            "precipitation,wind_speed_10m,"
            "wind_gusts_10m,relative_humidity_2m"
        ),
        "daily": (
            "weather_code,temperature_2m_max,temperature_2m_min,"
            "precipitation_sum,wind_speed_10m_max"
        ),
        "forecast_days": 3,
        "timezone": "auto"
    }
    response = requests.get(FORECAST_URL, params=params, timeout=20)
    response.raise_for_status()
    return response.json()

@st.cache_data(ttl=300, show_spinner=False)
def get_earthquakes():
    response = requests.get(USGS_URL, timeout=20)
    response.raise_for_status()
    return response.json()

# ---------------------------------------------------------
# WEATHER TEXT
# ---------------------------------------------------------
def weather_description(code):
    descriptions = {
        0: "Clear sky",
        1: "Mainly clear",
        2: "Partly cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing rime fog",
        51: "Light drizzle",
        53: "Moderate drizzle",
        55: "Dense drizzle",
        61: "Slight rain",
        63: "Moderate rain",
        65: "Heavy rain",
        71: "Slight snow",
        73: "Moderate snow",
        75: "Heavy snow",
        80: "Rain showers",
        81: "Moderate rain showers",
        82: "Violent rain showers",
        95: "Thunderstorm",
        96: "Thunderstorm with hail",
        99: "Severe thunderstorm with hail"
    }
    return descriptions.get(code, "Weather conditions unavailable")

def safe_float(value, default=0):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default

# ---------------------------------------------------------
# EXPLAINABLE WEATHER SCREENING
# ---------------------------------------------------------
def assess_hazards(weather):
    current = weather.get("current", {})
    hourly = weather.get("hourly", {})

    temp = safe_float(current.get("temperature_2m"))
    humidity = safe_float(current.get("relative_humidity_2m"))
    rain = safe_float(current.get("rain"))
    precipitation = safe_float(current.get("precipitation"))
    wind = safe_float(current.get("wind_speed_10m"))
    gust = safe_float(current.get("wind_gusts_10m"))
    pressure = safe_float(current.get("pressure_msl"))
    code = int(safe_float(current.get("weather_code"), -1))

    # Short-term rainfall accumulation from available hourly forecast.
    hourly_rain = hourly.get("precipitation", [])[:6]
    next_six_rain = sum(safe_float(x) for x in hourly_rain)

    results = []

    # FLOOD / HEAVY RAIN SCREENING
    flood_reasons = []
    if next_six_rain >= 40:
        flood_reasons.append(
            f"Forecast precipitation totals about {next_six_rain:.1f} mm over the next six hourly periods."
        )
    if precipitation >= 15 or rain >= 15:
        flood_reasons.append(
            f"Current precipitation is {max(precipitation, rain):.1f} mm for the reported interval."
        )
    if code in [65, 82, 95, 96, 99]:
        flood_reasons.append("Current weather code indicates heavy rain showers or a thunderstorm.")

    if flood_reasons:
        results.append({
            "hazard": "Heavy rainfall / possible flood conditions",
            "level": "Advisory – Monitor Conditions",
            "class": "warning",
            "reasons": flood_reasons,
            "action": "Monitor local official rainfall and flood bulletins. Avoid flooded roads and low-lying areas."
        })
    else:
        results.append({
            "hazard": "Heavy rainfall / possible flood conditions",
            "level": "No strong weather signal detected",
            "class": "normal",
            "reasons": ["The available weather indicators did not cross this app's screening thresholds."],
            "action": "Continue monitoring local conditions. This does not rule out a flood."
        })

    # HIGH WIND / CYCLONE-RELATED WEATHER SCREENING
    wind_reasons = []
    if wind >= 50:
        wind_reasons.append(f"Sustained wind speed is {wind:.1f} km/h.")
    if gust >= 70:
        wind_reasons.append(f"Wind gusts are reported at {gust:.1f} km/h.")
    if pressure and pressure <= 990:
        wind_reasons.append(f"Mean sea-level pressure is relatively low at {pressure:.1f} hPa.")

    if wind_reasons:
        results.append({
            "hazard": "High wind / severe storm conditions",
            "level": "Warning – Check Official Updates",
            "class": "warning",
            "reasons": wind_reasons,
            "action": "Secure loose outdoor objects and follow official meteorological advisories."
        })
    else:
        results.append({
            "hazard": "High wind / severe storm conditions",
            "level": "No strong weather signal detected",
            "class": "normal",
            "reasons": ["Current wind indicators are below the app's screening thresholds."],
            "action": "Check official weather bulletins for cyclone or storm warnings."
        })

    # FIRE WEATHER SCREENING — NOT ACTIVE FIRE DETECTION
    fire_reasons = []
    if temp >= 35:
        fire_reasons.append(f"High air temperature: {temp:.1f} °C.")
    if humidity <= 30:
        fire_reasons.append(f"Low relative humidity: {humidity:.0f}%.")
    if wind >= 25:
        fire_reasons.append(f"Wind speed may support rapid fire spread: {wind:.1f} km/h.")

    if len(fire_reasons) >= 2:
        results.append({
            "hazard": "Fire-weather conditions",
            "level": "Advisory – Elevated Fire Weather",
            "class": "warning",
            "reasons": fire_reasons,
            "action": "Avoid open burning and report smoke or fire to local emergency services."
        })
    else:
        results.append({
            "hazard": "Fire-weather conditions",
            "level": "No strong weather signal detected",
            "class": "normal",
            "reasons": ["Temperature, humidity and wind do not jointly indicate elevated fire weather."],
            "action": "This module does not detect active fires or satellite hotspots."
        })

    # LANDSLIDE-RELEVANT RAINFALL SCREENING
    slide_reasons = []
    if next_six_rain >= 50:
        slide_reasons.append(
            f"High short-term rainfall forecast: {next_six_rain:.1f} mm across the next six hourly periods."
        )
    if code in [65, 82, 95, 96, 99]:
        slide_reasons.append("Heavy rain or thunderstorm conditions are currently reported.")

    if slide_reasons:
        results.append({
            "hazard": "Rainfall-related landslide screening",
            "level": "Advisory – Monitor Slopes",
            "class": "warning",
            "reasons": slide_reasons,
            "action": "Follow local administration guidance. Keep away from unstable slopes and reported landslide zones."
        })
    else:
        results.append({
            "hazard": "Rainfall-related landslide screening",
            "level": "No strong weather signal detected",
            "class": "normal",
            "reasons": ["Rainfall indicators alone do not currently cross the screening thresholds."],
            "action": "Local terrain, soil and slope data are not included in this assessment."
        })

    return results


# ---------------------------------------------------------
# MACHINE-LEARNING INTELLIGENCE
# ---------------------------------------------------------
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
AI_FEATURES = [
    "temperature_2m", "relative_humidity_2m", "precipitation",
    "wind_speed_10m", "wind_gusts_10m", "pressure_msl", "cloud_cover"
]
AI_FEATURE_LABELS = {
    "temperature_2m": "Temperature",
    "relative_humidity_2m": "Humidity",
    "precipitation": "Precipitation",
    "wind_speed_10m": "Wind speed",
    "wind_gusts_10m": "Wind gusts",
    "pressure_msl": "Sea-level pressure",
    "cloud_cover": "Cloud cover"
}

@st.cache_data(ttl=21600, show_spinner=False)
def get_historical_weather(latitude, longitude, start_date, end_date):
    """Fetch hourly historical weather to establish a location-specific baseline."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(AI_FEATURES),
        "timezone": "UTC"
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()

def weather_feature_frame(payload):
    hourly = payload.get("hourly", {})
    frame = pd.DataFrame({name: hourly.get(name, []) for name in AI_FEATURES})
    if frame.empty:
        return frame
    for col in AI_FEATURES:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame.dropna(subset=AI_FEATURES)

def current_feature_row(payload):
    current = payload.get("current", {})
    mapping = {
        "temperature_2m": current.get("temperature_2m"),
        "relative_humidity_2m": current.get("relative_humidity_2m"),
        "precipitation": current.get("precipitation"),
        "wind_speed_10m": current.get("wind_speed_10m"),
        "wind_gusts_10m": current.get("wind_gusts_10m"),
        "pressure_msl": current.get("pressure_msl"),
        "cloud_cover": current.get("cloud_cover")
    }
    return pd.DataFrame([{k: safe_float(v, np.nan) for k, v in mapping.items()}])[AI_FEATURES]

def fit_anomaly_model(history):
    if len(history) < 100:
        raise ValueError("At least 100 complete hourly historical observations are required.")
    model = IsolationForest(
        n_estimators=250, contamination=0.05, random_state=42
    )
    model.fit(history[AI_FEATURES])
    return model

def explain_anomaly(history, current_row):
    """Readable deviation explanation; not SHAP and not causal attribution."""
    baseline = history[AI_FEATURES]
    means = baseline.mean()
    stds = baseline.std().replace(0, np.nan)
    z = ((current_row.iloc[0] - means) / stds).replace([np.inf, -np.inf], np.nan).fillna(0)
    ranked = z.abs().sort_values(ascending=False)
    explanations = []
    for feature in ranked.head(4).index:
        value = current_row.iloc[0][feature]
        zscore = z[feature]
        unit = "%" if feature in ("relative_humidity_2m", "cloud_cover") else (
            " mm" if feature == "precipitation" else (
                " hPa" if feature == "pressure_msl" else (
                    " km/h" if feature in ("wind_speed_10m", "wind_gusts_10m") else " °C"
                )
            )
        )
        explanations.append(
            f"{AI_FEATURE_LABELS[feature]} is {value:.1f}{unit}; "
            f"about {abs(zscore):.1f} standard deviations "
            f"{'above' if zscore >= 0 else 'below'} its recent baseline."
        )
    return explanations, z

def train_random_forest(uploaded_file):
    """Train only on user-supplied, genuinely labelled examples."""
    data = pd.read_csv(uploaded_file)
    required = set(AI_FEATURES + ["hazard_label"])
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("CSV is missing required columns: " + ", ".join(missing))
    clean = data[AI_FEATURES + ["hazard_label"]].dropna()
    if len(clean) < 30:
        raise ValueError("Provide at least 30 labelled rows; more data is strongly recommended.")
    if clean["hazard_label"].nunique() < 2:
        raise ValueError("hazard_label must contain at least two distinct classes.")
    counts = clean["hazard_label"].value_counts()
    stratify = clean["hazard_label"] if counts.min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        clean[AI_FEATURES], clean["hazard_label"],
        test_size=0.2, random_state=42, stratify=stratify
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=2,
        class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    return model, accuracy_score(y_test, prediction), clean, classification_report(
        y_test, prediction, zero_division=0, output_dict=False
    )

# ---------------------------------------------------------
# EARTHQUAKE DATA
# ---------------------------------------------------------
def earthquake_dataframe(geojson):
    rows = []
    for feature in geojson.get("features", []):
        props = feature.get("properties", {}) or {}
        geometry = feature.get("geometry", {}) or {}
        coords = geometry.get("coordinates", [None, None, None])
        if len(coords) < 2:
            continue
        rows.append({
            "place": props.get("place") or "Location unavailable",
            "magnitude": props.get("mag"),
            "time": props.get("time"),
            "latitude": coords[1],
            "longitude": coords[0],
            "depth_km": coords[2] if len(coords) > 2 else None,
            "url": props.get("url")
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
        df["magnitude"] = pd.to_numeric(df["magnitude"], errors="coerce")
        df["depth_km"] = pd.to_numeric(df["depth_km"], errors="coerce")
    return df

# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <div class="hero-kicker">GLOBAL DISASTER INTELLIGENCE PLATFORM</div>
  <div class="hero-title">🌍 Disaster Alert & Smart Response</div>
  <div class="hero-sub">
    Live environmental monitoring · Multi-hazard screening · Earthquake intelligence · Explainable alerts
  </div>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌐 Control Centre")
    st.caption("Global location monitoring")

    city_query = st.text_input(
        "Search city or town",
        value="Pune",
        placeholder="Enter any city, town or place..."
    )

    search_clicked = st.button("🔎 Search location", use_container_width=True)

    if "selected_place" not in st.session_state:
        st.session_state.selected_place = {
            "name": "Pune",
            "country": "India",
            "latitude": 18.5204,
            "longitude": 73.8567,
            "timezone": "Asia/Kolkata"
        }

    if search_clicked:
        if city_query.strip():
            try:
                places = search_places(city_query.strip())
                if places:
                    st.session_state.search_results = places
                else:
                    st.session_state.search_results = []
                    st.warning("No matching location found. Try another spelling.")
            except requests.RequestException:
                st.error("Location search is temporarily unavailable.")

    places = st.session_state.get("search_results", [])
    if places:
        labels = [
            f"{p.get('name', 'Unknown')}, {p.get('admin1', '')}, {p.get('country', '')}"
            for p in places
        ]
        selected_label = st.selectbox("Choose matching location", labels)
        selected_index = labels.index(selected_label)
        p = places[selected_index]
        if st.button("Use this location", use_container_width=True):
            st.session_state.selected_place = {
                "name": p.get("name", "Unknown"),
                "country": p.get("country", ""),
                "latitude": p["latitude"],
                "longitude": p["longitude"],
                "timezone": p.get("timezone", "UTC")
            }
            st.session_state.search_results = []
            st.rerun()

    st.divider()
    st.markdown("### Selected location")
    place = st.session_state.selected_place
    st.markdown(f"**{place['name']}**")
    st.caption(place.get("country", ""))
    st.caption(
        f"Lat {place['latitude']:.3f} · Lon {place['longitude']:.3f}"
    )
    st.divider()
    st.caption("Data providers")
    st.markdown("- Open-Meteo")
    st.markdown("- USGS Earthquake Hazards")
    st.caption("Public data · No paid map key required")

# ---------------------------------------------------------
# FETCH SELECTED LOCATION DATA
# ---------------------------------------------------------
place = st.session_state.selected_place

try:
    with st.spinner("Retrieving live environmental data..."):
        weather = get_weather(place["latitude"], place["longitude"])
    weather_error = None
except requests.RequestException as e:
    weather = None
    weather_error = str(e)

try:
    with st.spinner("Loading global earthquake feed..."):
        earthquake_json = get_earthquakes()
    earthquake_error = None
    eq_df = earthquake_dataframe(earthquake_json)
except (requests.RequestException, ValueError, KeyError) as e:
    earthquake_error = str(e)
    eq_df = pd.DataFrame()

# ---------------------------------------------------------
# LIVE WEATHER DASHBOARD
# ---------------------------------------------------------
st.markdown('<div class="section-title">01 / Live environmental overview</div>', unsafe_allow_html=True)

if weather is None:
    st.error("Live weather data could not be retrieved. Check your internet connection and retry.")
    st.caption(weather_error)
else:
    current = weather.get("current", {})
    units = weather.get("current_units", {})
    weather_code = int(safe_float(current.get("weather_code"), -1))
    current_time = current.get("time", "Unavailable")

    st.markdown(
        f"**{place['name']}, {place['country']}**  ·  "
        f"{weather_description(weather_code)}  ·  "
        f"Updated: `{current_time}`"
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(
        "Temperature",
        f"{safe_float(current.get('temperature_2m')):.1f} °C",
        f"Feels {safe_float(current.get('apparent_temperature')):.1f} °C"
    )
    c2.metric(
        "Humidity",
        f"{safe_float(current.get('relative_humidity_2m')):.0f}%"
    )
    c3.metric(
        "Wind speed",
        f"{safe_float(current.get('wind_speed_10m')):.1f} km/h"
    )
    c4.metric(
        "Wind gusts",
        f"{safe_float(current.get('wind_gusts_10m')):.1f} km/h"
    )
    c5.metric(
        "Pressure",
        f"{safe_float(current.get('pressure_msl')):.0f} hPa"
    )

    # -----------------------------------------------------
    # FORECAST CHART
    # -----------------------------------------------------
    st.markdown('<div class="section-title">02 / Short-term forecast</div>', unsafe_allow_html=True)

    hourly = weather.get("hourly", {})
    forecast_df = pd.DataFrame({
        "time": pd.to_datetime(hourly.get("time", [])),
        "Temperature (°C)": hourly.get("temperature_2m", []),
        "Rain probability (%)": hourly.get("precipitation_probability", []),
        "Rain (mm)": hourly.get("precipitation", []),
        "Wind (km/h)": hourly.get("wind_speed_10m", [])
    }).head(24)

    if not forecast_df.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=forecast_df["time"],
            y=forecast_df["Temperature (°C)"],
            name="Temperature",
            mode="lines",
            line=dict(width=3, color="#54c7d9"),
            yaxis="y"
        ))
        fig.add_trace(go.Bar(
            x=forecast_df["time"],
            y=forecast_df["Rain (mm)"],
            name="Rainfall",
            marker_color="rgba(73, 142, 214, .55)",
            yaxis="y2"
        ))
        fig.update_layout(
            height=330,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#b8c9dc"),
            margin=dict(l=10, r=10, t=20, b=10),
            legend=dict(orientation="h", y=1.12),
            xaxis=dict(showgrid=False, title="Local forecast time"),
            yaxis=dict(title="Temperature °C", gridcolor="#26374b"),
            yaxis2=dict(
                title="Rainfall mm",
                overlaying="y",
                side="right",
                showgrid=False
            )
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Hourly forecast is currently unavailable.")

    # -----------------------------------------------------
    # HAZARD SCREENING
    # -----------------------------------------------------
    st.markdown('<div class="section-title">03 / Multi-hazard intelligence</div>', unsafe_allow_html=True)
    st.caption(
        "Rule-based screening of available weather indicators. "
        "These results are not official warnings or confirmed incidents."
    )

    hazard_results = assess_hazards(weather)

    for item in hazard_results:
        css_class = item["class"]
        reasons = "".join([f"<li>{r}</li>" for r in item["reasons"]])
        st.markdown(f"""
        <div class="alert-card {css_class}">
          <div class="alert-name">{item['hazard']}</div>
          <div style="margin-top:5px;color:#d5e3f1;font-weight:700;">
            {item['level']}
          </div>
          <div class="alert-desc">
            <b>Evidence considered</b>
            <ul>{reasons}</ul>
            <b>Suggested response:</b> {item['action']}
          </div>
          <div class="small-muted" style="margin-top:8px;">
            Status: AI weather screening · Not independently verified
          </div>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------
# AI INTELLIGENCE CENTRE
# ---------------------------------------------------------
st.markdown('<div class="section-title">04 / AI intelligence centre</div>', unsafe_allow_html=True)
st.caption(
    "Unsupervised anomaly detection learns a baseline from recent historical weather. "
    "Random Forest is trained only when you provide a labelled dataset."
)

ai_tab1, ai_tab2 = st.tabs(["Environmental anomaly detection", "Train hazard classifier"])

with ai_tab1:
    if weather is None:
        st.info("Live weather is unavailable, so anomaly detection cannot run.")
    else:
        now_utc = datetime.now(timezone.utc).date()
        end_date = now_utc - pd.Timedelta(days=2)
        start_date = end_date - pd.Timedelta(days=29)
        try:
            with st.spinner("Building a 30-day local weather baseline..."):
                historical_json = get_historical_weather(
                    place["latitude"], place["longitude"],
                    start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")
                )
            history_df = weather_feature_frame(historical_json)
            current_row = current_feature_row(weather)
            if len(history_df) < 100 or current_row.isna().any(axis=None):
                st.warning("Insufficient complete historical/current observations for anomaly detection.")
            else:
                anomaly_model = fit_anomaly_model(history_df)
                anomaly_flag = int(anomaly_model.predict(current_row[AI_FEATURES])[0] == -1)
                anomaly_score = float(anomaly_model.decision_function(current_row[AI_FEATURES])[0])
                explanations, z_scores = explain_anomaly(history_df, current_row)
                a1, a2, a3 = st.columns(3)
                a1.metric("Historical observations", f"{len(history_df):,}")
                a2.metric("Model result", "Unusual pattern" if anomaly_flag else "Within baseline")
                a3.metric("Anomaly decision score", f"{anomaly_score:.3f}")
                if anomaly_flag:
                    st.warning("The model identified the current weather combination as unusual compared with the selected location's historical baseline.")
                else:
                    st.success("The current weather combination is not flagged as unusual against the selected location's historical baseline.")
                st.markdown("**Largest feature deviations from the historical baseline**")
                for explanation in explanations:
                    st.write("• " + explanation)
                st.caption(
                    "Model: Isolation Forest · 30-day hourly Open-Meteo archive baseline. "
                    "An anomaly is not proof of a disaster and a normal result does not rule one out. "
                    "Feature deviations are descriptive explanations, not causal SHAP values."
                )
                importance_df = pd.DataFrame({
                    "Environmental feature": [AI_FEATURE_LABELS[x] for x in z_scores.index],
                    "Absolute deviation (standard deviations)": z_scores.abs().values
                }).sort_values("Absolute deviation (standard deviations)", ascending=False)
                fig_ai = go.Figure(go.Bar(
                    x=importance_df["Absolute deviation (standard deviations)"],
                    y=importance_df["Environmental feature"],
                    orientation="h",
                    marker_color="#54c7d9"
                ))
                fig_ai.update_layout(
                    height=300, paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#b8c9dc"),
                    margin=dict(l=10, r=10, t=15, b=10),
                    xaxis_title="Absolute deviation (standard deviations)",
                    yaxis=dict(autorange="reversed", showgrid=False),
                    xaxis=dict(gridcolor="#26374b")
                )
                st.plotly_chart(fig_ai, use_container_width=True)
        except (requests.RequestException, ValueError, KeyError) as exc:
            st.warning("Historical baseline could not be prepared: " + str(exc))

with ai_tab2:
    st.write(
        "Upload a CSV containing real historical weather observations and a verified "
        "`hazard_label` for each row. The model will not invent training labels."
    )
    st.code(
        "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,"
        "wind_gusts_10m,pressure_msl,cloud_cover,hazard_label",
        language="text"
    )
    training_file = st.file_uploader(
        "Upload labelled training CSV", type=["csv"], key="rf_training_csv"
    )
    if training_file is not None:
        try:
            rf_model, rf_accuracy, training_data, rf_report = train_random_forest(training_file)
            st.session_state["sentinel_rf_model"] = rf_model
            st.session_state["sentinel_rf_accuracy"] = rf_accuracy
            st.session_state["sentinel_rf_columns"] = AI_FEATURES
            r1, r2, r3 = st.columns(3)
            r1.metric("Labelled records", f"{len(training_data):,}")
            r2.metric("Hazard classes", training_data["hazard_label"].nunique())
            r3.metric("Holdout accuracy", f"{rf_accuracy:.1%}")
            st.markdown("**Holdout classification report**")
            st.code(rf_report, language="text")
            if weather is not None:
                live_row = current_feature_row(weather)
                if not live_row.isna().any(axis=None):
                    predicted = rf_model.predict(live_row[AI_FEATURES])[0]
                    st.info(f"Current weather feature classification: **{predicted}**")
            importance = pd.DataFrame({
                "Feature": [AI_FEATURE_LABELS[x] for x in AI_FEATURES],
                "Importance": rf_model.feature_importances_
            }).sort_values("Importance", ascending=False)
            fig_rf = go.Figure(go.Bar(
                x=importance["Importance"], y=importance["Feature"],
                orientation="h", marker_color="#54c7d9"
            ))
            fig_rf.update_layout(
                height=300, paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#b8c9dc"),
                margin=dict(l=10, r=10, t=15, b=10),
                xaxis_title="Random Forest feature importance",
                yaxis=dict(autorange="reversed", showgrid=False)
            )
            st.plotly_chart(fig_rf, use_container_width=True)
            st.caption("Holdout accuracy is a basic diagnostic, not proof of operational disaster-prediction performance.")
        except (ValueError, pd.errors.ParserError) as exc:
            st.error("Training could not be completed: " + str(exc))
    else:
        st.info(
            "Random Forest is ready for labelled data, but no trained classifier is claimed yet. "
            "A model trained on labels generated from the app's own thresholds would only reproduce those rules."
        )

# ---------------------------------------------------------
# EARTHQUAKE INTELLIGENCE
# ---------------------------------------------------------
st.markdown('<div class="section-title">05 / Global earthquake intelligence</div>', unsafe_allow_html=True)

if earthquake_error:
    st.warning("The USGS earthquake feed is temporarily unavailable.")
else:
    if eq_df.empty:
        st.info("No earthquake records were returned by the feed.")
    else:
        significant = eq_df[eq_df["magnitude"].notna()].copy()
        e1, e2, e3 = st.columns(3)
        e1.metric("Events in feed", len(eq_df))
        e2.metric(
            "Magnitude 4.5+",
            int((significant["magnitude"] >= 4.5).sum())
        )
        e3.metric(
            "Largest reported magnitude",
            f"{significant['magnitude'].max():.1f}"
            if not significant.empty else "N/A"
        )

        display_eq = significant.sort_values(
            "time", ascending=False
        ).head(12).copy()
        if not display_eq.empty:
            display_eq["time"] = display_eq["time"].dt.strftime("%Y-%m-%d %H:%M UTC")
            display_eq = display_eq.rename(columns={
                "place": "Location",
                "magnitude": "Magnitude",
                "time": "Time",
                "depth_km": "Depth (km)"
            })
            st.dataframe(
                display_eq[["Location", "Magnitude", "Depth (km)", "Time"]],
                use_container_width=True,
                hide_index=True
            )

# ---------------------------------------------------------
# GLOBAL MAP
# ---------------------------------------------------------
st.markdown('<div class="section-title">06 / Interactive global situation map</div>', unsafe_allow_html=True)
st.caption("OpenStreetMap base layer · Selected location and recent USGS earthquake events")

map_obj = folium.Map(
    location=[place["latitude"], place["longitude"]],
    zoom_start=5,
    tiles="OpenStreetMap",
    control_scale=True
)

folium.Marker(
    [place["latitude"], place["longitude"]],
    tooltip=f"Selected monitoring location: {place['name']}",
    popup=f"<b>{place['name']}, {place['country']}</b><br>Weather monitoring location",
    icon=folium.Icon(color="blue", icon="info-sign")
).add_to(map_obj)

if not eq_df.empty:
    for _, event in eq_df.head(150).iterrows():
        mag = event.get("magnitude")
        if pd.isna(mag):
            continue
        radius = max(3, min(12, float(mag) * 1.5))
        folium.CircleMarker(
            location=[event["latitude"], event["longitude"]],
            radius=radius,
            color="#e58a62",
            fill=True,
            fill_color="#e58a62",
            fill_opacity=0.65,
            tooltip=f"M{mag:.1f} · {event['place']}",
            popup=(
                f"<b>Earthquake</b><br>"
                f"Magnitude: {mag:.1f}<br>"
                f"Location: {event['place']}<br>"
                f"Depth: {event['depth_km']} km"
            )
        ).add_to(map_obj)

st_folium(
    map_obj,
    use_container_width=True,
    height=510,
    returned_objects=[]
)

# ---------------------------------------------------------
# DATA AND MODEL TRANSPARENCY
# ---------------------------------------------------------
st.markdown('<div class="section-title">07 / Data transparency & limitations</div>', unsafe_allow_html=True)

t1, t2 = st.columns(2)
with t1:
    st.markdown("""
    <div class="panel">
      <div class="panel-label">Live data providers</div>
      <p><b>Open-Meteo</b><br>
      Current weather and forecast variables for the selected coordinates.</p>
      <p><b>USGS Earthquake Hazards Program</b><br>
      Recent global earthquake event feed.</p>
      <div class="small-muted">Feed availability and update timing depend on the providers.</div>
    </div>
    """, unsafe_allow_html=True)

with t2:
    st.markdown("""
    <div class="panel">
      <div class="panel-label">Screening limitations</div>
      <p>Flood screening does not include river gauges or local drainage models.</p>
      <p>Landslide screening does not include slope, soil saturation or terrain models.</p>
      <p>Fire-weather screening does not confirm active fires or satellite hotspots.</p>
      <p>Cyclone confirmation requires official meteorological agency bulletins.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div style="border-top:1px solid #26374b;margin-top:25px;padding-top:14px;">
  <div class="small-muted">
    AI-Based Disaster Alert & Smart Response System · Academic prototype
    <br>For situational awareness and demonstration only. Always follow official emergency instructions.
  </div>
</div>
""", unsafe_allow_html=True)
