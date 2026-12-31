import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta, timezone
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Global Disaster Intelligence", page_icon="🌍", layout="wide")

st.markdown("""
<style>
.stApp {background:#f4f7fb;color:#172338}
.block-container {padding-top:1.5rem;max-width:1500px}
.hero {background:linear-gradient(120deg,#10243e,#1d5275);padding:25px 30px;border-radius:18px;color:white;margin-bottom:18px}
.hero h1 {color:white;margin:0;font-size:2rem}
.hero p {color:#dce8f5;margin:8px 0 0}
.metric-card {background:white;border:1px solid #e3eaf2;border-radius:14px;padding:16px}
.small {color:#61738a;font-size:0.88rem}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🌍 Global Disaster Intelligence</h1><p>Live environmental monitoring • Multi-hazard screening • Explainable AI • Global event awareness</p></div>', unsafe_allow_html=True)

@st.cache_data(ttl=900, show_spinner=False)
def geocode(place):
    url = "https://geocoding-api.open-meteo.com/v1/search"
    r = requests.get(url, params={"name": place, "count": 1, "language": "en", "format": "json"}, timeout=20)
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        return None
    x = results[0]
    return {"name": x.get("name", place), "country": x.get("country", ""), "lat": x["latitude"], "lon": x["longitude"]}

@st.cache_data(ttl=600, show_spinner=False)
def get_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,pressure_msl",
        "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,pressure_msl",
        "daily": "temperature_2m_max,precipitation_sum,wind_speed_10m_max",
        "forecast_days": 7, "past_days": 5, "timezone": "auto"
    }
    r = requests.get(url, params=params, timeout=25)
    r.raise_for_status()
    return r.json()

@st.cache_data(ttl=1800, show_spinner=False)
def get_earthquakes():
    url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson"
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    rows = []
    for f in r.json().get("features", []):
        p = f.get("properties", {})
        c = f.get("geometry", {}).get("coordinates", [None, None, None])
        if c[0] is not None and c[1] is not None:
            rows.append({"Place": p.get("place", "Unknown"), "Magnitude": p.get("mag"), "Time": datetime.fromtimestamp(p["time"]/1000, tz=timezone.utc), "Longitude": c[0], "Latitude": c[1], "Depth km": c[2]})
    return pd.DataFrame(rows)

@st.cache_data(ttl=1800, show_spinner=False)
def get_eonet():
    url = "https://eonet.gsfc.nasa.gov/api/v3/events"
    r = requests.get(url, params={"status":"open", "limit":100}, timeout=25)
    r.raise_for_status()
    rows = []
    for event in r.json().get("events", []):
        for geom in event.get("geometry", [])[-1:]:
            coords = geom.get("coordinates")
            if isinstance(coords, list) and len(coords) >= 2 and isinstance(coords[0], (int,float)):
                rows.append({"Event":event.get("title","Unnamed event"), "Category":", ".join(c.get("title","") for c in event.get("categories",[])), "Date":geom.get("date",""), "Longitude":coords[0], "Latitude":coords[1]})
    return pd.DataFrame(rows)

def haversine(lat1, lon1, lat2, lon2):
    a1, a2 = np.radians(lat1), np.radians(lat2)
    dlat, dlon = a2-a1, np.radians(lon2-lon1)
    a = np.sin(dlat/2)**2 + np.cos(a1)*np.cos(a2)*np.sin(dlon/2)**2
    return 6371*2*np.arcsin(np.sqrt(a))

def assess_hazards(cur):
    temp = float(cur.get("temperature_2m", np.nan))
    hum = float(cur.get("relative_humidity_2m", np.nan))
    rain = float(cur.get("precipitation", np.nan))
    wind = float(cur.get("wind_speed_10m", np.nan))
    pressure = float(cur.get("pressure_msl", np.nan))
    items = [
        ("Heavy rainfall / flood context", "HIGH" if rain >= 15 else "MEDIUM" if rain >= 5 else "LOW", "Current precipitation screening; river flooding needs local hydrology data."),
        ("Strong wind", "HIGH" if wind >= 90 else "MEDIUM" if wind >= 55 else "LOW", "Wind-speed screening; not an official cyclone warning."),
        ("Fire-weather conditions", "HIGH" if temp >= 38 and hum <= 25 and wind >= 25 else "MEDIUM" if temp >= 34 and hum <= 35 else "LOW", "Hot, dry and windy conditions can support fire spread."),
        ("Extreme temperature", "HIGH" if temp >= 43 or temp <= -10 else "MEDIUM" if temp >= 38 or temp <= 0 else "LOW", "Temperature threshold screening."),
        ("Atmospheric pressure", "HIGH" if pressure <= 980 else "MEDIUM" if pressure <= 1000 else "LOW", "Low pressure alone does not establish a storm threat.")
    ]
    return pd.DataFrame(items, columns=["Hazard", "Screening level", "Why it was flagged"])

def ai_anomaly(hourly):
    cols = ["temperature_2m","relative_humidity_2m","precipitation","wind_speed_10m","pressure_msl"]
    frame = pd.DataFrame({c: hourly.get(c, []) for c in cols}).replace([np.inf,-np.inf], np.nan).dropna()
    if len(frame) < 48:
        return {"available":False,"reason":"Not enough historical hourly observations to build a stable baseline."}
    latest = frame.iloc[[-1]]
    scaler = StandardScaler()
    x = scaler.fit_transform(frame[cols])
    model = IsolationForest(n_estimators=160, contamination=0.04, random_state=42)
    model.fit(x)
    x_now = scaler.transform(latest[cols])
    pred = int(model.predict(x_now)[0])
    raw = float(model.decision_function(x_now)[0])
    return {"available":True,"is_anomaly":pred == -1,"score":round(raw,3),"samples":len(frame),"baseline":frame[cols].median().to_dict(),"current":latest.iloc[0].to_dict()}

with st.sidebar:
    st.header("Monitoring location")
    place = st.text_input("City or location", "Nagpur")
    refresh = st.button("Refresh live data", use_container_width=True)
    st.caption("Sources: Open-Meteo, USGS Earthquake Hazards Program and NASA EONET.")
    if refresh:
        st.cache_data.clear()
        st.rerun()

if not place.strip():
    st.info("Enter a city or location in the sidebar to begin.")
    st.stop()

try:
    with st.spinner("Fetching live environmental and global event data..."):
        loc = geocode(place.strip())
        if not loc:
            st.error("Location not found. Try a nearby city or a more specific place name.")
            st.stop()
        weather = get_weather(loc["lat"], loc["lon"])
        earthquakes = get_earthquakes()
        eonet = get_eonet()
except requests.RequestException as exc:
    st.error(f"Live data request failed: {exc}")
    st.info("Check your internet connection or use Refresh live data to retry.")
    st.stop()
except Exception as exc:
    st.error(f"Could not load dashboard data: {exc}")
    st.stop()

cur = weather.get("current", {})
st.subheader(f"📍 {loc['name']}, {loc['country']}")
st.caption(f"Coordinates: {loc['lat']:.3f}, {loc['lon']:.3f} • Weather observation: {cur.get('time','not supplied')}")

m1,m2,m3,m4 = st.columns(4)
m1.metric("Temperature", f"{cur.get('temperature_2m','—')} °C")
m2.metric("Humidity", f"{cur.get('relative_humidity_2m','—')} %")
m3.metric("Precipitation", f"{cur.get('precipitation','—')} mm")
m4.metric("Wind speed", f"{cur.get('wind_speed_10m','—')} km/h")

hazards = assess_hazards(cur)
st.subheader("Multi-hazard monitoring")
cols = st.columns(3)
for i, row in hazards.iterrows():
    with cols[i % 3]:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.markdown(f"**{row['Hazard']}**")
        level = row["Screening level"]
        st.markdown(f"### {level}")
        st.caption(row["Why it was flagged"])
        st.markdown('</div>', unsafe_allow_html=True)

st.subheader("AI anomaly screening")
hourly = weather.get("hourly", {})
ai = ai_anomaly(hourly)
if ai["available"]:
    st.write("**Result:**", "Unusual combination of weather variables detected." if ai["is_anomaly"] else "No unusual combination detected in the latest observation.")
    st.metric("Model decision score", ai["score"])
    st.caption(f"Compared with {ai['samples']} hourly observations. This score is model-relative, not a probability or official warning.")
    st.dataframe(pd.DataFrame({"Variable":list(ai["current"].keys()),"Current observation":list(ai["current"].values()),"Historical median":list(ai["baseline"].values())}), use_container_width=True, hide_index=True)
else:
    st.info(ai["reason"])

st.subheader("7-day forecast")
daily = weather.get("daily", {})
forecast = pd.DataFrame({"Date":daily.get("time",[]),"Maximum temperature (°C)":daily.get("temperature_2m_max",[]),"Precipitation (mm)":daily.get("precipitation_sum",[]),"Maximum wind (km/h)":daily.get("wind_speed_10m_max",[])})
if not forecast.empty:
    st.plotly_chart(px.line(forecast, x="Date", y=["Maximum temperature (°C)","Precipitation (mm)","Maximum wind (km/h)"], markers=True, title="Forecast indicators"), use_container_width=True)

st.subheader("Global event awareness")
near_eq = pd.DataFrame()
if not earthquakes.empty:
    earthquakes["Distance km"] = haversine(loc["lat"], loc["lon"], earthquakes["Latitude"].values, earthquakes["Longitude"].values)
    near_eq = earthquakes.sort_values("Distance km").head(10)
    st.write("**Nearest recent earthquakes**")
    st.dataframe(near_eq[["Place","Magnitude","Time","Depth km","Distance km"]], use_container_width=True, hide_index=True)
else:
    st.info("No earthquake feed records were returned.")

if not eonet.empty:
    eonet["Distance km"] = haversine(loc["lat"], loc["lon"], eonet["Latitude"].values, eonet["Longitude"].values)
    st.write("**NASA open natural events — nearest listed events**")
    st.dataframe(eonet.sort_values("Distance km").head(10)[["Event","Category","Date","Distance km"]], use_container_width=True, hide_index=True)

st.subheader("Interactive monitoring map")
map_obj = folium.Map(location=[loc["lat"],loc["lon"]], zoom_start=5, tiles="CartoDB positron")
folium.Marker([loc["lat"],loc["lon"]], tooltip=loc["name"], popup="Selected monitoring location", icon=folium.Icon(color="blue",icon="info-sign")).add_to(map_obj)
if not earthquakes.empty:
    for _, row in earthquakes.head(250).iterrows():
        mag = row["Magnitude"]
        if pd.notna(mag) and mag >= 4:
            folium.CircleMarker([row["Latitude"],row["Longitude"]], radius=max(3,min(10,float(mag))), popup=f"Earthquake M{mag} — {row['Place']}", color="#c2410c", fill=True).add_to(map_obj)
if not eonet.empty:
    for _, row in eonet.head(100).iterrows():
        folium.CircleMarker([row["Latitude"],row["Longitude"]], radius=5, popup=f"{row['Event']} ({row['Category']})", color="#15803d", fill=True).add_to(map_obj)
st_folium(map_obj, width=None, height=520, returned_objects=[])

st.subheader("Data quality and limitations")
quality = pd.DataFrame([
    ["Current weather and forecast","Open-Meteo","Live API response"],
    ["Earthquake activity","USGS","Global feed; event locations and magnitudes"],
    ["Natural events","NASA EONET","Open event catalogue; coverage varies by event type"],
    ["AI anomaly screening","Isolation Forest","Uses available hourly weather variables; not a hazard probability"]
], columns=["Dataset","Provider","Interpretation"])
st.dataframe(quality, use_container_width=True, hide_index=True)
st.warning("This dashboard is an educational monitoring and screening tool. It does not issue official disaster alerts, predict earthquakes, or replace government meteorological, geological, fire, flood or emergency-management authorities. Always follow official local instructions.")
st.caption("Global Disaster Intelligence • Built for academic project demonstration")
