"""AI-Based Disaster Alert and Smart Response System (keyless public data)."""
from datetime import datetime, timedelta, timezone
from html import escape
import folium
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_folium import st_folium

st.set_page_config(page_title="Disaster Alert & Response", layout="wide")
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;700&display=swap');
html,body,.stApp,h1,h2,h3,p,label,button,input{font-family:'IBM Plex Sans',system-ui,sans-serif}
.card{background:#122440;border:1px solid #1F3A5F;border-left:6px solid var(--c);border-radius:10px;padding:14px 18px;margin-bottom:12px;min-height:150px}
.card b{font-size:1.05rem}.lvl{color:var(--c);font-weight:700;font-size:1.5rem}.card small{color:#A9BCD6}
[data-testid="stMetric"]{background:#122440;border-top:2px solid #2DD4BF;border-radius:8px;padding:12px}
</style>""", unsafe_allow_html=True)

COLORS = {"HIGH": "#F87171", "MEDIUM": "#FBBF24", "LOW": "#34D399", "UNKNOWN": "#94A3B8"}
RANK = {"UNKNOWN": 0, "LOW": 1, "MEDIUM": 2, "HIGH": 3}
TIPS = {
    "Flood": "Move to higher ground if water rises. Never walk or drive through floodwater. Keep documents and medicines in a waterproof bag.",
    "Cyclone and storm": "Stay indoors away from windows, secure loose objects, charge phones and follow evacuation orders.",
    "Extreme heat": "Drink water often, avoid midday sun and check on children and older people. Confusion or fainting needs emergency care.",
    "Extreme cold": "Limit time outdoors, wear layers and never heat rooms with charcoal or generators.",
    "Wildfire weather": "Avoid open flames, clear dry material near buildings and be ready to leave. Follow local evacuation advice.",
    "Earthquake activity": "During shaking: drop, cover and hold on. Afterwards expect aftershocks and leave damaged buildings.",
    "Landslide conditions": "Stay away from steep slopes. Cracks, tilting trees or rumbling mean leave immediately.",
}


# ---------- data ----------
def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=20, headers={"User-Agent": "college-pbl-disaster-dashboard/1.0"})
    r.raise_for_status()
    return r.json()


def stamp():
    return datetime.now(timezone.utc).strftime("%d %b %Y %H:%M UTC")


@st.cache_data(ttl=86400, show_spinner=False)
def geocode(query):
    """Open-Meteo first; OpenStreetMap Nominatim adds villages and 'town, state' searches."""
    out, errors = [], []
    name, _, extra = [s.strip() for s in query.partition(",")]
    try:
        for x in get_json("https://geocoding-api.open-meteo.com/v1/search", {"name": name, "count": 15}).get("results", []):
            place = ", ".join(filter(None, [x["name"], x.get("admin2"), x.get("admin1"), x.get("country")]))
            if extra.lower() in place.lower():
                out.append((place, x["latitude"], x["longitude"]))
    except (requests.RequestException, ValueError):
        errors.append("Open-Meteo")
    if len(out) < 3 or extra:
        try:
            for x in get_json("https://nominatim.openstreetmap.org/search", {"q": query, "format": "jsonv2", "limit": 8, "accept-language": "en"}):
                out.append((x["display_name"], float(x["lat"]), float(x["lon"])))
        except (requests.RequestException, ValueError):
            errors.append("OpenStreetMap")
    if errors and not out:
        raise requests.RequestException("Search services unavailable")  # not cached
    return out


@st.cache_data(ttl=900, show_spinner=False)
def weather(lat, lon):
    data = get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": lat, "longitude": lon, "timezone": "auto", "past_days": 92, "forecast_days": 3,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,precipitation,wind_speed_10m,wind_gusts_10m",
        "hourly": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,wind_gusts_10m",
        "daily": "precipitation_sum,temperature_2m_max,wind_gusts_10m_max"})
    return data, stamp()


@st.cache_data(ttl=3600, show_spinner=False)
def river(lat, lon):
    d = get_json("https://flood-api.open-meteo.com/v1/flood", {"latitude": lat, "longitude": lon, "daily": "river_discharge", "past_days": 30, "forecast_days": 7})
    q = pd.to_numeric(pd.Series(d["daily"]["river_discharge"]), errors="coerce")
    base, peak = q.iloc[:30].median(), q.iloc[30:].max()
    # Small streams give unstable ratios, so ignore peaks under 50 m3/s
    return (float(peak / base) if base > 0 and peak >= 50 else 1.0) if pd.notna(peak) and pd.notna(base) else None


@st.cache_data(ttl=86400, show_spinner=False)
def relief(lat, lon):
    """Height difference (m) across points about 2 km around the location."""
    lats = [lat, lat + .02, lat - .02, lat, lat]
    lons = [lon, lon, lon, lon + .02, lon - .02]
    e = get_json("https://api.open-meteo.com/v1/elevation", {"latitude": ",".join(map(str, lats)), "longitude": ",".join(map(str, lons))})["elevation"]
    return max(e) - min(e)


def km(a, b, c, d):
    a, b, c, d = map(np.radians, (a, b, c, d))
    h = np.sin((c - a) / 2) ** 2 + np.cos(a) * np.cos(c) * np.sin((d - b) / 2) ** 2
    return float(12742 * np.arcsin(np.sqrt(h)))


@st.cache_data(ttl=600, show_spinner=False)
def quakes(lat=None, lon=None):
    p = {"format": "geojson", "starttime": (datetime.now(timezone.utc) - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%S"), "minmagnitude": 4.5, "limit": 500}
    if lat is not None:
        p.update(latitude=lat, longitude=lon, maxradiuskm=500, minmagnitude=2.5)
    rows = []
    for f in get_json("https://earthquake.usgs.gov/fdsnws/event/1/query", p)["features"]:
        x, g = f["properties"], f["geometry"]["coordinates"]
        rows.append({"Category": "Earthquakes", "Event": x.get("title"), "Magnitude": x.get("mag"), "Date": pd.to_datetime(x["time"], unit="ms", utc=True).strftime("%Y-%m-%d %H:%M"), "lat": g[1], "lon": g[0], "Source": x.get("url")})
    return rows, stamp()


@st.cache_data(ttl=1800, show_spinner=False)
def eonet():
    rows = []
    for e in get_json("https://eonet.gsfc.nasa.gov/api/v3/events", {"status": "open", "days": 30, "limit": 500})["events"]:
        if not e.get("geometry"):
            continue
        g = e["geometry"][-1]
        c = g["coordinates"]
        while isinstance(c[0], list):  # polygon: use first vertex
            c = c[0]
        src = e.get("sources") or [{}]
        rows.append({"Category": e["categories"][0]["title"], "Event": e["title"], "Magnitude": g.get("magnitudeValue"), "Date": g["date"][:10], "lat": c[1], "lon": c[0], "Source": src[0].get("url") or e.get("link")})
    return rows, stamp()


def safe(fn, *args):
    try:
        return fn(*args)
    except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
        return None


# ---------- risk rules ----------
def level(value, medium, high):
    if value is None or pd.isna(value):
        return "UNKNOWN"
    return "HIGH" if value >= high else "MEDIUM" if value >= medium else "LOW"


def worst(*levels):
    top = max(levels, key=RANK.get)
    # Missing data must never be reported as LOW
    return "UNKNOWN" if top == "LOW" and "UNKNOWN" in levels else top


def fmt(v, unit=""):
    return "n/a" if v is None or pd.isna(v) else f"{v:.1f}{unit}"


def assess(w, ratio, slope, local_q, events, lat, lon):
    h = pd.DataFrame(w["hourly"])
    t = pd.to_datetime(h.pop("time"))
    h = h.apply(pd.to_numeric, errors="coerce")
    now = pd.to_datetime(w["current"]["time"])
    past = h[(t > now - pd.Timedelta("72h")) & (t <= now)]
    nxt = h[(t > now) & (t <= now + pd.Timedelta("24h"))]
    r72, r24 = past.precipitation.sum(min_count=60), nxt.precipitation.sum(min_count=20)
    gust, hot, cold = nxt.wind_gusts_10m.max(), nxt.apparent_temperature.max(), nxt.apparent_temperature.min()
    temp, rh = nxt.temperature_2m.max(), nxt.relative_humidity_2m.min()
    out = {}

    def add(name, lv, reading, rule):
        out[name] = {"level": lv, "reading": reading, "rule": rule}

    lv = worst(level(r24, 64.5, 115), level(r72, 100, 200))
    if ratio is not None:
        lv = worst(lv, level(ratio, 2, 3))
    add("Flood", lv, f"Rain: {fmt(r24, ' mm')} next 24 h, {fmt(r72, ' mm')} past 72 h. River flow ratio: {fmt(ratio, 'x')}", "MEDIUM: 24 h ≥64.5 mm, 72 h ≥100 mm or river ≥2x. HIGH: ≥115 mm, ≥200 mm or ≥3x.")

    def near(cat):
        return min((km(lat, lon, e["lat"], e["lon"]) for e in events or [] if e["Category"] == cat), default=None)

    d = near("Severe Storms")
    lv = level(gust, 60, 90)
    if d is not None and d <= 800:
        lv = worst(lv, "HIGH" if d <= 300 else "MEDIUM")
    add("Cyclone and storm", lv, f"Peak gust {fmt(gust, ' km/h')}. Nearest NASA storm: {fmt(d, ' km')}", "MEDIUM: gust ≥60 km/h or storm within 800 km. HIGH: ≥90 km/h or within 300 km.")
    add("Extreme heat", level(hot, 40, 46), f"Peak feels-like {fmt(hot, ' °C')}", "MEDIUM ≥40 °C, HIGH ≥46 °C (next 24 h).")
    add("Extreme cold", level(-cold, 15, 30), f"Lowest feels-like {fmt(cold, ' °C')}", "MEDIUM ≤-15 °C, HIGH ≤-30 °C (next 24 h).")

    if pd.isna(temp) or pd.isna(rh) or pd.isna(gust):
        lv = "UNKNOWN"
    elif temp >= 35 and rh <= 20 and gust >= 40:
        lv = "HIGH"
    else:
        lv = "MEDIUM" if temp >= 30 and rh <= 30 else "LOW"
    d = near("Wildfires")
    if d is not None and d <= 100:
        lv = worst(lv, "HIGH" if d <= 25 else "MEDIUM")
    add("Wildfire weather", lv, f"Max {fmt(temp, ' °C')}, min humidity {fmt(rh, '%')}, gust {fmt(gust, ' km/h')}. Nearest listed fire: {fmt(d, ' km')}", "MEDIUM: ≥30 °C and humidity ≤30%, or fire within 100 km. HIGH: ≥35 °C, ≤20% and gust ≥40, or fire within 25 km.")

    if local_q is None:
        lv, reading = "UNKNOWN", "USGS unavailable"
    else:
        hits = [(q["Magnitude"] or 0, km(lat, lon, q["lat"], q["lon"])) for q in local_q]
        lv = "HIGH" if any(m >= 5.5 and d <= 300 for m, d in hits) else "MEDIUM" if any(m >= 4.5 or (m >= 4 and d <= 150) for m, d in hits) else "LOW"
        reading = f"{len(hits)} quakes (M2.5+) within 500 km in 7 days; largest M{max((m for m, _ in hits), default=0):.1f}"
    add("Earthquake activity", lv, reading, "Recent activity, NOT a prediction. HIGH: M5.5+ within 300 km. MEDIUM: M4.5+ within 500 km or M4+ within 150 km.")

    if pd.isna(r72) or slope is None:
        lv = "UNKNOWN"
    elif r72 >= 150 and slope >= 150:
        lv = "HIGH"
    else:
        lv = "MEDIUM" if r72 >= 75 and slope >= 80 else "LOW"
    add("Landslide conditions", lv, f"72 h rain {fmt(r72, ' mm')}, terrain relief {fmt(slope, ' m')}", "MEDIUM: ≥75 mm and relief ≥80 m. HIGH: ≥150 mm and ≥150 m. Soil type is not considered.")
    return out


def anomalies(w):
    d = pd.DataFrame(w["daily"]).set_index("time").apply(pd.to_numeric, errors="coerce").dropna()
    d.index = pd.to_datetime(d.index)
    today = pd.to_datetime(w["current"]["time"]).normalize()
    base, new = d[d.index < today], d[d.index >= today].copy()
    if len(base) < 30 or new.empty:
        return None
    mad = (base - base.median()).abs().median() * 1.4826
    z = (new - base.median()) / mad.where(mad > 0, base.std().replace(0, 1)).replace(0, 1)
    try:
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(contamination=0.05, random_state=42).fit(base)
        flags, method = model.predict(new[base.columns]) == -1, "Isolation Forest"
    except Exception:  # optional ML: fall back to statistics
        flags, method = (z.abs() > 3).any(axis=1).to_numpy(), "robust z-score fallback"
    return new, z, base, flags, method


def cards(items):
    cols = st.columns(3)
    for i, (name, r) in enumerate(items):
        cols[i % 3].markdown(f'<div class="card" style="--c:{COLORS[r["level"]]}"><b>{name}</b><div class="lvl">{r["level"]}</div><small>{escape(r["reading"])}</small></div>', unsafe_allow_html=True)


def table(rows):
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={"Source": st.column_config.LinkColumn("Source", display_text="Open")})
    else:
        st.info("No events returned.")


def chart(fig):
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#0F1E36", font_color="#E6EEF8", height=320, margin=dict(l=10, r=10, t=45, b=10))
    st.plotly_chart(fig)


# ---------- location picker ----------
st.session_state.setdefault("place", ("Nagpur, Maharashtra, India", 21.1458, 79.0882))
with st.sidebar:
    st.header("Location")
    with st.form("search"):
        query = st.text_input("City, town or village", placeholder="e.g. Ramtek, Maharashtra")
        if st.form_submit_button("Search") and len(query.strip()) > 1:
            found = safe(geocode, query.strip())
            st.session_state.matches = found or []
            if not found:
                st.warning("Search service unavailable. Try again or enter coordinates." if found is None else "No match. Try 'town, state' or enter coordinates.")
    if st.session_state.get("matches"):
        pick = st.selectbox("Choose the correct match", st.session_state.matches, format_func=lambda m: f"{m[0]} ({m[1]:.3f}, {m[2]:.3f})")
        if st.button("Load this location", type="primary"):
            st.session_state.place = pick
    with st.expander("Enter coordinates"):
        a = st.number_input("Latitude", -90.0, 90.0, 21.1458, format="%.4f")
        b = st.number_input("Longitude", -180.0, 180.0, 79.0882, format="%.4f")
        if st.button("Use coordinates"):
            st.session_state.place = (f"Point {a:.4f}, {b:.4f}", a, b)
    if st.button("Refresh live data"):
        st.cache_data.clear()
    st.caption("Search: Open-Meteo, © OpenStreetMap contributors. In an emergency call your local number (112 in India and the EU).")

name, lat, lon = st.session_state.place
st.title("Disaster Alert & Smart Response")
st.write(f"**{name}** ({lat:.4f}, {lon:.4f})")
st.caption("Automated risk estimates, not official warnings. Follow your meteorological department and disaster authority.")

with st.spinner("Fetching live data"):
    wx = safe(weather, lat, lon)
    ratio, slope = safe(river, lat, lon), safe(relief, lat, lon)
    lq, gq, ev = safe(quakes, lat, lon), safe(quakes), safe(eonet)
if not wx:
    st.error("Open-Meteo weather is unavailable right now. Global events still work; press Refresh to retry.")
events = ev[0] if ev else None
world = (gq[0] if gq else []) + (events or [])
risks = safe(assess, wx[0], ratio, slope, lq[0] if lq else None, events, lat, lon) if wx else None
for label, res in [("USGS", gq), ("NASA EONET", ev)]:
    if not res:
        st.warning(f"{label} is temporarily unavailable.")

overview, analysis, live_map, feed, ai = st.tabs(["Overview", "Hazard Analysis", "Live Map", "Global Events", "AI Insights"])
with overview:
    if wx and risks:
        c = wx[0]["current"]
        metrics = [("Temperature", "temperature_2m", "°C"), ("Feels like", "apparent_temperature", "°C"), ("Humidity", "relative_humidity_2m", "%"), ("Rain now", "precipitation", "mm"), ("Wind", "wind_speed_10m", "km/h"), ("Gusts", "wind_gusts_10m", "km/h")]
        for col, (label, key, unit) in zip(st.columns(6), metrics):
            col.metric(label, fmt(c.get(key), f" {unit}"))
        st.caption(f"Open-Meteo model data for {c['time']} local time. Fetched {wx[1]}.")
        overall = worst(*[r["level"] for r in risks.values()])
        flagged = [k for k, r in risks.items() if r["level"] in ("HIGH", "MEDIUM")]
        st.subheader(f"Overall risk estimate: {overall}")
        st.write("Elevated: " + ", ".join(flagged) if flagged else "No elevated hazard in the available data.")
        cards(risks.items())
        for k in flagged:
            st.warning(f"**{k}:** {TIPS[k]}")
    st.subheader("Recent global events")
    table(sorted(world, key=lambda e: e["Date"], reverse=True)[:8])
with analysis:
    if risks:
        for k, r in risks.items():
            with st.expander(f"{k}: {r['level']}", expanded=r["level"] in ("HIGH", "MEDIUM")):
                st.markdown(f"**Readings:** {r['reading']}\n\n**Thresholds:** {r['rule']}\n\n**Safety response:** {TIPS[k]}")
        h = pd.DataFrame(wx[0]["hourly"])
        h["time"] = pd.to_datetime(h["time"])
        h = h[h.time >= pd.to_datetime(wx[0]["current"]["time"]) - pd.Timedelta("3D")]
        for col, title, limit in [("precipitation", "Hourly rain (mm)", None), ("apparent_temperature", "Feels-like temperature (°C)", 40), ("wind_gusts_10m", "Wind gusts (km/h)", 60), ("relative_humidity_2m", "Humidity (%)", None)]:
            fig = px.line(h, x="time", y=col, title=title + ": past 3 days and forecast", color_discrete_sequence=["#2DD4BF"])
            if limit:
                fig.add_hline(y=limit, line_dash="dash", line_color="#FBBF24")
            chart(fig)
        st.caption("Thresholds are simplified, project-chosen values and have not been locally validated.")
    else:
        st.info("Hazard analysis needs weather data.")
with live_map:
    m = folium.Map(location=[lat, lon], zoom_start=5, tiles="OpenStreetMap")
    overall = worst(*[r["level"] for r in risks.values()]) if risks else "UNKNOWN"
    folium.Marker([lat, lon], tooltip=escape(f"{name}: {overall}"), icon=folium.Icon(color={"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}.get(overall, "gray"))).add_to(m)
    cluster = MarkerCluster().add_to(m)
    hues = {"Earthquakes": "#7C3AED", "Wildfires": "#DC2626", "Severe Storms": "#0369A1", "Volcanoes": "#92400E", "Floods": "#2563EB"}
    for e in world:
        folium.CircleMarker([e["lat"], e["lon"]], radius=7, color=hues.get(e["Category"], "#475569"), fill=True, fill_opacity=.8, popup=folium.Popup(escape(f"{e['Category']}: {e['Event']} ({e['Date']})"), max_width=280)).add_to(cluster)
    st_folium(m, height=560, use_container_width=True, returned_objects=[])
    st.caption("Purple: earthquake. Red: wildfire. Blue: storm or flood. Brown: volcano. Grey: other. Pin colour shows overall estimate.")
with feed:
    st.subheader("Earthquakes, M4.5+, past 7 days (USGS)")
    st.caption(f"Fetched {gq[1]}" if gq else "Unavailable")
    table(gq[0] if gq else [])
    st.subheader("Open natural events, past 30 days (NASA EONET)")
    st.caption(f"Fetched {ev[1]}. Coverage is selective; absence of an event does not mean safety." if ev else "Unavailable")
    cats = sorted({e["Category"] for e in events or []})
    chosen = st.multiselect("Categories", cats, default=cats)
    table([e for e in events or [] if e["Category"] in chosen])
with ai:
    result = safe(anomalies, wx[0]) if wx else None
    if result:
        new, z, base, flags, method = result
        st.subheader("Is the coming weather unusual for the last three months?")
        st.caption(f"Method: {method}, trained on {len(base)} recent days at this location.")
        labels = {"precipitation_sum": "rain", "temperature_2m_max": "maximum temperature", "wind_gusts_10m_max": "peak gust"}
        for (day, row), flag in zip(new.iterrows(), flags):
            key = z.loc[day].abs().idxmax()
            st.write(f"**{day:%d %b}: {'Unusual' if flag else 'Typical'}.** Largest departure is {labels[key]}: {row[key]:.1f} against a median of {base[key].median():.1f}.")
        for col, label in labels.items():
            fig = px.line(pd.concat([base, new]), y=col, title=f"Daily {label}", color_discrete_sequence=["#2DD4BF"])
            fig.add_vline(x=new.index[0], line_dash="dot")
            chart(fig)
    else:
        st.info("Not enough data for anomaly detection.")
    st.info("Limitations: unusual does not mean dangerous. The model has no disaster labels, has no validated accuracy, ignores seasonal change and does not alter hazard levels.")
