
import streamlit as st
import requests
import pandas as pd
import plotly.graph_objects as go
import pydeck as pdk
from datetime import datetime, timezone

# =========================================================
# SENTINEL | GLOBAL DISASTER INTELLIGENCE
# =========================================================

st.set_page_config(
    page_title="SENTINEL | Global Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ---------------- DESIGN SYSTEM ----------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600;700&display=swap');

:root {
 --bg:#080d16;
 --surface:#101824;
 --surface2:#141f2e;
 --line:#263448;
 --muted:#8191a6;
 --white:#eaf1fa;
 --cyan:#49d9e8;
 --orange:#ffad55;
 --red:#ff626f;
 --green:#53d6a1;
}

html,body,[class*="css"] {
 font-family:Inter,sans-serif;
 color:var(--white);
}
.stApp {
 background:var(--bg);
}
.block-container {
 max-width:1800px;
 padding:1rem 1.7rem 3rem;
}
header {visibility:hidden;}
footer {visibility:hidden;}

.topbar {
 display:flex;
 justify-content:space-between;
 align-items:center;
 border-bottom:1px solid var(--line);
 padding:10px 0 18px;
 margin-bottom:20px;
}
.brand {
 font-family:'Space Grotesk';
 font-size:25px;
 font-weight:700;
 letter-spacing:3px;
}
.brand span {color:var(--cyan);}
.brand-sub {
 font-size:9px;
 letter-spacing:3px;
 color:var(--muted);
 margin-top:3px;
}
.live {
 color:var(--green);
 font-size:11px;
 font-weight:700;
 letter-spacing:2px;
}
.page-head {
 font-family:'Space Grotesk';
 font-size:27px;
 font-weight:700;
 letter-spacing:-1px;
 margin:8px 0 2px;
}
.subhead {
 color:var(--muted);
 font-size:12px;
 margin-bottom:16px;
}
.eyebrow {
 color:var(--cyan);
 font-size:10px;
 font-weight:700;
 letter-spacing:2px;
}
.panel {
 background:var(--surface);
 border:1px solid var(--line);
 border-radius:12px;
 padding:16px;
 margin-bottom:12px;
}
.panel-head {
 font-family:'Space Grotesk';
 font-size:13px;
 font-weight:700;
 letter-spacing:1px;
 margin-bottom:12px;
}
.big-number {
 font-family:'Space Grotesk';
 font-size:32px;
 font-weight:700;
}
.muted {color:var(--muted);font-size:11px;}
.data-line {
 display:flex;
 justify-content:space-between;
 padding:9px 0;
 border-bottom:1px solid #202d3d;
 font-size:12px;
}
.data-line:last-child {border-bottom:0;}
.event {
 border-left:2px solid var(--cyan);
 padding:8px 12px;
 margin:9px 0;
 background:#111c29;
 border-radius:0 7px 7px 0;
}
.event.warning {border-color:var(--orange);}
.event.danger {border-color:var(--red);}
.event strong {font-size:12px;}
.event p {
 color:#9cacc0;
 font-size:11px;
 margin:4px 0 0;
}
div[data-testid="stMetric"] {
 background:var(--surface);
 border:1px solid var(--line);
 padding:13px;
 border-radius:10px;
}
div[data-testid="stMetricLabel"] {color:var(--muted);}
div[data-testid="stMetricValue"] {
 font-family:'Space Grotesk';
 color:var(--white);
}
.stTextInput input {
 background:#111b28!important;
 border:1px solid #304259!important;
 color:white!important;
 border-radius:8px!important;
}
.stButton button {
 background:#142c3a;
 border:1px solid #28566a;
 color:#dffaff;
 border-radius:7px;
 font-size:12px;
 font-weight:700;
}
.stButton button:hover {
 background:#1c4050;
 border-color:var(--cyan);
}
div[data-baseweb="select"] > div {
 background:#111b28;
 border-color:#304259;
}
hr {border-color:var(--line);}
</style>
""", unsafe_allow_html=True)


# ---------------- API LAYER ----------------

@st.cache_data(ttl=900)
def geocode(query):
    r = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name":query,"count":10,"language":"en","format":"json"},
        timeout=15
    )
    r.raise_for_status()
    return r.json().get("results",[])


@st.cache_data(ttl=600)
def weather_data(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude":lat,
            "longitude":lon,
            "current":(
                "temperature_2m,relative_humidity_2m,"
                "apparent_temperature,precipitation,rain,"
                "weather_code,pressure_msl,wind_speed_10m,"
                "wind_gusts_10m,wind_direction_10m"
            ),
            "hourly":(
                "temperature_2m,precipitation,"
                "precipitation_probability,wind_speed_10m,"
                "wind_gusts_10m"
            ),
            "daily":(
                "temperature_2m_max,temperature_2m_min,"
                "precipitation_sum,wind_speed_10m_max"
            ),
            "forecast_days":3,
            "timezone":"auto"
        },
        timeout=20
    )
    r.raise_for_status()
    return r.json()


@st.cache_data(ttl=300)
def earthquake_data():
    r = requests.get(
        "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson",
        timeout=20
    )
    r.raise_for_status()
    return r.json()


def make_earthquake_df(raw):
    rows = []
    for f in raw.get("features",[]):
        p = f.get("properties",{}) or {}
        g = f.get("geometry",{}) or {}
        c = g.get("coordinates",[])
        if len(c) >= 2:
            rows.append({
                "Location":p.get("place","Unknown"),
                "Magnitude":p.get("mag"),
                "Longitude":c[0],
                "Latitude":c[1],
                "Depth":c[2] if len(c)>2 else None,
                "Time":p.get("time")
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Time"] = pd.to_datetime(df["Time"],unit="ms",utc=True)
    return df


# ---------------- SCREENING ENGINE ----------------

def assess(w):
    c = w.get("current",{})
    h = w.get("hourly",{})

    temp = float(c.get("temperature_2m") or 0)
    humidity = float(c.get("relative_humidity_2m") or 0)
    wind = float(c.get("wind_speed_10m") or 0)
    gust = float(c.get("wind_gusts_10m") or 0)
    rain = float(c.get("precipitation") or 0)
    pressure = float(c.get("pressure_msl") or 0)
    code = int(c.get("weather_code") or 0)

    next_rain = sum(float(x or 0) for x in h.get("precipitation",[])[:6])
    output = []

    def add(name, title, level, evidence, action):
        output.append({
            "name":name,
            "title":title,
            "level":level,
            "evidence":evidence,
            "action":action
        })

    # Rain and flood screening
    ev = []
    if next_rain >= 40:
        ev.append(f"Next six hourly rainfall values total {next_rain:.1f} mm.")
    if rain >= 15:
        ev.append(f"Current precipitation reading: {rain:.1f} mm.")
    if code in [65,82,95,96,99]:
        ev.append("Current weather code indicates heavy precipitation or thunderstorm conditions.")
    add(
        "FLOOD / RAIN",
        "Heavy rainfall screening",
        "Advisory" if ev else "No strong signal",
        ev or ["No configured rainfall threshold was crossed."],
        "Check official flood bulletins and avoid flooded routes."
    )

    # Severe wind
    ev = []
    if wind >= 50:
        ev.append(f"Wind speed: {wind:.1f} km/h.")
    if gust >= 70:
        ev.append(f"Wind gusts: {gust:.1f} km/h.")
    if pressure and pressure <= 990:
        ev.append(f"Mean sea-level pressure: {pressure:.1f} hPa.")
    add(
        "WIND / STORM",
        "Severe wind screening",
        "Advisory" if ev else "No strong signal",
        ev or ["Wind indicators are below configured thresholds."],
        "Check official meteorological bulletins and secure loose outdoor objects."
    )

    # Fire weather
    ev = []
    if temp >= 35:
        ev.append(f"High temperature: {temp:.1f} °C.")
    if humidity <= 30:
        ev.append(f"Low humidity: {humidity:.0f}%.")
    if wind >= 25:
        ev.append(f"Wind speed: {wind:.1f} km/h.")
    add(
        "FIRE WEATHER",
        "Elevated fire-weather screening",
        "Advisory" if len(ev)>=2 else "No strong signal",
        ev if len(ev)>=2 else ["Combined heat, humidity and wind thresholds not met."],
        "Avoid open burning. This module does not detect active fires."
    )

    # Landslide rainfall indicator
    ev = []
    if next_rain >= 50:
        ev.append(f"High rainfall forecast: {next_rain:.1f} mm across six hourly periods.")
    if code in [65,82,95,96,99]:
        ev.append("Heavy precipitation or thunderstorm conditions reported.")
    add(
        "LANDSLIDE",
        "Rainfall-related slope screening",
        "Advisory" if ev else "No strong signal",
        ev or ["Available rainfall indicators remain below configured thresholds."],
        "Follow local slope-risk advisories. Terrain and soil data are not included."
    )
    return output


# ---------------- SESSION STATE ----------------

if "location" not in st.session_state:
    st.session_state.location = {
        "name":"Pune",
        "country":"India",
        "lat":18.5204,
        "lon":73.8567
    }

if "page" not in st.session_state:
    st.session_state.page = "GLOBAL OVERVIEW"


# ---------------- TOP BAR ----------------

st.markdown("""
<div class="topbar">
 <div>
  <div class="brand">◈ <span>SENTINEL</span></div>
  <div class="brand-sub">GLOBAL DISASTER INTELLIGENCE NETWORK</div>
 </div>
 <div class="live">● SYSTEM ONLINE · PUBLIC DATA MODE</div>
</div>
""", unsafe_allow_html=True)


# ---------------- NAVIGATION ----------------

nav = st.columns(5)
pages = [
    "GLOBAL OVERVIEW",
    "HAZARD INTELLIGENCE",
    "EARTHQUAKE WATCH",
    "LOCATION EXPLORER",
    "DATA & SOURCES"
]
for col, name in zip(nav,pages):
    with col:
        if st.button(name, use_container_width=True):
            st.session_state.page = name

page = st.session_state.page


# ---------------- LOCATION SEARCH ----------------

if page == "LOCATION EXPLORER":
    st.markdown('<div class="eyebrow">GEOSPATIAL SEARCH</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Location Explorer</div>',unsafe_allow_html=True)
    st.markdown('<div class="subhead">Find a city or town anywhere in the world.</div>',unsafe_allow_html=True)

    query = st.text_input("Search location",placeholder="Example: Ratnagiri, Maharashtra")
    if st.button("SEARCH LOCATIONS"):
        try:
            results = geocode(query.strip()) if query.strip() else []
            st.session_state.place_results = results
        except requests.RequestException:
            st.error("Location service is temporarily unavailable.")

    results = st.session_state.get("place_results",[])
    if results:
        labels = [
            f"{x['name']} · {x.get('admin1','')} · {x.get('country','')}"
            for x in results
        ]
        choice = st.selectbox("Matching locations",labels)
        chosen = results[labels.index(choice)]
        if st.button("SET AS MONITORING LOCATION"):
            st.session_state.location = {
                "name":chosen["name"],
                "country":chosen.get("country",""),
                "lat":chosen["latitude"],
                "lon":chosen["longitude"]
            }
            st.success("Monitoring location changed.")
            st.rerun()

    st.info("Location selection updates the monitoring dashboard and map.")


# ---------------- LOAD DATA ----------------

loc = st.session_state.location

try:
    w = weather_data(loc["lat"],loc["lon"])
    weather_error = None
except requests.RequestException as e:
    w = None
    weather_error = str(e)

try:
    eq = make_earthquake_df(earthquake_data())
    eq_error = None
except (requests.RequestException,ValueError,KeyError) as e:
    eq = pd.DataFrame()
    eq_error = str(e)


# ---------------- GLOBAL OVERVIEW ----------------

if page == "GLOBAL OVERVIEW":
    st.markdown('<div class="eyebrow">01 / SITUATION AWARENESS</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Global Overview</div>',unsafe_allow_html=True)
    st.markdown(
        f'<div class="subhead">Monitoring focus: {loc["name"]}, {loc["country"]} · '
        f'Live public environmental feeds</div>',
        unsafe_allow_html=True
    )

    # Main map and intelligence panel
    map_col, info_col = st.columns([2.15,1],gap="medium")

    with map_col:
        st.markdown('<div class="panel-head">GLOBAL INCIDENT GEOGRAPHY</div>',unsafe_allow_html=True)

        if not eq.empty:
            mapdf = eq.dropna(subset=["Latitude","Longitude"]).copy()
            mapdf["radius"] = mapdf["Magnitude"].fillna(1).clip(1,8)*1500
            mapdf["color"] = [[255,130,80,180] for _ in range(len(mapdf))]
        else:
            mapdf = pd.DataFrame(columns=["Latitude","Longitude","radius","color"])

        layers = []
        if not mapdf.empty:
            layers.append(pdk.Layer(
                "ScatterplotLayer",
                data=mapdf,
                get_position="[Longitude, Latitude]",
                get_radius="radius",
                get_fill_color="color",
                pickable=True,
                stroked=True,
                get_line_color=[255,190,120,180],
                line_width_min_pixels=1
            ))

        focus = pd.DataFrame([{
            "lat":loc["lat"],
            "lon":loc["lon"],
            "name":loc["name"]
        }])
        layers.append(pdk.Layer(
            "ScatterplotLayer",
            data=focus,
            get_position="[lon,lat]",
            get_radius=10000,
            get_fill_color=[60,220,235,230],
            pickable=True
        ))

        deck = pdk.Deck(
            layers=layers,
            initial_view_state=pdk.ViewState(
                latitude=loc["lat"],
                longitude=loc["lon"],
                zoom=2.3,
                pitch=0
            ),
            map_style="https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
            tooltip={"text":"{name} {Magnitude}"}
        )
        st.pydeck_chart(deck,use_container_width=True,height=480)

    with info_col:
        st.markdown('<div class="panel-head">LOCATION INTELLIGENCE</div>',unsafe_allow_html=True)
        if w:
            c = w["current"]
            st.markdown(f"""
            <div class="panel">
              <div class="eyebrow">CURRENT TEMPERATURE</div>
              <div class="big-number">{c.get('temperature_2m','—')}°</div>
              <div class="muted">Feels like {c.get('apparent_temperature','—')}°C</div>
            </div>
            """,unsafe_allow_html=True)

            for label,key,unit in [
                ("HUMIDITY","relative_humidity_2m","%"),
                ("WIND SPEED","wind_speed_10m"," km/h"),
                ("WIND GUSTS","wind_gusts_10m"," km/h"),
                ("PRESSURE","pressure_msl"," hPa"),
                ("PRECIPITATION","precipitation"," mm")
            ]:
                st.markdown(
                    f'<div class="data-line"><span>{label}</span>'
                    f'<b>{c.get(key,"—")}{unit}</b></div>',
                    unsafe_allow_html=True
                )
        else:
            st.error("Weather data unavailable.")
            st.caption(weather_error)

        st.markdown("<br>",unsafe_allow_html=True)
        st.markdown('<div class="panel-head">EARTHQUAKE ACTIVITY</div>',unsafe_allow_html=True)
        if not eq.empty:
            st.markdown(f'<div class="big-number">{len(eq)}</div>',unsafe_allow_html=True)
            st.markdown('<div class="muted">Events in the latest 24-hour USGS feed</div>',unsafe_allow_html=True)
        else:
            st.warning("Earthquake feed unavailable.")

    # Forecast timeline
    st.markdown("---")
    st.markdown('<div class="eyebrow">02 / ENVIRONMENTAL OUTLOOK</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Forecast Timeline</div>',unsafe_allow_html=True)

    if w:
        h = w.get("hourly",{})
        df = pd.DataFrame({
            "Time":pd.to_datetime(h.get("time",[])),
            "Temperature":h.get("temperature_2m",[]),
            "Rainfall":h.get("precipitation",[])
        }).head(24)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df["Time"],y=df["Temperature"],
            mode="lines",name="Temperature",
            line=dict(color="#49d9e8",width=3)
        ))
        fig.add_trace(go.Bar(
            x=df["Time"],y=df["Rainfall"],
            name="Rainfall",
            marker_color="rgba(255,173,85,.55)"
        ))
        fig.update_layout(
            height=300,
            paper_bgcolor="#101824",
            plot_bgcolor="#101824",
            font_color="#aebed0",
            margin=dict(l=20,r=20,t=25,b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(gridcolor="#263448"),
            legend=dict(orientation="h",y=1.12)
        )
        st.plotly_chart(fig,use_container_width=True)


# ---------------- HAZARD INTELLIGENCE ----------------

elif page == "HAZARD INTELLIGENCE":
    st.markdown('<div class="eyebrow">03 / ANALYTICS ENGINE</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Hazard Intelligence</div>',unsafe_allow_html=True)
    st.markdown(
        '<div class="subhead">Evidence-led screening of environmental conditions.</div>',
        unsafe_allow_html=True
    )

    if not w:
        st.error("Weather feed unavailable.")
    else:
        results = assess(w)
        for item in results:
            st.markdown(f"""
            <div class="panel">
              <div class="eyebrow">{item['name']}</div>
              <h3>{item['title']}</h3>
              <b>{item['level']}</b>
              <hr>
              <div class="muted">DETECTED EVIDENCE</div>
              <ul>
                {''.join(f'<li>{x}</li>' for x in item['evidence'])}
              </ul>
              <div class="muted">RECOMMENDED AWARENESS</div>
              <p>{item['action']}</p>
              <div class="muted">Classification: AI weather screening · Not officially verified</div>
            </div>
            """,unsafe_allow_html=True)


# ---------------- EARTHQUAKE WATCH ----------------

elif page == "EARTHQUAKE WATCH":
    st.markdown('<div class="eyebrow">04 / SEISMIC INTELLIGENCE</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Earthquake Watch</div>',unsafe_allow_html=True)
    st.markdown('<div class="subhead">USGS global event feed · Latest 24 hours</div>',unsafe_allow_html=True)

    if eq_error or eq.empty:
        st.error("Earthquake feed unavailable.")
    else:
        a,b,c = st.columns(3)
        a.metric("Reported events",len(eq))
        b.metric("Magnitude 4+",int((eq["Magnitude"]>=4).sum()))
        bval = eq["Magnitude"].max()
        c.metric("Largest magnitude",f"{bval:.1f}" if pd.notna(bval) else "N/A")

        st.dataframe(
            eq.sort_values("Time",ascending=False),
            use_container_width=True,
            hide_index=True
        )


# ---------------- DATA & SOURCES ----------------

elif page == "DATA & SOURCES":
    st.markdown('<div class="eyebrow">05 / TRANSPARENCY</div>',unsafe_allow_html=True)
    st.markdown('<div class="page-head">Data & Model Transparency</div>',unsafe_allow_html=True)

    st.markdown("""
    <div class="panel">
    <h3>Open-Meteo</h3>
    Public weather and forecast data for selected coordinates.
    </div>
    <div class="panel">
    <h3>USGS Earthquake Hazards Program</h3>
    Public global earthquake event feed.
    </div>
    <div class="panel">
    <h3>Screening limitations</h3>
    Flood screening is not a river-level prediction.
    Landslide screening has no local slope or soil model.
    Fire-weather screening does not detect active fire.
    Cyclone confirmation needs official meteorological bulletins.
    Earthquake monitoring reports detected events; it does not predict earthquakes.
    </div>
    <div class="panel">
    <h3>Important</h3>
    SENTINEL is an academic situational-awareness prototype.
    AI screening is not an official emergency warning.
    Follow the relevant government disaster-management authority.
    </div>
    """,unsafe_allow_html=True)


# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#708198;font-size:10px;letter-spacing:2px;">
SENTINEL · GLOBAL DISASTER INTELLIGENCE · ACADEMIC PROTOTYPE
</div>
""",unsafe_allow_html=True)
