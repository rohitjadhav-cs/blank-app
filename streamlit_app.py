"""
GLOBAL DISASTER INTELLIGENCE | Educational multi-hazard monitoring prototype
Data sources: Open-Meteo, Open-Meteo Flood API, USGS, NASA EONET.
Not an official warning service. Risk scores are heuristic indicators, not forecasts.
"""
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import folium
from streamlit_folium import st_folium
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

# ----------------------------- CONFIG ---------------------------------------
st.set_page_config(
    page_title="Global Disaster Intelligence",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --ink:#17243A; --muted:#68778D; --line:#E5EAF1; --blue:#2457C5; --teal:#0E8A83; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background:#F4F7FB; color:var(--ink); }
.block-container { padding-top:1.5rem; padding-bottom:2.5rem; max-width:1500px; }
h1,h2,h3 { font-family:'Manrope',sans-serif !important; color:#14243B !important; letter-spacing:-.025em; }
p, label, span, div { }
[data-testid="stSidebar"] { background:#FFFFFF; border-right:1px solid #E5EAF1; }
[data-testid="stMetric"] { background:#FFFFFF; border:1px solid #E5EAF1; padding:16px 18px; border-radius:14px; box-shadow:0 2px 10px rgba(22,42,75,.035); }
[data-testid="stMetricLabel"] { color:#68778D !important; font-weight:600; }
[data-testid="stMetricValue"] { color:#17243A !important; }
.gdi-hero { background:linear-gradient(110deg,#132B4A 0%,#1B4771 58%,#167C83 100%); padding:28px 30px; border-radius:20px; color:white; margin-bottom:18px; box-shadow:0 12px 32px rgba(22,53,91,.14); }
.gdi-hero h1 { color:white !important; margin:0 0 5px 0; font-size:2rem; }
.gdi-hero p { color:#D9E7F5; margin:0; }
.eyebrow { text-transform:uppercase; letter-spacing:.13em; font-size:.72rem; font-weight:700; color:#B8D4EA; }
.section-kicker { color:#61718A; font-size:.78rem; text-transform:uppercase; letter-spacing:.12em; font-weight:700; margin:1.1rem 0 .5rem; }
.panel { background:#FFFFFF; border:1px solid #E5EAF1; border-radius:16px; padding:18px; }
.small-muted { color:#6D7C90; font-size:.86rem; }
.pill { display:inline-block; border-radius:99px; padding:4px 10px; font-size:.76rem; font-weight:700; background:#EAF1FC; color:#2457C5; }
div[data-testid="stDataFrame"] { border:1px solid #E5EAF1; border-radius:12px; overflow:hidden; }
.stButton>button { border-radius:10px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ----------------------------- HELPERS --------------------------------------
BASE = "https://api.open-meteo.com/v1/forecast"
GEO = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
FLOOD = "https://flood-api.open-meteo.com/v1/flood"
USGS = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson"
EONET = "https://eonet.gsfc.nasa.gov/api/v3/events"

def api_get(url, params=None, timeout=22):
    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent":"GlobalDisasterIntelligence/1.0 educational"})
    r.raise_for_status()
    return r.json()

def safe_float(v):
    try:
        return float(v) if v is not None and np.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None

@st.cache_data(ttl=900, show_spinner=False)
def geocode(place):
    data = api_get(GEO, {"name":place, "count":8, "language":"en", "format":"json"})
    return data.get("results", [])

@st.cache_data(ttl=600, show_spinner=False)
def get_weather(lat, lon):
    params = {
        "latitude":lat, "longitude":lon, "timezone":"auto",
        "current":"temperature_2m,relative_humidity_2m,precipitation,rain,wind_speed_10m,wind_gusts_10m,pressure_msl,weather_code",
        "hourly":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,pressure_msl",
        "daily":"temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max,wind_gusts_10m_max",
        "forecast_days":7
    }
    return api_get(BASE, params)

@st.cache_data(ttl=1800, show_spinner=False)
def get_history(lat, lon):
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    start = end - timedelta(days=30)
    params = {
        "latitude":lat, "longitude":lon, "start_date":str(start), "end_date":str(end),
        "timezone":"UTC",
        "hourly":"temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,pressure_msl"
    }
    return api_get(ARCHIVE, params, timeout=30)

@st.cache_data(ttl=1800, show_spinner=False)
def get_river(lat, lon):
    end = datetime.now(timezone.utc).date()
    start = end - timedelta(days=7)
    params = {"latitude":lat, "longitude":lon, "daily":"river_discharge", "forecast_days":7,
              "past_days":7}
    return api_get(FLOOD, params, timeout=25)

@st.cache_data(ttl=900, show_spinner=False)
def get_earthquakes():
    return api_get(USGS, timeout=25).get("features", [])

@st.cache_data(ttl=1800, show_spinner=False)
def get_events():
    return api_get(EONET, {"status":"open", "limit":200}, timeout=25).get("events", [])

def nearest_features(features, lat, lon, radius=1800):
    rows=[]
    for f in features:
        try:
            coords=f["geometry"]["coordinates"]
            elon, elat = coords[0], coords[1]
            # Haversine distance in km
            p1,p2=math.radians(lat),math.radians(elat)
            dp=math.radians(elat-lat); dl=math.radians(elon-lon)
            a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
            dist=6371*2*math.atan2(math.sqrt(a), math.sqrt(1-a))
            if dist <= radius:
                prop=f.get("properties",{})
                rows.append({"Place":prop.get("place","Unknown"),"Magnitude":prop.get("mag"),
                             "Distance (km)":round(dist),"Time":datetime.fromtimestamp(prop.get("time",0)/1000,timezone.utc).strftime("%d %b %H:%M UTC"),
                             "URL":prop.get("url","")})
        except Exception:
            continue
    return pd.DataFrame(rows).sort_values("Distance (km)") if rows else pd.DataFrame(columns=["Place","Magnitude","Distance (km)","Time","URL"])

def train_anomaly(history, current):
    h=history.get("hourly",{})
    cols=["temperature_2m","relative_humidity_2m","precipitation","wind_speed_10m","pressure_msl"]
    frame=pd.DataFrame({c:h.get(c,[]) for c in cols}).replace([np.inf,-np.inf],np.nan).dropna()
    if len(frame)<72:
        return {"available":False,"reason":"Not enough historical hourly observations to build a stable baseline."}
    latest=pd.DataFrame([{c:current.get(c) for c in cols}])
    if latest.isna().any(axis=None):
        return {"available":False,"reason":"Some current weather variables are unavailable."}
    scaler=StandardScaler()
    x=scaler.fit_transform(frame[cols])
    model=IsolationForest(n_estimators=160, contamination=0.04, random_state=42)
    model.fit(x)
    x_now=scaler.transform(latest[cols])
    pred=int(model.predict(x_now)[0])
    raw=float(model.decision_function(x_now)[0])
    # This is a model-relative indicator, not a probability.
    return {"available":True,"is_anomaly":pred==-1,"score":round(raw,3),
            "samples":len(frame),"baseline":frame[cols].median().to_dict(),
            "current":latest.iloc[0].to_dict()}

def hazard_assessment(cur, daily):
    temp=safe_float(cur.get("temperature_2m"))
    hum=safe_float(cur.get("relative_humidity_2m"))
    rain=safe_float(cur.get("precipitation"))
    wind=safe_float(cur.get("wind_speed_10m"))
    gust=safe_float(cur.get("wind_gusts_10m"))
    pressure=safe_float(cur.get("pressure_msl"))
    d=daily or {}
    rain_day=safe_float((d.get("precipitation_sum") or [None])[0]) or 0
    wind_day=safe_float((d.get("wind_speed_10m_max") or [None])[0]) or wind or 0
    items=[]

    def add(name, score, evidence, limitation):
        score=int(max(0,min(100,score)))
        level="Elevated" if score>=65 else ("Watch" if score>=35 else "Low")
        items.append({"Hazard":name,"Indicator":score,"Status":level,
                      "Evidence":evidence,"Interpretation":limitation})

    # Transparent heuristic indicators. They are not official warning thresholds.
    flood= min(100, (rain_day/100)*55 + ((rain or 0)/30)*15)
    add("Heavy rainfall / flood context", flood,
        f"Current precipitation: {rain if rain is not None else 'n/a'} mm; daily forecast total: {rain_day:.1f} mm.",
        "No local river gauge, drainage, terrain or flood-inundation confirmation.")
    cyclone=min(100,max(0,((wind_day-35)/75)*70 + ((1000-(pressure or 1013))/50)*30))
    add("Strong wind / cyclone context",cyclone,
        f"Forecast maximum wind: {wind_day:.1f} km/h; pressure: {pressure if pressure is not None else 'n/a'} hPa.",
        "Wind and pressure alone cannot confirm a tropical cyclone; basin-specific official advisories are required.")
    wildfire=min(100,max(0,((temp or 20)-28)*2.0 + (35-(hum or 60))*1.1 + ((wind or 0)-15)*.6))
    add("Fire-weather context",wildfire,
        f"Temperature: {temp if temp is not None else 'n/a'} °C; humidity: {hum if hum is not None else 'n/a'}%; wind: {wind if wind is not None else 'n/a'} km/h.",
        "Weather suitability is not evidence of an active fire; satellite/fire agency confirmation is needed.")
    landslide=min(100,(rain_day/160)*65 + max(0,(hum or 0)-75)*.5)
    add("Heavy rain / landslide context",landslide,
        f"Forecast daily rainfall: {rain_day:.1f} mm; relative humidity: {hum if hum is not None else 'n/a'}%.",
        "No slope, soil saturation, geology or local landslide sensor data is available.")
    extreme=min(100,max(0,((temp or 20)-32)*3 + ((wind or 0)-45)*.7 + ((gust or 0)-60)*.35))
    add("Extreme weather context",extreme,
        f"Temperature: {temp if temp is not None else 'n/a'} °C; wind: {wind if wind is not None else 'n/a'} km/h; gust: {gust if gust is not None else 'n/a'} km/h.",
        "This is a screening indicator, not a heat, storm or severe-weather warning.")
    return pd.DataFrame(items)

def eonet_near(events, lat, lon, radius=1200):
    out=[]
    for ev in events:
        for geom in ev.get("geometry",[])[:1]:
            coords=geom.get("coordinates",[])
            if len(coords)<2: continue
            elon,elat=coords[0],coords[1]
            p1,p2=math.radians(lat),math.radians(elat)
            dp=math.radians(elat-lat); dl=math.radians(elon-lon)
            a=math.sin(dp/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
            dist=6371*2*math.atan2(math.sqrt(a),math.sqrt(1-a))
            if dist<=radius:
                cats=", ".join(c.get("title","Event") for c in ev.get("categories",[]))
                out.append({"Event":ev.get("title","Unnamed event"),"Category":cats,
                            "Distance (km)":round(dist),"Updated":geom.get("date",""),
                            "Source":ev.get("sources",[{}])[0].get("url","")})
    return pd.DataFrame(out).sort_values("Distance (km)") if out else pd.DataFrame(columns=["Event","Category","Distance (km)","Updated","Source"])

# ----------------------------- SIDEBAR --------------------------------------
with st.sidebar:
    st.markdown("## 🌐 GDI")
    st.caption("GLOBAL DISASTER INTELLIGENCE")
    st.divider()
    place = st.text_input("Search any location", value=st.session_state.get("place","Pune"))
    st.caption("Search a city, region or country. Select the matching result below.")
    radius = st.select_slider("Nearby event radius", options=[250,500,1000,1500,2000,3000], value=1000, format_func=lambda x:f"{x:,} km")
    refresh = st.button("↻ Refresh live data", use_container_width=True)
    if refresh:
        st.cache_data.clear()
        st.rerun()
    st.divider()
    st.markdown("**Data services**")
    st.markdown("- Open-Meteo weather")
    st.markdown("- Open-Meteo Flood API")
    st.markdown("- USGS earthquake feed")
    st.markdown("- NASA EONET events")
    st.caption("Source availability varies by location and service.")

# ----------------------------- LOCATION -------------------------------------
st.markdown("""
<div class="gdi-hero">
 <div class="eyebrow">Global monitoring • Multi-hazard intelligence</div>
 <h1>Disaster Intelligence Command Center</h1>
 <p>Live environmental context, explainable anomaly screening and location-aware hazard monitoring.</p>
</div>
""", unsafe_allow_html=True)

try:
    matches=geocode(place.strip()) if place.strip() else []
except Exception as e:
    matches=[]
    st.error(f"Location search failed: {e}")

if not matches:
    st.info("Enter a location in the sidebar and choose a matching result. Example: Pune, Tokyo, Nairobi or São Paulo.")
    st.stop()

labels=[f"{m.get('name','Unknown')}, {m.get('admin1','')}, {m.get('country','')} ({m.get('latitude'):.2f}, {m.get('longitude'):.2f})" for m in matches]
chosen=st.selectbox("Confirm monitoring location",range(len(matches)),format_func=lambda i:labels[i])
loc=matches[chosen]
lat,lon=float(loc["latitude"]),float(loc["longitude"])
st.session_state["place"]=place

try:
    with st.spinner("Retrieving live environmental observations…"):
        weather=get_weather(lat,lon)
    cur=weather.get("current",{})
    daily=weather.get("daily",{})
    units=weather.get("current_units",{})
except Exception as e:
    st.error(f"Weather service is temporarily unavailable: {e}")
    st.stop()

now_label=cur.get("time","Time unavailable")
st.markdown(f"**{loc.get('name')}, {loc.get('country')}**  ·  {lat:.3f}, {lon:.3f}  ·  Local observation: {now_label}")
st.caption("Live data timestamp is supplied by the weather provider. Cached results may be up to 10 minutes old.")

# ----------------------------- KPI ROW --------------------------------------
def metric_value(key, unit):
    val=cur.get(key)
    return f"{val} {unit}" if val is not None else "Unavailable"

m=st.columns(5)
m[0].metric("Temperature",metric_value("temperature_2m","°C"))
m[1].metric("Humidity",metric_value("relative_humidity_2m","%"))
m[2].metric("Precipitation",metric_value("precipitation","mm"))
m[3].metric("Wind speed",metric_value("wind_speed_10m","km/h"))
m[4].metric("Pressure",metric_value("pressure_msl","hPa"))

# ----------------------------- DASHBOARD ------------------------------------
left,right=st.columns([1.65,1],gap="large")
with left:
    st.markdown("### Global location monitor")
    mp=folium.Map(location=[lat,lon],zoom_start=5,control_scale=True,tiles="CartoDB positron")
    folium.CircleMarker([lat,lon],radius=9,color="#2457C5",fill=True,fill_opacity=.9,
                        tooltip=f"Selected: {loc.get('name')}").add_to(mp)
    st_folium(mp,height=390,width=None,key="global_map")
with right:
    st.markdown("### Seven-day outlook")
    df_daily=pd.DataFrame({
        "Date":daily.get("time",[]),
        "High °C":daily.get("temperature_2m_max",[]),
        "Low °C":daily.get("temperature_2m_min",[]),
        "Rain mm":daily.get("precipitation_sum",[]),
        "Max wind km/h":daily.get("wind_speed_10m_max",[])
    })
    if not df_daily.empty:
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=df_daily["Date"],y=df_daily["High °C"],name="High °C",mode="lines+markers",line=dict(color="#2457C5",width=3)))
        fig.add_trace(go.Scatter(x=df_daily["Date"],y=df_daily["Low °C"],name="Low °C",mode="lines+markers",line=dict(color="#0E8A83",width=3)))
        fig.update_layout(height=250,margin=dict(l=5,r=5,t=15,b=5),paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",legend=dict(orientation="h",y=1.15),font=dict(color="#53647C"))
        st.plotly_chart(fig,use_container_width=True)
        st.dataframe(df_daily,use_container_width=True,hide_index=True)
    else:
        st.info("Forecast series unavailable for this location.")

st.markdown("---")
st.markdown("### Multi-hazard screening")
haz=hazard_assessment(cur,daily)
cols=st.columns(3)
for i,row in haz.iterrows():
    with cols[i%3]:
        color="#DCEFEA" if row["Status"]=="Low" else ("#FFF1D6" if row["Status"]=="Watch" else "#FCE5E5")
        st.markdown(f"""
        <div class="panel" style="margin-bottom:12px">
          <div style="font-size:.78rem;color:#68778D;font-weight:700">{row['Hazard']}</div>
          <div style="font-size:2rem;font-weight:800;color:#17243A;margin:5px 0">{row['Indicator']}<span style="font-size:.9rem;color:#68778D"> / 100</span></div>
          <span style="background:{color};padding:5px 10px;border-radius:20px;font-size:.78rem;font-weight:700">{row['Status']}</span>
          <p style="font-size:.85rem;color:#4F6077;margin:12px 0 4px">{row['Evidence']}</p>
          <p style="font-size:.76rem;color:#7B8798;margin:0">{row['Interpretation']}</p>
        </div>""",unsafe_allow_html=True)

st.caption("Indicator scores are transparent prototype heuristics based on the displayed weather variables. They are not probabilities, official alerts or predictions. Low does not mean zero risk.")

# ----------------------------- AI ANOMALY -----------------------------------
st.markdown("---")
st.markdown("### AI weather anomaly screening")
st.write("Isolation Forest compares current weather with the previous 30 days of hourly observations for this selected location. It identifies unusual combinations in that dataset; it does not predict disasters.")
try:
    with st.spinner("Building a local historical baseline…"):
        hist=get_history(lat,lon)
    ai=train_anomaly(hist,cur)
    if ai.get("available"):
        a,b,c=st.columns(3)
        a.metric("Historical observations",f"{ai['samples']:,}","30-day baseline")
        b.metric("Model status","Unusual pattern" if ai["is_anomaly"] else "Within baseline")
        c.metric("Decision score",str(ai["score"]),"Model-relative; not probability")
        st.progress(1.0 if ai["is_anomaly"] else 0.35)
        comparison=[]
        labels_map={"temperature_2m":"Temperature °C","relative_humidity_2m":"Humidity %","precipitation":"Precipitation mm","wind_speed_10m":"Wind km/h","pressure_msl":"Pressure hPa"}
        for k,label in labels_map.items():
            comparison.append({"Variable":label,"Current":round(float(ai["current"][k]),2),"30-day median":round(float(ai["baseline"][k]),2)})
        st.dataframe(pd.DataFrame(comparison),use_container_width=True,hide_index=True)
        st.info("Interpretation: an anomaly is a statistical outlier relative to this location's recent archive. Check the variable comparison and independent official sources before drawing conclusions.")
    else:
        st.warning(f"AI screening unavailable: {ai.get('reason')}")
except Exception as e:
    st.warning(f"Historical archive / AI screening is temporarily unavailable: {e}")

# ----------------------------- HAZARD FEEDS ---------------------------------
st.markdown("---")
st.markdown("### Observed natural events")
tab1,tab2,tab3=st.tabs(["Earthquakes","NASA natural events","River discharge"])

with tab1:
    try:
        quakes=get_earthquakes()
        qdf=nearest_features(quakes,lat,lon,radius)
        if not qdf.empty:
            st.metric(f"Earthquakes within {radius:,} km",len(qdf))
            st.dataframe(qdf,use_container_width=True,hide_index=True,
                         column_config={"URL":st.column_config.LinkColumn("USGS event details")})
        else:
            st.success(f"No earthquake records found within {radius:,} km in the current USGS monthly feed.")
        st.caption("USGS global feed, past month. This is an observed-event feed, not an earthquake prediction.")
    except Exception as e:
        st.warning(f"USGS feed unavailable: {e}")

with tab2:
    try:
        events=get_events()
        edf=eonet_near(events,lat,lon,radius)
        if not edf.empty:
            st.dataframe(edf,use_container_width=True,hide_index=True,
                         column_config={"Source":st.column_config.LinkColumn("NASA event source")})
        else:
            st.info(f"No open NASA EONET events matched the selected radius of {radius:,} km.")
        st.caption("NASA EONET open-event catalogue. Event coverage and geometry vary by category.")
    except Exception as e:
        st.warning(f"NASA EONET feed unavailable: {e}")

with tab3:
    try:
        river=get_river(lat,lon)
        rdata=river.get("daily",{})
        rdates=rdata.get("time",[])
        rvals=rdata.get("river_discharge",[])
        rdf=pd.DataFrame({"Date":rdates,"River discharge":rvals})
        if not rdf.empty and rdf["River discharge"].notna().any():
            st.line_chart(rdf.set_index("Date"),height=260)
            st.dataframe(rdf,use_container_width=True,hide_index=True)
            st.caption("GloFAS discharge estimate/forecast near the selected coordinate. It may be unavailable or not representative of a nearby river gauge.")
        else:
            st.info("River discharge is not available for this coordinate from the Flood API.")
    except Exception as e:
        st.warning(f"Flood API unavailable for this coordinate: {e}")

# ----------------------------- DATA QUALITY ---------------------------------
st.markdown("---")
st.markdown("### Data quality & operational notes")
quality=[
    {"Source":"Open-Meteo Forecast","Purpose":"Current conditions and 7-day forecast","Status":"Loaded" if cur else "Unavailable","Refresh":"10 min cache"},
    {"Source":"Open-Meteo Archive","Purpose":"30-day hourly baseline for anomaly screening","Status":"Loaded" if 'hist' in locals() else "Not loaded","Refresh":"30 min cache"},
    {"Source":"Open-Meteo Flood API","Purpose":"River discharge where model data exists","Status":"Loaded" if 'river' in locals() else "Not loaded","Refresh":"30 min cache"},
    {"Source":"USGS","Purpose":"Global earthquake events, past month","Status":"Loaded" if 'quakes' in locals() else "Not loaded","Refresh":"15 min cache"},
    {"Source":"NASA EONET","Purpose":"Open natural-event catalogue","Status":"Loaded" if 'events' in locals() else "Not loaded","Refresh":"30 min cache"},
]
st.dataframe(pd.DataFrame(quality),use_container_width=True,hide_index=True)
st.markdown("""
<div class="panel">
<b>Important use limitation</b><br>
This is an educational decision-support prototype, not an official emergency warning system.
It does not have universal access to ground sensors, local river gauges, emergency-service dispatch,
or authoritative evacuation routes. For real emergencies, follow the relevant national and local
authorities. Do not use these prototype scores to decide whether to evacuate or enter a hazardous area.
</div>
""",unsafe_allow_html=True)
st.caption("Global Disaster Intelligence • Academic prototype • Data providers retain ownership of their services and data.")
