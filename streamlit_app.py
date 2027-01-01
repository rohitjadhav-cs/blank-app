import streamlit as st
import requests, pandas as pd, numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pydeck as pdk
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="SENTINEL | Global Risk Intelligence", page_icon="◈", layout="wide", initial_sidebar_state="expanded")

# SENTINEL design system
st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070d18;--panel:#0d192a;--panel2:#122238;--line:#223952;--muted:#8ca1b8;--white:#edf5ff;--cyan:#55d9e8;--orange:#ffad5a;--red:#ff647c;--green:#65d6a4}
html,body,[class*="css"]{font-family:Manrope,sans-serif}.stApp{background:radial-gradient(ellipse at 60% -15%,#18334e 0%,transparent 48%),var(--bg);color:var(--white)}
.block-container{max-width:1900px;padding:1.2rem 2rem 3rem}.stApp header{background:transparent}section[data-testid="stSidebar"]{background:#091321;border-right:1px solid var(--line)}
.stButton>button{background:#13263c;color:#edf5ff;border:1px solid #2b4965;border-radius:9px;font-weight:700}.stButton>button:hover{border-color:var(--cyan);color:var(--cyan)}
[data-testid="stMetric"]{background:linear-gradient(145deg,#12243a,#0d1929);border:1px solid var(--line);padding:14px;border-radius:12px}
.stTextInput input,.stSelectbox div[data-baseweb="select"]{background:#0d1a2b;color:#fff;border-radius:9px}.stTabs [data-baseweb="tab-list"]{gap:7px;background:#0b1726;padding:6px;border:1px solid var(--line);border-radius:11px}.stTabs [aria-selected="true"]{background:#17334b;color:#5fe0ed!important}
.eyebrow{font:500 10px 'DM Mono';letter-spacing:2px;color:var(--cyan);text-transform:uppercase}.brand{font-size:28px;font-weight:800;letter-spacing:3px}.brand span{color:var(--cyan)}.muted{color:var(--muted)}
.panel{background:linear-gradient(145deg,#101f32,#0b1625);border:1px solid var(--line);border-radius:14px;padding:17px;margin-bottom:12px}.panelhead{font:500 10px 'DM Mono';letter-spacing:1.5px;color:#9bb0c7;text-transform:uppercase;margin-bottom:10px}.tag{display:inline-block;border:1px solid #2a4660;border-radius:20px;padding:4px 9px;font:10px 'DM Mono';color:#a9bdd1}.small{font-size:12px;color:var(--muted)}
</style>""", unsafe_allow_html=True)

GEO="https://geocoding-api.open-meteo.com/v1/search"
WX="https://api.open-meteo.com/v1/forecast"
USGS="https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson"
EONET="https://eonet.gsfc.nasa.gov/api/v3/events"
H={'User-Agent':'SENTINEL-Student-Disaster-Intelligence/2.0'}

@st.cache_data(ttl=1800,show_spinner=False)
def geocode(q):
    r=requests.get(GEO,params={'name':q,'count':10,'language':'en','format':'json'},headers=H,timeout=18);r.raise_for_status();return r.json().get('results',[])
@st.cache_data(ttl=600,show_spinner=False)
def get_weather(lat,lon):
    params={'latitude':lat,'longitude':lon,'current':'temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,weather_code,pressure_msl,wind_speed_10m,wind_gusts_10m','hourly':'temperature_2m,relative_humidity_2m,precipitation_probability,precipitation,wind_speed_10m,wind_gusts_10m,pressure_msl','daily':'temperature_2m_max,temperature_2m_min,precipitation_sum,precipitation_probability_max,wind_speed_10m_max','forecast_days':7,'timezone':'auto'}
    r=requests.get(WX,params=params,headers=H,timeout=22);r.raise_for_status();return r.json()
@st.cache_data(ttl=300,show_spinner=False)
def get_quakes():
    r=requests.get(USGS,headers=H,timeout=22);r.raise_for_status();return r.json()
@st.cache_data(ttl=900,show_spinner=False)
def get_eonet():
    r=requests.get(EONET,params={'status':'open','limit':200},headers=H,timeout=25);r.raise_for_status();return r.json()
@st.cache_data(ttl=21600,show_spinner=False)
def get_history(lat,lon):
    end=datetime.now(timezone.utc).date()-timedelta(days=2);start=end-timedelta(days=29)
    params={'latitude':lat,'longitude':lon,'start_date':str(start),'end_date':str(end),'hourly':'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_gusts_10m,pressure_msl','timezone':'UTC'}
    r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=params,headers=H,timeout=35);r.raise_for_status();return pd.DataFrame(r.json().get('hourly',{}))

def eonet_rows(payload):
    rows=[]
    for ev in payload.get('events',[]):
        geom=ev.get('geometry') or [];g=geom[-1] if geom else {};coords=g.get('coordinates') or []
        if len(coords)>=2 and isinstance(coords[0],(int,float)):
            cats=', '.join(c.get('title','Event') for c in ev.get('categories',[]))
            rows.append({'Event':ev.get('title','Unnamed event'),'Category':cats or 'Other','Date':g.get('date',''),'Longitude':coords[0],'Latitude':coords[1],'Source':'NASA EONET','URL':ev.get('link','')})
    return pd.DataFrame(rows)

def assess(c, hourly):
    def num(k,default=0):
        v=c.get(k,default);return default if v is None else float(v)
    t=num('temperature_2m');rh=num('relative_humidity_2m');rain=num('precipitation');wind=num('wind_speed_10m');gust=num('wind_gusts_10m');pressure=num('pressure_msl',1013)
    next24=hourly.head(24) if not hourly.empty else pd.DataFrame();rain24=float(next24.get('precipitation',pd.Series(dtype=float)).fillna(0).sum()) if not next24.empty else rain
    maxwind=float(next24.get('wind_gusts_10m',pd.Series(dtype=float)).fillna(0).max()) if not next24.empty else gust
    out=[]
    def add(h,level,score,signals,action,limitation):out.append({'Hazard':h,'Level':level,'Screening index':score,'Signals':signals,'Precaution':action,'Limitation':limitation})
    level='HIGH' if rain24>=100 or rain>=50 else 'MODERATE' if rain24>=40 or rain>=10 else 'LOW'
    add('Flood / intense rainfall',level,min(100,int(rain24)),f'Next-24h forecast precipitation {rain24:.1f} mm; current {rain:.1f} mm.','Avoid waterlogged roads and low-lying areas; follow local authority instructions.','Rainfall alone cannot determine river flooding; gauge and drainage data are not integrated.')
    level='HIGH' if wind>=75 or maxwind>=100 else 'MODERATE' if wind>=40 or maxwind>=60 else 'LOW'
    add('Severe wind / cyclone conditions',level,min(100,int(max(wind,maxwind))),f'Current wind {wind:.0f} km/h; forecast gust maximum {maxwind:.0f} km/h; pressure {pressure:.0f} hPa.','Secure loose outdoor objects and monitor official meteorological advisories.','This is not cyclone-track detection; official storm centre and track feeds are required.')
    level='HIGH' if t>=40 and rh<=25 and wind>=25 else 'MODERATE' if t>=35 and rh<=40 else 'LOW'
    add('Wildfire weather',level,min(100,int(max(0,t-20)*2+(100-rh)*.35+wind*.3)),f'Temperature {t:.1f}°C; humidity {rh:.0f}%; wind {wind:.0f} km/h.','Avoid ignition sources in dry vegetation; report smoke or fire to authorities.','Weather suitability is not confirmation of an active fire; satellite hotspot feed not included.')
    level='HIGH' if rain24>=150 else 'MODERATE' if rain24>=70 else 'LOW'
    add('Landslide rainfall screening',level,min(100,int(rain24*.55)),f'Forecast rainfall next 24h {rain24:.1f} mm.','In steep terrain, heed local slope warnings and avoid closed roads.','Slope, soil saturation and landslide inventory data are not available in this prototype.')
    add('Earthquake activity','INFO',0,'Regional seismic events are shown separately from weather screening.','Follow local emergency management guidance after felt shaking.','Earthquakes cannot be predicted by this application.')
    return out

def level_color(level):return {'HIGH':'#ff647c','MODERATE':'#ffad5a','LOW':'#65d6a4','INFO':'#55d9e8'}.get(level,'#9bb0c7')

# Default area and navigation
if 'place' not in st.session_state:st.session_state.place={'name':'Pune','admin1':'Maharashtra','country':'India','latitude':18.5204,'longitude':73.8567,'timezone':'Asia/Kolkata'}
place=st.session_state.place
with st.sidebar:
    st.markdown('<div class="brand">SENTINEL<span> ◈</span></div><div class="eyebrow">GLOBAL RISK INTELLIGENCE</div>',unsafe_allow_html=True)
    st.markdown('---');st.markdown('<div class="panelhead">COMMAND NAVIGATION</div>',unsafe_allow_html=True)
    page=st.radio('Sections',['Global Command','Multi-Hazard Intelligence','Earthquake Watch','Live Disaster Events','Location Intelligence','AI Intelligence Centre','Response Centre','Data & Methodology'],label_visibility='collapsed')
    st.markdown('---');st.markdown('<span class="tag">● OPEN DATA MODE</span>',unsafe_allow_html=True)
    st.caption('Feeds refresh automatically on cache expiry or manually.')
    if st.button('↻ Refresh all feeds',use_container_width=True):st.cache_data.clear();st.rerun()
    st.caption('Academic prototype · Not an official warning service')

# Header + location search
st.markdown(f"<div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:20px'><div><div class='eyebrow'>SITUATIONAL AWARENESS / MULTI-HAZARD OPERATIONS</div><div class='brand'>SENTINEL<span> ◈</span></div><div class='small'>Global monitoring · explainable screening · response information</div></div><div style='text-align:right'><span class='tag'>● SYSTEM READY</span><div class='small'>{datetime.now().strftime("%d %b %Y · %H:%M:%S")} LOCAL</div></div></div>",unsafe_allow_html=True)
a,b=st.columns([5,1.2]);
with a:search=st.text_input('Search location',placeholder='Search a city, town or region worldwide…',label_visibility='collapsed')
with b:
    if st.button('⌕  Find location',use_container_width=True) and search.strip():
        try:
            results=geocode(search.strip())
            if results:st.session_state.place=results[0];st.rerun()
            else:st.warning('No match found. Try another spelling or nearby town.')
        except Exception as ex:st.error(f'Geocoding unavailable: {ex}')
loc=', '.join(str(x) for x in [place.get('name'),place.get('admin1'),place.get('country')] if x)

# Fetch independent feeds with graceful degradation
weather_data={};cur={};hourly=pd.DataFrame();daily=pd.DataFrame();weather_error=None
try:
    weather_data=get_weather(place['latitude'],place['longitude']);cur=weather_data.get('current',{});hourly=pd.DataFrame(weather_data.get('hourly',{}));daily=pd.DataFrame(weather_data.get('daily',{}))
except Exception as ex:weather_error=str(ex)
quake_df=pd.DataFrame();quake_error=None
try:
    feats=get_quakes().get('features',[]);rows=[]
    for f in feats:
        prop=f.get('properties') or {};co=(f.get('geometry') or {}).get('coordinates') or [None,None,None]
        if len(co)>=2:rows.append({'Magnitude':prop.get('mag'),'Location':prop.get('place') or 'Unknown','Time UTC':datetime.fromtimestamp((prop.get('time') or 0)/1000,timezone.utc).strftime('%Y-%m-%d %H:%M'),'Latitude':co[1],'Longitude':co[0],'Depth km':co[2] if len(co)>2 else None,'URL':prop.get('url','')})
    quake_df=pd.DataFrame(rows)
except Exception as ex:quake_error=str(ex)
eonet_df=pd.DataFrame();eonet_error=None
try:eonet_df=eonet_rows(get_eonet())
except Exception as ex:eonet_error=str(ex)
risks=assess(cur,hourly) if cur else []

# Global command
if page=='Global Command':
    st.markdown(f'<div class="eyebrow">01 / GLOBAL COMMAND CENTRE</div><h2 style="margin:3px 0">Planetary situation overview</h2><div class="small">Selected intelligence area: {loc} · {place["latitude"]:.3f}, {place["longitude"]:.3f}</div>',unsafe_allow_html=True)
    high=sum(x['Level']=='HIGH' for x in risks);mod=sum(x['Level']=='MODERATE' for x in risks)
    k=st.columns(5);k[0].metric('Tracked seismic events',len(quake_df));k[1].metric('NASA open events',len(eonet_df));k[2].metric('High local screens',high);k[3].metric('Moderate local screens',mod);k[4].metric('Weather feed','ONLINE' if cur else 'OFFLINE')
    st.markdown('<div class="eyebrow">GLOBAL EVENT GEOGRAPHY / SEISMIC + NASA EONET</div>',unsafe_allow_html=True)
    points=[]
    if not quake_df.empty:
        q=quake_df.dropna(subset=['Latitude','Longitude']).copy();q['kind']='Earthquake';q['size']=np.maximum(35000,(q['Magnitude'].fillna(1)**2)*18000);q['colour']=[[255,100,124,190] if (v or 0)>=5 else [255,173,90,170] for v in q['Magnitude']]
        points.append(q.rename(columns={'Longitude':'lon','Latitude':'lat','Location':'label'}))
    if not eonet_df.empty:
        e=eonet_df.dropna(subset=['Latitude','Longitude']).copy();e['kind']=e['Category'];e['size']=45000;e['colour']=[[85,217,232,170]]*len(e);points.append(e.rename(columns={'Longitude':'lon','Latitude':'lat','Event':'label'}))
    if points:
        mp=pd.concat(points,ignore_index=True,sort=False).dropna(subset=['lon','lat']);layer=pdk.Layer('ScatterplotLayer',mp,get_position='[lon, lat]',get_radius='size',get_fill_color='colour',pickable=True,auto_highlight=True)
    else:mp=pd.DataFrame();layer=None
    layers=[] if layer is None else [layer]
    layers.append(pdk.Layer('ScatterplotLayer',pd.DataFrame([{'lon':place['longitude'],'lat':place['latitude']}]),get_position='[lon,lat]',get_radius=85000,get_fill_color=[85,217,232,255],pickable=True))
    deck=pdk.Deck(layers=layers,initial_view_state=pdk.ViewState(latitude=place['latitude'],longitude=place['longitude'],zoom=1.15,pitch=0),map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',tooltip={'text':'{label}\n{kind}\nMagnitude: {Magnitude}'})
    st.pydeck_chart(deck,use_container_width=True,height=510)
    x,y=st.columns([1.1,1])
    with x:
        st.markdown('<div class="panel"><div class="panelhead">LOCAL HAZARD SIGNALS</div>',unsafe_allow_html=True)
        if risks:
            for r in risks:
                st.markdown(f'<div style="display:flex;justify-content:space-between;padding:9px 0;border-bottom:1px solid #20334b"><span>{r["Hazard"]}</span><b style="color:{level_color(r["Level"])}">{r["Level"]}</b></div>',unsafe_allow_html=True)
        else:st.warning('Weather is unavailable for local screening.')
        st.markdown('</div>',unsafe_allow_html=True)
    with y:
        st.markdown('<div class="panel"><div class="panelhead">LATEST GLOBAL EVENTS</div>',unsafe_allow_html=True)
        if not quake_df.empty:
            for _,r in quake_df.sort_values('Magnitude',ascending=False).head(5).iterrows():st.markdown(f'**M {r["Magnitude"] if pd.notna(r["Magnitude"]) else "—"}** · {r["Location"]}<div class="small">USGS · {r["Time UTC"]} UTC</div>',unsafe_allow_html=True)
        else:st.caption('USGS feed unavailable or empty.')
        st.markdown('</div>',unsafe_allow_html=True)
    if not daily.empty:
        st.markdown('### Seven-day environmental outlook')
        fig=go.Figure();fig.add_trace(go.Bar(x=daily['time'],y=daily['precipitation_sum'],name='Rainfall (mm)',marker_color='#399fc1'));fig.add_trace(go.Scatter(x=daily['time'],y=daily['temperature_2m_max'],name='Max temperature °C',yaxis='y2',line=dict(color='#ffad5a',width=3)));fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=320,yaxis=dict(title='Rain mm'),yaxis2=dict(title='°C',overlaying='y',side='right'),legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)

elif page=='Multi-Hazard Intelligence':
    st.markdown('<div class="eyebrow">02 / MULTI-HAZARD INTELLIGENCE</div><h2>Hazard assessment matrix</h2>',unsafe_allow_html=True)
    st.caption(f'Current observations and short-term forecast for {loc}. Screening thresholds are illustrative and not official alert criteria.')
    if not cur:st.error('Weather source unavailable; no current screening can be calculated.')
    else:
        for r in risks:
            with st.container(border=True):
                l,rr=st.columns([4,1]);l.subheader(r['Hazard']);rr.markdown(f'<h3 style="text-align:right;color:{level_color(r["Level"])}">{r["Level"]}</h3>',unsafe_allow_html=True)
                st.progress(min(100,max(0,int(r['Screening index'])))/100,text=f'Indicative signal index: {r["Screening index"]}/100 · not a probability')
                st.write('**Observed signals:** '+r['Signals']);st.write('**Precaution:** '+r['Precaution']);st.caption('Data limitation: '+r['Limitation'])
        st.info('Cyclone intensity and track, flood depth, active fire perimeters and landslide susceptibility require dedicated authoritative datasets. This page does not claim to detect those phenomena directly.')

elif page=='Earthquake Watch':
    st.markdown('<div class="eyebrow">03 / SEISMIC INTELLIGENCE</div><h2>Global earthquake watch</h2>')
    if quake_df.empty:st.error(f'USGS feed unavailable: {quake_error or "No records"}')
    else:
        a,b,c,d=st.columns(4);a.metric('Events · past day',len(quake_df));b.metric('Largest magnitude',f'{quake_df.Magnitude.max():.1f}');c.metric('Magnitude 4+',int((quake_df.Magnitude>=4).sum()));d.metric('Magnitude 5+',int((quake_df.Magnitude>=5).sum()))
        minmag=st.slider('Minimum magnitude',0.0,8.0,2.5,.5);view=quake_df[quake_df.Magnitude.fillna(0)>=minmag].sort_values('Magnitude',ascending=False)
        st.dataframe(view[['Magnitude','Location','Time UTC','Latitude','Longitude','Depth km']],use_container_width=True,hide_index=True)
        if not view.empty:
            fig=px.scatter_geo(view,lat='Latitude',lon='Longitude',size='Magnitude',color='Magnitude',hover_name='Location',projection='natural earth',color_continuous_scale='Turbo');fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',height=480);st.plotly_chart(fig,use_container_width=True)
    st.caption('Source: USGS all-earthquakes GeoJSON, past-day feed. Earthquakes cannot be predicted.')

elif page=='Live Disaster Events':
    st.markdown('<div class="eyebrow">04 / EVENT INTELLIGENCE</div><h2>NASA open natural-event catalogue</h2>')
    st.write('NASA EONET provides curated open natural-event records, including categories such as wildfires, severe storms, volcanoes and sea/lake ice. Coverage and update frequency vary by event category.')
    if eonet_df.empty:st.error(f'NASA EONET feed unavailable: {eonet_error or "No open events returned"}')
    else:
        cats=['All']+sorted(eonet_df.Category.dropna().unique().tolist());chosen=st.selectbox('Filter event category',cats);ev=eonet_df if chosen=='All' else eonet_df[eonet_df.Category==chosen]
        st.metric('Open events returned by NASA EONET',len(eonet_df));st.dataframe(ev[['Event','Category','Date','Latitude','Longitude','Source']],use_container_width=True,hide_index=True)
        if not ev.empty:
            fig=px.scatter_geo(ev,lat='Latitude',lon='Longitude',color='Category',hover_name='Event',projection='natural earth');fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',height=460);st.plotly_chart(fig,use_container_width=True)
    st.markdown('### Feed interpretation');st.write('- EONET events are event catalogue entries, not guaranteed real-time alerts.');st.write('- A missing event does not prove an area is hazard-free.');st.write('- Official local authorities remain the source for instructions and warnings.')

elif page=='Location Intelligence':
    st.markdown('<div class="eyebrow">05 / LOCATION INTELLIGENCE</div><h2>'+loc+'</h2>')
    st.markdown(f'<span class="tag">LAT {place["latitude"]:.4f}</span> <span class="tag">LON {place["longitude"]:.4f}</span> <span class="tag">{place.get("timezone","LOCAL TIME")}</span>',unsafe_allow_html=True)
    if cur:
        vals=st.columns(5)
        for col,(label,key,unit) in zip(vals,[('Temperature','temperature_2m','°C'),('Feels like','apparent_temperature','°C'),('Humidity','relative_humidity_2m','%'),('Wind','wind_speed_10m','km/h'),('Pressure','pressure_msl','hPa')]):col.metric(label,f'{cur.get(key,"—")} {unit}')
        if not hourly.empty:
            st.markdown('### 48-hour forecast profile');h=hourly.head(48);fig=go.Figure();fig.add_trace(go.Scatter(x=h.time,y=h.temperature_2m,name='Temperature °C',line=dict(color='#55d9e8',width=2)));fig.add_trace(go.Bar(x=h.time,y=h.precipitation,name='Precipitation mm',yaxis='y2',opacity=.35));fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',height=350,yaxis=dict(title='°C'),yaxis2=dict(title='Rain mm',overlaying='y',side='right'),legend=dict(orientation='h'));st.plotly_chart(fig,use_container_width=True)
        st.markdown('### Current observation payload');st.json(cur)
    else:st.error(f'Weather unavailable: {weather_error}')
    nearby=quake_df.copy()
    if not nearby.empty:
        nearby['Distance approx km']=np.sqrt(((nearby.Latitude-place['latitude'])*111)**2+((nearby.Longitude-place['longitude'])*111*np.cos(np.radians(place['latitude'])))**2);st.markdown('### Nearby seismic events · approximate straight-line distance');st.dataframe(nearby[nearby['Distance approx km']<=1000].sort_values('Distance approx km').head(20)[['Magnitude','Location','Distance approx km','Time UTC']],use_container_width=True,hide_index=True)

elif page=='AI Intelligence Centre':
    st.markdown('<div class="eyebrow">06 / AI INTELLIGENCE CENTRE</div><h2>Statistical anomaly analysis</h2>')
    st.write('Isolation Forest compares current local weather with the previous 30 days of hourly observations. It detects unusual combinations, not disasters or disaster probabilities.')
    if st.button('▶ Run 30-day baseline analysis',type='primary'):
        if not cur:st.error('Current weather is unavailable.')
        else:
            try:
                hist=get_history(place['latitude'],place['longitude']);features=['temperature_2m','relative_humidity_2m','precipitation','wind_speed_10m','wind_gusts_10m','pressure_msl'];hist=hist[features].apply(pd.to_numeric,errors='coerce').dropna()
                if len(hist)<100:st.warning('Insufficient historical observations for this baseline.')
                else:
                    model=IsolationForest(n_estimators=250,contamination=.05,random_state=42);model.fit(hist);row=pd.DataFrame([{k:cur.get(k,np.nan) for k in features}]).fillna(hist.median());pred=model.predict(row)[0];score=float(model.decision_function(row)[0]);a,b,c=st.columns(3);a.metric('Hourly baseline records',len(hist));b.metric('Pattern status','UNUSUAL' if pred==-1 else 'WITHIN BASELINE');c.metric('Decision score',f'{score:.4f}')
                    z=((row.iloc[0]-hist.mean())/hist.std().replace(0,np.nan)).abs().sort_values(ascending=False);st.markdown('### Largest feature deviations');st.bar_chart(z.rename('Absolute standard deviations'));st.dataframe(pd.DataFrame({'Current':row.iloc[0],'30-day mean':hist.mean(),'30-day std':hist.std()}),use_container_width=True)
            except Exception as ex:st.error(f'Analysis failed: {ex}')
    st.markdown('---');st.markdown('### Supervised hazard model laboratory')
    st.write('Upload a real labelled dataset to train and evaluate a Random Forest. The app does not generate synthetic labels. A classifier trained on threshold-generated labels would only imitate those thresholds.')
    required=['temperature_2m','relative_humidity_2m','precipitation','wind_speed_10m','wind_gusts_10m','pressure_msl','cloud_cover','hazard_label']
    upload=st.file_uploader('Verified labelled CSV',type=['csv'],key='rf_upload')
    if upload:
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
            df=pd.read_csv(upload);missing=[x for x in required if x not in df.columns]
            if missing:st.error('Missing columns: '+', '.join(missing))
            else:
                X=df[required[:-1]].apply(pd.to_numeric,errors='coerce');y=df.hazard_label.astype(str);valid=X.notna().all(axis=1)&y.notna();X=X[valid];y=y[valid]
                if len(X)<40 or y.nunique()<2:st.error('Need at least 40 complete labelled records across two or more classes.')
                elif y.value_counts().min()<2:st.error('Each class needs at least two records for stratified evaluation.')
                else:
                    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y);clf=RandomForestClassifier(n_estimators=300,max_depth=12,min_samples_leaf=2,class_weight='balanced',random_state=42);clf.fit(Xtr,ytr);pred=clf.predict(Xte);a,b=st.columns(2);a.metric('Holdout accuracy',f'{accuracy_score(yte,pred):.1%}');b.metric('Training rows',len(Xtr));st.code(classification_report(yte,pred,zero_division=0));st.markdown('#### Feature importance');st.bar_chart(pd.Series(clf.feature_importances_,index=required[:-1]).sort_values());st.caption('Evaluation is only as reliable as the source labels, sampling and class balance. This in-session model is not persisted after restart.')
        except Exception as ex:st.error(f'Model training failed: {ex}')

elif page=='Response Centre':
    st.markdown('<div class="eyebrow">07 / RESPONSE CENTRE</div><h2>Preparedness and official information</h2>')
    st.warning('This page provides general preparedness information only. It does not dispatch responders, verify shelter capacity or calculate a live safe evacuation route.')
    st.markdown('### General response checklist')
    for item in ['Follow instructions from local disaster-management authorities.','Keep essential medicines, drinking water, a torch and charged phone available.','Know more than one way to receive official warnings.','Avoid entering floodwater or crossing barricaded roads.','In severe weather, stay away from exposed structures and damaged power lines.','Share your location with trusted family members during an emergency.'] : st.checkbox(item,key='resp_'+str(hash(item)))
    st.markdown('### Official information portals')
    st.markdown('- [India Meteorological Department](https://mausam.imd.gov.in/) — weather forecasts and official meteorological warnings.\n- [National Disaster Management Authority](https://ndma.gov.in/) — national preparedness and disaster guidance.\n- [National Disaster Response Force](https://ndrf.gov.in/) — response organisation information.\n- [USGS Earthquake Hazards](https://earthquake.usgs.gov/) — seismic information.\n- [NASA EONET](https://eonet.gsfc.nasa.gov/) — open natural-event catalogue.')
    st.markdown('### Location context');st.write(f'Currently selected area: **{loc}**. Search for another town using the location search above.')

else:
    st.markdown('<div class="eyebrow">08 / DATA GOVERNANCE</div><h2>Data sources, model scope and limitations</h2>')
    source_rows=[('Open-Meteo Geocoding','Global city/town search','Cached 30 min'),('Open-Meteo Forecast','Current conditions, hourly and daily forecast','Cached 10 min'),('Open-Meteo Archive','30-day hourly weather baseline','Cached 6 hours'),('USGS Earthquake Hazards','Past-day global earthquake GeoJSON','Cached 5 min'),('NASA EONET','Open natural-event catalogue','Cached 15 min')]
    st.table(pd.DataFrame(source_rows,columns=['Provider','Data used','Refresh policy']))
    st.markdown('### Current source status');a,b,c=st.columns(3);a.metric('Weather','CONNECTED' if cur else 'UNAVAILABLE');b.metric('USGS','CONNECTED' if not quake_df.empty else 'UNAVAILABLE');c.metric('NASA EONET','CONNECTED' if not eonet_df.empty else 'UNAVAILABLE')
    st.markdown('### Important methodology notes')
    st.write('- Flood and severe-weather screens use weather observations and forecasts. They are not official warnings and do not incorporate river gauges or hydrological models.')
    st.write('- Cyclone screening is not cyclone detection or track prediction. Use official meteorological bulletins.')
    st.write('- Wildfire-weather screening is not an active-fire detection service. Satellite hotspot and fire-perimeter feeds are not included.')
    st.write('- Landslide screening uses rainfall only; terrain, soil and slope susceptibility are not modelled.')
    st.write('- Earthquake records are observations from USGS. Earthquakes cannot be predicted.')
    st.write('- Isolation Forest identifies statistical anomalies against recent weather history. It does not estimate hazard probability.')
    st.write('- Random Forest is trained only from user-supplied labelled data and evaluated on a holdout set. No training dataset is bundled.')
    st.write('- NASA EONET is a natural-event catalogue and is not a complete emergency alert feed.')
    st.markdown('### Feed diagnostics')
    with st.expander('Weather API details'):
        st.write(weather_error or 'Weather request successful.');st.json(weather_data.get('current',{}))
    with st.expander('Earthquake API diagnostics'):st.write(quake_error or f'{len(quake_df)} records returned.')
    with st.expander('NASA EONET diagnostics'):st.write(eonet_error or f'{len(eonet_df)} open events returned.')

st.markdown('<hr><div style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:10px"><span class="small">SENTINEL ◈ GLOBAL RISK INTELLIGENCE</span><span class="small">Academic prototype · Open data · Not an official emergency warning service</span></div>',unsafe_allow_html=True)
