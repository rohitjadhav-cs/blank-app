import streamlit as st
import requests, pandas as pd, numpy as np
import plotly.graph_objects as go
import pydeck as pdk
from datetime import datetime, timezone, timedelta
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title='SENTINEL | Global Risk Intelligence', page_icon='◈', layout='wide', initial_sidebar_state='collapsed')

# ---------- visual system ----------
st.markdown('''<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#070d18;--panel:#0d1727;--panel2:#111f32;--line:#20334b;--muted:#8295ad;--white:#edf5ff;--cyan:#55d9e8;--orange:#ffad5a;--red:#ff647c;--green:#65d6a4}
html,body,[class*="css"]{font-family:Manrope,sans-serif} .stApp{background:radial-gradient(ellipse at 55% -15%,#17304b 0%,transparent 48%),var(--bg);color:var(--white)}
.block-container{max-width:1800px;padding:1.25rem 2.2rem 3rem}.stApp header{background:transparent}.stButton>button{border:1px solid #2a4663;background:#122238;color:#eaf5ff;border-radius:9px;font-weight:700}.stButton>button:hover{border-color:var(--cyan);color:var(--cyan)}
[data-testid="stMetric"]{background:linear-gradient(145deg,#122238,#0d1828);border:1px solid var(--line);padding:14px 16px;border-radius:12px}.stTextInput input{background:#0c1929;color:#fff;border:1px solid #29415b;border-radius:9px}
section[data-testid="stSidebar"]{background:#091321;border-right:1px solid var(--line)}
hr{border-color:#1c3047}.eyebrow{font:500 10px 'DM Mono';letter-spacing:2px;color:var(--cyan);text-transform:uppercase}.brand{font-size:27px;font-weight:800;letter-spacing:3px;color:#f2f8ff}.brand span{color:var(--cyan)}.muted{color:var(--muted)}
.panel{background:linear-gradient(145deg,#101e30,#0b1625);border:1px solid var(--line);border-radius:14px;padding:17px 18px}.panelhead{font:500 10px 'DM Mono';letter-spacing:1.5px;color:#90a7c0;text-transform:uppercase;margin-bottom:12px}.big{font-size:27px;font-weight:800;letter-spacing:-1px}.small{font-size:12px;color:var(--muted)}.pill{display:inline-block;border:1px solid #29415b;border-radius:30px;padding:4px 9px;font:10px 'DM Mono';color:#a9bdd1}.stTabs [data-baseweb="tab-list"]{gap:8px;background:#0b1726;padding:6px;border:1px solid var(--line);border-radius:11px}.stTabs [data-baseweb="tab"]{height:38px;border-radius:8px;color:#91a5bb}.stTabs [aria-selected="true"]{background:#17324a;color:#5fe0ed!important}
</style>''', unsafe_allow_html=True)

GEO='https://geocoding-api.open-meteo.com/v1/search'; WX='https://api.open-meteo.com/v1/forecast'; USGS='https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_day.geojson'
HEADERS={'User-Agent':'SENTINEL-Student-Project/1.0'}

@st.cache_data(ttl=1800, show_spinner=False)
def geocode(q):
    r=requests.get(GEO,params={'name':q,'count':8,'language':'en','format':'json'},timeout=15,headers=HEADERS);r.raise_for_status();return r.json().get('results',[])
@st.cache_data(ttl=600, show_spinner=False)
def weather(lat,lon):
    p={'latitude':lat,'longitude':lon,'current':'temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,rain,weather_code,pressure_msl,wind_speed_10m,wind_gusts_10m','hourly':'temperature_2m,precipitation_probability,precipitation,wind_speed_10m,relative_humidity_2m','forecast_days':2,'timezone':'auto'}
    r=requests.get(WX,params=p,timeout=20,headers=HEADERS);r.raise_for_status();return r.json()
@st.cache_data(ttl=300, show_spinner=False)
def quakes():
    r=requests.get(USGS,timeout=20,headers=HEADERS);r.raise_for_status();return r.json()
@st.cache_data(ttl=21600, show_spinner=False)
def history(lat,lon):
    end=datetime.now(timezone.utc).date()-timedelta(days=2);start=end-timedelta(days=29)
    p={'latitude':lat,'longitude':lon,'start_date':str(start),'end_date':str(end),'hourly':'temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,wind_gusts_10m,pressure_msl','timezone':'UTC'}
    r=requests.get('https://archive-api.open-meteo.com/v1/archive',params=p,timeout=30,headers=HEADERS);r.raise_for_status();return pd.DataFrame(r.json().get('hourly',{}))

def risk_eval(c):
    t=float(c.get('temperature_2m') or 0);h=float(c.get('relative_humidity_2m') or 0);rain=float(c.get('precipitation') or 0);wind=float(c.get('wind_speed_10m') or 0);gust=float(c.get('wind_gusts_10m') or 0);pressure=float(c.get('pressure_msl') or 1013)
    items=[]
    def add(name,level,why,action): items.append({'Hazard':name,'Level':level,'Signal':why,'Recommended response':action})
    if rain>=20:add('Heavy rainfall / flood screening','HIGH' if rain>=50 else 'MODERATE',f'Current precipitation: {rain:.1f} mm.','Avoid flood-prone roads; follow local authority updates.')
    elif rain>=5:add('Heavy rainfall / flood screening','MODERATE',f'Current precipitation: {rain:.1f} mm.','Monitor rainfall and local drainage conditions.')
    else:add('Heavy rainfall / flood screening','LOW','No strong current precipitation signal.','Continue routine monitoring.')
    if wind>=60 or gust>=85:add('Severe wind screening','HIGH',f'Wind {wind:.0f} km/h; gusts {gust:.0f} km/h.','Stay away from exposed structures and follow official advisories.')
    elif wind>=35 or gust>=50:add('Severe wind screening','MODERATE',f'Wind {wind:.0f} km/h; gusts {gust:.0f} km/h.','Monitor changing wind conditions.')
    else:add('Severe wind screening','LOW','No strong current wind signal.','Routine monitoring.')
    if t>=38 and h<=30 and wind>=25:add('Fire-weather screening','HIGH',f'{t:.1f}°C, humidity {h:.0f}%, wind {wind:.0f} km/h.','Avoid ignition sources; report smoke to local emergency services.')
    elif t>=34 and h<=40:add('Fire-weather screening','MODERATE',f'{t:.1f}°C with {h:.0f}% relative humidity.','Monitor local fire-weather advisories.')
    else:add('Fire-weather screening','LOW','No strong hot-and-dry signal in current observations.','Routine monitoring.')
    return items

# ---------- app state and location ----------
if 'place' not in st.session_state: st.session_state.place={'name':'Pune','admin1':'Maharashtra','country':'India','latitude':18.5204,'longitude':73.8567,'timezone':'Asia/Kolkata'}
place=st.session_state.place
with st.sidebar:
    st.markdown('<div class="brand">S<span>◈</span></div><div class="eyebrow">GLOBAL RISK INTELLIGENCE</div>',unsafe_allow_html=True)
    st.markdown('---')
    st.markdown('**WORKSPACE**')
    page=st.radio('Navigate',['Global Overview','Hazard Intelligence','Earthquake Watch','Location Explorer','Data & Sources'],label_visibility='collapsed')
    st.markdown('---')
    st.markdown('<span class="pill">● LIVE DATA MODE</span>',unsafe_allow_html=True)
    st.caption('Open data feeds · refresh on demand')
    if st.button('↻ Refresh live feeds',use_container_width=True): st.cache_data.clear();st.rerun()

# Header
st.markdown(f'''<div style="display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:20px"><div><div class="eyebrow">SITUATIONAL AWARENESS PLATFORM / 01</div><div class="brand">SENTINEL<span> ◈</span></div><div class="small">AI-assisted multi-hazard monitoring · Global coverage</div></div><div style="text-align:right"><span class="pill">● SYSTEM ONLINE</span><div class="small" style="margin-top:7px">{datetime.now().strftime('%d %b %Y · %H:%M:%S')} LOCAL</div></div></div>''',unsafe_allow_html=True)

# Search row
s1,s2,s3=st.columns([4,1.25,1.25])
with s1: query=st.text_input('LOCATION SEARCH',placeholder='Search any city, town or region…',label_visibility='collapsed')
with s2:
    if st.button('⌕  Search location',use_container_width=True) and query.strip():
        try:
            found=geocode(query.strip())
            if found:
                st.session_state.place=found[0];st.success(f"Location selected: {found[0]['name']}");st.rerun()
            else: st.warning('No matching location found. Try a nearby larger town or alternate spelling.')
        except Exception as e: st.error(f'Location search unavailable: {e}')
with s3:
    if st.button('⌖  Use Pune',use_container_width=True): st.session_state.place={'name':'Pune','admin1':'Maharashtra','country':'India','latitude':18.5204,'longitude':73.8567,'timezone':'Asia/Kolkata'};st.rerun()

try:
    data=weather(place['latitude'],place['longitude']);cur=data['current'];hourly=pd.DataFrame(data['hourly']);wx_ok=True
except Exception as e:
    data={};cur={};hourly=pd.DataFrame();wx_ok=False;st.error(f'Weather feed unavailable: {e}')
locname=', '.join(x for x in [place.get('name'),place.get('admin1'),place.get('country')] if x)
if wx_ok:
    risks=risk_eval(cur); high=sum(x['Level']=='HIGH' for x in risks); moderate=sum(x['Level']=='MODERATE' for x in risks)
else: risks=[];high=moderate=0

# ---------- pages ----------
if page=='Global Overview':
    st.markdown(f'<div class="eyebrow">GLOBAL OVERVIEW / SELECTED AREA</div><h2 style="margin:4px 0 2px">{locname}</h2><div class="small">{place["latitude"]:.3f}°, {place["longitude"]:.3f}° · {place.get("timezone","Local time")}</div>',unsafe_allow_html=True)
    if wx_ok:
        m=st.columns(5)
        vals=[('TEMPERATURE',f"{cur.get('temperature_2m','—')} °C"),('FEELS LIKE',f"{cur.get('apparent_temperature','—')} °C"),('HUMIDITY',f"{cur.get('relative_humidity_2m','—')} %"),('WIND',f"{cur.get('wind_speed_10m','—')} km/h"),('PRESSURE',f"{cur.get('pressure_msl','—')} hPa")]
        for col,(label,val) in zip(m,vals): col.metric(label,val)
    st.markdown('<div class="eyebrow">GLOBAL SITUATION MAP / OPENSTREETMAP TILES</div>',unsafe_allow_html=True)
    try:
        qj=quakes();features=qj.get('features',[])[:500]
        qdf=pd.DataFrame([{'lon':f['geometry']['coordinates'][0],'lat':f['geometry']['coordinates'][1],'mag':f['properties'].get('mag') or 0,'place':f['properties'].get('place') or 'Unknown'} for f in features])
    except Exception: qdf=pd.DataFrame(columns=['lon','lat','mag','place'])
    layers=[pdk.Layer('ScatterplotLayer',data=pd.DataFrame([{'lon':place['longitude'],'lat':place['latitude']}]),get_position='[lon,lat]',get_radius=11000,get_fill_color=[70,220,235,230],pickable=True),pdk.Layer('ScatterplotLayer',data=qdf,get_position='[lon,lat]',get_radius='mag * 3500 + 1500',get_fill_color=[255,105,120,180],pickable=True)]
    view=pdk.ViewState(latitude=place['latitude'],longitude=place['longitude'],zoom=3.5,pitch=0)
    st.pydeck_chart(pdk.Deck(layers=layers,initial_view_state=view,map_style='https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json',tooltip={'text':'{place}\nMagnitude: {mag}'}),use_container_width=True,height=470)
    left,right=st.columns([1.35,1])
    with left:
        st.markdown('<div class="panel"><div class="panelhead">01 / Hazard signal summary</div>',unsafe_allow_html=True)
        if wx_ok:
            for r in risks:
                color={'HIGH':'#ff647c','MODERATE':'#ffad5a','LOW':'#65d6a4'}[r['Level']]
                st.markdown(f'<div style="display:flex;justify-content:space-between;border-bottom:1px solid #20334b;padding:9px 0"><span>{r["Hazard"]}</span><b style="color:{color}">{r["Level"]}</b></div>',unsafe_allow_html=True)
        else: st.info('Weather observations are not currently available.')
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="panelhead">02 / Live event stream · USGS</div>',unsafe_allow_html=True)
        try:
            top=qdf.sort_values('mag',ascending=False).head(6)
            if top.empty: st.caption('No earthquake records in the current feed.')
            for _,q in top.iterrows(): st.markdown(f"**M {q['mag']:.1f}** · {q['place']}<div class='small'>USGS earthquake feed</div>",unsafe_allow_html=True)
        except: st.caption('Event feed unavailable.')
        st.markdown('</div>',unsafe_allow_html=True)
    if wx_ok and not hourly.empty:
        st.markdown('### 24-hour outlook')
        fig=go.Figure();fig.add_trace(go.Scatter(x=hourly['time'][:24],y=hourly['temperature_2m'][:24],name='Temperature °C',line=dict(color='#55d9e8',width=3),fill='tozeroy',fillcolor='rgba(85,217,232,.08)'));fig.add_trace(go.Scatter(x=hourly['time'][:24],y=hourly['precipitation_probability'][:24],name='Rain probability %',line=dict(color='#ffad5a',width=2),yaxis='y2'));fig.update_layout(paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font_color='#b9cadd',height=300,margin=dict(l=10,r=10,t=20,b=10),legend=dict(orientation='h',y=1.15),yaxis=dict(title='°C',gridcolor='#20334b'),yaxis2=dict(title='%',overlaying='y',side='right',range=[0,100],showgrid=False));st.plotly_chart(fig,use_container_width=True)

elif page=='Hazard Intelligence':
    st.markdown('<div class="eyebrow">HAZARD INTELLIGENCE / EXPLAINABLE SCREENING</div><h2>Environmental risk assessment</h2>',unsafe_allow_html=True)
    if not wx_ok: st.warning('Live weather is unavailable; hazard assessment cannot be refreshed.')
    else:
        for r in risks:
            color={'HIGH':'#ff647c','MODERATE':'#ffad5a','LOW':'#65d6a4'}[r['Level']]
            st.markdown(f'''<div class="panel" style="margin:12px 0"><div style="display:flex;justify-content:space-between"><b style="font-size:17px">{r['Hazard']}</b><b style="color:{color}">{r['Level']}</b></div><p style="margin:10px 0 5px;color:#c3d3e4">{r['Signal']}</p><div class="small">Suggested precaution: {r['Recommended response']}</div></div>''',unsafe_allow_html=True)
        st.info('These are transparent rule-based screening signals from current weather observations, not official warnings or validated disaster predictions.')
    st.markdown('### AI anomaly detection')
    if st.button('Run location baseline analysis'):
        try:
            hist=history(place['latitude'],place['longitude']);features=['temperature_2m','relative_humidity_2m','precipitation','wind_speed_10m','wind_gusts_10m','pressure_msl'];hist=hist[features].dropna()
            if len(hist)<100: st.warning('Not enough historical observations for a reliable anomaly baseline.')
            else:
                model=IsolationForest(n_estimators=200,contamination=.05,random_state=42);model.fit(hist);row=pd.DataFrame([{k:cur.get(k,np.nan) for k in features}]).fillna(hist.median());pred=model.predict(row)[0];score=model.decision_function(row)[0]
                st.metric('Historical observations',len(hist));st.metric('Anomaly screening', 'UNUSUAL PATTERN' if pred==-1 else 'WITHIN BASELINE');st.caption(f'Isolation Forest decision score: {score:.4f}. This indicates statistical unusualness, not disaster probability.')
                deviations=((row.iloc[0]-hist.mean())/hist.std().replace(0,np.nan)).abs().sort_values(ascending=False);st.markdown('**Largest deviations from 30-day baseline**');st.dataframe(deviations.rename('Absolute z-score').head(6),use_container_width=True)
        except Exception as e: st.error(f'Baseline analysis failed: {e}')
    st.markdown('### Train a supervised model with labelled observations')
    st.caption('Upload a genuine, verified dataset. SENTINEL does not fabricate labels or claim a trained classifier without evidence.')
    up=st.file_uploader('CSV with weather features and hazard_label',type=['csv'])
    if up:
        try:
            from sklearn.ensemble import RandomForestClassifier
            from sklearn.model_selection import train_test_split
            from sklearn.metrics import classification_report,accuracy_score
            df=pd.read_csv(up);cols=['temperature_2m','relative_humidity_2m','precipitation','wind_speed_10m','wind_gusts_10m','pressure_msl','cloud_cover','hazard_label']
            if not set(cols).issubset(df.columns): st.error('CSV is missing required columns: '+', '.join(cols))
            elif len(df)<30 or df.hazard_label.nunique()<2: st.error('Provide at least 30 labelled rows across two or more classes.')
            else:
                X=df[cols[:-1]].apply(pd.to_numeric,errors='coerce');y=df.hazard_label.astype(str);valid=X.notna().all(axis=1);X=X[valid];y=y[valid];Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42,stratify=y);clf=RandomForestClassifier(n_estimators=300,max_depth=12,min_samples_leaf=2,class_weight='balanced',random_state=42);clf.fit(Xtr,ytr);st.metric('Holdout accuracy',f'{accuracy_score(yte,clf.predict(Xte)):.1%}');st.code(classification_report(yte,clf.predict(Xte),zero_division=0));st.bar_chart(pd.Series(clf.feature_importances_,index=cols[:-1]).sort_values())
        except Exception as e: st.error(f'Model training failed: {e}')

elif page=='Earthquake Watch':
    st.markdown('<div class="eyebrow">SEISMIC MONITOR / USGS</div><h2>Global earthquake watch</h2>',unsafe_allow_html=True)
    try:
        features=quakes().get('features',[]);rows=[]
        for f in features:
            p=f.get('properties',{});co=f.get('geometry',{}).get('coordinates',[None,None,None]);rows.append({'Magnitude':p.get('mag'),'Location':p.get('place'),'Time (UTC)':datetime.fromtimestamp(p.get('time',0)/1000,timezone.utc).strftime('%Y-%m-%d %H:%M'),'Latitude':co[1],'Longitude':co[0],'Depth km':co[2]})
        q=pd.DataFrame(rows);a,b,c=st.columns(3);a.metric('Events in feed',len(q));b.metric('Largest magnitude',f"{q['Magnitude'].max():.1f}" if not q.empty else '—');c.metric('M4+ events',int((q['Magnitude']>=4).sum()) if not q.empty else 0);st.dataframe(q.sort_values('Magnitude',ascending=False),use_container_width=True,hide_index=True)
    except Exception as e: st.error(f'USGS feed unavailable: {e}')
    st.caption('Source: USGS earthquake GeoJSON feed. Event listings are informational and may be revised by the source.')

elif page=='Location Explorer':
    st.markdown('<div class="eyebrow">LOCATION EXPLORER</div><h2>Local environmental conditions</h2>',unsafe_allow_html=True)
    if wx_ok:
        st.markdown(f'**{locname}** · {place["latitude"]:.4f}, {place["longitude"]:.4f}')
        st.json({k:cur.get(k) for k in ['temperature_2m','relative_humidity_2m','apparent_temperature','precipitation','rain','weather_code','pressure_msl','wind_speed_10m','wind_gusts_10m']})
        if not hourly.empty:
            st.markdown('### 48-hour forecast');fig=go.Figure();fig.add_trace(go.Scatter(x=hourly['time'],y=hourly['temperature_2m'],name='Temperature °C'));fig.add_trace(go.Scatter(x=hourly['time'],y=hourly['precipitation_probability'],name='Rain probability %',yaxis='y2'));fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',height=360,yaxis2=dict(overlaying='y',side='right',range=[0,100]));st.plotly_chart(fig,use_container_width=True)
    else: st.warning('Location weather data is unavailable.')

else:
    st.markdown('<div class="eyebrow">DATA GOVERNANCE / MODEL TRANSPARENCY</div><h2>Data & sources</h2>',unsafe_allow_html=True)
    st.markdown('''<div class="panel"><div class="panelhead">LIVE DATA PROVIDERS</div><p><b>Open-Meteo Geocoding</b> — city and town search.</p><p><b>Open-Meteo Forecast API</b> — current conditions and hourly forecast.</p><p><b>Open-Meteo Historical Archive</b> — location baseline for anomaly screening.</p><p><b>USGS Earthquake Hazards Program</b> — global earthquake event feed.</div>''',unsafe_allow_html=True)
    st.markdown('### Model and reliability notes')
    st.write('- Hazard levels are transparent screening rules based on current weather variables; thresholds are illustrative and require local validation.')
    st.write('- Isolation Forest flags statistical outliers relative to recent historical weather. It does not estimate disaster probability.')
    st.write('- Random Forest is trained only when a user supplies genuine labelled observations. No fabricated training set is included.')
    st.write('- SENTINEL is an academic situational-awareness prototype, not an official warning service. Always follow local disaster-management authorities.')
    st.markdown('### API status')
    st.write(f'Weather feed: **{"Connected" if wx_ok else "Unavailable"}**')
    st.write('Earthquake feed: queried on demand from USGS.')

st.markdown('<hr><div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap"><span class="small">SENTINEL · AI-ASSISTED DISASTER INTELLIGENCE</span><span class="small">Academic prototype · Not an official emergency alert service</span></div>',unsafe_allow_html=True)
