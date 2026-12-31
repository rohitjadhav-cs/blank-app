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
