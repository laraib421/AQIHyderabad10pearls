# =========================================================
# AQI AUTOMATION - ADVANCED STREAMLIT DASHBOARD
# =========================================================

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

HAS_EXPLAINABILITY = HAS_SHAP

from pymongo import MongoClient

# ---------------------------------------------------------
# Path & Config
# ---------------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from config import MONGO_URI, DB_NAME

# ---------------------------------------------------------
# Streamlit Page Config
# ---------------------------------------------------------
st.set_page_config(
    page_title="AQI Predictor – Hyderabad",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Dark Look
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Outfit', sans-serif;
        background: radial-gradient(circle at top left, #1e293b, #0f172a);
        color: #f1f5f9;
    }
    
    [data-testid="stHeader"] {
        background-color: rgba(0,0,0,0) !important;
    }

    [data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.9) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    .stMetric {
        background: rgba(255, 255, 255, 0.05) !important;
        backdrop-filter: blur(10px);
        padding: 20px !important;
        border-radius: 16px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3) !important;
    }
    
    .section-header {
        color: #38bdf8;
        font-weight: 700;
        letter-spacing: 1px;
        border-bottom: 1px solid rgba(56, 189, 248, 0.3);
        padding-bottom: 8px;
        margin-top: 35px;
        margin-bottom: 20px;
        text-transform: uppercase;
        font-size: 0.85rem;
    }
    
    .card {
        background: rgba(255, 255, 255, 0.03);
        backdrop-filter: blur(12px);
        padding: 25px;
        border-radius: 20px;
        border: 1px solid rgba(255, 255, 255, 0.08);
        box-shadow: 0 10px 40px rgba(0,0,0,0.4);
        margin-bottom: 25px;
    }
    
    .forecast-card {
        background: rgba(255, 255, 255, 0.04);
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 20px;
        text-align: center;
        transition: transform 0.3s ease;
    }
    
    .forecast-card:hover {
        transform: translateY(-5px);
        background: rgba(255, 255, 255, 0.06);
        border-color: #38bdf8;
    }

    .recommendation-card {
        border-left: 4px solid #38bdf8;
        background: rgba(56, 189, 248, 0.1);
        padding: 18px;
        border-radius: 12px;
        color: #e2e8f0;
        font-size: 0.95rem;
        line-height: 1.5;
    }

    h1, h2, h3 {
        background: linear-gradient(to right, #ffffff, #94a3b8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }

    .stButton>button {
        background: linear-gradient(90deg, #38bdf8 0%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: 600;
    }

    /* Override Streamlit colors for dark mode visibility */
    .stMarkdown p { color: #cbd5e1; }
    .stSlider label, .stSelectbox label, .stMultiSelect label, .stToggle label, .stCheckbox label { 
        color: #f8fafc !important; 
        font-weight: 500 !important;
        letter-spacing: 0.5px !important;
    }
    .stSidebar [data-testid="stMarkdownContainer"] p {
        color: #94a3b8 !important;
    }
    .stSidebar [data-testid="stMarkdownContainer"] h3 {
        color: #38bdf8 !important;
        font-size: 1.1rem !important;
        margin-top: 20px !important;
    }
    .stProgress > div > div > div > div {
        background-image: linear-gradient(90deg, #38bdf8 0%, #2563eb 100%) !important;
    }
    .stAlert {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
        color: #f1f5f9 !important;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------- 
# Load Data from MongoDB Cloud
# --------------------------------------------------------- 
@st.cache_data(ttl=300)
def load_mongo_data():
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client[DB_NAME]
        data = list(db.aqi_features.find().sort("timestamp", 1))
        if not data:
            return pd.DataFrame()
        df = pd.DataFrame(data)
        if "_id" in df.columns:
            df.drop(columns="_id", inplace=True)
        
        required_cols = [
            "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
            "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
            "hour", "day", "month", "lag1", "lag2", "lag3", "pm2_5"
        ]
        for col in required_cols:
            if col not in df.columns:
                df[col] = 0.0
                
        return df
    except Exception as e:
        st.error(f"❌ Failed to connect to MongoDB: {e}")
        return pd.DataFrame()

df = load_mongo_data()
if df.empty:
    st.error("❌ No data found in MongoDB. Please ensure the pipeline is healthy.")
    st.stop()

# ---------------------------------------------------------
# Load Model & Metrics
# ---------------------------------------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
MODEL_PATH = os.path.join(PROJECT_ROOT, "models/best_model.pkl")
MODEL_H5_PATH = os.path.join(PROJECT_ROOT, "models/best_model.h5")
METRICS_PATH = os.path.join(PROJECT_ROOT, "models/model_metrics.json")

# Initialize DB Client for Registry Fallback
from src.utils.db import MongoDBClient
db_client = MongoDBClient()

model = None
metrics = {}

# 1. Try loading Local Model
if os.path.exists(MODEL_H5_PATH):
    from tensorflow import keras
    model = keras.models.load_model(MODEL_H5_PATH)
elif os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    # 2. Registry Fallback
    model = db_client.load_model("best_aqi_model")

if model is None:
    st.error("❌ ML Core Missing in both Local & Registry. Please run training pipeline.")
    st.stop()

# Load Metrics
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        metrics = json.load(f)
else:
    # Get from Database
    metrics = db_client.get_metrics()

# ---------------------------------------------------------
# Sidebar - Advanced Control & Meta
# ---------------------------------------------------------
st.sidebar.image("https://10pearls.com/wp-content/uploads/2021/05/10Pearls-Logo-Horizontal.png", width=200)
st.sidebar.markdown("### 🏆 AI Model Performance")

best_model_name = max(metrics, key=lambda k: metrics[k]["R2"]) if metrics else "Standard Model"
st.sidebar.success(f"Champion: {best_model_name}")

for k, v in metrics.items():
    progress = min(max(v['R2'], 0), 1)
    st.sidebar.markdown(f"**{k}** (R²: {v['R2']:.2f})")
    st.sidebar.progress(progress)

st.sidebar.divider()
st.sidebar.markdown("### 📚 Pollutant Dictionary")
with st.sidebar.expander("What are these?"):
    st.markdown("""
    **PM2.5**: Fine dust. Can enter your lungs & blood. Most dangerous.
    
    **PM10**: Dust, pollen, and mold.
    
    **NO2**: Gas from cars. Irritates the throat.
    
    **O3 (Ozone)**: Smog. Harder to breathe on hot days.
    
    **CO**: Gas from burning fuel. Reduces oxygen in blood.
    
    **SO2**: Produced by factories. Can cause skin/eye irritation.
    """)

st.sidebar.divider()
st.sidebar.markdown("### ⚙️ Dashboard Controls")
pollutants_to_show = st.sidebar.multiselect(
    "Analytics View",
    ["pm2_5", "pm10", "ozone", "nitrogen_dioxide", "sulphur_dioxide", "carbon_monoxide"],
    default=["pm2_5"]
)
show_sim = st.sidebar.toggle("Enable AI Simulator", True)
show_shap = st.sidebar.toggle("Advanced Diagnostics (SHAP)", True)

# ---------------------------------------------------------
# Logic & Breakpoints
# ---------------------------------------------------------
AQI_BREAKPOINTS = [
    (0, 50, "Good", "🟢", "Air quality is satisfactory. Enjoy outdoor activities."),
    (51, 100, "Moderate", "🟡", "Sensitive individuals should limit prolonged outdoor exertion."),
    (101, 150, "Unhealthy (Sensitive)", "🟠", "Children and elderly should stay indoors."),
    (151, 200, "Unhealthy", "🔴", "Everyone should limit outdoor time. Masks recommended."),
    (201, 300, "Very Unhealthy", "🟣", "Health alert: everyone may experience more serious health effects."),
    (301, 500, "Hazardous", "⚫", "Health warning of emergency conditions. Stay indoors!"),
]

def get_aqi_info(pm):
    for low, high, category, emoji, recommendation in AQI_BREAKPOINTS:
        if low <= pm <= high:
            return category, emoji, recommendation
    return "Hazardous", "⚫", "EMERGENCY: Extreme pollution detected."

# ---------------------------------------------------------
# Header & Modern Layout
# ---------------------------------------------------------
st.markdown("""
<div style="text-align: left; padding: 20px 0px;">
    <h1 style="font-size: 3.2rem; margin-bottom: 5px;">AQI <span style="background: linear-gradient(to right, #FFD700, #FFA500); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">Predictor</span></h1>
    <p style="color: #94a3b8; font-size: 1.25rem; font-weight: 300;">Hyderabad Real-Time Air Quality Monitoring & Machine Learning Oracle</p>
</div>
""", unsafe_allow_html=True)


latest = df.iloc[-1]
latest_pm25 = latest['pm2_5']
category, emoji, reco = get_aqi_info(latest_pm25)

m_col1, m_col2, m_col3 = st.columns([1.5, 1, 1])

with m_col1:
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); padding: 35px; border-radius: 24px; border: 1px solid rgba(255,255,255,0.1); box-shadow: 0 20px 50px rgba(0,0,0,0.5);">
        <h3 style="margin: 0; opacity: 0.7; font-weight: 300; color: white!important;">Current AQI (PM2.5)</h3>
        <h1 style="font-size: 5.5rem; margin: 15px 0; color: white!important;">{latest_pm25:.1f} <span style="font-size: 1.8rem; opacity: 0.6;">µg/m³</span></h1>
        <div style="background: rgba(255,255,255,0.08); display: inline-block; padding: 8px 20px; border-radius: 50px; border: 1px solid rgba(255,255,255,0.1);">
            <h4 style="margin: 0; color: white!important;">{emoji} {category}</h4>
        </div>
    </div>
    """, unsafe_allow_html=True)


with m_col2:
    st.markdown("<div class='section-header'>🚑 Health Guidance</div>", unsafe_allow_html=True)
    st.info(reco)
    st.markdown("---")
    st.markdown(f"**Last Sync:** {pd.to_datetime(latest.timestamp).strftime('%Y-%m-%d %H:%M')}")

with m_col3:
    st.markdown("<div class='section-header'>🌦️ Local Weather</div>", unsafe_allow_html=True)
    st.metric("Temperature", f"{latest.get('temperature_2m', 0.0):.1f}°C", delta="Live")
    st.metric("Humidity", f"{latest.get('relative_humidity_2m', 0.0):.1f}%")
    st.metric("Wind Speed", f"{latest.get('wind_speed_10m', 0.0):.1f} m/s")

# ---------------------------------------------------------
# Predictive Insights (72h Forecast)
# ---------------------------------------------------------
st.markdown("<div class='section-header'>🔮 Predictive Oracle (72-Hour Horizon)</div>", unsafe_allow_html=True)
FEATURE_ORDER = [
    "pm10", "ozone", "carbon_monoxide", "sulphur_dioxide", "nitrogen_dioxide", 
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m", 
    "hour", "day", "month", "lag1", "lag2", "lag3"
]

def get_forecast(start_state, days=3):
    state = start_state.copy()
    preds = []
    for _ in range(days):
        input_data = pd.DataFrame([state[FEATURE_ORDER]]).fillna(0)
        p = model.predict(input_data)[0]
        preds.append(p)
        state["lag3"], state["lag2"], state["lag1"] = state["lag2"], state["lag1"], p
    return preds

forecast_values = get_forecast(latest)
dates = [(datetime.now() + timedelta(days=i+1)).strftime("%b %d") for i in range(3)]

f_cols = st.columns(3)
for i, col in enumerate(f_cols):
    f_cat, f_emo, _ = get_aqi_info(forecast_values[i])
    with col:
        st.markdown(f"""
        <div class="forecast-card">
            <p style="color: #94a3b8; font-weight: 600; margin-bottom: 8px; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 1px;">{dates[i]}</p>
            <h2 style="margin: 0; font-size: 2.5rem; color: white!important;">{forecast_values[i]:.1f}</h2>
            <p style="font-size: 0.95rem; margin-top: 8px; color: #cbd5e1;">{f_emo} {f_cat}</p>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------
# Interactive Simulator & Analytics
# ---------------------------------------------------------
ana_col1, ana_col2 = st.columns([2, 1])

with ana_col1:
    st.markdown("<div class='section-header'>📈 Multi-Pollutant Trend Analysis</div>", unsafe_allow_html=True)
    
    with st.expander("❓ How to read this chart? (Understanding safety levels)"):
         st.markdown("""
         The background colors on this chart tell you how safe the air is:
         - 🟢 **Green (0-50):** Perfect! Great time for a walk.
         - 🟡 **Yellow (51-100):** Okay, but sensitive people might feel it.
         - 🟠 **Orange (101-150):** Unhealthy for children and the elderly.
         - 🔴 **Red (151-200):** Unhealthy for everyone. Wear a mask.
         - 🟣 **Purple (201+):** Health warning. Stay indoors if possible.
         """)

    fig = go.Figure()
    plot_df = df.tail(48)
    
    # Add safety zones (background bands)
    zones = [
        (0, 50, "rgba(0, 255, 0, 0.1)", "Good"),
        (51, 100, "rgba(255, 255, 0, 0.1)", "Moderate"),
        (101, 150, "rgba(255, 165, 0, 0.1)", "Sensitive"),
        (151, 200, "rgba(255, 0, 0, 0.1)", "Unhealthy"),
        (201, 300, "rgba(128, 0, 128, 0.1)", "Very Unhealthy"),
        (301, 500, "rgba(128, 128, 128, 0.1)", "Hazardous")
    ]
    
    for y0, y1, color, label in zones:
        fig.add_hrect(y0=y0, y1=y1, fillcolor=color, line_width=0, layer="below")
        if pollutants_to_show and "pm2_5" in pollutants_to_show:
             fig.add_annotation(x=pd.to_datetime(plot_df.timestamp).iloc[0], y=(y0+y1)/2, text=label, showarrow=False, xanchor="left", font=dict(color="rgba(255,255,255,0.3)", size=10))

    for pol in pollutants_to_show:
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(plot_df.timestamp), 
            y=plot_df[pol], 
            name=pol.upper(), 
            mode='lines+markers',
            line=dict(width=3),
            marker=dict(size=8),
            hovertemplate="<b>%{y:.1f}</b> µg/m³<br>Time: %{x}<extra></extra>"
        ))
        
    fig.update_layout(
        height=450, 
        margin=dict(l=0, r=0, t=20, b=0), 
        template="plotly_dark", 
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        xaxis_title="Time of Observation",
        yaxis_title="Concentration (µg/m³)",
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)", zerolinecolor="rgba(255,255,255,0.1)")
    )

    st.plotly_chart(fig, use_container_width=True)


with ana_col2:
    if show_sim:
        st.markdown("<div class='section-header'>🧪 AI Climate Simulator</div>", unsafe_allow_html=True)
        st.write("Modify weather to see predicted AQI impact:")
        
        sim_temp = st.slider("Temperature Offset (°C)", -10.0, 10.0, 0.0)
        sim_hum = st.slider("Humidity Offset (%)", -30.0, 30.0, 0.0)
        
        sim_state = latest.copy()
        sim_state["temperature_2m"] += sim_temp
        sim_state["relative_humidity_2m"] += sim_hum
        
        sim_input = pd.DataFrame([sim_state[FEATURE_ORDER]]).fillna(0)
        sim_pred = model.predict(sim_input)[0]
        
        diff = sim_pred - latest_pm25
        color = "red" if diff > 0 else "green"
        st.markdown(f"### Predicted PM2.5: <span style='color:{color}'>{sim_pred:.1f}</span>", unsafe_allow_html=True)
        st.caption(f"Difference: {diff:+.1f} µg/m³ based on current atmospheric conditions.")

# ---------------------------------------------------------
# Advanced Diagnostics (SHAP)
# ---------------------------------------------------------
if show_shap:
    st.markdown("<div class='section-header'>🧠 Model Interpretability (SHAP Diagnostics)</div>", unsafe_allow_html=True)
    if HAS_EXPLAINABILITY:
        try:
            X_expl = df[FEATURE_ORDER].tail(100)
            explainer = shap.Explainer(model, X_expl)
            shap_values = explainer(X_expl)
            
            # Use Plotly for custom premium SHAP bar chart
            importance = np.abs(shap_values.values).mean(axis=0)
            imp_df = pd.DataFrame({"Feature": FEATURE_ORDER, "Importance": importance}).sort_values("Importance", ascending=True)
            
            fig_imp = px.bar(imp_df, x="Importance", y="Feature", orientation='h', title=None,
                            color="Importance", color_continuous_scale="Viridis")
            fig_imp.update_layout(
                height=400, 
                template="plotly_dark", 
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                margin=dict(l=0, r=0, t=0, b=0)
            )

            st.plotly_chart(fig_imp, use_container_width=True)
        except Exception as e:
            st.warning(f"Feature importance calculation deferred: {e}")
    else:
        st.error("SHAP interpretation engine not found.")

# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------
st.divider()
f_col1, f_col2 = st.columns(2)
with f_col1:
    st.markdown("""
    **Developer:** Laraib Liaquat (Intern @ 10Pearls)  
    **Framework:** Streamlit Pro • MongoDB Cloud • XGB/GBM Architecture
    """)
with f_col2:
    st.markdown("<div style='text-align: right;'>© 2026 AQI Automation. All Rights Reserved.</div>", unsafe_allow_html=True)
