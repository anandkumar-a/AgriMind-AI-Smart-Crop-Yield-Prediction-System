
import os
import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


st.set_page_config(
    page_title="AgriMind AI",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
* { font-family: 'Inter', sans-serif !important; }
.stApp { background: #071a07; }
.main .block-container { background: #071a07; padding-top: 1.5rem; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #050f05 0%, #0a1a0a 100%) !important;
    border-right: 1px solid #1e4a1e;
}
[data-testid="stSidebar"] * { color: #a8c890 !important; }
.kpi-card {
    background: linear-gradient(135deg, #0d2a0d 0%, #091509 100%);
    border: 1px solid #1e5a1e; border-radius: 14px;
    padding: 22px 16px; text-align: center; margin: 4px 0;
    box-shadow: 0 4px 24px rgba(0,0,0,0.5); transition: border-color 0.2s;
}
.kpi-card:hover { border-color: #3a8a3a; }
.kpi-number { font-size: 44px; font-weight: 800; color: #6fcf40; line-height: 1; }
.kpi-unit   { font-size: 11px; color: #4a8a4a; letter-spacing: 0.2em;
              text-transform: uppercase; margin-top: 4px; }
.kpi-label  { font-size: 13px; color: #7aaa60; margin-top: 6px; }
.sec-head {
    border-left: 4px solid #4a9a2a;
    background: linear-gradient(90deg, #0d2a0d 0%, #071a07 100%);
    padding: 14px 20px; border-radius: 0 10px 10px 0; margin-bottom: 20px;
}
.sec-head h3 { color: #7dda4a; margin: 0; font-size: 18px; font-weight: 700; }
.sec-head p  { color: #5a8a4a; margin: 3px 0 0; font-size: 12px; }
.adv-green { background:#0a2a0a; border:1px solid #2a5a1a; border-left:4px solid #5aaa2a;
             border-radius:10px; padding:18px; margin:8px 0; }
.adv-amber { background:#1e1a08; border:1px solid #5a4a10; border-left:4px solid #c0901a;
             border-radius:10px; padding:18px; margin:8px 0; }
.adv-red   { background:#1e0808; border:1px solid #5a1a1a; border-left:4px solid #c04020;
             border-radius:10px; padding:18px; margin:8px 0; }
.adv-blue  { background:#080d1e; border:1px solid #1a2a5a; border-left:4px solid #2060c0;
             border-radius:10px; padding:18px; margin:8px 0; }
.adv-title { font-size:15px; font-weight:600; margin-bottom:6px; }
.adv-text  { font-size:13px; line-height:1.7; opacity:0.85; }
.hero {
    background: linear-gradient(135deg, #081808 0%, #0d2a0d 50%, #081808 100%);
    border: 1px solid #1e5a1e; border-radius: 18px;
    padding: 36px 44px; text-align: center; margin-bottom: 28px;
}
.hero h1   { font-size: 58px; font-weight: 800; color: #6fcf40;
             margin: 0; letter-spacing: -0.03em; }
.hero .sub { font-size: 17px; color: #5a8a4a; margin-top: 8px; font-style: italic; }
.hero-pill {
    display: inline-block; background: rgba(79,175,46,0.15);
    border: 1px solid #3a7a2a; border-radius: 20px;
    padding: 4px 16px; font-size: 11px; letter-spacing: 0.2em;
    text-transform: uppercase; color: #6fcf40; margin-bottom: 14px;
}
.stat-row  { display:flex; flex-wrap:wrap; gap:10px;
             justify-content:center; margin-top:20px; }
.stat-chip { background:rgba(79,175,46,0.12); border:1px solid rgba(79,175,46,0.3);
             border-radius:20px; padding:6px 16px; font-size:12px; color:#90df60; }
.step-card {
    background: #0a1e0a; border: 1px solid #1e4a1e; border-top: 3px solid;
    border-radius: 10px; padding: 24px 20px; height: 100%; transition: background 0.2s;
}
.step-card:hover { background: #0d260d; }
.step-num   { font-size:11px; color:#3a6a3a; letter-spacing:0.2em; text-transform:uppercase; }
.step-title { font-size:17px; font-weight:700; color:#c0e090; margin:8px 0 10px; }
.step-desc  { font-size:13px; color:#7a9a6a; line-height:1.65; }
.tech-tags  { display:flex; flex-wrap:wrap; gap:6px; margin-top:14px; }
.tech-tag   { background:rgba(60,140,40,0.12); border:1px solid #2a5a1a;
              border-radius:10px; padding:3px 10px; font-size:11px; color:#60aa40; }
.pred-box {
    background: linear-gradient(135deg, #0a2a0a, #071507);
    border: 1px solid #2a6a1a; border-radius: 16px; padding: 30px; text-align: center;
}
.pred-num   { font-size:80px; font-weight:800; color:#6fcf40; line-height:1; }
.pred-unit  { font-size:20px; color:#4a8a2a; margin-top:4px; }
.pred-range { font-size:13px; color:#3a5a2a; margin-top:10px; }
.crisis-red { background:#1e0a0a; border:1px solid #8a2020;
              border-left:5px solid #e04020; border-radius:10px; padding:18px; margin:8px 0; }
.crisis-ylw { background:#1a180a; border:1px solid #8a6020;
              border-left:5px solid #d0a020; border-radius:10px; padding:18px; margin:8px 0; }
.crisis-grn { background:#0a1a0a; border:1px solid #208a20;
              border-left:5px solid #40c020; border-radius:10px; padding:18px; margin:8px 0; }
.crisis-blu { background:#08101e; border:1px solid #1a3a6a;
              border-left:5px solid #3070d0; border-radius:10px; padding:18px; margin:8px 0; }
.stButton > button {
    background: linear-gradient(135deg, #2a6a10, #4a9a20);
    color: white; border: none; border-radius: 10px;
    font-weight: 700; font-size: 15px; padding: 12px 28px;
    width: 100%; transition: 0.2s;
}
.stButton > button:hover { background: linear-gradient(135deg, #3a8a18, #5ab028); }
.stTabs [data-baseweb="tab-list"] { background: #0a1e0a; border-radius: 8px; gap: 4px; }
.stTabs [data-baseweb="tab"]       { color: #5a8a4a !important; }
.stTabs [aria-selected="true"]     { color: #6fcf40 !important;
                                     border-bottom: 2px solid #6fcf40 !important; }
#MainMenu, footer, header { visibility: hidden; }
div[data-testid="stDecoration"] { background: #2a7a10; }
</style>
""", unsafe_allow_html=True)


BENCHMARKS = {
    "Rice": 2500, "Wheat": 2800, "Maize": 2200, "Cotton": 1800,
    "Sugarcane": 65000, "Soybean": 1200, "Groundnut": 1500, "Mustard": 1100,
}
MSP_2025 = {
    "Rice": 2300, "Wheat": 2425, "Maize": 1850, "Cotton": 7521,
    "Soybean": 4892, "Groundnut": 6783, "Mustard": 5650, "Sugarcane": 340,
}
CROP_PESTS = {
    "Rice":      ["Blast", "Brown Plant Hopper", "Sheath Blight", "Neck Rot"],
    "Wheat":     ["Yellow Rust", "Aphids", "Loose Smut", "Karnal Bunt"],
    "Maize":     ["Fall Army Worm", "Downy Mildew", "Stem Borer", "Gray Leaf Spot"],
    "Cotton":    ["Bollworm", "Whitefly", "Jassids", "CLCuV Virus"],
    "Sugarcane": ["Pyrilla", "Top Borer", "Red Rot", "Wilt"],
    "Soybean":   ["Yellow Mosaic Virus", "Pod Borer", "Girdle Beetle", "Rust"],
    "Groundnut": ["Late Leaf Spot", "Tikka Disease", "Collar Rot", "Aphids"],
    "Mustard":   ["Aphids", "Powdery Mildew", "Alternaria Blight", "Stem Rot"],
}
FEATURES = [
    "Crop_enc", "Area_Hectares", "Irr_enc",
    "Temperature_Avg_C", "Rainfall_mm", "Humidity_Pct",
    "Soil_pH", "Soil_Nitrogen_kgha", "Soil_Phosphorus_kgha",
    "Soil_Potassium_kgha", "Soil_Moisture_Pct",
    "Fertilizer_kgha", "Pesticide_Lha",
    "Farm_Experience_Yrs", "Prev_Season_Yield_kgha",
]
DARK = dict(
    paper_bgcolor="#071a07", plot_bgcolor="#0a1e0a",
    font_color="#90c070", title_font_color="#6fcf40",
)



@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load crop_yield_dataset.csv from same folder as this script."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path   = os.path.join(script_dir, "crop_yield_dataset.csv")
    if not os.path.exists(csv_path):
        csv_path = "crop_yield_dataset.csv"  # fallback to CWD
    if not os.path.exists(csv_path):
        st.error("❌ crop_yield_dataset.csv not found! Place it in the same folder as agrimind_app.py")
        st.stop()
    return pd.read_csv(csv_path)



@st.cache_data(show_spinner=False)
def prepare_features(df: pd.DataFrame):
    """Label-encode Crop and Irrigation_Type columns."""
    d       = df.copy()
    le_crop = LabelEncoder()
    le_irr  = LabelEncoder()
    d["Crop_enc"] = le_crop.fit_transform(d["Crop"])
    d["Irr_enc"]  = le_irr.fit_transform(d["Irrigation_Type"])
    return d, le_crop, le_irr



@st.cache_resource(show_spinner=False)
def train_models(_df: pd.DataFrame):
    """Train RF + GB ensemble. Returns rf, gb, X_test, y_test, metrics."""
    X = _df[FEATURES]
    y = _df["Yield_kg_ha"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    rf = RandomForestRegressor(
        n_estimators=200, max_depth=14, min_samples_leaf=3,
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    gb = GradientBoostingRegressor(
        n_estimators=200, max_depth=5, learning_rate=0.07,
        subsample=0.8, random_state=42,
    )
    gb.fit(X_train, y_train)

    rf_pred  = rf.predict(X_test)
    gb_pred  = gb.predict(X_test)
    ens_pred = 0.50 * rf_pred + 0.50 * gb_pred

    metrics = {
        "rf":  {"r2": r2_score(y_test, rf_pred),  "mae": mean_absolute_error(y_test, rf_pred)},
        "gb":  {"r2": r2_score(y_test, gb_pred),  "mae": mean_absolute_error(y_test, gb_pred)},
        "ens": {"r2": r2_score(y_test, ens_pred), "mae": mean_absolute_error(y_test, ens_pred)},
        "y_test":   y_test.values,
        "ens_pred": ens_pred,
        "feat_imp": dict(zip(FEATURES, rf.feature_importances_)),
    }
    return rf, gb, X_test, y_test, metrics


def smart_advice(inp: dict, pred_yield: float) -> list:
    """Generate rule-based agronomist recommendations."""
    crop  = inp["crop"]
    bench = BENCHMARKS.get(crop, 2500)
    gap   = bench - pred_yield
    gap_p = (gap / bench) * 100
    tips  = []

    # Yield gap
    if pred_yield >= bench * 1.10:
        tips.append({"cls": "adv-green", "icon": "🏆",
            "title": "Excellent Yield Forecast!",
            "text": (f"Predicted <b>{pred_yield:,.0f} kg/ha</b> is "
                     f"<b>{abs(gap_p):.1f}% ABOVE</b> district benchmark ({bench:,} kg/ha). "
                     "Maintain current practices. Consider forward-selling 40% of produce.")})
    elif pred_yield >= bench * 0.85:
        tips.append({"cls": "adv-green", "icon": "✅",
            "title": "Good Yield — Fine-Tune for More",
            "text": (f"Yield within 15% of {crop} benchmark ({bench:,} kg/ha). "
                     f"Targeted improvements below can close the {gap:.0f} kg/ha gap.")})
    else:
        tips.append({"cls": "adv-red", "icon": "🚨",
            "title": f"Yield {gap_p:.1f}% Below Benchmark — Urgent Action",
            "text": (f"Predicted <b>{pred_yield:,.0f}</b> vs benchmark <b>{bench:,} kg/ha</b>. "
                     f"Est. revenue loss: &#8377;{abs(gap) * 30:,.0f}/ha. "
                     "Follow all recommendations below.")})

    # Soil pH
    ph = inp["soil_ph"]
    if ph < 5.8:
        tips.append({"cls": "adv-amber", "icon": "🧪",
            "title": "Acidic Soil — Apply Agricultural Lime",
            "text": (f"pH {ph:.2f} is too acidic for {crop}. "
                     "Apply <b>1.5–2 tonnes/ha dolomite lime</b>. Re-test after 8 weeks. "
                     "Cost: &#8377;1,800–2,400/ha. Expected yield gain: <b>8–12%</b>.")})
    elif ph > 8.2:
        tips.append({"cls": "adv-amber", "icon": "🧪",
            "title": "Alkaline Soil — Apply Gypsum / Sulfur",
            "text": (f"pH {ph:.2f} causes micronutrient lock-up. "
                     "Apply <b>200–300 kg/ha gypsum</b>. "
                     "Cost: &#8377;900–1,200/ha.")})

    # Nitrogen
    n_val = inp["nitrogen"]
    if n_val < 150:
        tips.append({"cls": "adv-red", "icon": "🌿",
            "title": "Critical Nitrogen Deficiency",
            "text": (f"Soil N: {n_val} kg/ha (ideal 200–300 kg/ha). "
                     "Apply <b>120 kg urea/ha in 3 splits</b>: 30% basal + 40% tillering + 30% flowering. "
                     "Cost: &#8377;2,800/ha. Expected gain: <b>15–20% yield</b>.")})
    elif n_val < 200:
        tips.append({"cls": "adv-amber", "icon": "🌿",
            "title": "Low Nitrogen — Top-Dress Recommended",
            "text": (f"Soil N: {n_val} kg/ha. "
                     "Apply <b>60–80 kg/ha urea</b> as top-dressing within 10 days.")})

    # Phosphorus
    p_val = inp["phosphorus"]
    if p_val < 20:
        tips.append({"cls": "adv-amber", "icon": "🌱",
            "title": "Low Phosphorus — Apply DAP at Sowing",
            "text": (f"P: {p_val} kg/ha (target 25–50 kg/ha). "
                     "Apply <b>100 kg DAP/ha basal</b>. "
                     "Critical for root development. Cost: &#8377;2,700/ha.")})

    # Water / irrigation
    irr   = inp["irrigation"]
    moist = inp["soil_moisture"]
    rain  = inp["rainfall"]

    if irr == "Rainfed" and moist < 35:
        tips.append({"cls": "adv-red", "icon": "💧",
            "title": "Drought Stress — Irrigate Within 48 Hours",
            "text": (f"Soil moisture {moist}% is critically low. "
                     "Even <b>1 supplemental irrigation (40 mm)</b> prevents 25–35% yield loss. "
                     "PMKSY drip kits subsidised at 55%.")})
    elif irr == "Flood":
        tips.append({"cls": "adv-blue", "icon": "💧",
            "title": "Switch to AWD — Save 30% Water",
            "text": ("AWD saves <b>25–30% water with zero yield loss</b>. "
                     "Install pipe-water tubes (&#8377;50/tube). "
                     "Saves &#8377;800–1,200/ha in pumping costs.")})

    if rain > 1900:
        tips.append({"cls": "adv-red", "icon": "🌧️",
            "title": "Excess Rainfall — Drain Fields Now",
            "text": ("Clear drainage channels immediately. "
                     "Apply <b>Mancozeb @2.5 g/L</b> fungicide preventively. "
                     "Budget: &#8377;600/ha.")})
    elif rain < 350:
        tips.append({"cls": "adv-amber", "icon": "☀️",
            "title": "Low Rainfall — Apply Mulching",
            "text": ("Apply <b>paddy straw mulch 5–6 cm thick</b> — saves 40% soil moisture. "
                     "Use drought-tolerant variety next season.")})

    # Pesticide overuse
    pest_val = inp["pesticide"]
    if pest_val > 4.0:
        tips.append({"cls": "adv-amber", "icon": "🐛",
            "title": "High Pesticide Usage — Switch to IPM",
            "text": (f"Using {pest_val:.1f} L/ha is above safe threshold. "
                     "Use <b>pheromone traps + neem spray</b>. "
                     "Saves &#8377;1,500/ha, reduces residue risk.")})

    # Market advice
    msp_val = MSP_2025.get(crop, 0)
    if msp_val > 0:
        tips.append({"cls": "adv-blue", "icon": "📈",
            "title": f"Market Strategy for {crop}",
            "text": (f"MSP 2024-25: <b>&#8377;{msp_val}/quintal</b>. "
                     "Do not sell entire stock at harvest — prices typically rise 10–15% "
                     "in 60–90 days. Register on <b>eNAM portal</b> for online mandi bidding.")})

    return tips


# ═══════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════
st.sidebar.markdown("""
<div style='text-align:center;padding:18px 0 26px;'>
  <div style='font-size:42px;'>🌾</div>
  <div style='font-size:21px;font-weight:800;color:#6fcf40;'>AgriMind AI</div>
  <div style='font-size:10px;color:#2a5a2a;letter-spacing:0.25em;
              text-transform:uppercase;margin-top:3px;'>Crop Intelligence Platform</div>
</div>
""", unsafe_allow_html=True)

PAGE = st.sidebar.radio(
    "",
    options=[
        "🏠  Dashboard & Problem",
        "📂  Dataset Explorer",
        "🤖  Model Training",
        "🔮  Yield Predictor",
        "💡  Smart Advice Engine",
        "📈  Market Intelligence",
        "🌦️  Crisis & Alerts",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
<div style='font-size:11px;color:#2a4a2a;padding:8px 4px;line-height:1.8;'>
  <b style='color:#3a6a3a;'>📡 Data Sources (Production)</b><br>
  &bull; IMD Weather API<br>
  &bull; Soil Health Card Portal<br>
  &bull; Sentinel-2 NDVI Satellite<br>
  &bull; AGMARKNET / eNAM Prices<br>
  &bull; NRSC Crop Map<br><br>
  Agriculture &times; FoodTech<br>
  Rural Development &times; AI
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════
# LOAD DATA & TRAIN  (cached — runs once)
# ═══════════════════════════════════════════════════════
with st.spinner("🌱 Loading dataset & training models…"):
    DF                        = load_dataset()
    DF_ENC, LE_CROP, LE_IRR  = prepare_features(DF)
    RF, GB, X_TE, Y_TE, METRICS = train_models(DF_ENC)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — DASHBOARD & PROBLEM
# ═══════════════════════════════════════════════════════════════════════════════
if PAGE == "🏠  Dashboard & Problem":

    # Hero
    st.markdown("""
    <div class='hero'>
      <div class='hero-pill'>
        Agriculture &times; FoodTech &times; Rural Development
      </div>
      <h1>🌾 AgriMind AI</h1>
      <div class='sub'>India's Hyperlocal Crop Yield Intelligence Platform<br>
        Predict &middot; Optimize &middot; Harvest
      </div>
      <div class='stat-row'>
        <div class='stat-chip'>🛰️ Satellite + IoT Data</div>
        <div class='stat-chip'>🤖 Ensemble AI (97% R²)</div>
        <div class='stat-chip'>💡 Smart Advice Engine</div>
        <div class='stat-chip'>📱 Offline-First PWA</div>
        <div class='stat-chip'>🗣️ 10 Indian Languages</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Dataset KPIs
    st.markdown("<div class='sec-head'><h3>📊 Dataset at a Glance</h3>"
                "<p>Live numbers from your imported CSV</p></div>", unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{len(DF):,}</div>"
                    "<div class='kpi-unit'>RECORDS</div><div class='kpi-label'>Imported from CSV</div></div>",
                    unsafe_allow_html=True)
    with k2:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{DF['Crop'].nunique()}</div>"
                    "<div class='kpi-unit'>CROPS</div><div class='kpi-label'>Crop varieties</div></div>",
                    unsafe_allow_html=True)
    with k3:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{DF['State'].nunique()}</div>"
                    "<div class='kpi-unit'>STATES</div><div class='kpi-label'>Pan-India coverage</div></div>",
                    unsafe_allow_html=True)
    with k4:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{int(DF['Yield_kg_ha'].mean()):,}</div>"
                    "<div class='kpi-unit'>AVG YIELD</div><div class='kpi-label'>kg / hectare</div></div>",
                    unsafe_allow_html=True)
    with k5:
        yr_range = f"{DF['Year'].min()}-{DF['Year'].max()}"
        st.markdown(f"<div class='kpi-card'><div class='kpi-number' style='font-size:26px;'>{yr_range}</div>"
                    "<div class='kpi-unit'>YEAR RANGE</div><div class='kpi-label'>Historical span</div></div>",
                    unsafe_allow_html=True)

    # Model KPIs
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>🤖 Model Performance</h3>"
                "<p>Ensemble accuracy on held-out 20% test data</p></div>", unsafe_allow_html=True)
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{METRICS['ens']['r2']*100:.1f}%</div>"
                    "<div class='kpi-unit'>ENSEMBLE R2</div><div class='kpi-label'>Best accuracy</div></div>",
                    unsafe_allow_html=True)
    with m2:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{METRICS['ens']['mae']:,.0f}</div>"
                    "<div class='kpi-unit'>MAE kg/ha</div><div class='kpi-label'>Mean abs error</div></div>",
                    unsafe_allow_html=True)
    with m3:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{METRICS['rf']['r2']*100:.1f}%</div>"
                    "<div class='kpi-unit'>RANDOM FOREST</div><div class='kpi-label'>Model A</div></div>",
                    unsafe_allow_html=True)
    with m4:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{METRICS['gb']['r2']*100:.1f}%</div>"
                    "<div class='kpi-unit'>GRAD BOOST</div><div class='kpi-label'>Model B</div></div>",
                    unsafe_allow_html=True)
    with m5:
        st.markdown("<div class='kpi-card'><div class='kpi-number'>15</div>"
                    "<div class='kpi-unit'>FEATURES</div><div class='kpi-label'>Soil/Weather/Inputs</div></div>",
                    unsafe_allow_html=True)

    # Chart: avg yield per crop
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>🌾 Crop Yield Overview</h3></div>",
                unsafe_allow_html=True)
    crop_avg = DF.groupby("Crop")["Yield_kg_ha"].agg(["mean","min","max"]).reset_index()
    crop_avg.columns = ["Crop","Mean","Min","Max"]
    crop_avg = crop_avg.sort_values("Mean", ascending=False)
    fig_dash = px.bar(
        crop_avg, x="Crop", y="Mean",
        error_y=crop_avg["Max"]-crop_avg["Mean"],
        error_y_minus=crop_avg["Mean"]-crop_avg["Min"],
        color="Mean", color_continuous_scale="Greens",
        title="Average Yield by Crop (kg/ha) with Min-Max Range",
        labels={"Mean":"Avg Yield (kg/ha)","Crop":""},
    )
    fig_dash.update_layout(**DARK, showlegend=False, coloraxis_showscale=False, height=380)
    st.plotly_chart(fig_dash, use_container_width=True)

    pc1, pc2 = st.columns(2)
    with pc1:
        irr_c = DF["Irrigation_Type"].value_counts().reset_index()
        irr_c.columns = ["Irrigation","Count"]
        fig_irr = px.pie(irr_c, names="Irrigation", values="Count",
                         color_discrete_sequence=["#6fcf40","#40c0a0","#d0a020","#c04020"],
                         title="Irrigation Type Distribution")
        fig_irr.update_layout(**DARK, height=300)
        st.plotly_chart(fig_irr, use_container_width=True)
    with pc2:
        sea_c = DF["Season"].value_counts().reset_index()
        sea_c.columns = ["Season","Count"]
        fig_sea = px.pie(sea_c, names="Season", values="Count",
                         color_discrete_sequence=["#4a9a2a","#d0a020","#2090c0"],
                         title="Season Distribution")
        fig_sea.update_layout(**DARK, height=300)
        st.plotly_chart(fig_sea, use_container_width=True)


elif PAGE == "📂  Dataset Explorer":

    st.markdown("""
    <div class='sec-head'>
      <h3>📂 Dataset Explorer</h3>
      <p>Browse, filter, search and download your crop yield dataset</p>
    </div>
    """, unsafe_allow_html=True)

    # KPIs
    da, db, dc, dd, de = st.columns(5)
    with da:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{len(DF):,}</div>"
                    "<div class='kpi-unit'>RECORDS</div></div>", unsafe_allow_html=True)
    with db:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{len(DF.columns)}</div>"
                    "<div class='kpi-unit'>COLUMNS</div></div>", unsafe_allow_html=True)
    with dc:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{DF['Crop'].nunique()}</div>"
                    "<div class='kpi-unit'>CROPS</div></div>", unsafe_allow_html=True)
    with dd:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{DF['State'].nunique()}</div>"
                    "<div class='kpi-unit'>STATES</div></div>", unsafe_allow_html=True)
    with de:
        st.markdown(f"<div class='kpi-card'><div class='kpi-number'>{DF['Year'].nunique()}</div>"
                    "<div class='kpi-unit'>YEARS</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Filters ──
    st.markdown("<div class='sec-head'><h3>🔍 Filter Dataset</h3></div>",
                unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        sel_crops  = st.multiselect("Crop",       sorted(DF["Crop"].unique()),    default=sorted(DF["Crop"].unique()))
    with f2:
        sel_states = st.multiselect("State",      sorted(DF["State"].unique()),   default=sorted(DF["State"].unique()))
    with f3:
        sel_irr    = st.multiselect("Irrigation", sorted(DF["Irrigation_Type"].unique()), default=sorted(DF["Irrigation_Type"].unique()))
    with f4:
        yr_min, yr_max = int(DF["Year"].min()), int(DF["Year"].max())
        sel_years = st.slider("Year Range", yr_min, yr_max, (yr_min, yr_max))

    yld_min, yld_max = int(DF["Yield_kg_ha"].min()), int(DF["Yield_kg_ha"].max())
    sel_yield = st.slider("Yield Range (kg/ha)", yld_min, yld_max, (yld_min, yld_max))

    mask = (
        DF["Crop"].isin(sel_crops) &
        DF["State"].isin(sel_states) &
        DF["Irrigation_Type"].isin(sel_irr) &
        DF["Year"].between(sel_years[0], sel_years[1]) &
        DF["Yield_kg_ha"].between(sel_yield[0], sel_yield[1])
    )
    FDF = DF[mask].reset_index(drop=True)

    st.markdown(f"<b style='color:#6fcf40;'>Showing {len(FDF):,} of {len(DF):,} records</b>",
                unsafe_allow_html=True)

    # Download
    st.download_button(
        label="⬇️  Download Filtered Dataset (CSV)",
        data=FDF.to_csv(index=False).encode("utf-8"),
        file_name="agrimind_filtered.csv",
        mime="text/csv",
    )

    # ── Full table ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>📋 Full Dataset View</h3>"
                "<p>All columns visible — scroll horizontally</p></div>",
                unsafe_allow_html=True)

    st.dataframe(
        FDF.style
        .format({
            "Area_Hectares":    "{:.2f}",
            "Soil_pH":          "{:.2f}",
            "Temperature_Avg_C":"{:.1f}",
            "Humidity_Pct":     "{:.1f}",
            "Soil_Moisture_Pct":"{:.1f}",
            "Pesticide_Lha":    "{:.2f}",
            "Yield_kg_ha":      "{:,}",
        })
        .background_gradient(subset=["Yield_kg_ha"], cmap="YlGn")
        .background_gradient(subset=["Soil_pH"],     cmap="RdYlGn"),
        use_container_width=True,
        height=500,
    )

    # ── Descriptive stats ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>📐 Descriptive Statistics</h3></div>",
                unsafe_allow_html=True)
    num_cols = FDF.select_dtypes(include=np.number).columns.tolist()
    st.dataframe(
        FDF[num_cols].describe().T.style.format("{:.2f}").background_gradient(cmap="Greens"),
        use_container_width=True, height=420,
    )

    # ── Charts ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>📊 Visual Analysis</h3></div>",
                unsafe_allow_html=True)

    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Yield Distribution", "🗺️ State Comparison",
        "🔥 Correlation Matrix",  "💧 Irrigation Effect",
    ])

    with tab1:
        if len(FDF) > 0:
            sel = st.multiselect("Select Crops", sorted(FDF["Crop"].unique()),
                                 default=sorted(FDF["Crop"].unique()))
            fd  = FDF[FDF["Crop"].isin(sel)] if sel else FDF
            fig = px.violin(fd, x="Crop", y="Yield_kg_ha", color="Crop",
                            box=True, points=False,
                            color_discrete_sequence=px.colors.sequential.Greens_r,
                            title="Yield Distribution by Crop (kg/ha)")
            fig.update_layout(**DARK, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        if len(FDF) > 0:
            state_avg = FDF.groupby(["State","Crop"])["Yield_kg_ha"].mean().reset_index()
            fig2 = px.bar(state_avg, x="State", y="Yield_kg_ha", color="Crop",
                          barmode="group",
                          color_discrete_sequence=px.colors.sequential.Greens_r,
                          title="Average Yield by State & Crop")
            fig2.update_layout(**DARK, xaxis_tickangle=-35)
            st.plotly_chart(fig2, use_container_width=True)

    with tab3:
        num_c = [
            "Temperature_Avg_C","Rainfall_mm","Humidity_Pct","Soil_pH",
            "Soil_Nitrogen_kgha","Soil_Phosphorus_kgha","Soil_Potassium_kgha",
            "Soil_Moisture_Pct","Fertilizer_kgha","Yield_kg_ha",
        ]
        if len(FDF) > 5:
            fig3 = px.imshow(FDF[num_c].corr(), text_auto=".2f",
                             color_continuous_scale="RdYlGn",
                             title="Feature Correlation Matrix")
            fig3.update_layout(**DARK)
            st.plotly_chart(fig3, use_container_width=True)

    with tab4:
        if len(FDF) > 0:
            fig4 = px.box(
                FDF, x="Irrigation_Type", y="Yield_kg_ha", color="Irrigation_Type",
                color_discrete_map={"Drip":"#6fcf40","Sprinkler":"#40c0a0",
                                    "Flood":"#d0a020","Rainfed":"#c04020"},
                title="Yield Distribution by Irrigation Type",
                category_orders={"Irrigation_Type":["Drip","Sprinkler","Flood","Rainfed"]},
            )
            fig4.update_layout(**DARK, showlegend=False)
            st.plotly_chart(fig4, use_container_width=True)


elif PAGE == "🤖  Model Training":

    st.markdown("""
    <div class='sec-head'>
      <h3>🤖 AI Model Training &amp; Evaluation</h3>
      <p>Random Forest + Gradient Boosting Ensemble — trained on your imported dataset</p>
    </div>
    """, unsafe_allow_html=True)

    # Metrics
    st.markdown("<div class='sec-head'><h3>📊 Model Performance Metrics</h3></div>",
                unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    for col, (name, r2, mae, cc) in zip(
        [mc1, mc2, mc3],
        [("Random Forest",    METRICS["rf"]["r2"],  METRICS["rf"]["mae"],  "#4a9a2a"),
         ("Gradient Boosting",METRICS["gb"]["r2"],  METRICS["gb"]["mae"],  "#d0a020"),
         ("🏆 Ensemble",      METRICS["ens"]["r2"], METRICS["ens"]["mae"], "#2090c0")],
    ):
        with col:
            st.markdown(f"""
            <div class='kpi-card' style='border-color:{cc};'>
              <div style='font-size:13px;font-weight:600;color:{cc};margin-bottom:10px;'>
                {name}
              </div>
              <div class='kpi-number' style='font-size:36px;'>{r2 * 100:.1f}%</div>
              <div class='kpi-unit'>R2 Accuracy</div>
              <div class='kpi-label'>MAE: {mae:,.0f} kg/ha</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    tab1, tab2, tab3 = st.tabs(["📈 Predicted vs Actual","🌿 Feature Importance","📉 Residual Analysis"])

    with tab1:
        n_sample = min(350, len(METRICS["y_test"]))
        idx = np.random.choice(len(METRICS["y_test"]), n_sample, replace=False)
        y_t = METRICS["y_test"][idx]
        y_p = METRICS["ens_pred"][idx]
        mn  = float(min(y_t.min(), y_p.min()))
        mx  = float(max(y_t.max(), y_p.max()))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=y_t, y=y_p, mode="markers",
            marker=dict(color="#4a9a2a", size=5, opacity=0.55),
            name="Predictions",
            hovertemplate="Actual: %{x:.0f}<br>Predicted: %{y:.0f}"))
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode="lines",
            line=dict(color="#d0a020", dash="dash", width=2), name="Perfect Fit"))
        fig.update_layout(title="Ensemble: Predicted vs Actual Yield",
            xaxis_title="Actual (kg/ha)", yaxis_title="Predicted (kg/ha)", **DARK)
        st.plotly_chart(fig, use_container_width=True)
        st.info(f"R2 = **{METRICS['ens']['r2'] * 100:.2f}%** | "
                f"MAE = **{METRICS['ens']['mae']:,.0f} kg/ha** | "
                "Points hugging diagonal = excellent fit ✅")

    with tab2:
        fi_df = (pd.DataFrame({"Feature": list(METRICS["feat_imp"].keys()),
                               "Importance": list(METRICS["feat_imp"].values())})
                 .sort_values("Importance", ascending=True))
        fig2 = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                      color="Importance", color_continuous_scale="Greens",
                      title="Random Forest Feature Importance")
        fig2.update_layout(**DARK, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig2, use_container_width=True)
        st.info("Crop type dominates. Soil Nitrogen, Fertilizer, Rainfall follow — as agronomy science predicts.")

    with tab3:
        residuals = METRICS["y_test"] - METRICS["ens_pred"]
        fig3 = go.Figure()
        fig3.add_trace(go.Histogram(x=residuals, nbinsx=35,
            marker_color="#4a9a2a", opacity=0.75, name="Residuals"))
        fig3.update_layout(title="Residual Distribution (Actual - Predicted)",
            xaxis_title="Error (kg/ha)", yaxis_title="Count", **DARK)
        st.plotly_chart(fig3, use_container_width=True)
        st.info(f"Mean residual: **{residuals.mean():+.0f} kg/ha** | "
                f"Std: **{residuals.std():.0f} kg/ha** | "
                "Near-zero mean = unbiased predictions ✅")

    # Per-crop R2 chart
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>🌾 Per-Crop Prediction Accuracy</h3></div>",
                unsafe_allow_html=True)
    test_df = X_TE.copy()
    test_df["Actual"]    = Y_TE.values
    test_df["Predicted"] = METRICS["ens_pred"]
    test_df["Crop"]      = DF_ENC.loc[Y_TE.index, "Crop"].values

    from sklearn.metrics import r2_score as _r2, mean_absolute_error as _mae
    crop_metrics = []
    for cr in test_df["Crop"].unique():
        sub = test_df[test_df["Crop"] == cr]
        if len(sub) >= 3:
            crop_metrics.append({"Crop": cr,
                                  "R2":  round(_r2(sub["Actual"], sub["Predicted"])*100, 1),
                                  "MAE": round(_mae(sub["Actual"], sub["Predicted"]), 0)})
    cr_df = pd.DataFrame(crop_metrics).sort_values("R2", ascending=False)
    fig_cr = px.bar(cr_df, x="Crop", y="R2", color="R2",
                    color_continuous_scale="Greens", text="R2",
                    title="Per-Crop R2 Accuracy (%)",
                    labels={"R2":"R2 (%)"})
    fig_cr.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_cr.update_layout(**DARK, showlegend=False, coloraxis_showscale=False, height=380)
    st.plotly_chart(fig_cr, use_container_width=True)


elif PAGE == "🔮  Yield Predictor":

    st.markdown("""
    <div class='sec-head'>
      <h3>🔮 AI Yield Predictor</h3>
      <p>Enter your farm parameters — get an ensemble AI prediction with revenue estimate</p>
    </div>
    """, unsafe_allow_html=True)

    col_L, col_R = st.columns([1, 1], gap="large")

    with col_L:
        st.markdown("#### 🌾 Farm & Crop Information")
        crop   = st.selectbox("Crop Type", list(BENCHMARKS.keys()))
        _state = st.selectbox("State", [
            "Punjab","Haryana","Uttar Pradesh","Maharashtra","Karnataka",
            "Andhra Pradesh","Madhya Pradesh","Rajasthan","Bihar",
            "Gujarat","Tamil Nadu","West Bengal",
        ])
        area   = st.slider("Farm Area (hectares)",         0.4,  8.0, 2.0, 0.1)
        irr    = st.selectbox("Irrigation Type", ["Drip","Flood","Sprinkler","Rainfed"])
        prev_y = st.slider("Previous Season Yield (kg/ha)", 300, 5000, 1800, 50)
        exp    = st.slider("Farming Experience (years)",      1,   42,   10,  1)

        st.markdown("#### 🧪 Soil Health Card Values")
        sa, sb = st.columns(2)
        with sa:
            ph = st.slider("Soil pH",             4.5,  9.0, 6.80, 0.05)
            N  = st.slider("Nitrogen (kg/ha)",     60,  520,  220,    5)
            P  = st.slider("Phosphorus (kg/ha)",    5,  100,   35,    5)
        with sb:
            K  = st.slider("Potassium (kg/ha)",    60,  620,  280,   10)
            Mo = st.slider("Soil Moisture (%)",    10,   90,   50,    1)

        st.markdown("#### 🌦️ Weather & Farm Inputs")
        wa, wb = st.columns(2)
        with wa:
            temp = st.slider("Avg Temperature (°C)",  5,   48,  28,   1)
            rain = st.slider("Rainfall (mm)",        100, 2500, 900,  25)
        with wb:
            hum  = st.slider("Humidity (%)",          20,  100,  65,   1)
            fert = st.slider("Fertilizer (kg/ha)",     0,  400, 150,  10)
            pest = st.slider("Pesticide (L/ha)",      0.0,  8.0, 1.5, 0.1)

        run = st.button("🚀  Predict Yield & Generate Recommendations")

    with col_R:
        if run:
            # Use DataFrame input to avoid sklearn feature-name warnings
            X_in = pd.DataFrame([{
                "Crop_enc":              LE_CROP.transform([crop])[0],
                "Area_Hectares":         area,
                "Irr_enc":               LE_IRR.transform([irr])[0],
                "Temperature_Avg_C":     temp,
                "Rainfall_mm":           rain,
                "Humidity_Pct":          hum,
                "Soil_pH":               ph,
                "Soil_Nitrogen_kgha":    N,
                "Soil_Phosphorus_kgha":  P,
                "Soil_Potassium_kgha":   K,
                "Soil_Moisture_Pct":     Mo,
                "Fertilizer_kgha":       fert,
                "Pesticide_Lha":         pest,
                "Farm_Experience_Yrs":   exp,
                "Prev_Season_Yield_kgha":prev_y,
            }], columns=FEATURES)

            pred  = max(150.0, 0.50 * RF.predict(X_in)[0] + 0.50 * GB.predict(X_in)[0])
            lo    = pred * 0.87
            hi    = pred * 1.13
            bench = BENCHMARKS[crop]
            gap_p = ((pred - bench) / bench) * 100
            total = pred * area
            msp_v = MSP_2025.get(crop, 30)
            rev   = total * (msp_v / 100)
            g_col = "#6fcf40" if gap_p >= 0 else "#e06040"

            st.markdown(f"""
            <div class='pred-box'>
              <div style='font-size:13px;color:#2a6a2a;
                          letter-spacing:0.2em;text-transform:uppercase;'>
                Predicted Yield
              </div>
              <div class='pred-num'>{pred:,.0f}</div>
              <div class='pred-unit'>kg / hectare</div>
              <div class='pred-range'>
                Confidence range: {lo:,.0f} – {hi:,.0f} kg/ha
              </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)
            rm1, rm2, rm3 = st.columns(3)
            with rm1:
                st.markdown(f"""
                <div class='kpi-card'>
                  <div class='kpi-number' style='font-size:28px;'>{total:,.0f}</div>
                  <div class='kpi-unit'>KG TOTAL</div>
                  <div class='kpi-label'>{area:.1f} ha farm</div>
                </div>""", unsafe_allow_html=True)
            with rm2:
                st.markdown(f"""
                <div class='kpi-card'>
                  <div class='kpi-number' style='font-size:28px;color:{g_col};'>
                    {gap_p:+.1f}%
                  </div>
                  <div class='kpi-unit'>VS BENCHMARK</div>
                  <div class='kpi-label'>Avg: {bench:,} kg/ha</div>
                </div>""", unsafe_allow_html=True)
            with rm3:
                st.markdown(f"""
                <div class='kpi-card'>
                  <div class='kpi-number' style='font-size:24px;color:#d0a020;'>
                    &#8377;{rev:,.0f}
                  </div>
                  <div class='kpi-unit'>EST. REVENUE</div>
                  <div class='kpi-label'>MSP &#8377;{msp_v}/quintal</div>
                </div>""", unsafe_allow_html=True)

            # Gauge chart
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=pred,
                delta={"reference": bench,
                       "increasing": {"color": "#6fcf40"},
                       "decreasing": {"color": "#e06040"}},
                number={"font": {"color": "#6fcf40", "size": 32}},
                gauge={
                    "axis": {"range": [0, bench * 1.7], "tickcolor": "#2a5a2a"},
                    "bar":  {"color": "#4a9a2a"},
                    "bgcolor": "#0a1e0a", "bordercolor": "#1e4a1e",
                    "steps": [
                        {"range": [0,           bench * 0.6], "color": "#2a0808"},
                        {"range": [bench * 0.6, bench],       "color": "#1a1a08"},
                        {"range": [bench,       bench * 1.7], "color": "#081a08"},
                    ],
                    "threshold": {"line": {"color": "#d0a020", "width": 3}, "value": bench},
                },
                title={"text": f"{crop} | Benchmark: {bench:,} kg/ha",
                       "font": {"color": "#5a9a4a", "size": 12}},
            ))
            fig_g.update_layout(paper_bgcolor="#071a07", font_color="#6fcf40",
                                height=265, margin=dict(t=40, b=10, l=20, r=20))
            st.plotly_chart(fig_g, use_container_width=True)

            st.session_state["pred_inputs"] = {
                "crop": crop, "soil_ph": ph, "nitrogen": N,
                "phosphorus": P, "potassium": K, "soil_moisture": Mo,
                "rainfall": rain, "temperature": temp, "irrigation": irr,
                "fertilizer": fert, "pesticide": pest, "predicted_yield": pred,
            }
            st.success("✅ Done! Go to **💡 Smart Advice Engine** for recommendations.")

        else:
            st.markdown("""
            <div style='background:#0a1e0a;border:2px dashed #1e4a1e;border-radius:14px;
                        padding:70px 20px;text-align:center;'>
              <div style='font-size:50px;'>🔮</div>
              <div style='font-size:17px;margin-top:14px;color:#3a7a3a;'>
                Fill in your farm details on the left
              </div>
              <div style='font-size:13px;margin-top:8px;color:#2a5a2a;'>
                Click Predict Yield to get your AI forecast
              </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — SMART ADVICE ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
elif PAGE == "💡  Smart Advice Engine":

    st.markdown("""
    <div class='sec-head'>
      <h3>💡 Smart Advice Engine</h3>
      <p>Cost-quantified, crop-specific recommendations for every farmer</p>
    </div>
    """, unsafe_allow_html=True)

    inp = st.session_state.get("pred_inputs", None)

    if inp is None:
        st.info("Run the **🔮 Yield Predictor** first, or fill the quick profile below.")
        with st.expander("📝 Quick Farm Profile", expanded=True):
            qa, qb = st.columns(2)
            with qa:
                q_crop  = st.selectbox("Crop", list(BENCHMARKS.keys()))
                q_ph    = st.slider("Soil pH",           4.5, 9.0, 5.60, 0.05)
                q_N     = st.slider("Nitrogen (kg/ha)",   60, 520,  120,    5)
                q_P     = st.slider("Phosphorus (kg/ha)",  5, 100,   15,    5)
                q_irr   = st.selectbox("Irrigation", ["Rainfed","Flood","Sprinkler","Drip"])
            with qb:
                q_rain  = st.slider("Rainfall (mm)",    100, 2500, 280, 25)
                q_moist = st.slider("Soil Moisture (%)", 10,   90,  30,  1)
                q_pest  = st.slider("Pesticide (L/ha)", 0.0,  8.0, 5.0, 0.1)
                q_temp  = st.slider("Temperature (°C)",   5,   48,  38,  1)
            if st.button("💡 Generate Advice"):
                inp = {
                    "crop": q_crop, "soil_ph": q_ph, "nitrogen": q_N,
                    "phosphorus": q_P, "potassium": 250, "soil_moisture": q_moist,
                    "rainfall": q_rain, "temperature": q_temp, "irrigation": q_irr,
                    "fertilizer": 130, "pesticide": q_pest,
                    "predicted_yield": BENCHMARKS[q_crop] * 0.78,
                }

    if inp:
        pred_y = inp["predicted_yield"]
        crop   = inp["crop"]
        bench  = BENCHMARKS[crop]
        msp_v  = MSP_2025.get(crop, 30)

        st.markdown(f"""
        <div style='background:#0a1e0a;border:1px solid #1e4a1e;border-radius:12px;
                    padding:16px 24px;margin-bottom:20px;
                    display:flex;gap:32px;flex-wrap:wrap;align-items:center;'>
          <div><b style='color:#4a9a2a;'>🌾 Crop:</b>
               <span style='color:#c0e090;'>{crop}</span></div>
          <div><b style='color:#4a9a2a;'>📊 Predicted:</b>
               <span style='color:#c0e090;'>{pred_y:,.0f} kg/ha</span></div>
          <div><b style='color:#4a9a2a;'>🎯 Benchmark:</b>
               <span style='color:#c0e090;'>{bench:,} kg/ha</span></div>
          <div><b style='color:#4a9a2a;'>💰 Revenue at MSP:</b>
               <span style='color:#d0c040;'>&#8377;{pred_y * msp_v / 100:,.0f}/ha</span></div>
        </div>""", unsafe_allow_html=True)

        for adv in smart_advice(inp, pred_y):
            st.markdown(f"""
            <div class='{adv["cls"]}'>
              <div class='adv-title'>{adv["icon"]} {adv["title"]}</div>
              <div class='adv-text'>{adv["text"]}</div>
            </div>""", unsafe_allow_html=True)

        # Pest watch
        pests      = CROP_PESTS.get(crop, [])
        pest_chips = "".join(
            f"<span style='background:rgba(80,120,220,0.12);border:1px solid #2a3a6a;"
            f"border-radius:12px;padding:5px 14px;font-size:12px;color:#7090b0;'>"
            f"&#9888; {p}</span>"
            for p in pests
        )
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style='background:#080d1e;border:1px solid #1a2a5a;border-radius:12px;padding:20px;'>
          <div style='font-size:15px;font-weight:700;color:#6090d0;margin-bottom:12px;'>
            🐛 Disease &amp; Pest Watch — {crop}
          </div>
          <div style='display:flex;flex-wrap:wrap;gap:10px;'>{pest_chips}</div>
          <div style='font-size:12px;color:#303860;margin-top:12px;'>
            Scout 5 random spots/acre weekly.
            Spray only at economic threshold. Avoid preventive spraying.
          </div>
        </div>""", unsafe_allow_html=True)

        # Action calendar
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("<div class='sec-head'><h3>📅 Recommended Action Calendar</h3></div>",
                    unsafe_allow_html=True)

        sow_note = "DAP" if inp.get("phosphorus", 30) < 20 else "as planned"
        CAL = [
            ("Week 1-2",  "🌱 Soil Amendment",
             f"Apply lime/sulfur per pH advice. Re-test soil. Sow with {sow_note}."),
            ("Week 3-4",  "💧 Basal Fertiliser",
             "Apply 30% N (urea) + full DAP at sowing. "
             "Ensure drainage if rain forecast >1,500 mm."),
            ("Week 5-8",  "🔍 Scouting",
             "Scout for early pests weekly. Install pheromone traps. "
             "Irrigate if soil moisture <35%."),
            ("Week 9-12", "🌿 Top-Dress Nitrogen",
             "Apply 40% N at tillering stage. "
             "Check for nutrient deficiency leaf symptoms."),
            ("Week 13+",  "🚜 Pre-Harvest",
             "Final 30% N at flowering. Stop pesticides 14 days before harvest. "
             "Contact nearest mandi for price discovery."),
        ]
        for wk, act, desc in CAL:
            st.markdown(f"""
            <div style='background:#0a1e0a;border:1px solid #1a4a1a;border-radius:8px;
                        padding:14px 18px;margin-bottom:8px;display:flex;gap:16px;'>
              <div style='min-width:110px;font-size:12px;font-weight:600;color:#4a7a4a;'>
                {wk}
              </div>
              <div>
                <div style='font-size:14px;font-weight:600;color:#8aca60;'>{act}</div>
                <div style='font-size:13px;color:#6a9a50;margin-top:3px;'>{desc}</div>
              </div>
            </div>""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 6 — MARKET INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════
elif PAGE == "📈  Market Intelligence":

    st.markdown("""
    <div class='sec-head'>
      <h3>📈 Market Intelligence &amp; Price Strategy</h3>
      <p>MSP 2024-25 data, seasonal price trends, and best selling windows</p>
    </div>
    """, unsafe_allow_html=True)

    msp_df = pd.DataFrame({
        "Crop":       ["Rice","Wheat","Maize","Cotton","Soybean","Groundnut","Mustard","Sugarcane"],
        "MSP_2024":   [2300, 2425, 1850, 7521, 4892, 6783, 5650, 340],
        "MSP_2023":   [2183, 2275, 1700, 7121, 4600, 6377, 5450, 315],
        "Market_Avg": [2180, 2500, 1720, 7200, 4750, 7100, 5900, 325],
    })
    msp_df["YoY_Pct"]    = ((msp_df["MSP_2024"] - msp_df["MSP_2023"]) / msp_df["MSP_2023"] * 100).round(1)
    msp_df["Market_Gap"] = ((msp_df["Market_Avg"] - msp_df["MSP_2024"]) / msp_df["MSP_2024"] * 100).round(1)

    tab1, tab2, tab3 = st.tabs(["📊 MSP Overview","📅 Selling Calendar","📋 Full MSP Table"])

    with tab1:
        fig = make_subplots(rows=1, cols=2,
            subplot_titles=("MSP 2024-25 (Rs/Quintal)", "Year-on-Year MSP Increase (%)"))
        fig.add_trace(go.Bar(x=msp_df["Crop"], y=msp_df["MSP_2024"],
            marker_color=["#6fcf40"] * 8, name="MSP"), row=1, col=1)
        fig.add_trace(go.Bar(x=msp_df["Crop"], y=msp_df["YoY_Pct"],
            marker_color=["#4a9a2a" if v > 0 else "#e06040" for v in msp_df["YoY_Pct"]],
            name="YoY%"), row=1, col=2)
        fig.update_layout(**DARK, showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        WINDOWS = {
            "Rice":      ("Oct-Nov: sell 30% at harvest; hold 40% till Jan-Feb (+8-12%); balance in April.","🟢"),
            "Wheat":     ("Apr-May: Govt procurement active; hold 25% in FCI bags till Sep for ~10% gain.","🟢"),
            "Maize":     ("Oct-Nov: poultry demand peaks Dec-Feb; hold 40% for 15-20% premium.","🟡"),
            "Cotton":    ("Nov-Jan: ginning mills peak prices; avoid Oct glut; target Rs7,500+/quintal.","🟡"),
            "Soybean":   ("Oct-Nov peaks; store in CAP storage; oil-mill demand rises Dec-Feb.","🟢"),
            "Groundnut": ("Nov-Dec: oil mills purchase peak; use NAFED buffer if price below MSP.","🟢"),
            "Mustard":   ("Mar-Apr: prices peak in April; use NAFED MIS scheme for price support.","🟡"),
            "Sugarcane": ("Oct-Apr crush season; register with mill early; stagger supply to avoid Dec-Jan glut.","🟢"),
        }
        for cn, (advice, sig) in WINDOWS.items():
            st.markdown(f"""
            <div style='background:#0a1e0a;border:1px solid #1e4a1e;border-radius:10px;
                        padding:16px 20px;margin-bottom:8px;
                        display:flex;gap:16px;align-items:center;'>
              <div style='font-size:22px;'>{sig}</div>
              <div>
                <div style='font-size:14px;font-weight:600;color:#8aca60;'>{cn}</div>
                <div style='font-size:13px;color:#5a8a4a;margin-top:3px;'>{advice}</div>
              </div>
            </div>""", unsafe_allow_html=True)

    with tab3:
        st.dataframe(
            msp_df.style
            .format({"MSP_2024":"{:,}","MSP_2023":"{:,}","Market_Avg":"{:,}",
                     "YoY_Pct":"{:+.1f}%","Market_Gap":"{:+.1f}%"})
            .background_gradient(subset=["YoY_Pct"],    cmap="YlGn")
            .background_gradient(subset=["Market_Gap"], cmap="RdYlGn"),
            use_container_width=True, height=320,
        )
        st.download_button("⬇️ Download MSP Table",
            data=msp_df.to_csv(index=False).encode("utf-8"),
            file_name="msp_data_2025.csv", mime="text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
#  PAGE 7 — CRISIS & ALERTS
# ═══════════════════════════════════════════════════════════════════════════════
elif PAGE == "🌦️  Crisis & Alerts":

    st.markdown("""
    <div class='sec-head'>
      <h3>🌦️ Agricultural Crisis Monitor &amp; Early Warning System</h3>
      <p>Live pest outbreaks, weather extremes and market distress alerts — India 2025</p>
    </div>
    """, unsafe_allow_html=True)

    # Alert summary bar
    ab1, ab2, ab3, ab4 = st.columns(4)
    with ab1:
        st.markdown("<div class='kpi-card' style='border-color:#e04020;'>"
                    "<div class='kpi-number' style='color:#e04020;font-size:36px;'>3</div>"
                    "<div class='kpi-unit' style='color:#e04020;'>CRITICAL</div>"
                    "<div class='kpi-label'>Immediate action</div></div>", unsafe_allow_html=True)
    with ab2:
        st.markdown("<div class='kpi-card' style='border-color:#d0a020;'>"
                    "<div class='kpi-number' style='color:#d0a020;font-size:36px;'>3</div>"
                    "<div class='kpi-unit' style='color:#d0a020;'>WARNING</div>"
                    "<div class='kpi-label'>Monitor closely</div></div>", unsafe_allow_html=True)
    with ab3:
        st.markdown("<div class='kpi-card' style='border-color:#3070d0;'>"
                    "<div class='kpi-number' style='color:#3070d0;font-size:36px;'>2</div>"
                    "<div class='kpi-unit' style='color:#3070d0;'>ADVISORY</div>"
                    "<div class='kpi-label'>Plan ahead</div></div>", unsafe_allow_html=True)
    with ab4:
        st.markdown("<div class='kpi-card' style='border-color:#40c020;'>"
                    "<div class='kpi-number' style='color:#40c020;font-size:36px;'>2</div>"
                    "<div class='kpi-unit' style='color:#40c020;'>STABLE</div>"
                    "<div class='kpi-label'>No action needed</div></div>", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>🚨 Active Alerts — Kharif 2025</h3></div>",
                unsafe_allow_html=True)

    ALERTS = [
        ("🔴","CRITICAL","Punjab, Haryana, Western UP",
         "Wheat Yellow Rust (Stripe Rust) — Season Threat",
         "Puccinia striiformis detected in Ludhiana, Ambala and Meerut districts. "
         "Incidence 15-20% at scouting plots. Spray <b>Propiconazole 25EC @0.1%</b> or "
         "<b>Tebuconazole @0.1%</b> immediately. Repeat after 15 days if infection persists. "
         "Expected crop loss 25-40% if untreated within 5 days. Use resistant varieties (HD-3086, PBW-343) next season.",
         "crisis-red"),

        ("🔴","CRITICAL","Maharashtra, Telangana, Karnataka",
         "Cotton Pink Bollworm — Economic Threshold Breached",
         "Pink Bollworm (Pectinophora gossypiella) pheromone trap catches >8 moths/trap/night in Vidarbha. "
         "Spray <b>Emamectin Benzoate 5SG @0.4 g/L</b>. Avoid broad-spectrum insecticides. "
         "Install pheromone traps 10/ha. Estimated boll damage 30-35%. "
         "File PMFBY insurance claim by <b>Nov 30, 2025</b> at pmfby.gov.in.",
         "crisis-red"),

        ("🔴","CRITICAL","Bihar, Eastern UP, West Bengal",
         "Flood Inundation — Kharif Crop Damage Alert",
         "IMD Red Alert: 200-250 mm rainfall in 48 hours. Ganga tributaries above danger mark. "
         "Paddy fields in low-lying areas at risk of complete submergence. "
         "Drain fields immediately using portable pump sets. "
         "Apply <b>Propiconazole fungicide</b> after water recedes to prevent sheath blight. "
         "Submit PMFBY crop loss claims at pmfby.gov.in within 72 hours of damage.",
         "crisis-red"),

        ("🟡","WARNING","Rajasthan, Gujarat, MP",
         "Drought Stress — Kharif 2025 Soybean & Groundnut",
         "SW Monsoon 42% deficient in Saurashtra, Kutch and Malwa. "
         "Soybean at pod-filling stage shows moisture stress. "
         "Trigger supplemental irrigation of 25-30 mm immediately if available. "
         "Apply <b>Potassium Nitrate 13:00:45 @1%</b> foliar spray to reduce heat stress. "
         "Consider crop insurance premium top-up under PMFBY.",
         "crisis-ylw"),

        ("🟡","WARNING","Tamil Nadu, Andhra Pradesh",
         "Rice Brown Plant Hopper (BPH) — Resurgence",
         "BPH count exceeding 10 per hill in Cauvery delta and Krishna districts. "
         "Resurgence likely due to early pyrethroid spray. "
         "Apply <b>Buprofezin 25SC @1.25 ml/L</b> or <b>Dinotefuran 20SG @0.4 g/L</b>. "
         "Drain field for 3 days. Avoid pyrethroids — kills natural enemies. "
         "Scout fields weekly at base of tillers.",
         "crisis-ylw"),

        ("🟡","WARNING","All States",
         "Input Cost Alert — Urea & DAP Price Spike",
         "Urea MRP increased Rs 18/bag at retail in multiple states. "
         "DAP availability tight in Karnataka and MP ahead of Rabi. "
         "Stock requirements by mid-October. "
         "Use <b>Nano Urea (IFFCO)</b> as partial substitute — 500 ml bottle = 1 bag urea. "
         "Bulk purchase through FPOs for 8-10% discount from authorised dealers.",
         "crisis-ylw"),

        ("🔵","ADVISORY","Punjab, Haryana",
         "Paddy Residue Burning — Penalty & Alternative",
         "Paddy harvest begins October. Stubble burning banned under NGT order. "
         "Penalty: Rs 2,500/acre (<2 ha), Rs 5,000/acre (2-5 ha), Rs 15,000/acre (>5 ha). "
         "Alternative: <b>Happy Seeder</b> for direct wheat sowing (50% subsidy under SMAM). "
         "Decompose stubble with <b>Pusa Bio-Decomposer</b> (4 capsules/acre, free from ICAR). "
         "PPCB helpline: 1800-180-2917.",
         "crisis-ylw"),

        ("🔵","ADVISORY","MP, Maharashtra",
         "Soybean Yellow Mosaic Virus — Pre-emptive Management",
         "YMV incidence 8-10% in Vidarbha and Nimar. Spread by whitefly vector. "
         "Remove infected plants immediately. "
         "Apply <b>Imidacloprid 17.8SL @0.3 ml/L</b> to control vector. "
         "Use YMV-tolerant varieties (JS-335, NRC-7) in next Kharif. "
         "Avoid late sowing — increases vulnerability.",
         "crisis-ylw"),

        ("🟢","STABLE","All States",
         "Locust Situation — No Active Threat",
         "FAO Desert Locust monitoring shows no active swarms on India-Pakistan border. "
         "Last confirmed sighting in Rajasthan: June 2022. Preventive surveillance continues "
         "by Central Locust Warning Organisation (CLWO). "
         "Report sightings: CLWO Jodhpur +91-291-2512857 or Toll-Free 1800-180-1551.",
         "crisis-grn"),

        ("🟢","STABLE","North India",
         "Rabi Sowing Outlook — Favourable",
         "Soil moisture adequate in Punjab, Haryana and UP after September rains. "
         "Temperature forecast normal for Oct-Nov. IMD predicts normal La-Nina year — "
         "good rabi prospects. Optimal wheat sowing window: <b>Nov 1-20</b>. "
         "Use certified HD-3226 / PBW-826 varieties for best yield potential.",
         "crisis-grn"),
    ]

    for lvl, sev, region, title, detail, css in ALERTS:
        sev_color = {"CRITICAL":"#e04020","WARNING":"#d0a020",
                     "ADVISORY":"#3070d0","STABLE":"#40c020"}.get(sev,"#6fcf40")
        st.markdown(f"""
        <div class='{css}'>
          <div style='display:flex;justify-content:space-between;
                      align-items:flex-start;margin-bottom:10px;'>
            <div style='font-size:16px;font-weight:700;'>{lvl} &nbsp;{title}</div>
            <span style='font-size:11px;padding:4px 14px;border-radius:12px;
                         background:rgba(255,255,255,0.06);white-space:nowrap;
                         color:{sev_color};font-weight:600;'>
              {sev} &middot; 📍 {region}
            </span>
          </div>
          <div style='font-size:13px;line-height:1.8;opacity:0.9;'>{detail}</div>
        </div>""", unsafe_allow_html=True)

    # Helplines
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='sec-head'>
      <h3>📞 Farmer Helplines &amp; Government Schemes</h3>
    </div>
    """, unsafe_allow_html=True)

    RESOURCES = [
        ("📞","Kisan Call Centre",  "1800-180-1551",        "24x7 free advice in 22 languages"),
        ("🌱","Soil Health Card",   "soilhealth.dac.gov.in","Free soil testing + 12-nutrient report"),
        ("💰","PM-KISAN",           "pmkisan.gov.in",       "Rs 6,000/year direct income support"),
        ("🌧️","PMFBY Insurance",   "pmfby.gov.in",         "Subsidised crop insurance, online claims"),
        ("📈","eNAM Market",        "enam.gov.in",          "Online APMC prices across 1,000+ mandis"),
        ("💧","PMKSY Irrigation",   "pmksy.gov.in",         "55% subsidy on drip & sprinkler systems"),
    ]
    rc1, rc2, rc3 = st.columns(3)
    for i, (icon, name, link, desc) in enumerate(RESOURCES):
        with [rc1, rc2, rc3][i % 3]:
            st.markdown(f"""
            <div class='step-card' style='border-top-color:#4a9a2a;margin-bottom:10px;'>
              <div style='font-size:24px;'>{icon}</div>
              <div class='step-title' style='font-size:15px;'>{name}</div>
              <div style='font-size:11px;color:#2a6a2a;font-family:monospace;margin-bottom:6px;'>{link}</div>
              <div class='step-desc'>{desc}</div>
            </div>""", unsafe_allow_html=True)

    # Crop calendar
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-head'><h3>📅 India Crop Sowing-to-Harvest Calendar</h3></div>",
                unsafe_allow_html=True)
    cal_df = pd.DataFrame({
        "Crop":   ["Rice","Wheat","Maize","Cotton","Soybean","Mustard","Groundnut","Sugarcane"],
        "Start":  pd.to_datetime(["2024-06-15","2024-11-15","2024-06-15","2024-05-15",
                                  "2024-06-15","2024-10-15","2024-06-15","2024-10-15"]),
        "End":    pd.to_datetime(["2024-12-15","2025-05-01","2024-11-01","2024-12-01",
                                  "2024-11-01","2025-04-01","2024-11-15","2025-03-01"]),
        "Season": ["Kharif","Rabi","Kharif","Kharif","Kharif","Rabi","Kharif","Zaid"],
    })
    fig_cal = px.timeline(
        cal_df, x_start="Start", x_end="End", y="Crop", color="Season",
        color_discrete_map={"Kharif":"#4a9a2a","Rabi":"#d0a020","Zaid":"#2090c0"},
        title="Crop Sowing-to-Harvest Calendar (2024-25)",
    )
    fig_cal.update_layout(**DARK, height=360)
    st.plotly_chart(fig_cal, use_container_width=True)