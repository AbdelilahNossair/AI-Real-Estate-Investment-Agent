"""
Streamlit web application for the Addoha AI Investment Decision Agent.
Run with: streamlit run web_app.py  OR  addoha serve

Pages:
  0. Home             — landing page: company + model overview
  1. Predict          — single project analysis with SHAP waterfall
  2. Batch Analysis   — CSV upload, bulk results
  3. Regional Compare — side-by-side region dashboard
  4. Sensitivity      — "what-if" parameter sweeps
  5. Model Performance— learning curves, confusion matrices, ROC, model comparison
  6. About            — methodology and data sources
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from addoha.config import REGIONS, MODEL_FILES, FIGURES_DIR

MODELS_DIR = Path("models/saved")

# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Addoha AI Investment Agent",
    page_icon="🌅",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Brand theme
# ─────────────────────────────────────────────────────────────────────────────
GOLD        = "#E8A020"
GOLD_LIGHT  = "#FFC84A"
GOLD_PALE   = "#FFF3DC"
CHARCOAL    = "#2D2D2D"
GRAY_DARK   = "#4A4A4A"
GRAY_MID    = "#8A8A8A"
GRAY_LIGHT  = "#F5F5F5"
WHITE       = "#FFFFFF"

REC_COLORS  = {"Pursue": "#2ecc71", "Adjust": GOLD, "Reject": "#e74c3c"}
RISK_COLORS = {"Low":    "#2ecc71", "Medium": GOLD, "High":   "#e74c3c"}

# ─────────────────────────────────────────────────────────────────────────────
# Global CSS
# ─────────────────────────────────────────────────────────────────────────────
def _inject_css():
    st.markdown(f"""
    <style>
    /* ── Fonts & base ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background: {CHARCOAL} !important;
    }}
    [data-testid="stSidebar"] * {{
        color: #EEEEEE !important;
    }}
    [data-testid="stSidebar"] .stRadio label {{
        color: #AAAAAA !important;
        font-size: 0.875rem;
        font-weight: 400;
        padding: 5px 0;
        letter-spacing: 0.01em;
    }}
    [data-testid="stSidebar"] .stRadio div[role="radio"][aria-checked="true"] + label,
    [data-testid="stSidebar"] .stRadio div[data-checked="true"] label {{
        color: {GOLD} !important;
        font-weight: 600;
    }}
    [data-testid="stSidebar"] hr {{
        border-color: #3D3D3D !important;
        margin: 0.75rem 0 !important;
    }}
    [data-testid="stSidebarNav"] {{
        display: none;
    }}

    /* ── Primary buttons (all Streamlit versions) ── */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"],
    button[data-testid="stBaseButton-primaryFormSubmit"],
    .stFormSubmitButton button,
    [data-testid="stFormSubmitButton"] button {{
        background: {GOLD} !important;
        color: {CHARCOAL} !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 4px !important;
        padding: 0.55rem 1.5rem !important;
        letter-spacing: 0.01em;
        transition: background 0.15s;
    }}
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover,
    button[data-testid="stBaseButton-primaryFormSubmit"]:hover,
    [data-testid="stFormSubmitButton"] button:hover {{
        background: {GOLD_LIGHT} !important;
        color: {CHARCOAL} !important;
    }}

    /* ── Secondary buttons ── */
    .stButton > button,
    .stFormSubmitButton > button {{
        border-radius: 4px !important;
    }}

    /* ── Metrics ── */
    [data-testid="stMetricValue"] {{
        color: {CHARCOAL} !important;
        font-weight: 700;
    }}
    [data-testid="stMetricLabel"] {{
        color: {GRAY_MID} !important;
        font-size: 0.78rem;
        font-weight: 500;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }}
    [data-testid="stMetricDelta"] {{
        font-size: 0.8rem;
    }}

    /* ── Section headers ── */
    h1 {{
        color: {CHARCOAL} !important;
        font-weight: 700;
        font-size: 1.6rem !important;
        letter-spacing: -0.02em;
        border-bottom: 2px solid {GOLD};
        padding-bottom: 10px;
        margin-bottom: 0.75rem;
    }}
    h2 {{
        color: {CHARCOAL} !important;
        font-weight: 600;
        letter-spacing: -0.01em;
    }}
    h3 {{
        color: {GRAY_DARK} !important;
        font-weight: 600;
    }}

    /* ── Expanders ── */
    [data-testid="stExpander"] summary {{
        font-weight: 600;
        color: {CHARCOAL};
        font-size: 0.9rem;
        letter-spacing: 0.01em;
    }}
    [data-testid="stExpander"] summary:hover {{
        color: {GOLD} !important;
    }}

    /* ── Info / Success / Warning boxes ── */
    [data-testid="stAlert"][data-baseweb="notification"] {{
        border-radius: 4px;
    }}

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab"] {{
        color: {GRAY_DARK};
        font-weight: 500;
    }}
    .stTabs [aria-selected="true"] {{
        color: {GOLD} !important;
        border-bottom-color: {GOLD} !important;
    }}

    /* ── Divider ── */
    hr {{
        border-top: 1px solid #EBEBEB !important;
    }}

    /* ── Download button ── */
    .stDownloadButton > button {{
        background: {GOLD} !important;
        color: {CHARCOAL} !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 4px !important;
    }}

    /* ── Landing: hero ── */
    .addoha-hero {{
        background: {CHARCOAL};
        padding: 3.5rem 3rem 3rem;
        margin-bottom: 3rem;
    }}
    [data-testid="stMarkdownContainer"] .addoha-hero .hero-eyebrow {{
        color: {GOLD} !important;
    }}
    [data-testid="stMarkdownContainer"] .addoha-hero .hero-title {{
        color: #FFFFFF !important;
    }}
    [data-testid="stMarkdownContainer"] .addoha-hero .hero-subtitle {{
        color: #BBBBBB !important;
    }}
    [data-testid="stMarkdownContainer"] .addoha-hero .hero-stat-num {{
        color: #FFFFFF !important;
    }}
    [data-testid="stMarkdownContainer"] .addoha-hero .hero-stat-label {{
        color: #888888 !important;
    }}

    /* ── Landing: section label ── */
    .section-label {{
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: {GOLD};
        margin-bottom: 0.5rem;
    }}

    /* ── Landing: stat block ── */
    .stat-block {{
        border-top: 2px solid {GOLD};
        padding-top: 1rem;
    }}
    .stat-num {{
        font-size: 2.5rem;
        font-weight: 700;
        color: {CHARCOAL} !important;
        letter-spacing: -0.03em;
        line-height: 1;
    }}
    .stat-label {{
        font-size: 0.82rem;
        font-weight: 600;
        color: {CHARCOAL};
        margin-top: 6px;
    }}
    .stat-sub {{
        font-size: 0.75rem;
        color: {GRAY_MID};
        margin-top: 2px;
    }}

    /* ── Landing: content block ── */
    .content-block {{
        border-top: 1px solid #E8E8E8;
        padding-top: 1.25rem;
        margin-bottom: 0.5rem;
    }}
    .content-block-title {{
        font-size: 1rem;
        font-weight: 600;
        color: {CHARCOAL} !important;
        margin-bottom: 0.6rem;
        letter-spacing: -0.01em;
    }}
    .content-block-body {{
        font-size: 0.875rem;
        color: {GRAY_DARK} !important;
        line-height: 1.7;
    }}

    /* ── Landing: step number ── */
    .step-num {{
        font-size: 0.75rem;
        font-weight: 700;
        color: {GOLD};
        letter-spacing: 0.08em;
        margin-bottom: 0.4rem;
    }}
    .step-title {{
        font-size: 0.9rem;
        font-weight: 600;
        color: {CHARCOAL} !important;
        margin-bottom: 0.35rem;
    }}
    .step-body {{
        font-size: 0.8rem;
        color: {GRAY_MID} !important;
        line-height: 1.55;
    }}

    /* ── Landing: region tag ── */
    .region-tag {{
        display: inline-block;
        border: 1px solid #DCDCDC;
        border-radius: 2px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 500;
        color: {GRAY_DARK} !important;
        margin: 3px 2px;
        letter-spacing: 0.01em;
    }}
    .region-tag-gold {{
        display: inline-block;
        border: 1px solid {GOLD};
        border-radius: 2px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 500;
        color: {CHARCOAL} !important;
        margin: 3px 2px;
    }}

    /* ── Landing: CTA strip ── */
    .cta-strip {{
        border-top: 2px solid {GOLD};
        padding-top: 1.25rem;
        margin-top: 2rem;
    }}

    /* ── Legacy: feature-pill (kept for fallback) ── */
    .feature-pill {{
        display: inline-block;
        border: 1px solid {GOLD};
        border-radius: 2px;
        padding: 3px 10px;
        font-size: 0.78rem;
        font-weight: 500;
        color: {CHARCOAL};
        margin: 3px 2px;
    }}
    </style>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Cached model loading
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models...")
def load_predictor():
    from addoha.inference.predictor import AddohaPredictor
    p = AddohaPredictor(models_dir=MODELS_DIR)
    p._load()
    return p

def models_exist() -> bool:
    return (MODELS_DIR / MODEL_FILES["roi_model"]).exists()

# ─────────────────────────────────────────────────────────────────────────────
# Shared chart helpers
# ─────────────────────────────────────────────────────────────────────────────
def _roi_gauge(roi, projected_roi=None):
    delta_ref = projected_roi if projected_roi is not None else 15
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=roi,
        delta={"reference": delta_ref, "valueformat": ".1f",
               "increasing": {"color": "#2ecc71"}, "decreasing": {"color": "#e74c3c"}},
        title={"text": "Predicted ROI (%)"},
        gauge={
            "axis": {"range": [-40, 80]},
            "bar":  {"color": GOLD},
            "steps": [
                {"range": [-40, 5],  "color": "#fadbd8"},
                {"range": [5,  18],  "color": "#fdebd0"},
                {"range": [18, 80],  "color": "#d5f5e3"},
            ],
            "threshold": {"line": {"color": "red", "width": 3}, "value": 0},
        },
        number={"suffix": "%", "valueformat": ".1f"},
    ))
    fig.update_layout(height=260, margin=dict(t=50, b=0, l=20, r=20),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig

def _radar_chart(scores: dict):
    cats = list(scores.keys())
    vals = list(scores.values())
    fig = go.Figure(go.Scatterpolar(
        r=vals + [vals[0]], theta=cats + [cats[0]],
        fill="toself", fillcolor=f"rgba(232,160,32,0.20)",
        line=dict(color=GOLD, width=2),
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 10])),
        showlegend=False, height=300, margin=dict(t=30, b=30, l=40, r=40),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

def _feature_bar(importances: dict, title="Feature Importances (ROI)"):
    top = dict(list(importances.items())[:14])
    fig = go.Figure(go.Bar(
        x=list(top.values()), y=[k.replace("_", " ").title() for k in top.keys()],
        orientation="h", marker_color=GOLD,
    ))
    fig.update_layout(title=title, height=420, yaxis=dict(autorange="reversed"),
                      margin=dict(t=40, b=20, l=10, r=10),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig

def _shap_bar(shap_values: dict):
    if not shap_values:
        return None
    top = dict(list(shap_values.items())[:12])
    colours = ["#2ecc71" if v > 0 else "#e74c3c" for v in top.values()]
    fig = go.Figure(go.Bar(
        x=list(top.values()),
        y=[k.replace("_", " ").title() for k in top.keys()],
        orientation="h", marker_color=colours,
    ))
    fig.update_layout(
        title="SHAP Values — Impact on Predicted ROI (this project)",
        height=400, yaxis=dict(autorange="reversed"),
        margin=dict(t=40, b=20, l=10, r=10),
        xaxis_title="SHAP value (percentage points)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# Default project input helper
# ─────────────────────────────────────────────────────────────────────────────
def _build_project_form(prefix="", defaults=None):
    """Render a project input form and return the data dict."""
    rdata_keys = list(REGIONS.keys())
    d = defaults or {}

    c1, c2, c3 = st.columns(3)
    with c1:
        name   = st.text_input("Project Name", value=d.get("project_name", "New Project"), key=f"{prefix}name")
        region = st.selectbox("Region", rdata_keys, index=rdata_keys.index(d.get("region", "Casablanca")), key=f"{prefix}region")
        ptype  = st.selectbox("Project Type", ["social", "mid_range", "premium"],
                              format_func=lambda x: x.replace("_", " ").title(), key=f"{prefix}ptype")
    rc = REGIONS[region]
    with c2:
        land  = st.number_input("Land Price (MAD/m²)", 0.0, 50000.0,
                                float(d.get("land_price_per_m2", sum(rc["land_price_range"])//2)), 100.0, key=f"{prefix}land")
        const = st.number_input("Construction Cost (MAD/m²)", 1500.0, 15000.0,
                                float(d.get("construction_cost_per_m2", sum(rc["construction_range"])//2)), 100.0, key=f"{prefix}const")
        sell  = st.number_input("Selling Price (MAD/m²)", 1500.0, 80000.0,
                                float(d.get("expected_selling_price_per_m2", sum(rc["selling_price_range"])//2)), 100.0, key=f"{prefix}sell")
    with c3:
        units = st.number_input("Units", 5, 1000, int(d.get("num_units", 100)), key=f"{prefix}units")
        area  = st.number_input("Total Area (m²)", 500.0, 500000.0, float(d.get("total_area_m2", units * 95)), key=f"{prefix}area")
        dur   = st.slider("Duration (months)", 12, 84, int(d.get("project_duration_months", 24)), key=f"{prefix}dur")
        rate  = st.slider("Financing Rate (%)", 3.0, 15.0,
                          float(d.get("financing_rate", 6.5) * 100 if d.get("financing_rate", 6.5) < 1
                                else d.get("financing_rate", 6.5)), 0.1, key=f"{prefix}rate") / 100.0

    st.divider()
    s1, s2, s3, s4 = st.columns(4)
    demo   = s1.slider("Demographic", 1.0, 10.0, float(d.get("demographic_score", rc["demo_score_mean"])), 0.1, key=f"{prefix}demo")
    infra  = s2.slider("Infrastructure", 1.0, 10.0, float(d.get("infrastructure_score", rc["infra_score_mean"])), 0.1, key=f"{prefix}infra")
    demand = s3.slider("Market Demand", 1.0, 10.0, float(d.get("market_demand_score", rc["demand_score_mean"])), 0.1, key=f"{prefix}demand")
    vel    = s4.slider("Sales Velocity", 1.0, 10.0, float(d.get("sales_velocity_mean", rc["sales_velocity_mean"])), 0.1, key=f"{prefix}vel")

    return {
        "project_name": name, "region": region, "project_type": ptype,
        "land_price_per_m2": land, "construction_cost_per_m2": const,
        "expected_selling_price_per_m2": sell, "num_units": units,
        "total_area_m2": area, "demographic_score": demo,
        "infrastructure_score": infra, "market_demand_score": demand,
        "sales_velocity_score": vel, "financing_rate": rate,
        "project_duration_months": dur,
    }

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────
def _sidebar():
    with st.sidebar:
        # Logo + brand
        try:
            st.image("Addoha.png", width=110)
        except Exception:
            st.markdown(f"<h2 style='color:{GOLD};margin:0'>ADDOHA</h2>", unsafe_allow_html=True)

        st.markdown(f"<p style='color:{GOLD_LIGHT};font-size:0.75rem;letter-spacing:1px;margin-top:4px'>"
                    "AI INVESTMENT AGENT</p>", unsafe_allow_html=True)
        st.divider()

        st.markdown(f"<p style='color:{GOLD};font-size:0.75rem;font-weight:600;letter-spacing:1px;margin-bottom:4px'>"
                    "NAVIGATION</p>", unsafe_allow_html=True)
        page = st.radio(
            "", ["Home", "Predict", "Batch Analysis", "Regional Compare",
                 "Sensitivity", "Model Performance", "About"],
            label_visibility="collapsed",
        )
        st.divider()

        # Model status
        if models_exist():
            st.success("Models loaded ✓")
            meta_path = MODELS_DIR / MODEL_FILES["metadata"]
            if meta_path.exists():
                with open(meta_path) as f:
                    meta = json.load(f)
                st.caption(f"Trained: {meta.get('training_date','N/A')[:10]}")
                m = meta.get("metrics", {})
                if "roi" in m:
                    st.metric("ROI R²", f"{m['roi']['r2']:.3f}")
                if "recommendation" in m:
                    st.metric("Rec F1", f"{m['recommendation']['f1_macro']:.3f}")
        else:
            st.error("Models not found — run training first")

        st.divider()
        st.markdown(f"<p style='color:#666;font-size:0.72rem;text-align:center'>"
                    "© 2026 Groupe Addoha<br>Capstone AI Project</p>", unsafe_allow_html=True)
    return page

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Home (Landing)
# ─────────────────────────────────────────────────────────────────────────────
def page_home():
    # ── Hero ─────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="addoha-hero">
        <div class="hero-eyebrow" style="font-size:0.7rem;font-weight:600;
                    letter-spacing:0.14em;text-transform:uppercase;margin-bottom:14px">
            Groupe Addoha &nbsp;·&nbsp; Capstone AI Project
        </div>
        <div class="hero-title" style="font-size:3rem;font-weight:700;
                    line-height:1.1;letter-spacing:-0.03em;margin-bottom:16px">
            AI Investment<br>Decision Agent
        </div>
        <div class="hero-subtitle" style="font-size:1rem;max-width:520px;
                    line-height:1.65;margin-bottom:2rem;font-weight:300">
            Machine-learning analysis for real estate investment decisions across
            Morocco's 8 key regions. ROI prediction, risk classification, and
            explainable recommendations — in seconds.
        </div>
        <div style="display:flex;gap:1.5rem;flex-wrap:wrap;
                    border-top:1px solid #3D3D3D;padding-top:1.5rem">
            <div>
                <div class="hero-stat-num" style="font-size:1.6rem;font-weight:700;
                            letter-spacing:-0.02em">0.998</div>
                <div class="hero-stat-label" style="font-size:0.72rem;margin-top:2px;
                            letter-spacing:0.04em;text-transform:uppercase">ROI R²</div>
            </div>
            <div style="width:1px;background:#3D3D3D;align-self:stretch"></div>
            <div>
                <div class="hero-stat-num" style="font-size:1.6rem;font-weight:700;
                            letter-spacing:-0.02em">0.957</div>
                <div class="hero-stat-label" style="font-size:0.72rem;margin-top:2px;
                            letter-spacing:0.04em;text-transform:uppercase">Risk F1</div>
            </div>
            <div style="width:1px;background:#3D3D3D;align-self:stretch"></div>
            <div>
                <div class="hero-stat-num" style="font-size:1.6rem;font-weight:700;
                            letter-spacing:-0.02em">0.979</div>
                <div class="hero-stat-label" style="font-size:0.72rem;margin-top:2px;
                            letter-spacing:0.04em;text-transform:uppercase">Rec. Accuracy</div>
            </div>
            <div style="width:1px;background:#3D3D3D;align-self:stretch"></div>
            <div>
                <div class="hero-stat-num" style="font-size:1.6rem;font-weight:700;
                            letter-spacing:-0.02em">8</div>
                <div class="hero-stat-label" style="font-size:0.72rem;margin-top:2px;
                            letter-spacing:0.04em;text-transform:uppercase">Regions</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── About: Addoha + Agent ─────────────────────────────────────────────────
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown(f"""
        <div class="content-block">
            <div class="section-label">The Company</div>
            <div class="content-block-title">About Groupe Addoha</div>
            <div class="content-block-body">
                <strong>Groupe Addoha</strong> is Morocco's leading real estate developer,
                founded in 1988 by Anas Sefrioui. With operations spanning the full spectrum —
                from social housing to premium residences — Addoha has delivered over
                <strong>150,000 housing units</strong> across Morocco and West Africa.
                <br><br>
                Listed on the Casablanca Stock Exchange, the group operates in 8 Moroccan
                regions, addressing the country's chronic housing deficit estimated at
                400,000+ units.
            </div>
        </div>
        """, unsafe_allow_html=True)

    with right:
        st.markdown(f"""
        <div class="content-block">
            <div class="section-label">The Model</div>
            <div class="content-block-title">About the AI Agent</div>
            <div class="content-block-body">
                Four trained ML models analyse any proposed project and deliver four
                outputs simultaneously:
                <br><br>
                <strong>Predicted ROI</strong> — actual return after market shocks<br>
                <strong>Risk Level</strong> — Low / Medium / High classification<br>
                <strong>Time to Profit</strong> — months until break-even<br>
                <strong>Recommendation</strong> — Pursue / Adjust / Reject
                <br><br>
                Every prediction includes SHAP explanations and an auditable
                rule-based decision matrix as a safety guardrail.
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:2.5rem'></div>", unsafe_allow_html=True)

    # ── How it works ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="section-label">Process</div>
    <div style="font-size:1.35rem;font-weight:700;color:{CHARCOAL} !important;
                letter-spacing:-0.02em;margin-bottom:1.25rem">How It Works</div>
    """, unsafe_allow_html=True)

    w1, w2, w3, w4 = st.columns(4, gap="medium")
    steps = [
        ("01", "Input Project",
         "Enter region, costs, units, duration, and market scores."),
        ("02", "Stochastic Simulation",
         "Training data simulates hidden shocks — market cycles, cost overruns, delays."),
        ("03", "ML Inference",
         "XGBoost & LightGBM predict ROI, risk, TTP, and recommendation."),
        ("04", "Explained Decision",
         "SHAP values and rule-based guardrails deliver a transparent recommendation."),
    ]
    for col, (num, title, desc) in zip([w1, w2, w3, w4], steps):
        col.markdown(f"""
        <div style="border-top:2px solid {GOLD};padding-top:0.9rem">
            <div class="step-num">{num}</div>
            <div class="step-title">{title}</div>
            <div class="step-body">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:2.5rem'></div>", unsafe_allow_html=True)

    # ── Regions covered ───────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="section-label">Coverage</div>
    <div style="font-size:1.35rem;font-weight:700;color:{CHARCOAL} !important;
                letter-spacing:-0.02em;margin-bottom:1.25rem">Regions Covered</div>
    """, unsafe_allow_html=True)

    tier_map  = {1: "Tier 1 — Prime", 2: "Tier 2 — Secondary", 3: "Tier 3 — Emerging"}
    tier_desc = {
        "Tier 1 — Prime":     "Highest market depth and liquidity.",
        "Tier 2 — Secondary": "Strong growth potential with moderate risk.",
        "Tier 3 — Emerging":  "Developing markets with lower land costs.",
    }
    tiers = {"Tier 1 — Prime": [], "Tier 2 — Secondary": [], "Tier 3 — Emerging": []}
    for rname, rdata in REGIONS.items():
        key = tier_map.get(rdata.get("market_tier", 3), "Tier 3 — Emerging")
        tiers[key].append(rname)

    tier_cols = st.columns(3, gap="medium")
    for col, (tier_name, regions) in zip(tier_cols, tiers.items()):
        is_prime = "Prime" in tier_name
        tag_class = "region-tag-gold" if is_prime else "region-tag"
        tags = "".join(f'<span class="{tag_class}">{r}</span>' for r in regions)
        col.markdown(f"""
        <div style="border-top:1px solid #E0E0E0;padding-top:0.9rem">
            <div style="font-size:0.7rem;font-weight:600;letter-spacing:0.1em;
                        text-transform:uppercase;color:{''+GOLD if is_prime else GRAY_MID};
                        margin-bottom:4px">{tier_name}</div>
            <div style="font-size:0.78rem;color:{GRAY_MID};margin-bottom:10px">
                {tier_desc[tier_name]}</div>
            <div>{tags}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:2.5rem'></div>", unsafe_allow_html=True)

    # ── Model performance ─────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="section-label">Evaluation</div>
    <div style="font-size:1.35rem;font-weight:700;color:{CHARCOAL} !important;
                letter-spacing:-0.02em;margin-bottom:1.25rem">Model Performance</div>
    """, unsafe_allow_html=True)

    s1, s2, s3, s4 = st.columns(4, gap="medium")
    perf = [
        ("0.998", "ROI R²",        "XGBoost · Regressor"),
        ("0.957", "Risk F1-macro", "LightGBM · Classifier"),
        ("0.982", "TTP R²",        "XGBoost · Regressor"),
        ("0.979", "Rec. Accuracy", "LightGBM · Classifier"),
    ]
    for col, (val, label, sub) in zip([s1, s2, s3, s4], perf):
        col.markdown(f"""
        <div class="stat-block">
            <div class="stat-num">{val}</div>
            <div class="stat-label">{label}</div>
            <div class="stat-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-top:2.5rem'></div>", unsafe_allow_html=True)

    # ── 3-Year Development & Business Timeline ────────────────────────────────
    st.markdown(f"""
    <div class="section-label">Roadmap</div>
    <div style="font-size:1.35rem;font-weight:700;color:{CHARCOAL} !important;
                letter-spacing:-0.02em;margin-bottom:0.4rem">
        3-Year Roadmap &amp; Projected Business Impact
    </div>
    <div style="font-size:0.875rem;color:{GRAY_MID} !important;margin-bottom:2rem">
        Planned AI agent rollout and expected impact on Addoha Group financials (2026 – 2028)
    </div>
    """, unsafe_allow_html=True)

    # Row 1 — year headers
    y0, y1, y2, y3 = st.columns([1, 3, 3, 3], gap="small")
    y0.markdown("")
    for col, (year, tag) in zip([y1, y2, y3],
                                [("2026", "NOW"), ("2027", "YEAR 2"), ("2028", "YEAR 3")]):
        is_now = tag == "NOW"
        badge = (f"&nbsp;<span style='background:{GOLD};color:{CHARCOAL};"
                 f"font-size:0.6rem;font-weight:700;padding:1px 6px;"
                 f"border-radius:2px;vertical-align:middle'>{tag}</span>")
        col.markdown(f"""
        <div style="border-bottom:2px solid {''+GOLD if is_now else '#DCDCDC'};
                    padding-bottom:6px;font-size:0.7rem;font-weight:700;
                    letter-spacing:0.1em;text-transform:uppercase;
                    color:{''+GOLD if is_now else GRAY_MID} !important">
            {year}{badge if is_now else ''}
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='margin-bottom:0.25rem'></div>", unsafe_allow_html=True)

    # Timeline rows
    timeline_rows = [
        # (row label, [col1, col2, col3], is_highlight)
        ("AI Phase", [
            ("Model Ready",
             "8,000-sample stochastic generator built. XGBoost &amp; LightGBM "
             "trained (R²=0.998 ROI, F1=0.957 Risk). Dashboard prototype complete."),
            ("Pilot &amp; Validation",
             "Deploy to Casablanca &amp; Rabat investment committees. "
             "Retrain on real project outcomes. Integrate batch analysis into workflow."),
            ("Full Integration",
             "ERP-connected automated pre-screening on every new land acquisition. "
             "Continuous retraining loop. Sensitivity alerts on market shifts."),
        ], False),
        ("Planned Capex", [
            ("2.1 B MAD",
             "Current allocation — manual due diligence. "
             "Social: 55%, mid-range: 35%, premium: 10%."),
            ("2.3 B MAD",
             "AI screening expected to redirect ~120 M MAD from Reject-flagged "
             "sites to higher-yield Pursue-rated projects."),
            ("2.5 B MAD",
             "Projected capital efficiency gain of ~5% vs. 2026 "
             "through AI-optimised regional allocation mix."),
        ], True),
        ("Target Revenue", [
            ("3.4 B MAD",
             "Baseline — mid-range &amp; social housing pipeline across "
             "Casablanca, Rabat, Tangier."),
            ("3.7 B MAD",
             "Premium segment expected to grow 8%. Marrakech &amp; Agadir "
             "coastal projects projected at 420 M MAD."),
            ("4.1 B MAD",
             "AI-screened pipeline expected to improve project selection. "
             "Gradual recovery in market conditions."),
        ], False),
        ("Target Units", [
            ("6,200 units",
             "Social: 3,800 · Mid-range: 2,000 · Premium: 400."),
            ("6,800 units",
             "Social: 4,100 · Mid-range: 2,200 · Premium: 500."),
            ("7,500 units",
             "Social: 4,400 · Mid-range: 2,500 · Premium: 600."),
        ], False),
        ("Expected Margin", [
            ("5.4 %",
             "Current baseline — manual project screening process."),
            ("6.1 %",
             "AI screening on 100% of pipeline expected to reduce "
             "exposure to high-risk projects by ~10%."),
            ("7.0 %",
             "Projected +1.6 pp margin improvement vs. 2026 through "
             "capital redeployment from Reject to Pursue-rated sites."),
        ], True),
        ("AI Coverage", [
            ("Model Delivered",
             "Dashboard ready for committee evaluation. "
             "No live deployment yet — validation phase begins."),
            ("All 8 Regions",
             "Target: onboard all regional committees. "
             "150+ projects evaluated per year. &lt;2 sec per prediction."),
            ("Autonomous",
             "Goal: automated pre-screening on every land acquisition. "
             "Committee reviews only borderline Adjust cases."),
        ], False),
    ]

    for row_label, cells, highlight in timeline_rows:
        bg = f"background:{GOLD_PALE};" if highlight else ""
        r0, r1, r2, r3 = st.columns([1, 3, 3, 3], gap="small")
        r0.markdown(f"""
        <div style="font-size:0.7rem;font-weight:600;letter-spacing:0.06em;
                    text-transform:uppercase;color:{GRAY_MID} !important;
                    padding-top:1rem;line-height:1.3">{row_label}</div>
        """, unsafe_allow_html=True)
        for col, (title, desc) in zip([r1, r2, r3], cells):
            col.markdown(f"""
            <div style="{bg}border-top:1px solid #E8E8E8;padding:0.75rem 0.75rem 0.75rem 0;
                         margin-top:0.25rem">
                <div style="font-size:0.875rem;font-weight:600;color:{CHARCOAL} !important;
                            margin-bottom:4px">{title}</div>
                <div style="font-size:0.78rem;color:{GRAY_MID} !important;line-height:1.5">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── CTA ───────────────────────────────────────────────────────────────────
    st.markdown(f"""
    <div class="cta-strip">
        <span style="font-size:0.95rem;font-weight:600;color:{CHARCOAL} !important">
            Ready to analyse an investment?
        </span>
        <span style="font-size:0.875rem;color:{GRAY_MID} !important;margin-left:12px">
            Select <strong>Predict</strong> in the sidebar to get started.
        </span>
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Predict
# ─────────────────────────────────────────────────────────────────────────────
def page_predict():
    st.title("Project Investment Analysis")
    st.caption("Enter project parameters. The ML model predicts actual ROI accounting for market uncertainty.")

    if not models_exist():
        st.error("Models not found. Run `addoha generate-data && addoha train` first.")
        return

    predictor = load_predictor()

    with st.form("predict_form"):
        data = _build_project_form(prefix="pred_")
        submitted = st.form_submit_button("Analyse Investment", use_container_width=True, type="primary")

    if not submitted:
        return

    with st.spinner("Running prediction..."):
        try:
            r = predictor.predict(data)
        except Exception as e:
            st.error(f"Validation error: {e}")
            return

    color = REC_COLORS[r.recommendation]
    st.divider()
    st.markdown(f"## Decision: <span style='color:{color};font-size:2rem;font-weight:bold'>"
                f"{r.recommendation}</span> &nbsp; <small>({r.confidence:.0%} confidence)</small>",
                unsafe_allow_html=True)
    st.caption(r.explanation.get("summary", ""))

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Predicted ROI", f"{r.predicted_roi_pct:.1f}%",
              delta=f"{r.roi_gap:+.1f}pp vs projection")
    m2.metric("Projected ROI", f"{r.projected_roi_pct:.1f}%")
    m3.metric("Risk", r.predicted_risk_level)
    m4.metric("Time to Profit", f"{r.predicted_ttp_months} mo")
    m5.metric("Safety Margin", f"{r.safety_margin_pct:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(_roi_gauge(r.predicted_roi_pct, r.projected_roi_pct), use_container_width=True)
    with col2:
        scores = {
            "Market Demand":  data["market_demand_score"],
            "Infrastructure": data["infrastructure_score"],
            "Demographics":   data["demographic_score"],
            "Sales Velocity": data["sales_velocity_score"],
            "Composite": (0.4*data["market_demand_score"] + 0.3*data["infrastructure_score"]
                          + 0.2*data["demographic_score"] + 0.1*data["sales_velocity_score"]),
        }
        st.plotly_chart(_radar_chart(scores), use_container_width=True)

    ra = r.explanation.get("roi_analysis", {})
    if ra:
        with st.expander("ROI Analysis — Predicted vs Projected", expanded=True):
            st.info(ra.get("assessment", ""))

    with st.expander("Financial Summary", expanded=True):
        f1, f2, f3 = st.columns(3)
        f1.metric("Total Investment", f"{r.total_investment_mad:,.0f} MAD")
        f2.metric("Est. Revenue", f"{r.estimated_revenue_mad:,.0f} MAD")
        f3.metric("Break-even", f"{r.break_even_price_per_m2:,.0f} MAD/m²")
        if r.benchmark_roi:
            st.caption(r.explanation.get("benchmark", {}).get("assessment", ""))

    with st.expander("Key Drivers"):
        for d in r.explanation.get("key_drivers", []):
            icon = {"positive": "✅", "neutral": "⚠️", "negative": "❌"}.get(d["impact"], "•")
            st.markdown(f"{icon} **{d['factor']}**: {d['value']} — {d['assessment']}")

    if r.shap_values:
        with st.expander("SHAP Feature Attributions (this project)", expanded=True):
            fig = _shap_bar(r.shap_values)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            for sf in r.explanation.get("shap_top_features", [])[:5]:
                st.caption(f"• {sf['feature']}: {sf['impact']}")

    if r.feature_importances:
        with st.expander("Global Feature Importances"):
            st.plotly_chart(_feature_bar(r.feature_importances), use_container_width=True)

    warns = r.explanation.get("warnings", [])
    if warns:
        with st.expander(f"⚠ Warnings ({len(warns)})", expanded=True):
            for w in warns:
                st.warning(w)
    suggs = r.explanation.get("suggestions", [])
    if suggs:
        with st.expander("💡 Suggestions"):
            for s in suggs:
                st.info(s)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Batch Analysis
# ─────────────────────────────────────────────────────────────────────────────
def page_batch():
    st.title("Batch Project Analysis")
    if not models_exist():
        st.error("Models not found."); return
    predictor = load_predictor()

    uploaded = st.file_uploader("Upload projects CSV", type=["csv"])
    if not uploaded:
        st.info("Required columns: project_name, region, project_type, land_price_per_m2, "
                "construction_cost_per_m2, expected_selling_price_per_m2, num_units, total_area_m2, "
                "demographic_score, infrastructure_score, market_demand_score, sales_velocity_score, "
                "financing_rate, project_duration_months")
        return

    df = pd.read_csv(uploaded)
    st.dataframe(df.head(), use_container_width=True)

    if not st.button("Run Batch Analysis", type="primary"):
        return

    results = []
    bar = st.progress(0)
    for i, row in df.iterrows():
        try:
            r = predictor.predict(row.to_dict())
            results.append({
                "Project": r.project_name, "Recommendation": r.recommendation,
                "Confidence": f"{r.confidence:.0%}",
                "Predicted ROI (%)": r.predicted_roi_pct,
                "Projected ROI (%)": r.projected_roi_pct,
                "ROI Gap (pp)": r.roi_gap,
                "Risk": r.predicted_risk_level,
                "TTP (mo)": r.predicted_ttp_months,
                "Safety Margin (%)": r.safety_margin_pct,
                "Investment (MAD)": r.total_investment_mad,
            })
        except Exception as e:
            results.append({"Project": row.get("project_name", f"Row {i}"), "Error": str(e)})
        bar.progress((i + 1) / len(df))

    out = pd.DataFrame(results)
    st.subheader("Results")
    st.dataframe(out, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        if "Recommendation" in out.columns:
            rc = out["Recommendation"].value_counts().reset_index()
            rc.columns = ["Recommendation", "count"]
            fig = px.pie(rc, values="count", names="Recommendation",
                         color="Recommendation", color_discrete_map=REC_COLORS,
                         title="Recommendations")
            st.plotly_chart(fig, use_container_width=True)
    with c2:
        if "Risk" in out.columns:
            rk = out["Risk"].value_counts().reset_index()
            rk.columns = ["Risk", "count"]
            fig = px.pie(rk, values="count", names="Risk",
                         color="Risk", color_discrete_map=RISK_COLORS, title="Risk Levels")
            st.plotly_chart(fig, use_container_width=True)

    csv = out.to_csv(index=False).encode()
    st.download_button("Download CSV", csv, "batch_results.csv", "text/csv")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Regional Compare
# ─────────────────────────────────────────────────────────────────────────────
def page_regional():
    st.title("Regional Comparison Dashboard")
    st.caption("Compare the same project profile across all 8 Moroccan regions.")

    if not models_exist():
        st.error("Models not found."); return
    predictor = load_predictor()

    st.subheader("Base Project Profile")
    ptype = st.selectbox("Project Type", ["mid_range", "premium", "social"],
                         format_func=lambda x: x.replace("_", " ").title())
    c1, c2, c3, c4 = st.columns(4)
    const = c1.number_input("Construction (MAD/m²)", 2000.0, 12000.0, 5000.0, 100.0)
    units = c2.number_input("Units", 10, 500, 80)
    dur   = c3.number_input("Duration (mo)", 12, 60, 30)
    rate  = c4.number_input("Rate (%)", 3.0, 12.0, 6.5, 0.1) / 100

    if not st.button("Compare All Regions", type="primary"):
        return

    rows = []
    for rname, rc in REGIONS.items():
        land = sum(rc["land_price_range"]) / 2
        sell = sum(rc["selling_price_range"]) / 2
        if ptype == "social":
            land = 100.0
            sell = min(sell, 3500.0)
        area = units * 95
        try:
            r = predictor.predict({
                "project_name": rname, "region": rname, "project_type": ptype,
                "land_price_per_m2": land, "construction_cost_per_m2": const,
                "expected_selling_price_per_m2": sell, "num_units": units,
                "total_area_m2": area,
                "demographic_score": rc["demo_score_mean"],
                "infrastructure_score": rc["infra_score_mean"],
                "market_demand_score": rc["demand_score_mean"],
                "sales_velocity_score": rc["sales_velocity_mean"],
                "financing_rate": rate, "project_duration_months": dur,
            })
            rows.append({
                "Region": rname, "Tier": rc["market_tier"],
                "Recommendation": r.recommendation,
                "Predicted ROI (%)": r.predicted_roi_pct,
                "Risk": r.predicted_risk_level,
                "TTP (mo)": r.predicted_ttp_months,
                "Safety Margin (%)": r.safety_margin_pct,
                "Confidence": r.confidence,
                "Benchmark ROI (%)": r.benchmark_roi or 0,
            })
        except Exception as e:
            rows.append({"Region": rname, "Error": str(e)})

    rdf = pd.DataFrame(rows)
    st.dataframe(rdf, use_container_width=True)

    if "Predicted ROI (%)" in rdf.columns:
        fig = px.bar(rdf.sort_values("Predicted ROI (%)", ascending=True),
                     x="Predicted ROI (%)", y="Region", orientation="h",
                     color="Recommendation", color_discrete_map=REC_COLORS,
                     title="Predicted ROI by Region")
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            fig2 = px.bar(rdf, x="Region", y=["Predicted ROI (%)", "Benchmark ROI (%)"],
                          barmode="group", title="Predicted vs Benchmark ROI")
            st.plotly_chart(fig2, use_container_width=True)
        with c2:
            fig3 = px.scatter(rdf, x="Predicted ROI (%)", y="Safety Margin (%)",
                              color="Recommendation", color_discrete_map=REC_COLORS,
                              text="Region", size="Confidence",
                              title="ROI vs Safety Margin")
            fig3.update_traces(textposition="top center")
            st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Sensitivity Analysis
# ─────────────────────────────────────────────────────────────────────────────
def page_sensitivity():
    st.title("Sensitivity Analysis")
    st.caption("Sweep one parameter while holding others fixed to see how the prediction changes.")

    if not models_exist():
        st.error("Models not found."); return
    predictor = load_predictor()

    st.subheader("Base Project")
    with st.form("sens_form"):
        base = _build_project_form(prefix="sens_")
        param = st.selectbox("Parameter to sweep", [
            "land_price_per_m2", "construction_cost_per_m2",
            "expected_selling_price_per_m2", "financing_rate",
            "market_demand_score", "sales_velocity_score",
            "project_duration_months", "num_units",
        ])
        c1, c2, c3 = st.columns(3)
        lo  = c1.number_input("Sweep from", value=float(base[param]) * 0.5)
        hi  = c2.number_input("Sweep to",   value=float(base[param]) * 1.5)
        pts = c3.number_input("Points", 5, 30, 12)
        submitted = st.form_submit_button("Run Sensitivity", use_container_width=True, type="primary")

    if not submitted:
        return

    sweep_vals = np.linspace(lo, hi, int(pts))
    rows = []
    bar = st.progress(0)
    for i, v in enumerate(sweep_vals):
        trial = base.copy()
        trial[param] = int(v) if param in ("project_duration_months", "num_units") else float(v)
        try:
            r = predictor.predict(trial)
            rows.append({
                param: v,
                "Predicted ROI (%)": r.predicted_roi_pct,
                "Projected ROI (%)": r.projected_roi_pct,
                "Risk": r.predicted_risk_level,
                "Recommendation": r.recommendation,
                "TTP (mo)": r.predicted_ttp_months,
                "Safety Margin (%)": r.safety_margin_pct,
            })
        except Exception:
            pass
        bar.progress((i + 1) / len(sweep_vals))

    sdf = pd.DataFrame(rows)
    if sdf.empty:
        st.warning("All parameter values failed validation."); return

    label = param.replace("_", " ").title()

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sdf[param], y=sdf["Predicted ROI (%)"],
                                 mode="lines+markers", name="Predicted ROI",
                                 line=dict(color=GOLD, width=2)))
        fig.add_trace(go.Scatter(x=sdf[param], y=sdf["Projected ROI (%)"],
                                 mode="lines+markers", name="Projected ROI",
                                 line=dict(dash="dash", color=GRAY_MID)))
        fig.add_hline(y=0, line_dash="dot", line_color="red", annotation_text="Break-even")
        fig.update_layout(title=f"ROI vs {label}", xaxis_title=label, yaxis_title="ROI (%)",
                          height=400, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig2 = px.scatter(sdf, x=param, y="Predicted ROI (%)", color="Recommendation",
                          color_discrete_map=REC_COLORS, title=f"Recommendation Zones vs {label}",
                          height=400)
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(sdf, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: Model Performance
# ─────────────────────────────────────────────────────────────────────────────
def page_performance():
    st.title("Model Performance & Evaluation")

    meta_path = MODELS_DIR / MODEL_FILES["metadata"]
    if not meta_path.exists():
        st.error("No training metadata. Run `addoha train` first."); return

    with open(meta_path) as f:
        metadata = json.load(f)

    st.caption(f"Trained: {metadata.get('training_date','N/A')[:19]} | "
               f"Train: {metadata.get('n_train','?')} | Test: {metadata.get('n_test','?')} | "
               f"Features: {metadata.get('n_features','?')}")

    metrics = metadata.get("metrics", {})
    stats   = metadata.get("data_stats", {})

    c1, c2, c3, c4 = st.columns(4)
    if "roi" in metrics:
        c1.metric("ROI R²",   f"{metrics['roi']['r2']:.4f}")
        c1.metric("ROI MAE",  f"{metrics['roi']['mae']:.2f}%")
        c1.metric("ROI RMSE", f"{metrics['roi'].get('rmse','?')}")
    if "risk" in metrics:
        c2.metric("Risk F1",  f"{metrics['risk']['f1_macro']:.4f}")
        c2.metric("Risk Acc", f"{metrics['risk']['accuracy']:.4f}")
    if "ttp" in metrics:
        c3.metric("TTP MAE",  f"{metrics['ttp']['mae']:.1f} mo")
        c3.metric("TTP R²",   f"{metrics['ttp']['r2']:.4f}")
    if "recommendation" in metrics:
        c4.metric("Rec F1",   f"{metrics['recommendation']['f1_macro']:.4f}")
        c4.metric("Rec Acc",  f"{metrics['recommendation']['accuracy']:.4f}")

    if stats:
        st.info(f"**Data:** Actual ROI mean = {stats.get('actual_roi_mean','?')}% | "
                f"Projected ROI mean = {stats.get('projected_roi_mean','?')}% | "
                f"Actual ROI std = {stats.get('actual_roi_std','?')}%")

    cmp_path = MODELS_DIR / MODEL_FILES["model_comparison"]
    if cmp_path.exists():
        with st.expander("Model Architecture Comparison", expanded=True):
            cmp = pd.read_csv(cmp_path)
            for target in cmp["target"].unique():
                st.markdown(f"**{target}**")
                sub = cmp[cmp["target"] == target].drop(columns=["target"])
                st.dataframe(sub.set_index("model"), use_container_width=True)

    figures_sections = {
        "Confusion Matrices": FIGURES_DIR / "confusion_matrices",
        "ROC Curves":         FIGURES_DIR / "roc_curves",
        "Learning Curves":    FIGURES_DIR / "learning_curves",
        "SHAP Analysis":      FIGURES_DIR / "shap",
        "Prediction Scatter": FIGURES_DIR,
    }

    for section_name, fdir in figures_sections.items():
        pngs = sorted(fdir.glob("*.png")) if fdir.exists() else []
        if not pngs:
            continue
        with st.expander(section_name, expanded=(section_name == "SHAP Analysis")):
            cols = st.columns(min(len(pngs), 2))
            for i, png in enumerate(pngs):
                if section_name == "Prediction Scatter" and "scatter" not in png.name:
                    continue
                cols[i % len(cols)].image(str(png), caption=png.stem.replace("_", " ").title(),
                                          use_container_width=True)

    if "class_distribution" in metadata:
        with st.expander("Training Data Distribution"):
            cd = metadata["class_distribution"]
            c1, c2 = st.columns(2)
            with c1:
                rec_df = pd.DataFrame(list(cd.get("recommendation", {}).items()), columns=["Label", "Count"])
                if not rec_df.empty:
                    fig = px.bar(rec_df, x="Label", y="Count", color="Label",
                                 color_discrete_map=REC_COLORS, title="Recommendations")
                    st.plotly_chart(fig, use_container_width=True)
            with c2:
                risk_df = pd.DataFrame(list(cd.get("risk_level", {}).items()), columns=["Label", "Count"])
                if not risk_df.empty:
                    fig = px.bar(risk_df, x="Label", y="Count", color="Label",
                                 color_discrete_map=RISK_COLORS, title="Risk Levels")
                    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE: About
# ─────────────────────────────────────────────────────────────────────────────
def page_about():
    st.title("About the Addoha AI Investment Agent")

    st.markdown(f"""
    <div class="addoha-card">
        <h3 style="color:{GOLD};margin-top:0">Overview</h3>
        <p style="color:{GRAY_DARK};line-height:1.7">
            The <strong>Addoha AI Investment Decision Agent</strong> is a machine-learning system
            that supports real estate investment decisions across 8 Moroccan regions. It predicts
            actual project outcomes — ROI, risk, time-to-profit, and recommendation — using
            stochastically generated training data that mimics real-world market uncertainty.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("## How It Works")
    st.markdown("""
### 1. Stochastic Lifecycle Simulation (Training Data)
Training data is generated by simulating the **full project lifecycle** with hidden
random variables that the model cannot observe:

| Hidden Variable | What It Simulates |
|---|---|
| Market Cycle | Boom / Stable / Downturn affecting prices and absorption |
| Cost Overrun | Lognormal construction cost increase |
| Regulatory Delay | Region-dependent permit delays |
| Competition | Reduces effective absorption |
| Buyer Sentiment | General market confidence |
| Interest Rate Drift | Rate changes during construction |

The model sees only **observable features** (costs, scores, region) and must predict
**actual outcomes** after all hidden shocks.

### 2. ML-First Architecture
- **Primary:** ML models predict ROI, risk, TTP, and recommendation
- **Guardrails:** Rule-based decision matrix overrides only on extreme inconsistency
- **Explanation:** SHAP values show which features drove each prediction

### 3. Moroccan Market Anchoring
All data is calibrated to real sources:
- **Bank Al-Maghrib** — interest rates (key rate 2.75%, commercial 4.5–7.5%)
- **HCP** — population, urbanization (37M people, 64% urban)
- **BKAM/ANHRT** — real estate price indices
- **Law 18-00** — social housing: 250,000 MAD cap, TVA exemption, free land
- **FNBTP** — construction cost benchmarks

### 4. Models

| Target | Algorithm | Tuning |
|---|---|---|
| ROI (%) | XGBoost | RandomizedSearchCV |
| Risk Level | LightGBM | RandomizedSearchCV |
| Time to Profit | XGBoost | RandomizedSearchCV |
| Recommendation | LightGBM | RandomizedSearchCV |

All models are compared against RF, Gradient Boosting, and Decision Tree baselines.

### 5. Social Housing Incentives
The system models real government programmes:
- TVA exemption (16.7% construction cost saving)
- Al Omrane subsidised land (0–200 MAD/m²)
- IS tax reduction (50%)
- Registration fee reduction (1.5% vs 4%)
    """)

    st.divider()
    st.markdown(f"<p style='color:{GRAY_MID};font-size:0.85rem;text-align:center'>"
                "Addoha Capstone Project — AI Decision Support for Real Estate Investment</p>",
                unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
_inject_css()
page = _sidebar()

pages = {
    "Home":              page_home,
    "Predict":           page_predict,
    "Batch Analysis":    page_batch,
    "Regional Compare":  page_regional,
    "Sensitivity":       page_sensitivity,
    "Model Performance": page_performance,
    "About":             page_about,
}
pages.get(page, page_home)()
