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
    initial_sidebar_state="auto",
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

    /* ── Sliders — filled track ── */
    [data-baseweb="slider"] div[class*="Track"] > div:first-child,
    .stSlider [data-baseweb="slider"] div[class*="sliderFilledTrack"],
    .stSlider div[role="progressbar"] {{
        background: {GOLD} !important;
    }}

    /* ── Sliders — thumb (single element only) ── */
    .stSlider [role="slider"] {{
        width: 14px !important;
        height: 14px !important;
        background: {GOLD} !important;
        border: 2px solid #FFFFFF !important;
        border-radius: 50% !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.20) !important;
        outline: none !important;
    }}
    .stSlider [role="slider"]:focus {{
        box-shadow: 0 0 0 3px rgba(232,160,32,0.30) !important;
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

    /* ── Responsive / Mobile ── */
    @media (max-width: 768px) {{
        /* Reduce main content padding */
        .main .block-container {{
            padding-left: 0.75rem !important;
            padding-right: 0.75rem !important;
            padding-top: 1rem !important;
            max-width: 100% !important;
        }}

        /* Sidebar auto-hide on mobile */
        [data-testid="stSidebar"] {{
            min-width: 0 !important;
        }}

        /* Stack all Streamlit columns on mobile */
        [data-testid="stHorizontalBlock"] {{
            flex-wrap: wrap !important;
        }}
        [data-testid="stHorizontalBlock"] > [data-testid="column"] {{
            min-width: 100% !important;
            flex: 1 1 100% !important;
        }}

        /* Hero section adjustments */
        .hero-outer {{
            padding: 2.5rem 1.25rem 2rem !important;
        }}
        .hero-title {{
            font-size: clamp(1.9rem, 8vw, 3.75rem) !important;
            letter-spacing: -0.03em !important;
        }}
        .hero-subtitle {{
            font-size: 0.875rem !important;
        }}

        /* Hero stats row — wrap into 2×2 grid on phones */
        .hero-stats-row {{
            width: 100% !important;
            flex-wrap: wrap !important;
        }}
        .hero-stat-cell {{
            flex: 1 1 calc(50% - 1px) !important;
            padding: 0.85rem 1rem !important;
            border-right: none !important;
        }}

        /* CTA strip */
        .cta-strip-inner {{
            flex-direction: column !important;
            align-items: flex-start !important;
            gap: 1.25rem !important;
        }}
        .cta-strip-kpis {{
            width: 100% !important;
            justify-content: flex-start !important;
            gap: 1.5rem !important;
        }}

        /* Company facts grid — 1 column */
        .company-facts-grid {{
            grid-template-columns: 1fr 1fr !important;
        }}

        /* Section headings */
        h1 {{
            font-size: 1.35rem !important;
        }}

        /* Metric cards */
        [data-testid="stMetricValue"] {{
            font-size: 1.1rem !important;
        }}

        /* Plotly charts — prevent overflow */
        .js-plotly-plot {{
            max-width: 100% !important;
        }}

        /* Sliders full-width */
        .stSlider {{
            width: 100% !important;
        }}

        /* Number inputs */
        .stNumberInput {{
            width: 100% !important;
        }}

        /* Tabs scroll on mobile */
        .stTabs [data-baseweb="tab-list"] {{
            overflow-x: auto !important;
            flex-wrap: nowrap !important;
            -webkit-overflow-scrolling: touch !important;
        }}

        /* Expander padding */
        [data-testid="stExpander"] > div[data-testid="stExpanderDetails"] {{
            padding: 0.5rem !important;
        }}

        /* Form submit button full-width on mobile */
        .stFormSubmitButton > button,
        .stButton > button {{
            width: 100% !important;
        }}

        /* Select boxes full-width */
        .stSelectbox {{
            width: 100% !important;
        }}

        /* Inputs padding touch-friendly */
        .stTextInput input,
        .stNumberInput input,
        .stSelectbox select {{
            min-height: 2.5rem !important;
            font-size: 1rem !important;
        }}

        /* Predict page: metrics row spacing */
        [data-testid="stMetric"] {{
            padding: 0.5rem 0 !important;
        }}

        /* Scrollable gauge chart container */
        .js-plotly-plot .plotly {{
            overflow: hidden !important;
        }}
    }}

    @media (max-width: 480px) {{
        /* Very small phones: stats become 1 column */
        .hero-stat-cell {{
            flex: 1 1 100% !important;
        }}
        /* Company facts 1 column */
        .company-facts-grid {{
            grid-template-columns: 1fr !important;
        }}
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
    # ── Hero (full-bleed dark panel) ──────────────────────────────────────────
    hero_stats_html = ""
    for i, (v, lbl) in enumerate([
        ("0.998", "ROI R²"), ("0.957", "Risk F1"),
        ("0.982", "TTP R²"), ("8,000", "Training Samples"),
    ]):
        br = "border-right:1px solid #2A2A2A;" if i < 3 else ""
        hero_stats_html += (
            f'<div class="hero-stat-cell" style="padding:1.1rem 1.75rem;{br}background:#1C1C1C">'
            f'<div style="font-size:1.75rem;font-weight:800;color:#FFFFFF;'
            f'letter-spacing:-0.04em;line-height:1">{v}</div>'
            f'<div style="font-size:0.62rem;font-weight:600;letter-spacing:0.1em;'
            f'text-transform:uppercase;color:#555;margin-top:5px">{lbl}</div>'
            f'</div>'
        )

    st.markdown(f"""
    <div class="hero-outer" style="background:#141414;padding:4.5rem 3rem 4rem;
                border-bottom:3px solid {GOLD};">
        <div style="display:inline-flex;align-items:center;gap:8px;
                    background:rgba(232,160,32,0.10);
                    border:1px solid rgba(232,160,32,0.25);
                    border-radius:2px;padding:5px 14px;margin-bottom:36px;
                    flex-wrap:wrap">
            <span style="width:5px;height:5px;background:{GOLD};border-radius:50%;
                         display:inline-block;flex-shrink:0"></span>
            <span style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                         text-transform:uppercase;color:{GOLD}">
                Groupe Addoha &nbsp;·&nbsp; AI Capstone Project &nbsp;·&nbsp; 2026
            </span>
        </div>
        <div class="hero-title" style="font-size:clamp(2rem,6vw,3.75rem);font-weight:800;color:#FFFFFF;
                    line-height:1.05;letter-spacing:-0.04em;margin-bottom:1.25rem">
            AI Investment<br>
            <span style="color:{GOLD}">Decision Agent</span>
        </div>
        <div class="hero-subtitle" style="font-size:clamp(0.875rem,2vw,1rem);font-weight:300;
                    color:#909090;line-height:1.75;
                    max-width:560px;margin-bottom:2.5rem">
            End-to-end machine learning for Moroccan real estate investment analysis.
            Predict ROI, classify risk, estimate time-to-profit, and get explainable
            Pursue&nbsp;/&nbsp;Adjust&nbsp;/&nbsp;Reject recommendations — in under 2 seconds.
        </div>
        <div class="hero-stats-row" style="display:flex;border:1px solid #2A2A2A;border-radius:3px;
                    overflow:hidden;width:fit-content;max-width:100%">
            {hero_stats_html}
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── Company + Agent ────────────────────────────────────────────────────────
    lc, rc = st.columns(2, gap="large")

    company_facts_html = ""
    for v, lbl in [
        ("150,000+", "Units Delivered"),
        ("8", "Moroccan Regions"),
        ("400,000+", "Housing Deficit (units)"),
        ("38 yrs", "Market Experience"),
    ]:
        company_facts_html += (
            f'<div style="background:#FFFFFF;padding:1rem 1.1rem">'
            f'<div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};'
            f'letter-spacing:-0.02em;line-height:1">{v}</div>'
            f'<div style="font-size:0.72rem;color:{GRAY_MID};margin-top:4px;font-weight:500">{lbl}</div>'
            f'</div>'
        )

    with lc:
        st.markdown(f"""
        <div style="border-left:3px solid {GOLD};padding-left:1.25rem;margin-bottom:1.75rem">
            <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                        text-transform:uppercase;color:{GOLD};margin-bottom:8px">The Company</div>
            <div style="font-size:1.2rem;font-weight:700;color:{CHARCOAL};
                        letter-spacing:-0.02em;margin-bottom:0.9rem">Groupe Addoha</div>
            <div style="font-size:0.875rem;color:{GRAY_DARK};line-height:1.8">
                Morocco's leading real estate developer, founded in 1988 by Anas Sefrioui.
                Listed on the Casablanca Stock Exchange, Addoha covers the full housing
                spectrum — from government-subsidised social units to premium residences —
                addressing a housing deficit exceeding 400,000 units nationwide.
            </div>
        </div>
        <div class="company-facts-grid" style="display:grid;grid-template-columns:1fr 1fr;gap:1px;
                    background:#E8E8E8;border:1px solid #E8E8E8;
                    border-radius:4px;overflow:hidden">
            {company_facts_html}
        </div>
        """, unsafe_allow_html=True)

    output_rows_html = ""
    for icon, label, desc in [
        ("▸", "Predicted ROI", "Actual return after hidden market shocks — cycles, overruns, delays"),
        ("▸", "Risk Level", "Low / Medium / High classification via LightGBM"),
        ("▸", "Time to Profit", "Months until break-even via XGBoost regression"),
        ("▸", "Recommendation", "Pursue / Adjust / Reject with confidence score"),
    ]:
        output_rows_html += (
            f'<div style="display:flex;gap:0.9rem;padding:0.85rem 0;'
            f'border-bottom:1px solid #F2F2F2">'
            f'<div style="color:{GOLD};font-size:0.85rem;flex-shrink:0;padding-top:2px">{icon}</div>'
            f'<div>'
            f'<div style="font-size:0.875rem;font-weight:600;color:{CHARCOAL};'
            f'letter-spacing:-0.01em;margin-bottom:2px">{label}</div>'
            f'<div style="font-size:0.78rem;color:{GRAY_MID};line-height:1.5">{desc}</div>'
            f'</div></div>'
        )

    with rc:
        st.markdown(f"""
        <div style="border-left:3px solid #E0E0E0;padding-left:1.25rem">
            <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                        text-transform:uppercase;color:{GOLD};margin-bottom:8px">The Model</div>
            <div style="font-size:1.2rem;font-weight:700;color:{CHARCOAL};
                        letter-spacing:-0.02em;margin-bottom:0.25rem">4 Simultaneous Outputs</div>
            <div style="font-size:0.8rem;color:{GRAY_MID};margin-bottom:0.75rem">
                Every analysis delivers a complete investment picture.</div>
            {output_rows_html}
        </div>
        <div style="margin-top:1.25rem;padding:1rem 1.25rem;
                    background:#F8F8F8;border-left:3px solid {CHARCOAL};
                    font-size:0.8rem;color:{GRAY_DARK};line-height:1.65">
            <strong>SHAP explainability</strong> on every prediction. Auditable
            rule-based guardrails as safety net.
            <span style="color:{GOLD};font-weight:600"> Zero black-box decisions.</span>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── How It Works ───────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="border-top:1px solid #EBEBEB;padding-top:2.5rem;margin-bottom:1.75rem">
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:{GOLD};margin-bottom:8px">Process</div>
        <div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};
                    letter-spacing:-0.02em">How It Works</div>
    </div>
    """, unsafe_allow_html=True)

    w1, w2, w3, w4 = st.columns(4, gap="medium")
    steps = [
        ("01", "Input Project",       "Region, costs, units, duration, and market quality scores."),
        ("02", "Feature Engineering", "13 raw inputs expanded to 26 via financial ratio computation."),
        ("03", "ML Inference",        "XGBoost & LightGBM produce all 4 targets in parallel."),
        ("04", "Explained Output",    "SHAP attribution + decision matrix guardrails yield the verdict."),
    ]
    for col, (num, title, desc) in zip([w1, w2, w3, w4], steps):
        col.markdown(f"""
        <div>
            <div style="font-size:2.75rem;font-weight:800;color:#EFEFEF;
                        letter-spacing:-0.05em;line-height:1;margin-bottom:0.4rem">{num}</div>
            <div style="border-top:2px solid {GOLD};padding-top:0.75rem">
                <div style="font-size:0.9rem;font-weight:700;color:{CHARCOAL};
                            letter-spacing:-0.01em;margin-bottom:0.4rem">{title}</div>
                <div style="font-size:0.78rem;color:{GRAY_MID};line-height:1.65">{desc}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── Technical Specifications ───────────────────────────────────────────────
    st.markdown(f"""
    <div style="border-top:1px solid #EBEBEB;padding-top:2.5rem;margin-bottom:1.75rem">
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:{GOLD};margin-bottom:8px">Architecture</div>
        <div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};
                    letter-spacing:-0.02em">Technical Specifications</div>
    </div>
    """, unsafe_allow_html=True)

    tc1, tc2, tc3 = st.columns(3, gap="medium")
    specs = [
        ("Data Engine", [
            ("8,000 samples",  "Stochastic lifecycle simulation"),
            ("6 hidden vars",  "Cycles, overruns, delays, competition, sentiment, rates"),
            ("26 features",    "13 raw + 13 engineered financial ratios"),
        ]),
        ("ML Models", [
            ("XGBoost 2.0+",  "ROI regression — R² = 0.998, MAE = 1.27%"),
            ("LightGBM 4.3+", "Risk & Recommendation — F1 = 0.957"),
            ("SHAP",          "TreeExplainer for per-prediction attribution"),
        ]),
        ("Coverage", [
            ("8 regions",  "Casa · Rabat · Marrakech · Tangier · Agadir · Fes · Meknes · Oujda"),
            ("3 types",    "Social housing · Mid-range · Premium"),
            ("<2 seconds", "End-to-end prediction latency"),
        ]),
    ]
    for col, (heading, items) in zip([tc1, tc2, tc3], specs):
        rows_html = "".join([
            f'<div style="display:flex;gap:0.75rem;padding:0.65rem 0;border-bottom:1px solid #F2F2F2">'
            f'<div style="font-size:0.78rem;font-weight:700;color:{CHARCOAL};'
            f'min-width:88px;flex-shrink:0">{k}</div>'
            f'<div style="font-size:0.76rem;color:{GRAY_MID};line-height:1.5">{v}</div>'
            f'</div>'
            for k, v in items
        ])
        col.markdown(f"""
        <div style="border:1px solid #E8E8E8;border-radius:4px;overflow:hidden">
            <div style="background:{CHARCOAL};padding:0.8rem 1rem">
                <div style="font-size:0.72rem;font-weight:700;letter-spacing:0.07em;
                            text-transform:uppercase;color:#FFFFFF">{heading}</div>
            </div>
            <div style="padding:0.25rem 1rem 0.5rem">{rows_html}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── Model Performance ──────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="border-top:1px solid #EBEBEB;padding-top:2.5rem;margin-bottom:1.75rem">
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:{GOLD};margin-bottom:8px">Evaluation</div>
        <div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};
                    letter-spacing:-0.02em">Model Performance</div>
    </div>
    """, unsafe_allow_html=True)

    p1, p2, p3, p4 = st.columns(4, gap="medium")
    perf_cards = [
        ("0.998", "ROI R²",        "XGBoost",  "Regressor"),
        ("0.957", "Risk F1-macro", "LightGBM", "Classifier"),
        ("0.982", "TTP R²",        "XGBoost",  "Regressor"),
        ("97.9%", "Rec. Accuracy", "LightGBM", "Classifier"),
    ]
    for col, (val, label, model, mtype) in zip([p1, p2, p3, p4], perf_cards):
        col.markdown(f"""
        <div style="background:{CHARCOAL};border-radius:4px;padding:1.5rem 1.25rem;
                    position:relative;overflow:hidden">
            <div style="position:absolute;top:0;left:0;right:0;height:3px;
                        background:{GOLD}"></div>
            <div style="font-size:2.2rem;font-weight:800;color:#FFFFFF;
                        letter-spacing:-0.04em;line-height:1;margin-bottom:0.5rem">{val}</div>
            <div style="font-size:0.82rem;font-weight:600;color:#CCCCCC;
                        margin-bottom:0.75rem">{label}</div>
            <div style="display:flex;gap:6px;align-items:center">
                <span style="font-size:0.65rem;font-weight:700;letter-spacing:0.06em;
                             text-transform:uppercase;color:#888">{model}</span>
                <span style="width:3px;height:3px;background:#444;
                             border-radius:50%;display:inline-block"></span>
                <span style="font-size:0.65rem;color:#666">{mtype}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── Regions Covered ────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="border-top:1px solid #EBEBEB;padding-top:2.5rem;margin-bottom:1.75rem">
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:{GOLD};margin-bottom:8px">Coverage</div>
        <div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};
                    letter-spacing:-0.02em">8 Moroccan Regions</div>
    </div>
    """, unsafe_allow_html=True)

    tier_meta = {
        3: ("TIER 1 — PRIME",      GOLD,     "Highest market depth and liquidity"),
        2: ("TIER 2 — SECONDARY",  GRAY_MID, "Strong growth potential, moderate risk"),
        1: ("TIER 3 — EMERGING",   "#BBBBBB","Developing markets with lower land costs"),
    }
    tiers: dict = {3: [], 2: [], 1: []}
    for rname, rdata in REGIONS.items():
        tiers[rdata.get("market_tier", 1)].append(rname)

    r_cols = st.columns(3, gap="medium")
    for col, tier_num in zip(r_cols, [3, 2, 1]):
        tier_label, tier_color, tier_desc = tier_meta[tier_num]
        chip_border = GOLD if tier_num == 3 else "#D8D8D8"
        chip_color  = CHARCOAL if tier_num == 3 else GRAY_DARK
        chips = "".join([
            f'<span style="display:inline-block;border:1px solid {chip_border};'
            f'color:{chip_color};font-size:0.78rem;font-weight:500;'
            f'padding:4px 12px;border-radius:2px;margin:3px 3px 3px 0;'
            f'letter-spacing:0.01em">{r}</span>'
            for r in tiers[tier_num]
        ])
        col.markdown(f"""
        <div style="padding:1.25rem;border:1px solid #EBEBEB;border-radius:4px">
            <div style="font-size:0.62rem;font-weight:700;letter-spacing:0.1em;
                        text-transform:uppercase;color:{tier_color};
                        margin-bottom:4px">{tier_label}</div>
            <div style="font-size:0.75rem;color:{GRAY_MID};margin-bottom:12px">{tier_desc}</div>
            <div>{chips}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height:2.5rem'></div>", unsafe_allow_html=True)

    # ── 3-Year Roadmap ─────────────────────────────────────────────────────────
    st.markdown(f"""
    <div style="border-top:1px solid #EBEBEB;padding-top:2.5rem">
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.12em;
                    text-transform:uppercase;color:{GOLD};margin-bottom:8px">Roadmap</div>
        <div style="font-size:1.4rem;font-weight:700;color:{CHARCOAL};
                    letter-spacing:-0.02em;margin-bottom:0.4rem">
            3-Year Business Impact
        </div>
        <div style="font-size:0.85rem;color:{GRAY_MID};margin-bottom:2rem">
            AI rollout and projected financial impact for Addoha Group (2026&nbsp;–&nbsp;2028)
        </div>
    </div>
    """, unsafe_allow_html=True)

    yh0, yh1, yh2, yh3 = st.columns([1.2, 3, 3, 3], gap="small")
    yh0.markdown("")
    for col, (year, tag, is_now) in zip(
        [yh1, yh2, yh3],
        [("2026", "NOW", True), ("2027", "YEAR 2", False), ("2028", "YEAR 3", False)],
    ):
        badge = (
            f"&nbsp;<span style='background:{GOLD};color:{CHARCOAL};font-size:0.58rem;"
            f"font-weight:700;padding:2px 7px;border-radius:2px'>{tag}</span>"
            if is_now else ""
        )
        col.markdown(f"""
        <div style="border-bottom:2px solid {''+GOLD if is_now else '#DCDCDC'};
                    padding-bottom:8px;font-size:0.68rem;font-weight:700;
                    letter-spacing:0.1em;text-transform:uppercase;
                    color:{''+GOLD if is_now else GRAY_MID}">
            {year}{badge}
        </div>
        """, unsafe_allow_html=True)

    timeline_rows = [
        ("AI Phase", [
            ("Model Ready",
             "8,000-sample generator. XGBoost & LightGBM trained "
             "(R²=0.998 ROI, F1=0.957 Risk). Dashboard delivered."),
            ("Pilot & Validation",
             "Deploy to Casablanca & Rabat committees. Retrain on real project outcomes. "
             "Batch screening integrated into workflow."),
            ("Full Integration",
             "ERP-connected pre-screening on every land acquisition. "
             "Autonomous retraining loop across all 8 regions."),
        ], False),
        ("Capex (est.)", [
            ("~60 M MAD",
             "FY 2024 actual (IFRS). WIP portfolio: 15.6 B MAD. "
             "Manual due diligence — no AI screening yet."),
            ("~70 M MAD",
             "AI redirects capital from Reject-flagged sites. "
             "Higher-yield Pursue projects in Casablanca & Rabat prioritised."),
            ("~80 M MAD",
             "Full AI-assisted allocation. ~5% efficiency gain "
             "through optimised regional mix and faster site approval."),
        ], True),
        ("Revenue", [
            ("2.59 B MAD",
             "FY 2024 actual (IFRS) — +21.6% vs 2023. "
             "Strong recovery driven by mid-range delivery acceleration."),
            ("~2.85 B MAD",
             "Projected +10% organic growth. AI screening begins "
             "improving pipeline quality from Q3 2026 onwards."),
            ("~3.15 B MAD",
             "AI-assisted project selection expected to improve "
             "conversion rate. Premium segment contribution grows."),
        ], False),
        ("Net Income (Group)", [
            ("274 M MAD",
             "FY 2024 actual (IFRS) — +57% vs 2023. "
             "Net margin 10.6% (vs 8.2% in 2023, 2.7% in 2022)."),
            ("~300 M MAD",
             "Projected margin stable at ~10.5%. AI avoids "
             "~2–3 underperforming projects, preserving net income."),
            ("~340 M MAD",
             "AI margin uplift of +0.5–0.8 pp through avoided losses "
             "and capital redeployment to higher-ROI sites."),
        ], False),
        ("Net Margin", [
            ("10.6%",
             "FY 2024 actual (IFRS). Significant improvement from "
             "2.7% (2022) → 8.2% (2023) → 10.6% (2024)."),
            ("~10.5%",
             "Margin maintained. AI coverage at pilot stage — "
             "partial impact on project selection quality."),
            ("~11.0–11.5%",
             "+0.5–0.9 pp vs 2026. Capital redeployed from Reject "
             "to Pursue-rated projects drives margin improvement."),
        ], True),
    ]

    st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)
    for row_label, cells, highlight in timeline_rows:
        bg = f"background:{GOLD_PALE};" if highlight else "background:#FFFFFF;"
        r0, r1, r2, r3 = st.columns([1.2, 3, 3, 3], gap="small")
        r0.markdown(f"""
        <div style="font-size:0.63rem;font-weight:700;letter-spacing:0.08em;
                    text-transform:uppercase;color:{GRAY_MID};
                    padding-top:1.1rem;line-height:1.4">{row_label}</div>
        """, unsafe_allow_html=True)
        for col, (title, desc) in zip([r1, r2, r3], cells):
            col.markdown(f"""
            <div style="{bg}border-top:1px solid #E8E8E8;
                         padding:0.8rem 0.9rem 0.8rem 0.75rem;margin-top:0.2rem">
                <div style="font-size:0.9rem;font-weight:700;color:{CHARCOAL};
                            margin-bottom:3px">{title}</div>
                <div style="font-size:0.75rem;color:{GRAY_MID};line-height:1.55">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── CTA Strip ──────────────────────────────────────────────────────────────
    cta_items_html = ""
    for v, lbl in [("<2s", "Prediction"), ("4", "ML Outputs"), ("100%", "Explainable")]:
        cta_items_html += (
            f'<div style="text-align:center">'
            f'<div style="font-size:1.25rem;font-weight:800;color:{GOLD};'
            f'letter-spacing:-0.02em">{v}</div>'
            f'<div style="font-size:0.62rem;color:#666;text-transform:uppercase;'
            f'letter-spacing:0.08em;margin-top:2px">{lbl}</div>'
            f'</div>'
        )

    st.markdown(f"""
    <div style="background:#141414;margin-top:3rem;padding:2.25rem 1.5rem;
                border-top:3px solid {GOLD}">
        <div class="cta-strip-inner" style="display:flex;align-items:center;
                    justify-content:space-between;flex-wrap:wrap;gap:1.5rem">
            <div>
                <div style="font-size:1.25rem;font-weight:700;color:#FFFFFF;
                            letter-spacing:-0.02em;margin-bottom:5px">
                    Ready to analyse an investment?
                </div>
                <div style="font-size:0.875rem;color:#666;font-weight:300">
                    Select <span style="color:{GOLD};font-weight:600">Predict</span>
                    in the sidebar to run a full ML analysis on any project.
                </div>
            </div>
            <div class="cta-strip-kpis" style="display:flex;gap:2rem">{cta_items_html}</div>
        </div>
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

    with st.expander("SHAP Feature Attributions (this project)", expanded=True):
        # Compute SHAP inline here so no stale cached predictor can hide errors.
        inline_shap = None
        inline_err  = None
        try:
            import xgboost as xgb
            from addoha.config import FEATURE_NAMES
            X_inline = predictor.preprocessor.transform(data)
            booster  = predictor.roi_model.get_booster()
            contribs = booster.predict(xgb.DMatrix(X_inline), pred_contribs=True)
            sv = contribs[0, :-1]
            n_feat = min(len(FEATURE_NAMES), len(sv))
            inline_shap = {
                name: round(float(val), 4)
                for name, val in sorted(
                    zip(FEATURE_NAMES[:n_feat], sv[:n_feat]),
                    key=lambda x: -abs(x[1])
                )
            }
        except Exception as e:
            import traceback
            inline_err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

        shap_to_show = inline_shap or r.shap_values
        if shap_to_show:
            fig = _shap_bar(shap_to_show)
            if fig:
                st.plotly_chart(fig, use_container_width=True)
            for sf in r.explanation.get("shap_top_features", [])[:5]:
                st.caption(f"• {sf['feature']}: {sf['impact']}")
        else:
            st.error("SHAP attributions failed.")
            err_msg = inline_err or getattr(r, "shap_error", None) or "no error captured"
            st.code(err_msg, language="text")
            import xgboost, sys
            st.caption(f"Diagnostic — xgboost {xgboost.__version__} · "
                       f"Python {sys.version.split()[0]}")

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
