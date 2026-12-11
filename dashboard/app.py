import re
import sys
from datetime import datetime, timedelta
from html import escape
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from matplotlib.text import Text
from matplotlib.colors import to_rgb
from plotly.subplots import make_subplots
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
)

# =========================================================
# 1. PAGE CONFIGURATION (must be the first Streamlit call)
# =========================================================

st.set_page_config(
    page_title="FinGuard | Credit Risk Prediction",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================
# 2. PROJECT PATHS
# app.py is expected inside FinGuard/dashboard/app.py
# =========================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

# The helper modules live next to app.py (dashboard/).
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import fg_analytics as monitoring  # noqa: E402
import fg_db as history_db  # noqa: E402
from fg_report import build_prediction_report  # noqa: E402

# Support both possible model locations in the project.
MODEL_CANDIDATES = [
    PROJECT_ROOT / "notebooks" / "models" / "finguard_complete.pkl",
    PROJECT_ROOT / "models" / "finguard_complete.pkl",
    PROJECT_ROOT / "models" / "finguard_model.pkl",
    PROJECT_ROOT / "notebooks" / "models" / "finguard_model.pkl",
]

MODEL_PATH = next(
    (path for path in MODEL_CANDIDATES if path.exists()),
    MODEL_CANDIDATES[0],
)

# Analytics CSV files are stored in dashboard/data.
ANALYTICS_DIR = APP_DIR / "data"
VALIDATION_PATH = ANALYTICS_DIR / "finguard_validation.csv"
IMPORTANCE_PATH = ANALYTICS_DIR / "feature_importance.csv"

# Processed training data is stored in the project data folder.
TRAINING_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "train_cleaned.csv"

# Prediction history database (created automatically on first run).
HISTORY_DB_PATH = ANALYTICS_DIR / "finguard_history.db"

TARGET_COLUMN = "SeriousDlqin2yrs"
MODEL_NAME = "Random Forest"

# =========================================================
# 3. DESIGN SYSTEM (tokens, CSS, UI helpers)
# =========================================================

# Newer Streamlit releases replaced use_container_width with width="stretch".
# If you ever see a TypeError about "width", set this to
# {"use_container_width": True}.
_version = re.match(r"(\d+)\.(\d+)", st.__version__)
_NEW_WIDTH_API = bool(_version) and (
    int(_version.group(1)),
    int(_version.group(2)),
) >= (1, 50)
STRETCH = {"width": "stretch"} if _NEW_WIDTH_API else {"use_container_width": True}

COLOR_TEXT = "#EEF0FF"
COLOR_MUTED = "#A5A9D6"
COLOR_GRID = "rgba(148,163,255,0.10)"
RISK_COLORS = {
    "Low Risk": "#34D399",
    "Medium Risk": "#FBBF24",
    "High Risk": "#FB7185",
}
PURPLE_SCALE = [
    [0.0, "#2A2670"],
    [0.5, "#7C3AED"],
    [1.0, "#F0ABFC"],
]
PLOTLY_CONFIG = {"displayModeBar": False}

GLOBAL_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=Sora:wght@500;600;700&display=swap');

:root {
  --navy-950: #050816;
  --navy-900: #070B1F;
  --navy-800: #0D1330;
  --violet-600: #7C3AED;
  --violet-500: #8B5CF6;
  --violet-400: #A78BFA;
  --violet-300: #C4B5FD;
  --fuchsia: #E879F9;
  --cyan: #38BDF8;
  --text: #EEF0FF;
  --muted: #A5A9D6;
  --faint: #7479AE;
  --low: #34D399;
  --medium: #FBBF24;
  --high: #FB7185;
  --glass: rgba(255, 255, 255, 0.045);
  --glass-strong: rgba(255, 255, 255, 0.075);
  --stroke: rgba(167, 139, 250, 0.20);
  --stroke-strong: rgba(196, 181, 253, 0.42);
  --shadow: 0 12px 32px rgba(2, 3, 18, 0.50);
  --radius: 18px;
  --ease: cubic-bezier(0.22, 0.8, 0.24, 1);
}

@property --i { syntax: '<integer>'; inherits: false; initial-value: 0; }
@property --d { syntax: '<integer>'; inherits: false; initial-value: 0; }

/* ---------- Base ---------- */
.stApp {
  background:
    radial-gradient(1100px 560px at 8% -8%, rgba(124, 58, 237, 0.30), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(56, 189, 248, 0.10), transparent 55%),
    radial-gradient(800px 500px at 50% 110%, rgba(232, 121, 249, 0.10), transparent 60%),
    linear-gradient(180deg, #070B1F 0%, #0A0F2C 60%, #0C0A26 100%);
  background-attachment: fixed;
  color: var(--text);
}
.stApp, .stApp p, .stApp li, .stApp label, .stApp input,
.stApp button, .stApp textarea, div[data-testid="stMarkdownContainer"] {
  font-family: 'Manrope', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: 'Sora', 'Manrope', system-ui, sans-serif;
  color: var(--text);
  letter-spacing: -0.01em;
}
.stApp p, .stApp li { color: var(--muted); }
header[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; }
.block-container { padding: 2rem 2.4rem 4rem; max-width: 1320px; }
hr { border-color: rgba(167, 139, 250, 0.16) !important; margin: 1.6rem 0 !important; }
[data-testid="stCaptionContainer"] { color: var(--faint); }
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(139, 92, 246, 0.35); border-radius: 10px; }
::-webkit-scrollbar-track { background: transparent; }
.sr-only {
  position: absolute; width: 1px; height: 1px; overflow: hidden;
  clip: rect(0 0 0 0); white-space: nowrap;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0A1030 0%, #0B0C2A 55%, #130A35 100%);
  border-right: 1px solid var(--stroke);
}
section[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
.brand { display: flex; align-items: center; gap: .85rem; padding: .4rem .3rem 1.1rem; }
.brand-mark {
  width: 46px; height: 46px; border-radius: 14px; display: grid; place-items: center;
  font-size: 1.45rem;
  background: linear-gradient(135deg, #7C3AED, #4F46E5 60%, #38BDF8);
  box-shadow: 0 8px 24px rgba(124, 58, 237, 0.55), inset 0 1px 0 rgba(255,255,255,.35);
}
.brand-name { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.25rem; color: #fff; line-height: 1.1; }
.brand-tag { font-size: .78rem; color: var(--faint); margin-top: .15rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: .35rem; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  width: 100%; padding: .72rem .95rem; border-radius: 14px;
  border: 1px solid transparent; cursor: pointer;
  transition: background .25s var(--ease), transform .25s var(--ease),
              border-color .25s var(--ease), box-shadow .25s var(--ease);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child { display: none; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label p {
  color: var(--muted); font-weight: 600; font-size: .96rem;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background: rgba(167, 139, 250, 0.10); transform: translateX(4px);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background: linear-gradient(135deg, rgba(124, 58, 237, 0.60), rgba(79, 70, 229, 0.25));
  border-color: var(--stroke-strong);
  box-shadow: 0 8px 24px rgba(124, 58, 237, 0.35);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p { color: #fff; }
.side-card {
  background: var(--glass); border: 1px solid var(--stroke); border-radius: 16px;
  padding: .9rem 1rem; margin-top: .8rem; backdrop-filter: blur(12px);
}
.side-card .k { font-size: .78rem; color: var(--faint); }
.side-card .v { font-family: 'Sora', sans-serif; font-size: 1.5rem; font-weight: 700; color: #fff; }
.status {
  display: inline-flex; align-items: center; gap: .55rem; font-size: .86rem; font-weight: 600;
  color: var(--low); background: rgba(52, 211, 153, 0.10);
  border: 1px solid rgba(52, 211, 153, 0.30); padding: .5rem .85rem; border-radius: 999px;
}
.pulse { width: 9px; height: 9px; border-radius: 50%; background: currentColor; position: relative; flex: none; }
.pulse::after {
  content: ""; position: absolute; inset: 0; border-radius: 50%; background: currentColor;
  animation: ring 2s ease-out infinite;
}

/* ---------- Hero and page headers ---------- */
.page-header { margin: .2rem 0 1.4rem; }
.page-header h1 {
  font-size: clamp(1.7rem, 3.2vw, 2.35rem); font-weight: 700; margin: 0; padding: 0;
  background: linear-gradient(90deg, #FFFFFF 0%, #C4B5FD 60%, #F0ABFC 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.page-header .sub { color: var(--muted); margin-top: .45rem; max-width: 70ch; font-size: 1.02rem; }
.hero {
  position: relative; overflow: hidden; padding: 2.5rem 2.4rem; margin-bottom: 1.6rem;
  border-radius: 28px; border: 1px solid var(--stroke);
  background: linear-gradient(135deg, rgba(124, 58, 237, 0.38), rgba(24, 22, 74, 0.62) 55%, rgba(14, 165, 233, 0.14));
  box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.08);
  animation: rise .8s var(--ease) both;
}
.hero::before, .hero::after {
  content: ""; position: absolute; border-radius: 50%; filter: blur(60px); pointer-events: none;
}
.hero::before { width: 340px; height: 340px; right: -60px; top: -120px; background: rgba(232, 121, 249, 0.40); animation: drift 16s ease-in-out infinite alternate; }
.hero::after  { width: 300px; height: 300px; right: 220px; bottom: -160px; background: rgba(56, 189, 248, 0.28); animation: drift 21s ease-in-out infinite alternate-reverse; }
.hero > * { position: relative; z-index: 1; }
.hero h1 {
  font-size: clamp(1.9rem, 4.2vw, 3rem); font-weight: 700; margin: .9rem 0 .4rem; padding: 0; line-height: 1.1;
  background: linear-gradient(90deg, #FFFFFF 0%, #DDD6FE 55%, #F5D0FE 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero .lead { font-size: 1.12rem; color: #D8D6FF; font-weight: 600; margin: 0 0 .5rem; }
.hero .desc { max-width: 62ch; color: var(--muted); margin: 0; }
.chip {
  display: inline-flex; align-items: center; gap: .5rem; padding: .38rem .8rem; border-radius: 999px;
  font-size: .82rem; font-weight: 600; color: var(--violet-300);
  background: rgba(139, 92, 246, 0.14); border: 1px solid var(--stroke);
  transition: transform .25s var(--ease), border-color .25s var(--ease), background .25s var(--ease);
}
.chip:hover { transform: translateY(-2px); border-color: var(--stroke-strong); background: rgba(139, 92, 246, 0.24); }
.chip-row { display: flex; flex-wrap: wrap; gap: .55rem; margin: .4rem 0 .2rem; }

/* ---------- Section titles ---------- */
.section-title { display: flex; align-items: center; gap: .8rem; margin: 2.1rem 0 .3rem; }
.section-title::before {
  content: ""; width: 5px; height: 1.6rem; border-radius: 6px;
  background: linear-gradient(180deg, #A78BFA, #7C3AED 60%, #38BDF8);
}
.section-title h2 { font-size: 1.35rem; font-weight: 700; margin: 0; padding: 0; }
.section-sub { color: var(--faint); margin: 0 0 1rem 1.15rem; font-size: .95rem; }

/* ---------- KPI cards ---------- */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: .4rem 0 .4rem; }
.kpi {
  position: relative; overflow: hidden; padding: 1.15rem 1.25rem 1.1rem; border-radius: var(--radius);
  background: var(--glass); border: 1px solid var(--stroke); backdrop-filter: blur(18px) saturate(140%);
  box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.06);
  transition: transform .3s var(--ease), border-color .3s var(--ease), box-shadow .3s var(--ease), background .3s var(--ease);
  animation: rise .7s var(--ease) both; animation-delay: var(--delay, 0ms);
}
.kpi::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px;
  background: linear-gradient(90deg, transparent, var(--accent, #8B5CF6), transparent); opacity: .9;
}
.kpi:hover {
  transform: translateY(-5px); border-color: var(--stroke-strong); background: var(--glass-strong);
  box-shadow: 0 18px 40px rgba(2, 3, 18, 0.6), 0 0 0 1px rgba(167,139,250,.12), 0 0 36px rgba(124, 58, 237, 0.25);
}
.kpi[data-tone="low"]  { --accent: var(--low); }
.kpi[data-tone="medium"] { --accent: var(--medium); }
.kpi[data-tone="high"] { --accent: var(--high); }
.kpi[data-tone="cyan"] { --accent: var(--cyan); }
.kpi-top { display: flex; align-items: center; justify-content: space-between; gap: .6rem; }
.kpi-label { font-size: .86rem; font-weight: 600; color: var(--muted); }
.kpi-icon {
  width: 34px; height: 34px; border-radius: 11px; display: grid; place-items: center; font-size: 1rem;
  background: rgba(139, 92, 246, 0.16); border: 1px solid var(--stroke);
}
.kpi-value {
  font-family: 'Sora', sans-serif; font-weight: 700; font-size: clamp(1.45rem, 2.4vw, 2rem);
  color: #fff; margin-top: .7rem; line-height: 1.15; word-break: break-word;
}
.kpi-note { color: var(--faint); font-size: .8rem; margin-top: .35rem; }
.count { counter-reset: ci var(--i) cd var(--d); animation: countup 1.6s var(--ease) both; animation-delay: var(--delay, 0ms); }
.count.dec2::after { content: counter(ci) "." counter(cd, decimal-leading-zero) var(--suffix); }
.count.dec0::after { content: counter(ci) var(--suffix); }

/* ---------- Feature cards ---------- */
.feat-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 1rem; margin-top: .6rem; }
.feat {
  padding: 1.3rem 1.3rem 1.2rem; border-radius: var(--radius); background: var(--glass);
  border: 1px solid var(--stroke); backdrop-filter: blur(16px); box-shadow: var(--shadow);
  transition: transform .3s var(--ease), border-color .3s var(--ease), background .3s var(--ease);
}
.feat:hover { transform: translateY(-4px); border-color: var(--stroke-strong); background: var(--glass-strong); }
.feat .ic {
  width: 44px; height: 44px; border-radius: 13px; display: grid; place-items: center; font-size: 1.3rem;
  background: linear-gradient(135deg, rgba(124,58,237,.55), rgba(56,189,248,.25)); margin-bottom: .85rem;
}
.feat h4 { margin: 0 0 .35rem; font-size: 1.05rem; color: #fff; }
.feat p { margin: 0; font-size: .93rem; line-height: 1.55; }
.glass-list {
  padding: 1.2rem 1.5rem; border-radius: var(--radius); background: var(--glass);
  border: 1px solid var(--stroke); backdrop-filter: blur(16px); box-shadow: var(--shadow);
}
.glass-list ul { margin: 0; padding-left: 1.2rem; }
.glass-list li { margin: .45rem 0; }
.glass-list li::marker { color: var(--violet-400); }

/* ---------- Risk indicators ---------- */
.risk-badge {
  display: inline-flex; align-items: center; gap: .6rem; padding: .45rem 1rem; border-radius: 999px;
  font-weight: 700; font-size: .92rem; border: 1px solid currentColor;
}
.risk-badge .dot { width: 10px; height: 10px; border-radius: 50%; background: currentColor; position: relative; }
.risk-badge .dot::after { content: ""; position: absolute; inset: 0; border-radius: 50%; background: currentColor; animation: ring 1.8s ease-out infinite; }
.risk-badge.low { color: var(--low); background: rgba(52, 211, 153, 0.10); }
.risk-badge.medium { color: var(--medium); background: rgba(251, 191, 36, 0.10); }
.risk-badge.high { color: var(--high); background: rgba(251, 113, 133, 0.12); animation: glow 1.8s ease-in-out infinite; }
.banner {
  display: flex; flex-direction: column; gap: .55rem; padding: 1.15rem 1.3rem; border-radius: var(--radius);
  background: var(--glass); border: 1px solid var(--stroke); border-left-width: 4px;
  backdrop-filter: blur(16px); box-shadow: var(--shadow); margin-bottom: 1rem;
}
.banner.low { border-left-color: var(--low); }
.banner.medium { border-left-color: var(--medium); }
.banner.high { border-left-color: var(--high); }
.banner .headline { font-family: 'Sora', sans-serif; font-weight: 700; font-size: 1.1rem; color: #fff; }
.banner .detail { color: var(--muted); font-size: .92rem; }
.meter { position: relative; height: 12px; border-radius: 999px; background: rgba(255,255,255,.08); margin: 1.2rem 0 .45rem; }
.meter-fill { height: 100%; border-radius: 999px; width: var(--w); animation: grow 1.3s var(--ease) both; }
.meter-fill.low { background: linear-gradient(90deg, #059669, #34D399); box-shadow: 0 0 18px rgba(52,211,153,.5); }
.meter-fill.medium { background: linear-gradient(90deg, #D97706, #FBBF24); box-shadow: 0 0 18px rgba(251,191,36,.5); }
.meter-fill.high { background: linear-gradient(90deg, #E11D48, #FB7185); box-shadow: 0 0 18px rgba(251,113,133,.55); }
.meter-tick { position: absolute; top: -5px; width: 2px; height: 22px; background: #fff; opacity: .85; left: var(--at); border-radius: 2px; }
.meter-scale { display: flex; justify-content: space-between; font-size: .76rem; color: var(--faint); }

/* ---------- Streamlit widgets ---------- */
[data-testid="stPlotlyChart"], [data-testid="stDataFrame"] {
  background: var(--glass); border: 1px solid var(--stroke); border-radius: var(--radius);
  box-shadow: var(--shadow); backdrop-filter: blur(16px); padding: .6rem;
  transition: border-color .3s var(--ease), box-shadow .3s var(--ease);
}
[data-testid="stPlotlyChart"]:hover, [data-testid="stDataFrame"]:hover {
  border-color: var(--stroke-strong); box-shadow: 0 16px 38px rgba(2,3,18,.6), 0 0 30px rgba(124,58,237,.18);
}
[data-testid="stImage"] img { border-radius: 14px; }
[data-testid="stForm"] {
  background: var(--glass); border: 1px solid var(--stroke); border-radius: 22px; padding: 1.6rem 1.6rem 1.3rem;
  backdrop-filter: blur(18px); box-shadow: var(--shadow), inset 0 1px 0 rgba(255,255,255,.06);
}
[data-testid="stWidgetLabel"] p { color: #CFCDFB; font-weight: 600; font-size: .9rem; }
div[data-baseweb="input"], div[data-baseweb="base-input"] { background: transparent !important; }
div[data-baseweb="input"] {
  background: rgba(255,255,255,.05) !important; border: 1px solid rgba(167,139,250,.28) !important;
  border-radius: 12px !important; transition: border-color .25s var(--ease), box-shadow .25s var(--ease);
}
div[data-baseweb="input"]:hover { border-color: rgba(196,181,253,.55) !important; }
div[data-baseweb="input"]:focus-within {
  border-color: var(--violet-400) !important; box-shadow: 0 0 0 3px rgba(139,92,246,.28);
}
div[data-baseweb="input"] input { color: #fff !important; font-weight: 600; }
[data-testid="stNumberInput"] button { background: rgba(255,255,255,.04) !important; color: var(--violet-300) !important; }
[data-testid="stNumberInput"] button:hover { background: rgba(139,92,246,.30) !important; }

.stButton > button, [data-testid="stFormSubmitButton"] > button {
  width: 100%; border: 0; border-radius: 14px; padding: .8rem 1.4rem; font-weight: 700; font-size: 1rem; color: #fff;
  background: linear-gradient(120deg, #7C3AED, #6366F1 45%, #D946EF); background-size: 200% 100%;
  box-shadow: 0 10px 28px rgba(124, 58, 237, 0.45);
  transition: transform .25s var(--ease), box-shadow .25s var(--ease), background-position .5s var(--ease);
}
.stButton > button:hover, [data-testid="stFormSubmitButton"] > button:hover {
  transform: translateY(-3px); background-position: 100% 0; color: #fff;
  box-shadow: 0 16px 36px rgba(168, 85, 247, 0.55);
}
.stButton > button:active, [data-testid="stFormSubmitButton"] > button:active { transform: translateY(-1px) scale(.99); }
.stButton > button:focus-visible, [data-testid="stFormSubmitButton"] > button:focus-visible {
  outline: 2px solid #fff; outline-offset: 3px;
}

button[data-baseweb="tab"] { color: var(--muted); font-weight: 600; transition: color .25s var(--ease), background .25s var(--ease); border-radius: 10px 10px 0 0; }
button[data-baseweb="tab"]:hover { color: #fff; background: rgba(139,92,246,.12); }
button[data-baseweb="tab"][aria-selected="true"] { color: #fff; }
div[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, #8B5CF6, #E879F9) !important; height: 3px; border-radius: 3px; }
div[data-baseweb="tab-border"] { background: rgba(167,139,250,.15) !important; }

[data-testid="stAlert"] {
  border-radius: 14px; border: 1px solid var(--stroke); backdrop-filter: blur(12px); background: rgba(139,92,246,.08);
}
[data-testid="stExpander"] { border: 1px solid var(--stroke); border-radius: 14px; background: var(--glass); }

.site-footer { text-align: center; color: var(--faint); font-size: .85rem; padding: 1.4rem 0 .4rem; }

/* ---------- Upgrade: compare, deltas, segments, empty states ---------- */
.compare-grid { display: grid; grid-template-columns: 1fr auto 1fr; gap: 1rem; align-items: stretch; margin: .4rem 0 1rem; }
.compare-card {
  padding: 1.2rem 1.3rem; border-radius: var(--radius); background: var(--glass);
  border: 1px solid var(--stroke); border-top: 3px solid var(--accent, #8B5CF6);
  backdrop-filter: blur(16px); box-shadow: var(--shadow); animation: rise .6s var(--ease) both;
}
.compare-card.low { --accent: var(--low); } .compare-card.medium { --accent: var(--medium); } .compare-card.high { --accent: var(--high); }
.compare-card .tag { font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; color: var(--faint); font-weight: 700; }
.compare-card .big { font-family: 'Sora', sans-serif; font-size: 2.2rem; font-weight: 700; color: #fff; margin: .35rem 0 .5rem; }
.compare-arrow { display: grid; place-items: center; font-size: 1.6rem; color: var(--violet-300); animation: nudge 1.6s ease-in-out infinite; }
.delta-pill {
  display: inline-flex; align-items: center; gap: .4rem; padding: .35rem .8rem; border-radius: 999px;
  font-weight: 700; font-size: .88rem; border: 1px solid currentColor;
}
.delta-pill.up { color: var(--high); background: rgba(251,113,133,.12); }
.delta-pill.down { color: var(--low); background: rgba(52,211,153,.12); }
.delta-pill.flat { color: var(--muted); background: rgba(165,169,214,.10); }
.seg-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 1rem; margin: .4rem 0 1rem; }
.seg-card {
  position: relative; overflow: hidden; padding: 1.2rem 1.3rem; border-radius: var(--radius);
  background: linear-gradient(160deg, color-mix(in srgb, var(--accent) 20%, transparent), var(--glass) 60%);
  border: 1px solid color-mix(in srgb, var(--accent) 45%, transparent);
  box-shadow: var(--shadow); animation: rise .7s var(--ease) both; animation-delay: var(--delay, 0ms);
  transition: transform .3s var(--ease);
}
.seg-card:hover { transform: translateY(-4px); }
.seg-card.low { --accent: var(--low); } .seg-card.medium { --accent: var(--medium); } .seg-card.high { --accent: var(--high); }
.seg-card h4 { margin: 0; font-size: 1.05rem; color: #fff; }
.seg-card .num { font-family: 'Sora', sans-serif; font-size: 2rem; font-weight: 700; color: #fff; margin: .3rem 0; }
.seg-card .row { display: flex; justify-content: space-between; font-size: .86rem; color: var(--muted); margin-top: .25rem; }
.seg-card .row b { color: #fff; }
.seg-bar { height: 6px; border-radius: 6px; background: rgba(255,255,255,.08); margin-top: .7rem; overflow: hidden; }
.seg-bar span { display: block; height: 100%; width: var(--w); background: var(--accent); animation: grow 1.2s var(--ease) both; }
.empty-state {
  text-align: center; padding: 2.4rem 1.5rem; border-radius: var(--radius); background: var(--glass);
  border: 1px dashed var(--stroke-strong); color: var(--muted);
}
.empty-state .ic { font-size: 2.2rem; margin-bottom: .5rem; }
.empty-state h4 { color: #fff; margin: 0 0 .3rem; }
.nav-new { font-size: .62rem; font-weight: 800; padding: .1rem .4rem; border-radius: 6px; background: linear-gradient(90deg,#E879F9,#8B5CF6); color: #fff; margin-left: .35rem; }
[data-testid="stDownloadButton"] > button {
  width: 100%; border-radius: 14px; padding: .75rem 1.2rem; font-weight: 700; color: #fff;
  background: linear-gradient(120deg, #0EA5E9, #6366F1 55%, #8B5CF6); border: 0;
  box-shadow: 0 10px 26px rgba(56,189,248,.30); transition: transform .25s var(--ease), box-shadow .25s var(--ease);
}
[data-testid="stDownloadButton"] > button:hover { transform: translateY(-3px); color: #fff; box-shadow: 0 16px 34px rgba(56,189,248,.45); }
div[data-baseweb="select"] > div { background: rgba(255,255,255,.05) !important; border-color: rgba(167,139,250,.28) !important; border-radius: 12px !important; }
span[data-baseweb="tag"] { background: rgba(139,92,246,.35) !important; }
@media (max-width: 900px) { .compare-grid { grid-template-columns: 1fr; } .compare-arrow { transform: rotate(90deg); } }

/* ---------- Motion ---------- */
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
@keyframes countup { from { --i: 0; --d: 0; } }
@keyframes grow { from { width: 0; } }
@keyframes ring { 0% { transform: scale(1); opacity: .7; } 100% { transform: scale(3.2); opacity: 0; } }
@keyframes glow { 0%, 100% { box-shadow: 0 0 0 rgba(251,113,133,0); } 50% { box-shadow: 0 0 22px rgba(251,113,133,.55); } }
@keyframes nudge { 0%, 100% { transform: translateX(0); } 50% { transform: translateX(6px); } }
@keyframes drift { from { transform: translate(0, 0) scale(1); } to { transform: translate(-50px, 40px) scale(1.15); } }

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
  .block-container { padding: 1.2rem 1rem 3rem; }
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; gap: 1rem !important; }
  [data-testid="stColumn"], [data-testid="column"] { min-width: 100% !important; flex: 1 1 100% !important; }
  [data-testid="stForm"] [data-testid="stColumn"], [data-testid="stForm"] [data-testid="column"] {
    min-width: calc(50% - 1rem) !important; flex: 1 1 calc(50% - 1rem) !important;
  }
  .hero { padding: 1.7rem 1.3rem; border-radius: 22px; }
  [data-testid="stForm"] { padding: 1.2rem; }
}
@media (max-width: 640px) {
  [data-testid="stForm"] [data-testid="stColumn"], [data-testid="stForm"] [data-testid="column"] {
    min-width: 100% !important; flex: 1 1 100% !important;
  }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; }
  .kpi { padding: .95rem; }
  .section-title h2 { font-size: 1.15rem; }
}
@media (max-width: 380px) { .kpi-grid { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
"""

st.markdown(f"<style>{GLOBAL_CSS}</style>", unsafe_allow_html=True)


def render_html(markup):
    """Render HTML safely inside Streamlit markdown.

    Leading whitespace and blank lines are removed because Markdown would
    otherwise treat indented lines as code blocks.
    """
    cleaned = "\n".join(
        line.strip() for line in markup.splitlines() if line.strip()
    )
    st.markdown(cleaned, unsafe_allow_html=True)


def page_header(icon, title, subtitle):
    render_html(
        f"""
        <div class="page-header">
            <h1>{icon} {escape(title)}</h1>
            <div class="sub">{escape(subtitle)}</div>
        </div>
        """
    )


def section_title(title, caption=None):
    sub = f'<p class="section-sub">{escape(caption)}</p>' if caption else ""
    render_html(
        f'<div class="section-title"><h2>{escape(title)}</h2></div>{sub}'
    )


def kpi_html(
    label,
    value="",
    *,
    number=None,
    decimals=0,
    suffix="",
    icon="",
    note="",
    tone="violet",
    delay=0,
):
    """Build one animated KPI card. Numeric cards count up using CSS."""
    if number is not None and np.isfinite(number):
        if decimals == 2:
            whole, frac = divmod(int(round(float(number) * 100)), 100)
            plain = f"{whole}.{frac:02d}{suffix}"
            value_html = (
                f'<div class="kpi-value count dec2" '
                f"style=\"--i:{whole};--d:{frac};--suffix:'{escape(suffix)}'\">"
                f'<span class="sr-only">{escape(plain)}</span></div>'
            )
        else:
            whole = int(round(float(number)))
            plain = f"{whole}{suffix}"
            value_html = (
                f'<div class="kpi-value count dec0" '
                f"style=\"--i:{whole};--d:0;--suffix:'{escape(suffix)}'\">"
                f'<span class="sr-only">{escape(plain)}</span></div>'
            )
    else:
        value_html = f'<div class="kpi-value">{escape(str(value))}</div>'

    note_html = f'<div class="kpi-note">{escape(note)}</div>' if note else ""
    icon_html = f'<div class="kpi-icon">{icon}</div>' if icon else ""

    return (
        f'<div class="kpi" data-tone="{tone}" style="--delay:{delay}ms">'
        f'<div class="kpi-top"><div class="kpi-label">{escape(label)}</div>'
        f"{icon_html}</div>{value_html}{note_html}</div>"
    )


def kpi_grid(cards):
    render_html(
        '<div class="kpi-grid">' + "".join(cards) + "</div>"
    )


def risk_badge(level):
    key = level.lower()
    return (
        f'<span class="risk-badge {key}"><span class="dot"></span>'
        f"{escape(level)} risk</span>"
    )


def classify_risk(probability, decision_threshold):
    """Same bands as the Advanced Analytics risk distribution."""
    if probability >= decision_threshold:
        return "High"
    if probability >= decision_threshold / 2:
        return "Medium"
    return "Low"


def add_risk_levels(frame, decision_threshold):
    """Add the Low / Medium / High visualization bands (unchanged logic)."""
    result = frame.copy()
    low_limit = decision_threshold / 2
    result["Risk_Level"] = pd.cut(
        result["Default_Probability"],
        bins=[-np.inf, low_limit, decision_threshold, np.inf],
        labels=["Low Risk", "Medium Risk", "High Risk"],
        right=False,
    )
    return result, low_limit


def risk_meter(probability, decision_threshold, level):
    width = float(np.clip(probability, 0, 1)) * 100
    tick = float(np.clip(decision_threshold, 0, 1)) * 100
    return f"""
        <div class="meter">
            <div class="meter-fill {level.lower()}" style="--w:{width:.2f}%"></div>
            <div class="meter-tick" style="--at:{tick:.2f}%"></div>
        </div>
        <div class="meter-scale">
            <span>0%</span>
            <span>Threshold {decision_threshold:.0%}</span>
            <span>100%</span>
        </div>
    """


def style_figure(fig, height=400, legend=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=12, r=12, t=58, b=12),
        font=dict(family="Manrope, sans-serif", color=COLOR_MUTED, size=13),
        title=dict(
            font=dict(family="Sora, sans-serif", size=17, color=COLOR_TEXT),
            x=0.02,
            xanchor="left",
        ),
        showlegend=legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color=COLOR_MUTED),
        ),
        hoverlabel=dict(
            bgcolor="#1B1750",
            bordercolor="#8B5CF6",
            font=dict(family="Manrope, sans-serif", color="#FFFFFF"),
        ),
        colorway=["#8B5CF6", "#38BDF8", "#E879F9", "#34D399", "#FBBF24"],
        transition=dict(duration=500, easing="cubic-in-out"),
    )
    fig.update_xaxes(
        gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID, linecolor=COLOR_GRID
    )
    fig.update_yaxes(
        gridcolor=COLOR_GRID, zerolinecolor=COLOR_GRID, linecolor=COLOR_GRID
    )
    return fig


def round_bars(fig, radius=8):
    # Rounded bar corners need a recent Plotly; ignore on older versions.
    try:
        fig.update_layout(barcornerradius=radius)
    except ValueError:
        pass
    return fig


def show_chart(fig):
    st.plotly_chart(fig, config=PLOTLY_CONFIG, **STRETCH)


def show_table(frame, **kwargs):
    st.dataframe(frame, hide_index=True, **STRETCH, **kwargs)


def risk_gauge(probability, decision_threshold):
    low_limit = decision_threshold / 2
    level = classify_risk(probability, decision_threshold)
    bar_color = {
        "Low": RISK_COLORS["Low Risk"],
        "Medium": RISK_COLORS["Medium Risk"],
        "High": RISK_COLORS["High Risk"],
    }[level]

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number=dict(
                suffix="%",
                valueformat=".2f",
                font=dict(family="Sora, sans-serif", size=46, color="#FFFFFF"),
            ),
            title=dict(
                text="Default probability",
                font=dict(family="Manrope, sans-serif", size=15, color=COLOR_MUTED),
            ),
            gauge=dict(
                axis=dict(
                    range=[0, 100],
                    ticksuffix="%",
                    tickcolor=COLOR_MUTED,
                    tickfont=dict(color=COLOR_MUTED),
                ),
                bar=dict(color=bar_color, thickness=0.28),
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                steps=[
                    dict(range=[0, low_limit * 100], color="rgba(52,211,153,0.20)"),
                    dict(
                        range=[low_limit * 100, decision_threshold * 100],
                        color="rgba(251,191,36,0.20)",
                    ),
                    dict(
                        range=[decision_threshold * 100, 100],
                        color="rgba(251,113,133,0.20)",
                    ),
                ],
                threshold=dict(
                    line=dict(color="#FFFFFF", width=3),
                    thickness=0.85,
                    value=decision_threshold * 100,
                ),
            ),
        )
    )
    style_figure(fig, height=340)
    fig.update_layout(margin=dict(l=24, r=24, t=60, b=10))
    return fig


def shap_waterfall_figure(
    shap_vector, base, values, feature_names, top_n=10
):
    """Interactive waterfall built from the real SHAP values."""
    order = np.argsort(-np.abs(shap_vector))
    top_idx = order[:top_n]
    rest_idx = order[top_n:]

    labels = ["Base value"]
    changes = [float(base)]
    measures = ["absolute"]

    for i in top_idx:
        labels.append(f"{feature_names[i]} = {float(values[i]):,.4g}")
        changes.append(float(shap_vector[i]))
        measures.append("relative")

    if len(rest_idx) > 0:
        labels.append(f"{len(rest_idx)} other features")
        changes.append(float(shap_vector[rest_idx].sum()))
        measures.append("relative")

    final_value = float(base) + float(np.sum(shap_vector))
    labels.append("Model output")
    changes.append(final_value)
    measures.append("total")

    texts = [f"{c:+.4f}" if m == "relative" else f"{c:.4f}" for c, m in zip(changes, measures)]

    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            measure=measures,
            y=labels,
            x=changes,
            text=texts,
            textposition="outside",
            cliponaxis=False,
            connector=dict(line=dict(color="rgba(167,139,250,0.35)", width=1)),
            increasing=dict(marker=dict(color=RISK_COLORS["High Risk"])),
            decreasing=dict(marker=dict(color=RISK_COLORS["Low Risk"])),
            totals=dict(marker=dict(color="#A78BFA")),
            hovertemplate="%{y}<br>%{text}<extra></extra>",
        )
    )
    style_figure(fig, height=max(380, 44 * len(labels)))
    fig.update_layout(
        title="Feature contributions for this customer",
        yaxis=dict(autorange="reversed"),
        margin=dict(l=12, r=70, t=58, b=12),
    )
    return fig


def style_shap_figure(fig):
    """Recolor the classic SHAP waterfall (matplotlib) for the dark theme."""
    background = "#0E1233"
    foreground = "#DDE0FF"
    fig.patch.set_facecolor(background)
    for ax in fig.axes:
        ax.set_facecolor(background)
        ax.tick_params(colors=foreground)
        ax.xaxis.label.set_color(foreground)
        ax.yaxis.label.set_color(foreground)
        for spine in ax.spines.values():
            spine.set_color("#3B3F7A")
    for text in fig.findobj(Text):
        try:
            rgb = to_rgb(text.get_color())
        except ValueError:
            continue
        if max(rgb) < 0.25:
            text.set_color(foreground)


# Friendly labels for the standard credit-risk features. Any feature that is
# not listed here keeps its original name, so the form always matches the model.
FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Revolving utilization of unsecured lines",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30–59 days past due",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines and loans",
    "NumberOfTimes90DaysLate": "Times 90+ days late",
    "NumberRealEstateLoansOrLines": "Real estate loans or lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60–89 days past due",
    "NumberOfDependents": "Number of dependents",
}

# =========================================================
# 4. LOAD MODEL BUNDLE
# =========================================================

@st.cache_resource
def load_model_bundle(model_path_string):
    bundle = joblib.load(model_path_string)

    # Preferred format: complete bundle created during training.
    if isinstance(bundle, dict) and "model" in bundle:
        model = bundle["model"]
        threshold = float(bundle.get("threshold", 0.40))
        features = list(bundle.get("features", []))
        medians = bundle.get("medians", {})
    else:
        # Fallback for a standalone estimator pickle.
        model = bundle
        threshold = 0.40
        features = []
        medians = {}

    if not features and hasattr(model, "feature_names_in_"):
        features = list(model.feature_names_in_)

    if not features:
        raise ValueError(
            "The model bundle does not contain feature names. "
            "Use finguard_complete.pkl or provide the model feature list."
        )

    if not isinstance(medians, dict):
        medians = {}

    explainer = shap.TreeExplainer(model)

    return bundle, model, threshold, features, medians, explainer


if not MODEL_PATH.exists():
    st.error("FinGuard model file was not found.")
    st.write("Checked these locations:")
    for candidate in MODEL_CANDIDATES:
        st.code(str(candidate))
    st.info(
        "Place finguard_complete.pkl in the existing model folder, "
        "or update MODEL_CANDIDATES at the top of app.py."
    )
    st.stop()

try:
    (
        bundle,
        model,
        threshold,
        features,
        medians,
        explainer,
    ) = load_model_bundle(str(MODEL_PATH))
except Exception as error:
    st.error(f"Unable to load the FinGuard model: {error}")
    st.stop()

# =========================================================
# 5. SHARED DATA LOADING AND METRIC HELPERS
# =========================================================

@st.cache_data
def load_validation_data(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_feature_importance(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data
def load_training_data(path_string):
    path = Path(path_string)
    if not path.exists():
        return None
    return pd.read_csv(path)


def calculate_validation_metrics(validation_df):
    required = {
        "Actual_Default",
        "Default_Probability",
        "Predicted_Default",
    }

    if validation_df is None:
        return None, "Validation CSV was not found."

    if not required.issubset(validation_df.columns):
        return None, (
            "Validation CSV must contain: "
            "Actual_Default, Default_Probability, Predicted_Default."
        )

    clean_df = validation_df.dropna(subset=list(required)).copy()

    if clean_df.empty:
        return None, "Validation CSV has no complete rows."

    y_true = clean_df["Actual_Default"].astype(int)
    y_pred = clean_df["Predicted_Default"].astype(int)
    y_prob = pd.to_numeric(
        clean_df["Default_Probability"], errors="coerce"
    )

    valid_probability = y_prob.notna() & y_prob.between(0, 1)
    clean_df = clean_df.loc[valid_probability].copy()

    y_true = clean_df["Actual_Default"].astype(int)
    y_pred = clean_df["Predicted_Default"].astype(int)
    y_prob = clean_df["Default_Probability"].astype(float)

    if clean_df.empty:
        return None, "No valid prediction probabilities were found."

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": (
            roc_auc_score(y_true, y_prob)
            if y_true.nunique() == 2
            else np.nan
        ),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "clean_df": clean_df,
    }

    return metrics, None


validation_df = load_validation_data(str(VALIDATION_PATH))
importance_df = load_feature_importance(str(IMPORTANCE_PATH))
training_df = load_training_data(str(TRAINING_DATA_PATH))

validation_metrics, validation_error = calculate_validation_metrics(
    validation_df
)


def metric_kpis(metrics):
    """Five validation KPI cards shared by Analytics and Model Performance."""
    roc_value = metrics["roc_auc"]
    return [
        kpi_html("Accuracy", number=metrics["accuracy"] * 100, decimals=2, suffix="%", icon="🎯", delay=0),
        kpi_html("Precision", number=metrics["precision"] * 100, decimals=2, suffix="%", icon="🔍", delay=70),
        kpi_html("Recall", number=metrics["recall"] * 100, decimals=2, suffix="%", icon="📡", delay=140, tone="cyan"),
        kpi_html("F1 Score", number=metrics["f1"] * 100, decimals=2, suffix="%", icon="⚖️", delay=210),
        kpi_html(
            "ROC-AUC",
            "N/A" if pd.isna(roc_value) else "",
            number=None if pd.isna(roc_value) else roc_value * 100,
            decimals=2,
            suffix="%",
            icon="📈",
            delay=280,
            tone="cyan",
        ),
    ]


def risk_donut(frame, title="Customer Risk Distribution"):
    banded, _ = add_risk_levels(frame, threshold)
    risk_order = ["Low Risk", "Medium Risk", "High Risk"]
    counts = (
        banded["Risk_Level"]
        .value_counts()
        .reindex(risk_order, fill_value=0)
        .rename_axis("Risk Level")
        .reset_index(name="Customers")
    )
    fig = px.pie(
        counts,
        names="Risk Level",
        values="Customers",
        title=title,
        hole=0.62,
        color="Risk Level",
        color_discrete_map=RISK_COLORS,
        category_orders={"Risk Level": risk_order},
    )
    fig.update_traces(
        sort=False,
        textinfo="percent",
        textfont=dict(color="#0B0F2A", size=13),
        marker=dict(line=dict(color="#070B1F", width=3)),
        hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>",
    )
    style_figure(fig, height=380, legend=True)
    fig.add_annotation(
        text=f"<b>{len(banded):,}</b><br>customers",
        showarrow=False,
        font=dict(family="Sora, sans-serif", size=18, color="#FFFFFF"),
    )
    return fig, counts


def roc_figure(metrics):
    if metrics["y_true"].nunique() != 2:
        return None
    fpr, tpr, _ = roc_curve(metrics["y_true"], metrics["y_prob"])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="rgba(165,169,214,0.45)", dash="dash"),
            name="Random guess",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            line=dict(color="#A78BFA", width=3),
            fill="tozeroy",
            fillcolor="rgba(139,92,246,0.20)",
            name="FinGuard",
            hovertemplate="FPR %{x:.3f}<br>TPR %{y:.3f}<extra></extra>",
        )
    )
    style_figure(fig, height=380, legend=True)
    fig.update_layout(
        title=f"ROC Curve (AUC {metrics['roc_auc']:.3f})",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )
    return fig


def confusion_figure(metrics):
    cm = confusion_matrix(
        metrics["y_true"],
        metrics["y_pred"],
        labels=[0, 1],
    )
    confusion_df = pd.DataFrame(
        cm,
        index=["Actual Non-Default", "Actual Default"],
        columns=["Predicted Non-Default", "Predicted Default"],
    )
    fig = px.imshow(
        confusion_df,
        text_auto=True,
        aspect="auto",
        title="Confusion Matrix",
        color_continuous_scale=PURPLE_SCALE,
        labels={
            "x": "Predicted Class",
            "y": "Actual Class",
            "color": "Customers",
        },
    )
    fig.update_traces(
        texttemplate="%{z:,}",
        textfont=dict(family="Sora, sans-serif", size=20, color="#FFFFFF"),
        xgap=4,
        ygap=4,
    )
    fig.update_coloraxes(showscale=False)
    style_figure(fig, height=380)
    return fig, cm, confusion_df


# =========================================================
# 5b. PREDICTION ENGINE, HISTORY AND REPORT HELPERS
# All scores below come from the loaded model and SHAP explainer.
# =========================================================

LEVEL_TO_SEGMENT = {"Low": "Low Risk", "Medium": "Medium Risk", "High": "High Risk"}
LEVEL_COLORS = {level: RISK_COLORS[segment] for level, segment in LEVEL_TO_SEGMENT.items()}
SOURCE_LABELS = {"prediction": "Customer Prediction", "what-if": "What-If scenario"}
OUTCOME_LABELS = {None: "Unknown", 0: "Repaid (0)", 1: "Defaulted (1)"}
OUTCOME_VALUES = {label: value for value, label in OUTCOME_LABELS.items()}


@st.cache_resource
def init_history_db(path_string):
    return history_db.init_db(path_string)


try:
    init_history_db(str(HISTORY_DB_PATH))
    HISTORY_READY = True
except Exception as db_error:  # read-only folder, locked file, etc.
    HISTORY_READY = False
    HISTORY_ERROR = str(db_error)


def clean_float(value, fallback=0.0):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    return number if np.isfinite(number) else fallback


def feature_label(name):
    return FEATURE_LABELS.get(name, name)


def default_inputs():
    """Training medians stored in the model bundle."""
    return {name: clean_float(medians.get(name, 0.0)) for name in features}


def predict_probabilities(frame):
    return model.predict_proba(frame[features])[:, 1].astype(float)


def extract_shap(input_df):
    """Return (samples x features SHAP matrix for class 1, base value)."""
    shap_values = explainer.shap_values(input_df[features])
    if isinstance(shap_values, list):
        matrix = np.asarray(shap_values[1])
    else:
        shap_array = np.asarray(shap_values)
        if shap_array.ndim == 3:
            matrix = shap_array[:, :, 1]
        elif shap_array.ndim == 2:
            matrix = shap_array
        else:
            raise ValueError(f"Unexpected SHAP output shape: {shap_array.shape}")

    expected = np.asarray(explainer.expected_value).flatten()
    base_value = float(expected[1] if expected.size > 1 else expected[0])
    return matrix.astype(float), base_value


def score_customer(inputs):
    """Run the real model and SHAP explainer for one customer."""
    input_df = pd.DataFrame([inputs], columns=features).astype(float)
    probability = float(predict_probabilities(input_df)[0])
    shap_matrix, base_value = extract_shap(input_df)
    return {
        "inputs": {name: float(input_df.iloc[0][name]) for name in features},
        "probability": probability,
        "prediction": int(probability >= threshold),
        "level": classify_risk(probability, threshold),
        "shap": shap_matrix[0],
        "base_value": base_value,
    }


def contribution_frame(inputs, shap_vector):
    return pd.DataFrame(
        {
            "Feature": features,
            "Customer Value": [float(inputs.get(name, np.nan)) for name in features],
            "SHAP Contribution": np.asarray(shap_vector, dtype=float),
        }
    )


def save_result(result, reference, source, note=""):
    if not HISTORY_READY:
        return None
    return history_db.save_prediction(
        HISTORY_DB_PATH,
        reference=reference,
        source=source,
        probability=result["probability"],
        threshold=threshold,
        risk_level=result["level"],
        predicted_class=result["prediction"],
        inputs=result["inputs"],
        shap_payload={
            "base_value": result["base_value"],
            "values": {name: float(v) for name, v in zip(features, result["shap"])},
        },
        note=note,
    )


def make_pdf(result, reference, created_at):
    return build_prediction_report(
        reference=reference,
        created_at=created_at,
        probability=result["probability"],
        threshold=threshold,
        risk_level=result["level"],
        predicted_class=result["prediction"],
        inputs=result["inputs"],
        contributions=contribution_frame(result["inputs"], result["shap"]),
        base_value=result["base_value"],
        model_name=MODEL_NAME,
        feature_labels=FEATURE_LABELS,
    )


def pdf_from_record(record):
    """Rebuild a report from a saved history row (uses the stored SHAP values)."""
    inputs = record["inputs"]
    shap_data = record["shap"] if isinstance(record["shap"], dict) else None
    contributions = None
    base_value = None
    if shap_data and shap_data.get("values"):
        names = [n for n in inputs if n in shap_data["values"]]
        contributions = pd.DataFrame(
            {
                "Feature": names,
                "Customer Value": [float(inputs[n]) for n in names],
                "SHAP Contribution": [float(shap_data["values"][n]) for n in names],
            }
        )
        base_value = shap_data.get("base_value")
    return build_prediction_report(
        reference=record["reference"],
        created_at=pd.Timestamp(record["created_at"]).to_pydatetime(),
        probability=float(record["probability"]),
        threshold=float(record["threshold"]),
        risk_level=record["risk_level"],
        predicted_class=int(record["predicted_class"]),
        inputs=inputs,
        contributions=contributions,
        base_value=base_value,
        model_name=MODEL_NAME,
        feature_labels=FEATURE_LABELS,
    )


@st.cache_data(max_entries=32, show_spinner=False)
def scenario_pdf_bytes(input_items, reference, stamp):
    """Cached so the What-If page doesn't rebuild the PDF on every rerun."""
    return make_pdf(score_customer(dict(input_items)), reference, stamp)


@st.cache_data(max_entries=64, show_spinner=False)
def history_pdf_bytes(record_id, created_at_text, _record):
    return pdf_from_record(_record)


def load_history():
    if not HISTORY_READY:
        return pd.DataFrame(columns=history_db.COLUMNS)
    return history_db.load_predictions(HISTORY_DB_PATH)


def history_inputs(history):
    """Expand the saved inputs into one numeric column per model feature."""
    if history.empty:
        return pd.DataFrame(columns=features)
    expanded = pd.DataFrame(list(history["inputs"]), index=history.index)
    return expanded.reindex(columns=features).apply(pd.to_numeric, errors="coerce")


def safe_filename(text, fallback="customer"):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (text or "").strip()).strip("_")
    return cleaned[:40] or fallback


def empty_state(icon, title, text):
    render_html(
        f'<div class="empty-state"><div class="ic">{icon}</div>'
        f"<h4>{escape(title)}</h4><p>{escape(text)}</p></div>"
    )


def delta_pill(delta):
    if abs(delta) < 0.0005:
        return '<span class="delta-pill flat">● No change</span>'
    direction = "up" if delta > 0 else "down"
    arrow = "▲" if delta > 0 else "▼"
    return f'<span class="delta-pill {direction}">{arrow} {delta * 100:+.2f} pts</span>'


@st.cache_data(show_spinner="Scoring the training portfolio with the FinGuard model…")
def score_training_portfolio(path_string, model_key, feature_tuple):
    """Score every complete row of the processed training data with the real model."""
    frame = load_training_data(path_string)
    if frame is None or not set(feature_tuple).issubset(frame.columns):
        return None
    keep = list(feature_tuple) + ([TARGET_COLUMN] if TARGET_COLUMN in frame.columns else [])
    scored = frame[keep].apply(pd.to_numeric, errors="coerce").dropna(subset=list(feature_tuple))
    scored = scored.reset_index(drop=True)
    probabilities = []
    for start in range(0, len(scored), 20000):
        chunk = scored.iloc[start:start + 20000]
        probabilities.append(model.predict_proba(chunk[list(feature_tuple)])[:, 1])
    scored["Default_Probability"] = np.concatenate(probabilities) if probabilities else []
    if TARGET_COLUMN in scored.columns:
        scored = scored.rename(columns={TARGET_COLUMN: "Actual"})
    return scored


def drift_reference_frame():
    """Training data is the drift baseline; validation features are the fallback."""
    if training_df is not None and set(features).issubset(training_df.columns):
        return training_df[features], "processed training data"
    if validation_df is not None and set(features).issubset(validation_df.columns):
        return validation_df[features], "validation export"
    return None, None


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

NAV_ITEMS = {
    "Dashboard": "🏠",
    "Customer Prediction": "👤",
    "What-If Simulator": "🧪",
    "Prediction History": "🗂️",
    "Customer Segmentation": "🧭",
    "Model Monitoring": "📡",
    "Advanced Analytics": "📊",
    "Model Performance": "🎯",
    "About FinGuard": "ℹ️",
}

if "nav" not in st.session_state:
    st.session_state["nav"] = "Dashboard"


def go_to(page_name, **state):
    """Button callback: switch page and carry state (runs before widgets render)."""
    for key, value in state.items():
        st.session_state[key] = value
    st.session_state["nav"] = page_name

with st.sidebar:
    render_html(
        """
        <div class="brand">
            <div class="brand-mark">🛡️</div>
            <div>
                <div class="brand-name">FinGuard</div>
                <div class="brand-tag">AI-Powered Credit Risk Prediction</div>
            </div>
        </div>
        """
    )

    page = st.radio(
        "Navigation",
        list(NAV_ITEMS.keys()),
        format_func=lambda name: f"{NAV_ITEMS[name]}   {name}",
        label_visibility="collapsed",
        key="nav",
    )

    sidebar_history = load_history()
    render_html(
        f"""
        <div class="side-card">
            <span class="status"><span class="pulse"></span>Model loaded</span>
        </div>
        <div class="side-card">
            <div class="k">Saved predictions</div>
            <div class="v">{len(sidebar_history):,}</div>
        </div>
        <div class="side-card">
            <div class="k">Classification threshold</div>
            <div class="v">{threshold:.0%}</div>
        </div>
        <div class="side-card">
            <div class="k">Machine Learning + Explainable AI</div>
        </div>
        """
    )

# =========================================================
# 7. DASHBOARD HOME
# =========================================================

if page == "Dashboard":

    render_html(
        """
        <section class="hero">
            <span class="chip"><span class="pulse"></span>Model online</span>
            <h1>🛡️ FinGuard Dashboard</h1>
            <p class="lead">Credit Risk Prediction and Analytics</p>
            <p class="desc">An intelligent credit risk prediction system powered by Random Forest and Explainable AI.</p>
        </section>
        """
    )

    cards = [kpi_html("Selected Model", "Random Forest", icon="🌲", delay=0)]

    if validation_metrics is not None:
        roc_value = validation_metrics["roc_auc"]
        cards.append(
            kpi_html(
                "Validation ROC-AUC",
                "N/A" if pd.isna(roc_value) else "",
                number=None if pd.isna(roc_value) else roc_value * 100,
                decimals=2,
                suffix="%",
                icon="📈",
                delay=80,
                tone="cyan",
            )
        )
        cards.append(
            kpi_html(
                "Validation Recall",
                number=validation_metrics["recall"] * 100,
                decimals=2,
                suffix="%",
                icon="📡",
                delay=160,
            )
        )
    else:
        cards.append(kpi_html("Validation ROC-AUC", "Unavailable", icon="📈", delay=80))
        cards.append(kpi_html("Validation Recall", "Unavailable", icon="📡", delay=160))

    cards.append(kpi_html("Features", number=len(features), decimals=0, icon="🧩", delay=240, tone="cyan"))
    cards.append(
        kpi_html(
            "Saved Predictions",
            number=len(sidebar_history),
            decimals=0,
            icon="🗂️",
            delay=320,
            note="Stored in the FinGuard history database",
        )
    )
    kpi_grid(cards)

    section_title("Risk Intelligence Toolkit", "Jump straight into the new tools.")
    render_html(
        """
        <div class="feat-grid">
            <div class="feat"><div class="ic">🧪</div><h4>What-If Simulator</h4>
            <p>Change a customer's details and compare risk probabilities and SHAP drivers side by side.</p></div>
            <div class="feat"><div class="ic">📄</div><h4>PDF Reports</h4>
            <p>Download a branded report with the prediction, SHAP explanation and charts for any customer.</p></div>
            <div class="feat"><div class="ic">📡</div><h4>Model Monitoring</h4>
            <p>Track prediction trends, input drift against training data, and model performance.</p></div>
            <div class="feat"><div class="ic">🧭</div><h4>Customer Segmentation</h4>
            <p>Group customers into Low, Medium and High Risk and explore each segment's profile.</p></div>
            <div class="feat"><div class="ic">🗂️</div><h4>Prediction History</h4>
            <p>Search, filter, label, compare and export every saved prediction.</p></div>
        </div>
        """
    )
    jump_cols = st.columns(5)
    for column, target in zip(
        jump_cols,
        ["What-If Simulator", "Prediction History", "Customer Segmentation", "Model Monitoring", "Customer Prediction"],
    ):
        with column:
            st.button(
                f"{NAV_ITEMS[target]} {target}",
                key=f"jump_{target}",
                on_click=go_to,
                args=(target,),
                **STRETCH,
            )

    section_title("Project Overview")
    render_html(
        """
        <div class="feat-grid">
            <div class="feat">
                <div class="ic">🎯</div>
                <h4>Credit Risk Prediction</h4>
                <p>Predict whether a customer may experience serious financial delinquency within two years.</p>
            </div>
            <div class="feat">
                <div class="ic">🤖</div>
                <h4>Machine Learning</h4>
                <p>Random Forest classifier trained using customer financial and credit history data.</p>
            </div>
            <div class="feat">
                <div class="ic">🧠</div>
                <h4>Explainable AI</h4>
                <p>SHAP explanations identify the features influencing individual customer predictions.</p>
            </div>
            <div class="feat">
                <div class="ic">📊</div>
                <h4>Risk Assessment</h4>
                <p>Classify customers based on predicted default probability and the selected classification threshold.</p>
            </div>
        </div>
        """
    )

    if validation_metrics is not None:
        section_title(
            "Validation Snapshot",
            "Calculated from the exported validation predictions.",
        )
        left, right = st.columns(2)
        with left:
            donut_fig, _ = risk_donut(validation_metrics["clean_df"])
            show_chart(donut_fig)
        with right:
            roc_fig = roc_figure(validation_metrics)
            if roc_fig is not None:
                show_chart(roc_fig)
            else:
                st.info("ROC curve needs both default and non-default customers in the validation file.")

    st.divider()
    st.info(
        "Navigate to Customer Prediction to assess an individual "
        "customer's credit risk, or Advanced Analytics to explore "
        "validation results and customer risk patterns."
    )

# =========================================================
# 8. CUSTOMER PREDICTION
# =========================================================

elif page == "Customer Prediction":

    page_header(
        "👤",
        "Customer Credit Risk Assessment",
        "Enter customer financial information to generate a credit risk prediction.",
    )

    section_title("Customer Financial Information")

    # Initialise the form once from the training medians. Other pages (What-If,
    # History) can pre-fill these keys before switching here.
    for feature in features:
        st.session_state.setdefault(f"input_{feature}", clean_float(medians.get(feature, 0)))
    st.session_state.setdefault("pred_reference", "")

    customer_data = {}

    with st.form("customer_prediction_form"):

        ref_col, save_col = st.columns([3, 1])
        with ref_col:
            reference = st.text_input(
                "Customer reference (optional)",
                key="pred_reference",
                placeholder="e.g. Application 10245",
                help="Used to find this prediction later in Prediction History and on the PDF report.",
            )
        with save_col:
            save_to_history = st.checkbox(
                "Save to history",
                value=HISTORY_READY,
                disabled=not HISTORY_READY,
                help="Store the prediction and its SHAP values in the FinGuard database.",
            )

        columns = st.columns(2)

        for index, feature in enumerate(features):
            with columns[index % 2]:
                customer_data[feature] = st.number_input(
                    label=feature_label(feature),
                    min_value=0.0,
                    step=1.0,
                    format="%.3f",
                    key=f"input_{feature}",
                    help=f"Enter the customer's {feature} value.",
                )

        submitted = st.form_submit_button(
            "🔍 Predict Credit Risk",
            **STRETCH,
        )

    if submitted:
        try:
            result = score_customer(customer_data)
            created_at = datetime.now()
            record_id = (
                save_result(result, reference, "prediction") if save_to_history else None
            )
            st.session_state["last_prediction"] = {
                **result,
                "reference": (reference or "").strip(),
                "created_at": created_at,
                "record_id": record_id,
            }
            st.session_state.pop("last_prediction_pdf", None)
            if record_id:
                st.toast(f"Saved to Prediction History (#{record_id})", icon="🗂️")
        except Exception as error:
            st.error(f"Prediction error: {error}")

    current = st.session_state.get("last_prediction")

    if current is not None:
        probability = current["probability"]
        prediction = current["prediction"]
        level = current["level"]
        customer_shap = current["shap"]
        base_value = current["base_value"]
        input_df = pd.DataFrame([current["inputs"]], columns=features)

        section_title(
            "Prediction Results",
            (
                f"{current['reference'] or 'Unnamed customer'} · "
                f"{current['created_at']:%d %b %Y, %H:%M}"
                + (f" · history #{current['record_id']}" if current.get("record_id") else "")
            ),
        )

        gauge_col, detail_col = st.columns([1, 1])

        with gauge_col:
            show_chart(risk_gauge(probability, threshold))

        with detail_col:
            if prediction == 1:
                headline = "⚠️ HIGH RISK – Potential Serious Delinquency"
                detail = "The default probability is at or above the selected threshold."
            elif level == "Medium":
                headline = "🟡 MEDIUM RISK – Approaching the selected threshold"
                detail = "Below the threshold, but above half of it."
            else:
                headline = "✅ LOW RISK – Below the selected threshold"
                detail = "The default probability is well under the threshold."

            render_html(
                f"""
                <div class="banner {level.lower()}">
                    <div>{risk_badge(level)}</div>
                    <div class="headline">{escape(headline)}</div>
                    <div class="detail">{escape(detail)}</div>
                    {risk_meter(probability, threshold, level)}
                </div>
                """
            )

            kpi_grid(
                [
                    kpi_html(
                        "Default Probability",
                        number=probability * 100,
                        decimals=2,
                        suffix="%",
                        icon="📉",
                        tone=level.lower(),
                    ),
                    kpi_html(
                        "Risk Threshold",
                        number=threshold * 100,
                        decimals=0,
                        suffix="%",
                        icon="🚦",
                        delay=80,
                        tone="cyan",
                    ),
                    kpi_html(
                        "Predicted Class",
                        number=prediction,
                        decimals=0,
                        icon="🏷️",
                        delay=160,
                        note="1 = high risk, 0 = below threshold",
                    ),
                ]
            )

        st.caption(
            "The probability is a model estimate, not a guarantee "
            "of future repayment."
        )

        # Actions: PDF report, What-If, History
        if "last_prediction_pdf" not in st.session_state:
            try:
                st.session_state["last_prediction_pdf"] = make_pdf(
                    current, current["reference"], current["created_at"]
                )
            except Exception as error:
                st.session_state["last_prediction_pdf"] = None
                st.warning(f"PDF report could not be generated: {error}")

        action_pdf, action_whatif, action_history = st.columns(3)
        with action_pdf:
            if st.session_state.get("last_prediction_pdf"):
                st.download_button(
                    "📄 Download PDF report",
                    data=st.session_state["last_prediction_pdf"],
                    file_name=(
                        f"FinGuard_{safe_filename(current['reference'])}_"
                        f"{current['created_at']:%Y%m%d_%H%M}.pdf"
                    ),
                    mime="application/pdf",
                    **STRETCH,
                )
        with action_whatif:
            st.button(
                "🧪 Simulate changes in What-If",
                on_click=go_to,
                args=("What-If Simulator",),
                kwargs={
                    "whatif_baseline": dict(current["inputs"]),
                    "whatif_baseline_label": current["reference"] or "Latest prediction",
                    "whatif_source": "Sent from another page",
                    "whatif_reset": True,
                },
                **STRETCH,
            )
        with action_history:
            st.button(
                "🗂️ Open Prediction History",
                on_click=go_to,
                args=("Prediction History",),
                **STRETCH,
            )

        # SHAP explanation
        section_title(
            "🧠 Explainable AI – SHAP Analysis",
            "Understand which customer features influenced this prediction.",
        )

        explanation = shap.Explanation(
            values=customer_shap,
            base_values=base_value,
            data=input_df.iloc[0].values,
            feature_names=features,
        )

        tab_interactive, tab_classic, tab_table = st.tabs(
            [
                "Interactive explanation",
                "Classic SHAP waterfall",
                "Feature contribution details",
            ]
        )

        with tab_interactive:
            show_chart(
                shap_waterfall_figure(
                    customer_shap,
                    base_value,
                    input_df.iloc[0].values,
                    features,
                )
            )
            st.caption(
                "Red bars push the model output higher; green bars "
                "push it lower. Hover a bar for its exact value."
            )

        with tab_classic:
            st.subheader("Individual Customer Risk Explanation")
            plt.subplots(figsize=(10, 6))
            shap.plots.waterfall(explanation, show=False)
            classic_fig = plt.gcf()
            style_shap_figure(classic_fig)
            st.pyplot(classic_fig)
            plt.close(classic_fig)

        with tab_table:
            contribution_df = contribution_frame(current["inputs"], customer_shap)
            contribution_df["Effect"] = np.where(
                contribution_df["SHAP Contribution"] > 0,
                "Increases model output",
                np.where(
                    contribution_df["SHAP Contribution"] < 0,
                    "Decreases model output",
                    "No contribution",
                ),
            )
            contribution_df = contribution_df.reindex(
                contribution_df["SHAP Contribution"].abs().sort_values(ascending=False).index
            )

            show_table(
                contribution_df,
                column_config={
                    "Customer Value": st.column_config.NumberColumn(format="%.3f"),
                    "SHAP Contribution": st.column_config.NumberColumn(format="%.4f"),
                },
            )

        st.info(
            "SHAP contribution direction depends on the model output "
            "being explained. Positive contributions move the output "
            "higher; negative contributions move it lower."
        )

# =========================================================
# 8b. WHAT-IF RISK SIMULATOR
# =========================================================

elif page == "What-If Simulator":

    page_header(
        "🧪",
        "What-If Risk Simulator",
        "Change a customer's details and see how the model's default probability "
        "and SHAP drivers respond.",
    )

    # ---- Choose the baseline customer -------------------------------------
    history_all = load_history()
    baseline_options = ["Training medians"]
    if st.session_state.get("last_prediction") is not None:
        baseline_options.insert(0, "Latest prediction")
    if not history_all.empty:
        baseline_options.append("Saved prediction")
    if st.session_state.get("whatif_baseline") is not None:
        baseline_options.insert(0, "Sent from another page")

    source_col, pick_col = st.columns([1, 2])
    with source_col:
        baseline_source = st.selectbox("Baseline customer", baseline_options, key="whatif_source")

    baseline_inputs = default_inputs()
    baseline_label = "Training medians"
    if baseline_source == "Sent from another page":
        baseline_inputs = {**baseline_inputs, **st.session_state["whatif_baseline"]}
        baseline_label = st.session_state.get("whatif_baseline_label", "Selected customer")
    elif baseline_source == "Latest prediction":
        baseline_inputs = dict(st.session_state["last_prediction"]["inputs"])
        baseline_label = st.session_state["last_prediction"]["reference"] or "Latest prediction"
    elif baseline_source == "Saved prediction":
        with pick_col:
            record_labels = {
                int(row.id): (
                    f"#{int(row.id)} · {row.reference or 'Unnamed'} · "
                    f"{row.probability:.1%} {row.risk_level} · {row.created_at:%d %b %H:%M}"
                )
                for row in history_all.itertuples()
            }
            chosen_id = st.selectbox(
                "Saved prediction",
                list(record_labels),
                format_func=record_labels.get,
                key="whatif_record",
            )
        chosen = history_all.loc[history_all["id"] == chosen_id].iloc[0]
        baseline_inputs = {**baseline_inputs, **chosen["inputs"]}
        baseline_label = chosen["reference"] or f"History #{chosen_id}"
    with pick_col:
        if baseline_source != "Saved prediction":
            st.caption(f"Baseline: **{baseline_label}**. Scenario values start from this customer.")

    # Reset scenario widgets when the baseline changes.
    baseline_signature = (baseline_source, baseline_label, tuple(round(baseline_inputs[f], 6) for f in features))
    widgets_missing = any(f"whatif_{f}" not in st.session_state for f in features)
    if (
        st.session_state.pop("whatif_reset", False)
        or widgets_missing
        or st.session_state.get("whatif_signature") != baseline_signature
    ):
        for feature in features:
            st.session_state[f"whatif_{feature}"] = float(baseline_inputs[feature])
        st.session_state["whatif_signature"] = baseline_signature

    # ---- Scenario editor ----------------------------------------------------
    section_title("Scenario Editor", "Adjust any value. Changed fields are compared with the baseline.")

    scenario_inputs = {}
    with st.container(border=True):
        editor_cols = st.columns(3)
        for index, feature in enumerate(features):
            with editor_cols[index % 3]:
                scenario_inputs[feature] = st.number_input(
                    feature_label(feature),
                    min_value=0.0,
                    step=1.0 if baseline_inputs[feature] >= 5 else 0.05,
                    format="%.3f",
                    key=f"whatif_{feature}",
                )
        reset_col, _ = st.columns([1, 3])
        with reset_col:
            if st.button("↺ Reset to baseline", **STRETCH):
                st.session_state["whatif_reset"] = True
                st.rerun()

    try:
        base_result = score_customer(baseline_inputs)
        scenario_result = score_customer(scenario_inputs)
    except Exception as error:
        st.error(f"Simulation error: {error}")
        st.stop()

    delta = scenario_result["probability"] - base_result["probability"]
    changed = [f for f in features if not np.isclose(scenario_inputs[f], baseline_inputs[f])]

    # ---- Side-by-side comparison -------------------------------------------
    section_title("Risk Comparison")

    def compare_card(tag, result):
        return (
            f'<div class="compare-card {result["level"].lower()}">'
            f'<div class="tag">{escape(tag)}</div>'
            f'<div class="big">{result["probability"]:.2%}</div>'
            f"{risk_badge(result['level'])}"
            f"{risk_meter(result['probability'], threshold, result['level'])}</div>"
        )

    render_html(
        '<div class="compare-grid">'
        + compare_card(f"Baseline · {baseline_label}", base_result)
        + f'<div class="compare-arrow">➜<br>{delta_pill(delta)}</div>'
        + compare_card("What-If scenario", scenario_result)
        + "</div>"
    )

    kpi_grid(
        [
            kpi_html("Probability change", f"{delta * 100:+.2f} pts", icon="↕️",
                     tone="high" if delta > 0 else "low" if delta < 0 else "violet"),
            kpi_html("Relative change",
                     f"{(delta / base_result['probability'] * 100):+.1f}%" if base_result["probability"] > 0 else "N/A",
                     icon="📐", delay=70, tone="cyan"),
            kpi_html("Fields changed", number=len(changed), decimals=0, icon="✏️", delay=140),
            kpi_html("Risk band", f"{base_result['level']} → {scenario_result['level']}", icon="🚦", delay=210,
                     tone=scenario_result["level"].lower()),
        ]
    )

    if changed:
        change_table = pd.DataFrame(
            {
                "Feature": [feature_label(f) for f in changed],
                "Baseline": [baseline_inputs[f] for f in changed],
                "Scenario": [scenario_inputs[f] for f in changed],
            }
        )
        change_table["Change"] = change_table["Scenario"] - change_table["Baseline"]
        show_table(
            change_table,
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["Baseline", "Scenario", "Change"]},
        )
    else:
        st.info("Change any value in the Scenario Editor to see its effect on the prediction.")

    # ---- SHAP comparison ---------------------------------------------------
    tab_shap, tab_sens, tab_save = st.tabs(
        ["SHAP driver comparison", "Sensitivity curve", "Save & export"]
    )

    with tab_shap:
        shap_compare = pd.DataFrame(
            {
                "Feature": [feature_label(f) for f in features],
                "Baseline": base_result["shap"],
                "Scenario": scenario_result["shap"],
            }
        )
        shap_compare["Shift"] = shap_compare["Scenario"] - shap_compare["Baseline"]
        shap_compare = shap_compare.reindex(
            (shap_compare[["Baseline", "Scenario"]].abs().max(axis=1)).sort_values().index
        )
        shap_fig = go.Figure()
        shap_fig.add_bar(y=shap_compare["Feature"], x=shap_compare["Baseline"], orientation="h",
                         name="Baseline", marker_color="#8B5CF6")
        shap_fig.add_bar(y=shap_compare["Feature"], x=shap_compare["Scenario"], orientation="h",
                         name="Scenario", marker_color="#38BDF8")
        style_figure(shap_fig, height=max(380, 46 * len(features) + 80), legend=True)
        shap_fig.update_layout(barmode="group", title="SHAP contribution per feature",
                               xaxis_title="SHAP contribution (positive raises risk)")
        round_bars(shap_fig, 5)
        show_chart(shap_fig)

        movers = shap_compare.reindex(shap_compare["Shift"].abs().sort_values(ascending=False).index).head(5)
        if movers["Shift"].abs().max() > 0:
            st.caption("Biggest SHAP shifts: " + ", ".join(
                f"{row.Feature} ({row.Shift:+.4f})" for row in movers.itertuples() if row.Shift != 0
            ))

    with tab_sens:
        sweep_feature = st.selectbox(
            "Feature to sweep", features, format_func=feature_label,
            index=features.index(changed[0]) if changed else 0, key="whatif_sweep",
        )
        current_value = scenario_inputs[sweep_feature]
        reference_frame, _ = drift_reference_frame()
        if reference_frame is not None:
            series = pd.to_numeric(reference_frame[sweep_feature], errors="coerce").dropna()
            low_bound, high_bound = float(series.quantile(0.01)), float(series.quantile(0.99))
        else:
            low_bound, high_bound = 0.0, max(current_value * 2, 1.0)
        low_bound = min(low_bound, current_value)
        high_bound = max(high_bound, current_value, low_bound + 1e-6)
        grid = np.unique(np.append(np.linspace(low_bound, high_bound, 60), current_value))
        sweep_df = pd.DataFrame([scenario_inputs] * len(grid), columns=features)
        sweep_df[sweep_feature] = grid
        sweep_prob = predict_probabilities(sweep_df)

        sens_fig = go.Figure()
        sens_fig.add_hrect(y0=0, y1=threshold / 2 * 100, fillcolor="rgba(52,211,153,0.08)", line_width=0)
        sens_fig.add_hrect(y0=threshold / 2 * 100, y1=threshold * 100, fillcolor="rgba(251,191,36,0.08)", line_width=0)
        sens_fig.add_hrect(y0=threshold * 100, y1=100, fillcolor="rgba(251,113,133,0.08)", line_width=0)
        sens_fig.add_scatter(x=grid, y=sweep_prob * 100, mode="lines", line=dict(color="#A78BFA", width=3, shape="spline"),
                             fill="tozeroy", fillcolor="rgba(139,92,246,0.18)", name="Default probability",
                             hovertemplate="%{x:,.3f} → %{y:.2f}%<extra></extra>")
        sens_fig.add_scatter(x=[current_value], y=[scenario_result["probability"] * 100], mode="markers",
                             marker=dict(size=14, color="#F0ABFC", line=dict(color="#fff", width=2)),
                             name="Scenario value", hovertemplate="Scenario %{x:,.3f} → %{y:.2f}%<extra></extra>")
        sens_fig.add_hline(y=threshold * 100, line_dash="dash", line_color="#FFFFFF",
                           annotation_text=f"Threshold {threshold:.0%}", annotation_font_color="#FFFFFF")
        style_figure(sens_fig, height=400, legend=True)
        sens_fig.update_layout(title=f"Default probability as {feature_label(sweep_feature)} changes",
                               xaxis_title=feature_label(sweep_feature), yaxis_title="Default probability (%)",
                               yaxis_range=[0, max(100 * float(sweep_prob.max()) * 1.15, threshold * 115)])
        show_chart(sens_fig)
        st.caption(
            "Every point is a real model prediction with all other scenario values held fixed. "
            "Range: 1st–99th percentile of the training data."
        )

    with tab_save:
        save_ref = st.text_input("Scenario name", value=f"What-If · {baseline_label}", key="whatif_save_ref")
        save_note = st.text_input(
            "Note", value=", ".join(f"{feature_label(f)} → {scenario_inputs[f]:,.3g}" for f in changed)[:250],
            key="whatif_save_note",
        )
        save_col, pdf_col, send_col = st.columns(3)
        with save_col:
            if st.button("💾 Save scenario to history", disabled=not HISTORY_READY, **STRETCH):
                record_id = save_result(scenario_result, save_ref, "what-if", note=save_note)
                st.toast(f"Scenario saved (#{record_id})", icon="💾")
        with pdf_col:
            try:
                scenario_pdf = scenario_pdf_bytes(
                    tuple((f, float(scenario_inputs[f])) for f in features),
                    save_ref,
                    datetime.now().replace(second=0, microsecond=0),
                )
                st.download_button(
                    "📄 Download scenario PDF", data=scenario_pdf,
                    file_name=f"FinGuard_whatif_{safe_filename(save_ref)}.pdf",
                    mime="application/pdf", **STRETCH,
                )
            except Exception as error:
                st.warning(f"PDF report could not be generated: {error}")
        with send_col:
            st.button(
                "👤 Use in Customer Prediction",
                on_click=go_to,
                args=("Customer Prediction",),
                kwargs={**{f"input_{f}": float(scenario_inputs[f]) for f in features},
                        "pred_reference": save_ref},
                **STRETCH,
            )
        st.caption("What-If scenarios are stored with source “what-if” and are excluded from drift monitoring by default.")

# =========================================================
# 8c. PREDICTION HISTORY
# =========================================================

elif page == "Prediction History":

    page_header(
        "🗂️",
        "Prediction History",
        "Every saved prediction with its inputs and SHAP values. Search, filter, label outcomes, compare and export.",
    )

    if not HISTORY_READY:
        st.error(f"The history database could not be opened: {HISTORY_ERROR}")
        st.stop()

    history_all = load_history()

    if history_all.empty:
        empty_state(
            "🗂️", "No predictions saved yet",
            "Run a prediction on the Customer Prediction page with “Save to history” ticked, "
            "or save a What-If scenario.",
        )
        st.button("👤 Go to Customer Prediction", on_click=go_to, args=("Customer Prediction",))
        st.stop()

    # ---- Filters ------------------------------------------------------------
    with st.container(border=True):
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search = st.text_input("🔎 Search reference or note", key="hist_search")
        with f2:
            risk_filter = st.multiselect("Risk level", ["Low", "Medium", "High"],
                                         default=["Low", "Medium", "High"], key="hist_risk")
        with f3:
            source_values = sorted(history_all["source"].unique())
            source_filter = st.multiselect("Source", source_values, default=source_values,
                                           format_func=lambda s: SOURCE_LABELS.get(s, s), key="hist_source")
        f4, f5, f6 = st.columns([2, 2, 1])
        min_day = history_all["created_at"].min().date()
        max_day = history_all["created_at"].max().date()
        with f4:
            date_range = st.date_input("Date range", value=(min_day, max_day),
                                       min_value=min_day, max_value=max_day, key="hist_dates")
        with f5:
            prob_range = st.slider("Default probability (%)", 0.0, 100.0, (0.0, 100.0), 0.5, key="hist_prob")
        with f6:
            outcome_filter = st.selectbox("Outcome", ["All", "Labelled", "Unlabelled"], key="hist_outcome")

    filtered = history_all[
        history_all["risk_level"].isin(risk_filter)
        & history_all["source"].isin(source_filter)
        & history_all["probability"].between(prob_range[0] / 100, prob_range[1] / 100)
    ]
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1]) + timedelta(days=1)
        filtered = filtered[(filtered["created_at"] >= start) & (filtered["created_at"] < end)]
    if search.strip():
        needle = search.strip().lower()
        filtered = filtered[
            filtered["reference"].str.lower().str.contains(needle, regex=False)
            | filtered["note"].str.lower().str.contains(needle, regex=False)
            | filtered["id"].astype(str).eq(needle.lstrip("#"))
        ]
    if outcome_filter == "Labelled":
        filtered = filtered[filtered["actual_outcome"].notna()]
    elif outcome_filter == "Unlabelled":
        filtered = filtered[filtered["actual_outcome"].isna()]

    kpi_grid(
        [
            kpi_html("Matching records", number=len(filtered), decimals=0, icon="🗂️",
                     note=f"of {len(history_all):,} saved"),
            kpi_html("Average probability",
                     number=filtered["probability"].mean() * 100 if len(filtered) else None,
                     value="N/A", decimals=2, suffix="%", icon="📉", delay=70, tone="cyan"),
            kpi_html("High risk", number=int((filtered["risk_level"] == "High").sum()), decimals=0,
                     icon="🚨", delay=140, tone="high"),
            kpi_html("Outcomes labelled", number=int(filtered["actual_outcome"].notna().sum()), decimals=0,
                     icon="🏷️", delay=210, tone="low"),
        ]
    )

    if filtered.empty:
        empty_state("🔎", "No records match these filters", "Widen the date range or clear the search.")
        st.stop()

    # ---- Editable table ------------------------------------------------------
    section_title("Records", "Tick rows to compare, export a PDF or delete. Edit Note and Outcome, then save.")

    table = pd.DataFrame(
        {
            "Select": False,
            "ID": filtered["id"].astype(int),
            "Date": filtered["created_at"],
            "Reference": filtered["reference"],
            "Source": filtered["source"].map(lambda s: SOURCE_LABELS.get(s, s)),
            "Probability": filtered["probability"] * 100,
            "Risk": filtered["risk_level"],
            "Class": filtered["predicted_class"].astype(int),
            "Outcome": filtered["actual_outcome"].map(
                lambda v: OUTCOME_LABELS[None] if pd.isna(v) else OUTCOME_LABELS[int(v)]
            ),
            "Note": filtered["note"],
        }
    ).reset_index(drop=True)

    edited = st.data_editor(
        table,
        hide_index=True,
        key=f"hist_editor_{st.session_state.get('hist_version', 0)}_{hash(tuple(table['ID']))}",
        disabled=["ID", "Date", "Reference", "Source", "Probability", "Risk", "Class"],
        column_config={
            "Select": st.column_config.CheckboxColumn("✓", width="small"),
            "Date": st.column_config.DatetimeColumn(format="DD MMM YYYY, HH:mm"),
            "Probability": st.column_config.ProgressColumn("Probability", format="%.2f%%", min_value=0, max_value=100),
            "Outcome": st.column_config.SelectboxColumn(options=list(OUTCOME_VALUES), required=True),
            "Note": st.column_config.TextColumn(max_chars=500),
        },
        **STRETCH,
    )

    selected_ids = edited.loc[edited["Select"], "ID"].astype(int).tolist()

    changes = {}
    for original, new in zip(table.itertuples(), edited.itertuples()):
        fields = {}
        if (new.Note or "") != (original.Note or ""):
            fields["note"] = new.Note or ""
        if new.Outcome != original.Outcome:
            fields["actual_outcome"] = OUTCOME_VALUES[new.Outcome]
        if fields:
            changes[int(original.ID)] = fields

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button(f"💾 Save edits ({len(changes)})", disabled=not changes, **STRETCH):
            history_db.update_records(HISTORY_DB_PATH, changes)
            st.session_state["hist_version"] = st.session_state.get("hist_version", 0) + 1
            st.toast(f"Updated {len(changes)} record(s)", icon="✅")
            st.rerun()
    with b2:
        export_df = history_db.export_frame(filtered)
        st.download_button(
            "⬇️ Export filtered CSV",
            data=export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"finguard_history_{datetime.now():%Y%m%d_%H%M}.csv",
            mime="text/csv",
            **STRETCH,
        )
    with b3:
        if len(selected_ids) == 1:
            record = history_all.loc[history_all["id"] == selected_ids[0]].iloc[0]
            try:
                st.download_button(
                    f"📄 PDF for #{selected_ids[0]}",
                    data=history_pdf_bytes(int(selected_ids[0]), str(record["created_at"]), _record=record),
                    file_name=f"FinGuard_{safe_filename(record['reference'], f'record_{selected_ids[0]}')}.pdf",
                    mime="application/pdf",
                    **STRETCH,
                )
            except Exception as error:
                st.warning(f"PDF failed: {error}")
        else:
            st.button("📄 PDF (select 1 row)", disabled=True, **STRETCH)
    with b4:
        confirm_delete = st.toggle("Confirm delete", key="hist_confirm_delete", disabled=not selected_ids)
        if st.button(f"🗑️ Delete selected ({len(selected_ids)})",
                     disabled=not (selected_ids and confirm_delete), **STRETCH):
            removed = history_db.delete_records(HISTORY_DB_PATH, selected_ids)
            st.session_state["hist_version"] = st.session_state.get("hist_version", 0) + 1
            st.toast(f"Deleted {removed} record(s)", icon="🗑️")
            st.rerun()

    if len(selected_ids) == 1:
        record = history_all.loc[history_all["id"] == selected_ids[0]].iloc[0]
        st.button(
            f"🧪 Open #{selected_ids[0]} in What-If Simulator",
            on_click=go_to,
            args=("What-If Simulator",),
            kwargs={
                "whatif_baseline": dict(record["inputs"]),
                "whatif_baseline_label": record["reference"] or f"History #{selected_ids[0]}",
                "whatif_source": "Sent from another page",
                "whatif_reset": True,
            },
        )

    # ---- Compare -------------------------------------------------------------
    section_title("Compare Predictions", "Select 2 to 4 rows in the table above.")

    if not 2 <= len(selected_ids) <= 4:
        st.info(f"{len(selected_ids)} row(s) selected. Tick 2–4 rows to compare them side by side.")
    else:
        chosen = history_all.set_index("id").loc[selected_ids]
        names = [f"#{i} {chosen.loc[i, 'reference'] or ''}".strip() for i in selected_ids]
        palette = ["#8B5CF6", "#38BDF8", "#E879F9", "#34D399"]

        render_html(
            '<div class="seg-grid">'
            + "".join(
                f'<div class="compare-card {chosen.loc[i, "risk_level"].lower()}">'
                f'<div class="tag">{escape(name)}</div>'
                f'<div class="big">{chosen.loc[i, "probability"]:.2%}</div>'
                f"{risk_badge(chosen.loc[i, 'risk_level'])}"
                f"{risk_meter(chosen.loc[i, 'probability'], chosen.loc[i, 'threshold'], chosen.loc[i, 'risk_level'])}</div>"
                for i, name in zip(selected_ids, names)
            )
            + "</div>"
        )

        inputs_table = pd.DataFrame(
            {name: [chosen.loc[i, "inputs"].get(f, np.nan) for f in features] for i, name in zip(selected_ids, names)},
            index=[feature_label(f) for f in features],
        )
        inputs_table.index.name = "Feature"
        c_left, c_right = st.columns([1, 1])
        with c_left:
            st.dataframe(inputs_table.style.format("{:,.3f}").background_gradient(axis=1, cmap="Purples"),
                         **STRETCH)
        with c_right:
            shap_fig = go.Figure()
            for color, i, name in zip(palette, selected_ids, names):
                shap_data = chosen.loc[i, "shap"]
                if isinstance(shap_data, dict) and shap_data.get("values"):
                    shap_fig.add_bar(
                        y=[feature_label(f) for f in features],
                        x=[shap_data["values"].get(f, 0.0) for f in features],
                        orientation="h", name=name, marker_color=color,
                    )
            style_figure(shap_fig, height=max(380, 40 * len(features) + 80), legend=True)
            shap_fig.update_layout(barmode="group", title="SHAP contributions compared")
            show_chart(shap_fig)

        compare_export = history_db.export_frame(history_all[history_all["id"].isin(selected_ids)])
        st.download_button(
            "⬇️ Export comparison CSV",
            data=compare_export.to_csv(index=False).encode("utf-8"),
            file_name="finguard_comparison.csv",
            mime="text/csv",
        )

# =========================================================
# 8d. CUSTOMER SEGMENTATION
# =========================================================

elif page == "Customer Segmentation":

    page_header(
        "🧭",
        "Customer Segmentation",
        "Classify customers into Low, Medium and High Risk using the model's default probability, "
        "then explore what sets each segment apart.",
    )

    # ---- Portfolio sources (all real data scored by the model) -------------
    portfolios = {}
    if training_df is not None and set(features).issubset(training_df.columns):
        portfolios["Training portfolio (scored by model)"] = "training"
    if validation_metrics is not None:
        portfolios["Validation predictions"] = "validation"
    history_all = load_history()
    if not history_all.empty:
        portfolios["Saved prediction history"] = "history"

    if not portfolios:
        empty_state("🧭", "No customer data available",
                    "Add the processed training data, the validation export, or save some predictions first.")
        st.stop()

    with st.container(border=True):
        p1, p2 = st.columns([2, 3])
        with p1:
            portfolio_name = st.selectbox("Customer portfolio", list(portfolios), key="seg_portfolio")
        with p2:
            default_low, default_high = float(threshold / 2), float(threshold)
            cut_low, cut_high = st.slider(
                "Segment cut-offs (default probability)",
                0.0, 1.0, (round(default_low, 2), round(default_high, 2)), 0.01,
                key="seg_cuts",
                help="Default: Low below half the threshold, High at or above the model threshold.",
            )
            if cut_high <= cut_low:
                cut_high = min(cut_low + 0.01, 1.0)

    kind = portfolios[portfolio_name]
    if kind == "training":
        portfolio = score_training_portfolio(str(TRAINING_DATA_PATH), str(MODEL_PATH), tuple(features))
    elif kind == "validation":
        portfolio = validation_metrics["clean_df"].copy()
        portfolio["Default_Probability"] = validation_metrics["y_prob"].values
        portfolio["Actual"] = validation_metrics["y_true"].values
    else:
        portfolio = history_inputs(history_all)
        portfolio["Default_Probability"] = history_all["probability"].values
        portfolio["Actual"] = history_all["actual_outcome"].values
        portfolio["Reference"] = history_all["reference"].values

    if portfolio is None or portfolio.empty:
        st.warning("This portfolio has no rows that can be scored.")
        st.stop()

    portfolio = portfolio.copy()
    portfolio["Segment"] = monitoring.assign_segments(portfolio["Default_Probability"].values, cut_low, cut_high).values
    profile_features = [f for f in features if f in portfolio.columns and portfolio[f].notna().any()]
    has_actual = "Actual" in portfolio.columns and portfolio["Actual"].notna().any()

    # ---- Segment cards ------------------------------------------------------
    total = len(portfolio)
    cards_html = []
    for delay, segment in enumerate(monitoring.SEGMENT_ORDER):
        part = portfolio[portfolio["Segment"] == segment]
        share = len(part) / total if total else 0
        tone = segment.split()[0].lower()
        actual_line = ""
        if has_actual:
            labelled = pd.to_numeric(part["Actual"], errors="coerce").dropna()
            rate = f"{labelled.mean():.1%}" if len(labelled) else "–"
            actual_line = f'<div class="row"><span>Actual default rate</span><b>{rate}</b></div>'
        avg_prob = f"{part['Default_Probability'].mean():.1%}" if len(part) else "–"
        cards_html.append(
            f'<div class="seg-card {tone}" style="--delay:{delay * 90}ms">'
            f"<h4>{risk_badge(segment.split()[0])}</h4>"
            f'<div class="num">{len(part):,}</div>'
            f'<div class="row"><span>Share of portfolio</span><b>{share:.1%}</b></div>'
            f'<div class="row"><span>Avg. predicted probability</span><b>{avg_prob}</b></div>'
            f"{actual_line}"
            f'<div class="seg-bar"><span style="--w:{share * 100:.1f}%"></span></div></div>'
        )
    render_html('<div class="seg-grid">' + "".join(cards_html) + "</div>")
    st.caption(
        f"{total:,} customers · Low < {cut_low:.0%} ≤ Medium < {cut_high:.0%} ≤ High · "
        f"model threshold {threshold:.0%}"
    )

    tab_dist, tab_profile, tab_explore, tab_table = st.tabs(
        ["Distribution", "Segment profiles", "Feature explorer", "Segment drill-down"]
    )

    counts = (
        portfolio["Segment"].value_counts().reindex(monitoring.SEGMENT_ORDER, fill_value=0)
        .rename_axis("Segment").reset_index(name="Customers")
    )

    with tab_dist:
        d1, d2 = st.columns(2)
        with d1:
            donut = px.pie(counts, names="Segment", values="Customers", hole=0.62, title="Customers per segment",
                           color="Segment", color_discrete_map=RISK_COLORS,
                           category_orders={"Segment": monitoring.SEGMENT_ORDER})
            donut.update_traces(sort=False, textinfo="percent", textfont=dict(color="#0B0F2A", size=13),
                                marker=dict(line=dict(color="#070B1F", width=3)),
                                hovertemplate="%{label}<br>%{value:,} customers (%{percent})<extra></extra>")
            style_figure(donut, height=380, legend=True)
            donut.add_annotation(text=f"<b>{total:,}</b><br>customers", showarrow=False,
                                 font=dict(family="Sora, sans-serif", size=18, color="#FFFFFF"))
            show_chart(donut)
        with d2:
            hist = px.histogram(portfolio, x="Default_Probability", color="Segment", nbins=50,
                                color_discrete_map=RISK_COLORS, category_orders={"Segment": monitoring.SEGMENT_ORDER},
                                title="Predicted probability distribution",
                                labels={"Default_Probability": "Default probability"})
            for cut, label in [(cut_low, "Low | Medium"), (cut_high, "Medium | High")]:
                hist.add_vline(x=cut, line_dash="dash", line_color="#FFFFFF",
                               annotation_text=label, annotation_font_color="#FFFFFF")
            style_figure(hist, height=380, legend=True)
            show_chart(hist)

        if has_actual:
            rates = (
                portfolio.assign(Actual=pd.to_numeric(portfolio["Actual"], errors="coerce"))
                .dropna(subset=["Actual"])
                .groupby("Segment", observed=False)
                .agg(predicted=("Default_Probability", "mean"), actual=("Actual", "mean"))
                .reindex(monitoring.SEGMENT_ORDER).reset_index()
            )
            rate_fig = go.Figure()
            rate_fig.add_bar(x=rates["Segment"], y=rates["predicted"] * 100, name="Avg. predicted probability",
                             marker_color="#8B5CF6")
            rate_fig.add_bar(x=rates["Segment"], y=rates["actual"] * 100, name="Actual default rate",
                             marker_color=[RISK_COLORS[s] for s in rates["Segment"]])
            style_figure(rate_fig, height=360, legend=True)
            rate_fig.update_layout(barmode="group", title="Predicted vs actual default rate by segment",
                                   yaxis_title="%")
            round_bars(rate_fig)
            show_chart(rate_fig)

    with tab_profile:
        if not profile_features:
            st.info("This portfolio does not include customer feature values.")
        else:
            means, zscores = monitoring.segment_profile(portfolio, profile_features)
            heat = go.Figure(
                go.Heatmap(
                    z=zscores.T.values, x=list(zscores.index), y=[feature_label(f) for f in profile_features],
                    colorscale=[[0, "#34D399"], [0.5, "#1B1750"], [1, "#FB7185"]], zmid=0,
                    text=means.T.map(lambda v: f"{v:,.3g}").values, texttemplate="%{text}",
                    hovertemplate="%{y}<br>%{x}<br>z-score %{z:.2f}<extra></extra>",
                    colorbar=dict(title="z-score"),
                )
            )
            style_figure(heat, height=max(380, 42 * len(profile_features) + 100))
            heat.update_layout(title="Segment profile (cell = segment mean, colour = z-score vs portfolio)",
                               xaxis=dict(side="top"))
            show_chart(heat)
            st.caption("Red cells: the segment's average is well above the portfolio average; green: well below.")

    with tab_explore:
        if not profile_features:
            st.info("This portfolio does not include customer feature values.")
        else:
            plot_df = portfolio.sample(min(len(portfolio), 6000), random_state=42) if len(portfolio) > 6000 else portfolio
            e1, e2, e3 = st.columns(3)
            with e1:
                x_feature = st.selectbox("X axis", profile_features, format_func=feature_label, key="seg_x")
            with e2:
                y_options = profile_features + ["Default_Probability"]
                y_feature = st.selectbox("Y axis", y_options, index=len(y_options) - 1,
                                         format_func=lambda f: "Default probability" if f == "Default_Probability" else feature_label(f),
                                         key="seg_y")
            with e3:
                clip = st.toggle("Clip extreme values (1st–99th pct)", value=True, key="seg_clip")
            view = plot_df.copy()
            if clip:
                for column in {x_feature, y_feature}:
                    lo, hi = view[column].quantile([0.01, 0.99])
                    view = view[view[column].between(lo, hi)]
            scatter = px.scatter(view, x=x_feature, y=y_feature, color="Segment", opacity=0.65,
                                 color_discrete_map=RISK_COLORS, category_orders={"Segment": monitoring.SEGMENT_ORDER},
                                 labels={x_feature: feature_label(x_feature), y_feature: feature_label(y_feature)},
                                 title="Customers by segment")
            scatter.update_traces(marker=dict(size=6, line=dict(width=0)))
            style_figure(scatter, height=440, legend=True)
            show_chart(scatter)
            if len(portfolio) > 6000:
                st.caption(f"Showing a random sample of 6,000 of {len(portfolio):,} customers for speed.")

            box = px.box(view, x="Segment", y=x_feature, color="Segment", color_discrete_map=RISK_COLORS,
                         category_orders={"Segment": monitoring.SEGMENT_ORDER}, points=False,
                         title=f"{feature_label(x_feature)} by segment",
                         labels={x_feature: feature_label(x_feature)})
            style_figure(box, height=360)
            show_chart(box)

    with tab_table:
        drill_segment = st.radio("Segment", monitoring.SEGMENT_ORDER, horizontal=True, index=2, key="seg_drill")
        drill = portfolio[portfolio["Segment"] == drill_segment].sort_values("Default_Probability", ascending=False)
        columns_out = (["Reference"] if "Reference" in drill.columns else []) + ["Default_Probability"] + \
            (["Actual"] if has_actual else []) + profile_features
        show_table(
            drill[columns_out].head(500),
            column_config={"Default_Probability": st.column_config.ProgressColumn(
                "Default probability", format="%.3f", min_value=0.0, max_value=1.0)},
        )
        st.caption(f"Top {min(len(drill), 500):,} of {len(drill):,} customers in this segment, riskiest first.")
        st.download_button(
            f"⬇️ Export {drill_segment} customers (CSV)",
            data=drill[columns_out].to_csv(index=False).encode("utf-8"),
            file_name=f"finguard_{drill_segment.replace(' ', '_').lower()}.csv",
            mime="text/csv",
        )

# =========================================================
# 8e. MODEL MONITORING
# =========================================================

elif page == "Model Monitoring":

    page_header(
        "📡",
        "Model Monitoring",
        "Track prediction volume and risk over time, input drift against the training data, "
        "and model performance.",
    )

    history_all = load_history()

    with st.container(border=True):
        m1, m2, m3 = st.columns(3)
        with m1:
            include_whatif = st.toggle("Include What-If scenarios", value=False, key="mon_whatif",
                                       help="Scenarios are hypothetical, so they are excluded by default.")
        with m2:
            window = st.selectbox("Monitoring window", ["All time", "Last 7 days", "Last 30 days", "Last 90 days"],
                                  key="mon_window")
        with m3:
            frequency = st.selectbox("Trend granularity", ["Daily", "Hourly", "Weekly"], key="mon_freq")

    live = history_all if include_whatif else history_all[history_all["source"] != "what-if"]
    if window != "All time" and not live.empty:
        days = int(window.split()[1])
        live = live[live["created_at"] >= pd.Timestamp(datetime.now() - timedelta(days=days))]

    tab_trend, tab_drift, tab_perf = st.tabs(["📈 Prediction trends", "🌊 Data drift", "🎯 Model performance"])

    # ---- Trends ----------------------------------------------------------------
    with tab_trend:
        if live.empty:
            empty_state("📈", "No live predictions in this window",
                        "Predictions saved from the Customer Prediction page appear here.")
        else:
            last_24h = live[live["created_at"] >= pd.Timestamp(datetime.now() - timedelta(days=1))]
            kpi_grid(
                [
                    kpi_html("Predictions", number=len(live), decimals=0, icon="🧮"),
                    kpi_html("Last 24 hours", number=len(last_24h), decimals=0, icon="⏱️", delay=70, tone="cyan"),
                    kpi_html("Avg. probability", number=live["probability"].mean() * 100, decimals=2, suffix="%",
                             icon="📉", delay=140),
                    kpi_html("High-risk share", number=(live["risk_level"] == "High").mean() * 100, decimals=2,
                             suffix="%", icon="🚨", delay=210, tone="high"),
                ]
            )
            trend = monitoring.prediction_trend(live, frequency)
            trend_fig = make_subplots(specs=[[{"secondary_y": True}]])
            trend_fig.add_bar(x=trend["period"], y=trend["predictions"], name="Predictions",
                              marker_color="rgba(139,92,246,0.55)", secondary_y=False)
            trend_fig.add_scatter(x=trend["period"], y=trend["avg_probability"] * 100, name="Avg. probability %",
                                  mode="lines+markers", line=dict(color="#38BDF8", width=3), secondary_y=True)
            trend_fig.add_scatter(x=trend["period"], y=trend["high_risk_share"] * 100, name="High-risk share %",
                                  mode="lines+markers", line=dict(color="#FB7185", width=3, dash="dot"),
                                  secondary_y=True)
            style_figure(trend_fig, height=420, legend=True)
            trend_fig.update_layout(title=f"{frequency} prediction volume and risk")
            trend_fig.update_yaxes(title_text="Predictions", secondary_y=False)
            trend_fig.update_yaxes(title_text="%", secondary_y=True, gridcolor="rgba(0,0,0,0)")
            show_chart(trend_fig)

            t1, t2 = st.columns(2)
            with t1:
                mix = live.assign(period=monitoring.bucket_timestamps(live["created_at"], frequency))
                mix = mix.groupby(["period", "risk_level"]).size().reset_index(name="count")
                mix_fig = px.bar(mix, x="period", y="count", color="risk_level", title="Risk mix over time",
                                 color_discrete_map=LEVEL_COLORS,
                                 category_orders={"risk_level": ["Low", "Medium", "High"]},
                                 labels={"period": "", "count": "Predictions", "risk_level": "Risk"})
                style_figure(mix_fig, height=360, legend=True)
                round_bars(mix_fig, 4)
                show_chart(mix_fig)
            with t2:
                score_fig = go.Figure()
                validation_probs = validation_metrics["y_prob"] if validation_metrics is not None else None
                if validation_probs is not None:
                    score_fig.add_histogram(x=validation_probs, histnorm="probability", name="Validation",
                                            marker_color="rgba(139,92,246,0.55)", nbinsx=30)
                score_fig.add_histogram(x=live["probability"], histnorm="probability", name="Live",
                                        marker_color="rgba(56,189,248,0.65)", nbinsx=30)
                score_fig.add_vline(x=threshold, line_dash="dash", line_color="#FFFFFF")
                style_figure(score_fig, height=360, legend=True)
                score_fig.update_layout(barmode="overlay", title="Score distribution: live vs validation",
                                        xaxis_title="Default probability", yaxis_title="Share")
                show_chart(score_fig)
                if validation_probs is not None and len(live) >= monitoring.MIN_DRIFT_SAMPLES:
                    score_psi = monitoring.population_stability_index(validation_probs, live["probability"])
                    st.caption(f"Score PSI vs validation: **{score_psi:.3f}** ({monitoring.drift_status(score_psi)})")

    # ---- Drift -------------------------------------------------------------------
    with tab_drift:
        reference_frame, reference_name = drift_reference_frame()
        current_frame = history_inputs(live)
        if reference_frame is None:
            st.warning("Drift needs the processed training data (or feature columns in the validation export) as a baseline.")
        elif len(current_frame) < monitoring.MIN_DRIFT_SAMPLES:
            empty_state(
                "🌊", f"{len(current_frame)} of {monitoring.MIN_DRIFT_SAMPLES} predictions collected",
                f"Drift statistics become reliable after {monitoring.MIN_DRIFT_SAMPLES} live predictions in this window. "
                f"Baseline: {reference_name}.",
            )
            st.progress(len(current_frame) / monitoring.MIN_DRIFT_SAMPLES)
        else:
            drift = monitoring.feature_drift(reference_frame, current_frame, features)
            n_sig = int((drift["Status"] == "Significant shift").sum())
            n_mod = int((drift["Status"] == "Moderate shift").sum())
            kpi_grid(
                [
                    kpi_html("Features monitored", number=len(drift), decimals=0, icon="🧩"),
                    kpi_html("Stable", number=int((drift["Status"] == "Stable").sum()), decimals=0, icon="✅",
                             delay=70, tone="low"),
                    kpi_html("Moderate shift", number=n_mod, decimals=0, icon="⚠️", delay=140, tone="medium"),
                    kpi_html("Significant shift", number=n_sig, decimals=0, icon="🚨", delay=210, tone="high"),
                ]
            )
            if n_sig:
                st.error(f"{n_sig} feature(s) show significant drift (PSI ≥ {monitoring.PSI_SIGNIFICANT}). "
                         "Review whether incoming customers still resemble the training population.")
            psi_plot = drift.sort_values("PSI").assign(Label=lambda d: d["Feature"].map(feature_label))
            psi_fig = px.bar(psi_plot, x="PSI", y="Label",
                             orientation="h", color="Status",
                             color_discrete_map={"Stable": "#34D399", "Moderate shift": "#FBBF24",
                                                 "Significant shift": "#FB7185"},
                             title=f"Population Stability Index vs {reference_name}", labels={"Label": ""})
            psi_fig.add_vline(x=monitoring.PSI_STABLE, line_dash="dot", line_color="#FBBF24")
            psi_fig.add_vline(x=monitoring.PSI_SIGNIFICANT, line_dash="dot", line_color="#FB7185")
            style_figure(psi_fig, height=max(360, 40 * len(drift) + 100), legend=True)
            round_bars(psi_fig, 5)
            show_chart(psi_fig)

            show_table(
                drift.assign(Feature=drift["Feature"].map(feature_label)),
                column_config={c: st.column_config.NumberColumn(format="%.4f")
                               for c in ["PSI", "KS statistic", "KS p-value", "Reference mean", "Current mean"]},
            )

            drift_feature = st.selectbox("Compare distributions for", drift["Feature"].tolist(),
                                         format_func=feature_label, key="mon_drift_feature")
            ref_series = pd.to_numeric(reference_frame[drift_feature], errors="coerce").dropna()
            cur_series = current_frame[drift_feature].dropna()
            lo, hi = ref_series.quantile([0.01, 0.99])
            dist_fig = go.Figure()
            dist_fig.add_histogram(x=ref_series[ref_series.between(lo, hi)], histnorm="probability",
                                   name=reference_name.capitalize(), marker_color="rgba(139,92,246,0.55)", nbinsx=30)
            dist_fig.add_histogram(x=cur_series.clip(lo, hi), histnorm="probability", name="Live predictions",
                                   marker_color="rgba(56,189,248,0.65)", nbinsx=30)
            style_figure(dist_fig, height=360, legend=True)
            dist_fig.update_layout(barmode="overlay", title=f"{feature_label(drift_feature)}: baseline vs live",
                                   yaxis_title="Share")
            show_chart(dist_fig)
            st.caption(f"PSI < {monitoring.PSI_STABLE}: stable · {monitoring.PSI_STABLE}–{monitoring.PSI_SIGNIFICANT}: "
                       f"moderate · ≥ {monitoring.PSI_SIGNIFICANT}: significant. Live values clipped to the baseline's "
                       "1st–99th percentile for display only.")

    # ---- Performance -----------------------------------------------------------
    with tab_perf:
        section_title("Live performance", "From saved predictions whose real outcome you labelled in Prediction History.")
        labelled = live.dropna(subset=["actual_outcome"])
        if labelled.empty:
            empty_state("🏷️", "No labelled outcomes yet",
                        "Open Prediction History and set Outcome to Repaid (0) or Defaulted (1) once the result is known.")
        else:
            y_live = labelled["actual_outcome"].astype(int)
            p_live = labelled["probability"].astype(float)
            pred_live = labelled["predicted_class"].astype(int)
            live_auc = roc_auc_score(y_live, p_live) if y_live.nunique() == 2 else np.nan
            kpi_grid(
                [
                    kpi_html("Labelled", number=len(labelled), decimals=0, icon="🏷️"),
                    kpi_html("Accuracy", number=accuracy_score(y_live, pred_live) * 100, decimals=2, suffix="%",
                             icon="🎯", delay=70),
                    kpi_html("Precision", number=precision_score(y_live, pred_live, zero_division=0) * 100,
                             decimals=2, suffix="%", icon="🔍", delay=140),
                    kpi_html("Recall", number=recall_score(y_live, pred_live, zero_division=0) * 100, decimals=2,
                             suffix="%", icon="📡", delay=210, tone="cyan"),
                    kpi_html("ROC-AUC", "Needs both outcomes" if pd.isna(live_auc) else "",
                             number=None if pd.isna(live_auc) else live_auc * 100, decimals=2, suffix="%",
                             icon="📈", delay=280, tone="cyan"),
                ]
            )
            if validation_metrics is not None:
                compare = pd.DataFrame(
                    {
                        "Metric": ["Precision", "Recall", "ROC-AUC"],
                        "Validation": [validation_metrics["precision"], validation_metrics["recall"],
                                       validation_metrics["roc_auc"]],
                        "Live": [precision_score(y_live, pred_live, zero_division=0),
                                 recall_score(y_live, pred_live, zero_division=0), live_auc],
                    }
                )
                cmp_fig = go.Figure()
                cmp_fig.add_bar(x=compare["Metric"], y=compare["Validation"] * 100, name="Validation",
                                marker_color="#8B5CF6")
                cmp_fig.add_bar(x=compare["Metric"], y=compare["Live"] * 100, name="Live", marker_color="#38BDF8")
                style_figure(cmp_fig, height=340, legend=True)
                cmp_fig.update_layout(barmode="group", title="Live vs validation", yaxis_title="%")
                round_bars(cmp_fig)
                show_chart(cmp_fig)
            if len(labelled) < 50:
                st.caption(f"Only {len(labelled)} labelled outcomes: treat live metrics as indicative.")

        section_title("Validation diagnostics", "Calibration and threshold trade-offs from the validation export.")
        if validation_metrics is None:
            st.warning(validation_error or "Validation metrics are unavailable.")
        else:
            v1, v2 = st.columns(2)
            with v1:
                calib = monitoring.calibration_table(validation_metrics["y_true"], validation_metrics["y_prob"])
                calib_fig = go.Figure()
                calib_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect calibration",
                                      line=dict(color="rgba(165,169,214,0.5)", dash="dash"), hoverinfo="skip")
                calib_fig.add_scatter(x=calib["predicted"], y=calib["actual"], mode="lines+markers", name="FinGuard",
                                      line=dict(color="#E879F9", width=3),
                                      marker=dict(size=calib["customers"] / calib["customers"].max() * 22 + 6,
                                                  color="#E879F9", line=dict(color="#fff", width=1)),
                                      customdata=calib["customers"],
                                      hovertemplate="Predicted %{x:.2%}<br>Actual %{y:.2%}<br>%{customdata:,} customers<extra></extra>")
                style_figure(calib_fig, height=380, legend=True)
                calib_fig.update_layout(title="Calibration curve", xaxis_title="Mean predicted probability",
                                        yaxis_title="Observed default rate")
                show_chart(calib_fig)
            with v2:
                sweep = monitoring.threshold_sweep(validation_metrics["y_true"], validation_metrics["y_prob"])
                sweep_fig = go.Figure()
                for column, color in [("Precision", "#8B5CF6"), ("Recall", "#38BDF8"), ("F1", "#34D399"),
                                      ("Flagged share", "#FBBF24")]:
                    sweep_fig.add_scatter(x=sweep["Threshold"], y=sweep[column], mode="lines", name=column,
                                          line=dict(color=color, width=3 if column == "F1" else 2))
                sweep_fig.add_vline(x=threshold, line_dash="dash", line_color="#FFFFFF",
                                    annotation_text=f"Current {threshold:.0%}", annotation_font_color="#FFFFFF")
                style_figure(sweep_fig, height=380, legend=True)
                sweep_fig.update_layout(title="Threshold trade-off", xaxis_title="Decision threshold",
                                        yaxis_tickformat=".0%")
                show_chart(sweep_fig)
            best = sweep.loc[sweep["F1"].idxmax()] if sweep["F1"].notna().any() else None
            if best is not None:
                st.caption(f"Best F1 on validation: {best['F1']:.3f} at threshold {best['Threshold']:.2f} "
                           f"(current threshold {threshold:.2f}).")

# =========================================================
# 9. ADVANCED ANALYTICS DASHBOARD
# =========================================================

elif page == "Advanced Analytics":

    page_header(
        "📊",
        "FinGuard Advanced Analytics",
        "Explore customer default patterns, prediction performance, "
        "and important financial factors.",
    )

    if validation_metrics is None:
        st.error(
            validation_error
            or "Unable to calculate validation metrics."
        )
        st.info(
            f"Expected validation file: {VALIDATION_PATH}"
        )
        st.stop()

    metrics = validation_metrics
    analytics_df = metrics["clean_df"].copy()

    # -----------------------------------------------------
    # 9.1 Overall model performance
    # -----------------------------------------------------

    section_title("Overall Model Performance")
    kpi_grid(metric_kpis(metrics))

    st.caption(
        "Metrics are calculated from the exported validation predictions. "
        "Confirm that the exported validation split and preprocessing "
        "match the original training evaluation before reporting these "
        "as final model metrics."
    )

    # -----------------------------------------------------
    # 9.2 Risk distribution
    # -----------------------------------------------------

    section_title("Customer Risk Distribution")

    analytics_df, low_limit = add_risk_levels(analytics_df, threshold)
    risk_fig, risk_counts = risk_donut(metrics["clean_df"])

    col1, col2 = st.columns(2)

    with col1:
        show_chart(risk_fig)

    with col2:
        st.subheader("Risk Category Summary")
        show_table(risk_counts)
        kpi_grid(
            [
                kpi_html(
                    "Total Validation Customers",
                    f"{len(analytics_df):,}",
                    icon="👥",
                )
            ]
        )

    st.caption(
        f"Dashboard risk bands: Low < {low_limit:.0%}; "
        f"Medium {low_limit:.0%} to below {threshold:.0%}; "
        f"High ≥ {threshold:.0%}. These are visualization bands, "
        "not independently trained model classes."
    )

    # -----------------------------------------------------
    # 9.3 Feature importance
    # -----------------------------------------------------

    section_title("Important Financial Factors")

    if (
        importance_df is not None
        and {"Feature", "Importance"}.issubset(importance_df.columns)
    ):
        plot_importance = importance_df.copy()
        plot_importance["Importance"] = pd.to_numeric(
            plot_importance["Importance"], errors="coerce"
        )
        plot_importance = plot_importance.dropna(
            subset=["Importance", "Feature"]
        )

        if not plot_importance.empty:
            plot_importance = plot_importance.sort_values(
                "Importance", ascending=True
            )

            importance_fig = px.bar(
                plot_importance,
                x="Importance",
                y="Feature",
                orientation="h",
                title="Random Forest Feature Importance",
                text_auto=".3f",
                color="Importance",
                color_continuous_scale=PURPLE_SCALE,
            )
            importance_fig.update_traces(
                textposition="outside", cliponaxis=False
            )
            importance_fig.update_coloraxes(showscale=False)
            style_figure(
                importance_fig,
                height=max(360, 38 * len(plot_importance) + 90),
            )
            round_bars(importance_fig, 6)
            show_chart(importance_fig)

            show_table(
                plot_importance.sort_values(
                    "Importance", ascending=False
                )
            )
        else:
            st.warning("Feature importance file contains no valid rows.")
    else:
        st.warning(
            f"Feature importance CSV missing or invalid: {IMPORTANCE_PATH}"
        )

    # -----------------------------------------------------
    # 9.4 Actual vs predicted
    # -----------------------------------------------------

    section_title("Actual vs Predicted Default")

    confusion_fig, cm, _ = confusion_figure(metrics)
    show_chart(confusion_fig)

    tn, fp, fn, tp = cm.ravel()

    kpi_grid(
        [
            kpi_html("True Negatives", f"{tn:,}", icon="✅", tone="low"),
            kpi_html("False Positives", f"{fp:,}", icon="⚠️", tone="medium", delay=70),
            kpi_html("False Negatives", f"{fn:,}", icon="🚨", tone="high", delay=140),
            kpi_html("True Positives", f"{tp:,}", icon="🎯", tone="cyan", delay=210),
        ]
    )

    # -----------------------------------------------------
    # 9.5 Default risk analysis from processed training data
    # -----------------------------------------------------

    section_title("Default Risk Analysis")

    if training_df is None:
        st.warning(
            "Processed training data was not found. "
            f"Expected: {TRAINING_DATA_PATH}"
        )
    elif "SeriousDlqin2yrs" not in training_df.columns:
        st.warning(
            "The processed training data does not contain "
            "SeriousDlqin2yrs."
        )
    else:
        analysis_df = training_df.copy()
        target = "SeriousDlqin2yrs"

        tab1, tab2, tab3 = st.tabs(
            [
                "Age Analysis",
                "Credit Utilization",
                "Delinquency Analysis",
            ]
        )

        rate_config = {
            "Default Rate (%)": st.column_config.NumberColumn(format="%.2f")
        }

        # Age analysis
        with tab1:
            if "age" not in analysis_df.columns:
                st.warning("The age column is missing.")
            else:
                age_df = analysis_df[["age", target]].copy()
                age_df["age"] = pd.to_numeric(
                    age_df["age"], errors="coerce"
                )
                age_df = age_df.dropna(subset=["age", target])

                age_df["Age Group"] = pd.cut(
                    age_df["age"],
                    bins=[0, 25, 35, 45, 55, 65, np.inf],
                    labels=[
                        "18-25",
                        "26-35",
                        "36-45",
                        "46-55",
                        "56-65",
                        "66+",
                    ],
                    right=True,
                )

                age_risk = (
                    age_df.groupby(
                        "Age Group", observed=False
                    )[target]
                    .agg(["mean", "count"])
                    .reset_index()
                )
                age_risk["Default Rate (%)"] = age_risk["mean"] * 100

                age_fig = px.bar(
                    age_risk,
                    x="Age Group",
                    y="Default Rate (%)",
                    hover_data=["count"],
                    title="Default Rate by Age Group",
                    color="Default Rate (%)",
                    color_continuous_scale=PURPLE_SCALE,
                )
                age_fig.update_coloraxes(showscale=False)
                style_figure(age_fig, height=380)
                round_bars(age_fig)
                show_chart(age_fig)
                show_table(
                    age_risk[["Age Group", "count", "Default Rate (%)"]],
                    column_config=rate_config,
                )

        # Credit utilization analysis
        with tab2:
            utilization_feature = (
                "RevolvingUtilizationOfUnsecuredLines"
            )

            if utilization_feature not in analysis_df.columns:
                st.warning(
                    "Credit utilization column is missing."
                )
            else:
                utilization_df = analysis_df[
                    [utilization_feature, target]
                ].copy()

                utilization_df[utilization_feature] = pd.to_numeric(
                    utilization_df[utilization_feature],
                    errors="coerce",
                )
                utilization_df = utilization_df.dropna(
                    subset=[utilization_feature, target]
                )

                utilization_df["Utilization Group"] = pd.cut(
                    utilization_df[utilization_feature],
                    bins=[-np.inf, 0.3, 0.6, 1.0, np.inf],
                    labels=[
                        "Below 30%",
                        "30%-60%",
                        "60%-100%",
                        "Above 100%",
                    ],
                    right=True,
                )

                utilization_risk = (
                    utilization_df.groupby(
                        "Utilization Group", observed=False
                    )[target]
                    .agg(["mean", "count"])
                    .reset_index()
                )
                utilization_risk["Default Rate (%)"] = (
                    utilization_risk["mean"] * 100
                )

                utilization_fig = px.bar(
                    utilization_risk,
                    x="Utilization Group",
                    y="Default Rate (%)",
                    hover_data=["count"],
                    title="Default Rate by Credit Utilization",
                    color="Default Rate (%)",
                    color_continuous_scale=PURPLE_SCALE,
                )
                utilization_fig.update_coloraxes(showscale=False)
                style_figure(utilization_fig, height=380)
                round_bars(utilization_fig)
                show_chart(utilization_fig)
                show_table(
                    utilization_risk[
                        ["Utilization Group", "count", "Default Rate (%)"]
                    ],
                    column_config=rate_config,
                )

        # Delinquency analysis
        with tab3:
            delinquency_feature = (
                "NumberOfTime30-59DaysPastDueNotWorse"
            )

            if delinquency_feature not in analysis_df.columns:
                st.warning("Delinquency column is missing.")
            else:
                delinquency_df = analysis_df[
                    [delinquency_feature, target]
                ].copy()

                delinquency_df[delinquency_feature] = pd.to_numeric(
                    delinquency_df[delinquency_feature],
                    errors="coerce",
                )
                delinquency_df = delinquency_df.dropna(
                    subset=[delinquency_feature, target]
                )

                delinquency_df["Delinquency Group"] = (
                    delinquency_df[delinquency_feature]
                    .clip(upper=5)
                    .astype(int)
                    .astype(str)
                    .replace("5", "5+")
                )

                delinquency_risk = (
                    delinquency_df.groupby("Delinquency Group")[target]
                    .agg(["mean", "count"])
                    .reset_index()
                )
                delinquency_risk["Default Rate (%)"] = (
                    delinquency_risk["mean"] * 100
                )

                delinquency_fig = px.bar(
                    delinquency_risk,
                    x="Delinquency Group",
                    y="Default Rate (%)",
                    hover_data=["count"],
                    title=(
                        "Default Rate by 30–59 Days Past Due Count"
                    ),
                    color="Default Rate (%)",
                    color_continuous_scale=PURPLE_SCALE,
                )
                delinquency_fig.update_coloraxes(showscale=False)
                style_figure(delinquency_fig, height=380)
                round_bars(delinquency_fig)
                show_chart(delinquency_fig)
                show_table(
                    delinquency_risk[
                        ["Delinquency Group", "count", "Default Rate (%)"]
                    ],
                    column_config=rate_config,
                )

    st.divider()
    st.success("Advanced Analytics Dashboard is ready.")

# =========================================================
# 10. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    page_header(
        "🎯",
        "Model Performance Analysis",
        "Evaluation metrics calculated from the exported validation predictions.",
    )

    if validation_metrics is None:
        st.error(
            validation_error
            or "Validation metrics could not be calculated."
        )
    else:
        metrics = validation_metrics

        section_title("Random Forest – Validation Metrics")
        kpi_grid(metric_kpis(metrics))

        st.caption(
            "These values are calculated from the CSV prediction export. "
            "They are not hardcoded. Verify the validation split and "
            "preprocessing against the original training notebook."
        )

        section_title("Confusion Matrix")

        confusion_fig, cm, confusion_df = confusion_figure(metrics)

        col1, col2 = st.columns(2)
        with col1:
            show_chart(confusion_fig)
        with col2:
            roc_fig = roc_figure(metrics)
            if roc_fig is not None:
                show_chart(roc_fig)
            else:
                st.info("ROC curve needs both default and non-default customers in the validation file.")

        with st.expander("Confusion matrix table"):
            st.dataframe(confusion_df, **STRETCH)

        section_title(
            "Probability Distribution",
            "How predicted default probabilities separate actual outcomes.",
        )

        hist_df = metrics["clean_df"].copy()
        hist_df["Default_Probability"] = metrics["y_prob"]
        hist_df["Actual outcome"] = (
            metrics["y_true"].map({0: "Non-default", 1: "Default"})
        )

        hist_fig = px.histogram(
            hist_df,
            x="Default_Probability",
            color="Actual outcome",
            nbins=40,
            barmode="overlay",
            opacity=0.75,
            title="Predicted Default Probability by Actual Outcome",
            color_discrete_map={
                "Non-default": "#8B5CF6",
                "Default": "#FB7185",
            },
            labels={"Default_Probability": "Predicted default probability"},
        )
        hist_fig.add_vline(
            x=threshold,
            line_dash="dash",
            line_color="#FFFFFF",
            annotation_text=f"Threshold {threshold:.0%}",
            annotation_font_color="#FFFFFF",
        )
        style_figure(hist_fig, height=380, legend=True)
        show_chart(hist_fig)

        section_title("Validation Dataset Information")
        kpi_grid(
            [
                kpi_html(
                    "Validation Records",
                    f"{len(metrics['clean_df']):,}",
                    icon="🗂️",
                )
            ]
        )

    st.warning(
        "Do not compare these metrics with earlier hardcoded results "
        "until the validation split and preprocessing are confirmed "
        "to be identical."
    )

# =========================================================
# 11. ABOUT FINGUARD
# =========================================================

elif page == "About FinGuard":

    page_header(
        "ℹ️",
        "About FinGuard",
        "AI-Powered Credit Risk Prediction System",
    )

    st.write(
        """
        FinGuard is a Machine Learning-based credit risk prediction
        system designed to identify customers who may experience
        serious financial delinquency within two years.

        The application uses historical financial and credit-related
        information to generate predictions.
        """
    )

    section_title("Technology Stack")

    technologies = [
        "Python",
        "Pandas",
        "NumPy",
        "Scikit-learn",
        "Random Forest",
        "SHAP Explainable AI",
        "Streamlit",
        "Plotly",
        "Joblib",
        "Matplotlib",
        "SciPy",
        "SQLite",
        "ReportLab",
    ]

    render_html(
        '<div class="chip-row">'
        + "".join(f'<span class="chip">{escape(t)}</span>' for t in technologies)
        + "</div>"
    )

    section_title("Project Highlights")

    render_html(
        """
        <div class="glass-list">
            <ul>
                <li>Data preprocessing and exploratory data analysis.</li>
                <li>Logistic Regression and Random Forest training.</li>
                <li>Model evaluation and comparison.</li>
                <li>Classification threshold optimization.</li>
                <li>Feature importance analysis.</li>
                <li>SHAP-based explainability.</li>
                <li>Individual customer risk prediction.</li>
                <li>Interactive Streamlit analytics dashboard.</li>
                <li>What-If risk simulation with SHAP driver comparison and sensitivity curves.</li>
                <li>Downloadable PDF reports with predictions, SHAP explanations and charts.</li>
                <li>Model monitoring: prediction trends, PSI/KS data drift, calibration and live performance.</li>
                <li>Low / Medium / High risk customer segmentation with interactive analytics.</li>
                <li>SQLite prediction history with search, filters, outcome labelling, comparison and CSV export.</li>
            </ul>
        </div>
        """
    )

    st.divider()
    st.warning(
        "FinGuard is an educational and analytical prototype. "
        "Its predictions should not be used as the sole basis for "
        "actual lending decisions."
    )

# =========================================================
# 12. FOOTER
# =========================================================

st.divider()
render_html(
    '<div class="site-footer">FinGuard | Credit Risk Prediction System | '
    "Machine Learning + Explainable AI</div>"
)