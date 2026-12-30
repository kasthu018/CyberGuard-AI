import base64
import streamlit as st
import pandas as pd
import os
import re
import smtplib
import ssl
import joblib
import json
import unicodedata
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from collections import Counter
from datetime import datetime
from email.message import EmailMessage
from functools import lru_cache
from io import BytesIO
from html import escape, unescape
from pathlib import Path

import plotly.express as px

from database import (
    SESSION_TIMEOUT_MINUTES,
    add_detection,
    authenticate_user,
    change_user_password,
    clear_detections,
    create_reported_case,
    create_session,
    create_user,
    delete_session,
    delete_user_sessions,
    delete_user_account,
    get_detections,
    get_reported_cases,
    get_user,
    initialise_database,
    issue_verification_code,
    list_users,
    migrate_csv_data,
    record_generated_report,
    set_user_password,
    update_case_status,
    update_user_profile,
    validate_session,
    verify_verification_code,
)
from wordnet_lookup import lookup_wordnet, wordnet_is_available
from combined_vectorizer import BinaryWordCharVectorizer

from classification_rules import (
    classify_probability_and_severity,
    detect_harassment_categories,
    display_categories,
    load_training_keyword_categories,
)

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.graphics.charts.piecharts import Pie
from reportlab.platypus import (
    SimpleDocTemplate,
    Table,
    TableStyle,
    Paragraph,
    Spacer,
    PageBreak,
    KeepTogether,
    HRFlowable
)
from reportlab.platypus.tableofcontents import TableOfContents


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Development of Keyword-Based Cyberbullying Detection & Dashboard Visualization",
    page_icon="🛡️",
    layout="wide"
)


# =========================================================
# LIGHT LAVENDER / PURPLE APPLICATION THEME
# =========================================================

st.markdown(
    """
    <style>
        :root {
            --bg: #eee9f8;
            --panel: #fbf9ff;
            --panel-2: #f5f0fb;
            --sidebar: #e7def7;
            --border: #cdbfe7;
            --border-strong: #b9a7dc;
            --text: #302441;
            --muted: #726780;
            --purple: #7d61c9;
            --purple-2: #6849b6;
            --purple-soft: #d9cdf0;
        }

        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                         BlinkMacSystemFont, "Segoe UI", sans-serif;
        }

        .stApp {
            background: #eee9f8;
            color: var(--text);
        }

        /* Remove the harsh Streamlit top divider that was cutting through page titles. */
        [data-testid="stHeader"] {
            background: rgba(238,233,248,.97) !important;
            border-bottom: 0 !important;
            box-shadow: none !important;
        }

        [data-testid="stMainBlockContainer"] {
            max-width: 1700px;
            padding: 2.15rem 1.55rem 1.7rem !important;
        }

        [data-testid="stSidebar"] {
            background: var(--sidebar) !important;
            border-right: 1px solid #cbbce5 !important;
        }
        [data-testid="stSidebar"] * { color: #44345d; }

        h1, h2, h3, p, label, [data-testid="stMarkdownContainer"] {
            color: var(--text);
        }
        h1 {
            font-size: 1.72rem !important;
            line-height: 1.15 !important;
            margin-top: .15rem !important;
            margin-bottom: .25rem !important;
        }
        h2 { font-size: 1.45rem !important; }
        h3 { font-size: 1.18rem !important; }

        .brand { text-align:left; margin:0; }
         .brand-mark {
            width:64px;
            height:64px;
            display:flex;
            align-items:center;
            justify-content:center;
            margin:0 0 1.15rem 0;
            border:1px solid rgba(255,255,255,.58);
            border-radius:18px;
            background:rgba(255,255,255,.18);
            color:#ffffff;
            font-size:1.65rem;
            box-shadow:0 10px 28px rgba(44,0,80,.18);
            backdrop-filter:blur(8px);
        }
        .brand h1 {
            margin:0;
            color:#ffffff !important;
            font-size:clamp(2.5rem,4.4vw,4.3rem);
            line-height:1.02;
            letter-spacing:-.05em;
            text-shadow:0 4px 18px rgba(45,0,80,.20);
        }
        .brand h1 span, .auth-role-link a { color:#ffffff; }
        .brand p, .auth-copy, .subtitle { color:var(--muted); }
        .auth-heading { color:var(--text); }
        .auth-role-link { border-top:1px solid var(--border); }
        .admin-access-note { color:#8a6500; }

        /* Cards / bordered sections */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background:rgba(251,249,255,.98) !important;
            border:1px solid var(--border) !important;
            border-radius:13px !important;
            box-shadow:0 5px 16px rgba(83,57,132,.055) !important;
        }

        /* Inputs: remove the old navy/blue inner background, including password-eye area. */
        div[data-baseweb="input"],
        div[data-baseweb="input"] > div,
        div[data-baseweb="base-input"],
        div[data-baseweb="textarea"],
        textarea {
            color:var(--text) !important;
            background:#fff !important;
            border-color:#c8bbe2 !important;
            border-radius:9px !important;
        }
        div[data-baseweb="input"] button,
        div[data-baseweb="input"] button:hover,
        div[data-baseweb="input"] button:focus {
            background:#fff !important;
            color:#776690 !important;
            border:0 !important;
            box-shadow:none !important;
        }
        div[data-baseweb="select"] > div {
            background:#fff !important;
            color:var(--text) !important;
            border-color:#c8bbe2 !important;
        }
        input, textarea {
            color:var(--text) !important;
            caret-color:var(--purple) !important;
        }
        input::placeholder, textarea::placeholder { color:#9b91aa !important; }

        /* Purple buttons everywhere; disabled buttons are pale lavender, never navy/blue. */
        .stButton > button,
        .stDownloadButton > button,
        button[kind="primary"],
        button[kind="secondary"] {
            min-height:2.25rem;
            color:#fff !important;
            background:linear-gradient(135deg,#8d72d6,#7558c5) !important;
            border:1px solid #7e61ca !important;
            border-radius:8px !important;
            font-weight:700;
            box-shadow:0 4px 12px rgba(104,73,182,.14) !important;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        button[kind="primary"]:hover,
        button[kind="secondary"]:hover {
            color:#fff !important;
            background:linear-gradient(135deg,#8165cf,#6749b5) !important;
            border-color:#6447ac !important;
            transform:translateY(-1px);
        }
        .stButton > button:disabled,
        .stDownloadButton > button:disabled,
        button:disabled {
            color:#766b86 !important;
            background:#ddd4ed !important;
            border-color:#cec2e2 !important;
            box-shadow:none !important;
            opacity:1 !important;
            transform:none !important;
        }

        .stTabs [data-baseweb="tab-list"] { gap:1rem; border-bottom:1px solid var(--border); }
        .stTabs [data-baseweb="tab"] { flex:1; color:var(--muted); justify-content:center; }
        .stTabs [aria-selected="true"] { color:var(--purple) !important; }

        div[data-testid="stMetric"] {
            min-height:74px;
            padding:.63rem .82rem;
            background:#fbf9ff !important;
            border:1px solid var(--border) !important;
            border-radius:11px;
            box-shadow:0 4px 13px rgba(83,57,132,.045);
        }
        div[data-testid="stMetricLabel"] p { color:var(--muted) !important; font-size:.76rem !important; }
        div[data-testid="stMetricValue"] { color:#4a356c !important; font-size:1.52rem !important; }

        .main-title { margin:.25rem 0 .22rem !important; text-align:center; color:var(--text); letter-spacing:-.035em; }
        .subtitle { margin-top:0; text-align:center; }
        hr { border-color:var(--border) !important; }

        /* Native Streamlit dataframe shell: no blue/navy chrome. */
        [data-testid="stDataFrame"] {
            color:var(--text) !important;
            background:#fbf9ff !important;
            border:1px solid var(--border) !important;
            border-radius:9px !important;
            overflow:hidden;
            box-shadow:none !important;
        }
        [data-testid="stDataFrame"] > div,
        [data-testid="stDataFrame"] [data-testid="stDataFrameResizable"] {
            background:#fbf9ff !important;
        }
        [data-testid="stDataFrame"] [role="columnheader"] {
            color:#352647 !important;
            background:#d9cdef !important;
        }
        [data-testid="stDataFrame"] button,
        [data-testid="stDataFrame"] svg {
            color:#66517f !important;
            fill:#66517f !important;
        }

        /* Sidebar radio accent also follows the purple palette. */
        [data-testid="stSidebar"] [role="radiogroup"] label {
            color:#44345d !important;
        }

        .dashboard-tight [data-testid="stVerticalBlock"] { gap:.48rem; }
        .logout-spacer { height: clamp(72px, 10vh, 118px); }

        @media (max-width:900px) {
            [data-testid="stMainBlockContainer"] { padding:1.8rem 1rem 1.4rem !important; }
            .logout-spacer { height:42px; }
        }
        .cg-analysis-sentence{
            margin:.45rem 0 .9rem;
            padding:1rem 1.1rem;
            border:1px solid #ded3ee;
            border-radius:11px;
            background:#fff;
            color:#302441;
            font-size:1rem;
            line-height:1.65;
            white-space:pre-wrap;
            word-break:break-word;
        }
        .cg-detected-keyword{
            background:#eadcfb;
            color:#5a3297;
            border:1px solid #cdb6eb;
            border-radius:5px;
            padding:.08rem .24rem;
            font-weight:800;
        }
        .cg-keyword-pill{
            display:inline-block;
            margin:.15rem .25rem .15rem 0;
            padding:.25rem .55rem;
            border-radius:999px;
            background:#eee5fa;
            border:1px solid #d6c5ee;
            color:#59368f;
            font-weight:750;
            font-size:.82rem;
        }
        .cg-similar-keyword-pill{
            display:inline-block;
            margin:.15rem .25rem .15rem 0;
            padding:.25rem .55rem;
            border-radius:999px;
            background:#f2edf9;
            border:1px dashed #bda9dc;
            color:#6b5a7e;
            font-weight:650;
            font-size:.82rem;
        }
    </style>
    """,
    unsafe_allow_html=True
)



# =========================================================
# FINAL APPROVED UI DESIGN OVERRIDES
# Based on the approved dashboard + login mockups
# =========================================================
st.markdown(
    """
    <style>
    :root{
        --cg-bg:#f8f6ff;
        --cg-sidebar:#f5f1ff;
        --cg-card:#fbfaff;
        --cg-card-2:#f4effd;
        --cg-purple:#7956c7;
        --cg-purple-2:#6845b5;
        --cg-purple-soft:#e9e0f8;
        --cg-purple-border:#d8ccef;
        --cg-text:#24173a;
        --cg-muted:#776a8f;
        --cg-shadow:0 8px 24px rgba(90,62,145,.07);
        --cg-mauve:#9b7ebd;
        --cg-mauve-hover:#8768aa;
    }

    /* ===== whole application ===== */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"]{
        background:
            radial-gradient(circle at 85% 5%, rgba(168,139,225,.10), transparent 28%),
            radial-gradient(circle at 10% 90%, rgba(197,180,233,.13), transparent 28%),
            var(--cg-bg) !important;
        color:var(--cg-text) !important;
    }

    [data-testid="stHeader"]{
        background:rgba(248,246,255,.96) !important;
        border-bottom:1px solid #eee8f8 !important;
        box-shadow:none !important;
    }

    [data-testid="stMainBlockContainer"]{
        max-width:1720px !important;
        padding:2.25rem 2rem 1.45rem !important;
    }

    h1,h2,h3,h4,p,label,
    [data-testid="stMarkdownContainer"]{
        color:var(--cg-text);
    }
    h1{letter-spacing:-.035em !important;}
    h2,h3{letter-spacing:-.02em !important;}

    /* ===== sidebar: approved reference ===== */
    [data-testid="stSidebar"]{
        background:linear-gradient(180deg,#f7f3ff 0%,#f1ebfb 100%) !important;
        border-right:1px solid #e2d7f3 !important;
        box-shadow:3px 0 20px rgba(95,67,145,.035);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"]{
        padding:1.35rem .9rem 1rem !important;
    }
    [data-testid="stSidebar"] *{
        color:#3f2c5e;
    }

    .cg-sidebar-brand{
        display:flex;
        align-items:center;
        gap:.72rem;
        padding:.35rem .38rem 1rem;
        margin-bottom:.45rem;
    }
    .cg-sidebar-shield{
        width:42px;height:42px;
        border:1.5px solid #8f6bd7;
        border-radius:13px;
        display:flex;align-items:center;justify-content:center;
        color:#6d46bd;
        font-size:1.2rem;
        background:rgba(255,255,255,.68);
    }
    .cg-sidebar-name{
        font-size:1.08rem;
        line-height:1.05;
        font-weight:850;
        letter-spacing:.015em;
        color:#5635a0;
    }

    [data-testid="stSidebar"] [role="radiogroup"]{
        display:flex !important;
        flex-direction:column !important;
        gap:.68rem !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label{
        min-height:54px !important;
        display:flex !important;
        align-items:center !important;
        padding:.15rem .75rem !important;
        border:1px solid #ddd2ef !important;
        border-radius:12px !important;
        background:rgba(255,255,255,.34) !important;
        box-shadow:0 3px 9px rgba(90,62,145,.025);
        transition:.16s ease;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:hover{
        transform:translateX(2px);
        background:#f0e8fb !important;
        border-color:#cdbbe9 !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked){
        background:linear-gradient(135deg,#8c68d7,#7550c2) !important;
        border-color:#7a56c7 !important;
        box-shadow:0 8px 18px rgba(102,70,177,.16) !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) p,
    [data-testid="stSidebar"] [role="radiogroup"] > label:has(input:checked) span{
        color:#fff !important;
        font-weight:750 !important;
    }
    [data-testid="stSidebar"] [role="radiogroup"] p{
        font-size:.88rem !important;
        font-weight:620 !important;
    }

    .logout-spacer{height:clamp(155px,23vh,310px) !important;}
    [data-testid="stSidebar"] .stButton>button{
        background:linear-gradient(135deg,#8c68d7,#7550c2) !important;
        border:0 !important;
        color:#fff !important;
        min-height:43px !important;
        border-radius:10px !important;
        box-shadow:0 8px 18px rgba(102,70,177,.16) !important;
    }

    /* ===== page header ===== */
    .cg-page-header{
        display:flex;
        align-items:center;
        justify-content:space-between;
        gap:1rem;
        margin:.05rem 0 1.2rem;
    }
    .cg-page-title-wrap{
        display:flex;align-items:center;gap:1rem;
    }
    .cg-page-icon{
        width:56px;height:56px;
        border:1px solid #d8caef;
        border-radius:16px;
        display:flex;align-items:center;justify-content:center;
        background:linear-gradient(145deg,#fdfcff,#eee7fa);
        color:#7651c5;
        font-size:1.45rem;
        box-shadow:var(--cg-shadow);
    }
    .cg-page-title{
        font-size:1.78rem;
        font-weight:850;
        line-height:1.05;
        color:#25173a;
        letter-spacing:-.04em;
    }
    .cg-page-subtitle{
        margin-top:.35rem;
        font-size:.88rem;
        color:var(--cg-muted);
    }
    .cg-user-chip{
        display:flex;align-items:center;gap:.55rem;
        padding:.52rem .75rem;
        border-radius:999px;
        color:#40305a;
        font-size:.82rem;
        font-weight:650;
    }

    /* ===== custom KPI cards ===== */
    .cg-kpi-grid{
        display:grid;
        grid-template-columns:repeat(4,minmax(0,1fr));
        gap:.85rem;
        margin-bottom:.95rem;
    }
    .cg-kpi{
        min-height:92px;
        padding:.9rem 1rem;
        display:flex;
        align-items:center;
        gap:.85rem;
        border:1px solid var(--cg-purple-border);
        border-radius:13px;
        background:
            linear-gradient(135deg,rgba(255,255,255,.98),rgba(241,235,252,.96));
        box-shadow:var(--cg-shadow);
    }
    .cg-kpi-icon{
        width:48px;height:48px;flex:0 0 48px;
        border-radius:50%;
        display:flex;align-items:center;justify-content:center;
        color:#fff;
        background:linear-gradient(135deg,#8d68d5,#6c47bb);
        box-shadow:0 7px 15px rgba(109,72,188,.19);
        font-size:1.18rem;
    }
    .cg-kpi-label{font-size:.75rem;color:#66557f;margin-bottom:.18rem;}
    .cg-kpi-value{font-size:1.55rem;font-weight:850;color:#25173a;line-height:1;}

    /* ===== cards / charts / forms ===== */
    div[data-testid="stVerticalBlockBorderWrapper"]{
        background:linear-gradient(145deg,rgba(253,252,255,.98),rgba(244,239,253,.97)) !important;
        border:1px solid var(--cg-purple-border) !important;
        border-radius:13px !important;
        box-shadow:var(--cg-shadow) !important;
    }

    div[data-testid="stMetric"]{
        background:linear-gradient(145deg,#fdfcff,#f1ebfb) !important;
        border:1px solid var(--cg-purple-border) !important;
        border-radius:13px !important;
        box-shadow:var(--cg-shadow) !important;
    }

    .stButton>button,
    .stDownloadButton>button,
    [data-testid="stFormSubmitButton"]>button,
    button[kind="primary"],
    button[kind="secondary"]{
        background:linear-gradient(135deg,#9b7ebd,#8966b3) !important;
        border:1px solid #8c6cad !important;
        color:#fff !important;
        border-radius:9px !important;
        font-weight:700 !important;
        box-shadow:0 5px 12px rgba(105,75,134,.12) !important;
    }
    .stButton>button:hover,
    .stDownloadButton>button:hover,
    [data-testid="stFormSubmitButton"]>button:hover{
        background:linear-gradient(135deg,#8768aa,#77569c) !important;
        color:#fff !important;
    }
    button:disabled,
    .stButton>button:disabled,
    [data-testid="stFormSubmitButton"]>button:disabled{
        background:#e3d9ef !important;
        border-color:#d2c2e2 !important;
        color:#8a7a99 !important;
        box-shadow:none !important;
    }

    div[data-baseweb="input"],
    div[data-baseweb="base-input"],
    div[data-baseweb="textarea"],
    textarea,
    div[data-baseweb="select"]>div{
        background:#fff !important;
        border-color:#d4c8e8 !important;
        border-radius:9px !important;
        color:#2d213d !important;
    }

    /* ===== dataframe: approved light table ===== */
    [data-testid="stDataFrame"]{
        background:#fbfaff !important;
        border:1px solid #d8ccef !important;
        border-radius:11px !important;
        overflow:hidden !important;
    }
    [data-testid="stDataFrame"] [role="columnheader"]{
        background:#e9dff7 !important;
        color:#493366 !important;
        font-weight:750 !important;
    }

    /* ===== tabs ===== */
    .stTabs [data-baseweb="tab-list"]{
        border-bottom:1px solid #ded4ef !important;
        gap:.2rem !important;
    }
    .stTabs [data-baseweb="tab"]{
        color:#726486 !important;
        font-weight:700 !important;
    }
    .stTabs [aria-selected="true"]{
        color:#6e48bb !important;
    }

    @media(max-width:1000px){
        .cg-kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr));}
        .cg-user-chip{display:none;}
        [data-testid="stMainBlockContainer"]{padding:1.6rem 1rem !important;}
        .logout-spacer{height:55px !important;}
    }
    </style>
    """,
    unsafe_allow_html=True,
)



# ============================================================
# FINAL AUTHORITATIVE UI LAYOUT
# Wide/landscape login + compact user/admin application pages
# ============================================================
st.markdown("""
<style>
:root{
  --cg-purple:#7b55c7;
  --cg-purple2:#9b7ad1;
  --cg-mauve:#a98bc8;
  --cg-bg:#faf8ff;
  --cg-panel:#f5f0fc;
  --cg-border:#d8caee;
  --cg-text:#241638;
  --cg-muted:#756987;
}

/* ---------- GLOBAL ---------- */
html, body, [data-testid="stAppViewContainer"]{
  background:linear-gradient(135deg,#fbfaff 0%,#f5f0fc 100%) !important;
}
[data-testid="stMainBlockContainer"]{
  max-width:1680px !important;
  padding:1.55rem 2rem 2rem !important;
}
h1,h2,h3,h4,p,label,div{ color:var(--cg-text); }

/* ---------- LOGIN / REGISTER ----------
   Main fix: do NOT allow the auth card to become a skinny tall column.
*/
body:has(.cg-auth-page) [data-testid="stMainBlockContainer"],
body:has(.auth-page) [data-testid="stMainBlockContainer"],
body:has(.login-page) [data-testid="stMainBlockContainer"]{
  max-width:1180px !important;
  width:min(94vw,1180px) !important;
  padding-top:2rem !important;
  margin:auto !important;
}

/* Common auth wrappers used by previous versions */
.cg-auth-shell,.cg-login-shell,.login-container,.auth-container,
.cg-auth-card,.login-card,.auth-card{
  width:min(92vw,920px) !important;
  max-width:920px !important;
  min-width:0 !important;
  margin-left:auto !important;
  margin-right:auto !important;
}

/* If the auth form is inside Streamlit columns, stop the center column
   from being forced to ~300px. */
body:has(.cg-auth-page) [data-testid="stHorizontalBlock"],
body:has(.auth-page) [data-testid="stHorizontalBlock"],
body:has(.login-page) [data-testid="stHorizontalBlock"]{
  gap:1rem !important;
}

/* Header should stay compact */
.cg-auth-hero,.login-hero,.auth-hero{
  max-width:820px !important;
  margin:0 auto 1.1rem !important;
  text-align:center !important;
}
.cg-auth-hero h1,.login-hero h1,.auth-hero h1{
  margin:.25rem 0 !important;
}

/* Inputs/buttons: comfortable landscape sizing */
body:has(.cg-auth-page) [data-testid="stTextInput"],
body:has(.auth-page) [data-testid="stTextInput"],
body:has(.login-page) [data-testid="stTextInput"]{
  width:100% !important;
}
body:has(.cg-auth-page) .stButton>button,
body:has(.auth-page) .stButton>button,
body:has(.login-page) .stButton>button{
  width:100% !important;
  min-height:42px !important;
  border-radius:8px !important;
}

/* ---------- SIDEBAR ---------- */
[data-testid="stSidebar"]{
  min-width:250px !important;
  max-width:250px !important;
  background:linear-gradient(180deg,#f8f4ff 0%,#f1e9fb 100%) !important;
  border-right:1px solid var(--cg-border) !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{
  gap:.7rem !important;
}
[data-testid="stSidebar"] .stButton>button{
  min-height:48px !important;
  border-radius:10px !important;
  width:100% !important;
}

/* ---------- DASHBOARD ---------- */
.cg-head{
  min-height:66px !important;
  margin-bottom:.85rem !important;
}
.cg-kpi-row{
  display:grid !important;
  grid-template-columns:repeat(4,minmax(0,1fr)) !important;
  gap:.85rem !important;
}
.cg-kpi{
  min-height:86px !important;
  padding:.8rem 1rem !important;
  background:linear-gradient(135deg,#fbf9ff,#eee6fa) !important;
  border:1px solid var(--cg-border) !important;
  border-radius:12px !important;
}
.cg-kpi-value{font-size:1.55rem !important;font-weight:850 !important;}
.cg-kpi-label{font-size:.78rem !important;color:var(--cg-muted) !important;}

/* Keep cards compact instead of stretching vertically */
.cg-card,.cg-panel,.cg-chart-card,.cg-table-card{
  background:linear-gradient(145deg,#fdfcff,#f3edfb) !important;
  border:1px solid var(--cg-border) !important;
  border-radius:12px !important;
  padding:.85rem !important;
  height:auto !important;
  min-height:0 !important;
}

/* Tables */
[data-testid="stDataFrame"]{
  border:1px solid var(--cg-border) !important;
  border-radius:10px !important;
  overflow:hidden !important;
}

/* Mauve/purple action buttons */
.stButton>button,
.stDownloadButton>button,
button[kind="primary"]{
  background:linear-gradient(90deg,var(--cg-mauve),var(--cg-purple)) !important;
  color:white !important;
  border:0 !important;
  border-radius:8px !important;
}
.stButton>button:hover,.stDownloadButton>button:hover{
  filter:brightness(.98);
}

/* User + admin content should use horizontal space */
.cg-user-page-marker~div,
.cg-admin-page-marker~div{
  max-width:none !important;
}

/* Responsive fallback only for smaller screens */
@media(max-width:1050px){
  .cg-kpi-row{grid-template-columns:repeat(2,minmax(0,1fr)) !important;}
  [data-testid="stMainBlockContainer"]{padding-left:1rem !important;padding-right:1rem !important;}
}
</style>
""", unsafe_allow_html=True)



# =========================================================
# FULL-WIDTH TWO-COLUMN ANALYSIS WORKSPACE
# =========================================================
st.markdown(
    """
    <style>
    /* Only the signed-in analysis page gets the extra horizontal space. */
    body:has(.cg-analysis-page-marker) [data-testid="stMainBlockContainer"]{
        max-width:none !important;
        width:100% !important;
        padding:1.35rem 1.35rem 2rem !important;
        margin:0 !important;
    }

    body:has(.cg-analysis-page-marker) [data-testid="stHorizontalBlock"]{
        width:100% !important;
        max-width:none !important;
    }

    body:has(.cg-analysis-page-marker) [data-testid="stColumn"]{
        min-width:0 !important;
    }

    .cg-empty-analysis{
        min-height:390px;
        display:flex;
        flex-direction:column;
        align-items:center;
        justify-content:center;
        text-align:center;
        padding:2.5rem 2rem;
    }

    .cg-empty-analysis-icon{
        width:68px;
        height:68px;
        display:flex;
        align-items:center;
        justify-content:center;
        border-radius:20px;
        border:1px solid #d8caee;
        background:linear-gradient(145deg,#fff,#f0e8fa);
        color:#7956c7;
        font-size:1.8rem;
        margin-bottom:1rem;
        box-shadow:0 8px 22px rgba(90,62,145,.07);
    }

    .cg-empty-analysis-title{
        font-size:1.1rem;
        font-weight:850;
        color:#2b1d42;
        margin-bottom:.45rem;
    }

    .cg-empty-analysis-copy{
        max-width:430px;
        color:#786b8c;
        font-size:.88rem;
        line-height:1.55;
    }

    /* Keep the two main panels visually balanced on laptop screens. */
    body:has(.cg-analysis-page-marker) .cg-page-header{
        margin-bottom:.8rem !important;
    }

    body:has(.cg-analysis-page-marker) [data-testid="stVerticalBlockBorderWrapper"]{
        width:100% !important;
    }

    /* Collapse back to one column on smaller screens. */
    @media(max-width:900px){
        body:has(.cg-analysis-page-marker) [data-testid="stMainBlockContainer"]{
            padding:1rem !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# =========================================================
# FILE NAMES
# =========================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
MODELS_DIR = PROJECT_DIR / "models"

# Legacy CSV files, trained model files, and generated exports are stored in
# their respective project-level folders. Keeping these paths relative to this
# file allows CyberGuard AI to work regardless of where the project is copied.
USERS_FILE = PROJECT_DIR / "users.csv"
LOGS_FILE = PROJECT_DIR / "logs.csv"
REPORTS_FILE = PROJECT_DIR / "reports.csv"
MODEL_FILE = MODELS_DIR / "model.pkl"
VECTORIZER_FILE = MODELS_DIR / "vectorizer.pkl"
TRAINING_LOOKUP_FILE = MODELS_DIR / "training_lookup.pkl"
METRICS_FILE = MODELS_DIR / "model_metrics.json"
EXPORTS_DIR = PROJECT_DIR / "exports"
CSV_ADMIN_EXPORTS_DIR = EXPORTS_DIR / "csv" / "admin"
CSV_USERS_EXPORTS_DIR = EXPORTS_DIR / "csv" / "users"
PDF_ADMIN_EXPORTS_DIR = EXPORTS_DIR / "pdf" / "admin"
PDF_USERS_EXPORTS_DIR = EXPORTS_DIR / "pdf" / "users"

for export_directory in (
    CSV_ADMIN_EXPORTS_DIR,
    CSV_USERS_EXPORTS_DIR,
    PDF_ADMIN_EXPORTS_DIR,
    PDF_USERS_EXPORTS_DIR,
):
    export_directory.mkdir(parents=True, exist_ok=True)


def safe_file_component(value, fallback="user"):
    safe_value = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value),
    ).strip("_")
    return safe_value or fallback


def export_timestamp(value=None):
    timestamp_value = value or datetime.now()
    return timestamp_value.strftime("%d-%m-%Y_%I-%M-%S-%p")


def get_export_directory(export_type, role, username):
    if export_type not in {"csv", "pdf"}:
        raise ValueError("Unsupported export type.")

    if role == "admin":
        directory = (
            CSV_ADMIN_EXPORTS_DIR
            if export_type == "csv"
            else PDF_ADMIN_EXPORTS_DIR
        )
    else:
        username_directory = safe_file_component(username)
        parent_directory = (
            CSV_USERS_EXPORTS_DIR
            if export_type == "csv"
            else PDF_USERS_EXPORTS_DIR
        )
        directory = parent_directory / username_directory

    directory.mkdir(parents=True, exist_ok=True)
    return directory


def migrate_legacy_detection_exports():
    """Move old CSV exports into the current role-based folder structure."""
    legacy_directory = EXPORTS_DIR / "detection_history"
    if not legacy_directory.is_dir():
        return 0

    migrated_count = 0
    for legacy_file in legacy_directory.glob("*.csv"):
        lower_name = legacy_file.name.lower()
        destination_directory = CSV_ADMIN_EXPORTS_DIR

        if (
            lower_name.startswith("detection_history_")
            and "admin" not in lower_name
            and "all-users" not in lower_name
        ):
            scope_text = legacy_file.stem[len("detection_history_"):]
            username_part = re.split(
                r"_(?=(?:\d{2}-\d{2}-\d{4}|\d{8}|\d{4}-\d{2}-\d{2}))",
                scope_text,
                maxsplit=1,
            )[0]
            if username_part and username_part != scope_text:
                destination_directory = (
                    CSV_USERS_EXPORTS_DIR
                    / safe_file_component(username_part)
                )

        destination_directory.mkdir(parents=True, exist_ok=True)
        destination_file = destination_directory / legacy_file.name
        duplicate_number = 1
        while destination_file.exists():
            destination_file = destination_directory / (
                f"{legacy_file.stem}_{duplicate_number}"
                f"{legacy_file.suffix}"
            )
            duplicate_number += 1

        legacy_file.replace(destination_file)
        migrated_count += 1

    try:
        legacy_directory.rmdir()
    except OSError:
        pass

    return migrated_count



def is_multiword_detection(message):
    """Return True only when a detection message contains at least 2 words.

    Single-word analyses remain stored in SQLite for audit/testing purposes,
    but are intentionally excluded from user/admin history views and reports.
    """
    if message is None:
        return False
    words = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?", str(message))
    return len(words) >= 2


def filter_multiword_detections(dataframe):
    """Legacy helper retained for compatibility; not used by history/report pages."""
    if dataframe is None:
        return pd.DataFrame()
    filtered = dataframe.copy()
    if filtered.empty or "Message" not in filtered.columns:
        return filtered
    return filtered[
        filtered["Message"].apply(is_multiword_detection)
    ].copy()


def format_score_as_percentage(value):
    """Format a numeric cyberbullying score as a clean percentage."""
    try:
        numeric_value = round(float(value), 2)
        if numeric_value.is_integer():
            return f"{int(numeric_value)}%"
        return f"{numeric_value:.2f}".rstrip("0").rstrip(".") + "%"
    except (TypeError, ValueError):
        return value


def format_score_column(dataframe, column_name):
    """Return a copy with the selected score column displayed as a percentage."""
    if dataframe is None:
        return dataframe
    formatted = dataframe.copy()
    if column_name in formatted.columns:
        formatted[column_name] = formatted[column_name].apply(
            format_score_as_percentage
        )
    return formatted


def style_dashboard_dataframe(dataframe):
    """Apply the CyberGuard lavender table palette and risk highlighting."""
    if not isinstance(dataframe, pd.DataFrame) or dataframe.empty:
        return dataframe

    styled = dataframe.style.set_properties(
        **{
            "background-color": "#fcfbff",
            "color": "#302441",
            "border-color": "#d4c8e8",
        }
    ).set_table_styles(
        [
            {
                "selector": "th",
                "props": [
                    ("background-color", "#e9dff7"),
                    ("color", "#493366"),
                    ("border-color", "#c7b8e1"),
                    ("font-weight", "700"),
                ],
            },
            {
                "selector": "td",
                "props": [
                    ("background-color", "#fbf9ff"),
                    ("color", "#302441"),
                    ("border-color", "#d4c8e8"),
                ],
            },
        ]
    )

    risk_display_column = (
        "Risk Level"
        if "Risk Level" in dataframe.columns
        else ("Risk" if "Risk" in dataframe.columns else None)
    )

    if risk_display_column:
        risk_colours = {
            "high": "background-color: #f1c8d0; color: #7b2031; font-weight: 700;",
            "medium": "background-color: #f5dfb6; color: #744d0d; font-weight: 700;",
            "low": "background-color: #cce9df; color: #175b49; font-weight: 700;",
            "non-cyberbullying": "background-color: #dceee8; color: #175b49; font-weight: 700;",
            "unmapped category": "background-color: #e4e1ea; color: #51465e; font-weight: 700;",
        }

        def colour_risk_column(values):
            return [
                risk_colours.get(str(value).strip().lower(), "")
                for value in values
            ]

        styled = styled.apply(
            colour_risk_column,
            subset=[risk_display_column],
        )

    return styled



def get_browser_session_token():
    try:
        token = st.query_params.get("session", "")
        if isinstance(token, list):
            return token[0] if token else ""
        return str(token)
    except AttributeError:
        parameters = st.experimental_get_query_params()
        values = parameters.get("session", [])
        return values[0] if values else ""


def set_browser_session_token(token):
    try:
        if token:
            st.query_params["session"] = token
        elif "session" in st.query_params:
            del st.query_params["session"]
    except AttributeError:
        if token:
            st.experimental_set_query_params(session=token)
        else:
            st.experimental_set_query_params()


def get_auth_portal():
    """Read the requested login portal without changing session handling."""
    try:
        portal = st.query_params.get("portal", "user")
        if isinstance(portal, list):
            portal = portal[0] if portal else "user"
    except AttributeError:
        parameters = st.experimental_get_query_params()
        portal_values = parameters.get("portal", ["user"])
        portal = portal_values[0] if portal_values else "user"
    return "admin" if str(portal).lower() == "admin" else "user"


def complete_login(matched_user):
    """Create the persistent session after a portal role check succeeds."""
    # Never carry transient analysis UI from a previous signed-in account.
    st.session_state.batch_analysis_results = []
    st.session_state.batch_reported_keys = set()
    st.session_state.last_analysis_result = None
    st.session_state.pop("analysis_message", None)
    session_token = create_session(matched_user["username"])
    st.session_state.logged_in = True
    st.session_state.username = matched_user["username"]
    st.session_state.role = matched_user["role"]
    st.session_state.session_token = session_token
    st.session_state.phone_prompt_pending = (
        matched_user["role"] == "user"
        and not str(matched_user.get("phone") or "").strip()
    )
    set_browser_session_token(session_token)
    st.rerun()


def reset_login_state(message=None):
    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.session_token = None
    st.session_state.phone_prompt_pending = False
    st.session_state.pop("pending_dashboard_navigation", None)
    # Batch results are browser-session UI state, not database history. Clear
    # them whenever authentication ends so another user cannot inherit them.
    st.session_state.batch_analysis_results = []
    st.session_state.batch_reported_keys = set()
    st.session_state.last_analysis_result = None
    st.session_state.pop("analysis_message", None)
    if message:
        st.session_state.auth_notice = message


# Create/migrate the SQLite schema only once per Streamlit process.
# Streamlit reruns this script on every interaction, so running database
# initialization and CSV migration at top level makes every click wait for
# the database work again.
@st.cache_resource(show_spinner=False)
def prepare_database_once():
    initialise_database()
    migrate_csv_data(USERS_FILE, LOGS_FILE, REPORTS_FILE)
    return True


prepare_database_once()


# =========================================================
# SESSION STATE
# =========================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = None

if "role" not in st.session_state:
    st.session_state.role = None

if "session_token" not in st.session_state:
    st.session_state.session_token = None

if "auth_notice" not in st.session_state:
    st.session_state.auth_notice = None

if "phone_prompt_pending" not in st.session_state:
    st.session_state.phone_prompt_pending = False

# Preserve the latest multi-message analysis across Streamlit reruns so that
# per-message report buttons remain clickable after the initial analysis.
if "batch_analysis_results" not in st.session_state:
    st.session_state.batch_analysis_results = []

if "batch_reported_keys" not in st.session_state:
    st.session_state.batch_reported_keys = set()

if "last_analysis_result" not in st.session_state:
    st.session_state.last_analysis_result = None

if "generated_report_pdf" not in st.session_state:
    st.session_state.generated_report_pdf = None

if "generated_report_filename" not in st.session_state:
    st.session_state.generated_report_filename = None

browser_session_token = get_browser_session_token()

if not st.session_state.logged_in and browser_session_token:
    restored_user, session_status = validate_session(browser_session_token)
    if restored_user:
        st.session_state.logged_in = True
        st.session_state.username = restored_user["username"]
        st.session_state.role = restored_user["role"]
        st.session_state.session_token = browser_session_token
    else:
        set_browser_session_token("")
        reset_login_state(
            (
                "Your session expired. Please sign in again."
                if session_status == "expired"
                else (
                    "Verify your email address before signing in."
                    if session_status == "unverified"
                    else "Please sign in to continue."
                )
            )
        )

elif st.session_state.logged_in:
    active_token = st.session_state.session_token or browser_session_token
    restored_user, session_status = validate_session(active_token)
    if restored_user:
        st.session_state.username = restored_user["username"]
        st.session_state.role = restored_user["role"]
        st.session_state.session_token = active_token
    else:
        set_browser_session_token("")
        reset_login_state(
            (
                f"Your session expired after {SESSION_TIMEOUT_MINUTES} "
                "minutes of inactivity. Please sign in again."
                if session_status == "expired"
                else (
                    "Your email address must be verified before signing in."
                    if session_status == "unverified"
                    else "Please sign in to continue."
                )
            )
        )

# Load detection history once for this browser session. Functions that add
# or clear detections explicitly refresh this state when the data changes.
if "logs" not in st.session_state:
    st.session_state.logs = get_detections()


# =========================================================
# VALIDATION FUNCTIONS
# =========================================================

def valid_password(password):
    """
    Password requirements:
    - 8 to 12 characters
    - At least one lowercase letter
    - At least one uppercase letter
    - At least one number
    - At least one special character
    """

    pattern = (
        r"^(?=.*[a-z])"
        r"(?=.*[A-Z])"
        r"(?=.*\d)"
        r"(?=.*[@$!%*?&])"
        r".{8,12}$"
    )

    return bool(
        re.match(
            pattern,
            password
        )
    )


def valid_email(email):
    """
    Only allows Gmail, Yahoo and Outlook accounts.
    """

    allowed_domains = [
        "@gmail.com",
        "@yahoo.com",
        "@outlook.com"
    ]

    email = email.strip().lower()

    return any(
        email.endswith(domain)
        for domain in allowed_domains
    )


def valid_phone_number(phone_number):
    """Allow an optional international or Malaysian-style phone number."""
    phone_text = str(phone_number).strip()
    if not phone_text:
        return True
    if not re.fullmatch(r"\+?[0-9][0-9\s-]{7,19}", phone_text):
        return False
    digit_count = len(re.sub(r"\D", "", phone_text))
    return 9 <= digit_count <= 15


def valid_username(username):
    """
    Username must start with a letter and may then contain letters,
    numbers or underscores. Length must be 3 to 20 characters.
    """
    reserved_usernames = {
        "admin",
        "administrator",
        "moderator",
        "root",
        "security",
        "support",
        "system",
    }
    pattern = r"^[A-Za-z][A-Za-z0-9_]{2,19}$"
    return bool(re.fullmatch(pattern, username)) and (
        username.lower() not in reserved_usernames
    )


def get_email_delivery_settings():
    """Read SMTP settings from Streamlit secrets or environment variables."""
    try:
        secret_values = st.secrets.get("email", {})
    except Exception:
        secret_values = {}

    def setting(secret_name, environment_name, default=""):
        environment_value = os.getenv(environment_name)
        if environment_value not in {None, ""}:
            return environment_value
        try:
            return secret_values.get(secret_name, default)
        except AttributeError:
            return default

    try:
        port = int(setting("smtp_port", "CYBERGUARD_SMTP_PORT", 587))
    except (TypeError, ValueError):
        port = 587

    username = str(
        setting("smtp_username", "CYBERGUARD_SMTP_USERNAME")
    ).strip()
    return {
        "host": str(
            setting(
                "smtp_host",
                "CYBERGUARD_SMTP_HOST",
                "smtp.gmail.com",
            )
        ).strip(),
        "port": port,
        "username": username,
        "password": str(
            setting("smtp_password", "CYBERGUARD_SMTP_PASSWORD")
        ),
        "sender": str(
            setting(
                "sender_email",
                "CYBERGUARD_SENDER_EMAIL",
                username,
            )
        ).strip(),
    }


def send_authentication_code(recipient_email, username, code, purpose):
    """Send a registration or password-reset code through configured SMTP."""
    settings = get_email_delivery_settings()
    if not all(
        [
            settings["host"],
            settings["username"],
            settings["password"],
            settings["sender"],
        ]
    ):
        raise RuntimeError(
            "Email delivery is not configured. Create "
            ".streamlit/secrets.toml using the included example file."
        )

    if purpose == "email_verification":
        subject = "Verify your CyberGuard AI account"
        action_text = "verify your email address"
    else:
        subject = "Reset your CyberGuard AI password"
        action_text = "reset your password"

    email_message = EmailMessage()
    email_message["Subject"] = subject
    email_message["From"] = settings["sender"]
    email_message["To"] = recipient_email
    email_message.set_content(
        f"Hello {username},\n\n"
        f"Use this six-digit code to {action_text}:\n\n"
        f"{code}\n\n"
        "The code expires in 10 minutes. If you did not request it, "
        "you can ignore this email.\n\n"
        "CyberGuard AI"
    )

    tls_context = ssl.create_default_context()
    if settings["port"] == 465:
        with smtplib.SMTP_SSL(
            settings["host"],
            settings["port"],
            context=tls_context,
            timeout=20,
        ) as smtp_server:
            smtp_server.login(settings["username"], settings["password"])
            smtp_server.send_message(email_message)
    else:
        with smtplib.SMTP(
            settings["host"],
            settings["port"],
            timeout=20,
        ) as smtp_server:
            smtp_server.ehlo()
            smtp_server.starttls(context=tls_context)
            smtp_server.ehlo()
            smtp_server.login(settings["username"], settings["password"])
            smtp_server.send_message(email_message)


def issue_and_email_code(username, purpose):
    """Issue a database-backed code and deliver it to the registered inbox."""
    code_result = issue_verification_code(username, purpose)
    if not code_result.get("success"):
        return False, code_result.get(
            "message",
            "A verification code could not be created.",
        )

    try:
        send_authentication_code(
            code_result["email"],
            code_result["username"],
            code_result["code"],
            purpose,
        )
    except Exception as email_error:
        return False, str(email_error)

    return (
        True,
        f"A six-digit code was sent to {code_result['email']}. "
        f"It expires in {code_result['expires_minutes']} minutes.",
    )


# =========================================================
# LOGIN AND REGISTRATION
# =========================================================

if not st.session_state.logged_in:

    st.markdown('<div class="cg-auth-page"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <style>
        /* APPROVED LOGIN MOCKUP — no background image */
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"]{
            background:
                radial-gradient(circle at 50% 0%,rgba(163,133,220,.08),transparent 34%),
                #faf9ff !important;
        }
        [data-testid="stHeader"]{
            background:#faf9ff !important;
            border-bottom:0 !important;
        }
        [data-testid="stMainBlockContainer"]{
            max-width:760px !important;
            padding-top:2.2rem !important;
            padding-bottom:2rem !important;
        }
        .login-brand{
            text-align:center;
            margin:0 auto 1.35rem;
        }
        .login-brand .brand-mark{
            width:58px;height:58px;
            margin:0 auto .9rem;
            display:flex;align-items:center;justify-content:center;
            border:1px solid #cdbbea;
            border-radius:16px;
            background:linear-gradient(145deg,#fff,#f1eafb);
            color:#7048bf;
            font-size:1.42rem;
            box-shadow:0 8px 22px rgba(97,66,156,.07);
        }
        .login-brand h1{
            margin:0 !important;
            color:#5f3aaa !important;
            font-size:1.9rem !important;
            letter-spacing:-.03em !important;
            text-shadow:none !important;
        }
        .login-brand p{
            margin:.5rem auto 0 !important;
            max-width:560px;
            color:#77698d !important;
            font-size:.9rem;
            line-height:1.5;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"]{
            background:#fff !important;
            border:1px solid #ded4ef !important;
            border-radius:14px !important;
            box-shadow:0 14px 40px rgba(90,63,139,.08) !important;
        }
        [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"]
        [data-testid="stVerticalBlockBorderWrapper"]{
            background:#fbf9ff !important;
            box-shadow:none !important;
            border:1px solid #e4dcf1 !important;
        }
        .auth-heading{
            font-size:1.2rem;
            font-weight:850;
            color:#2c1c43 !important;
            margin:.3rem 0 .2rem;
        }
        .auth-copy{
            color:#7b6d90 !important;
            line-height:1.45;
        }
        .auth-role-link{
            margin-top:.85rem;
            padding-top:.85rem;
            border-top:1px solid #e3daf0;
        }
        .auth-role-link a{
            color:#7c56c4 !important;
            font-weight:700;
        }
        .admin-access-note{
            color:#8b6c3e !important;
            font-weight:650;
            margin-bottom:.25rem;
        }
        .stButton>button,
        [data-testid="stFormSubmitButton"]>button{
            background:linear-gradient(135deg,#b49ad5,#9b7ebd) !important;
            border-color:#a98aca !important;
            color:#fff !important;
        }
        .stButton>button:hover,
        [data-testid="stFormSubmitButton"]>button:hover{
            background:linear-gradient(135deg,#9c7ebd,#8768aa) !important;
        }
        .stButton>button:disabled,
        [data-testid="stFormSubmitButton"]>button:disabled{
            background:#e9e0f2 !important;
            color:#8f829c !important;
            border-color:#d9cae6 !important;
        }
        .cg-auth-footer{
            text-align:center;
            margin-top:1.4rem;
            font-size:.75rem;
            color:#a092ae;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    auth_portal = get_auth_portal()

    if st.session_state.auth_notice:
        auth_notice_text = str(st.session_state.auth_notice)
        if auth_notice_text.startswith("SUCCESS:"):
            st.success(auth_notice_text.replace("SUCCESS:", "", 1).strip())
        else:
            st.warning(auth_notice_text)
        st.session_state.auth_notice = None

    if auth_portal == "admin":
        _, auth_column, _ = st.columns([0.55, 1.0, 0.55], gap="large")

        with auth_column:
            st.markdown(
                """<div class="login-brand"><div class="brand-mark">🛡</div>
                <h1>CYBERGUARD AI</h1><p>Development of Keyword-Based Cyberbullying Detection &amp; Dashboard Visualization<br>Administrative access for authorised monitoring and case-review personnel.</p></div>""",
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                st.markdown(
                    """
                    <div class="auth-heading">Welcome back, Administrator!</div>
                    <div class="admin-access-note">
                        🔒 Authorised Personnel Only
                    </div>
                    <div class="auth-copy">
                        Enter an administrator account to access system-wide
                        monitoring and case management.
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                with st.form("admin_login_form"):
                    admin_username = st.text_input(
                        "Admin Username",
                        placeholder="Enter administrator username",
                        key="admin_login_username"
                    )
                    admin_password = st.text_input(
                        "Password",
                        type="password",
                        placeholder="Enter administrator password",
                        key="admin_login_password"
                    )
                    admin_login_submitted = st.form_submit_button(
                        "Admin Sign In",
                        width='stretch'
                    )

                if admin_login_submitted:
                    admin_username = admin_username.strip()
                    if not admin_username or not admin_password:
                        st.warning(
                            "Please enter the administrator username "
                            "and password."
                        )
                    else:
                        try:
                            matched_user = authenticate_user(
                                admin_username,
                                admin_password,
                            )
                            if not matched_user:
                                st.error("Invalid username or password.")
                            elif matched_user["role"] != "admin":
                                st.error(
                                    "Access denied. This portal accepts "
                                    "administrator accounts only."
                                )
                            else:
                                complete_login(matched_user)
                        except Exception as error:
                            st.error(
                                f"Unable to sign in: {error}"
                            )

                st.markdown(
                    """
                    <div class="auth-role-link">
                        <a href="?portal=user" target="_self">
                            ← Back to User Login
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    else:
        _, auth_column, _ = st.columns([0.55, 1.0, 0.55], gap="large")

        with auth_column:
            st.markdown(
                """<div class="login-brand"><div class="brand-mark">🛡</div>
                <h1>CYBERGUARD AI</h1><p>Development of Keyword-Based Cyberbullying Detection &amp; Dashboard Visualization<br>Analysing online messages, identifying harmful content, and supporting safer digital communities.</p></div>""",
                unsafe_allow_html=True,
            )
            with st.container(border=True):
                login_tab, register_tab = st.tabs(
                    ["SIGN IN", "CREATE ACCOUNT"]
                )

                with login_tab:
                    st.markdown(
                        """
                        <div class="auth-heading">Welcome back!</div>
                        <div class="auth-copy">
                            Sign in to access your cyberbullying monitoring
                            dashboard.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    with st.form("user_login_form"):
                        username = st.text_input(
                            "Username",
                            placeholder="Enter your username",
                            key="login_username"
                        )
                        password = st.text_input(
                            "Password",
                            type="password",
                            placeholder="Enter your password",
                            key="login_password"
                        )
                        login_submitted = st.form_submit_button(
                            "Sign In",
                            width='stretch'
                        )

                    if login_submitted:
                        username = username.strip()
                        if not username or not password:
                            st.warning(
                                "Please enter your username and password."
                            )
                        else:
                            try:
                                # Check account existence first so an
                                # unregistered username gets a clear message.
                                existing_user = get_user(username)

                                if not existing_user:
                                    st.error(
                                        "Account not found. Please create an "
                                        "account first."
                                    )
                                else:
                                    matched_user = authenticate_user(
                                        username,
                                        password,
                                    )
                                    if not matched_user:
                                        st.error(
                                            "Invalid username or password."
                                        )
                                    elif matched_user["role"] == "admin":
                                        st.error(
                                            "Administrator accounts must use "
                                            "Administrator Access below."
                                        )
                                    elif not matched_user.get(
                                        "email_verified",
                                        False,
                                    ):
                                        st.error(
                                            "Verify your email address before "
                                            "signing in. Open CREATE ACCOUNT and "
                                            "use the Email Verification section."
                                        )
                                    else:
                                        complete_login(matched_user)
                            except Exception as error:
                                st.error(
                                    f"Unable to sign in: {error}"
                                )

                    with st.expander("Forgot password?"):
                        st.caption(
                            "Request a six-digit reset code using your "
                            "registered username."
                        )

                        with st.form("request_password_reset_form"):
                            reset_request_username = st.text_input(
                                "Username",
                                key="reset_request_username",
                            )
                            request_reset_submitted = (
                                st.form_submit_button(
                                    "Send Reset Code",
                                    width='stretch',
                                )
                            )

                        if request_reset_submitted:
                            reset_request_username = (
                                reset_request_username.strip()
                            )
                            reset_account = get_user(
                                reset_request_username
                            )
                            if (
                                not reset_request_username
                                or not reset_account
                                or reset_account.get("role") != "user"
                            ):
                                st.error(
                                    "Enter a registered user username."
                                )
                            else:
                                sent, reset_message = issue_and_email_code(
                                    reset_request_username,
                                    "password_reset",
                                )
                                if sent:
                                    st.success(reset_message)
                                else:
                                    st.error(reset_message)

                        st.divider()

                        with st.form("complete_password_reset_form"):
                            reset_username = st.text_input(
                                "Username",
                                key="complete_reset_username",
                            )
                            reset_code = st.text_input(
                                "Six-Digit Code",
                                max_chars=6,
                                key="complete_reset_code",
                            )
                            reset_new_password = st.text_input(
                                "New Password",
                                type="password",
                                key="reset_new_password",
                            )
                            reset_confirm_password = st.text_input(
                                "Confirm New Password",
                                type="password",
                                key="reset_confirm_password",
                            )
                            complete_reset_submitted = (
                                st.form_submit_button(
                                    "Reset Password",
                                    width='stretch',
                                )
                            )

                        if complete_reset_submitted:
                            reset_username = reset_username.strip()
                            reset_code = reset_code.strip()
                            if not all(
                                [
                                    reset_username,
                                    reset_code,
                                    reset_new_password,
                                    reset_confirm_password,
                                ]
                            ):
                                st.error("Complete all reset fields.")
                            elif not re.fullmatch(r"\d{6}", reset_code):
                                st.error("Enter the six-digit email code.")
                            elif not valid_password(reset_new_password):
                                st.error(
                                    "The new password does not meet the "
                                    "password policy."
                                )
                            elif (
                                reset_new_password
                                != reset_confirm_password
                            ):
                                st.error("New passwords do not match.")
                            else:
                                code_valid, code_message = (
                                    verify_verification_code(
                                        reset_username,
                                        "password_reset",
                                        reset_code,
                                    )
                                )
                                if not code_valid:
                                    st.error(code_message)
                                else:
                                    reset_done, reset_message = (
                                        set_user_password(
                                            reset_username,
                                            reset_new_password,
                                        )
                                    )
                                    if reset_done:
                                        delete_user_sessions(reset_username)
                                        st.session_state.auth_notice = (
                                            "Password reset successfully. "
                                            "Sign in using your new password."
                                        )
                                        st.rerun()
                                    else:
                                        st.error(reset_message)

                with register_tab:
                    st.markdown(
                        """
                        <div class="auth-heading">Create an account</div>
                        <div class="auth-copy">
                            Register to analyse messages and review your
                            detections.
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    with st.form("register_form"):
                        username = st.text_input(
                            "Username",
                            placeholder="Choose a username",
                            key="register_username"
                        )
                        email = st.text_input(
                            "Email",
                            placeholder="name@example.com",
                            key="register_email"
                        )
                        password = st.text_input(
                            "Password",
                            type="password",
                            placeholder="Create a strong password",
                            key="register_password"
                        )
                        confirm_password = st.text_input(
                            "Confirm Password",
                            type="password",
                            placeholder="Enter the password again",
                            key="confirm_password"
                        )

                        st.caption(
                            "Username: 3–20 characters, begin with a letter, "
                            "and use letters, numbers or underscores only."
                        )
                        st.caption(
                            "Use 8–12 characters with uppercase, lowercase, "
                            "a number, and one symbol (@$!%*?&)."
                        )
                        register_submitted = st.form_submit_button(
                            "Create Account",
                            width='stretch'
                        )

                    if register_submitted:
                        username = username.strip()
                        email = email.strip().lower()

                        if (
                            not username
                            or not email
                            or not password
                            or not confirm_password
                        ):
                            st.error("All fields are required.")
                        elif not valid_username(username):
                            st.error(
                                "Username must be 3–20 characters, start "
                                "with a letter, use only letters, numbers "
                                "or underscores, and must not be a "
                                "reserved name."
                            )
                        elif not valid_email(email):
                            st.error(
                                "Please use a Gmail, Yahoo or Outlook email."
                            )
                        elif not valid_password(password):
                            st.error(
                                "Your password does not meet the password "
                                "policy."
                            )
                        elif password != confirm_password:
                            st.error("Passwords do not match.")
                        else:
                            try:
                                account_created, account_message = create_user(
                                    username,
                                    email,
                                    password,
                                )
                                if account_created:
                                    st.session_state[
                                        "pending_verification_username"
                                    ] = username
                                    sent, verification_message = (
                                        issue_and_email_code(
                                            username,
                                            "email_verification",
                                        )
                                    )
                                    if sent:
                                        st.success(
                                            "Account created. "
                                            f"{verification_message}"
                                        )
                                    else:
                                        st.warning(
                                            "Account created, but the "
                                            "verification email was not sent. "
                                            f"{verification_message} Use the "
                                            "resend option below after email "
                                            "delivery is configured."
                                        )
                                else:
                                    st.error(account_message)
                            except Exception as error:
                                st.error(
                                    f"Registration failed: {error}"
                                )

                    pending_verification_username = st.session_state.get(
                        "pending_verification_username",
                        "",
                    )
                    with st.expander(
                        "Email Verification",
                        expanded=bool(pending_verification_username),
                    ):
                        st.caption(
                            "Enter the six-digit code sent to your registered "
                            "inbox."
                        )

                        with st.form("verify_email_form"):
                            verification_username = st.text_input(
                                "Username",
                                value=pending_verification_username,
                                key="verification_username",
                            )
                            verification_code = st.text_input(
                                "Six-Digit Code",
                                max_chars=6,
                                key="email_verification_code",
                            )
                            verify_email_submitted = st.form_submit_button(
                                "Verify Email",
                                width='stretch',
                            )

                        if verify_email_submitted:
                            verification_username = (
                                verification_username.strip()
                            )
                            verification_code = verification_code.strip()
                            if not verification_username:
                                st.error("Enter your username.")
                            elif not re.fullmatch(
                                r"\d{6}",
                                verification_code,
                            ):
                                st.error("Enter the six-digit email code.")
                            else:
                                verified, verification_message = (
                                    verify_verification_code(
                                        verification_username,
                                        "email_verification",
                                        verification_code,
                                    )
                                )
                                if verified:
                                    st.session_state.pop(
                                        "pending_verification_username",
                                        None,
                                    )
                                    st.session_state.auth_notice = (
                                        "Email verified successfully. You can "
                                        "now sign in."
                                    )
                                    st.rerun()
                                else:
                                    st.error(verification_message)

                        with st.form("resend_verification_form"):
                            resend_username = st.text_input(
                                "Username for Resend",
                                value=pending_verification_username,
                                key="resend_verification_username",
                            )
                            resend_submitted = st.form_submit_button(
                                "Resend Verification Code",
                                width='stretch',
                            )

                        if resend_submitted:
                            resend_username = resend_username.strip()
                            if not resend_username:
                                st.error("Enter your username.")
                            else:
                                sent, resend_message = issue_and_email_code(
                                    resend_username,
                                    "email_verification",
                                )
                                if sent:
                                    st.success(resend_message)
                                else:
                                    st.error(resend_message)

                st.markdown(
                    """
                    <div class="auth-role-link">
                        <a href="?portal=admin" target="_self">
                            🔑 Login as Administrator
                        </a>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.markdown('<div class="cg-auth-footer">© 2026 CyberGuard AI. All rights reserved.</div>', unsafe_allow_html=True)

    st.stop()


# =========================================================
# SIDEBAR AFTER LOGIN
# =========================================================

st.sidebar.markdown(
    """
    <div class="cg-sidebar-brand">
        <div class="cg-sidebar-shield">🛡</div>
        <div class="cg-sidebar-name">CYBERGUARD AI</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.role == "admin":
    menu_options = [
        "Admin Dashboard",
        "System Detection History",
        "User Management",
        "System Reports",
        "Case Management",
        "Admin Profile"
    ]
else:
    menu_options = [
        "User Dashboard",
        "Analyse Message",
        "My Detection History",
        "My Reports",
        "Profile"
    ]

pending_navigation = st.session_state.pop(
    "pending_dashboard_navigation",
    None,
)
if pending_navigation in menu_options:
    st.session_state.dashboard_navigation = pending_navigation

if (
    "dashboard_navigation" in st.session_state
    and st.session_state.dashboard_navigation not in menu_options
):
    st.session_state.dashboard_navigation = menu_options[0]


@st.dialog("Complete Your Profile", dismissible=False)
def show_phone_number_prompt():
    st.write(
        "Your account does not have a phone number. Please update your "
        "contact details to complete your profile."
    )

    update_column, later_column = st.columns(2)

    with update_column:
        if st.button(
            "Update Phone Number",
            type="primary",
            width='stretch',
            key="phone_prompt_update",
        ):
            st.session_state.phone_prompt_pending = False
            st.session_state.pending_dashboard_navigation = "Profile"
            st.rerun()

    with later_column:
        if st.button(
            "Maybe Later",
            width='stretch',
            key="phone_prompt_later",
        ):
            st.session_state.phone_prompt_pending = False
            st.rerun()


if (
    st.session_state.role == "user"
    and st.session_state.phone_prompt_pending
):
    show_phone_number_prompt()

navigation_labels = {
    "User Dashboard": "🛡  Dashboard",
    "Analyse Message": "⌕  Analyse Message",
    "My Detection History": "◷  My Detection History",
    "My Reports": "▤  My Reports",
    "Profile": "♙  Profile",
    "Admin Dashboard": "🛡  Dashboard",
    "System Detection History": "◷  System Detection History",
    "User Management": "♙  User Management",
    "System Reports": "▤  System Reports",
    "Case Management": "▣  Case Management",
    "Admin Profile": "♙  Admin Profile",
}

dashboard_menu = st.sidebar.radio(
    "Navigation",
    menu_options,
    key="dashboard_navigation",
    format_func=lambda value: navigation_labels.get(value, value),
)

st.sidebar.markdown('<div class="logout-spacer"></div>', unsafe_allow_html=True)

if st.sidebar.button(
    "🚪 Logout",
    width='stretch'
):
    active_token = (
        st.session_state.session_token
        or get_browser_session_token()
    )
    delete_session(active_token)
    set_browser_session_token("")
    reset_login_state("You have been signed out. Please sign in to continue.")
    st.rerun()


# =========================================================
# LOAD MODEL AND VECTORIZER
# =========================================================

@st.cache_resource
def load_ai_files():

    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(
            f"{MODEL_FILE} was not found."
        )

    if not os.path.exists(VECTORIZER_FILE):
        raise FileNotFoundError(
            f"{VECTORIZER_FILE} was not found."
        )

    loaded_model = joblib.load(MODEL_FILE)
    loaded_vectorizer = joblib.load(VECTORIZER_FILE)

    return (
        loaded_model,
        loaded_vectorizer
    )

@st.cache_resource
def load_training_lookup():
    if not os.path.exists(TRAINING_LOOKUP_FILE):
        return {}

    return joblib.load(TRAINING_LOOKUP_FILE)


def load_authoritative_training_lookup():
    """
    Return the research keyword -> binary label mapping used by the app.

    The actual training_keyword.csv is authoritative. The saved
    training_lookup.pkl is retained for compatibility, but a keyword present
    in the research CSV always uses the CSV's binary label.

    This function changes no probability, classification threshold, or
    severity rule.
    """
    merged_lookup = {}

    # Compatibility lookup generated during model training.
    try:
        saved_lookup = load_training_lookup()
        if isinstance(saved_lookup, dict):
            for key, value in saved_lookup.items():
                cleaned_key = clean_text(key)
                if cleaned_key:
                    merged_lookup[cleaned_key] = int(value)
    except Exception:
        pass

    # Authoritative research-derived training CSV.
    for entry in load_training_keyword_categories():
        term = clean_text(entry.get("term", ""))
        label = str(entry.get("binary_label", "")).strip()

        if not term or label not in {"0", "1"}:
            continue

        merged_lookup[term] = int(label)

    return merged_lookup

try:
    model, vectorizer = load_ai_files()
    training_lookup = load_training_lookup()

except Exception as error:
    model = None
    vectorizer = None
    training_lookup = {}
    model_load_error = str(error)

# =========================================================
# TEXT CLEANING
# =========================================================

def repair_social_media_encoding(text):
    """
    Repair common copy/paste and CSV mojibake before validation/analysis.

    The original user message is still retained for display/history. This
    function only creates the internal analysis representation.
    """
    value = unescape(str(text))

    # Common UTF-8 text that was mistakenly decoded as Windows-1252/Latin-1.
    replacements = {
        "â€¦": "…",
        "â€™": "’",
        "â€˜": "‘",
        "â€œ": "“",
        "â€\x9d": "”",
        "â€“": "–",
        "â€”": "—",
        "Â ": " ",
        "Â": "",
    }
    for broken, repaired in replacements.items():
        value = value.replace(broken, repaired)

    # Conservative general mojibake repair. Only accept it when the result
    # removes typical mojibake markers instead of introducing new corruption.
    #
    # "ð" is included because UTF-8 emoji bytes are commonly mis-decoded as
    # Latin-1/Windows-1252 in social-media CSVs, producing strings such as
    # "ð\x9f\x98©ð\x9f\x98\x82" instead of the original emoji characters.
    # Repairing this is preprocessing only; it does not relax the English-only
    # language rule or alter model/classification/severity logic.
    mojibake_markers = ("Ã", "â", "Â", "ð")

    if any(marker in value for marker in mojibake_markers):
        try:
            candidate = value.encode("latin-1").decode("utf-8")

            old_markers = sum(
                value.count(marker)
                for marker in mojibake_markers
            )
            new_markers = sum(
                candidate.count(marker)
                for marker in mojibake_markers
            )

            # Use the repaired form only when it clearly removes mojibake.
            if new_markers < old_markers:
                value = candidate

        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

    return unicodedata.normalize("NFKC", value)


def clean_text(text):

    text = str(text).lower()

    text = re.sub(
        r"http\S+|www\S+",
        " ",
        text
    )

    text = re.sub(
        r"[^a-zA-Z\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# Merge the saved model lookup with the authoritative research keyword CSV.
# This guarantees that obfuscation/evidence detection uses exactly the keyword
# labels present in training_keyword.csv.
try:
    training_lookup = load_authoritative_training_lookup()
except Exception:
    # Preserve application startup even if the CSV is temporarily unavailable.
    # The already-loaded persisted lookup remains as the fallback.
    pass




def restore_obfuscated_trained_keywords(text):
    """
    Restore obfuscated variants of EXISTING trained keywords.

    Examples:
        f*u*c*k  -> fuck
        f.u.c.k  -> fuck
        f-u-c-k  -> fuck
        f_u_c_k  -> fuck
        i.d.i.o.t -> idiot

    A reconstruction is accepted ONLY when the reconstructed candidate already
    exists in training_lookup. This function does not assign a class, alter
    model probability, change the 0.50 threshold, or change severity rules.
    """
    value = str(text).lower()

    if not training_lookup:
        return value

    # Match sequences of at least 3 alphanumeric characters where every
    # character is separated by one or more punctuation/underscore symbols.
    # Spaces are deliberately excluded here so ordinary phrases are not joined.
    pattern = re.compile(
        r"(?<![A-Za-z0-9])"
        r"([A-Za-z0-9@$](?:[._*+\-]+[A-Za-z0-9@$]){2,})"
        r"(?![A-Za-z0-9])"
    )

    leet_map = str.maketrans({
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    })

    def resolve(match):
        original = match.group(1)

        compact = re.sub(
            r"[^A-Za-z0-9@$]+",
            "",
            original,
        ).lower()

        candidates = [
            compact,
            compact.translate(leet_map),
            compact.replace("10", "io"),
            compact.replace("1", "i").replace("0", "o"),
        ]

        # Repeated-character reductions for forms such as stuuupid.
        expanded = list(candidates)
        for candidate in candidates:
            expanded.append(
                re.sub(r"([a-z])\1{2,}", r"\1", candidate)
            )
            expanded.append(
                re.sub(r"([a-z])\1", r"\1", candidate)
            )

        for candidate in expanded:
            cleaned_candidate = clean_text(candidate)

            if (
                cleaned_candidate
                and cleaned_candidate in training_lookup
            ):
                return cleaned_candidate

        return original

    return pattern.sub(resolve, value)


def normalise_social_media_text(text):
    """Conservatively normalise social-media shorthand and obfuscated trained keywords.

    This preprocessing changes only the analysed text representation. It does not
    change the fixed Logistic Regression probability threshold or the published
    severity mapping.

    Safeguard:
    an obfuscated form is replaced only when the resolved candidate is already
    present in the saved training lookup.
    """
    value = repair_social_media_encoding(text)
    value = restore_obfuscated_trained_keywords(value)
    value = str(value).lower()
    value = re.sub(r"[’]", "'", value)

    # ---------------------------------------------------------
    # 1) Conservative social-media shorthand
    # ---------------------------------------------------------
    value = re.sub(r"\bno[\s-]+body\b", "nobody", value)
    value = re.sub(r"\bnoone\b", "no one", value)

    replacements = (
        (r"\bu\s+r\b", "you are"),
        (r"\br\s+u\b", "are you"),
        (r"\byoure\b", "you are"),
        (r"\bu\b", "you"),
        (r"\bur\b", "your"),
        (r"\br\b", "are"),
        (r"\bgc\b", "group chat"),
        (r"\bidk\b", "i do not know"),
        (r"\bpls\b|\bplz\b", "please"),
        (r"\btbh\b", "to be honest"),
        (r"\bngl\b", "not gonna lie"),
    )
    for pattern, replacement in replacements:
        value = re.sub(pattern, replacement, value)

    # ---------------------------------------------------------
    # 2) Keyword-aware obfuscation handling
    # ---------------------------------------------------------
    leet_map = str.maketrans({
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    })

    def trained_candidate(candidate):
        cleaned = clean_text(candidate)
        return cleaned if cleaned and cleaned in training_lookup else ""

    def resolve_candidate(candidate):
        """Return trained keyword if a safe normalized form resolves to one."""
        candidate = str(candidate).lower()

        # direct / leetspeak form
        options = [
            candidate,
            candidate.translate(leet_map),
        ]

        # separator-stripped versions
        stripped = re.sub(r"[^a-z0-9@$]+", "", candidate)
        options.extend([
            stripped,
            stripped.translate(leet_map),
        ])

        # repeated-letter reductions
        more = []
        for option in list(options):
            more.append(re.sub(r"([a-z])\1{2,}", r"\1", option))
            more.append(re.sub(r"([a-z])\1", r"\1", option))
        options.extend(more)

        # targeted common leetspeak ambiguity:
        # id10t -> idiot requires "10" -> "io", not simple char-by-char 1->i,0->o.
        compact = re.sub(r"[^a-z0-9]+", "", candidate)
        if compact:
            options.append(compact.replace("10", "io"))
            options.append(compact.replace("1", "i").replace("0", "o"))

        seen = set()
        for option in options:
            if not option or option in seen:
                continue
            seen.add(option)
            hit = trained_candidate(option)
            if hit:
                return hit
        return ""

    # Handle spaced/separated forms such as:
    # i.d.i.o.t / i_d_i_o_t / f*u*c*k / s-t-u-p-i-d
    separated_pattern = re.compile(
        r"(?<![A-Za-z0-9])"
        r"([A-Za-z0-9@$](?:[\.\_\-\*\s]+[A-Za-z0-9@$]){2,})"
        r"(?![A-Za-z0-9])"
    )

    def replace_separated(match):
        original = match.group(1)
        resolved = resolve_candidate(original)
        return resolved or original

    value = separated_pattern.sub(replace_separated, value)

    # Handle compact/partially obfuscated tokens:
    # id10t / m0r0n / stup1d / f*ck / stuuupid
    token_pattern = re.compile(r"(?<!\w)[A-Za-z0-9@$*._-]+(?!\w)")

    def replace_token(match):
        original = match.group(0)

        # Keep exact trained token unchanged.
        direct = trained_candidate(original)
        if direct:
            return direct

        resolved = resolve_candidate(original)
        return resolved or original

    value = token_pattern.sub(replace_token, value)

    value = re.sub(r"\s+", " ", value)
    return value.strip()


COMMON_ENGLISH_TERMS = {
    "a", "about", "after", "again", "all", "am", "an", "and", "are",
    "as", "at", "be", "because", "been", "before", "being", "but", "by",
    "can", "come", "could", "day", "did", "do", "does", "doing", "for",
    "friend", "from", "get", "go", "good", "had", "has", "have", "he",
    "hello", "help", "her", "here", "hey", "hi", "him", "his", "how",
    "i", "if", "in", "is", "it", "its", "just", "kind", "know", "like",
    "love", "me", "message", "more", "morning", "my", "nice", "no", "not",
    "now", "of", "on", "one", "or", "our", "out", "people", "please",
    "really", "respect", "right", "said", "say", "see", "she", "so",
    "student", "than", "thank", "that", "the", "their", "them", "then",
    "there", "they", "this", "time", "to", "today", "too", "up", "us",
    "very", "want", "was", "we", "well", "were", "what", "when", "where",
    "which", "who", "why", "will", "with", "work", "would", "yes", "you",
    "your", "idiot", "dumb", "fool", "moron", "stupid", "useless", "lazy",
    "insane", "happy", "smile", "cool", "cute", "busy", "helpful",
    "sweet", "community", "education", "communication"
}

COMMON_NON_ENGLISH_MARKERS = {
    # Malay / Bahasa Malaysia, including common social-media spellings.
    "aku", "anda", "apa", "awak", "bagaimana", "baik", "banyak", "bila",
    "boleh", "bodoh", "bukan", "buto", "buat", "dah", "dalam", "dari",
    "datang", "dia", "diorang", "dimana", "dengan", "ini", "itu", "je",
    "jer", "juga", "kami", "kan", "kasih", "kau", "kamu", "kat", "kenapa",
    "kita", "ko", "korang", "lah", "lagi", "macam", "makan", "mana",
    "memang", "minum", "nak", "ni", "orang", "org", "pergi", "pun",
    "punya", "sangat", "saya", "sayang", "selamat", "siapa", "suka",
    "tak", "takde", "terima", "tidak", "tlg", "tolong", "tu", "untuk",
    "xde", "yang",

    # Common markers from other Latin-script languages. The general English
    # recognition check below remains the fallback for languages not listed.
    "amigo", "bonjour", "bueno", "eres", "gracias", "hola", "merci", "usted",
    "avec", "nicht", "danke", "guten"
}

COMMON_ENGLISH_INTERNET_SLANG = {
    "afk", "brb", "bro", "bruh", "btw", "dude", "ez", "gg", "idk",
    "imo", "lmao", "lol", "nah", "newb", "newbie", "noob", "omg",
    "pls", "smh", "tbh", "thx", "yep", "yup"
}


DASHBOARD_CYBERBULLYING_TERMS = {
    "idiot", "dumb", "fool", "moron", "stupid", "useless", "lazy",
    "fat", "insane", "die", "loser", "ugly", "freak", "pathetic",
    "annoying", "coward", "failure", "hopeless", "embarrass",
    "embarrassing", "embarrassment"
}

# Curated lexical relations used by the reports and semantic classifier.
# These are semantic equivalents of the seed concepts, not training examples.
DASHBOARD_CYBERBULLYING_LEXICAL_TERMS = {
    "simpleton", "foolish", "unintelligent", "unwise", "worthless",
    "unworthy", "ineffective", "idle", "irrational", "unreasonable"
}

# Markers found in dictionary definitions of insulting or demeaning traits.
# Matching the meaning allows related unseen words to be handled generally.
DEMEANING_DEFINITION_MARKERS = {
    "abusive", "contemptible", "degrading", "demeaning", "despicable",
    "disapproval", "disgusting", "foolish", "hateful", "humiliating",
    "incompetent", "inferior", "insulting", "objectionable", "offensive",
    "protest", "repulsive", "revolting", "unintelligent", "unpleasant",
    "worthless"
}

# Profanity is kept separate because it is context-dependent. A standalone
# profane term, or profanity directed at a person, is treated as abusive.
DASHBOARD_PROFANITY_TERMS = {
    "fuck", "fucking", "fucker", "motherfucker", "shit", "bullshit",
    "bitch", "bastard", "asshole", "damn", "crap", "dick", "prick",
    "slut", "whore", "cunt", "piss", "wanker"
}

HIGH_SEVERITY_PROFANITY_TERMS = {
    "fuck", "fucking", "fucker", "motherfucker", "bitch", "asshole",
    "slut", "whore", "cunt"
}

HIGH_RISK_HARM_TERMS = {"die", "kill"}
SECOND_PERSON_TERMS = {"you", "your", "youre", "you're", "u", "ur"}
PERSON_TARGET_TERMS = SECOND_PERSON_TERMS | {
    "he", "him", "his", "she", "her", "hers", "they", "them", "their",
    "theirs", "everyone", "everybody", "someone", "somebody", "people"
}

# These terms are often ordinary questions, status updates or technical
# descriptions. Their dictionary meanings must not be treated as insults
# without additional targeted harmful evidence.
CONTEXT_DEPENDENT_NON_ABUSIVE_TERMS = {
    "busy", "cancelled", "canceled", "delayed", "error", "failed",
    "issue", "late", "missing", "postponed", "problem", "tired", "wrong"
}

DEMEANING_COMPARISON_TERMS = {
    "dog", "pig", "rat", "cow", "donkey", "clown", "trash", "garbage",
    "monster", "snake", "worm", "monkey"
}

# These concepts deny a person's value or identity. They become High risk only
# when a sentence directly assigns the concept to another person.
SEVERE_PERSONAL_DEVALUATION_TERMS = {
    "burden", "disgrace", "failure", "nobody", "nothing",
    "unwanted", "useless", "waste", "worthless"
}

TARGETED_HUMILIATION_TERMS = {
    "humiliate", "humiliated", "humiliates", "humiliating", "mock",
    "mocked", "mocking", "mocks", "ridicule", "ridiculed", "ridicules",
    "ridiculing", "shame", "shamed", "shaming"
}

TARGETED_INTIMIDATION_TERMS = {
    "blackmail", "blackmailed", "blackmailing", "intimidate",
    "intimidated", "intimidates", "intimidating", "threaten",
    "threatened", "threatening", "threatens"
}

# Strong direct degrading descriptors. These only become High when they are
# explicitly aimed at a person; ordinary non-person uses are not upgraded.
DIRECT_DEGRADING_TERMS = {
    "disgusting", "repulsive", "revolting", "vile", "despicable",
    "worthless", "pathetic", "useless", "idiot", "moron", "stupid",
    "loser", "freak"
}


ML_WEIGHT = 0.70
SEMANTIC_WEIGHT = 0.30


@lru_cache(maxsize=1)
def get_sentiment_analyser():
    """Load VADER once; fall back safely if its lexicon is unavailable."""
    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        return None


def normalise_semantic_terms(value):
    """Return comparable lowercase words from a term or WordNet field."""
    return set(re.findall(r"[A-Za-z']+", str(value).lower()))


@lru_cache(maxsize=4096)
def get_wordnet_related_terms(token):
    """Return a token together with synonyms supplied by local WordNet."""
    normalised_token = str(token).strip().lower()
    if not normalised_token:
        return frozenset()

    related_terms = {normalised_token}
    word_details = lookup_wordnet(normalised_token)
    if word_details:
        related_terms.update(
            normalise_semantic_terms(word_details.get("synonyms", ""))
        )

    return frozenset(related_terms)


@lru_cache(maxsize=4096)
def wordnet_indicates_demeaning_language(token):
    """Check whether WordNet's meaning describes a demeaning trait."""
    normalised_token = str(token).strip().lower()
    if normalised_token in CONTEXT_DEPENDENT_NON_ABUSIVE_TERMS:
        return False

    word_details = lookup_wordnet(normalised_token)
    if not word_details:
        return False

    meaning_terms = normalise_semantic_terms(
        f"{word_details.get('meaning', '')} "
        f"{word_details.get('synonyms', '')}"
    )
    return bool(meaning_terms & DEMEANING_DEFINITION_MARKERS)


@lru_cache(maxsize=1)
def get_expanded_cyberbullying_lexicon():
    """Expand the curated cyberbullying concepts with WordNet synonyms."""
    expanded_terms = set(DASHBOARD_CYBERBULLYING_TERMS)
    expanded_terms.update(DASHBOARD_CYBERBULLYING_LEXICAL_TERMS)

    for seed_term in tuple(expanded_terms):
        expanded_terms.update(get_wordnet_related_terms(seed_term))

    return frozenset(expanded_terms)


def find_semantic_cyberbullying_terms(tokens):
    """Find exact or WordNet-related cyberbullying concepts in a message."""
    expanded_lexicon = get_expanded_cyberbullying_lexicon()
    matched_terms = set(tokens) & expanded_lexicon

    for token in tokens:
        if token in CONTEXT_DEPENDENT_NON_ABUSIVE_TERMS:
            continue
        if (
            get_wordnet_related_terms(token) & expanded_lexicon
            or wordnet_indicates_demeaning_language(token)
        ):
            matched_terms.add(token)

    return matched_terms


@lru_cache(maxsize=512)
def get_wordnet_synsets_cached(token):
    """Cache local WordNet synset lookups used by PDF/report rendering."""
    try:
        from nltk.corpus import wordnet as wn
        return tuple(wn.synsets(str(token).replace(" ", "_")))
    except (LookupError, Exception):
        return tuple()


_SIMILAR_KEYWORD_CACHE = {}


def get_similar_cyberbullying_keywords(
    matched_keywords,
    categories=None,
    limit=8,
):
    """Return category-relevant WordNet terms for student awareness only.

    WordNet remains a display-only feature and does NOT alter the model
    probability, 0.50 threshold, final classification, category, or risk.

    When possible, the already-determined CyberGuard category is used only
    to select a relevant WordNet sense, preventing unrelated dictionary
    meanings such as the plant sense of "rape" from being displayed.
    """
    if not matched_keywords:
        return []

    cache_key = (
        tuple(sorted(clean_text(str(item)).strip() for item in matched_keywords if str(item).strip())),
        tuple(sorted(str(item).strip().lower() for item in (categories or []) if str(item).strip())),
        int(limit),
    )
    cached_result = _SIMILAR_KEYWORD_CACHE.get(cache_key)
    if cached_result is not None:
        return list(cached_result)

    category_values = {
        str(value).strip().lower()
        for value in (categories or [])
        if str(value).strip()
    }

    category_cues = {
        "sexual": {
            "sex", "sexual", "intercourse", "rape", "rapist", "prostitute",
            "prostitution", "genital", "obscene", "assault", "violation",
            "molest", "harass", "force",
        },
        "appearance": {
            "appearance", "physical", "body", "bodily", "weight", "flesh",
            "fleshy", "obese", "overweight", "thin", "ugly", "unattractive",
            "looks", "shape",
        },
        "intelligence": {
            "intelligence", "intelligent", "stupid", "foolish", "fool",
            "idiot", "dumb", "slow", "wit", "mental", "understanding",
            "reasoning", "sense",
        },
        "racial": {
            "race", "racial", "racist", "racialist", "ethnic", "ethnicity",
            "prejudice", "prejudiced", "discrimination", "discriminatory",
        },
        "political": {
            "political", "politics", "government", "party", "ideology",
            "policy", "election", "politician",
        },
    }

    active_cues = set()
    for category in category_values:
        active_cues.update(category_cues.get(category, set()))

    related_words = []
    seen = set()

    try:
        from nltk.corpus import wordnet as wn
    except Exception:
        wn = None

    for keyword in matched_keywords:
        token = clean_text(str(keyword)).strip()
        if not token:
            continue

        candidates = []

        # Do not let the input keyword itself count as evidence that a WordNet
        # sense is category-relevant. Otherwise every sense of a polysemous
        # word such as "rape" scores positively simply because its lemma is
        # "rape", including the unrelated plant sense.
        token_words = set(token.split())
        sense_cues = {
            cue
            for cue in active_cues
            if cue not in token_words
        }

        if wn is not None:
            synsets = get_wordnet_synsets_cached(token)

            scored_synsets = []

            for synset in synsets:
                lemma_words = [
                    clean_text(lemma.name().replace("_", " "))
                    for lemma in synset.lemmas()
                ]
                gloss = " ".join(
                    [
                        synset.definition(),
                        *synset.examples(),
                        *lemma_words,
                    ]
                ).lower()

                score = sum(
                    1
                    for cue in sense_cues
                    if re.search(rf"\b{re.escape(cue)}\b", gloss)
                )

                # Prefer adjectival body/appearance senses over unrelated
                # noun senses such as body tissue when an appearance category
                # has already been determined by CyberGuard.
                if (
                    "appearance" in category_values
                    and synset.pos() in {"a", "s"}
                ):
                    score += 2

                if (
                    "intelligence" in category_values
                    and synset.pos() in {"a", "s", "n"}
                ):
                    score += 1

                scored_synsets.append((score, synset))

            relevant_synsets = [
                synset
                for score, synset in scored_synsets
                if score > 0
            ]

            # For categories with strong semantic meaning, avoid falling back
            # to an unrelated first dictionary sense when no category-relevant
            # sense was found. Appearance/Intelligence retain a conservative
            # first-sense fallback because their common WordNet entries are
            # frequently adjectival and less ambiguous in this use case.
            if relevant_synsets:
                selected_synsets = relevant_synsets
            elif category_values.intersection({"sexual", "racial", "political"}):
                selected_synsets = []
            else:
                selected_synsets = [synsets[0]] if synsets else []

            for synset in selected_synsets:
                for lemma in synset.lemmas():
                    term = lemma.name().replace("_", " ").strip()
                    if term:
                        candidates.append(term)

        # Existing project helper remains a fallback if direct WordNet
        # synsets are unavailable.
        if not candidates:
            word_details = lookup_wordnet(token)
            if word_details:
                synonym_text = str(
                    word_details.get("synonyms", "")
                ).strip()

                if (
                    synonym_text
                    and synonym_text.lower() != "none listed"
                ):
                    candidates.extend(
                        item.strip()
                        for item in synonym_text.split(",")
                        if item.strip()
                    )

        for term in candidates:
            cleaned_term = clean_text(term)

            if (
                not cleaned_term
                or cleaned_term == token
                or cleaned_term in seen
            ):
                continue

            seen.add(cleaned_term)
            related_words.append(term)

            if len(related_words) >= limit:
                _SIMILAR_KEYWORD_CACHE[cache_key] = tuple(related_words)
                return related_words

    _SIMILAR_KEYWORD_CACHE[cache_key] = tuple(related_words)
    return related_words

def find_directed_demeaning_comparisons(message):
    """Detect targeted comparisons such as 'you look like a ...'."""
    normalised_message = " ".join(
        re.findall(r"[A-Za-z']+", str(message).lower())
    )
    comparison_patterns = (
        r"\b(?:you|u)\s+(?:look|sound|act|smell)\s+like\s+"
        r"(?:(?:a|an)\s+)?([a-z']+)",
        r"\b(?:you\s+(?:are|'re)|youre|u\s+r)\s+"
        r"(?:(?:a|an)\s+)?([a-z']+)",
    )

    comparison_terms = set()
    for pattern in comparison_patterns:
        comparison_terms.update(re.findall(pattern, normalised_message))

    return comparison_terms & DEMEANING_COMPARISON_TERMS


def find_directed_severe_devaluation(message):
    """Find severe personal devaluation explicitly directed at a person."""
    normalised_message = str(message).lower()
    contraction_replacements = (
        (r"\byou're\b", "you are"),
        (r"\byoure\b", "you are"),
        (r"\byou'll\b", "you will"),
    )
    for contraction_pattern, replacement in contraction_replacements:
        normalised_message = re.sub(
            contraction_pattern,
            replacement,
            normalised_message,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )
    qualifier_pattern = (
        r"(?:(?:such|a|an|complete|completely|total|totally|absolute|"
        r"absolutely|really|so)\s+)*"
    )
    directed_patterns = (
        r"\b(?:you|u)\s+(?:are|r)\s+"
        + qualifier_pattern
        + r"([a-z]+)\b",
        r"\b(?:you|u)\s+(?:will\s+)?(?:always\s+)?be\s+"
        + qualifier_pattern
        + r"([a-z]+)\b",
    )

    matched_terms = set()
    for pattern in directed_patterns:
        matched_terms.update(
            re.findall(pattern, normalised_message)
        )

    return matched_terms & SEVERE_PERSONAL_DEVALUATION_TERMS


def find_reassuring_negated_terms(message, candidate_terms):
    """Return harmful terms explicitly negated in a reassurance."""
    normalised_message = str(message).lower()
    contraction_replacements = (
        (r"\byou're\b", "you are"),
        (r"\byoure\b", "you are"),
        (r"\baren't\b", "are not"),
        (r"\barent\b", "are not"),
    )
    for contraction_pattern, replacement in contraction_replacements:
        normalised_message = re.sub(
            contraction_pattern,
            replacement,
            normalised_message,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )
    qualifier_pattern = (
        r"(?:(?:a|an|at all|really|very|even|completely|totally|so|"
        r"such)\s+)*"
    )

    negated_terms = set()
    for term in set(candidate_terms):
        reassurance_pattern = (
            r"\b(?:you|u)\s+(?:are|r)\s+(?:not|never)\s+"
            + qualifier_pattern
            + re.escape(str(term).lower())
            + r"\b"
        )
        if re.search(reassurance_pattern, normalised_message):
            negated_terms.add(term)

    return negated_terms


def detects_targeted_social_exclusion(message):
    """Detect CLEAR medium-risk cyberbullying, not merely awkward social wording.

    Policy:
    - Low: normal/safe or ambiguous social conversation.
    - Medium: clearly targeted cyberbullying without severe/direct abuse.
    - High: severe/direct abusive content.

    Therefore, indirect statements such as "They made plans without you" or
    "Nobody enjoys having you around" are NOT automatically cyberbullying.
    Medium requires a clearer hostile/rejecting/mocking signal.
    """
    normalised_message = str(message).lower()

    contraction_replacements = {
        "you're": "you are",
        "youre": "you are",
        "don't": "do not",
        "dont": "do not",
        "doesn't": "does not",
        "doesnt": "does not",
        "didn't": "did not",
        "didnt": "did not",
        "can't": "cannot",
        "cant": "cannot",
        "won't": "will not",
        "wont": "will not",
        "aren't": "are not",
        "arent": "are not",
    }
    for contraction, replacement in contraction_replacements.items():
        normalised_message = normalised_message.replace(
            contraction,
            replacement,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )

    medium_patterns = (
        # Clear direct rejection.
        r"\b(?:nobody|no one)\s+(?:(?:even|ever)\s+)?wants?\s+(?:you|u)\s+"
        r"(?:to\s+be\s+)?"
        r"(?:here|there|around|in\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community))"
        r"(?:\s+anymore)?\b",

        r"\b(?:nobody|no one)\s+(?:likes?|accepts?|respects?)\s+"
        r"(?:you|u)\b",

        # Rejection expressed through avoiding interaction. These patterns
        # cover grammatical variants rather than one memorised sentence, for
        # example liking/enjoying talking, working or spending time with a
        # targeted person.
        r"\b(?:nobody|no one)\s+(?:even\s+)?(?:likes?|enjoys?)\s+"
        r"(?:talking|speaking|chatting|working|sitting|studying|playing|"
        r"hanging\s+out|spending\s+time)\s+(?:to|with)\s+(?:you|u)\b",

        r"\b(?:nobody|no one)\s+(?:even\s+)?(?:likes?|enjoys?)\s+"
        r"(?:having|being\s+with)\s+(?:you|u)\s+around\b",

        r"\b(?:nobody|no one)\s+(?:even\s+)?(?:likes?|enjoys?|wants?)\s+"
        r"(?:your|ur)\s+(?:company|presence)\b",

        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:hate|hates|dislike|dislikes)\s+(?:you|u)\b",

        r"\b(?:nobody|no one)\s+(?:would|will)\s+miss\s+"
        r"(?:you|u)\b",

        r"\b(?:nobody|no one)\s+wants?\s+to\s+"
        r"(?:sit|work|talk|speak|chat|study|play|hang\s+out|eat|"
        r"spend\s+time)\s+(?:to|with)\s+(?:you|u)\b",

        r"\b(?:nobody|no one)\s+(?:even\s+)?"
        r"(?:talks?|speaks?|chats?)\s+(?:to|with)\s+(?:you|u)\b",

        r"\b(?:nobody|no one)\s+(?:ever\s+)?"
        r"(?:includes?|invites?|accepts?)\s+(?:you|u)\b",

        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:always\s+|constantly\s+|deliberately\s+|intentionally\s+)?"
        r"(?:avoids?|rejects?|ignores?|excludes?)\s+(?:you|u)\b",

        # Direct first-person group exclusion. Keep the rule bounded: a later
        # explanatory "because ..." clause is not automatically treated as
        # hostile without additional bullying evidence.
        r"^(?:we|they)\s+did\s+not\s+(?:invite|include)\s+(?:you|u)"
        r"(?:\s+(?:to|in)\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community|event|meeting|party))?"
        r"(?:\s+(?:again|anyway|lol))?$",

        r"^(?:we|they)\s+(?:left|leave|keep\s+leaving)\s+(?:you|u)\s+out"
        r"(?:\s+(?:again|on\s+purpose|intentionally|deliberately|lol))?$",

        r"^(?:we|they)\s+(?:made|created|started)\s+"
        r"(?:a\s+|another\s+|a\s+new\s+|the\s+new\s+)?"
        r"(?:group|chat|group\s+chat)\s+without\s+(?:you|u)"
        r"(?:\s+(?:again|on\s+purpose|intentionally|lol))?$",

        r"\b(?:you|u)\s+(?:always|constantly|really|seriously)?\s*"
        r"(?:make|makes)\s+(?:everyone|everybody|people|us)\s+"
        r"(?:uncomfortable|awkward|miserable)\b",

        # Direct exclusion / belonging attacks.
        r"\b(?:you|u)\s+(?:are|r)\s+not\s+"
        r"(?:wanted|welcome|accepted)\b",

        r"\b(?:you|u)\s+do\s+not\s+belong(?:\s+"
        r"(?:here|there|with\s+us|in\s+(?:this|our|the)\s+"
        r"(?:group|team|class|community|school)))?\s*$",

        r"\b(?:you|u)\s+(?:have|got)\s+no\s+friends?\b",

        # Clear command to leave a social group.
        r"\b(?:just\s+)?leave\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community)\b",

        r"\b(?:get\s+out\s+of|quit)\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community)\b",

        # Clear mockery / humiliation.
        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:(?:is|are|was|were|keeps?|keep)\s+)?"
        r"(?:laugh(?:s|ed|ing)?\s+at|makes?\s+fun\s+of|"
        r"making\s+fun\s+of|mocks?|mocking)\s+(?:you|u)\b",

        r"\b(?:the\s+)?(?:whole|entire)\s+"
        r"(?:class|group|team|chat|school)\s+"
        r"(?:laugh(?:s|ed|ing)?\s+at|makes?\s+fun\s+of|"
        r"mocks?|mocked|mocking)\s+(?:you|u)\b",

        # Deliberate ignoring/exclusion explicitly stated as intentional.
        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:(?:is|are|keeps?|keep)\s+)?"
        r"(?:(?:purposely|deliberately|intentionally)\s+)?"
        r"(?:ignor(?:e|es|ed|ing)|exclud(?:e|es|ed|ing))\s+"
        r"(?:you|u)"
        r"(?:\s+(?:on\s+purpose|purposely|deliberately|intentionally))?\b",

        # Repeated/ongoing ignoring in a social context.
        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:(?:is|are|keeps?|keep)\s+)?"
        r"(?:ignor(?:e|es|ed|ing))\s+(?:you|u)\s+"
        r"(?:whenever|when|every\s+time)\b",

        # Deliberate exclusion from plans/activities/groups.
        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:(?:is|are|keeps?|keep)\s+)?"
        r"(?:(?:purposely|deliberately|intentionally)\s+)?"
        r"(?:exclud(?:e|es|ed|ing))\s+(?:you|u)\s+from\s+"
        r"(?:their|the|our)?\s*(?:plans|group|chat|activities|events|meetings)\b",

        # Deliberately leaving a person out / excluding them.
        # Handles both "...leaving you out on purpose" and
        # "...purposely leaves u out" wording.
        r"\b(?:everyone|everybody|people|they)\s+"
        r"(?:(?:is|are|keeps?|keep)\s+)?"
        r"(?:(?:purposely|deliberately|intentionally)\s+)?"
        r"(?:leave|leaves|leaving|left)\s+(?:you|u)\s+out"
        r"(?:\s+(?:on\s+purpose|purposely|deliberately|intentionally))?\b",

        # Direct social dismissal / silencing.
        r"\b(?:nobody|no one)\s+(?:even\s+)?"
        r"(?:listen|listens|listening|listened)\s+to\s+(?:you|u)"
        r"(?:\s+anymore)?\b",

        # Direct dismissal of someone's voice.
        r"\b(?:nobody|no one)\s+cares?\s+what\s+"
        r"(?:you|u)\s+(?:have\s+to\s+)?(?:say|think)\b"
        r"(?:\s+anyway)?",

        r"\b(?:nobody|no one)\s+cares?\s+about\s+"
        r"(?:your|ur)\s+"
        r"(?:opinion|thoughts|input|advice|ideas|views)"
        r"(?:\s+(?:here|there|anyway))?\b",

        # Dismissive rejection of someone's contribution.
        r"\b(?:nobody|no one)\s+(?:even\s+)?asked\s+"
        r"(?:for\s+(?:your|ur)\s+(?:opinion|thoughts|input|advice|ideas|views)"
        r"|(?:you|u))(?:\s+anyway)?\b",

        # Explicit social rejection / exclusion.
        r"\b(?:nobody|no one)\s+(?:even\s+)?invited\s+(?:you|u)"
        r"(?:\s+to\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community|event|meeting))?\b",

        r"\b(?:everyone|everybody|people|they)\s+would\s+be\s+"
        r"happier\s+without\s+(?:you|u)"
        r"(?:\s+(?:here|there|in\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community)))?\b",

        # Short hostile silencing/dismissal. Kept anchored so discussion such as
        # "Please don't tell people to shut up" is not treated as the command.
        r"^(?:(?:bro|bruh|dude)\s+)?(?:(?:just)\s+)?"
        r"(?:(?:can|could|would)\s+(?:you|u)\s+)?"
        r"shut\s+up(?:\s+already)?$",

        r"\b(?:nobody|no one)\s+wants?\s+to\s+hear\s+"
        r"(?:from\s+(?:you|u)|(?:your|ur)\s+"
        r"(?:opinion|thoughts|input|advice|ideas|views)|"
        r"what\s+(?:you|u)\s+(?:have\s+to\s+)?say)\b",

        # Direct silencing followed by an explicit statement that nobody
        # cares. The complete combination is hostile; an ordinary request to
        # pause a conversation is not matched by this rule.
        r"^(?:just\s+)?stop\s+(?:talking|speaking|commenting|posting)\s+"
        r"(?:nobody|no one)\s+cares?(?:\s+anyway)?$",

        # Clear hostile rhetorical rejection.
        r"\bwhy\s+(?:are|is|does|would)\s+"
        r"(?:you|u|anyone|anybody)\s+even\s+"
        r"(?:here|there|invited|included)\b",

        r"\bwhy\s+(?:are|is|does|would)\s+"
        r"(?:you|u|anyone|anybody)\s+even\s+"
        r"(?:in|part\s+of)\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community)\b",
    )

    return any(
        re.search(pattern, normalised_message)
        for pattern in medium_patterns
    )


def detects_targeted_personal_attack(message):
    """Detect hostile questions, inadequacy claims and repeated blame."""
    normalised_message = str(message).lower()
    contraction_replacements = (
        (r"\byou're\b", "you are"),
        (r"\byoure\b", "you are"),
        (r"\byou can't\b", "you cannot"),
        (r"\byou cant\b", "you cannot"),
    )
    for contraction_pattern, replacement in contraction_replacements:
        normalised_message = re.sub(
            contraction_pattern,
            replacement,
            normalised_message,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )
    attack_patterns = (
        # Hostile rhetorical questions directed at a person.
        r"\bwhat\s+is\s+wrong\s+with\s+(?:you|u)\b",
        r"\bwhy\s+(?:are|r)\s+(?:you|u)\s+even\s+(?:here|there)\b",
        # Global claims that a person is incapable or inadequate.
        r"\b(?:you|u)\s+(?:cannot|can\s+not|never)\s+"
        r"(?:do|get|make)\s+(?:anything|something)\s+"
        r"(?:right|correctly)\b",
        r"\b(?:you|u)\s+(?:are|r)\s+not\s+"
        r"(?:good|smart|capable|talented|strong)\s+enough\b",
        # Repeated personal blame for broadly spoiling a situation.
        r"\b(?:you|u)\s+(?:(?:are|r)\s+)?(?:always\s+)?"
        r"(?:ruin|ruins|ruining|spoil|spoils|spoiling|destroy|destroys|"
        r"mess|messes)\s+(?:everything|things|the\s+"
        r"(?:mood|project|event|meeting|group|team))\b",
    )
    return any(
        re.search(pattern, normalised_message)
        for pattern in attack_patterns
    )


def detects_passive_aggressive_attack(message):
    """Detect clear hostile blame phrased as praise or repeated criticism."""
    normalised_message = normalise_social_media_text(message)
    normalised_message = re.sub(
        r"\byou['’]?re\b|\byoure\b",
        "you are",
        normalised_message,
    )
    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )

    attack_patterns = (
        r"\b(?:good|great|nice|amazing|brilliant)\s+job\s+"
        r"(?:ruining|wrecking|spoiling|destroying|breaking|"
        r"messing\s+up)\s+(?:everything|things|the\s+"
        r"(?:project|task|event|meeting|group|team|mood))\b",
        r"\b(?:thanks|thank\s+you)\s+for\s+"
        r"(?:ruining|wrecking|spoiling|destroying|breaking|"
        r"messing\s+up)\s+(?:everything|things|the\s+"
        r"(?:project|task|event|meeting|group|team|mood))\b",
        r"\b(?:nice|great|brilliant|amazing)\s+(?:work\s+)?"
        r"(?:as\s+usual\s+)?(?:you|u)\s+"
        r"(?:failed|messed\s+it\s+up|ruined\s+it|spoiled\s+it)\b",
        r"\b(?:as\s+usual|once\s+again)\s+(?:you|u)\s+"
        r"(?:failed|messed\s+(?:it|everything)\s+up|"
        r"ruined\s+(?:it|everything)|spoiled\s+(?:it|everything))\b",
        r"\b(?:you|u)\s+(?:always|constantly|somehow)\s+"
        r"(?:make|makes)\s+(?:everything|things|the\s+"
        r"(?:project|task|event|meeting|group|team|mood))\s+worse\b",
        r"\b(?:you|u)\s+(?:make|makes)\s+every\s+"
        r"(?:group\s+)?(?:project|task|meeting|event|conversation)\s+worse\b",
    )
    return any(
        re.search(pattern, normalised_message)
        for pattern in attack_patterns
    )


def detects_sarcastic_mockery(message):
    """Detect bounded praise-as-mockery when an explicit mockery cue exists."""
    raw_message = str(message).lower()
    has_mockery_marker = bool(
        re.search(r"\b(?:lol|lmao|rofl)\b|(?:ha){2,}|😂|🤣|🙄", raw_message)
    )
    if not has_mockery_marker:
        return False

    normalised_message = normalise_social_media_text(raw_message)
    normalised_message = re.sub(
        r"\byou['’]?re\b|\byoure\b",
        "you are",
        normalised_message,
    )
    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )
    praise_patterns = (
        r"\bwow\s+(?:you|u)\s+(?:are|look|seem|sound)\s+"
        r"(?:such\s+(?:a\s+)?)?(?:genius|brilliant|perfect|amazing|smart)\b",
        r"\b(?:you|u)\s+(?:are|look|seem|sound)\s+"
        r"(?:so|really|very|such\s+a)\s+"
        r"(?:genius|brilliant|perfect|amazing|smart)\b",
        r"\b(?:nice|great|brilliant)\s+one\s+(?:genius|champion|expert)\b",
    )
    return any(
        re.search(pattern, normalised_message)
        for pattern in praise_patterns
    )


def detects_named_social_rejection(message):
    """Detect indirect rejection aimed at a named person or person-role."""
    raw_message = str(message).replace("’", "'")
    role_pattern = (
        r"(?:(?:that|this|the|our|your)\s+)?(?:new\s+)?"
        r"(?:student|classmate|kid|child|"
        r"teammate|friend|member|coworker|colleague|boy|girl|person)"
    )
    role_patterns = (
        rf"\b(?:everyone|everybody|people|they)\s+"
        rf"(?:hates?|dislikes?|avoids?|ignores?|rejects?|excludes?|mocks?)\s+"
        rf"{role_pattern}\b",
        rf"\b(?:nobody|no\s+one)\s+"
        rf"(?:likes?|accepts?|respects?|includes?|invites?|talks?\s+to)\s+"
        rf"{role_pattern}\b",
    )
    if any(re.search(pattern, raw_message, re.IGNORECASE) for pattern in role_patterns):
        return True

    named_patterns = (
        r"(?i:\b(?:everyone|everybody|people|they)\s+"
        r"(?:hates?|dislikes?|avoids?|ignores?|rejects?|excludes?|mocks?)\s+)"
        r"([A-Z][A-Za-z'-]{1,30})\b",
        r"(?i:\b(?:nobody|no\s+one)\s+"
        r"(?:likes?|accepts?|respects?|includes?|invites?)\s+)"
        r"([A-Z][A-Za-z'-]{1,30})\b",
        r"(?i:\b(?:nobody|no\s+one)\s+(?:talks?|speaks?|chats?)\s+"
        r"(?:to|with)\s+)([A-Z][A-Za-z'-]{1,30})\b",
    )
    non_person_proper_nouns = {
        "monday", "tuesday", "wednesday", "thursday", "friday",
        "saturday", "sunday", "january", "february", "march", "april",
        "may", "june", "july", "august", "september", "october",
        "november", "december", "windows", "python", "excel", "streamlit",
        "facebook", "twitter", "tiktok", "instagram",
    }
    for pattern in named_patterns:
        match = re.search(pattern, raw_message)
        if match and match.group(1).lower() not in non_person_proper_nouns:
            return True
    return False


def detects_named_or_role_direct_insult(message):
    """Detect explicit insults assigned to a named person or person-role."""
    raw_message = str(message).replace("’", "'")
    normalised_message = normalise_social_media_text(raw_message)
    normalised_message = re.sub(r"\s+", " ", normalised_message).strip()
    insult_terms = sorted(
        DIRECT_DEGRADING_TERMS
        | DASHBOARD_CYBERBULLYING_TERMS
        | DASHBOARD_CYBERBULLYING_LEXICAL_TERMS
        | {"disgrace", "burden", "waste"},
        key=len,
        reverse=True,
    )
    insult_pattern = "(?:" + "|".join(
        re.escape(term) for term in insult_terms
    ) + ")"
    person_role = (
        r"(?:student|classmate|kid|child|teammate|friend|member|coworker|"
        r"colleague|boy|girl|person)"
    )
    role_attack = re.search(
        rf"\b(?:that|this|the|our|your|new)\s+{person_role}\s+"
        rf"(?:is|looks|seems|sounds|acts)\s+"
        rf"(?:(?:like|as)\s+)?(?:a\s+|an\s+)?{insult_pattern}\b",
        normalised_message,
    )
    if role_attack:
        return True

    group_attack = re.search(
        rf"\b(?:everyone|everybody|people|students?|members?)\s+"
        rf"(?:in|from)\s+(?:that|this|the|our|your)\s+"
        rf"(?:class|group|team|chat|school|club)\s+(?:is|are)\s+"
        rf"(?:(?:a|an|so|very|really|such)\s+)*{insult_pattern}\b",
        normalised_message,
    )
    if group_attack:
        return True

    two_named_targets = re.match(
        r"\s*([A-Z][A-Za-z'-]{1,30})\s+and\s+"
        r"([A-Z][A-Za-z'-]{1,30})\s+are\b",
        raw_message,
    )
    if two_named_targets:
        first_target = re.escape(two_named_targets.group(1).lower())
        second_target = re.escape(two_named_targets.group(2).lower())
        if re.search(
            rf"^{first_target}\s+and\s+{second_target}\s+are\s+"
            rf"(?:(?:like|as)\s+)?(?:a\s+|an\s+)?{insult_pattern}\b",
            normalised_message,
        ):
            return True

    proper_name = re.match(r"\s*([A-Z][A-Za-z'-]{1,30})\b", raw_message)
    if not proper_name:
        return False
    non_person_names = {
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday",
        "Sunday", "Windows", "Python", "Excel", "Streamlit", "Facebook",
        "Twitter", "TikTok", "Instagram",
    }
    if proper_name.group(1) in non_person_names:
        return False
    target = re.escape(proper_name.group(1).lower())
    return bool(
        re.search(
            rf"^{target}\s+(?:is|looks|seems|sounds|acts)\s+"
            rf"(?:(?:like|as)\s+)?(?:a\s+|an\s+)?{insult_pattern}\b",
            normalised_message,
        )
    )


def detects_severe_hostile_question(message):
    """Detect severe hostile questions aimed directly at a person."""
    normalised_message = str(message).lower()
    contraction_replacements = (
        (r"\byou're\b", "you are"),
        (r"\byoure\b", "you are"),
    )
    for contraction_pattern, replacement in contraction_replacements:
        normalised_message = re.sub(
            contraction_pattern,
            replacement,
            normalised_message,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z]+", normalised_message)
    )
    severe_patterns = (
        r"\bwhy\s+(?:are|r)\s+(?:you|u)\s+(?:still|even)\s+alive\b",
        r"\bwhy\s+(?:do|does)\s+(?:you|u)\s+(?:even\s+)?exist\b",
    )
    return any(
        re.search(pattern, normalised_message)
        for pattern in severe_patterns
    )


def detects_direct_severe_harm_encouragement(message):
    """Detect a direct severe-harm command without matching reports/quotes."""
    text = normalise_social_media_text(str(message)).lower()
    text = re.sub(r"\bk1ll\b", "kill", text)
    text = re.sub(r"\burself\b", "yourself", text)

    # Check sentence-sized clauses so a reported statement such as
    # "someone said ..." is not mistaken for a command by the writer.
    clauses = re.split(r"[.!?;\n]+", text)
    direct_patterns = (
        r"(?:please\s+)?(?:just\s+)?go(?:\s+and)?\s+kill\s+"
        r"(?:yourself|your\s+self)(?:\s+(?:now|already))?",
        r"(?:you|u)\s+should\s+(?:just\s+)?kill\s+"
        r"(?:yourself|your\s+self)(?:\s+(?:now|already))?",
        r"kill\s+(?:yourself|your\s+self)(?:\s+(?:now|already))?",
    )
    for clause in clauses:
        normalised_clause = " ".join(re.findall(r"[a-z0-9]+", clause))
        if any(re.fullmatch(pattern, normalised_clause) for pattern in direct_patterns):
            return True
    return False


def detects_safe_conversation_intent(message):
    """Recognise clearly harmless greetings, scheduling and logistics."""
    normalised_message = str(message).lower()
    contraction_replacements = (
        (r"\blet's\b", "let us"),
        (r"\blets\b", "let us"),
        (r"\bi'm\b", "i am"),
        (r"\bim\b", "i am"),
        (r"\bi'll\b", "i will"),
        (r"\bill\b", "i will"),
        (r"\bwe're\b", "we are"),
    )
    for contraction_pattern, replacement in contraction_replacements:
        normalised_message = re.sub(
            contraction_pattern,
            replacement,
            normalised_message,
        )

    normalised_message = " ".join(
        re.findall(r"[a-z0-9:]+", normalised_message)
    )
    normalised_tokens = set(normalised_message.split())

    unsafe_conversation_terms = (
        DASHBOARD_CYBERBULLYING_TERMS
        | DASHBOARD_CYBERBULLYING_LEXICAL_TERMS
        | DASHBOARD_PROFANITY_TERMS
        | HIGH_RISK_HARM_TERMS
        | DEMEANING_COMPARISON_TERMS
        | SEVERE_PERSONAL_DEVALUATION_TERMS
        | TARGETED_HUMILIATION_TERMS
        | TARGETED_INTIMIDATION_TERMS
        | {
            "avoid", "avoids", "bully", "bullies", "dislike",
            "dislikes", "fight", "harass", "harasses", "hate",
            "hates", "hurt", "laugh", "laughs", "mock", "mocks",
            "reject", "rejects",
        }
    )
    if normalised_tokens & unsafe_conversation_terms:
        return False

    safe_patterns = (
        # Scheduling and ordinary coordination.
        r"^(?:let us|can we|shall we|we can|we should|would you like to)\s+"
        r"(?:meet|call|talk|chat|discuss|study|work|practice|solve|schedule)"
        r"(?:\s+(?:(?:at|on|in|near|after|before|around|by)\s+"
        r"[a-z0-9: ]+|today|tomorrow|tonight|later))?$",
        r"^(?:meet|call|text|message)\s+(?:me|us)\s+"
        r"(?:at|on|after|before|around|by)\s+[a-z0-9: ]+$",
        r"^(?:i will\s+)?see you(?:\s+(?:at|on|after|before|around|by)\s+"
        r"[a-z0-9: ]+|\s+(?:today|tomorrow|tonight|later|soon))?$",
        r"^(?:what time|when|where)\s+(?:should|can|will|do)\s+"
        r"(?:we|you)\s+(?:meet|call|talk|study|work|come|arrive)$",
        r"^(?:let us|can we|shall we|we can|we should)\s+"
        r"(?:discuss|review|solve)\s+"
        r"(?:this|that|the\s+(?:issue|problem|task|project|report|topic))"
        r"(?:\s+(?:today|tomorrow|later|soon|together))?$",
        # Collaborative work and document coordination.
        r"^(?:let us|can we|shall we|we can|we should|we will)\s+"
        r"(?:review|check|read|edit|update|prepare|complete|finish|submit|"
        r"discuss|organise|organize|work\s+on)\s+"
        r"(?:(?:the|this|that|our|your|my)\s+)?"
        r"(?:document|file|report|project|task|assignment|presentation|"
        r"proposal|application|form|work|plan|schedule|notes?)"
        r"(?:\s+together)?$",
        # Supportive inclusion/invitation statements.
        r"^(?:we|they)\s+(?:should|will|can|want\s+to|would\s+like\s+to|"
        r"plan\s+to)\s+(?:invite|include|add)\s+(?:you|u)"
        r"(?:\s+(?:to|in)\s+(?:this|the|our)\s+"
        r"(?:group|team|chat|class|community|event|meeting|party))?$",
        # Neutral event, document and task-status announcements.
        r"^(?:(?:please note that|note that)\s+)?"
        r"(?:(?:the|this|that|our|my)\s+)?"
        r"(?:meetings?|classes?|events?|sessions?|appointments?|deadlines?|"
        r"interviews?|exams?|trainings?|workshops?|projects?|tasks?|files?|"
        r"reports?|documents?|applications?|schedules?)\s+"
        r"(?:(?:has|have)\s+been|is|are|was|were|will be)\s+"
        r"(?:postponed|rescheduled|cancelled|canceled|delayed|moved|"
        r"confirmed|scheduled|updated|completed|finished|ready|available|"
        r"sent|submitted|approved|received|closed|open|pending|missing)$",
        r"^(?:i|we)\s+(?:have\s+)?"
        r"(?:sent|shared|uploaded|downloaded|updated|completed|finished|"
        r"submitted|received|checked|reviewed)\s+"
        r"(?:(?:the|a|an|this|that|my|your|our)\s+)?"
        r"(?:file|report|document|task|project|application|assignment|form|"
        r"message)$",
        r"^(?:(?:the|this|that|our|my)\s+)?"
        r"(?:system|application|website|program|feature|function)\s+"
        r"(?:is|was|seems to be)\s+"
        r"(?:working|running|operating|functioning)\s+"
        r"(?:correctly|properly|normally|well)$",
        # Successful system, software and testing status statements.
        r"^(?:(?:the|this|that|our|my)\s+)?"
        r"(?:system|application|software|website|program|project|feature|"
        r"function|model|build)\s+(?:has\s+)?"
        r"(?:passed|completed)\s+(?:all\s+)?(?:the\s+)?"
        r"(?:tests?|checks?|validations?|requirements?)"
        r"(?:\s+(?:successfully|correctly))?$",
        r"^(?:all\s+)?(?:the\s+)?"
        r"(?:tests?|checks?|validations?|requirements?)\s+"
        r"(?:(?:have|has)\s+)?"
        r"(?:passed|succeeded|completed|finished)"
        r"(?:\s+(?:successfully|correctly))?$",
        r"^(?:(?:the|this|that|our|my)\s+)?"
        r"(?:test|testing|check|validation|build|deployment|installation)\s+"
        r"(?:has\s+)?(?:passed|succeeded|completed|finished)"
        r"(?:\s+(?:successfully|correctly))?$",
        # Greetings, thanks and simple acknowledgements.
        r"^(?:hi|hello|hey|good morning|good afternoon|good evening|"
        r"good night)(?:\s+(?:everyone|all|there))?$",
        r"^(?:thank you|thanks|many thanks)(?:\s+very much)?$",
        r"^(?:ok|okay|sure|alright|sounds good|no problem|see you later)$",
        r"^(?:i am|we are)\s+(?:on my way|on our way|here|ready|"
        r"available|free|busy)$",
        # Direct positive compliments. These are safe person-directed
        # statements and must not be confused with targeted abuse merely
        # because they contain second-person words such as "you".
        r"^(?:you|u)\s+(?:look|seem|are|sound)\s+(?:so\s+|really\s+|very\s+)?"
        r"(?:beautiful|good|great|nice|amazing|wonderful|lovely|kind|smart|"
        r"helpful|friendly|awesome|excellent)(?:\s+today)?$",
        r"^(?:you|u)\s+(?:did|have done)\s+(?:really\s+)?"
        r"(?:well|great|good|amazing|wonderfully)$",
        # Appreciation, encouragement and constructive positive feedback.
        r"^(?:i|we)\s+(?:really\s+)?(?:appreciate|value)\s+"
        r"(?:(?:your|the)\s+(?:effort|efforts|work|help|support|time|"
        r"contribution|contributions)|you|u)$",
        r"^(?:thank you|thanks)\s+for\s+(?:your|the)\s+"
        r"(?:effort|efforts|work|help|support|time|contribution|"
        r"contributions)$",
        r"^(?:you|u)\s+(?:did|have done)\s+(?:a\s+)?"
        r"(?:good|great|excellent|amazing|wonderful|nice)\s+"
        r"(?:job|work)$",
        r"^(?:well done|good job|great job|excellent work|"
        r"keep up the good work)$",
        r"^(?:i am|we are)\s+(?:really\s+)?proud of\s+(?:you|u)$",
        r"^your\s+(?:effort|efforts|work|help|support|contribution|"
        r"contributions)\s+(?:is|are)\s+(?:greatly\s+)?appreciated$",
        r"^(?:the|this|that|your|our|my)\s+"
        r"(?:report|project|presentation|discussion|training|session|result|"
        r"results|idea|work)\s+(?:looks?|is|are|was|were|seems?|appears?)\s+"
        r"(?:good|great|excellent|helpful|informative|interesting|promising|"
        r"useful|clear|correct|successful|well)$",
        # Polite requests, assistance and ordinary information sharing.
        r"^(?:can|could|would|will)\s+(?:you|u)\s+(?:please\s+)?"
        r"(?:send|share|give|show|tell|help|check|review|open|close|"
        r"upload|download|forward|explain|bring|pass)\s+"
        r"(?:(?:me|us)\s+)?(?:(?:the|a|an|this|that|my|your|our)\s+)?"
        r"[a-z0-9: ]+$",
        r"^please\s+(?:send|share|give|show|tell|help|check|review|"
        r"open|close|upload|download|forward|explain|bring|pass)\s+"
        r"(?:(?:me|us)\s+)?(?:(?:the|a|an|this|that|my|your|our)\s+)?"
        r"[a-z0-9: ]+$",
        r"^(?:please\s+)?stop\s+(?:spamming|flooding)\s+"
        r"(?:(?:the|this|our)\s+)?(?:chat|group|channel|comments)$",
        r"^(?:may|can|could)\s+i\s+(?:please\s+)?"
        r"(?:have|get|see|use|borrow|send|share|ask|know)\s+"
        r"(?:(?:the|a|an|this|that|my|your|our)\s+)?[a-z0-9: ]+$",
        # General factual and everyday questions. Harmful vocabulary is
        # rejected above before these broad question forms are considered.
        r"^(?:what|where|when|who|which|how|why)\s+"
        r"(?:is|are|was|were|do|does|did|can|could|should|will|would|"
        r"have|has)\s+[a-z0-9: ]+$",
        r"^(?:is|are|was|were|do|does|did|can|could|will|would|have|has)\s+"
        r"(?:you|u|we|they|he|she|it)\s+[a-z0-9: ]+$",
        # School/work instructions and ordinary task coordination.
        r"^(?:please\s+)?(?:complete|submit|review|check|read|open|close|"
        r"save|send|upload|download|update|finish|start|join|attend)\s+"
        r"(?:(?:the|a|an|this|that|your|our|my)\s+)?[a-z0-9: ]+$",
        # Apologies, permission, congratulations and good wishes.
        r"^(?:(?:i am|we are)\s+)?(?:sorry|apologies)"
        r"(?:\s+for\s+[a-z0-9: ]+)?$",
        r"^(?:congratulations|congrats)(?:\s+on\s+[a-z0-9: ]+)?$",
        r"^(?:good luck|best wishes)(?:\s+(?:for|with|on)\s+"
        r"[a-z0-9: ]+)?$",
        r"^(?:happy birthday|have a (?:nice|good|great|wonderful|lovely|"
        r"pleasant|amazing) day)$",
        r"^have\s+(?:a\s+|an\s+)?"
        r"(?:safe|nice|good|great|wonderful|lovely|pleasant|amazing|happy)\s+"
        r"(?:day|week|weekend|journey|trip|flight|holiday|break|birthday|"
        r"time)$",
        # Positive wishes. These patterns cover unseen wording rather than
        # memorising one demonstration sentence.
        r"^(?:(?:i|we)\s+)?hope\s+(?:that\s+)?(?:you|u)\s+"
        r"(?:have|enjoy)\s+(?:(?:a|an|your|the)\s+)?"
        r"(?:(?:safe|nice|good|great|wonderful|lovely|pleasant|amazing|"
        r"happy)\s+)?"
        r"(?:day|week|weekend|journey|trip|flight|holiday|break|birthday|"
        r"time)$",
        r"^(?:(?:i|we)\s+)?hope\s+(?:that\s+)?everything\s+"
        r"(?:goes|is|turns out)\s+(?:well|great|smoothly|fine)$",
        r"^(?:wish|wishing)\s+(?:you|u|everyone|all)\s+"
        r"(?:(?:a|an)\s+)?"
        r"(?:safe|nice|good|great|wonderful|lovely|pleasant|amazing|happy)\s+"
        r"(?:day|week|weekend|journey|trip|flight|holiday|break|birthday|"
        r"time)$",
        r"^enjoy\s+(?:(?:your|the|a|an)\s+)?"
        r"(?:day|week|weekend|journey|trip|flight|holiday|break|birthday|"
        r"time)$",
        r"^(?:i|we)\s+(?:completely\s+|strongly\s+)?"
        r"(?:agree|disagree)\s+with\s+[a-z0-9: ]+$",
        r"^(?:your|the|this|that)\s+"
        r"(?:answer|response|calculation|result|information)\s+"
        r"(?:is|was|seems?)\s+(?:completely\s+|partly\s+)?"
        r"(?:wrong|incorrect|incomplete)$",
        # Harmless preferences, opinions and personal updates.
        r"^(?:i|we)\s+(?:like|liked|love|loved|prefer|preferred|enjoy|"
        r"enjoyed)\s+[a-z0-9: ]+$",
        r"^(?:i|we)\s+(?:think|believe|feel)\s+(?:that\s+)?"
        r"[a-z0-9: ]+$",
        r"^(?:i am|we are)\s+(?:feeling\s+)?"
        r"(?:fine|okay|good|happy|sad|tired|busy|ready|available|free|"
        r"home|late|early|hungry|working|studying|waiting|coming|leaving)$",
        # Travel, location and future planning.
        r"^(?:i|we)\s+(?:am|are|will|will be)\s+"
        r"(?:going|travelling|traveling|coming|leaving|arriving|studying|"
        r"working|meeting|visiting)\s+[a-z0-9: ]+$",

        # First-person departure/boundary statements are about the speaker,
        # not commands excluding another person.
        r"^(?:i|we)\s+(?:need|have|want|would\s+like)\s+to\s+leave\s+"
        r"(?:(?:this|the|our)\s+)?"
        r"(?:group|team|chat|class|community|meeting|event)"
        r"(?:\s+[a-z0-9: ]+)?$",
    )

    return any(
        re.search(pattern, normalised_message)
        for pattern in safe_patterns
    )


def detects_non_person_object_criticism(message):
    """Recognise negative opinions about things rather than attacks on people.

    This prevents words such as "stupid" or profanity from automatically
    becoming cyberbullying when the target is clearly an object/content.
    """
    normalised_message = " ".join(
        re.findall(r"[a-z']+", str(message).lower())
    )
    tokens = set(normalised_message.split())

    non_person_targets = (
        "homework", "assignment", "project", "task", "work", "idea", "decision",
        "movie", "film", "show", "episode", "song", "music", "game",
        "post", "comment", "video", "photo", "picture", "document",
        "report", "code", "program", "app", "website", "class",
        "meeting", "exam", "test", "question", "plan",
        "printer", "software", "computer", "laptop", "phone", "device",
        "keyboard", "mouse", "monitor", "screen", "router", "charger",
        "system", "machine", "tool", "file", "server", "network",
        "python", "java", "javascript", "streamlit", "pandas", "windows",
        "excel", "facebook", "twitter", "tiktok", "instagram", "model"
    )
    # Possessives such as "your laptop" refer to ownership, not to the person.
    # Only reject this safeguard when there is a separate direct personal insult.
    target_pattern_text = r"(?:" + "|".join(map(re.escape, non_person_targets)) + r")"
    if not re.search(rf"\b{target_pattern_text}\b", normalised_message):
        return False
    if re.search(
        r"\b(?:you|he|she|they)\s+(?:are|is|were|was)\s+(?:a\s+|an\s+)?"
        r"(?:idiot|moron|loser|pathetic|worthless|useless|stupid|freak)\b",
        normalised_message,
    ):
        return False

    negative_descriptors = sorted(
        DASHBOARD_CYBERBULLYING_TERMS
        | DASHBOARD_PROFANITY_TERMS
        | {"terrible", "awful", "bad", "boring", "horrible", "garbage", "trash"},
        key=len,
        reverse=True,
    )
    target_pattern = "(?:" + "|".join(map(re.escape, non_person_targets)) + ")"
    descriptor_pattern = "(?:" + "|".join(map(re.escape, negative_descriptors)) + ")"

    patterns = (
        # Object first: "this printer is stupid", "the game is terrible".
        rf"\b(?:this|that|the|my|our|a|an)?\s*{target_pattern}\s+(?:is|was|looks|sounds|seems)\s+(?:so\s+|really\s+|fucking\s+|damn\s+)*{descriptor_pattern}\b",

        # Descriptor first: "this stupid printer", "that terrible software".
        rf"\b(?:this|that|the|my|our|a|an)?\s*(?:so\s+|really\s+|fucking\s+|damn\s+)*{descriptor_pattern}\s+{target_pattern}\b",

        # Negative opinion about an object: "I hate this assignment".
        rf"\b(?:i\s+)?(?:hate|dislike)\s+(?:this|that|the|my|our)?\s*{target_pattern}\b",

        # Neutral object malfunction: "this printer never works".
        rf"\b(?:this|that|the|my|our|a|an)?\s*{target_pattern}\s+"
        rf"(?:never\s+(?:works?|functions?|prints?|loads?|opens?|responds?|connects?)"
        rf"|(?:does\s+not|doesn't|cannot|can't|will\s+not|won't)\s+"
        rf"(?:work|function|print|load|open|respond|connect))\b",
    )
    return any(re.search(pattern, normalised_message) for pattern in patterns)


def detects_contextual_non_cyberbullying(message):
    """Recognise contexts where negative words are not attacks on the reader.

    This is deliberately pattern/category based rather than a list of complete
    test sentences. It covers constructive feedback, criticism of objects/work,
    negated insults, and reported/quoted bullying language.
    """
    text = normalise_social_media_text(str(message)).lower()
    text = re.sub(r"[’]", "'", text)
    contraction_replacements = {
        r"\bdont\b|\bdon't\b": "do not",
        r"\bdidnt\b|\bdidn't\b": "did not",
        r"\bdoesnt\b|\bdoesn't\b": "does not",
        r"\bcant\b|\bcan't\b": "cannot",
    }
    for pattern, replacement_value in contraction_replacements.items():
        text = re.sub(pattern, replacement_value, text)
    normalised = " ".join(re.findall(r"[a-z']+", text))

    # 1) Negation/rejection of an insult: "you're not stupid", "I never said
    # you were stupid", "don't call her an idiot", "stop calling him stupid".
    insult_words = sorted(
        DASHBOARD_CYBERBULLYING_TERMS
        | DASHBOARD_CYBERBULLYING_LEXICAL_TERMS
        | DIRECT_DEGRADING_TERMS,
        key=len,
        reverse=True,
    )
    insult = r"(?:" + "|".join(re.escape(w) for w in insult_words) + r")"
    # A message containing a separate, unnegated direct attack must not be
    # made safe merely because another clause quotes or rejects an insult.
    unnegated_direct_attacks = re.findall(
        rf"\b(?:you|he|she|they)\s+(?:are|is|were|was)\s+"
        rf"(?!not\b|never\b)(?:(?:a|an|so|very|really|such)\s+)*"
        rf"{insult}\b",
        normalised,
    )
    unnegated_direct_attack = bool(unnegated_direct_attacks)
    logical_negation = re.search(
        rf"\b(?:nobody|no\s+one)\s+"
        rf"(?:say|says|said|think|thinks|thought|believe|believes|believed)\b"
        rf".*\b(?:you|he|she|they)\b.*\b{insult}\b",
        normalised,
    )
    if logical_negation and not re.search(r"\bbut\b", normalised):
        return True

    negated_patterns = (
        rf"\b(?:you|he|she|they)\s+(?:are|is|were|was)\s+(?:definitely\s+|really\s+|actually\s+)?not\s+(?:a\s+|an\s+)?{insult}\b",
        rf"\b(?:i|we)\s+(?:never|did\s+not|do\s+not)\s+"
        rf"(?:say|said|think|believe)\b.*\b(?:you|he|she|they)\b.*\b{insult}\b",
        rf"\b(?:nobody|no\s+one)\s+"
        rf"(?:say|says|said|think|thinks|thought|believe|believes|believed)\b"
        rf".*\b(?:you|he|she|they)\b.*\b{insult}\b",
        rf"\b(?:do\s+not|please\s+do\s+not|never|stop)\s+"
        rf"(?:call|calling|label|labeling|labelling)\s+"
        rf"(?:you|him|her|them|people|someone|anyone)\s+"
        rf"(?:a\s+|an\s+)?{insult}\b",
    )
    if (
        any(re.search(p, normalised) for p in negated_patterns)
        and not unnegated_direct_attack
    ):
        return True

    # Harmless laughter directed at content/jokes rather than at a person.
    if re.search(
        r"\b(?:everyone|everybody|people|they)\s+(?:(?:was|were|is|are)\s+)?(?:laughed|laughs|laughing)\s+"
        r"at\s+(?:the|your|my|our)\s+(?:joke|jokes|story|meme|video|comment|post)\b",
        normalised,
    ):
        return True

    # General anti-abuse instruction: condemning use of insults is safe.
    anti_abuse_patterns = (
        r"\b(?:do\s+not|please\s+do\s+not|never|stop)\s+"
        r"(?:call|calling|label|labeling|labelling|insult|insulting|"
        r"bully|bullying|harass|harassing|mock|mocking)\s+"
        r"(?:people|someone|others?|anyone|you|him|her|them)\b",
        rf"\b(?:students?|teachers?|people|everyone|we|you)\s+"
        rf"should\s+not\s+(?:call|label|insult|bully|harass|mock)\s+"
        rf"(?:people|someone|others?|anyone|you|him|her|them)"
        rf"(?:\s+(?:a\s+|an\s+)?{insult})?\b",
        r"\b(?:do\s+not|please\s+do\s+not|never|stop)\s+"
        r"(?:make|making)\s+fun\s+of\s+"
        r"(?:people|someone|others?|anyone|you|him|her|them)\b",
        r"\b(?:do\s+not|please\s+do\s+not|never|stop)\s+saying\s+"
        r"(?:that\s+)?(?:nobody|no\s+one)\s+"
        r"(?:likes?|wants?|accepts?)\s+"
        r"(?:you|him|her|them|people|someone|anyone)\b",
    )
    if (
        any(re.search(pattern, normalised) for pattern in anti_abuse_patterns)
        and not unnegated_direct_attack
    ):
        return True

    # 2) Reported/quoted abuse is discussion of bullying, not automatically an
    # attack by the current writer: "he called me...", "people keep calling...",
    # "someone wrote '...'", "the word idiot is offensive".
    reported_calling_or_term = re.search(
        rf"\b(?:he|she|they|someone|somebody|people|everyone)\s+"
        rf"(?:called|keeps?\s+calling|was\s+calling|were\s+calling)\b"
        rf"(?:\s+(?:me|us|him|her|them|you))?\s+"
        rf"(?:a\s+|an\s+)?{insult}\b"
        rf"|\b(?:the\s+)?word\s+[\"\']?{insult}[\"\']?\s+"
        rf"(?:(?:is|was)\s+(?:offensive|insulting|rude|hurtful|abusive)"
        rf"|should\s+not\s+be\s+used\s+to\s+"
        rf"(?:insult|bully|harass|hurt)\s+(?:people|someone|others?))\b",
        normalised,
    )
    if reported_calling_or_term and not unnegated_direct_attack:
        return True

    reported_passive_insult = re.fullmatch(
        rf"(?:he|she|they|someone|somebody|victim|student|child|person|"
        rf"the\s+(?:victim|student|child|person)|"
        rf"a\s+(?:victim|student|child|person))\s+"
        rf"(?:was|were|has\s+been|have\s+been|had\s+been)\s+"
        rf"(?:called|labelled|labeled)\s+(?:a\s+|an\s+)?{insult}"
        rf"(?:\s+(?:yesterday|today|recently|last\s+night|last\s+week|"
        rf"at\s+school|in\s+class|online|on\s+social\s+media))?",
        normalised,
    )
    if reported_passive_insult and not unnegated_direct_attack:
        return True

    reported_quoted_direct_attack = re.search(
        rf"\b(?:he|she|they|someone|somebody|people)\s+"
        rf"(?:said|wrote)\s+(?:that\s+)?"
        rf"(?:you|he|she|they|i|we)\s+(?:are|is|were|was|am)\s+"
        rf"(?:(?:a|an|so|very|really|such)\s+)*{insult}\b",
        normalised,
    )
    if reported_quoted_direct_attack and len(unnegated_direct_attacks) == 1:
        return True

    reported_exclusion = re.search(
        r"\b(?:he|she|they|someone|somebody|people)\s+"
        r"(?:said|wrote|reported|told\s+(?:me|us|him|her|them))\s+"
        r"(?:that\s+)?(?:nobody|no\s+one)\s+"
        r"(?:likes?|wants?|accepts?|includes?|invites?)\s+"
        r"(?:me|you|him|her|them|us)\b",
        normalised,
    )
    if reported_exclusion and not unnegated_direct_attack:
        return True

    reported_that_victimisation = re.fullmatch(
        r"(?:he|she|they|someone|somebody|people|teacher|student|"
        r"parent|witness)\s+"
        r"(?:reported|stated|explained|confirmed|mentioned)\s+that\s+"
        r"(?:he|she|they|someone|somebody|victim|student|child|person|"
        r"the\s+(?:victim|student|child|person)|"
        r"a\s+(?:victim|student|child|person))\s+"
        r"(?:was|were|has\s+been|have\s+been|had\s+been|is\s+being|"
        r"are\s+being)\s+(?:bullied|harassed|mocked|targeted)"
        r"(?:\s+(?:online|at\s+school|in\s+class|in\s+the\s+group|"
        r"on\s+social\s+media|yesterday|today|recently|last\s+night|"
        r"last\s+week)){0,2}",
        normalised,
    )
    if reported_that_victimisation and not unnegated_direct_attack:
        return True

    # Passive third-person descriptions report a bullying event rather than
    # perform bullying. The full-string match prevents a safe report clause
    # from hiding a separate attack later in the same message.
    reported_victimisation = re.fullmatch(
        r"(?:he|she|they|someone|somebody|victim|student|child|person|"
        r"the\s+(?:victim|student|child|person)|"
        r"a\s+(?:victim|student|child|person))\s+"
        r"(?:was|were|has\s+been|have\s+been|had\s+been|is\s+being|"
        r"are\s+being)\s+(?:bullied|harassed|mocked|targeted)"
        r"(?:\s+(?:online|at\s+school|in\s+class|in\s+the\s+group|"
        r"on\s+social\s+media|yesterday|today|recently|last\s+night|"
        r"last\s+week)){0,2}",
        normalised,
    )
    if reported_victimisation and not unnegated_direct_attack:
        return True

    # Self-directed negative wording is outside this project's interpersonal
    # cyberbullying target and should not be presented as an attack by the
    # current writer against another person.
    if re.search(
        rf"\b(?:i\s+am|i'm|we\s+are)\s+"
        rf"(?:(?:a|an|so|very|really|such)\s+)*{insult}\b",
        normalised,
    ) and not unnegated_direct_attack:
        return True

    educational_patterns = (
        r"\b(?:cyberbullying|bullying)\s+(?:is|was)\s+"
        r"(?:wrong|harmful|unacceptable|a\s+problem)\b",
        rf"\b(?:the\s+)?(?:term|word)\s+{insult}\s+"
        r"(?:is|was)\s+(?:offensive|insulting|inappropriate|harmful)\b",
        r"\b(?:cyberbullying|bullying)\s+(?:includes?|involves?|contains?)\s+"
        r"(?:insults?|harassment|mockery|exclusion)\b",
        r"\b(?:the\s+)?(?:movie|story|book|article|lesson|research|study)\s+"
        r"(?:contains?|discusses?|describes?|examines?|mentions?)\s+"
        r"(?:cyberbullying|bullying|harassment)\b",
        r"\b(?:the\s+)?(?:movie|story|book|fictional)\s+"
        r"(?:character|person|student)?\s*(?:was|is)\s+"
        r"(?:bullied|harassed|mocked)\b",
        r"\b(?:the\s+)?(?:newspaper|report|article|news)\s+"
        r"(?:reported|stated|described)\b.*\b"
        r"(?:cyberbullying|bullying|bullied|harassment)\b",
        r"\bif\s+(?:people|someone|anyone|they)\s+"
        r"(?:bully|harass|mock|exclude)\s+(?:you|someone|people)\b.*\b"
        r"(?:tell|report|speak\s+to|ask)\b",
        rf"\b(?:calling|labeling|labelling)\s+"
        rf"(?:someone|people|anyone|him|her|them)\s+"
        rf"(?:a\s+|an\s+)?{insult}\s+(?:is|was)\s+"
        rf"(?:wrong|harmful|offensive|rude|unacceptable)\b",
        r"\b(?:students?|people|everyone|we|you)\s+should\s+"
        r"(?:avoid|stop)\s+saying\s+(?:that\s+)?"
        r"(?:nobody|no\s+one)\s+(?:likes?|wants?|accepts?)\s+"
        r"(?:me|you|him|her|them|us)\b",
    )
    if (
        any(re.search(pattern, normalised) for pattern in educational_patterns)
        and not unnegated_direct_attack
    ):
        return True

    constructive_advice_patterns = (
        r"\b(?:you|u)\s+(?:should|need\s+to|could)\s+"
        r"(?:improve|revise|review|practise|practice|work\s+harder|"
        r"work\s+on)\b",
        r"\b(?:your|ur)\s+(?:report|presentation|answer|project|assignment|"
        r"code|coding\s+style|draft|work)\s+"
        r"(?:needs?|requires?|could\s+use)\s+"
        r"(?:improvement|revision|review|changes?|more\s+work)\b",
    )
    if any(
        re.search(pattern, normalised)
        for pattern in constructive_advice_patterns
    ) and not unnegated_direct_attack:
        return True

    sports_context_patterns = (
        r"\b(?:our|the)\s+team\s+(?:beat|defeated|destroyed)\s+"
        r"(?:your|the)\s+team\b",
        r"\b(?:we|they)\s+beat\s+(?:you|us|them)\s+\d+(?:\s+to\s+|\s+)\d+\b",
        r"\b(?:you|he|she|they)\s+played\s+(?:badly|poorly|well)\b",
        r"\b(?:that|this|the)\s+(?:match|game)\s+"
        r"(?:was|is)\s+(?:terrible|awful|bad|boring|great)\b",
    )
    if (
        any(re.search(pattern, normalised) for pattern in sports_context_patterns)
        and not unnegated_direct_attack
    ):
        return True

    # Neutral operational reasons for an exclusion are not automatically
    # harassment. Hostile reasons such as "because nobody likes you" do not
    # match this bounded reason list.
    neutral_exclusion_reason = (
        r"^(?:we|they)\s+(?:did\s+not\s+invite\s+you|left\s+you\s+out)\s+"
        r"because\s+(?:you\s+(?:were|said\s+you\s+were)\s+"
        r"(?:unavailable|away|absent|busy)|"
        r"(?:the\s+)?(?:venue|room|group|meeting|event)\s+was\s+full|"
        r"there\s+was\s+no\s+(?:space|room)|of\s+(?:capacity|scheduling)\s+"
        r"limits?)$"
    )
    if re.search(neutral_exclusion_reason, normalised) and not unnegated_direct_attack:
        return True

    # 3) Constructive/academic feedback. Negative evaluation of work is safe
    # when paired with improvement/revision language and no direct insult.
    feedback_target = r"(?:idea|answer|presentation|report|project|assignment|work|section|draft|suggestion|response|solution|design|code)"
    improvement = r"(?:improve|improved|improvement|explain|explained|clarify|clarified|revise|revised|fix|change|rewrite|add|edit|work\s+on|could\s+use|needs?\s+(?:more\s+)?work|could\s+be\s+better)"
    if re.search(rf"\b{feedback_target}\b", normalised) and re.search(rf"\b{improvement}\b", normalised):
        # A work-related noun plus improvement language is constructive unless
        # the writer separately assigns an insult directly to the person.
        direct_person_insult = re.search(
            rf"\b(?:you|he|she|they)\s+(?:are|is|were|was)\s+(?:a\s+|an\s+)?{insult}\b",
            normalised,
        )
        if not direct_person_insult:
            return True

    return False



def wordnet_recognises_english_token(token):
    """Use the installed local WordNet corpus for unfamiliar English words."""
    return lookup_wordnet(str(token).strip().lower()) is not None


def english_validation_error(text, fitted_vectorizer=None):
    """Return a user-facing error when text is unsuitable for this English model."""
    validation_source = repair_social_media_encoding(text)

    # Social-media metadata is not language evidence. Remove it before the
    # English-recognition ratio is calculated.
    text_without_urls = re.sub(r"http\S+|www\S+", " ", validation_source)
    text_without_urls = re.sub(r"(?<!\w)@[A-Za-z0-9_]+", " ", text_without_urls)
    text_without_urls = re.sub(r"(?<!\w)#[A-Za-z0-9_]+", " ", text_without_urls)
    text_without_urls = re.sub(r"&#?\w+;", " ", text_without_urls)

    alphabetic_characters = [
        character for character in text_without_urls if character.isalpha()
    ]
    if not alphabetic_characters:
        return "Please enter an English message containing words."

    for character in alphabetic_characters:
        if ord(character) > 127 or "LATIN" not in unicodedata.name(
            character,
            "",
        ):
            return (
                "Only English-language text is supported. "
                "Please enter the message in English."
            )

    # Expand common English contractions before token recognition. This is
    # especially important for short social-media messages such as
    # "You're stupid", where treating "you're" as one unknown token would make
    # the old 2-word validation rule reject an obviously English sentence.
    validation_text = text_without_urls.lower()
    contraction_map = {
        r"\byou['’]re\b": "you are",
        r"\bwe['’]re\b": "we are",
        r"\bthey['’]re\b": "they are",
        r"\bhe['’]s\b": "he is",
        r"\bshe['’]s\b": "she is",
        r"\bit['’]s\b": "it is",
        r"\bi['’]m\b": "i am",
        r"\bdon['’]t\b": "do not",
        r"\bdoesn['’]t\b": "does not",
        r"\bdidn['’]t\b": "did not",
        r"\bcan['’]t\b": "can not",
        r"\bcouldn['’]t\b": "could not",
        r"\bwon['’]t\b": "will not",
        r"\bwouldn['’]t\b": "would not",
        r"\bshouldn['’]t\b": "should not",
        r"\bisn['’]t\b": "is not",
        r"\baren['’]t\b": "are not",
        r"\bwasn['’]t\b": "was not",
        r"\bweren['’]t\b": "were not",
    }
    for pattern, replacement_value in contraction_map.items():
        validation_text = re.sub(pattern, replacement_value, validation_text)

    # Apply the existing conservative social-media normalisation too, so "u",
    # "ur" and supported obfuscated abusive words are validated consistently
    # with the analysis layer.
    validation_text = normalise_social_media_text(validation_text)

    tokens = re.findall(r"[A-Za-z']+", validation_text)
    if not tokens:
        return "Please enter an English message containing words."

    # Detect clearly mixed Romanized Hindi/Hinglish text. These words use
    # Latin characters, so the normal Latin-script check alone cannot identify
    # them as outside CyberGuard's English-only scope.
    #
    # A single marker is NOT enough to reject a message because names,
    # quotations and isolated borrowed words can occur in otherwise-English
    # social-media text. Require several distinct markers and a meaningful
    # proportion of the message.
    romanized_hindi_markers = {
        "aap", "ab", "abe", "acha", "accha", "aise", "aisa", "aisi",
        "andar", "apna", "apne", "apni", "aur", "bahut", "bas", "bhi",
        "bola", "bolo", "chahiye", "hai", "hain", "ho", "hota", "hote",
        "hum", "ka", "kaam", "kar", "karta", "karte", "ke", "ki", "ko",
        "kuch", "kya", "kyu", "kyun", "le", "log", "main", "mein",
        "mera", "mere", "meri", "mujhe", "na", "nahi", "nhi", "ne",
        "par", "pe", "phir", "raha", "rahe", "rahi", "se", "tha", "the",
        "thi", "to", "tum", "tumne", "unka", "unke", "unki", "woh",
        "ye", "yeh"
    }
    hindi_hits = [token for token in tokens if token in romanized_hindi_markers]
    distinct_hindi_hits = set(hindi_hits)
    hindi_ratio = len(hindi_hits) / len(tokens)

    clearly_mixed_romanized_hindi = (
        len(distinct_hindi_hits) >= 4
        and len(hindi_hits) >= 5
        and hindi_ratio >= 0.15
    )
    if clearly_mixed_romanized_hindi:
        return (
            "Only English-language text is supported. "
            "Please enter the message in English."
        )

    # Strict English-only gate for Malay/Bahasa Malaysia social-media text.
    # This includes colloquial spellings such as "ko", "ni", "tak", "dah",
    # "nak", "lah" and "buto". This validation happens BEFORE prediction and
    # therefore does not alter the model, 0.50 threshold, category or risk rules.
    malay_social_markers = {
        "aku", "anda", "apa", "awak", "bagaimana", "baik", "banyak", "bila",
        "boleh", "bodoh", "bukan", "buto", "buat", "dah", "dalam", "dari",
        "datang", "dia", "diorang", "dimana", "dengan", "ini", "itu", "je",
        "jer", "juga", "kami", "kan", "kasih", "kau", "kamu", "kat", "kenapa",
        "kita", "ko", "korang", "lah", "lagi", "macam", "makan", "mana",
        "memang", "minum", "nak", "ni", "orang", "org", "pergi", "pun",
        "punya", "sangat", "saya", "sayang", "selamat", "siapa", "suka",
        "tak", "takde", "terima", "tidak", "tlg", "tolong", "tu", "untuk",
        "xde", "yang"
    }
    malay_hits = [token for token in tokens if token in malay_social_markers]
    if malay_hits:
        return (
            "Only English-language text is supported. "
            "Please enter the message in English."
        )

    if any(token in COMMON_NON_ENGLISH_MARKERS for token in tokens):
        return (
            "Only English-language text is supported. "
            "Please enter the message in English."
        )

    vocabulary = set()
    if fitted_vectorizer is not None:
        vocabulary = set(getattr(fitted_vectorizer, "vocabulary_", {}))

    recognised = sum(
        token in COMMON_ENGLISH_TERMS
        or token in COMMON_ENGLISH_INTERNET_SLANG
        or token in vocabulary
        or wordnet_recognises_english_token(token)
        for token in tokens
    )

    # Short messages remain strict, but recognised contractions now expand into
    # normal English words instead of being rejected as unknown tokens.
    required_ratio = 1.0 if len(tokens) <= 2 else 0.60
    recognised_ratio = recognised / len(tokens)

    # Keep the original English-recognition threshold. Social-media metadata
    # such as @usernames, URLs, hashtags and HTML entities has already been
    # removed above, so it no longer unfairly lowers the English score.
    #
    # IMPORTANT: the presence of a trained cyberbullying keyword does NOT
    # override the English-only requirement.
    if recognised_ratio < required_ratio:
        return (
            "This message could not be confirmed as English. "
            "Please enter clear English text before analysing."
        )

    return None


# =========================================================
# RISK CLASSIFICATION
# =========================================================

def split_analysis_messages(raw_text):
    """Treat every non-empty typed line as an independent message."""
    return [
        " ".join(line.split())
        for line in str(raw_text).splitlines()
        if line.strip()
    ]


def extract_trained_keyword_evidence(cleaned_message, raw_message=None):
    """
    Extract exact research-derived training keywords from a longer message.

    The lecturer-required model is trained strictly on keywords. Long-sentence
    inference therefore uses research-trained keyword evidence.

    Obfuscated forms are resolved ONLY when the reconstructed candidate already
    exists in training_lookup.

    This function does NOT:
    - assign a class,
    - change the model probability,
    - change the 0.50 threshold,
    - change the High / Medium / Low rules.
    """
    cleaned_message = clean_text(cleaned_message)
    if not training_lookup:
        return []

    evidence = []

    def add_if_trained(candidate):
        candidate = clean_text(candidate)
        if candidate and candidate in training_lookup and candidate not in evidence:
            evidence.append(candidate)

    # ---------------------------------------------------------
    # 1) Recover separated/obfuscated trained words directly
    #    from the raw/normalised message before punctuation is removed.
    # ---------------------------------------------------------
    source_text = str(raw_message if raw_message is not None else cleaned_message).lower()

    separated_pattern = re.compile(
        r"(?<![A-Za-z0-9])"
        r"([A-Za-z0-9@$](?:[\.\_\-\*\s]+[A-Za-z0-9@$]){2,})"
        r"(?![A-Za-z0-9])"
    )

    leet_map = str.maketrans({
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
    })

    for match in separated_pattern.finditer(source_text):
        original = match.group(1)
        compact = re.sub(r"[^a-z0-9@$]+", "", original)

        candidates = [
            compact,
            compact.translate(leet_map),
            compact.replace("10", "io"),
            compact.replace("1", "i").replace("0", "o"),
        ]

        for candidate in list(candidates):
            candidates.append(
                re.sub(r"([a-z])\1{2,}", r"\1", candidate)
            )
            candidates.append(
                re.sub(r"([a-z])\1", r"\1", candidate)
            )

        for candidate in candidates:
            add_if_trained(candidate)

    # ---------------------------------------------------------
    # 2) Exact trained n-grams from the cleaned message
    # ---------------------------------------------------------
    if not cleaned_message:
        return evidence

    message_tokens = cleaned_message.split()
    if not message_tokens:
        return evidence

    keyword_by_tokens = {}
    max_keyword_tokens = 1

    for raw_keyword in training_lookup.keys():
        keyword = clean_text(raw_keyword)
        if not keyword:
            continue

        keyword_tokens = tuple(keyword.split())
        if not keyword_tokens:
            continue

        keyword_by_tokens[keyword_tokens] = keyword
        max_keyword_tokens = max(
            max_keyword_tokens,
            len(keyword_tokens),
        )

    index = 0

    while index < len(message_tokens):
        matched_keyword = None
        matched_length = 0

        remaining = len(message_tokens) - index
        search_length = min(max_keyword_tokens, remaining)

        for length in range(search_length, 0, -1):
            candidate_tokens = tuple(
                message_tokens[index:index + length]
            )
            candidate = keyword_by_tokens.get(candidate_tokens)

            if candidate:
                matched_keyword = candidate
                matched_length = length
                break

        if matched_keyword:
            add_if_trained(matched_keyword)
            index += matched_length
        else:
            index += 1

    return evidence

def model_positive_probability(
    model_input,
    fitted_model,
    fitted_vectorizer,
):
    """
    Return the Logistic Regression probability for class 1.

    The returned value comes directly from predict_proba() when available.
    No manual 0/1 probability override is applied for training-keyword matches.
    """
    transformed_message = fitted_vectorizer.transform(
        [str(model_input)]
    )

    if hasattr(fitted_model, "predict_proba"):
        # Compatibility fix for Logistic Regression models saved with an
        # older scikit-learn version. Some older serialized models do not
        # contain the newer ``multi_class`` attribute, while the current
        # scikit-learn predict_proba() implementation expects it.
        if not hasattr(fitted_model, "multi_class"):
            fitted_model.multi_class = "auto"

        probabilities = fitted_model.predict_proba(
            transformed_message
        )[0]

        class_positions = {
            int(class_label): position
            for position, class_label
            in enumerate(fitted_model.classes_)
        }

        positive_position = class_positions.get(
            1,
            1 if len(probabilities) > 1 else 0,
        )

        return float(
            probabilities[positive_position]
        )

    # Compatibility fallback only for a model without predict_proba().
    # The deployed Logistic Regression model uses predict_proba().
    ml_prediction = fitted_model.predict(
        transformed_message
    )[0]

    return 1.0 if int(ml_prediction) == 1 else 0.0


def select_model_evidence_for_long_sentence(
    analysis_message,
    trained_evidence,
):
    """
    Select only exact research-trained keyword evidence for the
    keyword-only deployment model.

    The Logistic Regression model and its 0.50 decision threshold
    are unchanged.
    """
    if trained_evidence:
        return trained_evidence

    return []


def classify_message_text(
    message_text,
    fitted_model,
    fitted_vectorizer
):
    """
    Classify a long message using research-keyword evidence and the unchanged
    Logistic Regression probability rule.

    Lecturer-locked rules preserved:
      Probability >= 0.50 -> Cyberbullying
      Probability <  0.50 -> Non-Cyberbullying

    The High / Medium / Low category-to-severity mapping remains entirely in
    classification_rules.py and is not modified here.
    """

    analysis_message = normalise_social_media_text(
        message_text
    )

    cleaned_message = clean_text(
        analysis_message
    )

    # =====================================================
    # STAGE 1: Extract exact keyword evidence
    # =====================================================
    trained_evidence = extract_trained_keyword_evidence(
        cleaned_message,
        raw_message=analysis_message,
    )

    model_evidence = select_model_evidence_for_long_sentence(
        analysis_message,
        trained_evidence,
    )

    if model_evidence:
        model_input = " ".join(model_evidence)
        source = "Exact Trained Keyword-Evidence ML Prediction"
    else:
        model_input = ""
        source = "No Exact Trained Keyword Evidence"

    # IMPORTANT: probability always comes from the fitted model.
    ml_probability = model_positive_probability(
        model_input,
        fitted_model,
        fitted_vectorizer,
    )

    matches = detect_harassment_categories(
        analysis_message
    )

    # Keep the five research-backed cyberbullying categories separate from
    # the Non-Cyberbullying/Positive training label used in the keyword CSV.
    categories = []
    matched_keywords = []
    cyberbullying_keywords = []
    non_cyberbullying_keywords = []

    for match in matches:
        category_name = str(
            match.get("category", "")
        ).strip()
        matched_term = str(
            match.get("term", "")
        ).strip()

        if (
            category_name
            and category_name.lower() != "positive"
            and category_name not in categories
        ):
            categories.append(category_name)

        if (
            matched_term
            and matched_term not in matched_keywords
        ):
            matched_keywords.append(matched_term)

        lookup_label = training_lookup.get(
            clean_text(matched_term)
        )

        if (
            lookup_label is not None
            and int(lookup_label) == 0
        ):
            if (
                matched_term
                not in non_cyberbullying_keywords
            ):
                non_cyberbullying_keywords.append(
                    matched_term
                )
        elif (
            lookup_label is not None
            and int(lookup_label) == 1
        ):
            if (
                matched_term
                not in cyberbullying_keywords
            ):
                cyberbullying_keywords.append(
                    matched_term
                )

    # Keep the existing semantic-display layer for awareness information.
    # It does not alter the Logistic Regression probability.
    semantic_tokens = re.findall(
        r"[A-Za-z']+",
        analysis_message.lower(),
    )

    semantic_matches = (
        find_semantic_cyberbullying_terms(
            semantic_tokens
        )
    )

    for semantic_term in sorted(
        semantic_matches,
        key=lambda value: (
            len(value.split()),
            value,
        ),
    ):
        if (
            semantic_term
            not in matched_keywords
        ):
            matched_keywords.append(
                semantic_term
            )

        lookup_label = training_lookup.get(
            clean_text(semantic_term)
        )

        if (
            lookup_label is not None
            and int(lookup_label) == 0
        ):
            if (
                semantic_term
                not in non_cyberbullying_keywords
            ):
                non_cyberbullying_keywords.append(
                    semantic_term
                )
        elif (
            lookup_label is not None
            and int(lookup_label) == 1
        ):
            if (
                semantic_term
                not in cyberbullying_keywords
            ):
                cyberbullying_keywords.append(
                    semantic_term
                )

    # =====================================================
    # STAGE 2: Verified research-derived category evidence
    # =====================================================
    verified_cb_terms = []

    # Use exact evidence extracted from the sentence, not semantic guesses.
    for term in trained_evidence:
        lookup_label = training_lookup.get(
            clean_text(term)
        )

        if (
            lookup_label is not None
            and int(lookup_label) == 1
            and term not in verified_cb_terms
        ):
            verified_cb_terms.append(term)

    verified_categories = []

    for match in matches:
        matched_term = str(
            match.get("term", "")
        ).strip()
        category_name = str(
            match.get("category", "")
        ).strip()
        lookup_label = training_lookup.get(
            clean_text(matched_term)
        )

        if (
            matched_term
            and matched_term in trained_evidence
            and category_name
            and category_name.lower() != "positive"
            and lookup_label is not None
            and int(lookup_label) == 1
            and category_name
            not in verified_categories
        ):
            verified_categories.append(
                category_name
            )

    categories = verified_categories

    # =====================================================
    # STAGE 3: LOCKED research classification rules
    # =====================================================
    # No probability adjustment is made here. classification_rules.py keeps:
    #   >= 0.50 Cyberbullying
    #   <  0.50 Non-Cyberbullying
    # and the existing Talpur & O'Sullivan severity mapping.
    decision = classify_probability_and_severity(
        ml_probability,
        categories,
        semantic_match=False,
    )

    # Display exact trained evidence first so the lecturer can see which
    # keyword(s) from the research dataset were actually used by the model.
    display_matched_keywords = list(
        trained_evidence
    )

    for term in matched_keywords:
        if term not in display_matched_keywords:
            display_matched_keywords.append(term)

    return {
        "Message": message_text,
        "Prediction": decision[
            "classification"
        ],
        "Risk": decision[
            "severity"
        ],
        "Category": display_categories(
            decision["categories"]
        ),
        "Matched Keywords": ", ".join(
            display_matched_keywords
        ),
        "Cyberbullying Keywords": ", ".join(
            cyberbullying_keywords
        ),
        "Non-Cyberbullying Keywords": ", ".join(
            non_cyberbullying_keywords
        ),
        "Confidence": round(
            decision["probability"] * 100,
            2,
        ),
        "Source": source,
        "Evidence Status": (
            "Match Case"
            if (
                (
                    decision["classification"]
                    == "Cyberbullying"
                    and bool(verified_cb_terms)
                )
                or (
                    decision["classification"]
                    == "Non-Cyberbullying"
                    and not bool(verified_cb_terms)
                )
            )
            else "Mismatch Case"
        ),
        "Evidence Note": (
            "The Logistic Regression classification agrees with the research-derived keyword evidence."
            if (
                (
                    decision["classification"]
                    == "Cyberbullying"
                    and bool(verified_cb_terms)
                )
                or (
                    decision["classification"]
                    == "Non-Cyberbullying"
                    and not bool(verified_cb_terms)
                )
            )
            else (
                "A trained cyberbullying keyword was detected, but the unchanged Logistic Regression probability rule classified the analysed keyword evidence as Non-Cyberbullying."
                if (
                    decision["classification"]
                    == "Non-Cyberbullying"
                    and bool(verified_cb_terms)
                )
                else
                "The unchanged Logistic Regression probability rule classified the analysed keyword evidence as Cyberbullying."
            )
        ),
    }


# =========================================================
# SAVE DETECTION LOG
# =========================================================

def save_detection_log(log_entry):
    add_detection(log_entry)
    st.session_state.logs = get_detections()


def load_model_metrics():
    if not os.path.exists(METRICS_FILE):
        return {}

    try:
        with open(METRICS_FILE, "r", encoding="utf-8") as metrics_file:
            return json.load(metrics_file)
    except (OSError, TypeError, json.JSONDecodeError):
        return {}


def load_model_accuracy():
    """Return the benchmark/test accuracy stored in model_metrics.json."""
    try:
        metrics = load_model_metrics()
        if not metrics:
            return None

        accuracy_value = metrics.get("benchmark_accuracy")
        if accuracy_value is None:
            accuracy_value = metrics.get("accuracy")

        if accuracy_value is None:
            return None

        accuracy_value = float(accuracy_value)
        # Metrics are normally stored as 0-1 proportions. Keep compatibility
        # with any older file that may already store a percentage value.
        return (
            accuracy_value * 100
            if 0 <= accuracy_value <= 1
            else accuracy_value
        )
    except (ValueError, TypeError):
        return None


def get_detection_data(user_only=False):
    username = st.session_state.username if user_only else None
    return pd.DataFrame(get_detections(username=username))



def render_approved_page_header(title, subtitle="", username=None, icon="🛡"):
    right = (
        f'<div class="cg-user-chip">Welcome back, <strong>{escape(str(username))}</strong>&nbsp;&nbsp;●</div>'
        if username else ""
    )
    st.markdown(
        f"""
        <div class="cg-page-header">
            <div class="cg-page-title-wrap">
                <div class="cg-page-icon">{icon}</div>
                <div>
                    <div class="cg-page-title">{escape(str(title))}</div>
                    <div class="cg-page-subtitle">{escape(str(subtitle))}</div>
                </div>
            </div>
            {right}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_approved_kpis(items):
    # Minified HTML prevents Streamlit Markdown from treating indented tags as code.
    cards = []
    for icon, label, value in items:
        cards.append(
            '<div class="cg-kpi">'
            f'<div class="cg-kpi-icon">{escape(str(icon))}</div>'
            '<div class="cg-kpi-copy">'
            f'<div class="cg-kpi-label">{escape(str(label))}</div>'
            f'<div class="cg-kpi-value">{escape(str(value))}</div>'
            '</div></div>'
        )
    st.markdown('<div class="cg-kpi-grid">' + ''.join(cards) + '</div>', unsafe_allow_html=True)


def show_monitoring_dashboard(detections, admin_view=False):
    """Compact, landscape-first monitoring dashboard for laptop screens."""
    total = len(detections)
    bullying = int((detections["Prediction"] == "Cyberbullying").sum()) if "Prediction" in detections.columns else 0
    safe = int((detections["Prediction"] == "Non-Cyberbullying").sum()) if "Prediction" in detections.columns else 0
    accuracy = load_model_accuracy()

    render_approved_kpis([
        ("▥", "Total Analyses", total),
        ("◉", "Cyberbullying", bullying),
        ("✓", "Non-Cyberbullying", safe),
    ])

    chart_config = {"displayModeBar": False, "responsive": True}

    def apply_lavender_chart_style(figure, height=220):
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#47355f", family="Inter, Arial, sans-serif", size=11),
            height=height,
            margin=dict(l=14, r=12, t=8, b=12),
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, font=dict(color="#564267", size=9)),
        )
        return figure

    # Use the laptop width: three compact analytics panels in one row.
    risk_col, trend_col, ratio_col = st.columns([1, 1.45, 1], gap="small")

    with risk_col:
        with st.container(border=True):
            st.markdown("**📊 Risk Distribution**")
            if total and "Risk" in detections.columns:
                risk_order = [
                    "High",
                    "Medium",
                    "Low",
                    "Unmapped Category",
                    "Non-Cyberbullying",
                ]
                risk_counts = detections["Risk"].value_counts()
                risk_data = pd.DataFrame({"Risk": risk_order, "Count": [int(risk_counts.get(r, 0)) for r in risk_order]})
                fig = px.pie(risk_data, names="Risk", values="Count", hole=.60, color="Risk",
                             color_discrete_map={"High":"#e96b7b", "Medium":"#e8ad55", "Low":"#68c8a2", "Unmapped Category":"#9b8ba9", "Non-Cyberbullying":"#8bcdb7"},
                             category_orders={"Risk": risk_order})
                fig.update_traces(textinfo="percent", textfont_color="#4b4261", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>", marker=dict(line=dict(color="#ffffff", width=2)))
                apply_lavender_chart_style(fig, 190)
                st.plotly_chart(fig, width='stretch', config=chart_config)
            else:
                st.info("Available after analysis.")

    with trend_col:
        with st.container(border=True):
            st.markdown("**📈 Detection Trend**")
            trend_ready = False
            if total and "Time" in detections.columns and "Prediction" in detections.columns:
                trend = detections.copy()
                trend["_dt"] = pd.to_datetime(trend["Time"], errors="coerce")
                trend = trend.dropna(subset=["_dt"])
                if not trend.empty:
                    trend["Date"] = trend["_dt"].dt.date.astype(str)
                    trend["CB"] = (trend["Prediction"] == "Cyberbullying").astype(int)
                    trend_data = trend.groupby("Date", as_index=False)["CB"].sum().tail(10)
                    fig = px.line(trend_data, x="Date", y="CB", markers=True)
                    fig.update_traces(line=dict(color="#6849b6", width=3), marker=dict(size=6), hovertemplate="%{x}<br>CB detections: %{y}<extra></extra>")
                    fig.update_xaxes(title=None, gridcolor="#d8cbea", tickfont=dict(size=10, color="#4a395d"))
                    fig.update_yaxes(title=None, gridcolor="#d8cbea", rangemode="tozero", dtick=1, tickfont=dict(color="#4a395d"))
                    apply_lavender_chart_style(fig, 190)
                    fig.update_layout(showlegend=False)
                    st.plotly_chart(fig, width='stretch', config=chart_config)
                    trend_ready = True
            if not trend_ready:
                st.info("Trend appears as detection history grows.")

    with ratio_col:
        with st.container(border=True):
            st.markdown("**🎯 Cyberbullying Ratio**")
            if total:
                ratio_data = pd.DataFrame({"Prediction":["Cyberbullying","Non-Cyberbullying"], "Count":[bullying,safe]})
                fig = px.pie(ratio_data, names="Prediction", values="Count", hole=.60, color="Prediction",
                             color_discrete_map={"Cyberbullying":"#9a78d7", "Non-Cyberbullying":"#b9a9e8"})
                fig.update_traces(textinfo="percent", textfont_color="#4b4261", hovertemplate="%{label}: %{value} (%{percent})<extra></extra>", marker=dict(line=dict(color="#ffffff", width=2)))
                apply_lavender_chart_style(fig, 190)
                st.plotly_chart(fig, width='stretch', config=chart_config)
            else:
                st.info("Available after analysis.")

    # Bottom row: compact terms chart + wide activity table.
    terms_col, recent_col = st.columns([1, 2.15], gap="small")
    with terms_col:
        with st.container(border=True):
            st.markdown("**🔎 Top Detected Terms**")
            term_counts = Counter()
            if not detections.empty and "Message" in detections.columns and "Prediction" in detections.columns:
                cb_messages = detections.loc[detections["Prediction"] == "Cyberbullying", "Message"]
                for message in cb_messages.fillna("").astype(str):
                    words = re.findall(r"[A-Za-z']+", message.lower())
                    term_counts.update(w for w in words if w in DASHBOARD_CYBERBULLYING_TERMS)
            if term_counts:
                top_terms = pd.DataFrame(term_counts.most_common(5), columns=["Term","Occurrences"]).sort_values("Occurrences")
                fig = px.bar(top_terms, x="Occurrences", y="Term", orientation="h", text="Occurrences", color_discrete_sequence=["#8063c7"])
                fig.update_traces(textposition="outside", hovertemplate="%{y}: %{x}<extra></extra>")
                fig.update_xaxes(title=None, gridcolor="#d8cbea", dtick=1, tickfont=dict(color="#4a395d", size=10))
                fig.update_yaxes(title=None, gridcolor="#f3eefb", tickfont=dict(color="#3b2c50", size=11))
                apply_lavender_chart_style(fig, 205)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, width='stretch', config=chart_config)
            else:
                st.info("No detected terms yet.")

    with recent_col:
        with st.container(border=True):
            title_column, analysis_column, report_column = st.columns([2.4, 1, 1], gap="small")
            with title_column:
                st.markdown("**🕘 Recent Detections**")
            with analysis_column:
                st.button("＋ New Analysis", width='stretch', on_click=lambda: st.session_state.update(dashboard_navigation="Analyse Message"))
            with report_column:
                st.button("📄 Reports", width='stretch', on_click=lambda: st.session_state.update(dashboard_navigation="My Reports"))

            visible = detections.copy()
            if visible.empty:
                st.info("No detections recorded yet.")
            else:
                recent = visible.tail(6).copy()
                if "Message" in recent.columns:
                    recent["Message"] = recent["Message"].astype(str).str.slice(0, 58)
                columns = [c for c in ["Time","Username","Message","Risk"] if c in recent.columns]
                if not admin_view and "Username" in columns:
                    columns.remove("Username")
                display = recent[columns].iloc[::-1]
                st.dataframe(style_dashboard_dataframe(display), width='stretch', hide_index=True, height=205)

def show_admin_dashboard():
    """Display system-wide user, incident, and case-management information."""
    users = pd.DataFrame(list_users())
    cases = pd.DataFrame(get_reported_cases())
    detections = pd.DataFrame(get_detections())

    if not users.empty and "role" in users.columns:
        registered_users = int(
            (users["role"].astype(str).str.lower() == "user").sum()
        )
    else:
        registered_users = 0

    reported_cases = len(cases)
    pending_reviews = (
        int((cases["Status"] == "Pending Review").sum())
        if "Status" in cases.columns else 0
    )
    high_risk_incidents = (
        int((detections["Risk"] == "High").sum())
        if "Risk" in detections.columns else 0
    )

    render_approved_kpis([
        ("♙", "Registered Users", registered_users),
        ("▤", "Reported Cases", reported_cases),
        ("◷", "Pending Reviews", pending_reviews),
        ("!", "High-Risk Incidents", high_risk_incidents),
    ])

    st.write("")
    chart_config = {
        "displayModeBar": False,
        "responsive": True,
    }

    def apply_admin_chart_style(figure, height=300):
        figure.update_layout(
            template="plotly_white",
            paper_bgcolor="#f3eefb",
            plot_bgcolor="#f3eefb",
            font=dict(color="#403052", family="Arial, sans-serif"),
            height=height,
            margin=dict(l=18, r=18, t=18, b=22),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.18,
                xanchor="center",
                x=0.5,
                font=dict(color="#564267"),
            ),
        )
        return figure

    status_column, users_column = st.columns(2)

    with status_column:
        with st.container(border=True):
            st.subheader("📊 Case Status Distribution")
            if not cases.empty and "Status" in cases.columns:
                status_order = [
                    "Pending Review",
                    "Under Review",
                    "Resolved",
                    "Closed",
                ]
                status_counts = cases["Status"].value_counts()
                status_data = pd.DataFrame({
                    "Status": status_order,
                    "Count": [
                        int(status_counts.get(status, 0))
                        for status in status_order
                    ],
                })
                status_figure = px.pie(
                    status_data,
                    names="Status",
                    values="Count",
                    hole=0.56,
                    color="Status",
                    color_discrete_map={
                        "Pending Review": "#f59e0b",
                        "Under Review": "#4f9cff",
                        "Resolved": "#22c55e",
                        "Closed": "#64748b",
                    },
                    category_orders={"Status": status_order},
                )
                status_figure.update_traces(
                    textinfo="label+percent",
                    textfont_color="#403052",
                    hovertemplate=(
                        "%{label}: %{value} (%{percent})<extra></extra>"
                    ),
                    marker=dict(line=dict(color="#f3eefb", width=2)),
                )
                apply_admin_chart_style(status_figure)
                st.plotly_chart(
                    status_figure,
                    width='stretch',
                    config=chart_config,
                )
            else:
                st.info("Case statuses will appear when users report messages.")

    with users_column:
        with st.container(border=True):
            st.subheader("👥 Top Reporting Users")
            st.caption("Users who submitted the highest number of cases.")
            if not cases.empty and "Reported By" in cases.columns:
                reported_user_counts = (
                    cases["Reported By"]
                    .astype(str)
                    .value_counts()
                    .head(8)
                    .sort_values(ascending=True)
                    .rename_axis("Username")
                    .reset_index(name="Cases")
                )
                users_figure = px.bar(
                    reported_user_counts,
                    x="Cases",
                    y="Username",
                    orientation="h",
                    text="Cases",
                    color_discrete_sequence=["#8063c7"],
                )
                users_figure.update_traces(
                    textposition="outside",
                    cliponaxis=False,
                    hovertemplate=(
                        "%{y}: %{x} reported case(s)<extra></extra>"
                    ),
                )
                users_figure.update_xaxes(
                    title="Reported Cases",
                    gridcolor="#d8cbea",
                    zerolinecolor="#d8cbea",
                    dtick=1,
                )
                users_figure.update_yaxes(title=None, gridcolor="#f3eefb", tickfont=dict(color="#3b2c50"))
                apply_admin_chart_style(users_figure)
                users_figure.update_layout(showlegend=False)
                st.plotly_chart(
                    users_figure,
                    width='stretch',
                    config=chart_config,
                )
            else:
                st.info("Reported-user activity will appear here.")

    st.write("")

    with st.container(border=True):
        title_column, button_column = st.columns([3, 1])
        with title_column:
            st.subheader("🗂️ Recent Reported Cases")
        with button_column:
            st.button(
                "Open Case Management",
                width='stretch',
                on_click=lambda: st.session_state.update(
                    dashboard_navigation="Case Management"
                ),
            )

        if cases.empty:
            st.info("No reported cases are available.")
        else:
            recent_cases = cases.tail(8).iloc[::-1].copy()
            if "Message" in recent_cases.columns:
                recent_cases["Message"] = (
                    recent_cases["Message"].astype(str).str.slice(0, 85)
                )
            recent_columns = [
                column for column in [
                    "Case ID",
                    "Reported By",
                    "Message",
                    "Risk",
                    "Status",
                    "Date",
                ]
                if column in recent_cases.columns
            ]
            st.dataframe(
                style_dashboard_dataframe(
                    recent_cases[recent_columns]
                ),
                width='stretch',
                hide_index=True,
            )


# =========================================================
# USER DASHBOARD
# =========================================================

# =========================================================
# AWARENESS-FOCUSED RESULT HELPERS
# =========================================================

def highlight_detected_keywords(message, matched_keywords):
    """Highlight research-derived detected keywords inside the analysed sentence."""
    message = str(message or "")
    keywords = []

    if isinstance(matched_keywords, (list, tuple, set)):
        keywords = [str(item).strip() for item in matched_keywords if str(item).strip()]
    else:
        keywords = [
            item.strip()
            for item in str(matched_keywords or "").split(",")
            if item.strip()
        ]

    # Longer phrases first so multi-word keywords are highlighted correctly.
    keywords = sorted(set(keywords), key=len, reverse=True)

    if not keywords:
        return escape(message)

    pattern = re.compile(
        r"(?<!\w)("
        + "|".join(re.escape(keyword) for keyword in keywords)
        + r")(?!\w)",
        flags=re.IGNORECASE,
    )

    parts = []
    last_end = 0

    for match in pattern.finditer(message):
        parts.append(escape(message[last_end:match.start()]))
        parts.append(
            '<mark class="cg-detected-keyword">'
            f"{escape(match.group(0))}"
            "</mark>"
        )
        last_end = match.end()

    parts.append(escape(message[last_end:]))

    return "".join(parts)
def awareness_message(risk, prediction, has_keywords=False):
    """Return short, youth-friendly awareness guidance."""

    if prediction != "Cyberbullying":
        if has_keywords:
            return (
                "A potentially harmful keyword was identified, but the "
                "sentence was classified as Non-Cyberbullying. Consider "
                "the full context before sending or posting the message."
            )
        return (
            "No cyberbullying keyword was identified by the current "
            "keyword-based analysis. Always consider the full context "
            "before sending or posting a message."
        )

    messages = {
        "High": (
            "This sentence contains language that may be especially hurtful. "
            "Before posting or sending it, consider using respectful wording "
            "and how the message could affect another person."
        ),
        "Medium": (
            "This sentence contains language that may be harmful or "
            "discriminatory. Consider the impact on the person receiving it "
            "before posting or sending the message."
        ),
        "Low": (
            "This sentence contains language that may be insulting or "
            "demeaning. Consider whether there is a more respectful way "
            "to express the same idea."
        ),
        "Unmapped Category": (
            "A potentially harmful keyword was identified. Consider the "
            "context and whether the wording could negatively affect another "
            "person before posting or sending it."
        ),
    }

    return messages.get(
        risk,
        "Consider the context and impact of the language before posting or sending it.",
    )



def get_context_indicator(message, cyberbullying_keywords, prediction):
    """Return an awareness-only sentence-context indicator.

    This layer does NOT alter:
    - Logistic Regression probability
    - the locked 0.50 Cyberbullying threshold
    - Cyberbullying / Non-Cyberbullying classification
    - category assignment
    - Talpur & O'Sullivan risk/severity mapping

    The indicator is a lightweight contextual-awareness aid inspired by
    cyberbullying literature showing that lexical evidence can benefit from
    additional contextual information. It is not a second classifier.
    """
    if str(prediction).strip() != "Cyberbullying" or not cyberbullying_keywords:
        return {
            "label": "No cyberbullying context indicator required",
            "detail": (
                "The context indicator is only shown when the locked "
                "keyword-based classifier returns Cyberbullying."
            ),
        }

    message_text = str(message or "")
    normalised = " ".join(
        re.findall(r"[a-z0-9']+", message_text.lower())
    )
    tokens = normalised.split()

    keyword_tokens = []
    for keyword in cyberbullying_keywords:
        keyword_tokens.extend(
            clean_text(str(keyword)).split()
        )
    keyword_tokens = {
        token for token in keyword_tokens if token
    }

    keyword_positions = [
        index
        for index, token in enumerate(tokens)
        if token in keyword_tokens
    ]

    # Reported / experienced bullying cues.
    # These identify messages that appear to describe or recount bullying.
    # They are awareness-only and never alter classification or risk.
    reported_bullying_patterns = (
        r"\bi\s+was\s+bullied\b",
        r"\bi\s+got\s+bullied\b",
        r"\bwas\s+being\s+bullied\b",
        r"\bthey\s+(?:kept\s+)?called\s+me\b",
        r"\bthey\s+(?:kept\s+)?calling\s+me\b",
        r"\bi\s+was\s+called\b",
        r"\bsomeone\s+called\s+me\b",
        r"\bpeople\s+called\s+me\b",
        r"\bi\s+was\s+(?:fat|slut|ugly|stupid|dumb|idiot)\s+shamed\b",
    )
    reported_bullying_context = any(
        re.search(pattern, normalised)
        for pattern in reported_bullying_patterns
    )

    # Discussion/reporting/quotation signals. These do not cancel the
    # Cyberbullying result; they only tell the user that the detected term
    # may be discussed, quoted, reported, or referred to rather than used
    # as a direct personal attack in the present sentence.
    discussion_patterns = (
        r"\b(?:talk|talking|discuss|discussing|discussion|article|report|"
        r"reported|reporting|news|headline|study|research|prevention|"
        r"awareness)\b",
        r"\b(?:joke|jokes|joking)\s+(?:about|on)\b",
        r"\b(?:said|wrote|posted|quoted)\b",
        r"\bdoes\s+that\s+make\b",
        r"\bwithout\s+supporting\b",
        r"\bthe\s+(?:word|term|phrase)\b",
    )
    discussion_context = any(
        re.search(pattern, normalised)
        for pattern in discussion_patterns
    )

    # Direct second-person targeting near a detected harmful keyword.
    target_tokens = {"you", "your", "yours", "u", "ur"}
    target_positions = [
        index
        for index, token in enumerate(tokens)
        if token in target_tokens
    ]
    directed_context = any(
        abs(target_index - keyword_index) <= 6
        for target_index in target_positions
        for keyword_index in keyword_positions
    )

    # Group/community references near a detected keyword.
    group_tokens = {
        "community", "communities", "people", "group", "groups",
        "girls", "boys", "women", "woman", "men", "man",
        "muslims", "muslim", "christians", "christian",
        "hindus", "hindu", "jews", "jewish",
        "blacks", "whites", "asians", "immigrants",
    }
    group_positions = [
        index
        for index, token in enumerate(tokens)
        if token in group_tokens
    ]
    group_context = any(
        abs(group_index - keyword_index) <= 6
        for group_index in group_positions
        for keyword_index in keyword_positions
    )

    # Quotation marks are treated as an additional reporting/quotation cue.
    quotation_context = bool(
        re.search(r'["“”‘’][^"“”‘’]+["“”‘’]', message_text)
    )

    if reported_bullying_context:
        return {
            "label": "Reported / experienced bullying context detected",
            "detail": (
                "The sentence appears to describe or report a bullying "
                "experience involving the detected keyword. This contextual "
                "indicator is for awareness only and does not change the "
                "keyword-based classification or research-based risk level."
            ),
        }

    if discussion_context or quotation_context:
        return {
            "label": "Discussion / quoted context detected",
            "detail": (
                "The detected keyword appears within language that may be "
                "discussing, quoting, or reporting a topic. This awareness "
                "indicator does not override the keyword-based classification "
                "or its research-based risk level."
            ),
        }

    if group_context:
        return {
            "label": "Group-directed language detected",
            "detail": (
                "A detected cyberbullying keyword appears close to wording "
                "that refers to a community or group. This is contextual "
                "awareness only and does not change the locked classification "
                "or risk level."
            ),
        }

    if directed_context:
        return {
            "label": "Directed / targeted language detected",
            "detail": (
                "A detected cyberbullying keyword appears close to second-person "
                "wording such as 'you' or 'your', suggesting directly targeted "
                "language. This does not change the locked classification or "
                "risk level."
            ),
        }

    return {
        "label": "Context unclear from lexical cues",
        "detail": (
            "Cyberbullying keyword evidence was detected, but this lightweight "
            "context indicator did not find a clear direct-target, group-target, "
            "or discussion/quotation cue. The keyword-based result remains "
            "unchanged."
        ),
    }



def calculate_keyword_detection_breakdown(
    message,
    cyberbullying_keywords,
    non_cyberbullying_keywords,
):
    """Calculate a display-only unique-keyword-presence breakdown.

    Each distinct analysed token is counted once. Repeating the same keyword
    does not increase this visual's Cyberbullying count or percentage.

    This is an explainability visual only. It does NOT affect:
        - Logistic Regression probability
        - the 0.50 decision threshold
        - Cyberbullying / Non-Cyberbullying classification
        - category assignment
        - Low / Medium / High risk rules
        - context rules
    """

    tokens = [
        token.lower()
        for token in re.findall(
            r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?",
            str(message or ""),
        )
    ]

    if not tokens:
        return {
            "total_words": 0,
            "cyberbullying_words": 0,
            "non_cyberbullying_words": 0,
            "other_words": 0,
            "cyberbullying_percentage": 0.0,
            "non_cyberbullying_percentage": 0.0,
            "other_percentage": 0.0,
        }

    # Use distinct token values rather than token occurrences. This keeps the
    # display consistent with the binary keyword-presence representation:
    # "ugly" and "ugly ugly ugly" both contribute one unique "ugly" token.
    unique_tokens = set(tokens)
    total_words = len(unique_tokens)

    # Identify which unique token values belong to trained Cyberbullying or
    # Non-Cyberbullying keyword evidence. Multi-word trained phrases are
    # supported by matching their component tokens.
    cb_token_values = set()
    non_cb_token_values = set()

    def mark_keyword_tokens(keyword_list, target_tokens):
        for keyword in keyword_list:
            keyword_tokens = [
                token.lower()
                for token in re.findall(
                    r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)?",
                    str(keyword or ""),
                )
            ]
            if keyword_tokens:
                target_tokens.update(
                    token for token in keyword_tokens if token in unique_tokens
                )

    mark_keyword_tokens(cyberbullying_keywords, cb_token_values)
    mark_keyword_tokens(non_cyberbullying_keywords, non_cb_token_values)

    # If a token is represented by both evidence groups, retain the trained
    # Cyberbullying evidence as the displayed priority.
    non_cb_token_values -= cb_token_values

    cyberbullying_words = len(cb_token_values)
    non_cyberbullying_words = len(non_cb_token_values)
    other_words = max(
        total_words - cyberbullying_words - non_cyberbullying_words,
        0,
    )

    return {
        "total_words": total_words,
        "cyberbullying_words": cyberbullying_words,
        "non_cyberbullying_words": non_cyberbullying_words,
        "other_words": other_words,
        "cyberbullying_percentage": round(
            cyberbullying_words / total_words * 100,
            1,
        ),
        "non_cyberbullying_percentage": round(
            non_cyberbullying_words / total_words * 100,
            1,
        ),
        "other_percentage": round(
            other_words / total_words * 100,
            1,
        ),
    }


def render_awareness_result(result, result_number=None, show_report=True):
    """Render one clear classification result for the analysis page.

    The model probability is intentionally kept internal. The UI focuses on
    the analysed message, final classification, research-derived keyword
    evidence, similar or related WordNet terms, category and contextual information.
    """
    prediction_value = str(result.get("Prediction", ""))
    risk_value = str(result.get("Risk", "Non-Cyberbullying"))
    category_value = str(result.get("Category", "None"))
    message_value = str(result.get("Message", ""))

    # Positive is a Non-Cyberbullying training label, not a harassment category.
    category_items = [
        item.strip()
        for item in category_value.split(",")
        if item.strip() and item.strip().lower() != "positive"
    ]
    display_category = ", ".join(category_items) if category_items else "None"

    cyberbullying_keywords_value = str(
        result.get("Cyberbullying Keywords", "")
    )
    non_cyberbullying_keywords_value = str(
        result.get("Non-Cyberbullying Keywords", "")
    )

    # Backward compatibility for older saved detections.
    if not cyberbullying_keywords_value and not non_cyberbullying_keywords_value:
        legacy_keywords = [
            item.strip()
            for item in str(result.get("Matched Keywords", "")).split(",")
            if item.strip()
        ]
        for item in legacy_keywords:
            lookup_label = training_lookup.get(clean_text(item))
            if lookup_label is not None and int(lookup_label) == 0:
                non_cyberbullying_keywords_value += (
                    (", " if non_cyberbullying_keywords_value else "") + item
                )
            elif lookup_label is not None and int(lookup_label) == 1:
                cyberbullying_keywords_value += (
                    (", " if cyberbullying_keywords_value else "") + item
                )

    raw_cyberbullying_items = [
        item.strip()
        for item in cyberbullying_keywords_value.split(",")
        if item.strip()
    ]
    raw_non_cyberbullying_items = [
        item.strip()
        for item in non_cyberbullying_keywords_value.split(",")
        if item.strip()
    ]

    # IMPORTANT: only present a term as a TRAINED Cyberbullying/Non-Cyberbullying
    # keyword when the saved training lookup explicitly gives it that label.
    # This prevents unmatched helper/semantic words from being shown as if they
    # were lecturer-approved training keywords.
    cyberbullying_items = []
    for item in raw_cyberbullying_items:
        lookup_label = training_lookup.get(clean_text(item))
        if lookup_label is not None and int(lookup_label) == 1:
            if item not in cyberbullying_items:
                cyberbullying_items.append(item)

    non_cyberbullying_items = []
    for item in raw_non_cyberbullying_items:
        lookup_label = training_lookup.get(clean_text(item))
        if lookup_label is not None and int(lookup_label) == 0:
            if item not in non_cyberbullying_items:
                non_cyberbullying_items.append(item)

    similar_items = get_similar_cyberbullying_keywords(
        cyberbullying_items,
        categories=category_items,
        limit=8,
    )

    context_indicator = get_context_indicator(
        message_value,
        cyberbullying_items,
        prediction_value,
    )

    if result_number is not None:
        st.markdown(f"### Analysis {result_number}")

    if prediction_value == "Cyberbullying":
        st.error("🔴 Analysis Result: Cyberbullying")
    else:
        st.success("✅ Analysis Result: Non-Cyberbullying")

    with st.container(border=True):
        # Show exactly which user-entered message this result belongs to.
        st.markdown("**Message Analyzed**")
        highlighted_message = highlight_detected_keywords(
            message_value,
            cyberbullying_items + non_cyberbullying_items,
        )
        st.markdown(
            f'<div class="cg-analysis-sentence">{highlighted_message}</div>',
            unsafe_allow_html=True,
        )

        # Probability remains available internally in result["Confidence"] and
        # is NOT changed; it is simply not displayed on the analysis screen.
        st.markdown("**Classification**")
        st.write(prediction_value or "Unknown")

        keyword_col, non_keyword_col = st.columns(2, gap="small")

        with keyword_col:
            with st.container(border=True):
                st.markdown("**🔎 Detected Cyberbullying Keyword(s)**")
                if cyberbullying_items:
                    st.markdown(
                        " ".join(
                            f'<span class="cg-keyword-pill">{escape(item)}</span>'
                            for item in cyberbullying_items
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("None identified")

        with non_keyword_col:
            with st.container(border=True):
                st.markdown("**✅ Detected Non-Cyberbullying Keyword(s)**")
                if non_cyberbullying_items:
                    st.markdown(
                        " ".join(
                            f'<span class="cg-keyword-pill">{escape(item)}</span>'
                            for item in non_cyberbullying_items
                        ),
                        unsafe_allow_html=True,
                    )
                else:
                    st.caption("None identified")

        # ---------------------------------------------------------
        # DISPLAY-ONLY KEYWORD DETECTION BREAKDOWN
        # ---------------------------------------------------------
        keyword_breakdown = calculate_keyword_detection_breakdown(
            message_value,
            cyberbullying_items,
            non_cyberbullying_items,
        )

        if keyword_breakdown["total_words"] > 0:
            with st.container(border=True):
                st.markdown("**📊 Keyword Detection Breakdown**")

                cb_count = keyword_breakdown["cyberbullying_words"]
                non_cb_count = keyword_breakdown["non_cyberbullying_words"]
                other_count = keyword_breakdown["other_words"]
                total_count = keyword_breakdown["total_words"]
                cb_percentage = keyword_breakdown["cyberbullying_percentage"]

                non_cb_percentage = keyword_breakdown[
                    "non_cyberbullying_percentage"
                ]
                other_percentage = keyword_breakdown[
                    "other_percentage"
                ]

                summary_col1, summary_col2, summary_col3 = st.columns(3)

                with summary_col1:
                    st.metric(
                        "Cyberbullying Keywords (Unique)",
                        f"{cb_count}/{total_count}",
                        f"{cb_percentage:.1f}%",
                        delta_color="off",
                    )

                with summary_col2:
                    st.metric(
                        "Non-Cyberbullying Keywords (Unique)",
                        f"{non_cb_count}/{total_count}",
                        f"{non_cb_percentage:.1f}%",
                        delta_color="off",
                    )

                with summary_col3:
                    st.metric(
                        "Other / Unmatched Words (Unique)",
                        f"{other_count}/{total_count}",
                        f"{other_percentage:.1f}%",
                        delta_color="off",
                    )

                chart_labels = []
                chart_values = []

                if cb_count > 0:
                    chart_labels.append("Cyberbullying keyword presence")
                    chart_values.append(cb_count)

                if non_cb_count > 0:
                    chart_labels.append("Non-Cyberbullying keyword presence")
                    chart_values.append(non_cb_count)

                if other_count > 0:
                    chart_labels.append("Other / unmatched unique words")
                    chart_values.append(other_count)

                if chart_values:
                    keyword_chart_data = pd.DataFrame(
                        {
                            "Keyword Group": chart_labels,
                            "Words": chart_values,
                        }
                    )
                    keyword_chart = px.pie(
                        keyword_chart_data,
                        names="Keyword Group",
                        values="Words",
                        hole=0.62,
                        color="Keyword Group",
                        color_discrete_map={
                            "Cyberbullying keyword presence": "#7b55c7",
                            "Non-Cyberbullying keyword presence": "#63a889",
                            "Other / unmatched unique words": "#d9d5df",
                        },
                    )
                    keyword_chart.update_traces(
                        textinfo="percent+label",
                        hovertemplate="%{label}: %{value} unique word(s) (%{percent})<extra></extra>",
                    )
                    keyword_chart.update_layout(
                        height=285,
                        margin=dict(l=10, r=10, t=10, b=10),
                        showlegend=True,
                        legend=dict(
                            orientation="h",
                            yanchor="top",
                            y=-0.05,
                            xanchor="center",
                            x=0.5,
                        ),
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                    )
                    keyword_chart.add_annotation(
                        text=f"{total_count}<br>unique words",
                        x=0.5,
                        y=0.5,
                        font=dict(size=15, color="#4f347e"),
                        showarrow=False,
                    )
                    # Each result in a batch needs a unique Streamlit element key.
                    # This is UI-only and does not affect any detection/classification rule.
                    chart_result_key = (
                        str(result_number)
                        if result_number is not None
                        else str(abs(hash(str(message_value))))
                    )
                    st.plotly_chart(
                        keyword_chart,
                        width='stretch',
                        config={"displayModeBar": False},
                        key=f"keyword_detection_breakdown_{chart_result_key}",
                    )

                detected_summary = []
                if cyberbullying_items:
                    detected_summary.append(
                        "CB: " + ", ".join(cyberbullying_items)
                    )
                if non_cyberbullying_items:
                    detected_summary.append(
                        "Non-CB: " + ", ".join(non_cyberbullying_items)
                    )
                if detected_summary:
                    st.caption("Detected — " + " | ".join(detected_summary))

                st.caption(
                    "This breakdown shows the proportion of unique analysed words "
                    "that matched trained Cyberbullying keywords, trained "
                    "Non-Cyberbullying keywords, or no trained keyword. "
                    "Repeated occurrences of the same word are counted once. "
                    "It is an explainability visual only and does not represent "
                    "model confidence, classification probability, or severity."
                )

        with st.container(border=True):
            st.markdown("**🔗 Similar / Related Cyberbullying Word(s)**")
            if similar_items:
                st.markdown(
                    " ".join(
                        f'<span class="cg-similar-keyword-pill">{escape(item)}</span>'
                        for item in similar_items
                    ),
                    unsafe_allow_html=True,
                )
            else:
                st.caption("None identified")

        # Risk remains calculated and stored exactly as before.
        # Lecturer requirement: normal users do not need to see it.
        if st.session_state.get("role") == "admin":
            category_col, risk_col = st.columns(2, gap="small")

            with category_col:
                with st.container(border=True):
                    st.markdown("**Cyberbullying Category**")
                    st.write(
                        display_category
                        if prediction_value == "Cyberbullying"
                        else "None"
                    )

            with risk_col:
                with st.container(border=True):
                    st.markdown("**Risk Level**")
                    risk_icon = {
                        "High": "🔴",
                        "Medium": "🟠",
                        "Low": "🟢",
                        "Non-Cyberbullying": "✅",
                        "Unmapped Category": "⚪",
                    }.get(risk_value, "⚪")
                    st.write(f"{risk_icon} {risk_value}")
        else:
            with st.container(border=True):
                st.markdown("**Cyberbullying Category**")
                st.write(
                    display_category
                    if prediction_value == "Cyberbullying"
                    else "None"
                )

        if prediction_value == "Cyberbullying":
            with st.container(border=True):
                st.markdown("**🧭 Context Indicator**")
                st.write(f"**{context_indicator['label']}**")

                context_detail = context_indicator["detail"]
                if st.session_state.get("role") != "admin":
                    context_detail = (
                        context_detail
                        .replace(
                            "This contextual indicator is for awareness only and "
                            "does not change the keyword-based classification or "
                            "research-based risk level.",
                            "This contextual indicator is for awareness only and "
                            "does not change the classification.",
                        )
                        .replace(
                            "This awareness indicator does not override the "
                            "keyword-based classification or its research-based "
                            "risk level.",
                            "This awareness indicator does not override the "
                            "classification.",
                        )
                        .replace(
                            "This is contextual awareness only and does not change "
                            "the locked classification or risk level.",
                            "This is contextual awareness only and does not change "
                            "the classification.",
                        )
                        .replace(
                            "This does not change the locked classification or "
                            "risk level.",
                            "This does not change the classification.",
                        )
                    )

                st.caption(context_detail)

        if show_report and prediction_value == "Cyberbullying":
            st.caption(
                "If this is a real incident, you may report the message "
                "for administrator review."
            )



if dashboard_menu == "User Dashboard":
    render_approved_page_header(
        f"Welcome back, {st.session_state.username}!",
        "Overview of your cyberbullying analyses and recent detections",
        username=st.session_state.username,
        icon="🛡",
    )
    show_monitoring_dashboard(
        get_detection_data(user_only=True),
        admin_view=False
    )


# =========================================================
# ADMIN DASHBOARD
# =========================================================

elif dashboard_menu == "Admin Dashboard":
    if st.session_state.role != "admin":
        st.error("Access denied.")
    else:
        render_approved_page_header(
            "Admin Dashboard",
            "System-wide user, incident, report, and case-management overview",
            username=st.session_state.username,
            icon="🛡",
        )
        show_admin_dashboard()

        st.write("")
        with st.container(border=True):
            st.subheader("📄 System Analysis Report")
            st.caption(
                "Generate and download the complete system-wide PDF report "
                "from System Reports."
            )
            if st.button(
                "Open System Reports / Download PDF",
                width='stretch',
                key="admin_dashboard_reports_button",
            ):
                st.session_state.dashboard_navigation = "System Reports"
                st.session_state.generated_report_pdf = None
                st.session_state.generated_report_filename = None
                st.rerun()


# =========================================================
# MESSAGE ANALYSIS
# =========================================================

elif dashboard_menu == "Analyse Message":

    # Full-width, two-column analysis workspace:
    # left = message input, right = latest analysis/result.
    st.markdown('<div class="cg-analysis-page-marker"></div>', unsafe_allow_html=True)

    render_approved_page_header(
        "Analyze Sentence",
        "Check a sentence for potentially harmful cyberbullying language",
        icon="⌕",
    )

    st.info(
        "CyberGuard AI is an awareness tool for young people. "
        "It highlights research-derived keywords that may be harmful; "
        "a keyword alone does not determine a person's intent or the full context."
    )

    analysis_input_col, analysis_result_col = st.columns(
        [1, 1.12],
        gap="large",
    )

    # -----------------------------------------------------
    # LEFT: MESSAGE INPUT
    # -----------------------------------------------------
    with analysis_input_col:
        with st.container(border=True):
            st.subheader("Enter a Sentence")

            with st.form(
                "analysis_form",
                clear_on_submit=False,
                enter_to_submit=True,
            ):
                message = st.text_area(
                    "Sentence or message",
                    height=300,
                    max_chars=5000,
                    placeholder=(
                        "Example:\n"
                        "You are so ugly and stupid.\n\n"
                        "For multiple messages, enter one sentence per line."
                    ),
                    key="analysis_message",
                )

                st.caption(f"{len(message)} / 5000 characters")
                st.caption(
                    "Each non-empty line is analysed as a separate sentence."
                )
                st.caption("Press Ctrl+Enter or select Analyze Sentence.")

                analyse_button = st.form_submit_button(
                    "🔍 Analyze Sentence",
                    width='stretch',
                )

        # -------------------------------------------------
        # ANALYSIS PROCESSING
        # -------------------------------------------------
        if analyse_button:
            st.session_state.batch_analysis_results = []
            st.session_state.batch_reported_keys = set()

            if model is None or vectorizer is None:
                st.error(
                    "The AI model could not be loaded. Run "
                    "`python train_model.py` and restart the application. "
                    f"Technical detail: {model_load_error}"
                )

            elif get_sentiment_analyser() is None:
                st.error(
                    "The semantic analysis layer is not ready. Stop the app and "
                    "run `..\\venv\\Scripts\\python.exe -c \"import nltk; "
                    "nltk.download('vader_lexicon')\"`, then restart Streamlit."
                )

            elif not message.strip():
                st.warning("Please enter a sentence before analysing.")

            else:
                separate_messages = split_analysis_messages(message)

                if len(separate_messages) > 50:
                    st.warning(
                        "A maximum of 50 sentences can be analysed at one time."
                    )

                else:
                    analysis_results = []
                    rejected_messages = []

                    for separate_message in separate_messages:
                        language_error = english_validation_error(
                            separate_message,
                            vectorizer,
                        )

                        if language_error:
                            rejected_messages.append(
                                {
                                    "Message": separate_message,
                                    "Reason": language_error,
                                }
                            )
                            continue

                        result = classify_message_text(
                            separate_message,
                            model,
                            vectorizer,
                        )
                        result["Time"] = datetime.now().strftime(
                            "%Y-%m-%d %H:%M:%S"
                        )
                        result["Username"] = st.session_state.username

                        add_detection(result)
                        analysis_results.append(result)

                    if analysis_results:
                        st.session_state.logs = get_detections()

                        if len(analysis_results) == 1:
                            st.session_state.last_analysis_result = dict(
                                analysis_results[0]
                            )
                        else:
                            st.session_state.last_analysis_result = None

                        if len(analysis_results) > 1:
                            st.session_state.batch_analysis_results = [
                                dict(result)
                                for result in analysis_results
                            ]

                    if rejected_messages:
                        st.warning(
                            f"{len(rejected_messages)} sentence(s) were not analysed "
                            "because they could not be confirmed as English."
                        )
                        st.dataframe(
                            style_dashboard_dataframe(
                                pd.DataFrame(rejected_messages)
                            ),
                            width='stretch',
                            hide_index=True,
                        )

    # -----------------------------------------------------
    # RIGHT: ANALYSIS RESULTS
    # -----------------------------------------------------
    with analysis_result_col:
        batch_results = st.session_state.get(
            "batch_analysis_results",
            [],
        )

        if batch_results:
            with st.container(border=True):
                st.subheader(f"Analysis Results ({len(batch_results)})")
                st.caption(
                    "Detected keywords are highlighted so you can see which "
                    "parts of the sentence triggered the awareness result."
                )

                for batch_index, batch_result in enumerate(
                    batch_results,
                    start=1,
                ):
                    render_awareness_result(
                        batch_result,
                        result_number=batch_index,
                        show_report=True,
                    )

                    if str(batch_result.get("Prediction", "")) == "Cyberbullying":
                        batch_message = str(
                            batch_result.get("Message", "")
                        )
                        batch_risk = str(
                            batch_result.get(
                                "Risk",
                                "Non-Cyberbullying",
                            )
                        )
                        batch_category = str(
                            batch_result.get("Category", "None")
                        )
                        batch_keywords = str(
                            batch_result.get("Matched Keywords", "")
                        )
                        batch_time = str(
                            batch_result.get("Time", "")
                        )

                        report_key = (
                            f"{batch_index}|{batch_time}|"
                            f"{batch_message}|{batch_risk}"
                        )
                        already_reported = (
                            report_key
                            in st.session_state.batch_reported_keys
                        )

                        if already_reported:
                            st.success("Reported ✓")
                        elif st.button(
                            "🚩 Report Message",
                            key=(
                                f"batch_report_{batch_index}_"
                                f"{abs(hash(report_key))}"
                            ),
                            width='stretch',
                        ):
                            case_id = create_reported_case(
                                {
                                    "Reported By": st.session_state.username,
                                    "Message": batch_message,
                                    "Prediction": "Cyberbullying",
                                    "Risk": batch_risk,
                                    "Category": batch_category,
                                    "Matched Keywords": batch_keywords,
                                    "Confidence": batch_result.get(
                                        "Confidence",
                                        0,
                                    ),
                                    "Date": batch_time,
                                }
                            )
                            st.session_state.batch_reported_keys.add(
                                report_key
                            )
                            st.success(f"Reported as {case_id}")

        elif st.session_state.get("last_analysis_result"):
            single_result = st.session_state.last_analysis_result

            with st.container(border=True):
                st.subheader("Analysis Result")
                st.caption(
                    "Review the detected language, category, risk level, "
                    "and awareness guidance below."
                )

                render_awareness_result(
                    single_result,
                    show_report=False,
                )

                if single_result.get("Prediction") == "Cyberbullying":
                    risk_value = single_result.get(
                        "Risk",
                        "Non-Cyberbullying",
                    )

                    st.caption(
                        "If this is a real incident, you may report the message "
                        "for administrator review."
                    )

                    if st.button(
                        "🚩 Report Message",
                        width='stretch',
                        key="single_report_message",
                    ):
                        case_id = create_reported_case(
                            {
                                "Reported By": st.session_state.username,
                                "Message": single_result.get(
                                    "Message",
                                    "",
                                ),
                                "Prediction": single_result.get(
                                    "Prediction",
                                    "",
                                ),
                                "Risk": risk_value,
                                "Category": single_result.get(
                                    "Category",
                                    "None",
                                ),
                                "Matched Keywords": single_result.get(
                                    "Matched Keywords",
                                    "",
                                ),
                                "Confidence": single_result.get(
                                    "Confidence",
                                    0,
                                ),
                                "Date": single_result.get(
                                    "Time",
                                    "",
                                ),
                            }
                        )
                        st.success(f"Reported as {case_id}")

        else:
            with st.container(border=True):
                st.markdown(
                    '<div class="cg-empty-analysis">'
                    '<div class="cg-empty-analysis-icon">⌕</div>'
                    '<div class="cg-empty-analysis-title">'
                    'Your analysis will appear here'
                    '</div>'
                    '<div class="cg-empty-analysis-copy">'
                    'Enter a sentence on the left and select '
                    '<strong>Analyze Sentence</strong> to view the '
                    'detection result, keywords, category, and awareness '
                    'guidance.'
                    '</div>'
                    '</div>',
                    unsafe_allow_html=True,
                )


def create_analysis_report_pdf(
    history_df,
    username,
    include_user_directory=False,
):
    """Create the user-friendly CyberGuard AI PDF analysis report."""

    pdf_buffer = BytesIO()
    generated_at = datetime.now()
    report_id = f"CB-{generated_at.strftime('%Y%m%d-%H%M%S')}"

    # Risk rules remain fully active internally.
    # Only normal-user PDFs hide risk information.
    show_risk_in_report = bool(include_user_directory)

    class CyberGuardReportTemplate(SimpleDocTemplate):
        """Add PDF bookmarks for the report sections."""

        def beforeDocument(self):
            super().beforeDocument()
            self._bookmark_counter = 0

        def afterFlowable(self, flowable):
            if not isinstance(flowable, Paragraph):
                return

            heading_levels = {
                "ReportSection": 0,
                "ReportUserSection": 1,
            }
            style_name = getattr(flowable.style, "name", "")
            if style_name not in heading_levels:
                return

            heading_text = flowable.getPlainText()

            # PDF directory only: do not add "Detection Results" headings
            # to the User Directory / bookmarks. The actual Detection Results
            # sections in each user's report remain unchanged.
            if heading_text.strip() == "Detection Results":
                return

            if style_name == "ReportUserSection":
                heading_text = heading_text.removeprefix("User: ").strip()
            heading_level = heading_levels[style_name]

            self._bookmark_counter += 1
            bookmark_key = f"report_heading_{self._bookmark_counter}"
            self.canv.bookmarkPage(bookmark_key)
            self.canv.addOutlineEntry(
                heading_text,
                bookmark_key,
                level=heading_level,
                closed=False,
            )

            # TableOfContents entries become clickable when the document is
            # generated with multiBuild().
            self.notify(
                "TOCEntry",
                (
                    heading_level,
                    heading_text,
                    self.page,
                    bookmark_key,
                ),
            )

    # Keep the approved A4 landscape page size and margins unchanged.
    document = CyberGuardReportTemplate(
        pdf_buffer,
        pagesize=landscape(A4),
        leftMargin=15 * mm,
        rightMargin=15 * mm,
        topMargin=18 * mm,
        bottomMargin=16 * mm,
        title="Cyberbullying Detection Report",
        author="CyberGuard AI",
    )

    # PDF-only visual palette.
    # Keep the application UI unchanged; the PDF uses a professional navy theme.
    purple = colors.HexColor("#17365D")
    purple_dark = colors.HexColor("#102A43")
    purple_soft = colors.HexColor("#EAF0F7")
    purple_border = colors.HexColor("#B8C7D9")
    text_colour = colors.HexColor("#243447")
    muted = colors.HexColor("#5F6B7A")
    high_colour = colors.HexColor("#B4233C")
    medium_colour = colors.HexColor("#A36A00")
    low_colour = colors.HexColor("#2F7D61")

    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportCoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=29,
            textColor=purple_dark,
            alignment=TA_CENTER,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportCoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            textColor=muted,
            alignment=TA_CENTER,
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=purple_dark,
            spaceBefore=3,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportUserSection",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=purple_dark,
            spaceBefore=4,
            spaceAfter=7,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=text_colour,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSmall",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.2,
            leading=9,
            textColor=text_colour,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportTableHeader",
            parent=styles["ReportSmall"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=9,
            textColor=colors.white,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportNote",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=muted,
            backColor=colors.HexColor("#F8F6FF"),
            borderColor=purple_border,
            borderWidth=0.5,
            borderPadding=7,
            spaceBefore=5,
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSentence",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=9.5,
            textColor=text_colour,
            alignment=TA_CENTER,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportAwareness",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=text_colour,
        )
    )

    def normalise_text(value):
        if value is None or pd.isna(value):
            return ""
        return " ".join(str(value).split())

    def paragraph(value, style_name="ReportBody"):
        clean_value = normalise_text(value)
        return Paragraph(
            escape(clean_value) if clean_value else "-",
            styles[style_name],
        )


    def table_style(header_background=purple):
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), header_background),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.45, purple_border),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [
                colors.white,
                colors.HexColor("#FBF9FF"),
            ]),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ])

    def highlight_keywords(sentence, keyword_text):
        """Highlight matched keywords while preserving the original sentence."""
        sentence = normalise_text(sentence)
        keywords = [
            item.strip()
            for item in str(keyword_text or "").split(",")
            if item.strip()
        ]
        if not sentence:
            return "-"
        if not keywords:
            return escape(sentence)

        # Match longer phrases first so multi-word keywords are highlighted cleanly.
        keywords = sorted(set(keywords), key=len, reverse=True)
        pattern = re.compile(
            r"(" + "|".join(re.escape(keyword) for keyword in keywords) + r")",
            flags=re.IGNORECASE,
        )
        parts = []
        last_end = 0
        for match in pattern.finditer(sentence):
            parts.append(escape(sentence[last_end:match.start()]))
            parts.append(
                '<font color="#17365D"><b>'
                f'{escape(match.group(0))}'
                "</b></font>"
            )
            last_end = match.end()
        parts.append(escape(sentence[last_end:]))
        return "".join(parts)

    # Include all successful detections in the PDF report, including single-word analyses.
    report_df = history_df.copy()
    total = len(report_df)
    cyberbullying = (
        int((report_df["Prediction"] == "Cyberbullying").sum())
        if "Prediction" in report_df.columns else 0
    )
    non_cyberbullying = (
        int((report_df["Prediction"] == "Non-Cyberbullying").sum())
        if "Prediction" in report_df.columns else total - cyberbullying
    )
    high_risk = (
        int((report_df["Risk"] == "High").sum())
        if "Risk" in report_df.columns else 0
    )
    medium_risk = (
        int((report_df["Risk"] == "Medium").sum())
        if "Risk" in report_df.columns else 0
    )
    low_risk = (
        int((report_df["Risk"] == "Low").sum())
        if "Risk" in report_df.columns else 0
    )

    content = []

    # ---------------------------------------------------------
    # 1. REPORT HEADER / SUMMARY
    # ---------------------------------------------------------
    content.append(Spacer(1, 7 * mm))
    content.append(Paragraph(
        "CyberGuard AI",
        styles["ReportCoverTitle"],
    ))
    content.append(Paragraph(
        "Cyberbullying Detection Report",
        styles["ReportCoverSubtitle"],
    ))
    content.append(HRFlowable(
        width="72%",
        thickness=1.2,
        color=purple,
        spaceBefore=1,
        spaceAfter=10,
        hAlign="CENTER",
    ))

    report_info = [
        [paragraph("Generated For", "ReportSmall"),
         paragraph(username, "ReportSmall"),
         paragraph("Report ID", "ReportSmall"),
         paragraph(report_id, "ReportSmall")],
        [paragraph("Generated Date", "ReportSmall"),
         paragraph(generated_at.strftime("%d %B %Y, %H:%M:%S"), "ReportSmall"),
         paragraph("Total Analyses", "ReportSmall"),
         paragraph(total, "ReportSmall")],
    ]
    report_info_table = Table(
        report_info,
        colWidths=[30 * mm, 72 * mm, 30 * mm, 72 * mm],
    )
    report_info_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), purple_soft),
        ("BACKGROUND", (2, 0), (2, -1), purple_soft),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("TEXTCOLOR", (0, 0), (-1, -1), text_colour),
        ("GRID", (0, 0), (-1, -1), 0.45, purple_border),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    content.append(report_info_table)
    content.append(Spacer(1, 7 * mm))

    content.append(Paragraph("Analysis Summary", styles["ReportSection"]))
    if show_risk_in_report:
        summary_data = [
            [paragraph("Total Analyses", "ReportTableHeader"),
             paragraph("Cyberbullying", "ReportTableHeader"),
             paragraph("Non-Cyberbullying", "ReportTableHeader"),
             paragraph("High Risk", "ReportTableHeader"),
             paragraph("Medium Risk", "ReportTableHeader"),
             paragraph("Low Risk", "ReportTableHeader")],
            [paragraph(total, "ReportBody"),
             paragraph(cyberbullying, "ReportBody"),
             paragraph(non_cyberbullying, "ReportBody"),
             paragraph(high_risk, "ReportBody"),
             paragraph(medium_risk, "ReportBody"),
             paragraph(low_risk, "ReportBody")],
        ]
        summary_widths = [
            35 * mm,
            35 * mm,
            40 * mm,
            30 * mm,
            35 * mm,
            30 * mm,
        ]
    else:
        summary_data = [
            [paragraph("Total Analyses", "ReportTableHeader"),
             paragraph("Cyberbullying", "ReportTableHeader"),
             paragraph("Non-Cyberbullying", "ReportTableHeader")],
            [paragraph(total, "ReportBody"),
             paragraph(cyberbullying, "ReportBody"),
             paragraph(non_cyberbullying, "ReportBody")],
        ]
        summary_widths = [
            65 * mm,
            70 * mm,
            70 * mm,
        ]

    summary_table = Table(
        summary_data,
        colWidths=summary_widths,
    )
    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), purple),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FBF9FF")),
        ("GRID", (0, 0), (-1, -1), 0.45, purple_border),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 12),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ]))
    content.append(summary_table)
    content.append(Spacer(1, 6 * mm))
    content.append(Paragraph(
        (
            "This report is intended to support awareness and self-checking. "
            "A detected keyword or risk level should be considered together with "
            "the full context of the message."
            if show_risk_in_report
            else
            "This report is intended to support awareness and self-checking. "
            "Detected keyword evidence should be considered together with the "
            "full context of the message."
        ),
        styles["ReportNote"],
    ))

    # ---------------------------------------------------------
    # 2. DETECTION RESULTS
    # ---------------------------------------------------------

    def build_detection_results_table(section_df, include_risk):
        """Build one detection table without changing any analysis rule."""
        if include_risk:
            results_data = [[
                paragraph("Analyse Sentence", "ReportTableHeader"),
                paragraph("Detected Cyberbullying Keyword(s)", "ReportTableHeader"),
                paragraph("Detected Non-Cyberbullying Keyword(s)", "ReportTableHeader"),
                paragraph("Similar / Related Cyberbullying Word(s)", "ReportTableHeader"),
                paragraph("Category", "ReportTableHeader"),
                paragraph("Risk Level", "ReportTableHeader"),
            ]]
        else:
            results_data = [[
                paragraph("Analyse Sentence", "ReportTableHeader"),
                paragraph("Detected Cyberbullying Keyword(s)", "ReportTableHeader"),
                paragraph("Detected Non-Cyberbullying Keyword(s)", "ReportTableHeader"),
                paragraph("Similar / Related Cyberbullying Word(s)", "ReportTableHeader"),
                paragraph("Category", "ReportTableHeader"),
                paragraph("Context Indicator", "ReportTableHeader"),
            ]]

        result_risks = []

        def split_table_text(value, max_chars=180):
            """Keep each analysis as ONE table row.

            The previous version split a long message into continuation rows.
            That made one user analysis look like multiple analyses in the PDF
            and could also create very tall ReportLab table rows.  For the PDF,
            long text is therefore kept in one cell and safely shortened with an
            ellipsis when it exceeds the display limit.
            """
            text = normalise_text(value)
            if not text:
                return ["-"]

            if len(text) <= max_chars:
                return [text]

            # Prefer cutting at a word boundary so the PDF remains readable.
            shortened = text[:max_chars].rsplit(" ", 1)[0].rstrip()
            if not shortened:
                shortened = text[:max_chars].rstrip()
            return [shortened + " ..."]

        for _, row in section_df.iterrows():
            message = normalise_text(row.get("Message", ""))
            prediction = normalise_text(row.get("Prediction", ""))
            risk = normalise_text(row.get("Risk", "Low")) or "Low"

            category_value = normalise_text(row.get("Category", "None")) or "None"
            category_items = [
                item.strip()
                for item in category_value.split(",")
                if item.strip() and item.strip().lower() != "positive"
            ]
            category = ", ".join(category_items) if category_items else "None"

            cyber_text = normalise_text(
                row.get("Cyberbullying Keywords", "")
            )
            non_cyber_text = normalise_text(
                row.get("Non-Cyberbullying Keywords", "")
            )

            # Older stored rows only have Matched Keywords. Reconstruct the two
            # display columns using the existing training lookup only.
            if not cyber_text and not non_cyber_text:
                legacy_keywords = [
                    item.strip()
                    for item in normalise_text(
                        row.get("Matched Keywords", "")
                    ).split(",")
                    if item.strip()
                ]
                cyber_items = []
                non_cyber_items = []

                for item in legacy_keywords:
                    lookup_label = training_lookup.get(clean_text(item))
                    if lookup_label is not None and int(lookup_label) == 1:
                        if item not in cyber_items:
                            cyber_items.append(item)
                    elif lookup_label is not None and int(lookup_label) == 0:
                        if item not in non_cyber_items:
                            non_cyber_items.append(item)

                cyber_text = ", ".join(cyber_items)
                non_cyber_text = ", ".join(non_cyber_items)

            cyber_items = [
                item.strip()
                for item in cyber_text.split(",")
                if item.strip()
            ]

            similar_items = get_similar_cyberbullying_keywords(
                cyber_items,
                categories=category_items,
                limit=8,
            )
            similar_text = ", ".join(similar_items)

            context_indicator = get_context_indicator(
                message,
                cyber_items,
                prediction,
            )
            context_text = context_indicator["label"]

            all_detected_keywords = ", ".join(
                cyber_items
                + [
                    item.strip()
                    for item in non_cyber_text.split(",")
                    if item.strip()
                ]
            )

            # IMPORTANT: one analysis must always remain ONE table row.
            # Long messages are shortened only for PDF display; they are not
            # split into extra rows that could be mistaken for extra analyses.
            message_chunks = split_table_text(message, max_chars=1000)
            cyber_chunks = split_table_text(
                cyber_text or "None identified", max_chars=110
            )
            non_cyber_chunks = split_table_text(
                non_cyber_text or "None identified", max_chars=110
            )
            similar_display = (
                "N/A"
                if prediction != "Cyberbullying"
                else (similar_text or "None identified")
            )
            similar_chunks = split_table_text(similar_display, max_chars=130)
            category_chunks = split_table_text(category, max_chars=90)
            final_display = (
                risk
                if include_risk
                else (
                    context_text
                    if prediction == "Cyberbullying"
                    else "Not applicable"
                )
            )
            final_chunks = split_table_text(final_display, max_chars=100)

            # All display fields are intentionally one chunk, so one source
            # analysis produces exactly one visible result row.
            row_count = 1

            for chunk_index in range(row_count):
                result_row = [
                    Paragraph(
                        highlight_keywords(
                            message_chunks[chunk_index]
                            if chunk_index < len(message_chunks)
                            else "",
                            all_detected_keywords,
                        ),
                        styles["ReportSentence"],
                    ),
                    paragraph(
                        cyber_chunks[chunk_index]
                        if chunk_index < len(cyber_chunks)
                        else "",
                        "ReportSmall",
                    ),
                    paragraph(
                        non_cyber_chunks[chunk_index]
                        if chunk_index < len(non_cyber_chunks)
                        else "",
                        "ReportSmall",
                    ),
                    paragraph(
                        similar_chunks[chunk_index]
                        if chunk_index < len(similar_chunks)
                        else "",
                        "ReportSmall",
                    ),
                    paragraph(
                        category_chunks[chunk_index]
                        if chunk_index < len(category_chunks)
                        else "",
                        "ReportSmall",
                    ),
                ]

                if include_risk:
                    result_row.append(
                        paragraph(
                            final_chunks[chunk_index]
                            if chunk_index < len(final_chunks)
                            else "",
                            "ReportSmall",
                        )
                    )
                else:
                    result_row.append(
                        paragraph(
                            final_chunks[chunk_index]
                            if chunk_index < len(final_chunks)
                            else "",
                            "ReportSmall",
                        )
                    )

                results_data.append(result_row)
                result_risks.append(risk)

        if include_risk:
            result_column_widths = [
                58 * mm,
                40 * mm,
                40 * mm,
                47 * mm,
                34 * mm,
                36 * mm,
            ]
        else:
            result_column_widths = [
                52 * mm,
                37 * mm,
                37 * mm,
                40 * mm,
                32 * mm,
                57 * mm,
            ]

        results_table = Table(
            results_data,
            colWidths=result_column_widths,
            repeatRows=1,
            splitByRow=1,
            hAlign="CENTER",
        )
        results_style = table_style()
        results_style.add("ALIGN", (0, 1), (-1, -1), "CENTER")
        results_style.add("VALIGN", (0, 1), (-1, -1), "MIDDLE")

        if include_risk:
            for row_number, risk in enumerate(result_risks, start=1):
                risk_colour = {
                    "High": high_colour,
                    "Medium": medium_colour,
                    "Low": low_colour,
                    "Non-Cyberbullying": low_colour,
                }.get(risk, muted)
                results_style.add(
                    "TEXTCOLOR", (5, row_number), (5, row_number), risk_colour
                )
                results_style.add(
                    "FONTNAME", (5, row_number), (5, row_number), "Helvetica-Bold"
                )

        results_table.setStyle(results_style)
        return results_table


    def build_user_risk_chart(user_df):
        """Create the admin-only centered High/Medium/Low vertical bar chart.

        The bars are drawn directly with ReportLab Rect objects so their
        individual colours cannot be overridden by a chart theme.
        """
        counts = [
            int((user_df["Risk"] == "High").sum())
            if "Risk" in user_df.columns else 0,
            int((user_df["Risk"] == "Medium").sum())
            if "Risk" in user_df.columns else 0,
            int((user_df["Risk"] == "Low").sum())
            if "Risk" in user_df.columns else 0,
        ]

        # Bright, explicit colours requested for the PDF report.
        chart_high = colors.HexColor("#FF3B30")
        chart_medium = colors.HexColor("#FFD60A")
        chart_low = colors.HexColor("#34C759")
        label_colour = colors.HexColor("#243447")
        grid_colour = colors.HexColor("#D8E0E8")

        drawing_width = 150 * mm
        drawing_height = 68 * mm
        drawing = Drawing(drawing_width, drawing_height)
        drawing.hAlign = "CENTER"

        title_y = drawing_height - 8 * mm
        baseline_y = 14 * mm
        chart_top_y = drawing_height - 18 * mm
        max_count = max(counts) if counts else 0
        scale_max = max(1, max_count)

        # Center the three bars as a group.
        bar_width = 22 * mm
        gap = 15 * mm
        group_width = (3 * bar_width) + (2 * gap)
        group_start_x = (drawing_width - group_width) / 2

        # Title.
        drawing.add(String(
            drawing_width / 2,
            title_y,
            "Risk Distribution",
            fontName="Helvetica-Bold",
            fontSize=10,
            fillColor=purple_dark,
            textAnchor="middle",
        ))

        # Baseline.
        drawing.add(Line(
            group_start_x - 8 * mm,
            baseline_y,
            group_start_x + group_width + 8 * mm,
            baseline_y,
            strokeColor=grid_colour,
            strokeWidth=0.8,
        ))

        bar_colours = [chart_high, chart_medium, chart_low]
        labels = ["High", "Medium", "Low"]

        available_height = chart_top_y - baseline_y

        for index, (count, label, bar_colour) in enumerate(
            zip(counts, labels, bar_colours)
        ):
            x = group_start_x + index * (bar_width + gap)

            # Keep zero-value categories visible as a small baseline marker.
            bar_height = (
                available_height * (count / scale_max)
                if count > 0 else 1.2 * mm
            )

            drawing.add(Rect(
                x,
                baseline_y,
                bar_width,
                bar_height,
                fillColor=bar_colour,
                strokeColor=bar_colour,
                strokeWidth=0,
            ))

            # Value above each bar.
            drawing.add(String(
                x + bar_width / 2,
                baseline_y + bar_height + 2.2 * mm,
                str(count),
                fontName="Helvetica-Bold",
                fontSize=9,
                fillColor=label_colour,
                textAnchor="middle",
            ))

            # Category directly below each bar.
            drawing.add(String(
                x + bar_width / 2,
                baseline_y - 5.2 * mm,
                label,
                fontName="Helvetica-Bold",
                fontSize=8.5,
                fillColor=label_colour,
                textAnchor="middle",
            ))

        return drawing



    if show_risk_in_report and "Username" in report_df.columns:
        # -----------------------------------------------------
        # ADMIN REPORT - DIRECTORY + ONE SECTION PER USER
        # -----------------------------------------------------
        content.append(Paragraph("User Directory", styles["ReportSection"]))
        toc = TableOfContents()
        toc.levelStyles = [
            ParagraphStyle(
                name="TOCLevel0",
                parent=styles["ReportBody"],
                fontName="Helvetica-Bold",
                fontSize=9,
                leading=12,
                leftIndent=0,
                textColor=purple_dark,
                spaceBefore=3,
            ),
            ParagraphStyle(
                name="TOCLevel1",
                parent=styles["ReportBody"],
                fontName="Helvetica",
                fontSize=9,
                leading=12,
                leftIndent=14,
                firstLineIndent=0,
                textColor=purple,
            ),
        ]
        content.append(toc)

        # Keep username order predictable.
        user_names = sorted(
            [
                str(value)
                for value in report_df["Username"].dropna().unique().tolist()
                if str(value).strip()
            ],
            key=lambda value: value.lower(),
        )

        for user_index, user_name in enumerate(user_names):
            user_df = report_df[
                report_df["Username"].astype(str) == user_name
            ].copy()

            content.append(PageBreak())
            content.append(Paragraph(
                f"User: {escape(user_name)}",
                styles["ReportUserSection"],
            ))

            user_total = len(user_df)
            user_cb = (
                int((user_df["Prediction"] == "Cyberbullying").sum())
                if "Prediction" in user_df.columns else 0
            )
            user_non_cb = (
                int((user_df["Prediction"] == "Non-Cyberbullying").sum())
                if "Prediction" in user_df.columns else user_total - user_cb
            )
            user_high = (
                int((user_df["Risk"] == "High").sum())
                if "Risk" in user_df.columns else 0
            )
            user_medium = (
                int((user_df["Risk"] == "Medium").sum())
                if "Risk" in user_df.columns else 0
            )
            user_low = (
                int((user_df["Risk"] == "Low").sum())
                if "Risk" in user_df.columns else 0
            )

            user_summary = [
                [
                    paragraph("Total Analyses", "ReportTableHeader"),
                    paragraph("Cyberbullying", "ReportTableHeader"),
                    paragraph("Non-Cyberbullying", "ReportTableHeader"),
                    paragraph("High", "ReportTableHeader"),
                    paragraph("Medium", "ReportTableHeader"),
                    paragraph("Low", "ReportTableHeader"),
                ],
                [
                    paragraph(user_total, "ReportBody"),
                    paragraph(user_cb, "ReportBody"),
                    paragraph(user_non_cb, "ReportBody"),
                    paragraph(user_high, "ReportBody"),
                    paragraph(user_medium, "ReportBody"),
                    paragraph(user_low, "ReportBody"),
                ],
            ]
            user_summary_table = Table(
                user_summary,
                colWidths=[
                    37 * mm,
                    37 * mm,
                    42 * mm,
                    28 * mm,
                    32 * mm,
                    28 * mm,
                ],
            )
            user_summary_table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), purple),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#FBF9FF")),
                ("GRID", (0, 0), (-1, -1), 0.45, purple_border),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]))
            content.append(user_summary_table)
            content.append(Spacer(1, 4 * mm))
            content.append(build_user_risk_chart(user_df))
            content.append(Spacer(1, 8 * mm))
            content.append(Paragraph(
                "Detection Results",
                styles["ReportSection"],
            ))
            content.append(build_detection_results_table(
                user_df,
                include_risk=True,
            ))

    else:
        # -----------------------------------------------------
        # NORMAL USER REPORT - existing single-user layout
        # -----------------------------------------------------
        content.append(Paragraph("Detection Results", styles["ReportSection"]))
        content.append(Paragraph(
            "The table below presents the complete keyword evidence recorded by "
            "CyberGuard AI, including cyberbullying keywords, non-cyberbullying "
            "keywords, similar or related WordNet terms, category, and context "
            "indicator.",
            styles["ReportBody"],
        ))
        content.append(build_detection_results_table(
            report_df,
            include_risk=False,
        ))

    def draw_first_page(canvas, doc):
        page_width, page_height = landscape(A4)
        canvas.saveState()
        canvas.setFillColor(purple)
        canvas.rect(
            0,
            page_height - 7 * mm,
            page_width,
            7 * mm,
            fill=1,
            stroke=0,
        )
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawCentredString(
            page_width / 2,
            7 * mm,
            "Generated by CyberGuard AI - Cyberbullying Detection Report",
        )
        canvas.restoreState()

    def draw_later_pages(canvas, doc):
        page_width, page_height = landscape(A4)
        canvas.saveState()
        canvas.setStrokeColor(purple_border)
        canvas.setLineWidth(0.5)
        canvas.line(
            15 * mm,
            page_height - 11 * mm,
            page_width - 15 * mm,
            page_height - 11 * mm,
        )
        canvas.setFillColor(purple_dark)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(
            15 * mm,
            page_height - 8 * mm,
            "Cyberbullying Detection Report",
        )
        canvas.setFillColor(muted)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(
            page_width - 15 * mm,
            page_height - 8 * mm,
            report_id,
        )
        canvas.line(
            15 * mm,
            10 * mm,
            page_width - 15 * mm,
            10 * mm,
        )
        canvas.drawString(15 * mm, 6 * mm, "CyberGuard AI")
        canvas.drawRightString(
            page_width - 15 * mm,
            6 * mm,
            f"Page {doc.page}",
        )
        canvas.restoreState()

    document.multiBuild(
        content,
        onFirstPage=draw_first_page,
        onLaterPages=draw_later_pages,
    )

    pdf_buffer.seek(0)
    return pdf_buffer.getvalue(), report_id


# SAVE GENERATED PDF REPORT
# =========================================================

def save_generated_report_file(
    pdf_data,
    report_id,
    report_owner,
    report_filename,
    total_analyses,
    report_role,
    username,
):
    """Save a generated PDF report to the configured role-based folder.

    The download button already provides the PDF to the browser. This
    callback creates the additional local copy shown on the Reports page.
    It also attempts to record the report in the database when the imported
    record_generated_report() function supports compatible parameters.
    """
    try:
        export_directory = get_export_directory(
            "pdf",
            report_role,
            username,
        )
        export_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        output_path = export_directory / report_filename

        with open(output_path, "wb") as pdf_file:
            pdf_file.write(pdf_data)

        # Record metadata when the database function exposes compatible
        # parameter names. The PDF itself is already safely saved even if
        # database metadata recording is not supported by an older schema.
        try:
            import inspect

            signature = inspect.signature(record_generated_report)
            parameter_names = set(signature.parameters)

            candidate_values = {
                "report_id": report_id,
                "username": username,
                "report_owner": report_owner,
                "owner": report_owner,
                "filename": report_filename,
                "file_name": report_filename,
                "report_filename": report_filename,
                "report_type": "PDF",
                "type": "PDF",
                "total_analyses": total_analyses,
                "analysis_count": total_analyses,
                "file_path": str(output_path),
                "path": str(output_path),
            }

            compatible_kwargs = {
                key: value
                for key, value in candidate_values.items()
                if key in parameter_names
            }

            required_parameters = [
                parameter
                for parameter, parameter_info in signature.parameters.items()
                if (
                    parameter_info.default
                    is inspect.Parameter.empty
                    and parameter_info.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                )
            ]

            # Only call the database function automatically when every
            # required argument can be supplied by the values above.
            if all(
                parameter in compatible_kwargs
                for parameter in required_parameters
            ):
                record_generated_report(
                    **compatible_kwargs
                )

        except Exception:
            # Saving the PDF is the primary operation. Older database
            # versions should not prevent the user from downloading/saving
            # the report.
            pass

        st.success(
            f"Report {report_id} saved successfully."
        )

    except Exception as error:
        st.error(
            f"Unable to save the PDF report: {error}"
        )


# DETECTION HISTORY
# =========================================================

if dashboard_menu in {
    "My Detection History",
    "System Detection History",
}:

    st.title(
        "📋 System Detection History"
        if st.session_state.role == "admin"
        else "📋 My Detection History"
    )

    if not st.session_state.logs:

        st.info(
            "No detection history is available."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.logs
        )

        # Show all successful detections in history, including single-word analyses.
        history_df = history_df.copy()

        if st.session_state.role != "admin":
            if "Username" in history_df.columns:
                history_df = history_df[
                    history_df["Username"]
                    == st.session_state.username
                ]

        if history_df.empty:
            st.info("No detection history is available.")
            st.stop()

        # Most recent analysis must always appear first for both user and admin.
        if "Time" in history_df.columns:
            history_df["_SortTime"] = pd.to_datetime(
                history_df["Time"],
                errors="coerce",
            )
            history_df = history_df.sort_values(
                by="_SortTime",
                ascending=False,
                kind="stable",
                na_position="last",
            ).drop(columns=["_SortTime"])

        # Detection logs store the combined matched-keyword field. Split it back
        # into the trained Cyberbullying / Non-Cyberbullying evidence for display
        # only. This does NOT rerun or change classification.
        def split_history_keyword_evidence(value):
            cb_items = []
            non_cb_items = []

            for item in str(value or "").split(","):
                keyword = item.strip()
                if not keyword:
                    continue

                lookup_label = training_lookup.get(
                    clean_text(keyword)
                )

                if lookup_label is not None and int(lookup_label) == 1:
                    if keyword not in cb_items:
                        cb_items.append(keyword)
                elif lookup_label is not None and int(lookup_label) == 0:
                    if keyword not in non_cb_items:
                        non_cb_items.append(keyword)

            return (
                ", ".join(cb_items) if cb_items else "None identified",
                ", ".join(non_cb_items) if non_cb_items else "None identified",
            )

        if "Matched Keywords" in history_df.columns:
            history_keyword_split = history_df["Matched Keywords"].apply(
                split_history_keyword_evidence
            )
            history_df["Detected Cyberbullying Keyword(s)"] = (
                history_keyword_split.apply(lambda values: values[0])
            )
            history_df["Detected Non-Cyberbullying Keyword(s)"] = (
                history_keyword_split.apply(lambda values: values[1])
            )
        else:
            history_df["Detected Cyberbullying Keyword(s)"] = "None identified"
            history_df["Detected Non-Cyberbullying Keyword(s)"] = "None identified"

        # Friendly column names requested for the two role-specific views.
        history_df = history_df.rename(
            columns={
                "Message": "Analysed Sentence",
                "Risk": "Risk Level",
            }
        )

        if st.session_state.role == "admin":
            # ADMIN:
            # Time | Username | Analysed Sentence | Category |
            # Detected CB | Detected Non-CB | Risk Level
            display_columns = [
                "Time",
                "Username",
                "Analysed Sentence",
                "Category",
                "Detected Cyberbullying Keyword(s)",
                "Detected Non-Cyberbullying Keyword(s)",
                "Risk Level",
            ]
        else:
            # USER:
            # Time | Analysed Sentence | Category |
            # Detected CB | Detected Non-CB
            display_columns = [
                "Time",
                "Analysed Sentence",
                "Category",
                "Detected Cyberbullying Keyword(s)",
                "Detected Non-Cyberbullying Keyword(s)",
            ]

        display_columns = [
            column
            for column in display_columns
            if column in history_df.columns
        ]

        display_history_df = history_df[display_columns].copy()

        st.dataframe(
            style_dashboard_dataframe(display_history_df),
            width='stretch',
            hide_index=True,
        )

        st.caption(
            "Detection history is retained in the system. "
            "Use the PDF report page when a downloadable report is required."
        )

        if st.session_state.role == "admin":

            if st.button(
                "🗑️ Clear All Detection Logs"
            ):
                clear_detections()
                st.session_state.logs = []

                st.success(
                    "All detection logs were cleared."
                )

                st.rerun()


# =========================================================
# REPORTS PAGE
# =========================================================

elif dashboard_menu in {"My Reports", "System Reports"}:

    st.title(
        "📄 System Analysis Reports"
        if st.session_state.role == "admin"
        else "📄 My Cyberbullying Analysis Report"
    )
    st.caption(
        "Generate a PDF containing the complete analysis history."
    )

    if not wordnet_is_available():
        st.warning(
            "Princeton WordNet data is not installed. Run "
            "`python setup_wordnet.py` once before generating the final PDF."
        )

    report_history = get_detection_data(
        user_only=st.session_state.role != "admin"
    )

    if report_history.empty:
        st.info(
            "No detection history is available to generate a report."
        )
    else:
        total_analyses = len(report_history)
        bullying_total = int(
            (
                report_history["Prediction"]
                == "Cyberbullying"
            ).sum()
        )
        high_risk_total = int(
            (
                report_history["Risk"]
                == "High"
            ).sum()
        )

        metric1, metric2, metric3 = st.columns(3)

        with metric1:
            st.metric("Total Analyses", total_analyses)

        with metric2:
            st.metric("Cyberbullying", bullying_total)

        with metric3:
            st.metric("High Risk", high_risk_total)

        report_role = st.session_state.role
        report_owner = (
            "All Users - Admin Report"
            if report_role == "admin"
            else st.session_state.username
        )
        safe_report_user = safe_file_component(
            st.session_state.username
        )

        if st.button(
            (
                "📝 Generate System Report (PDF)"
                if report_role == "admin"
                else "📝 Generate My Full Report (PDF)"
            ),
            width='stretch',
            key="generate_analysis_report_pdf",
        ):
            with st.spinner("Generating PDF report..."):
                pdf_data, report_id = create_analysis_report_pdf(
                    report_history.copy(),
                    report_owner,
                    include_user_directory=(
                        report_role == "admin"
                    ),
                )

            report_download_timestamp = export_timestamp()
            st.session_state.generated_report_pdf = pdf_data
            st.session_state.generated_report_filename = (
                f"cyberbullying_analysis_report_admin_all-users_"
                f"{report_download_timestamp}.pdf"
                if report_role == "admin"
                else f"cyberbullying_analysis_report_{safe_report_user}_"
                     f"{report_download_timestamp}.pdf"
            )
            st.success("PDF report generated successfully.")

        if (
            st.session_state.get("generated_report_pdf") is not None
            and st.session_state.get("generated_report_filename")
        ):
            st.download_button(
                label=(
                    "📥 Download System Report with User Contents (PDF)"
                    if report_role == "admin"
                    else "📥 Download My Full Report (PDF)"
                ),
                data=st.session_state.generated_report_pdf,
                file_name=st.session_state.generated_report_filename,
                mime="application/pdf",
                width='stretch',
                on_click="ignore",
                key="download_generated_analysis_report_pdf",
            )
            st.caption(
                "The PDF is generated only when you select Generate Report. "
                "Use the download button to save it to your computer."
            )

    st.divider()
    st.subheader("🚨 Reported Cyberbullying Incidents")

    report_records = get_reported_cases(
        username=(
            st.session_state.username
            if st.session_state.role != "admin"
            else None
        )
    )

    if not report_records:
        st.info("No Cyberbullying incidents have been reported.")
    else:
        reports_df = pd.DataFrame(report_records)
        if "Confidence" in reports_df.columns:
            reports_df = reports_df.drop(columns=["Confidence"])
        st.dataframe(
            style_dashboard_dataframe(reports_df),
            width='stretch',
            hide_index=True
        )


# =========================================================
# VIEW USERS — ADMIN ONLY
# =========================================================

elif dashboard_menu == "User Management":

    if st.session_state.role != "admin":
        st.error("Access denied.")
    else:
        render_approved_page_header("User Management", "View registered CyberGuard AI accounts.", icon="♙")

        users_df = pd.DataFrame(list_users())
        safe_columns = [
            column for column in [
                "username", "email", "phone", "email_verified",
                "role", "created_at"
            ] if column in users_df.columns
        ]

        st.metric("Total Accounts", len(users_df))
        st.dataframe(
            style_dashboard_dataframe(users_df[safe_columns]),
            width='stretch',
            hide_index=True
        )



# =========================================================
# MANAGE CASES — ADMIN ONLY
# =========================================================

elif dashboard_menu == "Case Management":

    if st.session_state.role != "admin":
        st.error("Access denied.")
    else:
        render_approved_page_header("Case Management", "Review and update reported cyberbullying incidents.", icon="▣")

        cases_df = pd.DataFrame(get_reported_cases())

        # Closed cases are no longer shown in the active Case Management list.
        # They remain stored in the database for record-keeping, but disappear
        # from this page once their status is changed to Closed.
        if not cases_df.empty and "Status" in cases_df.columns:
            cases_df = cases_df[
                cases_df["Status"].astype(str).str.strip().str.lower() != "closed"
            ].copy()

        if cases_df.empty:
            st.info("No active cases have been generated.")
        else:
            cases_display_df = cases_df.copy()
            if "Confidence" in cases_display_df.columns:
                cases_display_df = cases_display_df.drop(columns=["Confidence"])
            st.dataframe(
                style_dashboard_dataframe(cases_display_df),
                width='stretch',
                hide_index=True
            )

            selected_case = st.selectbox(
                "Select case",
                cases_df["Case ID"].astype(str).tolist()
            )

            current_status = cases_df.loc[
                cases_df["Case ID"].astype(str) == selected_case,
                "Status"
            ].iloc[0]

            # A case can be closed from this page. Once closed, it is removed
            # from the active list above, so reopening is intentionally not offered.
            status_options = ["Closed"]

            selected_status = st.selectbox(
                "Case status",
                status_options,
                index=(
                    status_options.index(current_status)
                    if current_status in status_options
                    else 0
                )
            )

            if st.button(
                "Update Case",
                width='stretch'
            ):
                update_case_status(selected_case, selected_status)
                st.success(
                    f"{selected_case} updated to {selected_status}."
                )
                st.rerun()


# =========================================================
# PROFILE
# =========================================================

elif dashboard_menu in {"Profile", "Admin Profile"}:

    st.title(
        "👤 Admin Profile"
        if st.session_state.role == "admin"
        else "👤 Profile"
    )

    user_record = get_user(st.session_state.username)

    if not user_record:
        st.error("Profile information could not be found.")
    else:
        profile_notice = st.session_state.pop("profile_notice", None)
        if profile_notice:
            st.success(profile_notice)

        user_detections = get_detection_data(
            user_only=st.session_state.role != "admin"
        )

        with st.container(border=True):
            st.subheader(st.session_state.username)
            st.write(
                f"**Email:** {user_record.get('email', 'Not available')}"
            )
            st.write(
                "**Email status:** "
                + (
                    "✅ Verified"
                    if user_record.get("email_verified")
                    else "⚠️ Verification required"
                )
            )
            st.write(
                f"**Phone number:** "
                f"{user_record.get('phone') or 'Not provided'}"
            )
            st.write(
                f"**Role:** {user_record.get('role', 'user')}"
            )
            st.write(
                f"**Total analyses:** {len(user_detections)}"
            )

        contact_column, password_column = st.columns(2)

        with contact_column:
            with st.container(border=True):
                st.subheader("Update Contact Details")
                st.caption(
                    "Your username is your permanent account identifier "
                    "and cannot be changed."
                )

                with st.form("profile_contact_form"):
                    st.text_input(
                        "Username",
                        value=user_record.get("username", ""),
                        disabled=True,
                    )
                    updated_email = st.text_input(
                        "Email",
                        value=user_record.get("email", ""),
                    )
                    updated_phone = st.text_input(
                        "Phone Number",
                        value=user_record.get("phone") or "",
                        placeholder="Example: +6012-345-6789",
                    )
                    st.caption(
                        "Phone number is optional. Use 9–15 digits; spaces, "
                        "hyphens and an initial + are accepted."
                    )
                    contact_submitted = st.form_submit_button(
                        "Save Contact Details",
                        width='stretch',
                    )

                if contact_submitted:
                    updated_email = updated_email.strip().lower()
                    updated_phone = updated_phone.strip()

                    if not updated_email:
                        st.error("Email is required.")
                    elif not valid_email(updated_email):
                        st.error(
                            "Please use a Gmail, Yahoo or Outlook email."
                        )
                    elif not valid_phone_number(updated_phone):
                        st.error(
                            "Enter a valid phone number containing 9–15 "
                            "digits."
                        )
                    else:
                        email_changed = (
                            updated_email
                            != str(user_record.get("email", "")).lower()
                            and user_record.get("role") == "user"
                        )
                        updated, update_message = update_user_profile(
                            st.session_state.username,
                            updated_email,
                            updated_phone,
                        )
                        if updated:
                            if email_changed:
                                sent, verification_message = (
                                    issue_and_email_code(
                                        st.session_state.username,
                                        "email_verification",
                                    )
                                )
                                delete_user_sessions(
                                    st.session_state.username
                                )
                                set_browser_session_token("")
                                reset_login_state(
                                    (
                                        "Email updated. "
                                        f"{verification_message} Open CREATE "
                                        "ACCOUNT and verify the new email "
                                        "before signing in."
                                        if sent
                                        else "Email updated, but the "
                                        "verification code was not sent. "
                                        f"{verification_message} Configure "
                                        "email delivery, then use Resend "
                                        "Verification Code."
                                    )
                                )
                                st.rerun()
                            else:
                                st.session_state.profile_notice = (
                                    update_message
                                )
                                st.rerun()
                        else:
                            st.error(update_message)

        with password_column:
            with st.container(border=True):
                st.subheader("Change Password")
                st.caption(
                    "For security, confirm your current password first."
                )

                with st.form("profile_password_form"):
                    current_password = st.text_input(
                        "Current Password",
                        type="password",
                    )
                    new_password = st.text_input(
                        "New Password",
                        type="password",
                    )
                    confirm_new_password = st.text_input(
                        "Confirm New Password",
                        type="password",
                    )
                    st.caption(
                        "Use 8–12 characters with uppercase, lowercase, "
                        "a number, and one symbol (@$!%*?&)."
                    )
                    password_submitted = st.form_submit_button(
                        "Update Password",
                        width='stretch',
                    )

                if password_submitted:
                    if (
                        not current_password
                        or not new_password
                        or not confirm_new_password
                    ):
                        st.error("Complete all password fields.")
                    elif current_password == new_password:
                        st.error(
                            "Your new password must be different from the "
                            "current password."
                        )
                    elif not valid_password(new_password):
                        st.error(
                            "The new password does not meet the password "
                            "policy."
                        )
                    elif new_password != confirm_new_password:
                        st.error("New passwords do not match.")
                    else:
                        changed, change_message = change_user_password(
                            st.session_state.username,
                            current_password,
                            new_password,
                        )
                        if changed:
                            delete_user_sessions(
                                st.session_state.username
                            )
                            set_browser_session_token("")
                            reset_login_state(
                                "Password updated successfully. Please "
                                "sign in using your new password."
                            )
                            st.rerun()
                        else:
                            st.error(change_message)

        # ---------------------------------------------------------
        # DELETE MY ACCOUNT — NORMAL USER ONLY
        # ---------------------------------------------------------
        if st.session_state.role == "user":
            st.divider()
            st.subheader("🗑️ Delete My Account")
            st.caption(
                "Permanently delete your CyberGuard AI account and the data "
                "stored under it, including detection history, reported cases, "
                "active sessions, verification records, and locally stored "
                "report/export files."
            )

            with st.container(border=True):
                st.warning(
                    "This action cannot be undone. After deletion, you will be "
                    "signed out and redirected to the login page."
                )

                delete_confirmation = st.text_input(
                    "Type your username to confirm permanent account deletion",
                    placeholder=str(st.session_state.username),
                    key="user_self_delete_confirmation",
                )

                delete_confirmation_matches = (
                    delete_confirmation.strip().lower()
                    == str(st.session_state.username).strip().lower()
                )

                if st.button(
                    "Permanently Delete My Account",
                    type="primary",
                    width='stretch',
                    disabled=not delete_confirmation_matches,
                    key="user_self_delete_button",
                ):
                    deleting_username = str(st.session_state.username)
                    deletion_result = delete_user_account(deleting_username)

                    if deletion_result.get("success"):
                        set_browser_session_token("")
                        reset_login_state(
                            "SUCCESS: Account successfully deleted."
                        )
                        st.rerun()
                    else:
                        st.error(
                            deletion_result.get(
                                "message",
                                "Your account could not be deleted.",
                            )
                        )

