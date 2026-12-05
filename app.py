# Build: 2026.11.25-lii-executive (Format Laporan Harian, Cockpit Analisis & Evaluasi Model, Manajemen Pengguna & Akses)
import os
import sys
import json
import datetime
from pathlib import Path

# Set path to include src
current_dir = Path(__file__).resolve().parent
sys.path.insert(0, str(current_dir))

# pyrefly: ignore[missing-import]
import streamlit as st

# -------------------------------------------------------------
# PAGE CONFIGURATION (INSTANT TOP LOAD)
# -------------------------------------------------------------
_logo_icon = os.path.join(current_dir, "static", "logo.svg")

st.set_page_config(
    page_title="LII Intelligence Platform | NU, Muhammadiyah & BAZNAS",
    page_icon=_logo_icon if os.path.exists(_logo_icon) else "📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Intersep cepat halaman legal via query params (misal: /?page=terms atau /?page=privacy)
_qp_page = (st.query_params.get("page") or "").lower().strip()
if _qp_page in ["terms", "tos", "terms_of_service", "terms-of-service"]:
    from src.legal_pages import render_terms_of_service
    render_terms_of_service()
    st.stop()
elif _qp_page in ["privacy", "privacy_policy", "privacy-policy"]:
    from src.legal_pages import render_privacy_policy
    render_privacy_policy()
    st.stop()

# -------------------------------------------------------------
# AUTHENTICATION GUARDIAN (PORTAL AKSES NAHDLATUL ULAMA)
# -------------------------------------------------------------
from src.auth import check_authentication, render_user_sidebar_profile, render_user_management_panel

if not check_authentication():
    st.stop()

# =============================================================
# MODUL ANALITIK BERAT (HANYA DIMUAT SETELAH USER LOGIN SUKSES)
# =============================================================
import pandas as pd

# Internal modules
from src.data_loader import load_main_data, filter_dataset

# Format Laporan Harian (Slide Deck Eksekutif + Uji Interaktif)
import src.mh_style
import src.mh_weekly_report
from src.test_sentiment_page import render_test_sentiment_page
from src.mh_weekly_report import (
    render_slide_1_cover,
    render_slide_2_executive_summary,
    render_slide_3_chapter_1,
    render_slide_4_overall_media_social,
    render_slide_5_platform_review,
    render_slide_6_two_wordclouds,
    render_slide_7_issues_minister,
    render_slide_8_chapter_2,
    render_slide_9_main_topics,
    extract_top_3_issues,
    render_slide_10_special_issue_1,
    render_slide_11_special_issue_2,
    render_slide_12_special_issue_3,
    render_slide_12_disaster_response_kemenpu,
    render_slide_13_bot_organic_audit,
    render_slide_14_intelligence_projections,
    render_slide_stakeholder_mapping,
    render_slide_framing_analysis,
    render_slide_sentiment_search,
    render_slide_15_chapter_3,
    render_slide_16_daily_nov15,
    render_slide_17_daily_nov16,
    render_slide_18_watch_list,
    render_slide_19_priorities_methodology,
    render_slide_20_methodology_sentiment_shift,
    render_slide_21_closing_summary
)
from src.clean_header_footer import render_html

# Executive Clean Light Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
    }

    div[data-testid="stSidebar"] {
        background-color: #FAFCFE !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    div[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    div[data-testid="stSidebar"] label {
        color: #1E293B !important;
    }

    /* =========================================================
       EXECUTIVE SIDEBAR NAVIGATION (CARD-STYLE RADIO BUTTONS)
       ========================================================= */
    div[data-testid="stSidebar"] div[data-testid="stRadio"] > label {
        font-size: 11px !important;
        font-weight: 800 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.8px !important;
        color: #64748B !important;
        margin-bottom: 8px !important;
        display: flex !important;
        align-items: center !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
        display: flex !important;
        flex-direction: column !important;
        gap: 8px !important;
        width: 100% !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] {
        background: #FFFFFF !important;
        border: 1.5px solid #E2E8F0 !important;
        border-radius: 9px !important;
        padding: 10px 13px !important;
        margin: 0 !important;
        width: 100% !important;
        box-sizing: border-box !important;
        transition: all 0.2s cubic-bezier(0.4, 0, 0.2, 1) !important;
        cursor: pointer !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03) !important;
        display: flex !important;
        align-items: center !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:hover,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
        background: #F8FAFC !important;
        border-color: #93C5FD !important;
        transform: translateX(2px) !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.06) !important;
    }

    /* Checked / Active Navigation Card State */
    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked),
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
        background: #EFF6FF !important;
        border: 1.5px solid #2563EB !important;
        border-left: 4.5px solid #2563EB !important;
        box-shadow: 0 3px 8px rgba(37, 99, 235, 0.12) !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) p,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) span,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) span {
        color: #1E40AF !important;
        font-weight: 800 !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] label p,
    div[data-testid="stSidebar"] div[data-testid="stRadio"] label span {
        color: #1E293B !important;
        font-weight: 600 !important;
        font-size: 12.5px !important;
        line-height: 1.35 !important;
        margin: 0 !important;
    }

    /* Vector SVG Icons for 3 Navigation Options */
    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-of-type(1) p::before {
        content: "";
        display: inline-block;
        width: 14px;
        height: 14px;
        margin-right: 8px;
        vertical-align: -2px;
        background-color: currentColor;
        -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3Cline x1='10' y1='9' x2='8' y2='9'/%3E%3C/svg%3E") no-repeat center;
        mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='16' y1='13' x2='8' y2='13'/%3E%3Cline x1='16' y1='17' x2='8' y2='17'/%3E%3Cline x1='10' y1='9' x2='8' y2='9'/%3E%3C/svg%3E") no-repeat center;
        mask-size: contain;
        -webkit-mask-size: contain;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-of-type(2) p::before {
        content: "";
        display: inline-block;
        width: 14px;
        height: 14px;
        margin-right: 8px;
        vertical-align: -2px;
        background-color: currentColor;
        -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E") no-repeat center;
        mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='3'/%3E%3Cpath d='M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-2 2 2 2 0 0 1-2-2v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1-2-2 2 2 0 0 1 2-2h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 2-2 2 2 0 0 1 2 2v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 2 2 2 2 0 0 1-2 2h-.09a1.65 1.65 0 0 0-1.51 1z'/%3E%3C/svg%3E") no-repeat center;
        mask-size: contain;
        -webkit-mask-size: contain;
    }

    div[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] > label:nth-of-type(3) p::before {
        content: "";
        display: inline-block;
        width: 14px;
        height: 14px;
        margin-right: 8px;
        vertical-align: -2px;
        background-color: currentColor;
        -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3C/svg%3E") no-repeat center;
        mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z'/%3E%3C/svg%3E") no-repeat center;
        mask-size: contain;
        -webkit-mask-size: contain;
    }

    /* Executive Selectbox & Date Input in Sidebar */
    div[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 7px !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        color: #0F172A !important;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.02) !important;
        transition: all 0.2s ease !important;
    }
    div[data-testid="stSidebar"] div[data-baseweb="select"] > div:hover {
        border-color: #94A3B8 !important;
    }
    div[data-testid="stSidebar"] div[data-baseweb="select"] > div:focus-within {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15) !important;
    }

    div[data-testid="stSidebar"] div[data-testid="stDateInput"] input {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 7px !important;
        font-size: 11.5px !important;
        font-weight: 600 !important;
        color: #0F172A !important;
    }
    div[data-testid="stSidebar"] div[data-testid="stDateInput"] input:focus {
        border-color: #2563EB !important;
        box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.15) !important;
    }

    /* Checkbox Alignment & Typography */
    div[data-testid="stCheckbox"] {
        padding: 0 !important;
        margin: 0 !important;
        display: flex !important;
        align-items: center !important;
    }
    div[data-testid="stCheckbox"] > label {
        align-items: center !important;
        margin: 0 !important;
    }
    div[data-testid="stCheckbox"] label p, div[data-testid="stCheckbox"] label span {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #334155 !important;
        margin: 0 !important;
    }

    div[data-testid="stPlotlyChart"] {
        background-color: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 !important;
        overflow: visible !important;
        overflow-y: hidden !important;
        overflow-x: hidden !important;
    }
    div[data-testid="stPlotlyChart"] > div,
    div[data-testid="stPlotlyChart"] .js-plotly-plot,
    div[data-testid="stPlotlyChart"] .plot-container {
        overflow: visible !important;
        overflow-y: hidden !important;
        overflow-x: hidden !important;
    }
    div[data-testid="stPlotlyChart"] iframe {
        border: none !important;
        overflow: hidden !important;
    }
    div[data-testid="stPlotlyChart"]::-webkit-scrollbar,
    div[data-testid="stPlotlyChart"] *::-webkit-scrollbar {
        display: none !important;
        width: 0 !important;
        height: 0 !important;
    }
    div[data-testid="stPlotlyChart"],
    div[data-testid="stPlotlyChart"] * {
        -ms-overflow-style: none !important;
        scrollbar-width: none !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# DATA ENGINE INITIALIZATION
# -------------------------------------------------------------
with st.spinner("Memuat korpus data Lembaga Islam Indonesia (NU, Muhammadiyah & BAZNAS)..."):
    df_raw = load_main_data()

# -------------------------------------------------------------
# SIDEBAR CONTROLS & STRATEGIC FILTERS
# -------------------------------------------------------------
with st.sidebar:
    from src.mh_style import render_logo_badge
    sb_logo = render_logo_badge(size=26)
    render_html(f"""
    <div style="background: linear-gradient(135deg, #0F2942 0%, #1A365D 100%); border-radius: 9px; padding: 12px 14px; margin-bottom: 12px; border: 1px solid rgba(255,255,255,0.08); box-shadow: 0 4px 12px rgba(15, 41, 66, 0.12);">
        <div style="display:flex; align-items:center; gap:10px;">
            {sb_logo}
            <div>
                <div style="color:#FFFFFF; font-weight:800; font-size:12px; letter-spacing:0.4px; line-height:1.2;">LEMBAGA ISLAM INDONESIA (LII)</div>
                <div style="font-size:10px; color:#94A3B8; font-weight:500; margin-top:2px;">NU • Muhammadiyah • BAZNAS • IndoBERT-SNA</div>
            </div>
        </div>
    </div>
    """)

    # Widget Profil Pengguna & Tombol Logout
    render_user_sidebar_profile()
    curr_caption = st.session_state.get('current_date_display', 'Periode Pemantauan Terkini')
    render_html(f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:6px; padding:7px 10px; font-size:10px; color:#475569; font-weight:600; display:flex; align-items:center; gap:7px; margin-bottom:14px; box-shadow:0 1px 2px rgba(0,0,0,0.02);">
        <span style="width:6px; height:6px; border-radius:50%; background:#10B981; display:inline-block; box-shadow:0 0 0 2px rgba(16,185,129,0.25);"></span>
        <span>{curr_caption}</span>
    </div>
    """)

    # Mode Switcher — HANYA 3 Tampilan: Format Laporan Harian, Cockpit Analisis & Evaluasi Model, Manajemen Pengguna & Akses
    MODE_OPTIONS = [
        "Format Laporan Harian",
        "Cockpit Analisis & Evaluasi Model",
    ]
    is_admin = st.session_state.get("user_info", {}).get("role") == "Super Admin" or st.session_state.get("username") == "admin"
    if is_admin:
        MODE_OPTIONS.append("Manajemen Pengguna & Akses")

    # Auto-sanitize any previous session state key containing removed/legacy options
    for k in list(st.session_state.keys()):
        val = st.session_state.get(k)
        if isinstance(val, str) and "Cockpit Analisis Mendalam" in val:
            st.session_state[k] = "Cockpit Analisis & Evaluasi Model"
        elif isinstance(val, str) and ("Dashboard Analisis Multi Platform" in val or "Laporan Analisis Visual" in val):
            st.session_state[k] = "Format Laporan Harian"

    view_mode = st.radio(
        "PILIH MODE TAMPILAN",
        MODE_OPTIONS,
        index=0
    )

    render_html("""
    <div style="margin: 18px 0 10px 0; padding-top: 14px; border-top: 1px solid #E2E8F0;">
        <div style="font-size: 11px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.8px; color: #64748B; display: flex; align-items: center; gap: 7px;">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#64748B" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" style="display:inline-block;"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>
            <span>FILTER ANALISIS</span>
        </div>
    </div>
    """)

    # 1. Topic Selector (Lembaga Islam Indonesia: NU, Muhammadiyah, BAZNAS)
    base_topics = ["Semua Topik", "Nahdlatul_Ulama", "Muhammadiyah", "BAZNAS"]
    if len(df_raw) > 0 and 'topic' in df_raw.columns:
        for t in sorted(df_raw['topic'].dropna().astype(str).unique()):
            if t and t not in base_topics:
                base_topics.append(t)
    topic_display = {
        "Semua Topik": "Semua Lembaga (NU, Muhammadiyah & BAZNAS)",
        "Nahdlatul_Ulama": "Nahdlatul Ulama (NU)",
        "Muhammadiyah": "Muhammadiyah",
        "BAZNAS": "BAZNAS (Badan Amil Zakat Nasional)",
    }
    selected_topic_raw = st.selectbox(
        "Fokus Lembaga Islam Indonesia:",
        base_topics,
        index=0,
        format_func=lambda x: topic_display.get(x, x.replace('_', ' ')),
        help="Pilih fokus lembaga: Semua Lembaga, Nahdlatul Ulama (NU), Muhammadiyah, atau BAZNAS"
    )
    selected_topic = "Semua" if selected_topic_raw == "Semua Topik" else selected_topic_raw

    # 2. Platform Selector
    platform_list = ["Semua Platform", "Twitter", "Facebook", "Instagram", "YouTube", "TikTok", "Threads", "News"]
    selected_plat_raw = st.selectbox(
        "Platform:",
        platform_list,
        index=0,
        help="Filter platform media sosial atau berita daring"
    )
    selected_platform = "Semua" if selected_plat_raw == "Semua Platform" else selected_plat_raw

    # 3. Date Range Filter (Default: Bulan Berjalan WIB agar fokus & ringan)
    today_wib = (datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=7)))).date()
    if len(df_raw) > 0 and 'date' in df_raw.columns and df_raw['date'].notna().any():
        min_date = min(df_raw['date'].min().date(), datetime.date(2026, 1, 1))
        max_date = max(df_raw['date'].max().date(), today_wib)
    else:
        min_date = datetime.date(2026, 1, 1)
        max_date = today_wib

    default_end = max_date
    default_start = min(default_end, max(min_date, today_wib.replace(day=1)))

    date_range = st.date_input(
        "Rentang Waktu:",
        value=(default_start, default_end),
        min_value=min_date,
        max_value=max_date,
        help="Rentang waktu analisis data (default: Bulan Ini s/d Sekarang; rentang lebih lama tetap dapat dipilih)"
    )

    start_d, end_d = None, None
    if isinstance(date_range, (list, tuple)):
        if len(date_range) == 2:
            start_d, end_d = date_range[0], date_range[1]
        elif len(date_range) == 1:
            start_d, end_d = date_range[0], date_range[0]

    def format_indo_date(d):
        if not d:
            return ""
        months = ["", "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des"]
        return f"{d.day} {months[d.month]} {d.year}"

    if start_d and end_d:
        days_diff = (end_d - start_d).days
        if days_diff <= 7:
            date_caption = f"Edisi Mingguan • {format_indo_date(start_d)} - {format_indo_date(end_d)}"
        else:
            date_caption = f"Periode Pemantauan • {format_indo_date(start_d)} s/d {format_indo_date(end_d)}"
        date_display = f"{format_indo_date(start_d)} s/d {format_indo_date(end_d)}"
    else:
        date_caption = "Periode Pemantauan • Seluruh Waktu"
        date_display = "Semua Periode"

    st.session_state['current_date_display'] = date_caption

    # Apply filters
    df_filtered = filter_dataset(df_raw, selected_topic=selected_topic, selected_platform=selected_platform, start_date=start_d, end_date=end_d)
    st.session_state['_mh_filter_ctx'] = {
        'start_date': start_d,
        'end_date': end_d,
        'selected_platform': selected_platform,
        'selected_topic': selected_topic,
    }

    @st.cache_data(show_spinner=False, max_entries=16)
    def _cached_unique_authors(_df_f, _sig):
        return int(_df_f['author'].nunique()) if len(_df_f) > 0 and 'author' in _df_f.columns else 0

    @st.cache_data(show_spinner=False, max_entries=4)
    def _cached_eval_metrics(sent_file, emo_file):
        a_s, f_s, p_s, r_s = 0.9133, 0.9137, 0.9150, 0.9133
        a_e, f_e = 0.9178, 0.9174
        if os.path.exists(sent_file):
            try:
                with open(sent_file, 'r', encoding='utf-8') as f:
                    s_data = json.load(f)
                    a_s = s_data.get('accuracy', a_s)
                    f_s = s_data.get('macro_f1', f_s)
                    cm = s_data.get('confusion_matrix')
                    if cm and len(cm) == 3:
                        col_sums = [sum(cm[r][c] for r in range(3)) for c in range(3)]
                        row_sums = [sum(cm[r]) for r in range(3)]
                        precs = [cm[i][i] / col_sums[i] if col_sums[i] > 0 else 0 for i in range(3)]
                        recs = [cm[i][i] / row_sums[i] if row_sums[i] > 0 else 0 for i in range(3)]
                        p_s = sum(precs) / 3.0
                        r_s = sum(recs) / 3.0
            except Exception:
                pass
        if os.path.exists(emo_file):
            try:
                with open(emo_file, 'r', encoding='utf-8') as f:
                    e_data = json.load(f)
                    a_e = e_data.get('accuracy', a_e)
                    f_e = e_data.get('macro_f1', f_e)
            except Exception:
                pass
        return a_s, f_s, p_s, r_s, a_e, f_e

    sent_v2_dir = os.path.join(str(current_dir), 'models', 'best_indobert_sentiment_v2')
    sent_v1_dir = os.path.join(str(current_dir), 'models', 'best_indobert_sentiment')
    sent_model_dir = sent_v2_dir if os.path.exists(sent_v2_dir) else sent_v1_dir
    sent_metrics_file = os.path.join(sent_model_dir, 'evaluation_metrics.json')
    emo_metrics_file = os.path.join(str(current_dir), 'models', 'best_indobert_emotion', 'evaluation_metrics.json')
    acc_sent, f1_sent, prec_sent, rec_sent, acc_emo, f1_emo = _cached_eval_metrics(sent_metrics_file, emo_metrics_file)

    st.markdown("---")
    st.markdown("### Status Korpus & Model")
    unique_authors = _cached_unique_authors(df_filtered, df_filtered.attrs.get('cache_sig'))
    render_html(f"""
    <div style="background:#FFFFFF; border:1px solid #E2E8F0; border-radius:8px; padding:12px 14px; box-shadow:0 1px 2px rgba(0,0,0,0.03);">
        <div style="font-size:11.5px; line-height:1.75; color:#334155;">
            <div style="display:flex; justify-content:space-between;"><span>Total Korpus:</span> <strong>{len(df_raw):,}</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Data Terfilter:</span> <strong style="color:#0284C7;">{len(df_filtered):,}</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Penulis Unik:</span> <strong>{unique_authors:,}</strong></div>
            <div style="border-top:1px dashed #E2E8F0; margin:6px 0;"></div>
            <div style="display:flex; justify-content:space-between;"><span>Akurasi Sentimen:</span> <strong style="color:#10B981;">{acc_sent*100:.2f}%</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Macro F1 Sentimen:</span> <strong style="color:#0F172A;">{f1_sent*100:.2f}%</strong></div>
            <div style="display:flex; justify-content:space-between; font-size:10.5px; color:#64748B;"><span>Precision / Recall:</span> <span>{prec_sent*100:.2f}% / {rec_sent*100:.2f}%</span></div>
            <div style="border-top:1px dashed #E2E8F0; margin:6px 0;"></div>
            <div style="display:flex; justify-content:space-between;"><span>Akurasi 9 Emosi:</span> <strong style="color:#8B5CF6;">{acc_emo*100:.2f}%</strong></div>
            <div style="display:flex; justify-content:space-between;"><span>Macro F1 9 Emosi:</span> <strong style="color:#0F172A;">{f1_emo*100:.2f}%</strong></div>
        </div>
    </div>
    """)

    st.markdown("---")
    st.markdown("<div style='font-size:11px; font-weight:700; color:#0F2942; margin-bottom:8px; text-transform:uppercase; letter-spacing:0.5px;'>Dokumen Kebijakan &amp; Kepatuhan:</div>", unsafe_allow_html=True)
    st.link_button("Terms of Service", "/?page=terms", icon=":material/gavel:", use_container_width=True)
    st.link_button("Privacy Policy", "/?page=privacy", icon=":material/policy:", use_container_width=True)
    st.caption("Riset Opini Publik & SNA • Lembaga Islam Indonesia (LII)")

# -------------------------------------------------------------
# MAIN CONTENT DISPATCHER (HANYA 3 MODE TAMPILAN)
# 1. Format Laporan Harian
# 2. Cockpit Analisis & Evaluasi Model
# 3. Manajemen Pengguna & Akses
# -------------------------------------------------------------
if "Format Laporan Harian" in view_mode:
    top3_dynamic = extract_top_3_issues(df_filtered)
    s10_label = f"Slide 10: Sorotan Khusus - {top3_dynamic[0]['name']}" if len(top3_dynamic) > 0 else "Slide 10: Sorotan Khusus I"
    s11_label = f"Slide 11: Sorotan Khusus - {top3_dynamic[1]['name']}" if len(top3_dynamic) > 1 else "Slide 11: Sorotan Khusus II"
    s12_label = f"Slide 12: Sorotan Khusus - {top3_dynamic[2]['name']}" if len(top3_dynamic) > 2 else "Slide 12: Sorotan Khusus III"

    _id_m = {1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'Mei', 6: 'Jun', 7: 'Jul', 8: 'Agu', 9: 'Sep', 10: 'Okt', 11: 'Nov', 12: 'Des'}
    _valid_d = sorted(df_filtered['date'].dropna().dt.date.unique()) if ('date' in df_filtered.columns and len(df_filtered) > 0) else []
    _fb_start = start_d or datetime.date.today()
    _fb_end = end_d or _fb_start
    _d16_d = _valid_d[-2] if len(_valid_d) >= 2 else (_valid_d[-1] if len(_valid_d) == 1 else _fb_start)
    _d17_d = _valid_d[-1] if len(_valid_d) >= 1 else _fb_end
    _d16_lbl = f"{_d16_d.day:02d} {_id_m.get(_d16_d.month, '')}"
    _d17_lbl = f"{_d17_d.day:02d} {_id_m.get(_d17_d.month, '')}"
    s16_label = f"Slide 16: Laporan Harian ({_d16_lbl})"
    s17_label = f"Slide 17: Laporan Harian Terkini ({_d17_lbl})"

    MH_CHAPTERS = {
        "Ringkasan Eksekutif": {
            "Slide 1: Cover Laporan Eksekutif": render_slide_1_cover,
            "Slide 2: Ringkasan Eksekutif (Executive Summary)": render_slide_2_executive_summary,
        },
        "Bab 1: Tinjauan Multiplatform (The Overview)": {
            "Slide 3: Pembuka Bab 1 (The Overview)": render_slide_3_chapter_1,
            "Slide 4: Overall Media & Social": render_slide_4_overall_media_social,
            "Slide 5: Platform Review - Tujuh Saluran": render_slide_5_platform_review,
            "Slide 6: Suara Teratas & Dua Awan Kata": render_slide_6_two_wordclouds,
            "Slide 7: Isu Positif & Negatif - Lintas Lembaga (NU, Muhammadiyah & BAZNAS)": render_slide_7_issues_minister,
        },
        "Bab 2: Analisis Mendalam (The Deep Dive)": {
            "Slide 8: Pembuka Bab 2 (The Deep Dive)": render_slide_8_chapter_2,
            "Slide 9: Topik & Narasi - Lembaga Islam Indonesia (LII)": render_slide_9_main_topics,
            s10_label: render_slide_10_special_issue_1,
            s11_label: render_slide_11_special_issue_2,
            s12_label: render_slide_12_special_issue_3,
            "Slide 13: Keserempakan & Uji Organik": render_slide_13_bot_organic_audit,
            "Slide 14: Rekomendasi Intelijen - Proyeksi 7 Hari": render_slide_14_intelligence_projections,
            "Suplemen 1: Pemetaan Pemangku Kepentingan (Stakeholder Matrix)": render_slide_stakeholder_mapping,
            "Suplemen 2: Analisis Pembingkaian Robert Entman (Framing Analysis)": render_slide_framing_analysis,
            "Suplemen 3: Rekap Khusus Aksi Kemanusiaan & Tanggap Bencana LII": render_slide_12_disaster_response_kemenpu,
            "Suplemen 4: Pencarian Sentimen & Eksplorasi Aspek": render_slide_sentiment_search,
        },
        "Bab 3: Tindakan Strategis (The Action)": {
            "Slide 15: Pembuka Bab 3 (The Action)": render_slide_15_chapter_3,
            s16_label: render_slide_16_daily_nov15,
            s17_label: render_slide_17_daily_nov16,
            "Slide 18: Daftar Pantau Sepekan": render_slide_18_watch_list,
            "Slide 19: Prioritas Tindakan & Metodologi": render_slide_19_priorities_methodology,
            "Slide 20: Catatan Metodologi: Perubahan Skema Sentimen": render_slide_20_methodology_sentiment_shift,
            "Slide 21: Penutup & Pesan Kunci Eksekutif": render_slide_21_closing_summary,
        },
        "Test Sentimen": {
            "Uji Interaktif: Deteksi Sentimen, Emosi & SNA": render_test_sentiment_page,
        }
    }

    mh_chap_names = list(MH_CHAPTERS.keys())

    with st.container(border=True):
        c_top1, c_top2 = st.columns([3.6, 1.4], vertical_alignment="center")
        with c_top1:
            render_html("""
            <div id="mh-deck-header" style="display:flex; align-items:center; gap:8px;">
                <span style="background:#0F2942; color:#FFFFFF; font-size:10px; font-weight:800; padding:2px 8px; border-radius:4px; letter-spacing:0.5px;">DECK EKSEKUTIF</span>
                <span style="font-size:13px; font-weight:700; color:#0F2942;">Format Laporan Harian — Lembaga Islam Indonesia (NU, Muhammadiyah &amp; BAZNAS)</span>
            </div>
            """)
        with c_top2:
            st.markdown(
                """
                <style>
                div[data-testid="stHorizontalBlock"]:has(#mh-deck-header) > div[data-testid="stColumn"]:last-child {
                    display: flex !important;
                    justify-content: flex-end !important;
                    align-items: center !important;
                }
                div[data-testid="stHorizontalBlock"]:has(#mh-deck-header) > div[data-testid="stColumn"]:last-child div[data-testid="stElementContainer"] {
                    display: flex !important;
                    justify-content: flex-end !important;
                    width: 100% !important;
                }
                div[data-testid="stHorizontalBlock"]:has(#mh-deck-header) > div[data-testid="stColumn"]:last-child div[data-testid="stCheckbox"] {
                    margin-left: auto !important;
                    justify-content: flex-end !important;
                    width: fit-content !important;
                }
                div[data-testid="stHorizontalBlock"]:has(#mh-deck-header) > div[data-testid="stColumn"]:last-child div[data-testid="stCheckbox"] label {
                    margin-left: auto !important;
                }
                </style>
                """,
                unsafe_allow_html=True
            )
            view_all_mh = st.toggle(
                "Mode Baca Beruntun",
                value=False,
                help="Menampilkan seluruh slide dalam bab terpilih secara berurutan ke bawah",
                key="mh_view_all_toggle"
            )

        if not view_all_mh:
            c_chap, c_slide, c_nav = st.columns([1.5, 2.2, 1.3], vertical_alignment="bottom")
            with c_chap:
                selected_mh_chap = st.selectbox(
                    "Pilih Bab / Bagian:",
                    mh_chap_names,
                    index=0,
                    key="mh_active_chapter"
                )

            mh_pages = MH_CHAPTERS[selected_mh_chap]
            mh_page_names = list(mh_pages.keys())

            slide_widget_key = f"mh_slide_select_{selected_mh_chap}"
            if slide_widget_key not in st.session_state or st.session_state[slide_widget_key] not in mh_page_names:
                st.session_state[slide_widget_key] = mh_page_names[0]

            def _on_prev_mh(key, names):
                cur = st.session_state.get(key, names[0])
                idx = names.index(cur) if cur in names else 0
                if idx > 0:
                    st.session_state[key] = names[idx - 1]

            def _on_next_mh(key, names):
                cur = st.session_state.get(key, names[0])
                idx = names.index(cur) if cur in names else 0
                if idx < len(names) - 1:
                    st.session_state[key] = names[idx + 1]

            cur_slide = st.session_state[slide_widget_key]
            cur_idx = mh_page_names.index(cur_slide) if cur_slide in mh_page_names else 0

            with c_slide:
                selected_mh_slide = st.selectbox(
                    f"Pilih Slide ({cur_idx + 1}/{len(mh_page_names)}):",
                    mh_page_names,
                    key=slide_widget_key
                )
                cur_idx = mh_page_names.index(selected_mh_slide)

            with c_nav:
                col_b1, col_b2 = st.columns(2)
                with col_b1:
                    st.button(
                        "Prev",
                        icon=":material/arrow_back:",
                        disabled=(cur_idx == 0),
                        use_container_width=True,
                        help="Slide Sebelumnya",
                        key=f"btn_prev_{selected_mh_chap}",
                        on_click=_on_prev_mh,
                        args=(slide_widget_key, mh_page_names)
                    )
                with col_b2:
                    st.button(
                        "Next",
                        icon=":material/arrow_forward:",
                        disabled=(cur_idx >= len(mh_page_names) - 1),
                        use_container_width=True,
                        help="Slide Berikutnya",
                        key=f"btn_next_{selected_mh_chap}",
                        on_click=_on_next_mh,
                        args=(slide_widget_key, mh_page_names)
                    )
        else:
            c_chap, _ = st.columns([2.5, 2.5], vertical_alignment="bottom")
            with c_chap:
                selected_mh_chap = st.selectbox(
                    "Pilih Bab / Bagian:",
                    mh_chap_names,
                    index=0,
                    key="mh_active_chapter"
                )
            mh_pages = MH_CHAPTERS[selected_mh_chap]

    st.write("")
    if not view_all_mh:
        mh_pages[selected_mh_slide](df_filtered, selected_topic=selected_topic, topic_label=selected_topic, date_str=date_display, df_full=df_raw, start_date=start_d, end_date=end_d, selected_platform=selected_platform)
    else:
        for s_idx, (s_name, s_func) in enumerate(mh_pages.items(), 1):
            s_func(df_filtered, selected_topic=selected_topic, topic_label=selected_topic, date_str=date_display, df_full=df_raw, start_date=start_d, end_date=end_d, selected_platform=selected_platform)
            if s_idx < len(mh_pages):
                st.markdown("<div style='margin: 40px 0; border-bottom: 2px dashed #CBD5E1;'></div>", unsafe_allow_html=True)

elif "Cockpit Analisis" in view_mode or "Evaluasi Model" in view_mode:
    # ---------------------------------------------------------
    # MODE 2: COCKPIT ANALISIS & EVALUASI MODEL (LAZY IMPORT)
    # ---------------------------------------------------------
    from src.metrics_calculator import calculate_kpis
    from src.tab_executive import render_tab_executive
    from src.tab_sentiment_drilldown import render_tab_sentiment_drilldown
    from src.tab_sna import render_tab_sna
    from src.tab_platforms import render_tab_platforms
    from src.tab_emotions import render_tab_emotions
    from src.tab_issues import render_tab_issues
    from src.tab_wordcloud import render_tab_wordcloud
    from src.tab_evaluation import render_tab_evaluation

    @st.cache_data(show_spinner=False, max_entries=16)
    def _calc_kpis_cached(_df_f, _sig):
        return calculate_kpis(_df_f)

    kpis = _calc_kpis_cached(df_filtered, df_filtered.attrs.get('cache_sig'))
    tabs = st.tabs([
        "Ringkasan Eksekutif",
        "Analisis Sentimen & Daerah",
        "Analisis SNA",
        "Analisis Platform Media & Sosial",
        "Analisis Emosi",
        "Klaster Isu",
        "Word Cloud",
        "Evaluasi Model IndoBERT"
    ])

    with tabs[0]:
        render_tab_executive(df_filtered, df_raw, kpis)
    with tabs[1]:
        render_tab_sentiment_drilldown(df_filtered)
    with tabs[2]:
        render_tab_sna(df_filtered, selected_topic, selected_platform, 100, current_dir)
    with tabs[3]:
        render_tab_platforms(df_filtered)
    with tabs[4]:
        render_tab_emotions(df_filtered)
    with tabs[5]:
        render_tab_issues(df_filtered)
    with tabs[6]:
        render_tab_wordcloud(df_filtered)
    with tabs[7]:
        render_tab_evaluation(current_dir)

elif "Manajemen Pengguna" in view_mode:
    # ---------------------------------------------------------
    # MODE 3: MANAJEMEN PENGGUNA & AKSES (RBAC)
    # ---------------------------------------------------------
    render_user_management_panel()
