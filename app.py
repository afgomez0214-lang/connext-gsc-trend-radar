import concurrent.futures
import gzip
import hashlib
import hmac
import html
import io
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from google.oauth2 import service_account
from googleapiclient.discovery import build
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity

try:
    from trendspy import Trends as TrendsPyClient
    HAS_TRENDSPY = True
except Exception:
    HAS_TRENDSPY = False

# ==============================================================================
# CONNEXT GLOBAL BRAND TOKENS & CONSTANTS
# ==============================================================================
CNXT_COLORS = {
    "blue": "#005AAC",
    "blue_bright": "#2563EB",
    "sun": "#E58B25",
    "amber": "#D97706",
    "yellow": "#F1C916",
    "emerald": "#059669",
    "red": "#DC2626",
    "indigo": "#4F46E5",
    "twilight": "#071776",
    "midnight": "#0B1221",
    "teal": "#0F818A",
    "teal_blue": "#90CBDB",
    "cream": "#F4F1E2",
    "bg": "#F3F5F9",
    "paper": "#FFFFFF",
    "ink": "#0F172A",
    "slate": "#334155",
    "ash": "#64748B",
    "line": "#E2E8F0",
}

CNXT_LOGO_COLOR = "https://cdn.prod.website-files.com/6a5abaee04ee2fd8ff22a3ec/6a72a1e48c2cd52f0e5f2578_CONNEXT%20MAIN%20LOGO%20COLOR.png"
CNXT_LOGO_WHITE = "https://cdn.prod.website-files.com/6a5abaee04ee2fd8ff22a3ec/6ad6f9596637ac5988a5bf28_CONNEXT%20MAIN%20LOGO%20WHITE%20V.png"
CNXT_FAVICON = "https://cdn.prod.website-files.com/6a5abaee04ee2fd8ff22a3ec/6a965e51559ff3d4d6cad70f_Connext_Icons_Connext%20Logo-lg.png"

SITEMAP_XML_URL = "https://connextglobal.com/sitemap.xml"
SITEMAP_HTML_URL = "https://connextglobal.com/sitemap"

COMPETITORS_REGISTRY = [
    ("Solvo", "solvoglobal.com", r"\b(solvo(\s*global)?|solvoglobal)\b"),
    ("Genius", "joingenius.com", r"\b(join\s*)?genius\b"),
    ("Microsourcing", "microsourcing.com", r"\bmicro\s*sourcing\b"),
    ("Emapta", "emapta.com", r"\bemapta\b"),
    ("Outsourced", "outsourced.ph", r"\boutsourced(\.ph|\s*philippines)?\b"),
    ("OP360", "op360.com", r"\b(op\s*360|office\s*partners\s*360)\b"),
    ("Lean Solutions", "leangroup.com", r"\b(lean\s*solutions(\s*group)?|lean\s*group|leangroup)\b"),
    ("TaskUs", "taskus.com", r"\btask\s*us\b"),
    ("TOA Global", "toaglobal.com", r"\btoa(\s*global)?\b"),
    ("Cloudstaff", "cloudstaff.com", r"\bcloud\s*staff\b"),
    ("Near", "hirewithnear.com", r"\b(hire\s*with\s*near|near\s*(staffing|outsourcing|latam|talent))\b"),
    ("BairesDev", "bairesdev.com", r"\bbaires\s*dev\b"),
]

BLOG_INCLUDE_PATH_RE = re.compile(
    r"/(blog|blogs|insights|articles|article|resources|learn/blog|learn|news|guides|learning-center|knowledge-base|knowledge-hub|thought-leadership|posts)/[^/]+",
    re.I,
)
BLOG_EXCLUDE_PATH_RE = re.compile(
    r"(^/(es|pt|fr|de|ja|zh|ph|co|mx)/|/category/|/categories/|/tag/|/tags/|/author/|/authors/|"
    r"/page/\d+|/feed/?$|/careers?|/jobs?/|/privacy|/terms|/cookie|/contact|/about|"
    r"/login|/signup|/case-stud|/white-?paper|/ebook|/e-book|/webinar|/event|/press-release|"
    r"/glossary|/podcast|/video|/sitemap|/wp-content|/team/|/people/|/locations?/|/industries/|/services/|"
    r"/calculator|/tool|/template|/brochure|/datasheet|/infographic|/faq|"
    r"\.(pdf|jpg|jpeg|png|gif|webp|svg|mp4|zip|docx|xlsx|pptx|xml)$)",
    re.I,
)

BLOG_KW_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "your", "you", "are", "how", "what",
    "why", "when", "where", "which", "who", "can", "will", "into", "about", "more", "best",
    "top", "guide", "complete", "ultimate", "ways", "tips", "steps", "reasons", "things",
    "need", "know", "should", "make", "help", "using", "used", "their", "they", "have",
    "has", "had", "not", "but", "all", "new", "2024", "2025", "2026", "2027", "our", "out",
    "over", "than", "then", "also", "just", "most", "some", "such", "only", "very", "much",
    "between", "through", "after", "before", "during", "under", "within", "without", "blog",
    "article", "post", "read", "learn", "discover", "explore", "understanding", "explained",
    "everything", "really", "actually", "right", "better", "smart", "modern", "today", "future",
    "cut", "reduce", "boost", "grow", "increase", "rising", "benefits", "key", "essential",
    "business", "businesses", "company", "companies", "work", "working", "team", "teams",
}

COMP_BRAND_WORDS = {
    "solvo", "solvoglobal", "genius", "joingenius", "microsourcing", "emapta", "outsourced",
    "op360", "leangroup", "lean", "taskus", "toaglobal", "toa", "cloudstaff", "near",
    "hirewithnear", "bairesdev", "global", "solutions", "group", "inc", "llc",
}

INDUSTRY_NEWS_FEEDS = {
    "All B2B Outsourcing & Staffing": '("BPO outsourcing" OR "offshore staffing" OR "nearshore staffing" OR "staff augmentation") when:14d',
    "Healthcare & RCM": '("medical billing outsourcing" OR "revenue cycle management" OR "prior authorization" OR "healthcare BPO") when:14d',
    "Finance & Accounting": '("offshore accounting" OR "outsourced accounting" OR "CPA shortage" OR "finance outsourcing") when:14d',
    "Tech, IT & AI Staffing": '("nearshore software developers" OR "AI staffing" OR "IT staff augmentation" OR "offshore developers") when:14d',
    "Customer Experience (CX)": '("customer support outsourcing" OR "AI customer service" OR "contact center BPO" OR "virtual assistant") when:14d',
    "Insurance, Real Estate & Legal": '("insurance outsourcing" OR "mortgage processing outsourcing" OR "paralegal outsourcing" OR "claims outsourcing") when:14d',
    "Offshore & Nearshore Talent Markets": '("Philippines BPO" OR "Colombia nearshore" OR "Mexico nearshore" OR "global capability center") when:14d',
}

GOOGLE_TRENDS_TOPIC_LIBRARY = {
    "Core Outsourcing & Delivery Models": [
        "bpo outsourcing",
        "offshore staffing",
        "nearshore staffing",
        "staff augmentation",
        "employer of record",
        "co-management outsourcing",
        "dedicated offshore team",
        "back office outsourcing",
        "global capability center",
        "contractor transition",
    ],
    "Healthcare & RCM": [
        "medical billing outsourcing",
        "revenue cycle management outsourcing",
        "prior authorization outsourcing",
        "medical coding outsourcing",
        "dental billing outsourcing",
        "virtual medical assistant",
        "healthcare credentialing outsourcing",
        "hipaa compliant virtual assistant",
        "claims management outsourcing",
        "remote patient monitoring staffing",
    ],
    "Finance, Accounting & Tax": [
        "offshore accounting",
        "outsourced bookkeeping",
        "offshore cpa staffing",
        "finance and accounting outsourcing",
        "accounts payable outsourcing",
        "payroll outsourcing",
        "outsourced controller",
        "tax preparation outsourcing",
        "debt collection outsourcing",
        "quickbooks virtual assistant",
    ],
    "Tech, IT & AI Staffing": [
        "nearshore software developers",
        "offshore software developers",
        "it staff augmentation",
        "ai staffing",
        "python developers outsourcing",
        "servicenow staffing",
        "help desk outsourcing",
        "qa testing outsourcing",
        "data engineering outsourcing",
        "machine learning engineers offshore",
    ],
    "Customer Experience (CX) & VAs": [
        "virtual assistant outsourcing",
        "customer support outsourcing",
        "call center outsourcing",
        "technical support outsourcing",
        "customer success outsourcing",
        "executive assistant outsourcing",
        "zendesk staffing",
        "omnichannel support outsourcing",
    ],
    "Insurance, Real Estate, Legal & Eng.": [
        "insurance outsourcing",
        "insurance claims outsourcing",
        "mortgage processing outsourcing",
        "title and escrow outsourcing",
        "property management virtual assistant",
        "paralegal outsourcing",
        "legal support outsourcing",
        "engineering outsourcing",
        "cad drafting outsourcing",
        "construction estimating outsourcing",
        "ecommerce outsourcing",
        "digital marketing outsourcing",
        "hr outsourcing",
    ],
    "Offshore & Nearshore Locations": [
        "outsource to philippines",
        "outsource to colombia",
        "outsource to mexico",
        "outsource to india",
        "latam nearshore staffing",
        "offshore staffing philippines",
        "nearshore outsourcing latin america",
    ],
    "Competitor Brands (Share of Search)": [
        "connext global",
        "emapta",
        "cloudstaff",
        "microsourcing",
        "solvo global",
        "taskus",
        "toa global",
        "bairesdev",
        "lean solutions group",
        "op360",
        "hire with near",
        "outsourced philippines",
    ],
}

GOOGLE_TRENDS_PRESET_PACKS = {
    "Core Connext Verticals (5)": [
        "medical billing outsourcing",
        "offshore accounting",
        "virtual assistant outsourcing",
        "nearshore software developers",
        "bpo outsourcing",
    ],
    "Healthcare & RCM Demand": [
        "medical billing outsourcing",
        "medical coding outsourcing",
        "prior authorization outsourcing",
        "dental billing outsourcing",
        "virtual medical assistant",
    ],
    "Finance, Accounting & CPA": [
        "offshore accounting",
        "outsourced bookkeeping",
        "payroll outsourcing",
        "accounts payable outsourcing",
        "tax preparation outsourcing",
    ],
    "Tech, IT & AI Staffing": [
        "nearshore software developers",
        "it staff augmentation",
        "ai staffing",
        "help desk outsourcing",
        "qa testing outsourcing",
    ],
    "CX & Virtual Assistants": [
        "virtual assistant outsourcing",
        "customer support outsourcing",
        "call center outsourcing",
        "technical support outsourcing",
        "executive assistant outsourcing",
    ],
    "Offshore vs Nearshore Locations": [
        "outsource to philippines",
        "outsource to colombia",
        "outsource to mexico",
        "outsource to india",
        "latam nearshore staffing",
    ],
    "Delivery Models (BPO vs Staff Aug vs EOR)": [
        "bpo outsourcing",
        "offshore staffing",
        "nearshore staffing",
        "staff augmentation",
        "employer of record",
    ],
    "Insurance, Real Estate & Legal BPO": [
        "insurance outsourcing",
        "mortgage processing outsourcing",
        "title and escrow outsourcing",
        "paralegal outsourcing",
        "engineering outsourcing",
    ],
    "Competitor Share of Search (Connext vs Rivals)": [
        "connext global",
        "emapta",
        "cloudstaff",
        "microsourcing",
        "solvo global",
    ],
    "Top 5 Surging Topics From Live GSC": [],
}

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Connext SEO Suite | Search & AI Intelligence",
    page_icon=CNXT_FAVICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_html_safe(html_str: str):
    if hasattr(st, "html"):
        st.html(html_str)
    else:
        st.markdown(html_str, unsafe_allow_html=True)


def _render_code_safe(target, body: str, language: str = "text", wrap_lines: bool = True):
    try:
        target.code(body, language=language, wrap_lines=wrap_lines)
    except TypeError:
        target.code(body, language=language)


def inject_connext_brand_css():
    """Enterprise SEO SaaS Design System (Ahrefs / Semrush / Conductor aesthetic, Connext brand tokens)."""
    css_rules = [
        "@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');",
        ":root { --cnxt-blue: #005AAC; --cnxt-blue-hover: #071776; --cnxt-sun: #E58B25; --cnxt-emerald: #059669; --cnxt-red: #DC2626; --cnxt-indigo: #4F46E5; --cnxt-twilight: #071776; --cnxt-midnight: #0B1221; --cnxt-rail-surface: #111A2E; --cnxt-rail-border: rgba(148,163,184,0.14); --cnxt-bg: #F3F5F9; --cnxt-paper: #FFFFFF; --cnxt-ink: #0F172A; --cnxt-slate: #334155; --cnxt-ash: #64748B; --cnxt-line: #E2E8F0; --font-sans: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; --font-mono: 'JetBrains Mono', ui-monospace, monospace; }",
        "html, body, .stApp { font-family: var(--font-sans) !important; background-color: var(--cnxt-bg) !important; color: var(--cnxt-ink) !important; -webkit-font-smoothing: antialiased; }",
        'header[data-testid="stHeader"] { background-color: rgba(243,245,249,0.88) !important; backdrop-filter: blur(8px); border-bottom: 1px solid var(--cnxt-line); height: 2.75rem; }',
        ".block-container { padding-top: 3.1rem !important; padding-bottom: 2.5rem !important; padding-left: 1.75rem !important; padding-right: 1.75rem !important; max-width: 1520px; }",
        "h1, h2, h3, h4, h5 { font-family: var(--font-sans) !important; color: var(--cnxt-ink) !important; letter-spacing: -0.02em; font-weight: 700 !important; }",
        "h4 { font-size: 1.02rem !important; margin-top: 0.25rem !important; margin-bottom: 0.45rem !important; }",
        "h5 { font-size: 0.92rem !important; color: #1E293B !important; }",
        # Crisp Bordered SaaS Cards (st.container(border=True))
        '.stApp [data-testid="stMain"] [data-testid="stVerticalBlockBorderWrapper"] { background-color: #FFFFFF !important; border: 1px solid #E2E8F0 !important; border-radius: 10px !important; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important; padding: 14px 16px !important; }',
        # Forms, Inputs & Selects — Precision SaaS Controls
        '.stApp [data-testid="stForm"] { background-color: #FFFFFF !important; border: 1px solid var(--cnxt-line) !important; border-radius: 10px !important; padding: 22px 24px !important; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05) !important; }',
        '.stApp [data-testid="stMain"] label, .stApp [data-testid="stWidgetLabel"] p { color: #334155 !important; font-weight: 500 !important; font-size: 0.80rem !important; letter-spacing: -0.005em; }',
        '.stApp [data-testid="stMain"] input, .stApp [data-testid="stMain"] textarea { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1 !important; border-radius: 7px !important; font-size: 0.86rem !important; }',
        '.stApp [data-testid="stMain"] input:focus, .stApp [data-testid="stMain"] textarea:focus { border-color: #005AAC !important; box-shadow: 0 0 0 3px rgba(0, 90, 172, 0.12) !important; }',
        '.stApp [data-testid="stMain"] [data-baseweb="select"] > div { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #CBD5E1 !important; border-radius: 7px !important; font-size: 0.85rem !important; min-height: 36px; }',
        '.stApp [data-testid="stMain"] [data-baseweb="select"] span, .stApp [data-testid="stMain"] [data-baseweb="select"] input { color: #0F172A !important; }',
        '[data-baseweb="popover"], [data-baseweb="menu"] { background-color: #FFFFFF !important; color: #0F172A !important; border: 1px solid #E2E8F0 !important; border-radius: 8px !important; box-shadow: 0 10px 25px rgba(15,23,42,0.10) !important; }',
        '[data-baseweb="menu"] li { color: #0F172A !important; font-size: 0.85rem !important; }',
        '.stApp [data-testid="stMain"] [data-testid="stRadio"] label p, .stApp [data-testid="stMain"] [data-testid="stCheckbox"] label p { color: #1E293B !important; font-size: 0.84rem !important; }',
        '.stApp [data-testid="stMain"] [data-testid="stExpander"] { background-color: #FFFFFF !important; border: 1px solid var(--cnxt-line) !important; border-radius: 8px !important; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }',
        '.stApp [data-testid="stMain"] [data-testid="stExpander"] summary p { color: #0F172A !important; font-weight: 600 !important; font-size: 0.86rem !important; }',
        '.stApp [data-testid="stMain"] [data-testid="stCodeBlock"] pre { background-color: #0B1221 !important; color: #E2E8F0 !important; border-radius: 8px !important; font-family: var(--font-mono) !important; font-size: 0.80rem !important; border: 1px solid #1E293B; }',
        # Crisp SaaS Buttons (No bulky marketing pills)
        '.stButton > button[kind="primary"], div[data-testid="stFormSubmitButton"] > button { background-color: #005AAC !important; color: #FFFFFF !important; font-family: var(--font-sans) !important; font-weight: 600 !important; font-size: 0.83rem !important; border: 1px solid #005AAC !important; border-radius: 7px !important; padding: 0.44rem 1.05rem !important; box-shadow: 0 1px 2px rgba(0, 90, 172, 0.20) !important; transition: all 0.15s ease; }',
        '.stButton > button[kind="primary"]:hover, div[data-testid="stFormSubmitButton"] > button:hover { background-color: #071776 !important; border-color: #071776 !important; color: #FFFFFF !important; }',
        '.stButton > button:not([kind="primary"]), .stDownloadButton > button { background-color: #FFFFFF !important; color: #1E293B !important; border: 1px solid #CBD5E1 !important; border-radius: 7px !important; font-family: var(--font-sans) !important; font-weight: 600 !important; font-size: 0.82rem !important; padding: 0.42rem 0.95rem !important; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important; transition: all 0.15s ease; }',
        '.stButton > button:not([kind="primary"]):hover, .stDownloadButton > button:hover { border-color: #005AAC !important; color: #005AAC !important; background-color: #F8FAFC !important; }',
        '.stPopover > button { background-color: #FFFFFF !important; color: #334155 !important; border: 1px solid #CBD5E1 !important; border-radius: 7px !important; font-size: 0.80rem !important; font-weight: 600 !important; padding: 0.35rem 0.8rem !important; }',
        '.stPopover > button:hover { border-color: #005AAC !important; color: #005AAC !important; }',
        # Left SaaS Navigation Rail (Ahrefs / Semrush Style)
        'section[data-testid="stSidebar"] { background-color: var(--cnxt-midnight) !important; border-right: 1px solid var(--cnxt-rail-border); }',
        'section[data-testid="stSidebar"] > div:first-child { padding-top: 1.0rem !important; }',
        'section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] span { color: #E2E8F0 !important; }',
        'section[data-testid="stSidebar"] .stCaption, section[data-testid="stSidebar"] small { color: #94A3B8 !important; font-size: 0.75rem !important; }',
        'section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }',
        'section[data-testid="stSidebar"] hr { border-color: rgba(148, 163, 184, 0.16) !important; margin: 0.75rem 0 !important; }',
        'section[data-testid="stSidebar"] input, section[data-testid="stSidebar"] textarea { background-color: #111A2E !important; color: #F8FAFC !important; border: 1px solid rgba(148,163,184,0.28) !important; border-radius: 6px !important; font-size: 0.82rem !important; }',
        'section[data-testid="stSidebar"] [data-baseweb="select"] > div { background-color: #111A2E !important; color: #F8FAFC !important; border: 1px solid rgba(148,163,184,0.28) !important; border-radius: 6px !important; }',
        'section[data-testid="stSidebar"] [data-baseweb="select"] span { color: #F8FAFC !important; font-size: 0.82rem !important; }',
        'section[data-testid="stSidebar"] [data-testid="stExpander"] { background-color: rgba(255,255,255,0.03) !important; border: 1px solid rgba(148,163,184,0.16) !important; border-radius: 8px !important; margin-bottom: 6px !important; }',
        'section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { color: #CBD5E1 !important; font-size: 0.80rem !important; font-weight: 600 !important; }',
        # Sidebar navigation buttons styled below for flush dark-rail UX
        # Left Rail Grouped SaaS Navigation Buttons (Ahrefs / Semrush / Linear Style)
        'section[data-testid="stSidebar"] .stButton { margin-bottom: 2px !important; }',
        'section[data-testid="stSidebar"] .stButton > button { justify-content: flex-start !important; text-align: left !important; background-color: transparent !important; color: #CBD5E1 !important; border: none !important; border-left: 3px solid transparent !important; border-radius: 7px !important; padding: 0.40rem 0.68rem !important; font-size: 0.83rem !important; font-weight: 500 !important; box-shadow: none !important; width: 100% !important; transition: all 0.14s ease !important; }',
        'section[data-testid="stSidebar"] .stButton > button:hover { background-color: rgba(255,255,255,0.07) !important; color: #FFFFFF !important; border-left-color: rgba(56,189,248,0.45) !important; }',
        'section[data-testid="stSidebar"] .stButton > button[kind="primary"] { background-color: rgba(0, 90, 172, 0.36) !important; color: #FFFFFF !important; font-weight: 600 !important; border: none !important; border-left: 3px solid #38BDF8 !important; }',
        'section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover { background-color: rgba(0, 90, 172, 0.48) !important; border-left-color: #38BDF8 !important; }',
        'section[data-testid="stSidebar"] [data-testid="stExpander"] .stButton > button { justify-content: center !important; background-color: #005AAC !important; color: #FFFFFF !important; border: 1px solid #005AAC !important; border-left: 1px solid #005AAC !important; margin-top: 4px !important; }',
        ".cnxt-nav-grp { font-family: var(--font-mono); font-size: 0.65rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.13em; color: #64748B !important; margin: 8px 0 3px 6px; }",
        # Segmented Control & Active Filter Chips Polish
        '.stApp [data-testid="stMain"] [data-testid="stSegmentedControl"] button { font-size: 0.81rem !important; font-weight: 600 !important; border-radius: 6px !important; }',
        ".cnxt-filter-chips { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 4px 0 10px 0; }",
        # AI Insights & Key Findings Panel (Signature Enterprise AI Intelligence Card)
        ".cnxt-ai-panel { background: #FFFFFF; border: 1px solid #C7D2FE; border-radius: 10px; overflow: hidden; margin-bottom: 14px; box-shadow: 0 2px 6px rgba(79, 70, 229, 0.06); }",
        ".cnxt-ai-hdr { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; padding: 10px 16px; background: linear-gradient(90deg, #F5F7FF 0%, #EEF2FF 60%, #F8FAFC 100%); border-bottom: 1px solid #E0E7FF; }",
        ".cnxt-ai-hdr-left { display: flex; align-items: center; gap: 9px; flex-wrap: wrap; }",
        ".cnxt-ai-badge { display: inline-flex; align-items: center; gap: 6px; font-family: var(--font-mono); font-size: 0.69rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #FFFFFF; background: linear-gradient(135deg, #4F46E5 0%, #005AAC 100%); padding: 3px 9px; border-radius: 5px; }",
        ".cnxt-ai-title { font-size: 0.88rem; font-weight: 700; color: #0F172A; }",
        ".cnxt-ai-sub { font-size: 0.76rem; color: #64748B; font-family: var(--font-mono); }",
        ".cnxt-ai-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; padding: 12px 14px; background: #FFFFFF; }",
        "@media (max-width: 960px) { .cnxt-ai-grid { grid-template-columns: 1fr; } .cnxt-kpi-cell { border-right: none; border-bottom: 1px solid #F1F5F9; } }",
        ".cnxt-ai-item { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 11px 13px; display: flex; flex-direction: column; gap: 5px; }",
        ".cnxt-ai-item-top { display: flex; align-items: center; justify-content: space-between; gap: 8px; }",
        ".cnxt-ai-item-title { font-size: 0.83rem; font-weight: 700; color: #0F172A; line-height: 1.3; }",
        ".cnxt-ai-item-body { font-size: 0.81rem; color: #334155; line-height: 1.48; }",
        ".cnxt-ai-item-act { font-size: 0.77rem; color: #005AAC; font-weight: 600; margin-top: 2px; }",
        ".cnxt-ai-deep { background: #F8FAFF; border: 1px solid #C7D2FE; border-left: 3px solid #4F46E5; border-radius: 8px; padding: 13px 16px; margin: 6px 0 12px 0; font-size: 0.85rem; line-height: 1.58; color: #1E293B; }",
        # Clean Underline SaaS Sub-Tabs (For nested module sub-views)
        '.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid #E2E8F0; margin-bottom: 14px; background: transparent; padding: 0; }',
        '.stTabs [data-baseweb="tab"] { font-family: var(--font-sans); font-weight: 600; font-size: 0.84rem; color: #475569 !important; background: transparent !important; border: none !important; border-bottom: 2px solid transparent !important; border-radius: 6px 6px 0 0; padding: 9px 14px; }',
        '.stTabs [data-baseweb="tab"]:hover { color: #005AAC !important; background: rgba(0,90,172,0.04) !important; }',
        '.stTabs [aria-selected="true"] { color: #005AAC !important; background: transparent !important; border-bottom: 2px solid #005AAC !important; }',
        '.stTabs [data-baseweb="tab-highlight"] { background-color: #005AAC !important; height: 2px !important; }',
        # Compact Site Explorer Target Bar (Replaces Data Studio Hero Banner)
        ".cnxt-topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 8px 14px; margin-bottom: 12px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }",
        ".cnxt-topbar-left { display: flex; align-items: center; gap: 12px; flex-wrap: wrap; }",
        ".cnxt-domain-pill { display: inline-flex; align-items: center; gap: 8px; font-family: var(--font-mono); font-size: 0.90rem; font-weight: 600; color: #0F172A; background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 7px; padding: 5px 11px; }",
        ".cnxt-live-dot { width: 8px; height: 8px; border-radius: 999px; background: #10B981; box-shadow: 0 0 0 3px rgba(16,185,129,0.20); display: inline-block; }",
        ".cnxt-topbar-meta { font-size: 0.79rem; color: #475569; display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }",
        ".cnxt-chip { display: inline-flex; align-items: center; gap: 5px; font-family: var(--font-mono); font-size: 0.70rem; font-weight: 600; padding: 3px 8px; border-radius: 5px; border: 1px solid #E2E8F0; background: #F8FAFC; color: #334155; white-space: nowrap; flex-shrink: 0; line-height: 1.2; }",
        ".cnxt-chip-ok { background: #ECFDF5; border-color: #A7F3D0; color: #065F46; }",
        ".cnxt-chip-ai { background: #EEF2FF; border-color: #C7D2FE; color: #3730A3; }",
        ".cnxt-chip-warn { background: #FFFBEB; border-color: #FDE68A; color: #92400E; }",
        ".cnxt-chip-red { background: #FEF2F2; border-color: #FECACA; color: #991B1B; }",
        ".cnxt-chip-blue { background: #EFF6FF; border-color: #BFDBFE; color: #1E40AF; }",
        # Unified SaaS Workspace Page Header
        ".cnxt-page-hdr { margin-bottom: 12px; display: flex; align-items: flex-start; gap: 13px; }",
        ".cnxt-hdr-icon { width: 40px; height: 40px; min-width: 40px; border-radius: 10px; display: flex; align-items: center; justify-content: center; margin-top: 2px; border: 1px solid #E2E8F0; box-shadow: 0 1px 2px rgba(15,23,42,0.05); }",
        ".cnxt-kpi-lbl-left { display: inline-flex; align-items: center; gap: 6px; }",
        ".cnxt-kpi-ico { color: #64748B; display: inline-flex; align-items: center; }",
        ".cnxt-ai-card-ico { display: inline-flex; align-items: center; justify-content: center; width: 22px; height: 22px; min-width: 22px; border-radius: 6px; margin-right: 6px; }",
        'section[data-testid="stSidebar"] .stButton > button [data-testid="stIconMaterial"] { font-size: 1.05rem !important; color: #94A3B8 !important; }',
        'section[data-testid="stSidebar"] .stButton > button:hover [data-testid="stIconMaterial"] { color: #E2E8F0 !important; }',
        'section[data-testid="stSidebar"] .stButton > button[kind="primary"] [data-testid="stIconMaterial"] { color: #38BDF8 !important; }',
        '.stTabs [data-baseweb="tab"] [data-testid="stIconMaterial"] { font-size: 0.98rem !important; vertical-align: -2px; margin-right: 2px; }',
        '.stApp [data-testid="stMain"] h4 [data-testid="stIconMaterial"], .stApp [data-testid="stMain"] h5 [data-testid="stIconMaterial"] { color: #005AAC !important; font-size: 1.08rem !important; vertical-align: -3px; margin-right: 4px; }',
        ".cnxt-breadcrumb { font-family: var(--font-mono); font-size: 0.69rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.11em; color: #005AAC; margin-bottom: 2px; }",
        ".cnxt-page-title { font-size: 1.38rem; font-weight: 700; color: #0F172A; letter-spacing: -0.025em; margin: 0; line-height: 1.25; }",
        ".cnxt-page-sub { font-size: 0.85rem; color: #64748B; margin: 3px 0 0 0; line-height: 1.45; }",
        # Unified Connected SaaS KPI Stat Strip (Ahrefs / Semrush Overview Bar)
        ".cnxt-kpi-strip { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; overflow: hidden; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }",
        ".cnxt-kpi-cell { padding: 14px 16px; border-right: 1px solid #F1F5F9; display: flex; flex-direction: column; justify-content: space-between; gap: 4px; }",
        ".cnxt-kpi-cell:last-child { border-right: none; }",
        ".cnxt-kpi-lbl { font-size: 0.72rem; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.05em; display: flex; align-items: center; justify-content: space-between; gap: 6px; }",
        ".cnxt-kpi-val { font-family: var(--font-mono); font-variant-numeric: tabular-nums; font-size: 1.48rem; font-weight: 700; color: #0F172A; line-height: 1.15; letter-spacing: -0.02em; }",
        ".cnxt-kpi-sub { font-size: 0.74rem; color: #64748B; line-height: 1.3; }",
        # Ahrefs-Style SERP Position Distribution Strip
        ".cnxt-serp-box { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 13px 16px; margin-bottom: 14px; box-shadow: 0 1px 2px rgba(15,23,42,0.04); }",
        ".cnxt-serp-hdr { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }",
        ".cnxt-serp-title { font-size: 0.80rem; font-weight: 600; color: #0F172A; }",
        ".cnxt-serp-legend { display: flex; flex-wrap: wrap; gap: 14px; font-size: 0.76rem; color: #334155; font-family: var(--font-mono); }",
        ".cnxt-serp-bar { display: flex; height: 10px; border-radius: 999px; overflow: hidden; background: #F1F5F9; gap: 2px; }",
        ".cnxt-dot { width: 8px; height: 8px; border-radius: 2px; display: inline-block; margin-right: 5px; }",
        # Standard Streamlit Metrics Refined (For secondary sub-sections)
        'div[data-testid="stMetric"] { background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 9px; padding: 12px 14px; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); }',
        'div[data-testid="stMetric"] label { font-family: var(--font-sans) !important; font-size: 0.71rem !important; font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.05em !important; color: #64748B !important; }',
        'div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-family: var(--font-mono) !important; font-variant-numeric: tabular-nums; color: #0F172A !important; font-weight: 700 !important; font-size: 1.42rem !important; }',
        # Refined SaaS Inspector & Context Banners
        ".cnxt-callout { background-color: #F8FAFC; border: 1px solid #E2E8F0; border-left: 3px solid #005AAC; border-radius: 8px; padding: 12px 16px; margin: 6px 0 12px 0; color: #1E293B; font-size: 0.85rem; line-height: 1.55; }",
        ".cnxt-callout strong { color: #0F172A; }",
        ".cnxt-callout code { background: #EFF6FF; color: #1E40AF; padding: 1px 5px; border-radius: 4px; font-family: var(--font-mono); font-size: 0.78rem; }",
        ".cnxt-sec-hdr { display: flex; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 8px; padding-bottom: 8px; border-bottom: 1px solid #F1F5F9; }",
        ".cnxt-sec-title { font-size: 0.94rem; font-weight: 700; color: #0F172A; margin: 0; }",
        ".cnxt-sec-sub { color: #64748B !important; font-size: 0.82rem; margin: 2px 0 10px 0; }",
        ".cnxt-info-card { background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; padding: 18px 20px; margin-bottom: 12px; color: #1E293B; font-size: 0.86rem; line-height: 1.6; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); }",
        ".cnxt-info-card h3 { margin-top: 0 !important; margin-bottom: 8px !important; font-size: 0.98rem !important; color: #0F172A !important; }",
        ".cnxt-info-card ul { margin: 6px 0 8px 18px; padding: 0; }",
        ".cnxt-info-card li { margin-bottom: 5px; }",
        ".cnxt-timing-box { background-color: #FFFBEB; border: 1px solid #FDE68A; border-left: 3px solid #D97706; border-radius: 8px; padding: 11px 14px; margin: 10px 0; color: #78350F; font-size: 0.83rem; line-height: 1.5; }",
        ".cnxt-score-bar-bg { width: 100%; height: 9px; background: #E2E8F0; border-radius: 999px; overflow: hidden; margin-top: 6px; }",
        # Login Split Card
        ".cnxt-auth-brand { background: linear-gradient(160deg, #0B1221 0%, #071739 60%, #0B2457 100%); color: #F8FAFC; border-radius: 12px; padding: 28px 28px; border: 1px solid rgba(148,163,184,0.18); box-shadow: 0 12px 30px rgba(7,23,57,0.16); height: 100%; }",
        ".cnxt-auth-brand h2 { color: #FFFFFF !important; font-size: 1.45rem !important; margin: 14px 0 8px 0 !important; }",
        ".cnxt-auth-brand p { color: #CBD5E1 !important; font-size: 0.88rem; line-height: 1.55; margin-bottom: 16px; }",
        ".cnxt-auth-feat { display: flex; gap: 10px; align-items: flex-start; padding: 9px 11px; border-radius: 8px; background: rgba(255,255,255,0.04); border: 1px solid rgba(148,163,184,0.14); margin-bottom: 8px; font-size: 0.82rem; color: #E2E8F0; line-height: 1.45; }",
        ".cnxt-auth-feat strong { color: #FFFFFF; }",
        # Multiselect Tags & Dataframe Polish
        'span[data-baseweb="tag"] { background-color: #EFF6FF !important; color: #1E40AF !important; border: 1px solid #BFDBFE !important; border-radius: 5px !important; font-size: 0.78rem !important; font-weight: 600 !important; }',
        'span[data-baseweb="tag"] svg { fill: #1E40AF !important; }',
        '[data-testid="stDataFrame"] { border: 1px solid #E2E8F0; border-radius: 8px; overflow: hidden; }',
        # Plain-English Coach Strip (For Non-SEO / Non-Paid Team Members)
        ".cnxt-coach-card { background: linear-gradient(90deg, #F0F9FF 0%, #F8FAFC 100%); border: 1px solid #BAE6FD; border-left: 4px solid #005AAC; border-radius: 10px; padding: 11px 15px; margin-bottom: 13px; box-shadow: 0 1px 2px rgba(15,23,42,0.03); }",
        ".cnxt-coach-top { display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }",
        ".cnxt-coach-pill { display: inline-flex; align-items: center; gap: 6px; font-family: var(--font-mono); font-size: 0.68rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: #0369A1; background: #E0F2FE; border: 1px solid #BAE6FD; padding: 2px 8px; border-radius: 5px; }",
        ".cnxt-coach-role { font-size: 0.74rem; font-weight: 600; color: #475569; }",
        ".cnxt-coach-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }",
        ".cnxt-coach-col { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 7px; padding: 9px 11px; font-size: 0.80rem; color: #334155; line-height: 1.45; }",
        ".cnxt-coach-col strong { display: block; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.04em; color: #005AAC; margin-bottom: 3px; }",
    ]
    _inject_html_safe("<style>\n" + "\n".join(css_rules) + "\n</style>")


inject_connext_brand_css()


def style_plotly_light(fig: go.Figure, height: int = 340, legend_bottom: bool = False, unified_hover: bool = False) -> go.Figure:
    layout_kwargs = dict(
        height=height,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, sans-serif", color="#0F172A", size=12),
        xaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", tickfont=dict(color="#475569", size=11), title_font=dict(color="#475569", size=11), zeroline=False),
        yaxis=dict(gridcolor="#F1F5F9", linecolor="#E2E8F0", tickfont=dict(color="#475569", size=11), title_font=dict(color="#475569", size=11), zeroline=False),
        hoverlabel=dict(bgcolor="#0B1221", bordercolor="#1E293B", font=dict(family="Inter, sans-serif", size=12, color="#F8FAFC")),
    )
    if legend_bottom:
        layout_kwargs["legend"] = dict(orientation="h", y=-0.20, x=0, font=dict(color="#334155", size=11), title="")
    if unified_hover:
        layout_kwargs["hovermode"] = "x unified"
    fig.update_layout(**layout_kwargs)
    return fig



# ==============================================================================
# ENTERPRISE INLINE SVG ICON SYSTEM (MONOCHROME LUCIDE-STYLE, ZERO EMOJIS)
# ==============================================================================
_SVG_PATHS = {
    "radar": '<circle cx="12" cy="12" r="9"/><path d="M12 3v9l6 3"/><circle cx="12" cy="12" r="4"/>',
    "audit": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
    "sparkles": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3z"/><path d="M19 3v4M21 5h-4M5 17v3M6.5 18.5h-3"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "megaphone": '<path d="M3 11v2a1 1 0 0 0 1 1h2l5 4V6L6 10H4a1 1 0 0 0-1 1z"/><path d="M16 8.8a4 4 0 0 1 0 6.4"/><path d="M19 6a8 8 0 0 1 0 12"/>',
    "sitemap": '<rect x="9" y="3" width="6" height="4" rx="1"/><rect x="2" y="17" width="6" height="4" rx="1"/><rect x="9" y="17" width="6" height="4" rx="1"/><rect x="16" y="17" width="6" height="4" rx="1"/><path d="M12 7v5M5 17v-5h14v5"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "trending": '<polyline points="23 6 13.5 15.5 8.5 10.5 1 18"/><polyline points="17 6 23 6 23 12"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "zap": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "eye": '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
    "rank": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "link": '<path d="M10 13a5 5 0 0 0 7.54.54l3-3a5 5 0 0 0-7.07-7.07l-1.72 1.71"/><path d="M14 11a5 5 0 0 0-7.54-.54l-3 3a5 5 0 0 0 7.07 7.07l1.71-1.71"/>',
    "globe": '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/>',
}


def svg_icon(name: str, size: int = 16, color: str = "currentColor", stroke: float = 1.9) -> str:
    body = _SVG_PATHS.get(name, _SVG_PATHS["radar"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
        f'style="flex-shrink:0;display:inline-block;">{body}</svg>'
    )


def _infer_kpi_icon(label: str) -> str:
    low = str(label or "").lower()
    if any(k in low for k in ("decay", "risk", "split", "block")):
        return "alert"
    if any(k in low for k in ("ai ", "aio", "faq", "new weekly", "prompt")):
        return "sparkles"
    if any(k in low for k in ("rank", "position", "ctr")):
        return "rank"
    if any(k in low for k in ("impr", "click", "visibility")):
        return "eye"
    if any(k in low for k in ("link",)):
        return "link"
    if any(k in low for k in ("sitemap", "index", "archive")):
        return "sitemap"
    if any(k in low for k in ("ad", "bofu", "rival", "auction", "serpapi")):
        return "megaphone"
    if any(k in low for k in ("gap", "blog", "page", "refresh", "depth")):
        return "file"
    if any(k in low for k in ("velocity", "surge", "surging")):
        return "trending"
    return "target"


def _infer_header_icon(breadcrumb: str) -> tuple[str, str, str]:
    b = str(breadcrumb or "").upper()
    if "OVERVIEW" in b:
        return "radar", "#EFF6FF", "#005AAC"
    if "SITE AUDIT" in b:
        return "audit", "#FEF2F2", "#DC2626"
    if "AI & AEO" in b:
        return "sparkles", "#EEF2FF", "#4F46E5"
    if "CONTENT" in b and "COMPETITIVE" not in b:
        return "layers", "#ECFDF5", "#059669"
    if "PPC BUILDER" in b:
        return "target", "#FFFBEB", "#D97706"
    if "COMPETITIVE INTEL / PAID" in b:
        return "megaphone", "#FFF7ED", "#EA580C"
    if "SITEMAPS" in b:
        return "sitemap", "#EFF6FF", "#005AAC"
    if "CORE UPDATE" in b:
        return "trending", "#FEF2F2", "#B91C1C"
    if "STRATEGY" in b or "STUDIO" in b:
        return "file", "#EEF2FF", "#4F46E5"
    return "book", "#F1F5F9", "#334155"


def render_kpi_strip(items: list[dict]):
    """Renders a unified, connected SaaS KPI metric bar (Ahrefs / Semrush style)."""
    cells = []
    for it in items:
        pill_html = ""
        if it.get("pill"):
            tone = it.get("tone", "blue")
            pill_cls = {
                "ok": "cnxt-chip cnxt-chip-ok",
                "warn": "cnxt-chip cnxt-chip-warn",
                "red": "cnxt-chip cnxt-chip-red",
                "ai": "cnxt-chip cnxt-chip-ai",
                "blue": "cnxt-chip cnxt-chip-blue",
            }.get(tone, "cnxt-chip")
            pill_html = f'<span class="{pill_cls}">{html.escape(str(it["pill"]))}</span>'
        sub_html = f'<div class="cnxt-kpi-sub">{html.escape(str(it["sub"]))}</div>' if it.get("sub") else ""
        ico_name = it.get("icon") or _infer_kpi_icon(it["label"])
        ico_html = f'<span class="cnxt-kpi-ico">{svg_icon(ico_name, size=14, color="#64748B")}</span>'
        cells.append(
            f'<div class="cnxt-kpi-cell">'
            f'<div class="cnxt-kpi-lbl"><span class="cnxt-kpi-lbl-left">{ico_html}<span>{html.escape(str(it["label"]))}</span></span>{pill_html}</div>'
            f'<div class="cnxt-kpi-val">{html.escape(str(it["value"]))}</div>'
            f'{sub_html}'
            f'</div>'
        )
    st.markdown(f'<div class="cnxt-kpi-strip">{"".join(cells)}</div>', unsafe_allow_html=True)


def render_serp_distribution_bar(trends_df: pd.DataFrame):
    """Renders an Ahrefs / Semrush style SERP Position Distribution segmented bar."""
    if trends_df is None or trends_df.empty:
        return
    valid = trends_df[trends_df["connext_org_pos"] > 0]
    total = len(valid)
    if total == 0:
        return
    c_top3 = int((valid["connext_org_pos"] <= 3.0).sum())
    c_p1 = int(((valid["connext_org_pos"] > 3.0) & (valid["connext_org_pos"] <= 10.0)).sum())
    c_p2 = int(((valid["connext_org_pos"] > 10.0) & (valid["connext_org_pos"] <= 20.0)).sum())
    c_p3 = int((valid["connext_org_pos"] > 20.0).sum())

    segs = [
        ("Top 3 (#1–3)", c_top3, "#059669"),
        ("Page 1 (#4–10)", c_p1, "#005AAC"),
        ("Page 2 (#11–20)", c_p2, "#E58B25"),
        ("Page 3+ (#21+)", c_p3, "#94A3B8"),
    ]
    bar_parts = []
    leg_parts = []
    for lbl, cnt, col in segs:
        pct = round((cnt / total) * 100, 1)
        if cnt > 0:
            bar_parts.append(f'<div style="width:{pct}%;background:{col};height:100%;" title="{lbl}: {cnt} ({pct}%)"></div>')
        leg_parts.append(f'<span><span class="cnxt-dot" style="background:{col};"></span>{lbl}: <strong>{cnt}</strong> ({pct:.0f}%)</span>')

    st.markdown(
        f'<div class="cnxt-serp-box">'
        f'<div class="cnxt-serp-hdr">'
        f'<div class="cnxt-serp-title">SERP Organic Position Distribution ({total} Ranking Topics)</div>'
        f'<div class="cnxt-serp-legend">{"".join(leg_parts)}</div>'
        f'</div>'
        f'<div class="cnxt-serp-bar">{"".join(bar_parts)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_workspace_header(breadcrumb: str, title: str, subtitle: str, guide_what: str, guide_expect: str, guide_act: str):
    """Renders an enterprise SaaS workspace header with a 40x40 tinted SVG icon tile, breadcrumb, title & Guide popover."""
    ico_key, bg_hex, fg_hex = _infer_header_icon(breadcrumb)
    hc1, hc2 = st.columns([5.0, 1.1])
    with hc1:
        st.markdown(
            f'<div class="cnxt-page-hdr">'
            f'<div class="cnxt-hdr-icon" style="background:{bg_hex};border-color:{fg_hex}28;">{svg_icon(ico_key, size=20, color=fg_hex, stroke=2.0)}</div>'
            f'<div>'
            f'<div class="cnxt-breadcrumb">{html.escape(breadcrumb)}</div>'
            f'<div class="cnxt-page-title">{html.escape(title)}</div>'
            f'<div class="cnxt-page-sub">{html.escape(subtitle)}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with hc2:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if hasattr(st, "popover"):
            with st.popover("Module Guide", icon=":material/menu_book:", width="stretch"):
                st.markdown(f"**What You Are Looking At**\n\n{guide_what}")
                st.markdown(f"**What to Expect**\n\n{guide_expect}")
                st.markdown(f"**How to Act**\n\n{guide_act}")
        else:
            with st.expander("Guide", expanded=False):
                st.markdown(f"**What:** {guide_what}\n\n**Expect:** {guide_expect}\n\n**Act:** {guide_act}")


def render_plain_english_guide(what_it_shows: str, how_to_read: str, next_step: str, role_tag: str = "For Everyone"):
    """Compact, zero-jargon 3-column coach bar shown at the top of each module when Plain-English Guide Mode is enabled."""
    if not st.session_state.get("sb_plain_english_mode", True):
        return
    st.markdown(
        f'<div class="cnxt-coach-card">'
        f'<div class="cnxt-coach-top">'
        f'<span class="cnxt-coach-pill">{svg_icon("book", size=12, color="#0369A1", stroke=2.1)} PLAIN-ENGLISH QUICK GUIDE</span>'
        f'<span class="cnxt-coach-role">Best for: {html.escape(role_tag)} &nbsp;•&nbsp; Toggle off anytime in Sidebar → Workspace Settings</span>'
        f'</div>'
        f'<div class="cnxt-coach-grid">'
        f'<div class="cnxt-coach-col"><strong>1. What You Are Looking At</strong>{what_it_shows}</div>'
        f'<div class="cnxt-coach-col"><strong>2. How to Read the Numbers</strong>{how_to_read}</div>'
        f'<div class="cnxt-coach-col"><strong>3. What to Do Next</strong>{next_step}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_goal_launcher(key_prefix: str = "gl"):
    """1-click business-goal router so non-SEO/non-Paid team members jump straight to the right workspace."""
    goals = [
        ("Pull a Leadership Report", "strategy_studio", ":material/summarize:", "Export date-filtered executive summary, Excel & AI narrative"),
        ("Pick a Blog to Write / Update", "content", ":material/article:", "See missing topics, page refreshes & Page 1 internal links"),
        ("Find Paid Ads Keywords", "paid_ads", ":material/campaign:", "Get ready-to-buy B2B keywords, negatives & RSA ad copy"),
        ("Check Core Update Impact", "core_updates", ":material/timeline:", "See how 2025–2026 Google Core Updates moved organic clicks, Google rank, industries, pages & countries"),
        ("Fix Pages Losing Traffic", "pages", ":material/troubleshoot:", "Spot slipping Google pages & grade live Webflow HTML"),
        ("Spy on 12 Competitors", "comp_blogs", ":material/hub:", "Audit rival blogs, Google Trends, Bing & US Ad Libraries"),
    ]
    cols = st.columns(len(goals))
    for col, (lbl, target_mod, ico, tip) in zip(cols, goals):
        col.button(
            lbl,
            icon=ico,
            key=f"{key_prefix}_go_{target_mod}",
            help=tip,
            width="stretch",
            on_click=_select_nav_module,
            args=(target_mod,),
        )




def render_segmented(label: str, options: list[str], default: str, key: str) -> str:
    """Renders a modern SaaS segmented control (Streamlit 1.40+) with graceful fallback to horizontal radio."""
    if hasattr(st, "segmented_control"):
        val = st.segmented_control(label, options=options, default=default, key=key, label_visibility="collapsed")
        return val if val in options else default
    idx = options.index(default) if default in options else 0
    return st.radio(label, options=options, index=idx, horizontal=True, key=key, label_visibility="collapsed")


def _build_insight_tag_html(tag: str, tone: str) -> str:
    cls_map = {
        "ok": "cnxt-chip cnxt-chip-ok",
        "warn": "cnxt-chip cnxt-chip-warn",
        "red": "cnxt-chip cnxt-chip-red",
        "ai": "cnxt-chip cnxt-chip-ai",
        "blue": "cnxt-chip cnxt-chip-blue",
    }
    return f'<span class="{cls_map.get(tone, "cnxt-chip")}">{html.escape(tag)}</span>'


def render_ai_insights_panel(
    module_id: str,
    section_title: str,
    findings: list[dict],
    gemini_context: dict | None = None,
    gemini_key: str = "",
    auto_run_gemini: bool = False,
):
    """
    Renders an auto-generated, data-grounded AI Insights & Findings intelligence card for every workspace,
    paired with an optional 1-click (or auto-run) Deep Gemini AI Analyst synthesis cached 24h per filter state.
    """
    if not findings:
        return

    tone_icon_map = {
        "ok": ("check", "#ECFDF5", "#059669"),
        "red": ("alert", "#FEF2F2", "#DC2626"),
        "warn": ("zap", "#FFFBEB", "#D97706"),
        "ai": ("sparkles", "#EEF2FF", "#4F46E5"),
        "blue": ("trending", "#EFF6FF", "#005AAC"),
    }
    cards_html = []
    for f_item in findings[:4]:
        tone = f_item.get("tone", "blue")
        f_ico, f_bg, f_fg = tone_icon_map.get(tone, ("trending", "#EFF6FF", "#005AAC"))
        tag_html = _build_insight_tag_html(f_item.get("tag", "INSIGHT"), tone)
        act_html = f'<div class="cnxt-ai-item-act">→ {html.escape(str(f_item["action"]))}</div>' if f_item.get("action") else ""
        cards_html.append(
            f'<div class="cnxt-ai-item">'
            f'<div class="cnxt-ai-item-top">'
            f'<span style="display:inline-flex;align-items:center;">'
            f'<span class="cnxt-ai-card-ico" style="background:{f_bg};">{svg_icon(f_ico, size=13, color=f_fg, stroke=2.1)}</span>'
            f'<span class="cnxt-ai-item-title">{html.escape(str(f_item["title"]))}</span>'
            f'</span>{tag_html}</div>'
            f'<div class="cnxt-ai-item-body">{f_item["body_html"]}</div>'
            f'{act_html}'
            f'</div>'
        )

    st.markdown(
        f'<div class="cnxt-ai-panel">'
        f'<div class="cnxt-ai-hdr">'
        f'<div class="cnxt-ai-hdr-left">'
        f'<span class="cnxt-ai-badge">{svg_icon("sparkles", size=12, color="#FFFFFF", stroke=2.1)} AI INSIGHTS &amp; FINDINGS</span>'
        f'<span class="cnxt-ai-title">{html.escape(section_title)}</span>'
        f'</div>'
        f'<span class="cnxt-ai-sub">{len(findings)} live {"signal" if len(findings) == 1 else "signals"} auto-detected</span>'
        f'</div>'
        f'<div class="cnxt-ai-grid">{"".join(cards_html)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if gemini_context and gemini_key:
        ctx_json = json.dumps(gemini_context, sort_keys=True, default=str)
        sig = hashlib.md5(f"{module_id}|{ctx_json}".encode("utf-8")).hexdigest()[:10]
        state_k = f"ai_deep_insight_{module_id}_{sig}"
        gem_mode = st.session_state.get("sb_ai_analyst_mode", "balanced")

        def _run_synthesis():
            prompt = f"""You are Principal SEO, AEO & Paid Growth Analyst for Connext Global Solutions (US-focused co-managed offshore/nearshore BPO & staffing across Philippines, Colombia, Mexico, India).
Analyze the live verified dataset snapshot from the '{section_title}' workspace below. Use ONLY the exact numbers provided—never invent metrics.

Dataset Snapshot:
{ctx_json}

Return a crisp, high-signal executive analysis in Markdown (under 180 words):
- **Core Strategic Takeaway:** 1–2 sentences synthesizing the biggest pattern or shift in this view.
- **Hidden Opportunity or Risk:** 1 non-obvious insight connecting the numbers (e.g., funnel mismatch, CTR leakage, AI Overview exposure, or competitor gap).
- **Top 3 Immediate Actions This Week:** 3 tight bullets naming exact topics, URLs, or competitors from the data."""
            txt, mod = query_gemini_deep_ai(prompt, gemini_key, mode=gem_mode)
            st.session_state[state_k] = (txt, mod)

        if auto_run_gemini and state_k not in st.session_state:
            with st.spinner(f"Gemini AI Analyst synthesizing findings for {section_title}..."):
                _run_synthesis()

        act_c1, act_c2 = st.columns([3.8, 1.35])
        if state_k in st.session_state:
            g_txt, g_mod = st.session_state[state_k]
            if g_txt:
                act_c1.caption(f"Gemini Deep Analyst active (`{g_mod}` • cached 24h for this filter view)")
                if act_c2.button("Hide Deep Analysis", key=f"btn_hide_ai_{module_id}_{sig}", width="stretch"):
                    st.session_state.pop(state_k, None)
                    st.rerun()
                with st.container(border=True):
                    st.markdown(f"**✦ Gemini AI Strategic Synthesis** `({g_mod})`")
                    st.markdown(g_txt)
            else:
                st.warning(g_mod)
        else:
            act_c1.caption("Instant data findings above update live with your filters. Click to run deeper Gemini AI synthesis on this exact view.")
            if act_c2.button("Deepen with Gemini AI", icon=":material/auto_awesome:", type="primary", key=f"btn_deep_ai_{module_id}_{sig}", width="stretch"):
                with st.spinner(f"Running Gemini AI Analyst on {section_title}..."):
                    _run_synthesis()
                st.rerun()


def build_overview_insights(vdf: pd.DataFrame, f_decay: pd.DataFrame, raw_df: pd.DataFrame, all_cal_dates: pd.DatetimeIndex, brand_new_ai_badge: int, horizon_lbl: str) -> tuple[list[dict], dict]:
    findings = []
    _use_30d = "This Month" in str(horizon_lbl)
    _imp_c = "impressions_30d" if _use_30d else "impressions_7d"
    _clk_c = "clicks_30d" if _use_30d else "clicks_7d"
    _ctr_c = "real_ctr_30d_%" if _use_30d else "real_ctr_7d_%"
    _w_lbl = "30d" if _use_30d else "7d"
    ctx = {"horizon": horizon_lbl, "metric_window": _w_lbl, "surging_topics": len(vdf), "decay_alerts": len(f_decay), "new_weekly_ai_queries": brand_new_ai_badge}
    if vdf is None or vdf.empty:
        return [
            {
                "tag": "SCOPE",
                "tone": "warn",
                "title": f"No Surging Topics Under '{horizon_lbl}'",
                "body_html": "No B2B topic clusters meet your current horizon + filter criteria. Broaden the Surge Window to <strong>All Surging</strong> or reset filters.",
                "action": "Switch to All Surging or inspect Content Decay Alerts",
            }
        ], ctx

    top_row = vdf.sort_values(_imp_c, ascending=False).iloc[0]
    findings.append({
        "tag": "MOMENTUM LEADER",
        "tone": "blue",
        "title": f"Top Surging Topic: {trunc_text(top_row['topic'].title(), 42)}",
        "body_html": f"<strong>{top_row[_imp_c]:,}</strong> {_w_lbl} impr. &amp; <strong>{top_row[_clk_c]:,}</strong> clicks ({html.escape(str(top_row['signed_growth']))}) in <strong>{html.escape(str(top_row['sector']))}</strong> at <strong>{html.escape(str(top_row['google_rank_label']))}</strong>.",
        "action": f"Next step: {top_row['team_action']} ({url_to_path(top_row['recommended_money_page'])})",
    })

    sd_df = vdf[vdf["is_striking_distance"]].sort_values(_imp_c, ascending=False)
    if not sd_df.empty:
        sd0 = sd_df.iloc[0]
        findings.append({
            "tag": "QUICK WIN",
            "tone": "ok",
            "title": f"{len(sd_df)} Topics in Striking Distance (#4–#15)",
            "body_html": f"Biggest Page-1/2 push opportunity: <strong>{html.escape(sd0['topic'])}</strong> ({sd0[_imp_c]:,} {_w_lbl} impr., <strong>{sd0[_ctr_c]:.2f}%</strong> CTR, {html.escape(str(sd0['google_rank_label']))}).",
            "action": "Optimize Title/H1, add FAQ schema & internal blog links to enter Top 3",
        })

    # Non-Branded Acquisition Share (matches 7d or 30d window, safe for short custom periods)
    _nb_days = min(30, len(all_cal_dates)) if _use_30d else min(7, len(all_cal_dates))
    if not raw_df.empty and len(all_cal_dates) >= 1 and _nb_days >= 1:
        wk_slice = raw_df[raw_df["date"].isin(all_cal_dates[-_nb_days:])]
        nb_imp = int(wk_slice[~wk_slice["is_branded"]]["impressions"].sum())
        tot_imp = max(int(wk_slice["impressions"].sum()), 1)
        nb_pct = round((nb_imp / tot_imp) * 100, 1)
        sec_top = vdf.groupby("sector")[_imp_c].sum().sort_values(ascending=False)
        dom_vert = sec_top.index[0]
        dom_share = round((sec_top.iloc[0] / max(vdf[_imp_c].sum(), 1)) * 100, 1)
        findings.append({
            "tag": "ACQUISITION MIX",
            "tone": "ai",
            "title": f"Non-Branded Share ({_w_lbl}): {nb_pct:.1f}% • Lead: {trunc_text(dom_vert, 22)}",
            "body_html": f"<strong>{html.escape(str(dom_vert))}</strong> accounts for <strong>{dom_share:.0f}%</strong> of surging {_w_lbl} impressions ({int(sec_top.iloc[0]):,}). Plus <strong>{brand_new_ai_badge:,}</strong> brand-new weekly AI queries detected.",
            "action": "Review AI Overview & New Queries workspace for fresh long-tail prompts",
        })
        ctx["non_branded_share_pct"] = nb_pct
        ctx["lead_vertical"] = dom_vert

    bofu_cnt = int((vdf["funnel"] == "BOFU — Ready to Buy").sum())
    bofu_gaps = int(((vdf["funnel"] == "BOFU — Ready to Buy") & ((vdf["connext_org_pos"] <= 0) | (vdf["connext_org_pos"] > 5.0))).sum())
    if not f_decay.empty:
        d0 = f_decay.iloc[0]
        findings.append({
            "tag": "RISK & REVENUE",
            "tone": "red",
            "title": f"{len(f_decay)} Decay Alerts vs. {bofu_gaps} Uncaptured BOFU Topics",
            "body_html": f"Top slipping topic: <strong>{html.escape(str(d0['Topic']))}</strong> ({html.escape(str(d0['Impr. Change']))} impr., {html.escape(str(d0['Prior Rank']))} → {html.escape(str(d0['Current Rank']))}). Meanwhile <strong>{bofu_gaps}</strong> of {bofu_cnt} BOFU topics rank below #5.",
            "action": "Refresh slipping URLs in Site Audit & cover BOFU gaps via Paid Search",
        })
    else:
        findings.append({
            "tag": "REVENUE INTENT",
            "tone": "warn",
            "title": f"{bofu_cnt} BOFU Ready-to-Buy Topics Active",
            "body_html": f"<strong>{bofu_gaps}</strong> high-intent BOFU topics currently rank below #5 organically—prime targets for immediate Google &amp; Bing Search capture.",
            "action": "Open Paid Search & PPC Builder to launch BOFU Exact/Phrase campaigns",
        })

    ctx["top_5_surging"] = vdf.head(5)[["topic", "sector", "funnel", _imp_c, _clk_c, _ctr_c, "signed_growth", "google_rank_label", "team_action"]].to_dict(orient="records")
    ctx["top_3_decay"] = f_decay.head(3)[["Topic", "Vertical", "Impr. Change", "Prior Rank", "Current Rank"]].to_dict(orient="records") if not f_decay.empty else []
    return findings, ctx


def build_pages_insights(f_trends: pd.DataFrame, f_decay: pd.DataFrame, live_df: pd.DataFrame) -> tuple[list[dict], dict]:
    findings = []
    ctx = {"decay_count": len(f_decay), "live_sitemap_urls": len(live_df)}
    if not f_decay.empty:
        live_decay_only = f_decay[f_decay["Page Type"] != "Archived / Historical URL"]
        arch_cnt = int((f_decay["Page Type"] == "Archived / Historical URL").sum())
        d0 = live_decay_only.iloc[0] if not live_decay_only.empty else f_decay.iloc[0]
        is_arch = str(d0["Page Type"]) == "Archived / Historical URL"
        arch_note = f" ({arch_cnt} archived/migrated URLs also need 301 checks.)" if (arch_cnt > 0 and not is_arch) else ""
        findings.append({
            "tag": "301 REDIRECT CHECK" if is_arch else "DECAY PRIORITY",
            "tone": "warn" if is_arch else "red",
            "title": f"Highest-Impact Slip: {trunc_text(str(d0['Topic']).title(), 36)}",
            "body_html": f"Dropped <strong>{html.escape(str(d0['Impr. Change']))}</strong> ({html.escape(str(d0['Prior Rank']))} → {html.escape(str(d0['Current Rank']))}) on <code>{html.escape(url_to_path(str(d0['Affected Page'])))}</code> ({html.escape(str(d0['Page Type']))}).{arch_note}",
            "action": "Verify 301 redirect to live Webflow page" if is_arch else "Run Live On-Page Audit & refresh H1/H2s + stats in Webflow",
        })
        ctx["top_decay"] = f_decay.head(5)[["Topic", "Vertical", "Page Type", "7d Impr.", "Impr. Change", "Prior Rank", "Current Rank", "Affected Page"]].to_dict(orient="records")
    else:
        findings.append({
            "tag": "HEALTHY",
            "tone": "ok",
            "title": "Zero Major Content Decay Alerts",
            "body_html": "No tracked B2B topics lost >=22% real GSC impressions or slipped >=2.5 rank positions over the last 7 days under active filters.",
            "action": "Focus on CTR Quick-Wins and Page-1 expansion below",
        })

    if not f_trends.empty:
        ctr_gap = f_trends[(f_trends["is_striking_distance"]) & (f_trends["real_ctr_7d_%"] < 2.0)].sort_values("impressions_7d", ascending=False)
        if not ctr_gap.empty:
            cg0 = ctr_gap.iloc[0]
            findings.append({
                "tag": "CTR LEAKAGE",
                "tone": "warn",
                "title": f"{len(ctr_gap)} Striking-Distance Topics Under 2% CTR",
                "body_html": f"<strong>{html.escape(cg0['topic'])}</strong> generated <strong>{cg0['impressions_7d']:,}</strong> 7d impr. at {html.escape(str(cg0['google_rank_label']))} but only <strong>{cg0['real_ctr_7d_%']:.2f}%</strong> CTR.",
                "action": f"Rewrite Title & Meta on {url_to_path(cg0['primary_page'])} using Gemini Rewrite",
            })
            ctx["top_ctr_gaps"] = ctr_gap.head(4)[["topic", "impressions_7d", "real_ctr_7d_%", "google_rank_label", "primary_page"]].to_dict(orient="records")

        cann = f_trends[f_trends["is_cannibalized"]].sort_values("impressions_7d", ascending=False)
        if not cann.empty:
            cn0 = cann.iloc[0]
            findings.append({
                "tag": "URL SPLIT",
                "tone": "warn",
                "title": f"{len(cann)} Topics Split Across Multiple URLs",
                "body_html": f"<strong>{html.escape(cn0['topic'])}</strong> splits impressions across <strong>{cn0['ranking_pages_count']}</strong> URLs (top: <code>{html.escape(url_to_path(cn0['primary_page']))}</code>).",
                "action": "Consolidate internal anchor links toward the verified commercial Service Page",
            })
            ctx["cannibalized_topics"] = cann.head(4)[["topic", "ranking_pages_count", "primary_page", "recommended_money_page"]].to_dict(orient="records")

    root_blogs = int((live_df["role"] == "Blog / Guide (Root URL)").sum())
    money_cnt = int(live_df["is_money_page"].sum())
    findings.append({
        "tag": "SITE ARCHITECTURE",
        "tone": "blue",
        "title": f"{money_cnt} Commercial Pages vs. {root_blogs} Root-Level Blogs",
        "body_html": f"Live sitemap contains <strong>{len(live_df):,}</strong> URLs. Root-level migrated articles (<strong>{root_blogs}</strong>) are cleanly separated from true commercial Service/Industry pages (<strong>{money_cnt}</strong>).",
        "action": "Verify blog posts pass internal link equity into commercial Service Pages",
    })
    ctx["site_counts"] = {"commercial_pages": money_cnt, "root_blogs": root_blogs, "total_urls": len(live_df)}
    return findings, ctx


def build_paid_ads_insights(view_ads_topics: pd.DataFrame, rec_kws_df: pd.DataFrame, harvested_neg_df: pd.DataFrame, dow_agg: pd.DataFrame, kp_lookup_dict: dict) -> tuple[list[dict], dict]:
    findings = []
    ctx = {"priority_topics": len(view_ads_topics), "eligible_keywords": len(rec_kws_df), "harvested_negatives": len(harvested_neg_df), "kp_loaded": len(kp_lookup_dict)}
    if not view_ads_topics.empty:
        p0_p1 = view_ads_topics[view_ads_topics["Priority"].str.startswith(("P0", "P1"))]
        top_ad = p0_p1.iloc[0] if not p0_p1.empty else view_ads_topics.iloc[0]
        findings.append({
            "tag": "BID PRIORITY",
            "tone": "warn",
            "title": f"{len(p0_p1)} Urgent P0/P1 Paid Capture Topics",
            "body_html": f"Top immediate ad group: <strong>{html.escape(str(top_ad['Topic']))}</strong> ({int(top_ad['30d Impr. (GSC)']):,} 30d impr., Rank <strong>{html.escape(str(top_ad['Google Rank']))}</strong>) routed to <code>{html.escape(url_to_path(str(top_ad['Target Service Page'])))}</code>.",
            "action": "Launch Exact + Phrase ad group & generate validated RSAs below",
        })
        ctx["top_ad_topics"] = view_ads_topics.head(5)[["Priority", "Topic", "Funnel", "Google Rank", "30d Impr. (GSC)", "Target Service Page"]].to_dict(orient="records")

    if not harvested_neg_df.empty:
        wasted_tot = int(harvested_neg_df.iloc[:, 1].sum())
        top_w = ", ".join(f"<code>{html.escape(str(q))}</code>" for q in harvested_neg_df.iloc[:3, 0].tolist())
        findings.append({
            "tag": "WASTE SHIELD",
            "tone": "red",
            "title": f"{len(harvested_neg_df)} Real Non-B2B Negatives Harvested",
            "body_html": f"Captured <strong>{wasted_tot:,}</strong> wasted GSC impressions from job-seeker/non-B2B searches led by {top_w}.",
            "action": "Export the .txt negative keyword list & apply to all Google/Bing campaigns",
        })
        ctx["top_wasted_negatives"] = harvested_neg_df.head(8).to_dict(orient="records")

    if dow_agg is not None and not dow_agg.empty:
        wk_days = dow_agg[dow_agg["Day"].isin(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"])]
        wk_end = dow_agg[dow_agg["Day"].isin(["Saturday", "Sunday"])]
        top_days = dow_agg.sort_values("impressions", ascending=False).head(2)["Day"].astype(str).tolist()
        _low_day = str(dow_agg.sort_values("impressions", ascending=True).iloc[0]["Day"])
        if not wk_days.empty and not wk_end.empty:
            wk_avg = float(wk_days["impressions"].mean())
            we_avg = float(wk_end["impressions"].mean())
            drop_pct = round(((wk_avg - we_avg) / max(wk_avg, 1.0)) * 100) if wk_avg > 0 else 0
            if drop_pct >= 25:
                _sched_act = "Apply negative weekend bid adjustments (-35% to -55%) & boost peak weekdays"
            elif drop_pct >= 8:
                _sched_act = f"Apply a light -10% to -20% adjustment on {_low_day} & weight bids toward {top_days[0]}"
            else:
                _sched_act = f"Weekend demand stays resilient — keep 7-day coverage & boost {'/'.join(top_days)} bids"
            _we_delta_lbl = f"-{drop_pct}% Sat–Sun drop-off" if drop_pct > 0 else f"+{abs(drop_pct)}% weekend lift"
            findings.append({
                "tag": "AD SCHEDULE",
                "tone": "blue",
                "title": f"Peak B2B Demand: {' & '.join(top_days)}",
                "body_html": f"Weekday search demand averages <strong>{int(round(wk_avg)):,}</strong> impr./day vs. <strong>{int(round(we_avg)):,}</strong> on weekends (<strong>{_we_delta_lbl}</strong>; lowest day: <strong>{_low_day}</strong>).",
                "action": _sched_act,
            })
            ctx["weekend_drop_pct"] = drop_pct
        else:
            _avail_avg = int(round(float(dow_agg["impressions"].mean())))
            findings.append({
                "tag": "AD SCHEDULE",
                "tone": "blue",
                "title": f"Peak B2B Demand: {' & '.join(top_days)}",
                "body_html": f"Selected window averages <strong>{_avail_avg:,}</strong> impr./day (lowest day: <strong>{_low_day}</strong>). No complete weekday + weekend split inside this short range.",
                "action": "Widen the Global Date Picker to >=7 days to calibrate Sat–Sun bid adjustments",
            })
            ctx["weekend_drop_pct"] = None
        ctx["peak_days"] = top_days

    if kp_lookup_dict:
        findings.append({
            "tag": "REAL CPC DATA",
            "tone": "ok",
            "title": f"Keyword Planner Connected ({len(kp_lookup_dict):,} Terms)",
            "body_html": "Real Google monthly search volumes, Top-of-Page bid ranges ($), and competition tiers are merged live into the Paid Keywords table.",
            "action": "Sort Paid Keywords by KP Monthly Searches & bid range to set target CPA caps",
        })
    else:
        findings.append({
            "tag": "CPC FORECAST",
            "tone": "ai",
            "title": "Verify Live CPC Bids ($0 via Keyword Planner)",
            "body_html": f"Export up to 500 cleaned B2B keywords from your <strong>{len(rec_kws_df):,}</strong> GSC keywords into Google Keyword Planner and upload the CSV to unlock real bid ranges.",
            "action": "Use 'Export Clean List for Google Keyword Planner (.txt)' in the Keywords & Negatives tab",
        })
    return findings, ctx


def build_content_insights(truly_new_df: pd.DataFrame, existing_blogs_df: pd.DataFrame, existing_services_df: pd.DataFrame, internal_links_df: pd.DataFrame) -> tuple[list[dict], dict]:
    findings = []
    ctx = {
        "new_gaps": len(truly_new_df),
        "blog_refreshes": len(existing_blogs_df),
        "service_updates": len(existing_services_df),
        "internal_links": len(internal_links_df),
    }
    if not truly_new_df.empty:
        g0 = truly_new_df.iloc[0]
        findings.append({
            "tag": "TOP CONTENT GAP",
            "tone": "ai",
            "title": f"Write First: {trunc_text(str(g0['New Blog Topic to Write']).title(), 38)}",
            "body_html": f"<strong>{int(g0['7d Impr.']):,}</strong> 7d impr. (<strong>{int(g0['30d Impr.']):,}</strong> 30d) in <strong>{html.escape(str(g0['Vertical']))}</strong> with zero dedicated page in <code>sitemap.xml</code>.",
            "action": f"Publish {g0['Suggested Blog URL']} & link to {url_to_path(str(g0['Service Page to Link To']))}",
        })
        ctx["top_new_gaps"] = truly_new_df.head(5)[["New Blog Topic to Write", "Vertical", "Funnel Stage", "7d Impr.", "Service Page to Link To"]].to_dict(orient="records")
    else:
        findings.append({
            "tag": "COVERAGE",
            "tone": "ok",
            "title": "100% Sitemap Coverage on Surging Topics",
            "body_html": "Every surging topic in your current filter already maps to an existing page in <code>connextglobal.com/sitemap.xml</code>.",
            "action": "Prioritize refreshing existing blogs & strengthening internal link equity",
        })

    if not existing_blogs_df.empty:
        qw_b = existing_blogs_df[existing_blogs_df["Priority"].str.startswith("P1")]
        b0 = qw_b.iloc[0] if not qw_b.empty else existing_blogs_df.iloc[0]
        findings.append({
            "tag": "QUICK REFRESH",
            "tone": "blue",
            "title": f"{len(qw_b)} Existing Blogs in Striking Distance",
            "body_html": f"Top refresh: <strong>{html.escape(str(b0['Topic']))}</strong> ({int(b0['7d Impr.']):,} 7d impr., {html.escape(str(b0['Google Rank']))}) on <code>{html.escape(url_to_path(str(b0['Existing Blog Post to Refresh'])))}</code>.",
            "action": "Expand H2s with rising buyer questions & paste FAQPage JSON-LD in Webflow",
        })
        ctx["top_blog_refreshes"] = existing_blogs_df.head(4)[["Topic", "7d Impr.", "Google Rank", "Blog Type", "Existing Blog Post to Refresh"]].to_dict(orient="records")

    if not internal_links_df.empty:
        l0 = internal_links_df.iloc[0]
        findings.append({
            "tag": "LINK EQUITY",
            "tone": "ok",
            "title": f"{len(internal_links_df)} High-Value Blog → Service Links",
            "body_html": f"Top authority pass: link <code>{html.escape(url_to_path(str(l0['Source Blog Post (Edit This Post)'])))}</code> ({int(l0['Source 30d Impr.']):,} 30d impr.) → <code>{html.escape(url_to_path(str(l0['Target Service / Industry Page'])))}</code>.",
            "action": f"Use anchor text '{l0['Anchor Text to Add']}' inside the first 300 words",
        })
        ctx["top_internal_links"] = internal_links_df.head(5).to_dict(orient="records")

    if not existing_services_df.empty:
        s0 = existing_services_df.iloc[0]
        findings.append({
            "tag": "MONEY PAGES",
            "tone": "warn",
            "title": f"{len(existing_services_df)} Commercial Pages Ready for FAQ Schema",
            "body_html": f"Highest-demand service page: <code>{html.escape(url_to_path(str(s0['Service / Industry Page'])))}</code> ({int(s0['7d Impr.']):,} 7d impr., {html.escape(str(s0['Google Rank']))}).",
            "action": "Generate FAQPage JSON-LD in the Writer Brief & FAQ Schema tab & embed in Webflow page head",
        })
    return findings, ctx


def build_ai_topics_insights(f_ai: pd.DataFrame, ai_groups_df: pd.DataFrame, ai_meta: dict, ai_win_days: int) -> tuple[list[dict], dict]:
    findings = []
    ctx = {
        "window_days": ai_win_days,
        "filtered_queries": len(f_ai),
        "topic_groups": len(ai_groups_df),
        "total_brand_new_gsc": ai_meta.get("brand_new_count", 0),
    }
    if f_ai is None or f_ai.empty:
        return [
            {
                "tag": "FILTER SCOPE",
                "tone": "warn",
                "title": "No New AI Queries Match Current Cutoffs",
                "body_html": "Lower <strong>Min Words</strong> to 3 or <strong>Min AIO Score</strong> to 20, or switch Exclusion Mode to <strong>Brand-New + Weekly Breakouts</strong>.",
                "action": "Relax one filter slider above to surface emerging prompts",
            }
        ], ctx

    _hi_aio = f_ai[f_ai["aio_score"] >= 60]
    top_q = (_hi_aio if not _hi_aio.empty else f_ai).sort_values(["recent_impr", "aio_score"], ascending=[False, False]).iloc[0]
    avg_w = round(float(f_ai["word_count"].mean()), 1)
    top_v = f_ai["vertical"].value_counts().index[0]
    findings.append({
        "tag": "TOP NEW AI PROMPT",
        "tone": "ai",
        "title": f"AIO Score {int(top_q['aio_score'])}/100 • Avg {avg_w} Words/Prompt",
        "body_html": f"Leading fresh prompt: <strong>&ldquo;{html.escape(trunc_text(str(top_q['query']), 68))}&rdquo;</strong> ({int(top_q['recent_impr']):,} impr., {html.escape(str(top_q['ai_pattern']))}, first seen {html.escape(str(top_q['first_seen']))}). Top vertical: <strong>{html.escape(str(top_v))}</strong>.",
        "action": f"Format to win citation: {top_q['rec_ai_format']}",
    })

    zc_df = f_ai[f_ai["is_zero_click_aio"]].sort_values("recent_impr", ascending=False)
    if not zc_df.empty:
        z0 = zc_df.iloc[0]
        findings.append({
            "tag": "ZERO-CLICK RISK",
            "tone": "red",
            "title": f"{len(zc_df)} Queries Losing Clicks to AI Overviews",
            "body_html": f"Most exposed: <strong>&ldquo;{html.escape(trunc_text(str(z0['query']), 58))}&rdquo;</strong> ({int(z0['recent_impr']):,} impr., Rank {html.escape(str(z0['rank_label']))}, <strong>{z0['ctr_%']:.2f}%</strong> CTR).",
            "action": "Add a neutral 45-word answer block directly below H1 to earn AI citations",
        })
        ctx["top_zero_click"] = zc_df.head(4)[["query", "recent_impr", "ctr_%", "rank_label", "top_page"]].to_dict(orient="records")
    else:
        findings.append({
            "tag": "CLICK HEALTH",
            "tone": "ok",
            "title": "Low Zero-Click AIO Erosion Detected",
            "body_html": "None of the currently filtered new queries show high-impression Page 1–2 zero-click (<2% CTR) suppression yet.",
            "action": "Capture these fresh prompts early before competitors build AEO answers",
        })

    if ai_groups_df is not None and not ai_groups_df.empty:
        gap_counts: dict[str, int] = {}
        for g_str in ai_groups_df["Missing Fan-Out Gaps"].dropna().tolist():
            if g_str == "Full Fan-Out Covered":
                continue
            for item in str(g_str).split(","):
                k = item.strip()
                if k:
                    gap_counts[k] = gap_counts.get(k, 0) + 1
        if gap_counts:
            top_gap_angle, top_gap_n = max(gap_counts.items(), key=lambda x: x[1])
            gap_pct = int(round((top_gap_n / len(ai_groups_df)) * 100))
            findings.append({
                "tag": "FAN-OUT BLIND SPOT",
                "tone": "warn",
                "title": f"Missing '{top_gap_angle}' on {gap_pct}% of AI Groups",
                "body_html": f"<strong>{top_gap_n}</strong> of <strong>{len(ai_groups_df)}</strong> weekly AI Topic Groups lack a <strong>{html.escape(top_gap_angle)}</strong> follow-up angle that Google AI Mode expands into.",
                "action": f"Add dedicated {top_gap_angle} H2s & tables to your target guides",
            })
            ctx["top_fanout_blind_spot"] = f"{top_gap_angle} ({gap_pct}%)"

        new_gap_cnt = int((ai_groups_df["Coverage"] == "New AI Content Gap").sum())
        top_g = ai_groups_df.iloc[0]
        findings.append({
            "tag": "AEO STUDIO READY",
            "tone": "blue",
            "title": f"{new_gap_cnt} Brand-New AI Content Gaps Identified",
            "body_html": f"Priority group: <strong>{html.escape(trunc_text(str(top_g['AI Topic Group']), 46))}</strong> ({int(top_g['Brand-New Queries'])} brand-new Qs, {int(top_g['Recent Impr.']):,} impr., {html.escape(str(top_g['Coverage']))}).",
            "action": "Open the Gemini, Grounding & AIO Studio tab to run Live Google Search Grounding & copy briefs",
        })
        ctx["top_5_ai_groups"] = ai_groups_df.head(5)[["AI Topic Group", "Vertical", "Funnel", "Brand-New Queries", "Avg AIO Score", "Recent Impr.", "Coverage", "Missing Fan-Out Gaps"]].to_dict(orient="records")

    return findings, ctx


def build_comp_ads_insights(us_trans_df: pd.DataFrame, us_paid_df: pd.DataFrame, f_trends: pd.DataFrame, f_queries: pd.DataFrame) -> tuple[list[dict], dict]:
    findings = []
    ctx = {"tracked_rivals": len(COMPETITORS_REGISTRY), "has_transparency_scan": not us_trans_df.empty, "has_auction_scan": not us_paid_df.empty}

    if not us_trans_df.empty:
        active_rivals = us_trans_df[us_trans_df["Active US Creatives"] > 0]
        top_adv = us_trans_df.iloc[0]
        findings.append({
            "tag": "US AD PRESSURE",
            "tone": "warn",
            "title": f"{len(active_rivals)} / 12 Rivals Actively Running US Search Ads",
            "body_html": f"Most aggressive US advertiser: <strong>{html.escape(str(top_adv['Competitor']))}</strong> with <strong>{int(top_adv['Active US Creatives']):,}+</strong> active US creatives (last shown {html.escape(str(top_adv['Last Shown']))}).",
            "action": "Inspect their US ad angles via 'Open US Ads ↗' and differentiate Connext's co-management offer",
        })
        ctx["top_advertisers"] = us_trans_df.head(5)[["Competitor", "Active US Creatives", "Formats Detected", "Last Shown"]].to_dict(orient="records")

    if not us_paid_df.empty:
        rival_hits = us_paid_df[us_paid_df["Tracked 12 Rival?"] == "Yes (Tracked Rival)"]
        cnxt_hits = us_paid_df[us_paid_df["Advertiser"] == "Connext Global (You)"]
        top_rivals = rival_hits["Advertiser"].value_counts().head(3).to_dict()
        r_str = ", ".join(f"<strong>{html.escape(k)}</strong> ({v})" for k, v in top_rivals.items()) if top_rivals else "external aggregators"
        findings.append({
            "tag": "LIVE US AUCTIONS",
            "tone": "red" if len(cnxt_hits) == 0 else "ok",
            "title": f"{len(rival_hits)} Tracked Rival Ads Detected • Connext Ads: {len(cnxt_hits)}",
            "body_html": f"Active bidders on your trending BOFU keywords: {r_str}. {'Connext had 0 paid ads detected on these checked terms.' if len(cnxt_hits) == 0 else f'Connext appeared {len(cnxt_hits)}x in live US auctions.'}",
            "action": "Counter rival headlines using the Paid Search & PPC Builder workspace",
        })
        ctx["live_auction_hits"] = us_paid_df.head(10)[["Trending Keyword", "Advertiser", "Ad Slot", "Ad Headline"]].to_dict(orient="records")

    if us_trans_df.empty and us_paid_df.empty:
        bofu_below5 = f_trends[(f_trends["commercial_intent"]) & ((f_trends["connext_org_pos"] <= 0) | (f_trends["connext_org_pos"] > 5.0))] if not f_trends.empty else pd.DataFrame()
        bofu_impr_30d = int(bofu_below5["impressions_30d"].sum()) if (not bofu_below5.empty and "impressions_30d" in bofu_below5.columns) else 0
        top_kw_list = f_queries[f_queries["is_commercial"]]["query"].head(3).tolist() if not f_queries.empty else []
        top_kw_str = ", ".join(f"<code>{html.escape(str(q))}</code>" for q in top_kw_list) or "BOFU outsourcing keywords"
        findings.append({
            "tag": "BOFU EXPOSURE",
            "tone": "warn",
            "title": f"{len(bofu_below5)} BOFU Topics Exposed Below #5 Organically",
            "body_html": f"Representing <strong>{bofu_impr_30d:,}</strong> 30d GSC impressions led by {top_kw_str}—prime auctions where tracked BPO rivals typically bid.",
            "action": "Preview the exact queued keywords in Section 2 & run the 7d cached US scan",
        })
        findings.append({
            "tag": "MULTI-CHANNEL $0",
            "tone": "blue",
            "title": "12 Rival Ad Libraries Ready (Google, LinkedIn & Meta)",
            "body_html": "Inspect active US Search/Display/YouTube ads, B2B LinkedIn creatives (last 30d), and Meta ads across all <strong>12 BPO competitors</strong> at <strong>$0</strong> before spending API credits.",
            "action": "Open any rival hub in Section 1 or run automated Transparency + Auction checks below",
        })
        ctx["bofu_below5_count"] = len(bofu_below5)
        ctx["bofu_below5_30d_impr"] = bofu_impr_30d
        ctx["top_bofu_kws"] = top_kw_list

    return findings, ctx


def build_comp_blogs_insights(comp_sitemap_df: pd.DataFrame, comp_blogs_df: pd.DataFrame, comp_comm_df: pd.DataFrame, live_df: pd.DataFrame, used_days: int) -> tuple[list[dict], dict]:
    findings = []
    connext_ed = int(live_df["is_content_page"].sum()) if "is_content_page" in live_df.columns else 0
    ctx = {"window_days": used_days, "connext_editorial_count": connext_ed, "rivals_scanned": len(comp_sitemap_df)}

    if comp_sitemap_df is not None and not comp_sitemap_df.empty:
        top_vel = comp_sitemap_df.sort_values("Velocity (Posts/Mo)", ascending=False).iloc[0]
        top_arch = comp_sitemap_df.sort_values("Total Blog Archive", ascending=False).iloc[0]
        findings.append({
            "tag": "VELOCITY BENCHMARK",
            "tone": "blue",
            "title": f"Fastest Publisher: {top_vel['Competitor']} ({top_vel['Velocity (Posts/Mo)']} posts/mo)",
            "body_html": f"Largest blog archive: <strong>{html.escape(str(top_arch['Competitor']))}</strong> ({int(top_arch['Total Blog Archive']):,} posts) vs. Connext's <strong>{connext_ed:,}</strong> editorial pages.",
            "action": "Match or outpace top vertical velocity using high-intent BOFU/MOFU guides",
        })
        blocked_df = comp_sitemap_df[comp_sitemap_df["AI Bots (robots.txt)"].str.contains("Blocked", na=False)]
        if not blocked_df.empty:
            b_names = ", ".join(blocked_df["Competitor"].tolist()[:4])
            findings.append({
                "tag": "AEO ADVANTAGE",
                "tone": "ok",
                "title": f"{len(blocked_df)} Rivals Block AI Crawlers in robots.txt",
                "body_html": f"<strong>{html.escape(b_names)}</strong> restrict AI search bots (GPTBot / ClaudeBot / PerplexityBot), leaving AI citation share open for Connext.",
                "action": "Keep connextglobal.com open to AI search bots & publish structured FAQ answers",
            })
        else:
            findings.append({
                "tag": "AI CRAWLER PARITY",
                "tone": "ai",
                "title": "All Accessible Rivals Allow AI Search Crawlers",
                "body_html": "None of the scanned competitors currently block GPTBot/PerplexityBot—winning AI citations depends on superior depth, direct answers & schema.",
                "action": "Out-format rivals with 45-word opening answers, tables & FAQPage JSON-LD",
            })
        ctx["sitemap_leaders"] = comp_sitemap_df.head(5)[["Competitor", "Total Blog Archive", "Velocity (Posts/Mo)", "AI Bots (robots.txt)"]].to_dict(orient="records")

    if comp_blogs_df is not None and not comp_blogs_df.empty:
        b2b_b = comp_blogs_df[comp_blogs_df["is_b2b_relevant"]] if "is_b2b_relevant" in comp_blogs_df.columns else comp_blogs_df
        gaps_b = b2b_b[b2b_b["Connext Status"] == "Content Gap"] if "Connext Status" in b2b_b.columns else pd.DataFrame()
        if not gaps_b.empty:
            hot_vert = gaps_b["Vertical"].value_counts().index[0]
            g0 = gaps_b.iloc[0]
            findings.append({
                "tag": "CONTENT GAP",
                "tone": "warn",
                "title": f"{len(gaps_b)} Rival B2B Blogs Missing on Connext",
                "body_html": f"Heaviest rival push: <strong>{html.escape(str(hot_vert))}</strong>. Fresh gap by <strong>{html.escape(str(g0['Competitor']))}</strong>: <em>&ldquo;{html.escape(trunc_text(str(g0['Blog Headline']), 55))}&rdquo;</em>.",
                "action": "Select this article in Section 3 below to generate a Gemini Counter-Article Brief",
            })
            ctx["top_rival_gaps"] = gaps_b.head(5)[["Competitor", "Blog Headline", "Main Target Keywords", "Vertical", "Est. Words", "Has FAQ?"]].to_dict(orient="records")
        if "Est. Words" in b2b_b.columns and not b2b_b.empty:
            valid_w = b2b_b[b2b_b["Est. Words"] > 0]["Est. Words"]
            avg_w = int(round(valid_w.mean())) if not valid_w.empty else 0
            faq_pct = int(round(b2b_b["Has FAQ?"].mean() * 100)) if "Has FAQ?" in b2b_b.columns else 0
            comm_note = f" Plus <strong>{len(comp_comm_df)}</strong> newly updated rival commercial pages detected." if (comp_comm_df is not None and not comp_comm_df.empty) else ""
            findings.append({
                "tag": "DEPTH & LAUNCHES",
                "tone": "blue",
                "title": f"Rival Benchmark: ~{avg_w:,} Words • {faq_pct}% Use FAQ/Q&A",
                "body_html": f"Competitor B2B posts average <strong>{avg_w:,}</strong> words with <strong>{faq_pct}%</strong> including FAQ schema or Q&amp;A H2s.{comm_note}",
                "action": "Target longer depth + FAQPage schema on every Connext counter-article",
            })
            ctx["avg_rival_words"] = avg_w
            ctx["rival_faq_pct"] = faq_pct
            ctx["new_commercial_pages_count"] = len(comp_comm_df) if comp_comm_df is not None else 0

    return findings, ctx


def render_tab_guide(tab_name: str, what_you_see: str, what_to_expect: str, how_to_use: str):
    """Legacy wrapper routed to compact SaaS help expander if ever invoked directly."""
    with st.expander(f"Module Guide — {tab_name}", expanded=False):
        gc1, gc2, gc3 = st.columns(3)
        with gc1:
            st.markdown(f"**What You Are Looking At**\n\n{what_you_see}")
        with gc2:
            st.markdown(f"**What to Expect**\n\n{what_to_expect}")
        with gc3:
            st.markdown(f"**How to Act**\n\n{how_to_use}")


def require_connext_login():
    """Sleek Enterprise SEO SaaS Split Sign-In Gate."""
    if st.session_state.get("cnxt_authenticated"):
        return

    _inject_html_safe("<style>section[data-testid='stSidebar']{display:none !important;} .block-container{max-width:1080px !important; padding-top:3.5rem !important;}</style>")

    col_brand, col_auth = st.columns([1.2, 1.0], gap="large")

    with col_brand:
        st.markdown(
            f"""<div class="cnxt-auth-brand">
<img src="{CNXT_LOGO_WHITE}" width="165" style="margin-bottom:4px;"/>
<div style="font-family:var(--font-mono);font-size:0.68rem;letter-spacing:0.14em;text-transform:uppercase;color:#38BDF8;margin-top:8px;">ENTERPRISE SEO, AEO &amp; COMPETITIVE SUITE</div>
<h2>Connext Search Intelligence</h2>
<p>Real-time Google Search Console demand radar, weekly AI Overview query discovery, site decay diagnostics, PPC keyword engineering, and 12-rival sitemap intelligence—built strictly on 100% verified data.</p>
<div class="cnxt-auth-feat"><div><strong>Organic &amp; Decay Diagnostics</strong><br/>Live GSC topic clustering, SERP position distribution, content decay early warning &amp; HTML on-page audits.</div></div>
<div class="cnxt-auth-feat"><div><strong>AI Overview &amp; New Weekly Queries</strong><br/>Excludes old recurring queries to surface brand-new buyer prompts, live Google Search grounding &amp; Query Fan-Out gaps.</div></div>
<div class="cnxt-auth-feat"><div><strong>Paid Search &amp; 12-Rival Intel</strong><br/>BOFU Google/Bing Ads keyword lists, real Keyword Planner merger, US Ads Transparency &amp; competitor XML sitemap monitoring.</div></div>
<div style="margin-top:14px;font-family:var(--font-mono);font-size:0.70rem;color:#94A3B8;">● READ-ONLY GSC ACCESS &nbsp;•&nbsp; ZERO INVENTED METRICS &nbsp;•&nbsp; CACHED 1H</div>
</div>""",
            unsafe_allow_html=True,
        )

    with col_auth:
        expected_pwd = str(st.secrets.get("app_password", "") or st.secrets.get("APP_ACCESS_CODE", "")).strip()
        if not expected_pwd:
            st.error("`app_password` is not configured in Streamlit Secrets yet. Add it in App Settings → Secrets.")
            st.stop()

        attempts = int(st.session_state.get("cnxt_login_attempts", 0))
        if attempts >= 5:
            st.error("Too many failed attempts in this browser session. Refresh the page and verify your team password.")
            st.stop()

        with st.form("cnxt_login_form", clear_on_submit=False):
            st.markdown("### Workspace Sign-In")
            st.caption("Target Property: `connextglobal.com` • Internal Marketing Access")
            entered_pwd = st.text_input("Team Access Password", type="password", placeholder="Enter shared team password...")
            submitted = st.form_submit_button("Sign In to Connext SEO Suite", type="primary", width="stretch")
            if submitted:
                if hmac.compare_digest(entered_pwd.strip(), expected_pwd):
                    st.session_state["cnxt_authenticated"] = True
                    st.session_state["cnxt_login_attempts"] = 0
                    st.session_state["_force_sitemap_refresh"] = True
                    st.rerun()
                else:
                    st.session_state["cnxt_login_attempts"] = attempts + 1
                    rem = max(0, 5 - (attempts + 1))
                    st.error(f"Incorrect password. ({rem} attempt{'s' if rem != 1 else ''} remaining)")

        st.markdown(
            """<div class="cnxt-timing-box">
<strong>Initial Sync (30–60s):</strong> Upon sign-in, the workspace connects live to Google Search Console, cleans non-B2B noise, clusters topics, and indexes <code>connextglobal.com/sitemap.xml</code>. Keep the tab open until sync completes; subsequent navigation is instant.
</div>""",
            unsafe_allow_html=True,
        )

    st.stop()


require_connext_login()

# ==============================================================================
# CONNEXT SITE ARCHITECTURE & STRICT B2B RELEVANCE TAXONOMY
# ==============================================================================
CORE_LIVE_PATHS = [
    "/", "/about-us", "/bpo-glossary", "/compare-by-model", "/connext-pricing", "/contact",
    "/general-outsourcing", "/hipaa-compliant-virtual-medical-assistants", "/insights", "/insights/faq",
    "/our-differentiator", "/our-service-model", "/roles-we-fill", "/trust-compliance",
    "/industries/construction", "/industries/education", "/industries/engineering",
    "/industries/engineering/engineering-outsourcing-solutions", "/industries/financial-services",
    "/industries/fintech", "/industries/healthcare", "/industries/healthcare/dental-billing-outsourcing",
    "/industries/healthcare/healthcare-software", "/industries/healthcare/medical-billing",
    "/industries/healthcare/medical-coding", "/industries/healthcare/outsource-claims-management",
    "/industries/healthcare/outsource-credentialing", "/industries/healthcare/outsource-prior-authorization",
    "/industries/healthcare/remote-monitoring", "/industries/healthcare/revenue-cycle-management",
    "/industries/healthcare/virtual-nursing", "/industries/hospitality", "/industries/human-resources",
    "/industries/insurance", "/industries/insurance/insurance-outsourcing", "/industries/legal",
    "/industries/private-equity", "/industries/real-estate", "/industries/real-estate/mortgage",
    "/industries/real-estate/title-escrow",
    "/teams/ai-staffing", "/teams/back-office/payroll-outsourcing-solutions",
    "/teams/business-operation-support", "/teams/customer-support",
    "/teams/customer-support/call-center-outsourcing", "/teams/customer-support/customer-success",
    "/teams/customer-support/technical-support-outsourcing", "/teams/customer-support/virtual-assistants",
    "/teams/customer-support/zendesk-staffing", "/teams/finance-and-accounting-outsourcing-services",
    "/teams/financial-services/accounting", "/teams/financial-services/accounts-softwares",
    "/teams/financial-services/debt-collection-outsourcing",
    "/teams/financial-services/hire-certified-public-accountants-with-connext",
    "/teams/financial-services/hire-expert-controllers-with-connext",
    "/teams/it-development", "/teams/it-development/machine-learing", "/teams/it-development/python-staffing",
    "/teams/it-development/servicenow-staffing", "/teams/marketing",
    "/teams/marketing/e-commerce-outsourcing", "/teams/marketing/outsource-digital-marketing",
    "/teams/operation-support/payroll-outsourcing",
    "/services/co-management", "/services/compliance", "/services/contractor-transitions",
    "/services/employer-of-record", "/services/office-space", "/services/process-it-support",
    "/services/recruiting", "/services/retention",
    "/locations", "/locations/outsource-to-colombia", "/locations/outsource-to-india",
    "/locations/outsource-to-mexico", "/locations/outsource-to-the-philippines",
    "/locations/outsource-to-united-states",
    "/tools", "/tools/co-management-fit", "/tools/country-explorer", "/tools/hiring-timeline-estimator",
    "/tools/pricing-calculator", "/tools/roi-calculator", "/tools/salary-benchmark", "/tools/team-readiness",
]

EXACT_CORE_COMMERCIAL_PATHS = {
    "/our-service-model", "/our-differentiator", "/compare-by-model",
    "/connext-pricing", "/trust-compliance", "/roles-we-fill",
    "/general-outsourcing", "/hipaa-compliant-virtual-medical-assistants",
}

EXACT_UTILITY_PATHS = {
    "/about-us", "/contact", "/careers", "/jobs", "/sitemap",
    "/privacy-policy", "/terms", "/terms-of-service", "/terms-and-conditions",
    "/cookie-policy", "/thank-you",
}

EXACT_CONTENT_HUB_PATHS = {"/insights", "/insights/faq", "/bpo-glossary", "/blog"}

VERTICAL_DEFAULT_SERVICE_PAGE = {
    "Healthcare & RCM": "/industries/healthcare",
    "Finance, Accounting & Tax": "/teams/finance-and-accounting-outsourcing-services",
    "Tech, IT & AI Staffing": "/teams/it-development",
    "Customer Experience (CX) & VAs": "/teams/customer-support",
    "Back Office & Operations Support": "/teams/business-operation-support",
    "Real Estate, Mortgage & Title/Escrow": "/industries/real-estate",
    "Insurance & Claims": "/industries/insurance/insurance-outsourcing",
    "Legal & Compliance": "/industries/legal",
    "Fintech & Private Equity": "/industries/fintech",
    "Engineering & Construction": "/industries/engineering/engineering-outsourcing-solutions",
    "Sales, Marketing & E-Commerce": "/teams/marketing",
    "Hospitality, Education & HR": "/industries/human-resources",
    "General B2B Outsourcing & Staffing": "/our-service-model",
}

DEFAULT_SITE_URL = "sc-domain:connextglobal.com"
DEFAULT_BRAND_REGEX = r"\b(connext|connext\s*global(\s*solutions)?|connextglobal)\b"

STRICT_NON_INDUSTRY_REGEX = re.compile(
    r"\b(?:"
    r"job|jobs|career|careers|now hiring|we are hiring|urgent hiring|hiring near me|hire me|"
    r"(?:bpo|call\s+center|contact\s+center|companies|cebu|manila|makati|clark|bgc|davao|iloilo|ortigas|alabang|quezon\s+city|philippines)\s+hiring|"
    r"hiring\s+(?:in\s+)?(?:cebu|manila|makati|clark|bgc|davao|iloilo|ortigas|alabang|quezon\s+city|philippines|wfh|no\s+experience|fresh\s+grad\w*)|"
    r"salary|salaries|compensation|wage|pay rate|"
    r"job application|apply for a job|apply now|apply online|how to apply (?:for|at|in|to|as|online)\b|where to apply|online application|career application|application status|applicant|"
    r"job interview|interview tips|interview questions|interview attire|final interview|initial interview|walk-?in interview|"
    r"resume|cv|cover letter|internship|intern|interns|"
    r"vacancy|vacancies|job openings?|hiring openings?|career openings?|"
    r"work from home|wfh|part time jobs?|part time work|no experience|fresh grad\w*|"
    r"glassdoor|indeed|jobstreet|mynimo|kalibrr|ziprecruiter|monster|linkedin login|"
    r"employee portal|employee login|employee handbook|employee benefits|employee reviews|hmo benefits|"
    r"staff portal|login|sign in|payslip|payroll login|"
    r"office address|company address|headquarters address|mailing address|phone number|contact number|directions|free template|wikipedia"
    r")\b",
    re.I,
)

B2B_SALARY_BENCHMARK_EXEMPT_RE = re.compile(
    r"\b(?:salary\s*(?:benchmark|comparison|guide|calculator|savings)|"
    r"(?:offshore|nearshore|outsourc\w*|remote\s*teams?)\s+.*\b(?:salary|salaries|compensation|wage|pay\s*rate)|"
    r"(?:salary|salaries|compensation|wage|pay\s*rate)\s+.*\b(?:offshore|nearshore|outsourc\w*|benchmark|comparison|calculator|savings))\b",
    re.I,
)

LOCAL_PH_STUDENT_STRICT_RE = re.compile(
    r"\b(?:student|students|tuition|courses|admission|strand|high school|shs|fresh grad\w*|list of bpo|walk-?in)\b",
    re.I,
)

LOCAL_PH_CITY_OR_SCHOOL_RE = re.compile(
    r"\b(?:"
    r"school|schools|university|universities|college|colleges|"
    r"baguio|clark|bgc|bonifacio global city|makati|ortigas|quezon city|alabang|iloilo|davao|cebu|pampanga|taguig"
    r")\b",
    re.I,
)

LOCAL_PH_AND_STUDENT_REGEX = re.compile(
    r"\b("
    r"school|schools|university|universities|college|colleges|student|students|tuition|courses|admission|strand|"
    r"baguio|clark|bgc|bonifacio global city|makati|ortigas|quezon city|alabang|iloilo|davao|cebu|pampanga|taguig|"
    r"list of bpo"
    r")\b",
    re.I,
)

OFF_TOPIC_NOISE_RE = re.compile(
    r"\b(?:"
    r"holiday|holidays|weather|weather forecast|rain forecast|temperature|typhoon|storm|earthquake|"
    r"time in|current time|time zone|currency|exchange rate|peso to|usd to|php to|cop to|"
    r"flight|flights|resort|beach|tourist|tourism|visa requirements|passport|"
    r"translate|translation|in tagalog|in spanish|tagalog|filipino word|pronounce|"
    r"meme|memes|joke|jokes|poem|song|lyrics|movie|netflix|nba|nfl|fifa|"
    r"recipe|restaurant|coffee|food|menu|mall|traffic|grab|uber|angkas|"
    r"w2 form|1040|1099 form|turbotax|irs refund|stimulus|unemployment benefits|sss|pag-?ibig|philhealth|bir form|"
    r"13th month pay|dole|labor code|sick leave|maternity leave|resignation letter|"
    r"excel formula|vlookup|pivot table|google sheets formula|powerpoint template|word template|pdf converter|"
    r"personal loan|credit card|car insurance|auto insurance|homeowners insurance|life insurance quote|"
    r"birthday|christmas|new year|valentine|halloween|thanksgiving|easter|good friday|holy week|"
    r"essay|homework|thesis|quiz|exam|flashcard|mcq|reviewer|"
    r"interview questions|skills needed|how to become"
    r")\b",
    re.I,
)

GENERIC_TUTORIAL_NOISE_RE = re.compile(
    r"\b(?:hotel|hotels|quote|quotes|score|kpi|kpis|metrics|cpt code|icd 10|icd-10)\b",
    re.I,
)

CONNEXT_DELIVERY_CORE_RE = re.compile(
    r"\b("
    r"outsourc\w*|offshor\w*|nearshor\w*|co-?sourc\w*|bpo|kpo|rpo|staffing|staff augmentation|"
    r"dedicated teams?|remote teams?|global teams?|extended teams?|co-?management|"
    r"employer of record|eor|rebadg\w*|contractor transitions?|independent contractor|"
    r"seat leasing|staff leasing|global capability centers?|offshore captive|build[- ]operate[- ]transfer|managed bpo|"
    r"virtual assistants?|virtual medical assistants?|virtual nurs\w*|"
    r"medical billing|medical coding|medical scrib\w*|medical transcription|revenue cycle|rcm|"
    r"prior auth\w*|credentialing|eligibility verification|patient scheduling|"
    r"claims management|claims processing|denial management|dental billing|remote patient monitoring|"
    r"call centers?|contact centers?|back office|back-office|shared services|"
    r"cx outsourcing|f&a outsourcing|global payroll|month[- ]end close|"
    r"title and escrow|title escrow|mortgage processing|loan processing|"
    r"help ?desk|service ?desk|servicenow staffing|python staffing|ai staffing"
    r")\b",
    re.I,
)

CONNEXT_DOMAIN_FUNCTION_RE = re.compile(
    r"\b("
    r"bookkeeping|bookkeepers?|accounting|accountants?|cpas?|certified public accountants?|controllers?|payroll|"
    r"accounts payable|accounts receivable|debt collection|tax preparation|tax support|audit support|financial services|cfo|"
    r"software developers?|developers?|engineers?|programmers?|python|servicenow|machine learning|"
    r"ai\s+(?:engineers?|developers?|specialists?|models?|data)|data\s+(?:analysts?|scientists?|engineers?|labeling|annotation)|"
    r"it support|help ?desk|service ?desk|qa testing|quality assurance|devops|cybersecurity|salesforce|hubspot|quickbooks|netsuite|xero|"
    r"customer support|customer service|customer success|customer experience|zendesk|technical support|"
    r"data entry|data conversion|document processing|order processing|operations support|procurement|supply chain|logistics|freight|"
    r"executive assistants?|administrative assistants?|business analysts?|financial analysts?|"
    r"property management|real estate|mortgage processors?|loan processors?|insurance underwriting|insurance claims|claims adjusters?|"
    r"paralegals?|legal support|legal assistants?|litigation support|private equity|fintech|ria|wealth management|"
    r"cad drafting|architectural drafting|shop drawings|bim modeling|construction estimating|estimators?|"
    r"digital marketing|e-?commerce|lead generation|sdrs?|bdrs?|graphic designers?|video editors?|copywriters?|seo specialists?|"
    r"human resources|hr|recruiting|recruiters?|hospitality|higher education|healthcare|medical billers?|medical coders?"
    r")\b",
    re.I,
)

STRICT_B2B_TEAM_CONTEXT_RE = re.compile(
    r"\b("
    r"outsourc\w*|offshor\w*|nearshor\w*|co-?sourc\w*|bpo|staffing|dedicated|remote|virtual|"
    r"hire|hiring|company|companies|firm|firms|agency|agencies|provider|providers|partner|partners|vendor|vendors|"
    r"services?|solutions?|support|managed|fractional|augmented|talent|global|international|overseas|cross-?border|"
    r"philippines|colombia|mexico|india|latam|latin america|teams?|specialists?|consultants?|"
    r"co-?management|eor|rebadg\w*|cost|costs|pricing|rates|quote|quotes|benchmark|calculator"
    r")\b",
    re.I,
)

# --- B2B CONVERSION FUNNEL CLASSIFIER (TOFU / MOFU / BOFU) ---
TOFU_DEF_RE = re.compile(
    r"\b(meaning|mean|means|definition|define|stands for|acronym|glossary|"
    r"what is|what are|what does|what do|explain|explained|overview|basics|"
    r"examples? of|history of|types of|introduction to)\b",
    re.I,
)
TOFU_EDU_RE = re.compile(
    r"\b(why is|why do|benefits of|advantages of|disadvantages of|challenges of|"
    r"trends|news|statistics|stats|role of|responsibilities|duties|"
    r"importance of|how does .* work|guide to|what happens)\b",
    re.I,
)
BOFU_PRICE_RE = re.compile(
    r"\b(?:cost|costs|pricing|price|prices|rates?|fee|fees|quote|quotes|calculator|how much|roi|salary\s*(?:benchmark|comparison|guide|calculator|savings))\b",
    re.I,
)
BOFU_BUY_RE = re.compile(
    r"\b(hire|hiring|agency|agencies|company|companies|firm|firms|provider|providers|"
    r"partner|partners|vendor|vendors|services?|consultants?|"
    r"dedicated team|staff augmentation|for hire|get started|book a|request a)\b",
    re.I,
)
BOFU_ACTION_VERB_RE = re.compile(
    r"\boutsource\s+(my|your|our|a)?\s*(medical|dental|accounting|bookkeeping|payroll|it|software|"
    r"customer|claims|billing|coding|prior|credentialing|back office|finance|hr|marketing|legal|"
    r"mortgage|title|insurance|engineering|data|support|operations|call center|rcm|tax|cpa|controller|rebadging)\b",
    re.I,
)
BUYER_DELIVERY_RE = re.compile(r"\b(outsourcing|outsource|staffing|bpo)\b", re.I)
HOW_TO_EVAL_RE = re.compile(
    r"\b(how to hire|how to outsource|how to build|how to transition|how to choose|how to find|how to set up|how to manage|steps to outsource|checklist)\b",
    re.I,
)
GEO_RE = re.compile(r"\b(philippines|colombia|mexico|india|latam|latin america|offshore|nearshore)\b", re.I)
CONNEXT_SPECIFIC_FUNCTION_RE = re.compile(
    r"\b(rebadg\w*|contractor transitions?|employer of record|eor|co-?management|co-?sourc\w*|"
    r"seat leasing|staff leasing|global capability centers?|offshore captive|"
    r"medical billing|medical coding|medical scrib\w*|medical transcription|revenue cycle|rcm|"
    r"prior auth\w*|credentialing|eligibility verification|patient scheduling|"
    r"claims management|claims processing|dental billing|remote patient monitoring|virtual nursing|"
    r"virtual medical assistants?|bookkeeping|bookkeepers?|accounting|accountants?|cpas?|certified public accountants?|controllers?|"
    r"payroll|debt collection|accounts payable|accounts receivable|tax preparation|month[- ]end close|"
    r"software developers?|developers?|engineers?|python|servicenow|ai staffing|data analysts?|"
    r"machine learning|virtual assistants?|executive assistants?|call centers?|contact centers?|"
    r"help ?desk|service ?desk|technical support|customer support|customer service|customer success|zendesk|"
    r"back office|back-office|data entry|data conversion|procurement|supply chain|logistics|"
    r"mortgage|loan processing|title and escrow|title escrow|insurance underwriting|"
    r"paralegals?|legal support|ria|wealth management|cad drafting|architectural drafting|shop drawings|bim modeling|construction estimating|"
    r"digital marketing|e-?commerce|recruiting)\b",
    re.I,
)
MOFU_EVAL_RE = re.compile(
    r"\b(best|top|vs|versus|compare|comparison|alternatives?|review|reviews|"
    r"framework|strategy|models?|in-?house vs|onshore vs|offshore vs|nearshore vs|"
    r"pros and cons|benefits of outsourcing|why outsource|co-?management|managed services|"
    r"rebadging|contractor transitions?|employer of record|eor|staffing model|dedicated|process|workflow)\b",
    re.I,
)

COMMERCIAL_MODIFIERS = re.compile(r"\b(outsourcing|outsource|staffing|offshore|nearshore|dedicated|bpo|agency|company|firm|services|solutions|cost|pricing|rates|quote|remote team|vs|versus|best|top|partner|provider|hire)\b", re.I)
AI_PROMPT_REGEX = re.compile(r"^(?:how|what|why|when|where|which|can|does|is|are|should|compare|difference between|pros and cons|steps to|best way to)\b", re.I)
AIO_QUESTION_RE = re.compile(
    r"(?:^|\b)(?:how|what|why|when|where|which|who|can|could|does|do|is it|are there|should|will|"
    r"difference between|steps to|ways to|best way to|worth it|explain|explained)\b|\?",
    re.I,
)
AIO_COMPARISON_RE = re.compile(
    r"\b(?:vs|versus|compare|comparison|best|top|pros and cons|alternatives?|benefits|risks|"
    r"advantages|disadvantages|in-?house vs|onshore vs|offshore vs|nearshore vs|better than)\b",
    re.I,
)
AIO_COST_RE = re.compile(
    r"\b(?:cost|costs|pricing|price|prices|rates?|fee|fees|how much|roi|savings|budget|benchmark|cheaper)\b",
    re.I,
)
AIO_PROCESS_COMPLIANCE_RE = re.compile(
    r"\b(?:hipaa|soc\s*2|compliance|data security|security|eor|employer of record|co-?management|"
    r"rebadg\w*|contractor transition|how to|steps|setup|set up|transition|onboarding|timeline|checklist|workflow|requirements)\b",
    re.I,
)

ALL_CONNEXT_VERTICALS = [
    "Healthcare & RCM", "Finance, Accounting & Tax", "Tech, IT & AI Staffing",
    "Customer Experience (CX) & VAs", "Back Office & Operations Support",
    "Real Estate, Mortgage & Title/Escrow", "Insurance & Claims", "Legal & Compliance",
    "Fintech & Private Equity", "Engineering & Construction", "Sales, Marketing & E-Commerce",
    "Hospitality, Education & HR", "General B2B Outsourcing & Staffing",
]

SECTOR_URL_PATTERNS = [
    ("Healthcare & RCM", re.compile(r"(/industries/healthcare|hipaa-compliant-virtual-medical)", re.I)),
    ("Finance, Accounting & Tax", re.compile(r"(/teams/finance|/teams/financial-services|payroll-outsourcing)", re.I)),
    ("Engineering & Construction", re.compile(r"(/industries/engineering|/industries/construction)", re.I)),
    ("Tech, IT & AI Staffing", re.compile(r"(/teams/it-development|/teams/ai-staffing)", re.I)),
    ("Customer Experience (CX) & VAs", re.compile(r"/teams/customer-support", re.I)),
    ("Back Office & Operations Support", re.compile(r"(/teams/business-operation-support|/teams/back-office)", re.I)),
    ("Real Estate, Mortgage & Title/Escrow", re.compile(r"/industries/real-estate", re.I)),
    ("Insurance & Claims", re.compile(r"/industries/insurance", re.I)),
    ("Legal & Compliance", re.compile(r"/industries/legal", re.I)),
    ("Fintech & Private Equity", re.compile(r"(/industries/fintech|/industries/private-equity)", re.I)),
    ("Sales, Marketing & E-Commerce", re.compile(r"/teams/marketing", re.I)),
    ("Hospitality, Education & HR", re.compile(r"(/industries/hospitality|/industries/education|/industries/human-resources)", re.I)),
]

SECTOR_PATTERNS = [
    ("Healthcare & RCM", re.compile(r"\b(?:medical|rcm|revenue cycle|healthcare|health care|medical billing|dental billing|patient billing|medical coding|icd-?10|cpt|patient|prior auth\w*|credentialing|denial management|clinic|hospital|dental|hipaa|ehr|emr|pharmacy|nursing|remote monitoring|virtual medical)\b", re.I)),
    ("Finance, Accounting & Tax", re.compile(r"\b(?:accounting|accountant|bookkeeping|bookkeeper|accounts payable|accounts receivable|cpa|controller|cfo|tax|financial audit|auditing|payroll|finance|financial|reconciliation|debt collection|ap/ar|ap & ar)\b", re.I)),
    ("Engineering & Construction", re.compile(r"\b(?:civil engineering|structural engineering|mechanical engineering|electrical engineering|engineering outsourcing|cad drafting|bim modeling|bim|cad|construction|estimating|architectural|architecture)\b", re.I)),
    ("Back Office & Operations Support", re.compile(r"\b(?:back office|back-office|admin|administrative|data entry|data conversion|document processing|order processing|catalog|content moderation|transcription|indexing|operations support|shared services|procurement)\b", re.I)),
    ("Customer Experience (CX) & VAs", re.compile(r"\b(?:customer service|customer care|customer support|client support|client success|customer success|call center|contact center|omnichannel|live chat|tier 1|tier 2|technical support|zendesk|virtual assistant)\b", re.I)),
    ("Real Estate, Mortgage & Title/Escrow", re.compile(r"\b(?:real estate|property management|mortgage|title and escrow|title escrow|escrow|leasing|appraisal|loan processing)\b", re.I)),
    ("Insurance & Claims", re.compile(r"\b(?:insurance|underwriting|claims adjuster|claims processing|claims management|policy administration|actuarial|adjuster)\b", re.I)),
    ("Tech, IT & AI Staffing", re.compile(r"\b(?:software|developer|developers|software engineers?|devops|cloud engineer|data engineer|qa engineers?|ml engineers?|latam engineers?|managed qa|it support|it staffing|it outsourcing|outsourced it|it department|helpdesk|help desk|qa testing|quality assurance|cybersecurity|programmer|python|servicenow|machine learning|ai staffing|artificial intelligence|salesforce development|flutter|ruby on rails)\b", re.I)),
    ("Legal & Compliance", re.compile(r"\b(?:legal|paralegal|attorney|law firm|contract management|compliance|regulatory|litigation)\b", re.I)),
    ("Fintech & Private Equity", re.compile(r"\b(?:fintech|private equity|portfolio company|portfolio companies|investment|wealth management|payment processing)\b", re.I)),
    ("Sales, Marketing & E-Commerce", re.compile(r"\b(?:sdr|bdr|sales development|lead generation|marketing|digital marketing|seo|paid media|ppc|graphic design|video editing|copywriting|social media|hubspot|salesforce|crm|ecommerce|e-commerce)\b", re.I)),
    ("Hospitality, Education & HR", re.compile(r"\b(?:hospitality|hotel|travel|education|university|higher ed|human resources|hr outsourcing|recruiting)\b", re.I)),
]

MONEY_PAGE_BOOST_RULES = [
    (re.compile(r"\bdental\b", re.I), "/industries/healthcare/dental-billing-outsourcing"),
    (re.compile(r"\bprior auth", re.I), "/industries/healthcare/outsource-prior-authorization"),
    (re.compile(r"\bcredentialing\b", re.I), "/industries/healthcare/outsource-credentialing"),
    (re.compile(r"\bmedical claims|claims management|denial management\b", re.I), "/industries/healthcare/outsource-claims-management"),
    (re.compile(r"\bmedical coding|icd|cpt\b", re.I), "/industries/healthcare/medical-coding"),
    (re.compile(r"\bmedical billing\b", re.I), "/industries/healthcare/medical-billing"),
    (re.compile(r"\b(rcm|revenue cycle)\b", re.I), "/industries/healthcare/revenue-cycle-management"),
    (re.compile(r"\b(virtual nursing|nurse)\b", re.I), "/industries/healthcare/virtual-nursing"),
    (re.compile(r"\b(remote monitoring|rpm)\b", re.I), "/industries/healthcare/remote-monitoring"),
    (re.compile(r"\b(healthcare software|ehr|emr|healthtech)\b", re.I), "/industries/healthcare/healthcare-software"),
    (re.compile(r"\b(virtual medical assistant|hipaa)\b", re.I), "/hipaa-compliant-virtual-medical-assistants"),
    (re.compile(r"\b(healthcare|medical|patient|clinic)\b", re.I), "/industries/healthcare"),
    (re.compile(r"\b(cpa|certified public accountant)\b", re.I), "/teams/financial-services/hire-certified-public-accountants-with-connext"),
    (re.compile(r"\bcontroller\b", re.I), "/teams/financial-services/hire-expert-controllers-with-connext"),
    (re.compile(r"\bdebt collection\b", re.I), "/teams/financial-services/debt-collection-outsourcing"),
    (re.compile(r"\b(quickbooks|netsuite|xero|accounting software)\b", re.I), "/teams/financial-services/accounts-softwares"),
    (re.compile(r"\bpayroll\b", re.I), "/teams/operation-support/payroll-outsourcing"),
    (re.compile(r"\b(accounting|bookkeeping|accounts payable|accounts receivable|finance|tax)\b", re.I), "/teams/finance-and-accounting-outsourcing-services"),
    (re.compile(r"\bpython\b", re.I), "/teams/it-development/python-staffing"),
    (re.compile(r"\bservicenow\b", re.I), "/teams/it-development/servicenow-staffing"),
    (re.compile(r"\b(machine learning|ml)\b", re.I), "/teams/it-development/machine-learing"),
    (re.compile(r"\b(ai staffing|artificial intelligence|ai team)\b", re.I), "/teams/ai-staffing"),
    (re.compile(r"\b(procurement|back office|back-office|operations support|data entry|data conversion|shared services|admin(?:istrative)?)\b", re.I), "/teams/business-operation-support"),
    (re.compile(r"\b(software|developer|developers|app development|mobile app|flutter|ruby|rails|react|node|java|full[- ]stack|devops|cloud|help ?desk|it support|it staffing|it outsourcing|qa testing|engineer|tech)\b", re.I), "/teams/it-development"),
    (re.compile(r"\bzendesk\b", re.I), "/teams/customer-support/zendesk-staffing"),
    (re.compile(r"\bvirtual assistant\b", re.I), "/teams/customer-support/virtual-assistants"),
    (re.compile(r"\bcall center\b", re.I), "/teams/customer-support/call-center-outsourcing"),
    (re.compile(r"\btechnical support\b", re.I), "/teams/customer-support/technical-support-outsourcing"),
    (re.compile(r"\bcustomer success\b", re.I), "/teams/customer-support/customer-success"),
    (re.compile(r"\b(customer support|customer service)\b", re.I), "/teams/customer-support"),
    (re.compile(r"\b(e-commerce|ecommerce)\b", re.I), "/teams/marketing/e-commerce-outsourcing"),
    (re.compile(r"\b(digital marketing|marketing|seo|ppc)\b", re.I), "/teams/marketing/outsource-digital-marketing"),
    (re.compile(r"\b(title|escrow)\b", re.I), "/industries/real-estate/title-escrow"),
    (re.compile(r"\bmortgage\b", re.I), "/industries/real-estate/mortgage"),
    (re.compile(r"\breal estate\b", re.I), "/industries/real-estate"),
    (re.compile(r"\binsurance\b", re.I), "/industries/insurance/insurance-outsourcing"),
    (re.compile(r"\b(legal|paralegal|law)\b", re.I), "/industries/legal"),
    (re.compile(r"\bfintech\b", re.I), "/industries/fintech"),
    (re.compile(r"\bprivate equity\b", re.I), "/industries/private-equity"),
    (re.compile(r"\bconstruction\b", re.I), "/industries/construction"),
    (re.compile(r"\bengineering\b", re.I), "/industries/engineering/engineering-outsourcing-solutions"),
    (re.compile(r"\bhospitality\b", re.I), "/industries/hospitality"),
    (re.compile(r"\beducation\b", re.I), "/industries/education"),
    (re.compile(r"\b(human resources|hr)\b", re.I), "/industries/human-resources"),
    (re.compile(r"\brecruiting\b", re.I), "/services/recruiting"),
    (re.compile(r"\bphilippines\b", re.I), "/locations/outsource-to-the-philippines"),
    (re.compile(r"\bcolombia\b", re.I), "/locations/outsource-to-colombia"),
    (re.compile(r"\bmexico\b", re.I), "/locations/outsource-to-mexico"),
    (re.compile(r"\bindia\b", re.I), "/locations/outsource-to-india"),
    (re.compile(r"\bco-?management\b", re.I), "/services/co-management"),
    (re.compile(r"\b(employer of record|eor)\b", re.I), "/services/employer-of-record"),
    (re.compile(r"\b(contractor transition|rebadging)\b", re.I), "/services/contractor-transitions"),
    (re.compile(r"\b(soc 2|soc2|compliance|data security)\b", re.I), "/services/compliance"),
    (re.compile(r"\b(pricing|cost|rates|salary|roi)\b", re.I), "/connext-pricing"),
]

GENERIC_BRAND_STOPWORDS = {
    "bpo", "services", "service", "outsourcing", "outsource", "offshore", "nearshore",
    "staffing", "company", "companies", "solutions", "team", "teams", "hire", "best",
    "top", "cost", "pricing", "philippines", "colombia", "india", "mexico",
    "how", "what", "why", "when", "where", "the", "and", "for", "with", "into", "from",
}


# ==============================================================================
# UTILITY, RELEVANCE & SITE ARCHITECTURE CLASSIFIERS
# ==============================================================================
def make_stable_key(prefix: str, *parts) -> str:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return f"{prefix}_{hashlib.md5(raw).hexdigest()[:10]}"


def compile_safe_pipe_regex(user_text: str):
    """Safely compiles pipe- or comma-separated exclusions; strips empty branches so trailing '|' never matches everything."""
    cleaned = str(user_text or "").strip()
    if not cleaned:
        return None
    # Preserve valid explicit regexes (e.g., brand_regex with \b or groups) when there are no empty alternation branches
    has_regex_meta = bool(re.search(r"\\[bBsSdDwW]|[()\[\]?+*^$]", cleaned))
    if has_regex_meta and not re.search(r"(^\||\|$|\|\|)", cleaned):
        try:
            return re.compile(cleaned, re.I)
        except re.error:
            pass
    raw_parts = re.split(r"[|,]", cleaned)
    parts = [re.escape(p.strip()) for p in raw_parts if p.strip()]
    if not parts:
        return None
    return re.compile("|".join(parts), re.I)


def _parse_search_terms(search_text: str) -> tuple[list[str], list[str]]:
    """Parses comma-separated search input into (include_terms, exclude_terms). Supports '-word' exclusions."""
    inc, exc = [], []
    for raw in str(search_text or "").split(","):
        t = raw.strip().lower()
        if not t:
            continue
        if t.startswith("-") and len(t) > 1:
            ex = t[1:].strip()
            if ex:
                exc.append(ex)
        else:
            inc.append(t)
    return inc, exc


def _matches_search_terms(haystack: str, inc: list[str], exc: list[str]) -> bool:
    h = str(haystack or "").lower()
    if exc and any(ex in h for ex in exc):
        return False
    if inc:
        return any(term in h for term in inc)
    return True


def _format_serpapi_date(ts_val) -> str:
    """Converts SerpApi Unix epoch timestamps (e.g., 1778975148) or ISO strings into YYYY-MM-DD."""
    if ts_val is None:
        return "—"
    s = str(ts_val).strip()
    if not s or s.lower() == "none":
        return "—"
    if re.fullmatch(r"\d{9,13}(?:\.\d+)?", s):
        try:
            num = float(s)
            if num > 1e11:
                num /= 1000.0
            return datetime.fromtimestamp(num, tz=timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            pass
    return s[:10]


def _parse_kp_number(val) -> float:
    """Parses single values or Keyword Planner ranges/suffixes ('1K – 10K', '500', '$5.40', '1,250')."""
    s = str(val or "").strip()
    if not s or s.lower() in {"nan", "none", "—", "-", "--"}:
        return 0.0
    tokens = re.findall(r"([0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?)\s*([kKmM])?", s)
    if not tokens:
        return 0.0
    nums = []
    for num_s, suf in tokens[:2]:
        v = float(num_s.replace(",", ""))
        if suf.lower() == "k":
            v *= 1000.0
        elif suf.lower() == "m":
            v *= 1000000.0
        nums.append(v)
    return float(np.mean(nums)) if len(nums) > 1 else nums[0]


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Safely parses numbers with commas, currency symbols, K/M suffixes, or Keyword Planner ranges."""
    return series.apply(_parse_kp_number).astype(float)


SYNTHETIC_BOT_PROMPT_RE = re.compile(
    r"(?:\babout\s*me\s*:|\baudience\s*:|\bicp\s*description\s*:|\bpersona\s*:|\bquestion\s*:|\bprompt\s*:|series\s*a,\s*b)",
    re.I,
)


def is_synthetic_bot_prompt(query: str) -> bool:
    """Detects automated GEO/AEO persona-testing prompts (25+ words or 'about me:' headers) leaking into GSC."""
    q = str(query or "").strip()
    if not q:
        return False
    return len(q.split()) >= 25 or bool(SYNTHETIC_BOT_PROMPT_RE.search(q))


def fmt_signed_pct(val) -> str:
    if val is None or pd.isna(val):
        return "New"
    iv = int(round(float(val)))
    return f"+{iv}%" if iv >= 0 else f"{iv}%"


def format_peak_surge(row: pd.Series) -> str:
    """Formats the positive surging metric for 'All Surging' with an explicit horizon label (never invents % for 0 baseline)."""
    if bool(row["is_today"]):
        g = row["growth_pct_3d"]
        return "New (3d)" if (g is None or pd.isna(g)) else f"{fmt_signed_pct(g)} (3d)"
    if bool(row["is_week"]):
        g = row["growth_pct_week"]
        return "New (7d)" if (g is None or pd.isna(g)) else f"{fmt_signed_pct(g)} (7d)"
    g = row["month_growth_pct"]
    return "New (30d)" if (g is None or pd.isna(g)) else f"{fmt_signed_pct(g)} (30d)"


def trunc_text(text: str, max_len: int = 60) -> str:
    t = str(text or "").strip()
    return t if len(t) <= max_len else t[: max_len - 1].rstrip() + "…"


def normalize_url(url: str) -> str:
    u = str(url).strip().lower()
    if u.startswith("/"):
        u = f"https://connextglobal.com{u}"
    u = u.replace("http://", "https://").replace("https://www.", "https://")
    u = u.split("?")[0].split("#")[0]
    return u.rstrip("/") if u.endswith("/") and len(u) > len("https://connextglobal.com/") else u


def url_to_path(url: str) -> str:
    path = urlparse(normalize_url(url)).path
    if not path:
        return "/"
    return path.rstrip("/") if path != "/" and path.endswith("/") else path


def validate_connext_audit_url(url: str) -> tuple[bool, str]:
    clean = str(url or "").strip()
    if not clean:
        return False, "Enter a Connext URL to audit."
    parsed = urlparse(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False, "URL must start with https:// (e.g., https://connextglobal.com/...)."
    if not parsed.netloc.lower().endswith("connextglobal.com"):
        return False, "For security, the live On-Page Audit only inspects connextglobal.com URLs."
    return True, clean


def is_local_ph_or_student_noise(query: str) -> bool:
    """Blocks local PH job-directory & student noise while preserving real US B2B outsourcing queries (e.g. 'outsource to cebu', 'university back office outsourcing')."""
    q = str(query or "").lower().strip()
    if not q:
        return False
    if LOCAL_PH_STUDENT_STRICT_RE.search(q):
        return True
    if LOCAL_PH_CITY_OR_SCHOOL_RE.search(q):
        # Preserve explicit US B2B buyer queries (e.g., 'outsource medical billing to cebu', 'university back office outsourcing')
        has_b2b_buyer_intent = bool(re.search(r"\b(?:outsourc\w*|offshor\w*|nearshor\w*|co-?sourc\w*|staffing|staff augmentation|dedicated teams?|back[- ]office|seat leasing|staff leasing|bpo\s+(?:companies|services|providers?|partners?))\b", q, re.I))
        if not has_b2b_buyer_intent:
            return True
    return False


def is_relevant_to_connext(query: str, strict: bool = True) -> bool:
    """Strictly filters out off-topic queries unrelated to Connext Global's B2B staffing & outsourcing services."""
    q = str(query).lower().strip()
    if not q or len(q) < 4:
        return False
    if OFF_TOPIC_NOISE_RE.search(q):
        return False
    has_core_delivery = bool(CONNEXT_DELIVERY_CORE_RE.search(q))
    has_domain_b2b = bool(CONNEXT_DOMAIN_FUNCTION_RE.search(q) and STRICT_B2B_TEAM_CONTEXT_RE.search(q))
    # Block generic tutorial/consumer terms (e.g., standalone 'hotel', 'kpi', 'cpt code') unless paired with B2B outsourcing/staffing
    if GENERIC_TUTORIAL_NOISE_RE.search(q) and not (has_core_delivery or has_domain_b2b):
        return False
    if not strict:
        return True
    return has_core_delivery or has_domain_b2b


def classify_page_role(path: str, live_paths_set: set[str]) -> str:
    """
    Accurately classifies connextglobal.com URLs, including migrated root-level blogs
    published WITHOUT a /blog/ prefix so they are NEVER mislabeled as Service Pages.
    """
    p = path.rstrip("/") if path != "/" else "/"
    if p not in live_paths_set:
        return "Archived / Historical URL"
    if p == "/":
        return "Homepage"
    if p in EXACT_UTILITY_PATHS:
        return "Utility / Brand Page"
    if p in EXACT_CONTENT_HUB_PATHS:
        return "Content Hub / Glossary"
    if p == "/hipaa-compliant-virtual-medical-assistants" or (p.startswith("/industries/") and "/blog/" not in p):
        return "Industry Page"
    if p.startswith("/teams/") and "/blog/" not in p:
        return "Team Solution Page"
    if p.startswith("/services/") or p in EXACT_CORE_COMMERCIAL_PATHS:
        return "Service Model Page"
    if p.startswith("/locations"):
        return "Location Hub"
    if p.startswith("/tools"):
        return "Interactive Tool"
    if p.startswith("/case-studies/"):
        return "Case Study"
    if p.startswith("/white-paper/"):
        return "White Paper"
    if p.startswith("/one-pager/"):
        return "One-Pager"
    if p.startswith("/e-books/"):
        return "E-Book"
    if p.startswith("/blog/") or p.startswith("/insights/") or p.startswith("/general-outsourcing/"):
        return "Blog / Guide"
    return "Blog / Guide (Root URL)"


def classify_single_query_funnel(query: str) -> tuple[str, str]:
    q = str(query).lower().strip()
    has_price = bool(BOFU_PRICE_RE.search(q))
    has_buy = bool(BOFU_BUY_RE.search(q))
    has_action = bool(BOFU_ACTION_VERB_RE.search(q))
    has_delivery = bool(BUYER_DELIVERY_RE.search(q))
    has_how_eval = bool(HOW_TO_EVAL_RE.search(q))
    has_def = bool(TOFU_DEF_RE.search(q))
    has_edu = bool(TOFU_EDU_RE.search(q))
    has_mofu = bool(MOFU_EVAL_RE.search(q))
    has_geo = bool(GEO_RE.search(q))
    has_func = bool(CONNEXT_SPECIFIC_FUNCTION_RE.search(q))
    has_service = has_func or has_delivery

    if has_price and (has_service or has_geo or has_buy):
        return "BOFU — Ready to Buy", "Pricing / Cost Intent"
    if has_def and not (has_buy or has_action):
        return "TOFU — Awareness", "Definition / Meaning Lookup"
    if has_how_eval or re.search(r"\b(vs|versus|compare|comparison|pros and cons)\b", q):
        return "MOFU — Evaluating", "Evaluating Execution / Comparison"
    if has_edu and not (has_buy or has_action or has_price):
        return "TOFU — Awareness", "Educational / Trends"
    if has_action or (has_buy and (has_service or has_geo)):
        return "BOFU — Ready to Buy", "Vendor / Hiring Intent"
    if (has_func and has_delivery) or (has_geo and has_service):
        return "BOFU — Ready to Buy", "Commercial Service Intent"
    if has_mofu:
        return "MOFU — Evaluating", "Evaluating B2B Model"
    if has_func or has_delivery:
        return "MOFU — Evaluating", "Core B2B Service Research"
    return "TOFU — Awareness", "General Research"


def classify_cluster_funnel(topic: str, query_imp_pairs: list[tuple[str, int]], top_page_role: str = "") -> tuple[str, str]:
    scores = {"TOFU — Awareness": 0.0, "MOFU — Evaluating": 0.0, "BOFU — Ready to Buy": 0.0}
    reason_weights = {}

    t_stage, t_reason = classify_single_query_funnel(topic)
    total_imp = sum(imp for _, imp in query_imp_pairs) or 1
    scores[t_stage] += total_imp * 0.45
    reason_weights[(t_stage, t_reason)] = reason_weights.get((t_stage, t_reason), 0.0) + total_imp * 0.45

    for q, imp in query_imp_pairs:
        st_lbl, rsn = classify_single_query_funnel(q)
        w = max(float(imp), 1.0)
        scores[st_lbl] += w
        reason_weights[(st_lbl, rsn)] = reason_weights.get((st_lbl, rsn), 0.0) + w

    if top_page_role in ("Industry Page", "Team Solution Page", "Service Model Page"):
        scores["BOFU — Ready to Buy"] += total_imp * 0.08
    elif "Blog" in top_page_role:
        scores["TOFU — Awareness"] += total_imp * 0.05

    winning_stage = max(scores.items(), key=lambda x: x[1])[0]
    best_reason = max(
        ((rsn, w) for (stg, rsn), w in reason_weights.items() if stg == winning_stage),
        key=lambda x: x[1],
        default=(t_reason, 1.0),
    )[0]
    return winning_stage, best_reason


def human_rank_label(pos: float) -> str:
    if pos <= 0:
        return "Not Ranking"
    if pos <= 3.0:
        return f"Top 3 (#{pos:.1f})"
    if pos <= 10.0:
        return f"Page 1 (#{pos:.1f})"
    if pos <= 20.0:
        return f"Page 2 (#{pos:.1f})"
    return f"Page 3+ (#{pos:.1f})"


def compute_weighted_avg_rank(df: pd.DataFrame, weight_col: str = "impressions_7d") -> float:
    if df is None or df.empty or weight_col not in df.columns:
        return 0.0
    valid = df[(df[weight_col] > 0) & (df["connext_org_pos"] > 0)]
    if valid.empty:
        return 0.0
    return round(float((valid[weight_col] * valid["connext_org_pos"]).sum() / valid[weight_col].sum()), 1)


def classify_sector(text: str) -> str:
    txt = str(text or "")
    for sector_name, pattern in SECTOR_URL_PATTERNS:
        if pattern.search(txt):
            return sector_name
    for sector_name, pattern in SECTOR_PATTERNS:
        if pattern.search(txt):
            return sector_name
    return "General B2B Outsourcing & Staffing"


_EXCEL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")

def build_enterprise_excel_bytes(sheets_dict: dict[str, pd.DataFrame]) -> bytes:
    buf = io.BytesIO()
    sheets_written = 0
    used_sheet_names: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets_dict.items():
            if df is None or df.empty:
                continue
            base_sn = (re.sub(r"[\[\]:*?/\\]", "", str(name)).strip() or "Sheet")[:31]
            safe_name = base_sn
            suffix_i = 2
            while safe_name.lower() in used_sheet_names:
                suf = f"_{suffix_i}"
                safe_name = f"{base_sn[:31 - len(suf)]}{suf}"
                suffix_i += 1
            used_sheet_names.add(safe_name.lower())
            out_df = df.copy()
            drop_cols = [c for c in out_df.columns if out_df[c].apply(lambda x: isinstance(x, (list, dict))).any()]
            if drop_cols:
                out_df = out_df.drop(columns=drop_cols)
            for c in out_df.columns:
                if isinstance(out_df[c].dtype, pd.DatetimeTZDtype):
                    out_df[c] = out_df[c].dt.tz_localize(None)
                elif out_df[c].dtype == object or str(out_df[c].dtype) == "string":
                    out_df[c] = out_df[c].apply(
                        lambda v: _EXCEL_ILLEGAL_CHARS_RE.sub("", v) if isinstance(v, str) else v
                    )
            out_df.to_excel(writer, sheet_name=safe_name, index=False)
            ws = writer.sheets[safe_name]
            for col_cells in ws.columns:
                max_len = max((len(str(c.value or "")) for c in col_cells), default=10)
                ws.column_dimensions[col_cells[0].column_letter].width = min(max(max_len + 3, 12), 48)
            sheets_written += 1
        if sheets_written == 0:
            pd.DataFrame([{"Note": "No rows matched your active filters for this export."}]).to_excel(
                writer, sheet_name="Info", index=False
            )
    buf.seek(0)
    return buf.getvalue()


def _fetch_xml_root(sm_url: str, headers: dict, timeout: int = 8):
    with urllib.request.urlopen(urllib.request.Request(sm_url, headers=headers), timeout=timeout) as resp:
        raw_bytes = resp.read()
    if sm_url.lower().endswith(".gz") or raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
    return ET.fromstring(raw_bytes)


def _is_child_sitemap_loc(url: str) -> bool:
    p = urlparse(url).path.lower()
    return p.endswith(".xml") or p.endswith(".xml.gz")


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_live_sitemap_paths(session_nonce: str = "") -> tuple[list[str], str, str]:
    """Fetches the latest live connextglobal.com/sitemap.xml with CDN no-cache headers, returning (paths, label_with_utc, content_hash)."""
    _ = session_nonce
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; ConnextSEOSuite/5.1)",
        "Cache-Control": "no-cache, no-store, max-age=0",
        "Pragma": "no-cache",
    }
    synced_utc = datetime.now(timezone.utc).strftime("%H:%M UTC")
    try:
        root = _fetch_xml_root(SITEMAP_XML_URL, headers, timeout=10)
        locs = [el.text.strip() for el in root.iter() if el.tag.endswith("loc") and el.text]
        child_sitemaps = [u for u in locs if _is_child_sitemap_loc(u)]
        if child_sitemaps:
            all_urls = []
            for sm_url in child_sitemaps[:25]:
                try:
                    c_root = _fetch_xml_root(sm_url, headers, timeout=10)
                    all_urls.extend([el.text.strip() for el in c_root.iter() if el.tag.endswith("loc") and el.text])
                except Exception:
                    continue
            locs = all_urls
        paths = sorted({url_to_path(u) for u in locs if "connextglobal.com" in u.lower()})
        if len(paths) >= 50:
            sm_hash = hashlib.md5("|".join(paths).encode("utf-8")).hexdigest()[:10]
            return paths, f"Live sitemap.xml ({len(paths):,} URLs • Synced {synced_utc})", sm_hash
    except Exception:
        pass

    try:
        with urllib.request.urlopen(urllib.request.Request(SITEMAP_HTML_URL, headers=headers), timeout=10) as resp:
            html_text = resp.read().decode("utf-8", errors="ignore")
        paths = sorted({url_to_path(h) for h in re.findall(r'href=["\']((?:https?://(?:www\.)?connextglobal\.com)?/[^"\'#?]*)["\']', html_text, re.I)})
        if len(paths) >= 50:
            sm_hash = hashlib.md5("|".join(paths).encode("utf-8")).hexdigest()[:10]
            return paths, f"Live /sitemap ({len(paths):,} URLs • Synced {synced_utc})", sm_hash
    except Exception:
        pass

    fallback = sorted(set(CORE_LIVE_PATHS))
    sm_hash = hashlib.md5("|".join(fallback).encode("utf-8")).hexdigest()[:10]
    return fallback, f"Core Pages Fallback ({len(fallback)} URLs • {synced_utc})", sm_hash


@st.cache_resource(show_spinner=False)
def _build_index_from_paths(all_paths: tuple[str, ...]):
    live_set = set(all_paths)
    live_df = pd.DataFrame({"path": sorted(live_set)})
    live_df["full_url"] = live_df["path"].apply(lambda p: "https://connextglobal.com/" if p == "/" else f"https://connextglobal.com{p}")
    live_df["role"] = live_df["path"].apply(lambda p: classify_page_role(p, live_set))
    live_df["is_money_page"] = live_df["role"].isin(["Industry Page", "Team Solution Page", "Service Model Page", "Location Hub"])
    live_df["is_content_page"] = live_df["role"].isin([
        "Blog / Guide", "Blog / Guide (Root URL)", "Case Study", "White Paper", "One-Pager", "E-Book"
    ])
    live_df["slug_text"] = (
        live_df["path"]
        .str.replace(r"^/(industries|teams|services|locations|tools|blog|case-studies|white-paper|one-pager|e-books|insights)/", "", regex=True)
        .str.replace(r"[/\-_]", " ", regex=True)
        .str.strip()
    )
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b")
    mat = vec.fit_transform(live_df["slug_text"].fillna(""))
    return live_set, live_df, vec, mat


def check_topic_against_sitemap(
    topic: str,
    queries_sample: str,
    vertical: str,
    live_set: set[str],
    live_df: pd.DataFrame,
    vec: TfidfVectorizer,
    mat,
    gsc_live_entries: list[tuple[str, float]] | None = None,
) -> dict:
    """
    Strictly separates verified Commercial Service Pages (`best_money_url` — NEVER a blog)
    from existing Editorial Blogs (both `/blog/...` and root-level blogs without `/blog/`).
    """
    combined_text = f"{topic} {queries_sample}".strip()
    sims = cosine_similarity(vec.transform([combined_text]), mat).flatten()
    scored = live_df.copy()
    scored["raw_sim"] = sims
    scored["sim"] = sims

    topic_tokens = {w for w in re.findall(r"[a-z0-9]+", topic.lower()) if len(w) > 2 and w not in GENERIC_BRAND_STOPWORDS}
    scored["token_overlap"] = scored["slug_text"].apply(
        lambda s: (len(topic_tokens & set(re.findall(r"[a-z0-9]+", str(s).lower()))) / len(topic_tokens)) if topic_tokens else 0.0
    )

    boosted_path = None
    for pat, target_path in MONEY_PAGE_BOOST_RULES:
        if pat.search(topic) and target_path in live_set:
            boosted_path = target_path
            scored.loc[scored["path"] == target_path, "sim"] += 0.45
            break
    if boosted_path is None and vertical != "General B2B Outsourcing & Staffing":
        for pat, target_path in MONEY_PAGE_BOOST_RULES:
            if pat.search(combined_text) and target_path in live_set:
                boosted_path = target_path
                scored.loc[scored["path"] == target_path, "sim"] += 0.45
                break

    money_df = scored[scored["is_money_page"]].sort_values("sim", ascending=False)
    content_df = scored[scored["is_content_page"]].sort_values(["raw_sim", "token_overlap"], ascending=False)

    if boosted_path is not None:
        best_money_url = f"https://connextglobal.com{boosted_path}"
        best_money_role = classify_page_role(boosted_path, live_set)
        has_strong_money = True
    elif not money_df.empty and float(money_df.iloc[0]["sim"]) >= 0.24:
        best_money_url = money_df.iloc[0]["full_url"]
        best_money_role = money_df.iloc[0]["role"]
        has_strong_money = True
    else:
        fallback_path = VERTICAL_DEFAULT_SERVICE_PAGE.get(vertical, "/our-service-model")
        best_money_url = f"https://connextglobal.com{fallback_path}"
        best_money_role = classify_page_role(fallback_path, live_set) if fallback_path in live_set else "Service Model Page"
        has_strong_money = False

    eligible_df = scored[scored["is_money_page"] | scored["is_content_page"]]
    existing_matches = eligible_df[
        (eligible_df["raw_sim"] >= 0.30) | (eligible_df["token_overlap"] >= 0.67)
    ].sort_values(["token_overlap", "raw_sim"], ascending=False)

    scored_lookup = scored.set_index("path")[["raw_sim", "token_overlap", "role"]].to_dict("index")
    strong_gsc_match = None
    for u, pos in (gsc_live_entries or []):
        p = url_to_path(u)
        info = scored_lookup.get(p)
        if not info or info["role"] in {"Homepage", "Utility / Brand Page", "Content Hub / Glossary"}:
            continue
        if info["token_overlap"] >= 0.50 or info["raw_sim"] >= 0.22 or (0 < pos <= 10.0):
            strong_gsc_match = (u, info["role"], max(info["raw_sim"], info["token_overlap"]))
            break

    if strong_gsc_match:
        already_exists = True
        closest_url, closest_role, overlap_val = strong_gsc_match
        closest_pct = int(round(max(overlap_val, 0.75) * 100))
    elif len(existing_matches) > 0:
        already_exists = True
        closest_url = existing_matches.iloc[0]["full_url"]
        closest_role = existing_matches.iloc[0]["role"]
        closest_pct = int(round(max(float(existing_matches.iloc[0]["raw_sim"]), float(existing_matches.iloc[0]["token_overlap"])) * 100))
    else:
        already_exists = False
        closest_url = best_money_url
        closest_role = best_money_role
        closest_pct = 0

    return {
        "best_money_url": best_money_url,
        "best_money_role": best_money_role,
        "has_strong_money_match": has_strong_money,
        "already_exists_in_sitemap": already_exists,
        "closest_existing_url": closest_url,
        "closest_existing_role": closest_role,
        "closest_overlap_pct": min(100, closest_pct),
        "existing_sitemap_matches": existing_matches.head(3)[["full_url", "role"]].to_dict("records"),
        "top_money_pages": money_df.head(3)[["full_url", "role", "sim"]].to_dict("records"),
        "top_content_pages": content_df[content_df["raw_sim"] >= 0.10].head(5)[["full_url", "role", "raw_sim"]].to_dict("records"),
    }


def build_rsa_assets(topic: str) -> tuple[list[tuple[str, str]], list[str]]:
    clean_kw = re.sub(r"\s+", " ", topic.strip()).title()
    short_kw = ""
    for w in clean_kw.split():
        cand = f"{short_kw} {w}".strip()
        if len(cand) <= 22:
            short_kw = cand
        else:
            break
    short_kw = short_kw or clean_kw[:22].strip()
    _low_sk = short_kw.lower()
    _h2_kw = f"Hire {short_kw}" if _low_sk.startswith(("outsource", "outsourcing", "offshore", "nearshore")) else f"Outsource {short_kw}"
    _h3_kw = f"Custom {short_kw}" if _low_sk.startswith("dedicated") else f"Dedicated {short_kw}"
    raw_h = [
        ("Keyword", short_kw[:30]), ("Keyword", _h2_kw), ("Keyword", _h3_kw),
        ("Value", "Build Your Dedicated Team"), ("Value", "Global Scale, Local Touch"),
        ("Value", "Custom Offshore Staffing"), ("Value", "Seamless Team Integration"),
        ("CTA", "Scale Your Team Today"), ("CTA", "Book a Staffing Consultation"), ("CTA", "Request Custom Team Pricing"),
    ]
    valid_h, seen_h = [], set()
    for cat, h in raw_h:
        hc = h.strip()
        if len(hc) <= 30 and hc.lower() not in seen_h:
            valid_h.append((cat, hc))
            seen_h.add(hc.lower())
    raw_d = [
        f"Extend your team with dedicated {short_kw.lower()} talent built around your workflows.",
        "Overcome talent shortages and high overhead with transparent, custom offshore staffing.",
        "People-centric global teams that integrate seamlessly with your culture and operations.",
        "Scale faster with full operational support, high retention, and dedicated management.",
    ]
    return valid_h, [d[:90].strip() for d in raw_d if len(d) <= 90]


def build_faq_jsonld(topic: str, queries_list: list[str]) -> str:
    clean_subj = _clean_topic_subject(topic)
    q_words = re.compile(r"\b(how|what|why|when|where|which|can|does|is|are|should|cost|pricing|rates|vs|versus|benefits)\b", re.I)
    questions = [q.strip().rstrip("?").capitalize() + "?" for q in queries_list if q_words.search(q)][:6]
    if not questions:
        questions = [
            f"How does {clean_subj} work with Connext Global?",
            f"What is the cost of {clean_subj} compared to in-house hiring?",
            f"How fast can Connext build a dedicated {clean_subj} team?",
        ]
    schema_obj = {
        "@context": "https://schema.org",
        "@type": "FAQPage",
        "mainEntity": [
            {
                "@type": "Question",
                "name": q_text,
                "acceptedAnswer": {
                    "@type": "Answer",
                    "text": f"Connext Global helps US companies scale {clean_subj} with dedicated, co-managed teams aligned to your workflows, compliance standards, and KPIs.",
                },
            }
            for q_text in questions
        ],
    }
    return f'<script type="application/ld+json">\n{json.dumps(schema_obj, indent=2)}\n</script>'


# ==============================================================================
# LIVE ON-PAGE SEO & AI-READINESS GRADER ($0)
# ==============================================================================
def _check_kw_alignment(target_keywords: tuple[str, ...], title: str, h1s: list[str]) -> tuple[bool, str]:
    if not target_keywords:
        return False, ""
    primary_kw = target_keywords[0].lower().strip()
    haystack = (title + " " + " ".join(h1s)).lower()
    if primary_kw in haystack:
        return True, primary_kw
    kw_tokens = [w for w in re.findall(r"[a-z0-9]+", primary_kw) if len(w) > 2]
    if not kw_tokens:
        return False, primary_kw
    hay_tokens = set(re.findall(r"[a-z0-9]+", haystack))
    matched = sum(1 for t in kw_tokens if t in hay_tokens or any(ht.startswith(t[:5]) for ht in hay_tokens if len(t) >= 5))
    return (matched / len(kw_tokens)) >= 0.75, primary_kw


@st.cache_data(ttl=3600, show_spinner=False)
def run_live_onpage_seo_audit(url: str, target_keywords: tuple[str, ...]) -> dict:
    ok_u, msg_u = validate_connext_audit_url(url)
    if not ok_u:
        return {"error": msg_u}
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        with urllib.request.urlopen(urllib.request.Request(msg_u, headers=headers), timeout=10) as resp:
            raw_html = resp.read(250000).decode("utf-8", errors="ignore")
    except Exception as exc:
        return {"error": f"Could not fetch live page: {exc}"}

    clean_html = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    m_t = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.I | re.S)
    title = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_t.group(1)))).strip() if m_t else ""

    m_d = re.search(r'<meta[^>]+name=["\']description["\'][^>]+content=["\'](.*?)["\']', raw_html, re.I | re.S)
    if not m_d:
        m_d = re.search(r'<meta[^>]+content=["\'](.*?)["\'][^>]+name=["\']description["\']', raw_html, re.I | re.S)
    meta_desc = re.sub(r"\s+", " ", html.unescape(m_d.group(1))).strip() if m_d else ""

    h1s = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<h1[^>]*>(.*?)</h1>", clean_html, re.I | re.S)]
    h2s = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<h2[^>]*>(.*?)</h2>", clean_html, re.I | re.S)]
    word_count = len(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", clean_html))).split())

    has_jsonld = bool(re.search(r"application/ld\+json", raw_html, re.I))
    has_faq_schema = bool(re.search(r'"FAQPage"', raw_html, re.I))
    kw_aligned, primary_kw = _check_kw_alignment(target_keywords, title, h1s)

    checks, score = [], 0
    if 30 <= len(title) <= 65:
        score += 18; checks.append({"Check": "Title Tag Length", "Status": "Pass", "Detail": f"{len(title)} chars — {trunc_text(title, 75)}"})
    else:
        checks.append({"Check": "Title Tag Length", "Status": "Optimize", "Detail": f"{len(title)} chars (target 30–65) — {trunc_text(title, 75)}"})

    if 110 <= len(meta_desc) <= 165:
        score += 14; checks.append({"Check": "Meta Description", "Status": "Pass", "Detail": f"{len(meta_desc)} chars"})
    else:
        checks.append({"Check": "Meta Description", "Status": "Optimize", "Detail": f"{len(meta_desc)} chars (target 110–165)"})

    if len(h1s) == 1:
        score += 14; checks.append({"Check": "H1 Main Heading", "Status": "Pass", "Detail": f"1 H1: {trunc_text(h1s[0], 75)}"})
    else:
        checks.append({"Check": "H1 Main Heading", "Status": "Fix", "Detail": f"Found {len(h1s)} H1 tags (use exactly 1)"})

    if len(h2s) >= 3:
        score += 14; checks.append({"Check": "H2 Subheadings (Scannability)", "Status": "Pass", "Detail": f"{len(h2s)} H2 subheadings detected"})
    else:
        checks.append({"Check": "H2 Subheadings (Scannability)", "Status": "Optimize", "Detail": f"Only {len(h2s)} H2 tags (add 3+ question H2s)"})

    if kw_aligned:
        score += 16; checks.append({"Check": "Target Keyword Match", "Status": "Pass", "Detail": f"'{primary_kw}' aligned in Title/H1"})
    else:
        checks.append({"Check": "Target Keyword Match", "Status": "Missing", "Detail": f"Include '{primary_kw}' in Title or H1"})

    if word_count >= 600:
        score += 12; checks.append({"Check": "Content Depth", "Status": "Pass", "Detail": f"~{word_count:,} words"})
    else:
        checks.append({"Check": "Content Depth", "Status": "Thin", "Detail": f"~{word_count:,} words (expand to 700+ words)"})

    if has_jsonld:
        score += 12; checks.append({"Check": "Structured Data (AI Readiness)", "Status": "Pass" if has_faq_schema else "Partial", "Detail": "FAQPage + JSON-LD active" if has_faq_schema else "JSON-LD found; add FAQPage from Content Gaps & Links"})
    else:
        checks.append({"Check": "Structured Data (AI Readiness)", "Status": "Missing", "Detail": "Add FAQPage JSON-LD from Content Gaps & Links"})

    return {
        "url": msg_u,
        "score": score,
        "checks": pd.DataFrame(checks),
        "title": title,
        "meta_desc": meta_desc,
        "h1s": h1s[:3],
        "h2s": h2s[:10],
        "word_count": word_count,
        "has_jsonld": has_jsonld,
        "has_faq_schema": has_faq_schema,
    }


# ==============================================================================
# KEYWORD PLANNER ($0 CSV PARSER) & GSC LOADERS (INSTANT IN-MEMORY FILTERING)
# ==============================================================================
def _read_uploaded_bytes(uploaded_file) -> bytes:
    """Reads UploadedFile bytes non-destructively via getvalue() so reruns never hit EOF."""
    if hasattr(uploaded_file, "getvalue"):
        return uploaded_file.getvalue()
    if hasattr(uploaded_file, "seek"):
        try:
            uploaded_file.seek(0)
        except Exception:
            pass
    return uploaded_file.read()


def parse_keyword_planner_csv(uploaded_file) -> dict:
    fname = uploaded_file.name.lower()
    raw_bytes = _read_uploaded_bytes(uploaded_file)
    if fname.endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(io.BytesIO(raw_bytes))
        preview = xl.parse(xl.sheet_names[0], header=None, nrows=12)
        hdr_idx = 0
        for idx_r, row_vals in preview.iterrows():
            row_txt = " ".join(str(v).lower() for v in row_vals.values if pd.notna(v))
            if ("keyword" in row_txt or "palabra clave" in row_txt) and any(
                k in row_txt for k in ("monthly searches", "search volume", "bid", "búsquedas", "puja", "competition", "competencia")
            ):
                hdr_idx = int(idx_r)
                break
        df = xl.parse(xl.sheet_names[0], header=hdr_idx)
    else:
        for enc in ("utf-16", "utf-8-sig", "utf-8", "latin-1"):
            try:
                txt = raw_bytes.decode(enc)
                if "\x00" in txt[:200]:
                    continue
                lines = [ln for ln in txt.splitlines() if ln.strip()]
                hdr_idx = next(
                    (
                        i for i, ln in enumerate(lines[:12])
                        if ("keyword" in ln.lower() or "palabra clave" in ln.lower())
                        and any(k in ln.lower() for k in ("monthly searches", "search volume", "bid", "búsquedas", "puja"))
                    ),
                    0,
                )
                df = pd.read_csv(io.StringIO("\n".join(lines[hdr_idx:])), sep=None, engine="python")
                break
            except Exception:
                continue
        else:
            raise ValueError("Could not decode Keyword Planner CSV.")

    df.columns = [str(c).lower().strip() for c in df.columns]
    kw_c = next((c for c in df.columns if "keyword" in c or "palabra clave" in c), None)
    vol_c = next((c for c in df.columns if any(k in c for k in ("monthly searches", "search volume", "búsquedas mensuales"))), None)
    low_c = next((c for c in df.columns if "low range" in c or "intervalo bajo" in c), None)
    high_c = next((c for c in df.columns if "high range" in c or "intervalo alto" in c), None)
    comp_c = next((c for c in df.columns if c in ("competition", "competencia")), None)
    if not kw_c:
        raise ValueError("Missing 'Keyword' column in Keyword Planner CSV.")

    vol_vals = clean_numeric_series(df[vol_c]).fillna(0).astype(int) if vol_c else pd.Series(0, index=df.index)
    low_vals = clean_numeric_series(df[low_c]).fillna(0.0) if low_c else pd.Series(0.0, index=df.index)
    high_vals = clean_numeric_series(df[high_c]).fillna(0.0) if high_c else pd.Series(0.0, index=df.index)

    out = {}
    for idx, r in df.iterrows():
        k = str(r[kw_c]).lower().strip()
        if not k or k == "nan":
            continue
        comp_s = str(r[comp_c]).strip() if comp_c and pd.notna(r[comp_c]) else "—"
        out[k] = {
            "kp_volume": int(vol_vals.loc[idx]),
            "kp_low_bid": round(float(low_vals.loc[idx]), 2),
            "kp_high_bid": round(float(high_vals.loc[idx]), 2),
            "kp_competition": comp_s,
        }
    return out


def _read_csv_or_zip(uploaded_file, preferred_names: list[str]) -> pd.DataFrame:
    raw_bytes = _read_uploaded_bytes(uploaded_file)
    if uploaded_file.name.lower().endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX")]
            if not csvs:
                raise ValueError("No CSV found in ZIP.")
            chosen = next((n for p in preferred_names for n in csvs if p in n.lower()), csvs[0])
            with zf.open(chosen) as f:
                return pd.read_csv(io.BytesIO(f.read()))
    return pd.read_csv(io.BytesIO(raw_bytes))


def parse_gsc_web_upload(uploaded_file) -> pd.DataFrame:
    df = _read_csv_or_zip(uploaded_file, ["quer", "page", "chart", "date"])
    df.columns = [c.lower().strip() for c in df.columns]
    df = df.rename(columns={"top queries": "query", "top pages": "page"})
    missing = {"date", "query", "page", "impressions", "position"} - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}. "
            "Upload a combined GSC export containing Date, Query, Page, Clicks, Impressions, and Position (e.g., from Looker Studio or GSC API)."
        )
    dt_series = pd.to_datetime(df["date"], errors="coerce")
    if getattr(dt_series.dt, "tz", None) is not None:
        dt_series = dt_series.dt.tz_localize(None)
    df["date"] = dt_series.dt.normalize()
    df = df.dropna(subset=["date"]).copy()
    df["query"] = df["query"].astype(str).str.lower().str.strip()
    df["page"] = df["page"].astype(str).apply(normalize_url)
    df["clicks"] = clean_numeric_series(df["clicks"]).fillna(0).astype(int) if "clicks" in df.columns else 0
    df["impressions"] = clean_numeric_series(df["impressions"]).fillna(0).astype(int)
    df["position"] = clean_numeric_series(df["position"]).fillna(0.0)
    df = df[(df["query"] != "") & (df["impressions"] > 0)][["date", "query", "page", "clicks", "impressions", "position"]].copy()
    if df.empty:
        return df.reset_index(drop=True)
    df["_wpos"] = df["position"] * df["impressions"]
    df = df.groupby(["date", "query", "page"], as_index=False).agg(
        clicks=("clicks", "sum"),
        impressions=("impressions", "sum"),
        _wpos=("_wpos", "sum"),
    )
    df["position"] = (df["_wpos"] / np.maximum(df["impressions"], 1)).round(2)
    return df.drop(columns=["_wpos"]).reset_index(drop=True)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_gsc_api_raw(creds_dict: dict, site_url: str, lookback_days: int) -> pd.DataFrame:
    """Fetches raw GSC data in parallel 15-day windows (cached 1h) so 45–180d syncs never hit row-cap starvation on recent dates."""
    end_dt = datetime.now(timezone.utc).date()
    # Pad start_dt by +2 days so GSC's 2-day incomplete freshness lag still leaves a full lookback_days complete window
    start_dt = end_dt - timedelta(days=int(lookback_days) + 2)

    windows = []
    cur_d = start_dt
    while cur_d <= end_dt:
        nxt_d = min(end_dt, cur_d + timedelta(days=14))
        windows.append((cur_d, nxt_d))
        cur_d = nxt_d + timedelta(days=1)

    def _pull_chunk(win_pair: tuple) -> list[dict]:
        w_start, w_end = win_pair
        creds = service_account.Credentials.from_service_account_info(creds_dict, scopes=["https://www.googleapis.com/auth/webmasters.readonly"])
        service = build("searchconsole", "v1", credentials=creds)
        c_rows = []
        start_row, row_limit, max_rows = 0, 25000, 150000
        first_incomplete = None
        while start_row < max_rows:
            resp = None
            for attempt in range(2):
                try:
                    resp = service.searchanalytics().query(
                        siteUrl=site_url.strip(),
                        body={
                            "startDate": w_start.isoformat(),
                            "endDate": w_end.isoformat(),
                            "dimensions": ["date", "query", "page"],
                            "dataState": "all",
                            "rowLimit": row_limit,
                            "startRow": start_row,
                        },
                    ).execute()
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.5)
                    else:
                        raise
            if resp is None:
                break
            if first_incomplete is None:
                first_incomplete = str((resp.get("metadata") or {}).get("firstIncompleteDate") or "None")
            batch = resp.get("rows", [])
            if not batch:
                break
            for r in batch:
                date_str, query, page = r["keys"]
                if (first_incomplete != "None" and date_str >= first_incomplete) or r["impressions"] <= 0:
                    continue
                clean_q = query.lower().strip()
                if not clean_q:
                    continue
                c_rows.append({
                    "date": date_str,
                    "query": clean_q,
                    "page": normalize_url(page),
                    "clicks": int(round(float(r.get("clicks", 0)))),
                    "impressions": int(round(float(r["impressions"]))),
                    "position": float(r["position"]),
                })
            if len(batch) < row_limit:
                break
            start_row += row_limit
        return c_rows

    rows = []
    if len(windows) == 1:
        rows = _pull_chunk(windows[0])
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(windows))) as ex:
            for chunk_rows in ex.map(_pull_chunk, windows):
                rows.extend(chunk_rows)

    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["_wpos"] = df["position"] * df["impressions"]
        df = df.groupby(["date", "query", "page"], as_index=False).agg(
            clicks=("clicks", "sum"),
            impressions=("impressions", "sum"),
            _wpos=("_wpos", "sum"),
        )
        df["position"] = (df["_wpos"] / np.maximum(df["impressions"], 1)).round(2)
        df = df.drop(columns=["_wpos"]).reset_index(drop=True)
    return df


def apply_gsc_memory_filters(
    raw_gsc_df: pd.DataFrame,
    brand_regex: str,
    custom_negatives: str,
    exclude_local_ph: bool,
    strict_b2b: bool,
    exclude_glossary: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Applies all sidebar filters in-memory (<0.2s) without ever re-calling the GSC API."""
    if raw_gsc_df.empty:
        return pd.DataFrame(), pd.DataFrame(columns=["Wasted Non-B2B Query", "Wasted GSC Impr."])
    df = raw_gsc_df.copy()
    brand_pat = compile_safe_pipe_regex(brand_regex)
    custom_pat = compile_safe_pipe_regex(custom_negatives)
    df["is_branded"] = df["query"].apply(lambda q: bool(brand_pat.search(q))) if brand_pat else False

    def _is_job_or_noise(q: str) -> bool:
        if STRICT_NON_INDUSTRY_REGEX.search(q) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(q):
            return True
        if exclude_local_ph and is_local_ph_or_student_noise(q):
            return True
        if custom_pat and custom_pat.search(q):
            return True
        return False

    noise_mask = df["query"].apply(_is_job_or_noise)

    neg_df = (
        df[noise_mask]
        .groupby("query", as_index=False)["impressions"].sum()
        .sort_values("impressions", ascending=False)
        .head(250)
    )
    neg_df.columns = ["Wasted Non-B2B Query", "Wasted GSC Impr."]
    clean_df = df[~noise_mask].copy()
    if not clean_df.empty:
        clean_df = clean_df[
            clean_df["is_branded"] | clean_df["query"].apply(lambda q: is_relevant_to_connext(q, strict=strict_b2b))
        ].copy()
    if exclude_glossary and not clean_df.empty:
        clean_df = clean_df[
            clean_df["is_branded"] | (~clean_df["query"].apply(lambda q: bool(TOFU_DEF_RE.search(q))))
        ].copy()
    return clean_df.reset_index(drop=True), neg_df


# ==============================================================================
# ON-DEMAND COMPETITOR NEW BLOGS + US GOOGLE ADS TRANSPARENCY + DISCOVERY
# ==============================================================================
def is_competitor_blog_url(url: str, src_sitemap_name: str = "") -> bool:
    path = urlparse(url).path.strip().rstrip("/")
    if not path or path == "/" or BLOG_EXCLUDE_PATH_RE.search(path):
        return False
    parts = [p for p in path.split("/") if p]
    if not parts or parts[-1].isdigit():
        return False
    if len(parts) >= 2 and BLOG_INCLUDE_PATH_RE.search(path) and len(parts[-1]) >= 5:
        return True
    sm_l = str(src_sitemap_name or "").lower()
    if any(k in sm_l for k in ("post", "blog", "article", "insight", "news", "resource")):
        if len(parts[-1]) >= 8 and "-" in parts[-1]:
            return True
    return False


def extract_blog_keywords(slug: str, title: str, h1: str, meta_desc: str, h2s: list[str]) -> str:
    sources = [
        (slug.replace("-", " ").replace("_", " "), 3.2),
        (title, 3.0), (h1, 2.8), (" | ".join(h2s[:8]), 2.0), (meta_desc, 1.4),
    ]
    phrase_scores = {}
    for text, weight in sources:
        if not text:
            continue
        for chunk in re.split(r"[:|–—\-?,.;!()\[\]]+", text.lower()):
            tokens = [t for t in re.findall(r"[a-z0-9]+", chunk) if (len(t) > 2 or t in {"ai", "it", "hr", "qa", "va", "ap", "ar"}) and t not in COMP_BRAND_WORDS]
            for n in (3, 2):
                for i in range(len(tokens) - n + 1):
                    gram = tokens[i:i + n]
                    if any(w in BLOG_KW_STOPWORDS for w in gram):
                        continue
                    phrase = " ".join(gram)
                    phrase_scores[phrase] = phrase_scores.get(phrase, 0.0) + weight * (1.45 if n == 3 else 1.0)

    ranked = sorted(phrase_scores.items(), key=lambda x: (-x[1], -len(x[0])))
    selected, selected_sets = [], []
    for phrase, _ in ranked:
        ptoks = set(phrase.split())
        if any(phrase in ex or ex in phrase or len(ptoks & ex_t) >= 2 for ex, ex_t in zip(selected, selected_sets)):
            continue
        selected.append(phrase)
        selected_sets.append(ptoks)
        if len(selected) >= 4:
            break
    if not selected:
        fallback = [w for w in re.findall(r"[a-z]{3,}", slug.lower()) if w not in BLOG_KW_STOPWORDS and w not in COMP_BRAND_WORDS]
        return ", ".join(fallback[:4]) or slug.replace("-", " ")
    return ", ".join(selected)


def _classify_blog_content_format(headline: str, slug: str, h2s: list[str]) -> str:
    txt = f"{headline} {slug.replace('-', ' ')} {' '.join(h2s[:4])}".lower()
    if re.search(r"\b(vs\.?|versus|compare|comparison|alternatives?)\b", txt):
        return "Comparison (vs)"
    if re.search(r"\b(cost|costs|pricing|price|rates?|salary|roi|budget|calculator)\b", txt):
        return "Pricing / Cost"
    if re.search(r"\b(how to|step[- ]by[- ]step|complete guide|ultimate guide|guide to|playbook)\b", txt):
        return "How-To / Guide"
    if re.search(r"(^|\b)(\d+\s+(best|top|ways|tips|reasons|steps|benefits|mistakes|trends|strategies)|best\s+|top\s+\d+)\b", txt):
        return "Listicle / Best-Of"
    if re.search(r"\b(trends?|statistics|stats|report|benchmark|forecast|outlook|state of)\b", txt):
        return "Trends / Stats"
    if re.search(r"\b(checklist|framework|template|roadmap|model|matrix)\b", txt):
        return "Checklist / Framework"
    return "Editorial Article"


def _extract_schemas_from_html(raw_html: str) -> tuple[list[str], str]:
    """Extracts JSON-LD schema @type values and any datePublished/dateModified from raw HTML."""
    found_types: list[str] = []
    pub_date = ""

    def _walk(obj):
        nonlocal pub_date
        if isinstance(obj, dict):
            if "@type" in obj:
                tv = obj["@type"]
                for item in (tv if isinstance(tv, list) else [tv]):
                    if item:
                        found_types.append(str(item).split("/")[-1].strip())
            for dk in ("dateModified", "datePublished"):
                if not pub_date and obj.get(dk):
                    m_d = re.search(r"(\d{4}-\d{2}-\d{2})", str(obj[dk]))
                    if m_d:
                        pub_date = m_d.group(1)
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for el in obj:
                _walk(el)

    for m_sc in re.findall(r"""<script[^>]+type=["']application/ld\+json["'][^>]*>(.*?)</script>""", raw_html, re.I | re.S):
        blk = m_sc.strip()
        if not blk:
            continue
        try:
            _walk(json.loads(blk))
        except Exception:
            for mt in re.findall(r'"@type"\s*:\s*"([^"]+)"', blk):
                found_types.append(mt.split("/")[-1].strip())
            if not pub_date:
                md = re.search(r'"date(?:Modified|Published)"\s*:\s*"(\d{4}-\d{2}-\d{2})', blk)
                if md:
                    pub_date = md.group(1)

    if not pub_date:
        m_meta_dt = re.search(
            r"""<meta[^>]+(?:property|name)=["'](?:article:(?:modified|published)_time|og:updated_time|publish_date|date)["'][^>]+content=["'](\d{4}-\d{2}-\d{2})""",
            raw_html,
            re.I,
        ) or re.search(
            r"""<meta[^>]+content=["'](\d{4}-\d{2}-\d{2})[^"']*["'][^>]+(?:property|name)=["'](?:article:(?:modified|published)_time|og:updated_time|publish_date|date)["']""",
            raw_html,
            re.I,
        )
        if m_meta_dt:
            pub_date = m_meta_dt.group(1)

    unique_types = sorted({t for t in found_types if t})
    return unique_types, pub_date


def _parse_robots_ai_bot_policy(rob_txt: str) -> str:
    """Checks competitor robots.txt for AI search crawler blocks (GPTBot, ClaudeBot, PerplexityBot, Google-Extended)."""
    if not rob_txt.strip():
        return "Default Open"
    rules: dict[str, list[tuple[str, str]]] = {}
    curr_agents: list[str] = []
    for raw_ln in rob_txt.splitlines():
        ln = raw_ln.split("#", 1)[0].strip()
        if not ln or ":" not in ln:
            continue
        k, v = [x.strip() for x in ln.split(":", 1)]
        kl = k.lower()
        if kl == "user-agent":
            ag = v.lower()
            if curr_agents and rules.get(curr_agents[-1]):
                curr_agents = [ag]
            else:
                curr_agents.append(ag)
            rules.setdefault(ag, [])
        elif kl in ("disallow", "allow") and curr_agents:
            for ag in curr_agents:
                rules.setdefault(ag, []).append((kl, v))

    wildcard = rules.get("*", [])
    blocked = []
    for bot in ("GPTBot", "OAI-SearchBot", "ClaudeBot", "PerplexityBot", "Google-Extended"):
        active = rules.get(bot.lower())
        eff = active if active is not None else wildcard
        dis = [val for d, val in eff if d == "disallow" and val]
        alw = [val for d, val in eff if d == "allow" and val]
        if "/" in dis and "/" not in alw:
            blocked.append(bot)
    if not blocked:
        return "Open (All AI Bots)"
    return f"Blocked: {', '.join(blocked[:3])}" + (f" (+{len(blocked)-3})" if len(blocked) > 3 else "")


def _is_competitor_commercial_page_url(url: str, src_sitemap_name: str = "") -> bool:
    """Identifies non-blog commercial/service/industry/location/tool pages in a competitor XML sitemap."""
    path = urlparse(url).path.strip().rstrip("/")
    if not path or path == "/":
        return False
    if is_competitor_blog_url(url, src_sitemap_name):
        return False
    skip_re = re.compile(
        r"(^/(es|pt|fr|de|ja|zh|ph|co|mx)/|/category/|/categories/|/tag/|/tags/|/author/|/authors/|"
        r"/page/\d+|/feed/?$|/careers?|/jobs?/|/privacy|/terms|/cookie|/contact|/login|/signup|"
        r"/sitemap|/wp-content|/team/|/people/|/thank-?you|"
        r"\.(pdf|jpg|jpeg|png|gif|webp|svg|mp4|zip|docx|xlsx|pptx|xml)$)",
        re.I,
    )
    if skip_re.search(path):
        return False
    return True


def _scrape_blog_metadata(url: str, slug: str) -> dict:
    """Extracts headline, meta summary, keywords, H2 outline, estimated word count, schemas, format & HTML publish date."""
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    title_txt, h1_txt, meta_txt, h2_list = "", "", "", []
    word_count, schemas, html_pub_date = 0, [], ""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=7) as resp:
            raw_html = resp.read(160000).decode("utf-8", errors="ignore")
        schemas, html_pub_date = _extract_schemas_from_html(raw_html)
        clean_html = re.sub(r"<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
        m_t = re.search(r"<title[^>]*>(.*?)</title>", clean_html, re.I | re.S)
        if m_t:
            title_txt = re.split(r"\s+[|\-–—]\s+", re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_t.group(1)))).strip())[0].strip()
        m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", clean_html, re.I | re.S)
        if m_h1:
            h1_txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", m_h1.group(1)))).strip()
        m_desc = (
            re.search(r"""<meta[^>]+name=["']description["'][^>]+content=["'](.*?)["']""", clean_html, re.I | re.S)
            or re.search(r"""<meta[^>]+content=["'](.*?)["'][^>]+name=["']description["']""", clean_html, re.I | re.S)
            or re.search(r"""<meta[^>]+property=["']og:description["'][^>]+content=["'](.*?)["']""", clean_html, re.I | re.S)
        )
        if m_desc:
            meta_txt = re.sub(r"\s+", " ", html.unescape(m_desc.group(1))).strip()
        for h2_m in re.findall(r"<h2[^>]*>(.*?)</h2>", clean_html, re.I | re.S)[:10]:
            h2_c = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", h2_m))).strip()
            if 4 <= len(h2_c) <= 130:
                h2_list.append(h2_c)
        body_no_chrome = re.sub(r"<(header|footer|nav|aside)[^>]*>.*?</\1>", " ", clean_html, flags=re.I | re.S)
        body_txt = re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", body_no_chrome))).strip()
        word_count = len(body_txt.split())
    except Exception:
        pass

    headline = h1_txt if len(h1_txt) >= 8 else (title_txt if len(title_txt) >= 8 else slug.replace("-", " ").title())
    kws = extract_blog_keywords(slug, title_txt, h1_txt, meta_txt, h2_list)
    content_fmt = _classify_blog_content_format(headline, slug, h2_list)
    has_faq = ("FAQPage" in schemas) or any("?" in h for h in h2_list)
    return {
        "headline": headline,
        "keywords": kws,
        "meta_summary": trunc_text(meta_txt, 200) if meta_txt else "—",
        "h2_list": h2_list,
        "h2_preview": " | ".join(h2_list[:5]) if h2_list else "—",
        "h2_count": len(h2_list),
        "word_count": word_count,
        "schemas": ", ".join(schemas[:5]) if schemas else "None",
        "has_faq": has_faq,
        "content_format": content_fmt,
        "html_pub_date": html_pub_date,
    }


# ==============================================================================
# DEEP COMPETITOR BLOG SCRAPER & CONTENT TEARDOWN ENGINE ($0 ON-DEMAND)
# ==============================================================================
def _validate_public_scrape_url(url: str) -> tuple[bool, str]:
    clean = str(url or "").strip()
    if not clean:
        return False, "Enter a competitor blog URL to scrape."
    if not re.match(r"^https?://", clean, re.I):
        clean = "https://" + clean
    parsed = urlparse(clean)
    host = (parsed.hostname or "").lower().strip()
    if parsed.scheme not in ("http", "https") or not host or "." not in host:
        return False, "Enter a valid public https:// URL (e.g., https://emapta.com/blog/...)."
    blocked_prefixes = ("localhost", "127.", "10.", "192.168.", "169.254.", "0.0.0.0")
    if host == "localhost" or host.endswith(".local") or host.endswith(".internal") or any(host.startswith(bp) for bp in blocked_prefixes):
        return False, "Private or internal network URLs are not allowed."
    if re.match(r"^172\.(1[6-9]|2[0-9]|3[0-1])\.", host):
        return False, "Private network URLs are not allowed."
    return True, clean


def _strip_html_tags(frag: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", str(frag or "")))).strip()


def _extract_article_html_scope(raw_html: str) -> tuple[str, str]:
    """Isolates main article body HTML (<article> / <main> / content container) to avoid nav/footer link pollution."""
    no_scripts = re.sub(r"<(script|style|noscript|svg|template)[^>]*>.*?</\1>", " ", raw_html, flags=re.I | re.S)
    no_scripts = re.sub(r"<!--.*?-->", " ", no_scripts, flags=re.S)

    # Prefer largest <article> block if substantive, else <main>, else body minus header/footer/nav/aside
    art_blocks = re.findall(r"<article\b[^>]*>(.*?)</article>", no_scripts, flags=re.I | re.S)
    best_art = max(art_blocks, key=lambda b: len(_strip_html_tags(b)), default="")
    if len(_strip_html_tags(best_art)) >= 450:
        scoped = re.sub(r"<(nav|aside|footer)[^>]*>.*?</\1>", " ", best_art, flags=re.I | re.S)
        return scoped, no_scripts

    main_blocks = re.findall(r"<main\b[^>]*>(.*?)</main>", no_scripts, flags=re.I | re.S)
    best_main = max(main_blocks, key=lambda b: len(_strip_html_tags(b)), default="")
    if len(_strip_html_tags(best_main)) >= 450:
        scoped = re.sub(r"<(header|footer|nav|aside)[^>]*>.*?</\1>", " ", best_main, flags=re.I | re.S)
        return scoped, no_scripts

    m_body = re.search(r"<body\b[^>]*>(.*?)</body>", no_scripts, flags=re.I | re.S)
    body_frag = m_body.group(1) if m_body else no_scripts
    scoped = re.sub(r"<(header|footer|nav|aside)[^>]*>.*?</\1>", " ", body_frag, flags=re.I | re.S)
    return scoped, no_scripts


def _classify_competitor_link_role(path: str, anchor: str) -> str:
    p = str(path or "").lower()
    a = str(anchor or "").lower()
    if re.search(r"/(contact|pricing|price|quote|demo|consult|book|get-started|request|schedule|talk-to)", p) or re.search(r"\b(book a|get a quote|pricing|schedule a|contact us|talk to|free consultation|request demo|get started)\b", a):
        return "Pricing / Contact / CTA"
    if re.search(r"/(calculator|tool|tools|benchmark|estimator|roi|quiz|assessment)", p):
        return "Tool / Calculator"
    if re.search(r"/(case-stud|testimonial|client|customer-stor|portfolio|white-?paper|ebook|e-book|report|playbook|webinar)", p):
        return "Case Study / Resource"
    if re.search(r"/(blog|blogs|insights|articles|article|news|guides|learn|knowledge|glossary|posts|resources)/", p):
        return "Related Blog / Guide"
    if re.search(r"/(locations?|philippines|colombia|mexico|india|latam|latin-america|cebu|manila|bogota|medellin)", p):
        return "Location Page"
    if re.search(r"/(industries|industry|sectors?|healthcare|medical|finance|accounting|insurance|real-estate|legal|fintech|ecommerce|engineering|construction)", p):
        return "Industry / Vertical Page"
    if re.search(r"/(services?|solutions?|teams?|roles?|capabilities|staffing|outsourc|offshor|nearshor|hire-|dedicated|bpo|virtual-assistant|co-management|eor)", p):
        return "Commercial Service / Team Page"
    if p in ("", "/"):
        return "Homepage"
    return "Other Internal Page"


def _count_approx_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def _analyze_blog_tone_and_voice(body_text: str, headings: list[str], cta_texts: list[str]) -> dict:
    """Deterministically profiles editorial tone, POV, readability, and proof/sales density from real article prose."""
    words = re.findall(r"[A-Za-z][A-Za-z'\-]*", body_text)
    wc = len(words)
    sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", body_text) if len(s.strip().split()) >= 3]
    sc = max(len(sents), 1)
    avg_wps = round(wc / sc, 1) if wc > 0 else 0.0

    if wc >= 40:
        sample_w = words[:1200]
        sylls = sum(_count_approx_syllables(w) for w in sample_w)
        flesch = round(206.835 - 1.015 * (wc / sc) - 84.6 * (sylls / max(len(sample_w), 1)), 1)
        flesch = max(0.0, min(100.0, flesch))
    else:
        flesch = 0.0

    if flesch >= 65:
        read_lbl = f"Accessible & Scannable (Flesch {flesch:.0f})"
    elif flesch >= 50:
        read_lbl = f"Standard B2B Professional (Flesch {flesch:.0f})"
    elif flesch >= 35:
        read_lbl = f"Executive / Technical B2B (Flesch {flesch:.0f})"
    elif flesch > 0:
        read_lbl = f"Dense / Academic (Flesch {flesch:.0f})"
    else:
        read_lbl = "Insufficient Text"

    low = body_text.lower()
    you_cnt = len(re.findall(r"\b(?:you|your|yours|yourself)\b", low))
    we_cnt = len(re.findall(r"\b(?:we|our|ours|us)\b", low))
    per_1k = max(wc / 1000.0, 0.25)

    if (you_cnt / per_1k) >= 14:
        pov_lbl = "Direct Buyer-Facing (2nd-Person 'You/Your')"
    elif (we_cnt / per_1k) >= 10:
        pov_lbl = "Brand-Centric (1st-Person 'We/Our')"
    else:
        pov_lbl = "Editorial / Objective (3rd-Person Neutral)"

    stat_hits = len(re.findall(r"(?:\b\d+(?:\.\d+)?%|\$[\d,]+(?:\.\d+)?(?:[kKmMbB])?|\b\d+(?:\.\d+)?x\b|\b(?:study|survey|report|benchmark|according to|data shows|research shows|gartner|deloitte|mckinsey|forbes|bls)\b)", body_text, re.I))
    instr_hits = len(re.findall(r"\b(?:how to|step\s*\d+|steps to|checklist|best practices?|framework|playbook|follow these|make sure|ensure that|implement|audit|evaluate)\b", low))
    sales_hits = len(re.findall(r"\b(?:book a|schedule a|get started|contact us|free consultation|request a quote|talk to our|partner with us|our experts|why choose|trusted by|seamless|world-class)\b", low)) + len(cta_texts)
    exec_hits = len(re.findall(r"\b(?:roi|scalability|compliance|governance|margin|operating cost|overhead|sla|kpi|kpis|enterprise|roadmap|retention|mitigate|risk management|strategic)\b", low))
    q_headings = sum(1 for h in headings if "?" in h or re.match(r"^(?:how|what|why|when|which|can|does|is|are|should)\b", h.strip(), re.I))

    tone_scores = {
        "Data-Driven & Analytical": (stat_hits / per_1k) * 2.2 + (exec_hits / per_1k) * 0.6,
        "Instructional & Actionable (How-To)": (instr_hits / per_1k) * 2.4 + (q_headings * 1.4),
        "Executive & Advisory": (exec_hits / per_1k) * 2.0 + (1.5 if 35 <= flesch <= 58 else 0.0),
        "Sales / Conversion-Focused": (sales_hits / per_1k) * 2.5 + (we_cnt / per_1k) * 0.35,
        "Conversational & Accessible": (you_cnt / per_1k) * 0.6 + (3.5 if flesch >= 60 else 0.0),
    }
    ranked_tones = sorted(tone_scores.items(), key=lambda kv: kv[1], reverse=True)
    primary_tone = ranked_tones[0][0] if ranked_tones[0][1] > 0.8 else "Informational B2B Editorial"
    secondary_tone = ranked_tones[1][0] if len(ranked_tones) > 1 and ranked_tones[1][1] > 0.8 else "Neutral Educational"

    diagnosis = (
        f"{primary_tone} with a {secondary_tone.lower()} angle. Uses {pov_lbl.lower()} "
        f"(avg {avg_wps:.1f} words/sentence; {stat_hits} data/proof signals, {instr_hits} instructional cues, {sales_hits} conversion/sales cues)."
    )
    return {
        "primary_tone": primary_tone,
        "secondary_tone": secondary_tone,
        "pov": pov_lbl,
        "readability_label": read_lbl,
        "flesch_score": flesch,
        "avg_words_per_sentence": avg_wps,
        "stat_signals": stat_hits,
        "instructional_signals": instr_hits,
        "sales_signals": sales_hits,
        "executive_signals": exec_hits,
        "you_count": you_cnt,
        "we_count": we_cnt,
        "diagnosis": diagnosis,
    }


@st.cache_data(ttl=86400, show_spinner=False)
def deep_scrape_competitor_blog(url: str) -> dict:
    """
    Deeply scrapes a specific competitor blog post ($0, cached 24h) and extracts:
    - Tone, POV, readability, word count, reading time & author/publish metadata
    - Content overview (opening paragraphs + key statistics quoted)
    - Full H2/H3 section outline with section previews
    - Extra UX/AEO/Conversion modules detected (TOC, Key Takeaways, FAQ, Tables, Lists, CTAs, Forms, Images/Alt %, Videos, Schemas)
    - Every internal page linked (classified by Commercial vs Editorial role + anchor text) & external citations.
    """
    ok, clean_url = _validate_public_scrape_url(url)
    if not ok:
        return {"error": clean_url}

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip",
    }
    try:
        req = urllib.request.Request(clean_url, headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw_bytes = resp.read(450000)
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip" or raw_bytes[:2] == b"\x1f\x8b":
                raw_bytes = gzip.decompress(raw_bytes)
            raw_html = raw_bytes.decode("utf-8", errors="ignore")
            final_url = resp.geturl() or clean_url
    except Exception as exc:
        return {"error": f"Could not fetch live competitor blog HTML ({exc}). The site may block automated requests or require JS rendering."}

    parsed_final = urlparse(final_url)
    base_domain = (parsed_final.hostname or "").lower().replace("www.", "")

    # 1. Schemas, dates & author extraction
    schemas, pub_date = _extract_schemas_from_html(raw_html)
    author_name = ""
    for m_sc in re.findall(r"""<script[^>]+type=["']application/ld\+json["'][^>]*>(.*?)</script>""", raw_html, re.I | re.S):
        try:
            obj = json.loads(m_sc.strip())
            stack = [obj]
            while stack and not author_name:
                cur = stack.pop()
                if isinstance(cur, dict):
                    if "author" in cur:
                        au = cur["author"]
                        if isinstance(au, dict) and au.get("name"):
                            author_name = str(au["name"]).strip()
                        elif isinstance(au, list) and au and isinstance(au[0], dict) and au[0].get("name"):
                            author_name = str(au[0]["name"]).strip()
                        elif isinstance(au, str) and len(au.strip()) >= 2:
                            author_name = au.strip()
                    for v in cur.values():
                        if isinstance(v, (dict, list)):
                            stack.append(v)
                elif isinstance(cur, list):
                    stack.extend(cur)
        except Exception:
            continue
    if not author_name:
        m_au = (
            re.search(r"""<meta[^>]+name=["']author["'][^>]+content=["'](.*?)["']""", raw_html, re.I)
            or re.search(r"""<meta[^>]+content=["'](.*?)["'][^>]+name=["']author["']""", raw_html, re.I)
            or re.search(r"""rel=["']author["'][^>]*>(.*?)</a>""", raw_html, re.I | re.S)
        )
        if m_au:
            author_name = _strip_html_tags(m_au.group(1))[:60]

    # 2. Title, Meta Desc, Canonical, H1
    m_t = re.search(r"<title[^>]*>(.*?)</title>", raw_html, re.I | re.S)
    title_txt = _strip_html_tags(m_t.group(1)) if m_t else ""
    m_desc = (
        re.search(r"""<meta[^>]+name=["']description["'][^>]+content=["'](.*?)["']""", raw_html, re.I | re.S)
        or re.search(r"""<meta[^>]+content=["'](.*?)["'][^>]+name=["']description["']""", raw_html, re.I | re.S)
        or re.search(r"""<meta[^>]+property=["']og:description["'][^>]+content=["'](.*?)["']""", raw_html, re.I | re.S)
    )
    meta_desc = _strip_html_tags(m_desc.group(1)) if m_desc else ""
    m_canon = re.search(r"""<link[^>]+rel=["']canonical["'][^>]+href=["'](.*?)["']""", raw_html, re.I)
    canonical_url = m_canon.group(1).strip() if m_canon else final_url

    article_html, full_no_script = _extract_article_html_scope(raw_html)
    m_h1 = re.search(r"<h1[^>]*>(.*?)</h1>", full_no_script, re.I | re.S)
    h1_txt = _strip_html_tags(m_h1.group(1)) if m_h1 else (title_txt.split("|")[0].strip() if title_txt else final_url)

    # 3. Paragraphs, Content Overview, Word Count & Reading Time
    raw_paras = [_strip_html_tags(p) for p in re.findall(r"<p\b[^>]*>(.*?)</p>", article_html, flags=re.I | re.S)]
    substantive_paras = [
        p for p in raw_paras
        if len(p.split()) >= 12 and not re.search(r"(?:cookie|privacy policy|all rights reserved|subscribe to our newsletter)", p, re.I)
    ]
    body_text = _strip_html_tags(article_html)
    word_count = len(body_text.split())
    read_time_min = max(1, int(round(word_count / 220.0))) if word_count > 0 else 0
    avg_words_para = round(float(np.mean([len(p.split()) for p in substantive_paras])), 1) if substantive_paras else 0.0
    opening_overview = "\n\n".join(substantive_paras[:3]) if substantive_paras else trunc_text(body_text, 650)

    # Extract concrete numeric statistics/facts quoted in the article
    stat_sentences = []
    seen_stat = set()
    for p_txt in substantive_paras:
        for sent in re.split(r"(?<=[.!?])\s+", p_txt):
            sc_clean = sent.strip()
            if 35 <= len(sc_clean) <= 240 and re.search(r"(?:\d+(?:\.\d+)?%|\$[\d,]+(?:\.\d+)?(?:[kKmMbB])?|\b\d+x\b)", sc_clean):
                key_s = sc_clean.lower()[:60]
                if key_s not in seen_stat:
                    seen_stat.add(key_s)
                    stat_sentences.append(sc_clean)
            if len(stat_sentences) >= 8:
                break
        if len(stat_sentences) >= 8:
            break

    # 4. Full H2 / H3 Section Outline with Section Snippets
    heading_matches = list(re.finditer(r"<(h2|h3)\b[^>]*>(.*?)</\1>", article_html, flags=re.I | re.S))
    outline_rows = []
    h2_list, h3_list = [], []
    for idx_h, hm in enumerate(heading_matches[:45]):
        lvl = hm.group(1).upper()
        htxt = _strip_html_tags(hm.group(2))
        if len(htxt) < 3 or len(htxt) > 150:
            continue
        if lvl == "H2":
            h2_list.append(htxt)
        else:
            h3_list.append(htxt)
        seg_start = hm.end()
        seg_end = heading_matches[idx_h + 1].start() if idx_h + 1 < len(heading_matches) else min(len(article_html), seg_start + 1800)
        seg_html = article_html[seg_start:seg_end]
        seg_paras = [_strip_html_tags(sp) for sp in re.findall(r"<p\b[^>]*>(.*?)</p>", seg_html, flags=re.I | re.S)]
        preview_txt = next((sp for sp in seg_paras if len(sp.split()) >= 7), "")
        if not preview_txt:
            preview_txt = trunc_text(_strip_html_tags(seg_html), 160)
        else:
            preview_txt = trunc_text(preview_txt, 170)
        outline_rows.append({
            "Level": lvl,
            "Section Heading": htxt,
            "Section Preview": preview_txt or "—",
        })
    outline_df = pd.DataFrame(outline_rows)

    # 5. Extra Modules, UX Blocks & Conversion Components Detection
    has_toc = bool(
        re.search(r"""(?:table[- _]of[- _]contents|id=["'][^"']*toc[^"']*["']|class=["'][^"']*\btoc\b[^"']*["'])""", article_html, re.I)
        or len(re.findall(r"""href=["']#[a-z0-9_-]{3,}["']""", article_html, re.I)) >= 3
    )
    has_takeaways = bool(
        re.search(r"\b(?:key takeaways?|tl;?dr|at a glance|executive summary|quick summary|in summary|highlights)\b", body_text[:3500], re.I)
        or any(re.search(r"\b(?:key takeaways?|tl;?dr|summary|at a glance)\b", h, re.I) for h in h2_list + h3_list)
    )
    details_cnt = len(re.findall(r"<details\b", article_html, re.I))
    has_faq_mod = bool(
        ("FAQPage" in schemas)
        or details_cnt >= 2
        or any(re.search(r"\b(?:faq|frequently asked questions?)\b", h, re.I) for h in h2_list + h3_list)
    )

    tables_html = re.findall(r"<table\b[^>]*>(.*?)</table>", article_html, flags=re.I | re.S)
    table_headers = []
    for tbl in tables_html[:3]:
        ths = [_strip_html_tags(th) for th in re.findall(r"<th\b[^>]*>(.*?)</th>", tbl, flags=re.I | re.S)]
        ths = [t for t in ths if t]
        if ths:
            table_headers.append(" | ".join(ths[:5]))

    ul_cnt = len(re.findall(r"<ul\b", article_html, re.I))
    ol_cnt = len(re.findall(r"<ol\b", article_html, re.I))
    li_cnt = len(re.findall(r"<li\b", article_html, re.I))
    bq_cnt = len(re.findall(r"<blockquote\b", article_html, re.I))

    forms_cnt = len(re.findall(r"<form\b", article_html, re.I))
    embed_form_tools = sorted({
        m.group(0).lower()
        for m in re.finditer(r"(?:hsforms|hubspot|calendly|typeform|marketo|pardot|jotform|tally\.so)", full_no_script, re.I)
    })

    img_tags = re.findall(r"<img\b[^>]*>", article_html, re.I)
    img_cnt = len(img_tags)
    img_with_alt = sum(
        1 for tag in img_tags
        if (m_alt := re.search(r"""alt=["']([^"']+)["']""", tag, re.I)) and len(m_alt.group(1).strip()) >= 3
    )
    alt_pct = int(round((img_with_alt / img_cnt) * 100)) if img_cnt > 0 else 0

    video_embeds = re.findall(r"(?:youtube\.com/embed|youtu\.be|player\.vimeo\.com|wistia|loom\.com/embed|<video\b)", article_html, re.I)
    has_author_box = bool(
        author_name
        or re.search(r"""class=["'][^"']*(?:author-bio|author-box|byline|written-by)[^"']*["']""", full_no_script, re.I)
    )
    has_related_posts = bool(
        re.search(r"(?:related (?:posts|articles|reading|resources)|you may also like|further reading|recommended articles)", full_no_script, re.I)
    )

    # Extract Inline CTA Buttons / Links & All Article Body Links
    cta_re = re.compile(
        r"\b(book a|schedule a|get started|get a quote|request a quote|contact us|talk to|speak with|free consultation|download|learn more|calculate|try our|build your team|hire now|request pricing)\b",
        re.I,
    )
    cta_texts = []
    seen_cta = set()
    for btn_m in re.findall(r"<button\b[^>]*>(.*?)</button>", article_html, flags=re.I | re.S):
        bt = _strip_html_tags(btn_m)
        if 3 <= len(bt) <= 65 and cta_re.search(bt) and bt.lower() not in seen_cta:
            seen_cta.add(bt.lower())
            cta_texts.append(bt)

    internal_agg: dict[str, dict] = {}
    external_agg: dict[str, dict] = {}
    social_skip_domains = {"facebook.com", "twitter.com", "x.com", "linkedin.com", "instagram.com", "pinterest.com", "whatsapp.com", "t.me", "reddit.com"}

    for a_m in re.finditer(r"<a\b([^>]*)>(.*?)</a>", article_html, flags=re.I | re.S):
        attrs, inner = a_m.group(1), a_m.group(2)
        m_href = re.search(r"""href=["']([^"']+)["']""", attrs, re.I)
        if not m_href:
            continue
        raw_href = html.unescape(m_href.group(1)).strip()
        if not raw_href or raw_href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        abs_url = urllib.parse.urljoin(final_url, raw_href).split("#")[0].strip()
        p_u = urlparse(abs_url)
        if p_u.scheme not in ("http", "https") or not p_u.hostname:
            continue
        link_host = p_u.hostname.lower().replace("www.", "")
        anchor = _strip_html_tags(inner)
        if not anchor:
            m_img_alt = re.search(r"""alt=["']([^"']+)["']""", inner, re.I)
            anchor = f"[Image: {m_img_alt.group(1).strip()}]" if m_img_alt else "[Button / Graphic Link]"
        anchor = trunc_text(anchor, 95)

        if 3 <= len(anchor) <= 65 and cta_re.search(anchor) and anchor.lower() not in seen_cta:
            seen_cta.add(anchor.lower())
            cta_texts.append(anchor)

        m_rel = re.search(r"""rel=["']([^"']+)["']""", attrs, re.I)
        rel_str = m_rel.group(1).lower() if m_rel else ""
        rel_lbl = "nofollow" if "nofollow" in rel_str else ("sponsored" if "sponsored" in rel_str else "follow")

        # Skip social share links
        if any(link_host == sd or link_host.endswith("." + sd) for sd in social_skip_domains) and re.search(r"/(share|sharer|intent/tweet)", p_u.path.lower()):
            continue

        norm_dest = f"{p_u.scheme}://{p_u.netloc}{p_u.path}".rstrip("/") or abs_url
        if link_host == base_domain or link_host.endswith("." + base_domain):
            # Ignore self-links to the exact same post
            if norm_dest.rstrip("/").lower() == final_url.split("?")[0].split("#")[0].rstrip("/").lower():
                continue
            l_path = p_u.path or "/"
            role_lbl = _classify_competitor_link_role(l_path, anchor)
            if norm_dest not in internal_agg:
                internal_agg[norm_dest] = {
                    "Destination URL": norm_dest,
                    "Path": l_path,
                    "Inferred Page Role": role_lbl,
                    "Anchor Text": anchor,
                    "Rel": rel_lbl,
                    "Link Count": 1,
                }
            else:
                internal_agg[norm_dest]["Link Count"] += 1
                if anchor not in internal_agg[norm_dest]["Anchor Text"] and len(internal_agg[norm_dest]["Anchor Text"]) < 140:
                    internal_agg[norm_dest]["Anchor Text"] += f" | {anchor}"
        else:
            if norm_dest not in external_agg:
                external_agg[norm_dest] = {
                    "External Domain": link_host,
                    "Destination URL": norm_dest,
                    "Anchor Text": anchor,
                    "Rel": rel_lbl,
                    "Link Count": 1,
                }
            else:
                external_agg[norm_dest]["Link Count"] += 1

    internal_links_df = (
        pd.DataFrame(list(internal_agg.values())).sort_values(["Link Count", "Inferred Page Role"], ascending=[False, True]).reset_index(drop=True)
        if internal_agg else pd.DataFrame(columns=["Destination URL", "Path", "Inferred Page Role", "Anchor Text", "Rel", "Link Count"])
    )
    external_links_df = (
        pd.DataFrame(list(external_agg.values())).sort_values(["Link Count", "External Domain"], ascending=[False, True]).reset_index(drop=True)
        if external_agg else pd.DataFrame(columns=["External Domain", "Destination URL", "Anchor Text", "Rel", "Link Count"])
    )

    commercial_roles_set = {"Commercial Service / Team Page", "Industry / Vertical Page", "Pricing / Contact / CTA", "Location Page", "Tool / Calculator"}
    int_comm_cnt = int(internal_links_df["Inferred Page Role"].isin(commercial_roles_set).sum()) if not internal_links_df.empty else 0
    int_blog_cnt = int((internal_links_df["Inferred Page Role"] == "Related Blog / Guide").sum()) if not internal_links_df.empty else 0

    # Assemble Extra Modules & Components Matrix
    modules_rows = [
        {"Module / Element": "Table of Contents (TOC)", "Detected": "Yes" if has_toc else "No", "Evidence / Details": "Anchor jump links / TOC container found" if has_toc else "Not detected"},
        {"Module / Element": "Key Takeaways / TL;DR Box", "Detected": "Yes" if has_takeaways else "No", "Evidence / Details": "Summary / Key Takeaways block detected" if has_takeaways else "Not detected — AEO gap"},
        {"Module / Element": "FAQ / Accordion Section", "Detected": "Yes" if has_faq_mod else "No", "Evidence / Details": f"FAQPage schema={('FAQPage' in schemas)}, <details> blocks={details_cnt}" if has_faq_mod else "No FAQ module or FAQPage schema"},
        {"Module / Element": "Data / Comparison Tables", "Detected": "Yes" if tables_html else "No", "Evidence / Details": f"{len(tables_html)} table(s)" + (f" — Headers: {table_headers[0]}" if table_headers else "") if tables_html else "No HTML tables"},
        {"Module / Element": "Bulleted / Numbered Lists", "Detected": "Yes" if (ul_cnt + ol_cnt) > 0 else "No", "Evidence / Details": f"{ul_cnt} bulleted + {ol_cnt} numbered lists ({li_cnt} items)"},
        {"Module / Element": "Blockquotes / Callouts", "Detected": "Yes" if bq_cnt > 0 else "No", "Evidence / Details": f"{bq_cnt} blockquote callout(s)" if bq_cnt > 0 else "None"},
        {"Module / Element": "Inline CTAs / Conversion Buttons", "Detected": "Yes" if cta_texts else "No", "Evidence / Details": f"{len(cta_texts)} CTA(s): {', '.join(cta_texts[:4])}" if cta_texts else "No explicit inline CTA buttons"},
        {"Module / Element": "Embedded Forms / Calculators", "Detected": "Yes" if (forms_cnt > 0 or embed_form_tools) else "No", "Evidence / Details": f"{forms_cnt} HTML form(s)" + (f" • Tools: {', '.join(embed_form_tools)}" if embed_form_tools else "") if (forms_cnt > 0 or embed_form_tools) else "None detected"},
        {"Module / Element": "Images & Alt-Text (AEO)", "Detected": "Yes" if img_cnt > 0 else "No", "Evidence / Details": f"{img_cnt} image(s) in article ({alt_pct}% with descriptive alt text)" if img_cnt > 0 else "No inline images"},
        {"Module / Element": "Embedded Video", "Detected": "Yes" if video_embeds else "No", "Evidence / Details": f"{len(video_embeds)} video embed(s)" if video_embeds else "None"},
        {"Module / Element": "Author Bio / E-E-A-T Byline", "Detected": "Yes" if has_author_box else "No", "Evidence / Details": f"Author: {author_name}" if author_name else ("Author section detected" if has_author_box else "Anonymous / No author byline")},
        {"Module / Element": "Related Posts / Content Silo", "Detected": "Yes" if has_related_posts else "No", "Evidence / Details": "Related articles section detected" if has_related_posts else "Not detected"},
        {"Module / Element": "JSON-LD Structured Data", "Detected": "Yes" if schemas else "No", "Evidence / Details": ", ".join(schemas[:8]) if schemas else "None"},
    ]
    modules_df = pd.DataFrame(modules_rows)
    detected_mod_cnt = int((modules_df["Detected"] == "Yes").sum())

    # 6. Tone & Editorial Voice Analysis
    tone_info = _analyze_blog_tone_and_voice(body_text, h2_list + h3_list, cta_texts)

    return {
        "url": final_url,
        "domain": base_domain,
        "title": title_txt,
        "h1": h1_txt,
        "meta_desc": meta_desc,
        "canonical": canonical_url,
        "pub_date": pub_date or "—",
        "author": author_name or "Not Listed",
        "word_count": word_count,
        "read_time_min": read_time_min,
        "paragraph_count": len(substantive_paras),
        "avg_words_per_para": avg_words_para,
        "opening_overview": opening_overview,
        "stat_sentences": stat_sentences,
        "h2_list": h2_list,
        "h3_list": h3_list,
        "outline_df": outline_df,
        "modules_df": modules_df,
        "detected_modules_count": detected_mod_cnt,
        "total_modules_checked": len(modules_df),
        "cta_texts": cta_texts,
        "schemas": schemas,
        "tone": tone_info,
        "internal_links_df": internal_links_df,
        "external_links_df": external_links_df,
        "internal_links_count": len(internal_links_df),
        "internal_commercial_count": int_comm_cnt,
        "internal_blog_count": int_blog_cnt,
        "external_links_count": len(external_links_df),
        "body_excerpt": body_text[:3500],
    }


@st.cache_data(ttl=86400, show_spinner=False)
def scan_competitor_new_blogs_auto(lookback_days: int = 45) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Deeply audits all 12 BPO competitors' robots.txt + XML sitemaps:
    Returns:
      1) blogs_df: newly published/updated B2B blog posts with H2 outlines, word counts, schemas, meta summaries & keywords
      2) sitemap_df: complete per-competitor sitemap intelligence matrix (total URLs, blog archive size, velocity, child sitemaps, lastmod, AI bot policy)
      3) commercial_df: newly published/updated non-blog commercial/service/solution pages found in rival sitemaps
      4) notes: concise status summary per competitor
    """
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    today_utc = datetime.now(timezone.utc).date()
    cutoff_date = today_utc - timedelta(days=lookback_days)

    def scan_one(comp_tuple):
        cname, domain, _ = comp_tuple
        found_blogs, found_comm = [], []
        parsed_any, saw_any_lastmod = False, False
        root_sm_used = ""
        is_index_sm = False
        child_sitemaps_all: list[str] = []
        blog_child_names: list[str] = []
        total_urls_seen = 0
        total_blog_urls_seen = 0
        blog_folder_counts: dict[str, int] = {}
        latest_blog_date = ""
        undated_blog_samples: list[tuple[str, str]] = []
        ai_bot_policy = "Not Checked"

        candidate_sitemaps = [
            f"https://{domain}/sitemap_index.xml",
            f"https://{domain}/sitemap.xml",
            f"https://www.{domain}/sitemap_index.xml",
            f"https://www.{domain}/sitemap.xml",
            f"https://{domain}/wp-sitemap.xml",
        ]
        for rob_u in (f"https://{domain}/robots.txt", f"https://www.{domain}/robots.txt"):
            try:
                with urllib.request.urlopen(urllib.request.Request(rob_u, headers=headers), timeout=5) as r_rob:
                    rob_txt = r_rob.read(25000).decode("utf-8", errors="ignore")
                ai_bot_policy = _parse_robots_ai_bot_policy(rob_txt)
                for ln in rob_txt.splitlines():
                    if ln.strip().lower().startswith("sitemap:"):
                        sm_loc = ln.split(":", 1)[1].strip()
                        if sm_loc.startswith("http") and sm_loc not in candidate_sitemaps:
                            candidate_sitemaps.insert(0, sm_loc)
                break
            except Exception:
                continue

        for sm_url in candidate_sitemaps:
            try:
                root = _fetch_xml_root(sm_url, headers, timeout=7)
                parsed_any = True
                root_sm_used = sm_url
                child_locs = [el.text.strip() for el in root.iter() if el.tag.endswith("loc") and el.text and _is_child_sitemap_loc(el.text.strip())]
                sub_pairs: list[tuple[str, ET.Element]] = []
                if child_locs:
                    is_index_sm = True
                    child_sitemaps_all = list(dict.fromkeys(child_locs))
                    blog_children = [u for u in child_sitemaps_all if any(k in u.lower() for k in ["post", "blog", "article", "insight", "news", "resource", "learn"])]
                    other_children = [u for u in child_sitemaps_all if u not in blog_children]
                    blog_child_names = [urlparse(u).path.rsplit("/", 1)[-1] or u for u in blog_children[:5]]
                    to_fetch = blog_children[:6] + other_children[:3]
                    for sub_u in to_fetch:
                        try:
                            sub_pairs.append((sub_u, _fetch_xml_root(sub_u, headers, timeout=7)))
                        except Exception:
                            continue
                else:
                    sub_pairs = [(sm_url, root)]

                seen_locs_comp = set()
                for src_sm_u, sroot in sub_pairs:
                    src_sm_short = urlparse(src_sm_u).path.rsplit("/", 1)[-1] or "sitemap.xml"
                    for url_node in sroot.iter():
                        if not url_node.tag.endswith("url"):
                            continue
                        loc_txt, mod_txt = None, None
                        for ch in url_node:
                            if ch.tag.endswith("loc") and ch.text:
                                loc_txt = ch.text.strip()
                            elif ch.tag.endswith("lastmod") and ch.text:
                                mod_txt = ch.text.strip()[:10].replace("/", "-")
                                saw_any_lastmod = True
                        if not loc_txt or loc_txt in seen_locs_comp:
                            continue
                        seen_locs_comp.add(loc_txt)
                        total_urls_seen += 1

                        if is_competitor_blog_url(loc_txt, src_sm_short):
                            total_blog_urls_seen += 1
                            p_parts = [p for p in urlparse(loc_txt).path.split("/") if p]
                            folder_lbl = f"/{p_parts[0]}/" if p_parts else "/"
                            blog_folder_counts[folder_lbl] = blog_folder_counts.get(folder_lbl, 0) + 1
                            if mod_txt:
                                try:
                                    dt_obj = datetime.strptime(mod_txt, "%Y-%m-%d").date()
                                    if not latest_blog_date or mod_txt > latest_blog_date:
                                        latest_blog_date = mod_txt
                                    if dt_obj >= cutoff_date:
                                        found_blogs.append({
                                            "Competitor": cname,
                                            "Published": mod_txt,
                                            "Date Source": "Sitemap lastmod",
                                            "Days Ago": max(0, (today_utc - dt_obj).days),
                                            "Blog Folder": folder_lbl,
                                            "Source Sitemap": src_sm_short,
                                            "slug": p_parts[-1],
                                            "Blog URL": loc_txt,
                                        })
                                except ValueError:
                                    pass
                            else:
                                undated_blog_samples.append((loc_txt, src_sm_short))
                        elif mod_txt and _is_competitor_commercial_page_url(loc_txt, src_sm_short):
                            try:
                                dt_c = datetime.strptime(mod_txt, "%Y-%m-%d").date()
                                if dt_c >= cutoff_date:
                                    c_parts = [p for p in urlparse(loc_txt).path.split("/") if p]
                                    c_folder = f"/{c_parts[0]}/" if c_parts else "/"
                                    c_slug = c_parts[-1].replace("-", " ").replace("_", " ").title() if c_parts else "Homepage"
                                    found_comm.append({
                                        "Competitor": cname,
                                        "Updated": mod_txt,
                                        "Page Folder": c_folder,
                                        "Page Topic / Slug": c_slug,
                                        "Vertical": classify_sector(f"{c_slug} {loc_txt}"),
                                        "Source Sitemap": src_sm_short,
                                        "Page URL": loc_txt,
                                    })
                            except ValueError:
                                pass
                break
            except Exception:
                continue

        # Fallback for sitemaps without <lastmod>: sample up to 5 latest blog entries to inspect HTML dates
        sampled_no_lastmod = False
        if parsed_any and not saw_any_lastmod and undated_blog_samples:
            sampled_no_lastmod = True
            for loc_txt, src_sm_short in undated_blog_samples[-5:]:
                p_parts = [p for p in urlparse(loc_txt).path.split("/") if p]
                folder_lbl = f"/{p_parts[0]}/" if p_parts else "/"
                found_blogs.append({
                    "Competitor": cname,
                    "Published": "No lastmod",
                    "Date Source": "HTML Sample",
                    "Days Ago": -1,
                    "Blog Folder": folder_lbl,
                    "Source Sitemap": src_sm_short,
                    "slug": p_parts[-1] if p_parts else "",
                    "Blog URL": loc_txt,
                })

        dated_new_cnt = sum(1 for b in found_blogs if b["Date Source"] == "Sitemap lastmod")
        true_comm_cnt = len(found_comm)
        vel_mo = round((dated_new_cnt * 30.0) / max(lookback_days, 1), 1)
        if found_blogs:
            found_blogs = sorted(found_blogs, key=lambda x: x["Published"] if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(x["Published"])) else "0000-00-00", reverse=True)[:12]
        if found_comm:
            found_comm = sorted(found_comm, key=lambda x: x["Updated"], reverse=True)[:15]

        top_folder = max(blog_folder_counts.items(), key=lambda kv: kv[1])[0] if blog_folder_counts else "—"

        if not parsed_any:
            sm_status = "Blocked / Unreachable"
            note = f"{cname}: blocked"
        elif not saw_any_lastmod:
            sm_status = "No lastmod (HTML Sampled)" if sampled_no_lastmod else "No lastmod Dates"
            note = f"{cname}: no lastmod ({total_blog_urls_seen} blogs in archive)"
        else:
            sm_status = "Active Sitemap Index" if is_index_sm else "Active XML Sitemap"
            note = f"{cname}: {dated_new_cnt} new ({total_blog_urls_seen} archive)"

        sm_row = {
            "Competitor": cname,
            "Domain": domain,
            "Sitemap Status": sm_status,
            "Total Sitemap URLs": total_urls_seen,
            "Total Blog Archive": total_blog_urls_seen,
            f"New Blogs ({lookback_days}d)": dated_new_cnt,
            "Velocity (Posts/Mo)": vel_mo,
            f"New Commercial Pages ({lookback_days}d)": true_comm_cnt,
            "Latest Blog Date": latest_blog_date or "—",
            "Has lastmod?": "Yes" if saw_any_lastmod else ("No" if parsed_any else "—"),
            "Child Sitemaps": len(child_sitemaps_all),
            "Blog Child Sitemaps": ", ".join(blog_child_names) if blog_child_names else ("Single Sitemap" if parsed_any and not is_index_sm else "—"),
            "Top Blog Folder": top_folder,
            "AI Bots (robots.txt)": ai_bot_policy,
            "Root Sitemap URL": root_sm_used or f"https://{domain}/sitemap.xml",
        }
        return found_blogs, found_comm, sm_row, note

    all_blogs, all_comm, sm_rows, notes = [], [], [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for b_list, c_list, sm_r, n_txt in ex.map(scan_one, COMPETITORS_REGISTRY):
            all_blogs.extend(b_list)
            all_comm.extend(c_list)
            sm_rows.append(sm_r)
            notes.append(n_txt)

    sitemap_df = pd.DataFrame(sm_rows).sort_values([f"New Blogs ({lookback_days}d)", "Total Blog Archive"], ascending=[False, False]).reset_index(drop=True)
    commercial_df = pd.DataFrame(all_comm).drop_duplicates(subset=["Page URL"]).sort_values("Updated", ascending=False).head(40).reset_index(drop=True) if all_comm else pd.DataFrame()

    if not all_blogs:
        return pd.DataFrame(), sitemap_df, commercial_df, notes

    _raw_b = pd.DataFrame(all_blogs).drop_duplicates(subset=["Blog URL"]).copy()
    _raw_b["_pub_sort"] = _raw_b["Published"].apply(lambda s: s if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(s)) else "0000-00-00")
    _raw_b = _raw_b.sort_values("_pub_sort", ascending=False)
    out_df = _raw_b.groupby("Competitor", group_keys=False).head(10).sort_values("_pub_sort", ascending=False).head(60).drop(columns=["_pub_sort"]).reset_index(drop=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        meta_results = list(ex.map(lambda p: _scrape_blog_metadata(p[0], p[1]), zip(out_df["Blog URL"], out_df["slug"])))

    out_df["Blog Headline"] = [m["headline"] for m in meta_results]
    out_df["Main Target Keywords"] = [m["keywords"] for m in meta_results]
    out_df["Meta Summary"] = [m["meta_summary"] for m in meta_results]
    out_df["H2 Outline Preview"] = [m["h2_preview"] for m in meta_results]
    out_df["H2 Count"] = [m["h2_count"] for m in meta_results]
    out_df["Est. Words"] = [m["word_count"] for m in meta_results]
    out_df["Schemas"] = [m["schemas"] for m in meta_results]
    out_df["Has FAQ?"] = [m["has_faq"] for m in meta_results]
    out_df["Content Format"] = [m["content_format"] for m in meta_results]
    out_df["_h2_list"] = [m["h2_list"] for m in meta_results]

    # Recover HTML dates for sampled no-lastmod posts and enforce cutoff_date so multi-year-old posts never leak in
    _drop_stale_idxs = []
    for idx_r, m_res in enumerate(meta_results):
        if out_df.loc[idx_r, "Published"] == "No lastmod" and m_res["html_pub_date"]:
            out_df.loc[idx_r, "Published"] = m_res["html_pub_date"]
            out_df.loc[idx_r, "Date Source"] = "HTML Meta/Schema"
            try:
                dt_h = datetime.strptime(m_res["html_pub_date"], "%Y-%m-%d").date()
                out_df.loc[idx_r, "Days Ago"] = max(0, (today_utc - dt_h).days)
                if dt_h < cutoff_date:
                    _drop_stale_idxs.append(idx_r)
            except ValueError:
                pass
    if _drop_stale_idxs:
        out_df = out_df.drop(index=_drop_stale_idxs).reset_index(drop=True)

    out_df = out_df[~out_df["Blog Headline"].str.contains(OFF_TOPIC_NOISE_RE, regex=True, na=False)].reset_index(drop=True)
    if not out_df.empty:
        out_df["Vertical"] = out_df.apply(lambda r: classify_sector(f"{r['Blog Headline']} {r['Main Target Keywords']} {r['slug']}"), axis=1)
        out_df["Funnel"] = out_df.apply(lambda r: classify_single_query_funnel(f"{r['Blog Headline']} {r['Main Target Keywords']}")[0], axis=1)
        _pr_award_re = re.compile(r"\b(?:named a finalist|award|awards|great place to work|celebrates|opens new office|new ceo|appoints|announces partnership|csr initiative|charity|volunteer)\b", re.I)
        out_df["is_b2b_relevant"] = out_df.apply(
            lambda r: bool(
                is_relevant_to_connext(f"{r['Blog Headline']} {r['Main Target Keywords']}", strict=True)
                and not _pr_award_re.search(str(r["Blog Headline"]))
            ),
            axis=1,
        )
        out_df["_pub_sort"] = out_df["Published"].apply(lambda s: s if re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(s)) else "0000-00-00")
        out_df = out_df.sort_values("_pub_sort", ascending=False).drop(columns=["_pub_sort"]).reset_index(drop=True)

    return out_df, sitemap_df, commercial_df, notes


def _serpapi_get(params: dict, api_key: str) -> dict:
    q_params = {**params, "api_key": api_key, "output": "json"}
    url = f"https://serpapi.com/search.json?{urllib.parse.urlencode(q_params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (compatible; ConnextTrendRadar/4.3)"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _match_ad_advertiser_by_domain(ad_link: str, displayed_link: str) -> str:
    """Matches Google Ads strictly by domain so generic headline words like 'Outsourced' never false-match."""
    combined_url = f"{ad_link} {displayed_link}".lower()
    if "connextglobal.com" in combined_url:
        return "Connext Global (You)"
    for cname, domain, _ in COMPETITORS_REGISTRY:
        if domain in combined_url:
            return cname
    return "Other Advertiser"


@st.cache_data(ttl=604800, show_spinner=False)
def run_on_demand_us_ads_transparency_scan(
    api_key: str,
    keywords_tuple: tuple[str, ...],
    scan_all_12_transparency: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Button-triggered only (never runs on load, cached 7 days)."""
    trans_rows, paid_rows, errors = [], [], []
    credits_used = 0

    if scan_all_12_transparency:
        def check_trans(comp_tuple):
            cname, domain, _ = comp_tuple
            tdata = _serpapi_get(
                {"engine": "google_ads_transparency_center", "text": domain, "region": "2840", "platform": "SEARCH", "num": 40},
                api_key,
            )
            if "error" in tdata:
                raise RuntimeError(tdata["error"])
            creatives = tdata.get("ad_creatives") or []
            tot_res = int((tdata.get("search_information") or {}).get("total_results") or len(creatives))
            sample_adv = next((c.get("advertiser") for c in creatives if c.get("advertiser")), "")
            formatted_dates = [_format_serpapi_date(c.get("last_shown")) for c in creatives]
            valid_dates = [d for d in formatted_dates if re.fullmatch(r"\d{4}-\d{2}-\d{2}", d)]
            latest_shown = max(valid_dates) if valid_dates else (_format_serpapi_date(creatives[0].get("last_shown")) if creatives else "—")
            fmts = sorted({str(c.get("format", "")).strip().title() for c in creatives if c.get("format")})
            return {
                "Competitor": cname,
                "Domain": domain,
                "US Google Search Ads": f"Active ({tot_res}+ creatives)" if (tot_res > 0 or len(creatives) > 0) else "No Active US Search Ads Found",
                "Active US Creatives": tot_res,
                "Formats Detected": ", ".join(fmts) if fmts else "—",
                "Verified Legal Payer": sample_adv or "—",
                "Last Shown": latest_shown,
                "Google Ads Transparency (US)": f"https://adstransparency.google.com/?region=US&domain={domain}",
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(check_trans, c): c[0] for c in COMPETITORS_REGISTRY}
            for fut in concurrent.futures.as_completed(futs):
                credits_used += 1
                try:
                    trans_rows.append(fut.result())
                except Exception as exc:
                    errors.append(str(exc))

    if keywords_tuple:
        def check_kw_ads(kw: str) -> list[dict]:
            data = _serpapi_get({"engine": "google", "q": kw, "location": "United States", "hl": "en", "gl": "us", "num": 10}, api_key)
            if "error" in data:
                raise RuntimeError(data["error"])
            hits = []
            raw_ads = (data.get("ads") or []) + (data.get("top_ads") or []) + (data.get("bottom_ads") or [])
            for ad in raw_ads:
                ad_link = str(ad.get("link") or ad.get("tracking_link") or "")
                disp_link = str(ad.get("displayed_link") or "")
                matched = _match_ad_advertiser_by_domain(ad_link, disp_link)
                hits.append({
                    "Trending Keyword": kw,
                    "Advertiser": matched,
                    "Tracked 12 Rival?": "Yes (Tracked Rival)" if matched not in ("Other Advertiser", "Connext Global (You)") else matched,
                    "Ad Slot": str(ad.get("block_position") or "Top").title(),
                    "Ad Headline": str(ad.get("title") or "").strip(),
                    "Ad Description": str(ad.get("description") or ad.get("snippet") or "").strip(),
                    "Landing Page": ad_link or disp_link,
                })
            return hits

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(check_kw_ads, kw): kw for kw in keywords_tuple}
            for fut in concurrent.futures.as_completed(futs):
                credits_used += 1
                try:
                    paid_rows.extend(fut.result())
                except Exception as exc:
                    errors.append(str(exc))

    t_df = pd.DataFrame(trans_rows).sort_values("Active US Creatives", ascending=False).reset_index(drop=True) if trans_rows else pd.DataFrame()
    p_df = pd.DataFrame(paid_rows).drop_duplicates(subset=["Trending Keyword", "Advertiser", "Ad Headline"]).reset_index(drop=True) if paid_rows else pd.DataFrame()
    ts_str = datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")
    if errors and t_df.empty and p_df.empty:
        return t_df, p_df, f"SerpApi Error: {errors[0]}"
    return t_df, p_df, f"Completed US Google Ads Transparency scan ({credits_used} SerpApi credits used • cached 7 days • {ts_str})"


def _is_trends_rising_relevant(rq_clean: str, strict_b2b: bool = True) -> bool:
    if not rq_clean:
        return False
    if STRICT_NON_INDUSTRY_REGEX.search(rq_clean) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(rq_clean):
        return False
    if is_relevant_to_connext(rq_clean, strict=strict_b2b):
        return True
    # Preserve tracked brand / competitor searches when running Brand Share of Search comparisons
    if "connext" in rq_clean or any(re.search(pat, rq_clean, re.I) for _, _, pat in COMPETITORS_REGISTRY):
        return True
    return False


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_free_google_trends_b2b(seed_queries: tuple[str, ...], geo: str = "US", timeframe: str = "today 1-m", strict_b2b: bool = True):
    interest_rows, rising_rows, notes = [], [], []
    geo_param = "" if geo == "Worldwide" else geo
    if HAS_TRENDSPY and seed_queries:
        try:
            tr = TrendsPyClient()
            batch_kws = list(seed_queries[:5])
            iot_df = tr.interest_over_time(batch_kws, geo=geo_param, timeframe=timeframe)
            if iot_df is not None and not iot_df.empty:
                iot_reset = iot_df.reset_index()
                date_col = iot_reset.columns[0]
                for kw in batch_kws:
                    if kw in iot_reset.columns:
                        for _, r in iot_reset.iterrows():
                            interest_rows.append({"date": pd.to_datetime(r[date_col]), "keyword": kw, "interest_score": int(r[kw])})
                notes.append("Relative Interest loaded via free Google Trends ($0 • cached 24h)")
            for kw in batch_kws[:3]:
                try:
                    rq_dict = tr.related_queries(kw, geo=geo_param, timeframe=timeframe)
                    if isinstance(rq_dict, dict):
                        rising_df = rq_dict.get("rising")
                        if isinstance(rising_df, pd.DataFrame) and not rising_df.empty:
                            q_c = "query" if "query" in rising_df.columns else rising_df.columns[0]
                            v_c = "value" if "value" in rising_df.columns else rising_df.columns[-1]
                            for _, rr in rising_df.head(12).iterrows():
                                rq_clean = str(rr[q_c]).lower().strip()
                                if _is_trends_rising_relevant(rq_clean, strict_b2b=strict_b2b):
                                    rising_rows.append({"Seed Topic": kw, "Rising B2B Query": rq_clean, "Surge": str(rr[v_c])})
                except Exception:
                    continue
        except Exception:
            notes.append("Free Google Trends was rate-limited on this cloud IP ($0 spent) — use 'Open Live in Google Trends ↗' or switch to SerpApi 1-Credit Chart mode.")
    elif not HAS_TRENDSPY:
        notes.append("Free Trends client unavailable ($0 spent) — use 'Open Live in Google Trends ↗' or switch to SerpApi 1-Credit Chart mode.")
    return pd.DataFrame(interest_rows), (pd.DataFrame(rising_rows).drop_duplicates(subset=["Rising B2B Query"]).reset_index(drop=True) if rising_rows else pd.DataFrame()), notes


@st.cache_data(ttl=604800, show_spinner=False)
def fetch_serpapi_google_trends_b2b(
    api_key: str,
    seed_queries: tuple[str, ...],
    geo: str = "US",
    timeframe: str = "today 1-m",
    strict_b2b: bool = True,
    include_rising: bool = False,
    rising_focus_kw: str = "",
):
    """Credit-safe SerpApi Google Trends fetcher: 1 credit for 5-topic TIMESERIES (+ optional 1 credit for RELATED_QUERIES on chosen focus topic), cached 7 days."""
    interest_rows, rising_rows, notes = [], [], []
    if not api_key or not seed_queries:
        return pd.DataFrame(), pd.DataFrame(), notes
    batch_kws = list(seed_queries[:5])
    geo_param = "" if geo == "Worldwide" else geo
    credits_spent = 0
    try:
        ts_params = {
            "engine": "google_trends",
            "q": ",".join(batch_kws),
            "date": timeframe,
            "data_type": "TIMESERIES",
            "hl": "en",
        }
        if geo_param:
            ts_params["geo"] = geo_param
        ts_data = _serpapi_get(ts_params, api_key)
        credits_spent += 1
        if "error" in ts_data:
            notes.append(f"SerpApi Google Trends error: {ts_data['error']}")
        else:
            timeline = (ts_data.get("interest_over_time") or {}).get("timeline_data") or []
            for pt in timeline:
                ts_raw = pt.get("timestamp")
                if ts_raw and str(ts_raw).isdigit():
                    dt_val = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc).replace(tzinfo=None)
                else:
                    dt_val = pd.to_datetime(str(pt.get("date", "")).split("–")[0].strip(), errors="coerce")
                if pd.isna(dt_val):
                    continue
                for v in (pt.get("values") or []):
                    kw_name = str(v.get("query") or "").strip().lower()
                    score = int(v.get("extracted_value") or 0)
                    if kw_name:
                        interest_rows.append({"date": dt_val, "keyword": kw_name, "interest_score": score})
    except Exception as exc:
        notes.append(f"SerpApi Google Trends error: {exc}")

    if include_rising:
        focus_kw = rising_focus_kw.strip().lower() if (rising_focus_kw and rising_focus_kw.strip().lower() in [k.lower() for k in batch_kws]) else batch_kws[0]
        try:
            rq_params = {
                "engine": "google_trends",
                "q": focus_kw,
                "date": timeframe,
                "data_type": "RELATED_QUERIES",
                "hl": "en",
            }
            if geo_param:
                rq_params["geo"] = geo_param
            rq_data = _serpapi_get(rq_params, api_key)
            credits_spent += 1
            rising_list = (rq_data.get("related_queries") or {}).get("rising") or []
            for item in rising_list[:18]:
                rq_clean = str(item.get("query") or "").lower().strip()
                if _is_trends_rising_relevant(rq_clean, strict_b2b=strict_b2b):
                    rising_rows.append({
                        "Seed Topic": focus_kw,
                        "Rising B2B Query": rq_clean,
                        "Surge": str(item.get("value") or "Rising"),
                    })
        except Exception:
            pass

    if interest_rows:
        notes.append(f"Loaded via SerpApi Google Trends ({credits_spent} credit{'s' if credits_spent != 1 else ''} • cached 7 days)")

    iot_df = pd.DataFrame(interest_rows)
    ris_df = pd.DataFrame(rising_rows).drop_duplicates(subset=["Rising B2B Query"]).reset_index(drop=True) if rising_rows else pd.DataFrame()
    return iot_df, ris_df, notes


def build_google_trends_scorecard(
    iot_df: pd.DataFrame,
    live_set: set[str],
    live_df: pd.DataFrame,
    live_vec: TfidfVectorizer,
    live_mat,
    raw_b2b_df: pd.DataFrame,
) -> pd.DataFrame:
    """Computes Demand Share, 2nd-Half vs 1st-Half Momentum %, Peak Date, and live Connext GSC + Sitemap readiness per compared Google Trends topic."""
    if iot_df is None or iot_df.empty:
        return pd.DataFrame()

    # Cross-reference Connext GSC strictly within the active Global Date Picker window
    gsc_30 = raw_b2b_df.copy() if (raw_b2b_df is not None and not raw_b2b_df.empty) else pd.DataFrame()

    rows = []
    tot_avg_sum = 0.0
    for kw, grp in iot_df.groupby("keyword"):
        g = grp.sort_values("date").reset_index(drop=True)
        vals = g["interest_score"].astype(float).values
        avg_sc = round(float(np.mean(vals)), 1) if len(vals) else 0.0
        tot_avg_sum += avg_sc
        latest_sc = int(vals[-1]) if len(vals) else 0
        peak_idx = int(np.argmax(vals)) if len(vals) else 0
        peak_sc = int(vals[peak_idx]) if len(vals) else 0
        peak_dt = pd.Timestamp(g.loc[peak_idx, "date"]).strftime("%b %d, %Y") if len(g) else "—"

        mom_lbl = "+0%"
        if len(vals) >= 4:
            mid = len(vals) // 2
            first_half = float(np.mean(vals[:mid]))
            second_half = float(np.mean(vals[mid:]))
            if first_half > 0:
                mom_pct = int(round(((second_half - first_half) / first_half) * 100))
                mom_lbl = fmt_signed_pct(mom_pct)
            elif second_half > 0:
                mom_pct = 999999
                mom_lbl = "Breakout"
            else:
                mom_pct = 0
                mom_lbl = "0%"
        else:
            mom_pct = 0
            mom_lbl = "—"

        vert = classify_sector(str(kw))
        is_rival_brand = any(re.search(pat, str(kw), re.I) for _, _, pat in COMPETITORS_REGISTRY)
        if is_rival_brand:
            cov_lbl = "Competitor Brand"
            target_url = "https://connextglobal.com/our-differentiator"
        elif "connext" in str(kw).lower():
            cov_lbl = "Connext Brand"
            target_url = "https://connextglobal.com/"
        else:
            chk = check_topic_against_sitemap(str(kw), "", vert, live_set, live_df, live_vec, live_mat)
            cov_lbl = "Covered in Sitemap" if chk["already_exists_in_sitemap"] else "New Topic Gap"
            target_url = chk["best_money_url"]

        # Live Connext GSC impressions & weighted rank inside the active Global Date Picker window
        gsc_impr_win, gsc_rank_lbl = 0, "Not in GSC (Active Period)"
        if not gsc_30.empty:
            kw_low = str(kw).lower().strip()
            toks = [t for t in re.findall(r"[a-z0-9]+", kw_low) if len(t) > 2]
            m_mask = gsc_30["query"].str.contains(re.escape(kw_low), regex=True, na=False)
            if not m_mask.any() and len(toks) >= 2:
                # Require all core tokens present as whole-word prefixes
                m_mask = pd.Series(True, index=gsc_30.index)
                for tk in toks[:3]:
                    m_mask &= gsc_30["query"].str.contains(rf"\b{re.escape(tk)}", regex=True, na=False)
            sub_g = gsc_30[m_mask]
            if not sub_g.empty:
                gsc_impr_win = int(sub_g["impressions"].sum())
                w_pos = float((sub_g["position"] * sub_g["impressions"]).sum() / max(gsc_impr_win, 1))
                gsc_rank_lbl = human_rank_label(w_pos)

        rows.append({
            "Topic": str(kw),
            "Vertical": vert,
            "Avg Interest": avg_sc,
            "Latest": latest_sc,
            "Peak": peak_sc,
            "Peak Date": peak_dt,
            "_mom_num": mom_pct,
            "Momentum": mom_lbl,
            "Connext GSC Impr.": gsc_impr_win,
            "Connext Google Rank": gsc_rank_lbl,
            "Connext Status": cov_lbl,
            "Target Connext Page": target_url,
        })

    sc_df = pd.DataFrame(rows).sort_values("Avg Interest", ascending=False).reset_index(drop=True)
    sc_df["Demand Share (%)"] = ((sc_df["Avg Interest"] / max(tot_avg_sum, 1.0)) * 100).round(1)
    return sc_df


NEWS_SPAM_SOURCE_RE = re.compile(
    r"(?:yespress\.io|ein\s*presswire|openpr|issuewire|prlog|abnewswire|digital\s*journal|marketersmedia|accesswire|globenewswire|newswire|prweb|king\s*newswire|24-7pressrelease|briefingwire|whatech)",
    re.I,
)
NEWS_SPAM_HEADLINE_RE = re.compile(
    r"(?:\s+-\s+(?:founder\s+and\s+(?:former\s+)?ceo|custom\s+(?:software|mobile\s+app)|enterprise\s+systems\s+that\s+connect)|\bmarket\s+size\s+(?:worth|to\s+reach|forecast|projected)\b)",
    re.I,
)


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_b2b_industry_trending_feed(vertical_key: str, hide_pr_spam: bool = True, days_window: int = 14) -> pd.DataFrame:
    base_q = INDUSTRY_NEWS_FEEDS.get(vertical_key, INDUSTRY_NEWS_FEEDS["All B2B Outsourcing & Staffing"])
    query = re.sub(r"\bwhen:\d+d\b", f"when:{int(days_window)}d", base_q)
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query, safe='')}&hl=en-US&gl=US&ceid=US:en"
    rows = []
    seen_titles = set()
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=10) as resp:
            root = ET.fromstring(resp.read())
        for item in root.iter("item"):
            raw_title = (item.findtext("title") or "").strip()
            clean_title = raw_title.rsplit(" - ", 1)[0].strip() if " - " in raw_title else raw_title
            src_el = item.find("source")
            src_name = src_el.text.strip() if (src_el is not None and src_el.text) else "Industry News"
            if not clean_title:
                continue
            t_key = clean_title.lower()
            if t_key in seen_titles:
                continue
            if hide_pr_spam and (NEWS_SPAM_SOURCE_RE.search(src_name) or NEWS_SPAM_HEADLINE_RE.search(clean_title)):
                continue
            seen_titles.add(t_key)
            raw_pub = (item.findtext("pubDate") or "").strip()
            dt_parsed = pd.to_datetime(raw_pub, errors="coerce", utc=True)
            date_iso = dt_parsed.strftime("%Y-%m-%d") if pd.notna(dt_parsed) else raw_pub[:16]
            sort_ts = int(dt_parsed.timestamp()) if pd.notna(dt_parsed) else 0
            rows.append({
                "_sort_ts": sort_ts,
                "Date": date_iso,
                "Trending B2B Headline": clean_title,
                "Vertical": classify_sector(clean_title),
                "Source": src_name,
                "Article Link": (item.findtext("link") or "").strip(),
            })
            if len(rows) >= 25:
                break
    except Exception:
        pass
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("_sort_ts", ascending=False).drop(columns=["_sort_ts"]).reset_index(drop=True)


BING_SNIPPET_NOISE_RE = re.compile(
    r"(?:^read\s+more\s+about\b|\bconne(?:x|xt)?$)",
    re.I,
)

AUTOCOMPLETE_EXTRA_NOISE_RE = re.compile(
    r"\b(?:hiring|no\s+experience|working\s+students?|fresh\s+grad\w*|entry\s+level|"
    r"accepts?\s+(?:working|no\s+experience|fresh|shs|high\s+school)|"
    r"how\s+to\s+(?:start|register|open|build)\s+a\s+bpo\s+company|"
    r"reddit|quora|wikipedia|meaning|definition|list\s+of\s+bpo)\b",
    re.I,
)


def _extract_core_b2b_seed(seed_topic: str) -> str:
    """Shortens 4+ word topics (e.g. 'offshore staffing for us companies') into a clean 2–3 word core phrase for Autocomplete & Reddit."""
    s = re.sub(
        r"\b(?:for\s+us\s+companies|for\s+small\s+businesses?|in\s+the\s+philippines|in\s+philippines|"
        r"in\s+colombia|in\s+mexico|in\s+india|services|solutions|companies|agencies|providers?|firms?)\b",
        "",
        str(seed_topic or "").lower(),
        flags=re.I,
    )
    tokens = [t for t in re.findall(r"[a-z0-9\-]+", s) if len(t) > 1]
    if len(tokens) >= 2:
        return " ".join(tokens[:3])
    orig_tokens = [t for t in re.findall(r"[a-z0-9\-]+", str(seed_topic or "").lower()) if len(t) > 1]
    return " ".join(orig_tokens[:2]) if len(orig_tokens) >= 2 else str(seed_topic or "").strip().lower()


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_free_bing_webmaster_queries(api_key: str, site_url: str, brand_regex: str, exclude_local_ph: bool, custom_negatives: str, strict_b2b: bool, recent_periods: int = 2):
    url = f"https://ssl.bing.com/webmaster/api.svc/json/GetQueryStats?siteUrl={urllib.parse.quote(site_url.strip(), safe='')}&apikey={urllib.parse.quote(api_key.strip(), safe='')}"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=18) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return pd.DataFrame(), f"Bing Webmaster API Error: {exc}"

    brand_pat = compile_safe_pipe_regex(brand_regex)
    custom_pat = compile_safe_pipe_regex(custom_negatives)
    rows = []
    for item in payload.get("d", []):
        m = re.search(r"/Date\((-?\d+)", str(item.get("Date", "")))
        if not m:
            continue
        dt = datetime.fromtimestamp(int(m.group(1)) / 1000.0, tz=timezone.utc).replace(tzinfo=None)
        q_clean = str(item.get("Query") or "").lower().strip()
        if not q_clean or (brand_pat and brand_pat.search(q_clean)) or BING_SNIPPET_NOISE_RE.search(q_clean):
            continue
        if STRICT_NON_INDUSTRY_REGEX.search(q_clean) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(q_clean):
            continue
        if exclude_local_ph and is_local_ph_or_student_noise(q_clean):
            continue
        if custom_pat and custom_pat.search(q_clean):
            continue
        if not is_relevant_to_connext(q_clean, strict=strict_b2b):
            continue
        raw_pos = float(item.get("AvgImpressionPosition") or 0.0)
        scaled_pos = round(raw_pos / 10.0, 1) if raw_pos >= 10.0 else round(raw_pos, 1)
        rows.append({"date": dt, "query": q_clean, "impressions": int(item.get("Impressions") or 0), "clicks": int(item.get("Clicks") or 0), "position": scaled_pos if raw_pos > 0 else 0.0})

    if not rows:
        return pd.DataFrame(), "No non-branded B2B Bing queries found."
    df = pd.DataFrame(rows)
    all_dates = sorted(df["date"].unique())
    n_rec = len(all_dates) if int(recent_periods) <= 0 else min(int(recent_periods), len(all_dates))
    recent_dates = all_dates[-n_rec:]
    prior_dates = all_dates[max(0, len(all_dates) - n_rec * 3):-n_rec] if len(all_dates) > n_rec else []
    rec_df = df[df["date"].isin(recent_dates)].copy()
    rec_df["wpos"] = rec_df["position"] * rec_df["impressions"]
    agg = rec_df.groupby("query", as_index=False).agg(bing_impr_recent=("impressions", "sum"), bing_clicks=("clicks", "sum"), wpos=("wpos", "sum"))
    agg["bing_rank"] = (agg["wpos"] / np.maximum(agg["bing_impr_recent"], 1)).round(1)
    if prior_dates:
        pri_df = df[df["date"].isin(prior_dates)].groupby("query", as_index=False).agg(bing_impr_prior=("impressions", "sum"))
        agg = agg.merge(pri_df, on="query", how="left").fillna({"bing_impr_prior": 0})
        scale = len(recent_dates) / max(len(prior_dates), 1)
        _b_pri_scaled = agg["bing_impr_prior"] * scale
        agg["growth_pct"] = np.where(
            _b_pri_scaled > 0,
            (((agg["bing_impr_recent"] / np.maximum(_b_pri_scaled, 1e-6)) - 1.0) * 100.0).round(0),
            np.nan,
        )
    else:
        agg["growth_pct"] = np.nan
    agg["vertical"] = agg["query"].apply(classify_sector)
    agg["funnel"] = agg["query"].apply(lambda q: classify_single_query_funnel(q)[0])
    agg["bing_rank_label"] = agg["bing_rank"].apply(human_rank_label)
    _b_start = pd.Timestamp(min(recent_dates)).strftime("%b %d")
    _b_end = pd.Timestamp(max(recent_dates)).strftime("%b %d, %Y")
    return agg.sort_values(["bing_impr_recent", "growth_pct"], ascending=False).reset_index(drop=True), f"Synced {len(agg):,} B2B Bing queries ({_b_start} – {_b_end} • {len(recent_dates)} WMT period{'s' if len(recent_dates) != 1 else ''})"


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_free_google_and_bing_suggestions(seed_topic: str, strict_b2b: bool = True, exclude_local_ph: bool = True) -> tuple[pd.DataFrame, str]:
    rows, seen = [], set()
    clean_seed = str(seed_topic or "").strip().lower()
    core_seed = _extract_core_b2b_seed(clean_seed)
    used_seed_note = clean_seed

    def _classify_sugg_intent(q_str: str) -> str:
        if AIO_COST_RE.search(q_str):
            return "Pricing / Cost"
        if AIO_COMPARISON_RE.search(q_str):
            return "Comparison / Best-Of"
        if AIO_QUESTION_RE.search(q_str):
            return "Question / AEO"
        return "Commercial / Buyer"

    def _run_batch(base_q: str):
        prefixes = [base_q, f"how to {base_q}", f"cost of {base_q}", f"best {base_q}", f"{base_q} vs ", f"{base_q} pricing", f"{base_q} for "]
        for q_str in prefixes:
            try:
                url = f"https://suggestqueries.google.com/complete/search?client=firefox&hl=en&gl=us&q={urllib.parse.quote(q_str)}"
                with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=6) as resp:
                    data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(data, list) and len(data) >= 2:
                    for s in data[1]:
                        sc = str(s).lower().strip()
                        if not sc or sc in seen:
                            continue
                        if STRICT_NON_INDUSTRY_REGEX.search(sc) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(sc):
                            continue
                        if AUTOCOMPLETE_EXTRA_NOISE_RE.search(sc):
                            continue
                        if exclude_local_ph and is_local_ph_or_student_noise(sc):
                            continue
                        if not is_relevant_to_connext(sc, strict=strict_b2b):
                            continue
                        seen.add(sc)
                        f_stage, _ = classify_single_query_funnel(sc)
                        rows.append({
                            "Search Suggestion": sc,
                            "Engine": "Google",
                            "Intent": _classify_sugg_intent(sc),
                            "Funnel": f_stage.split(" — ")[0],
                        })
            except Exception:
                continue
        for b_q in (base_q, f"how to {base_q}", f"{base_q} cost"):
            try:
                with urllib.request.urlopen(urllib.request.Request(f"https://api.bing.com/osjson.aspx?query={urllib.parse.quote(b_q)}", headers={"User-Agent": "Mozilla/5.0"}), timeout=6) as resp:
                    b_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
                if isinstance(b_data, list) and len(b_data) >= 2:
                    for s in b_data[1]:
                        sc = str(s).lower().strip()
                        if not sc or sc in seen:
                            continue
                        if STRICT_NON_INDUSTRY_REGEX.search(sc) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(sc):
                            continue
                        if AUTOCOMPLETE_EXTRA_NOISE_RE.search(sc):
                            continue
                        if exclude_local_ph and is_local_ph_or_student_noise(sc):
                            continue
                        if not is_relevant_to_connext(sc, strict=strict_b2b):
                            continue
                        seen.add(sc)
                        f_stage, _ = classify_single_query_funnel(sc)
                        rows.append({
                            "Search Suggestion": sc,
                            "Engine": "Bing",
                            "Intent": _classify_sugg_intent(sc),
                            "Funnel": f_stage.split(" — ")[0],
                        })
            except Exception:
                continue

    _run_batch(clean_seed)
    if len(rows) < 6 and core_seed and core_seed != clean_seed:
        _run_batch(core_seed)
        used_seed_note = f"{clean_seed} (auto-broadened to '{core_seed}')"

    return pd.DataFrame(rows), used_seed_note


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_free_reddit_b2b_discussions(seed_topic: str, serpapi_key: str = "", time_filter: str = "year") -> tuple[pd.DataFrame, str]:
    """3-tier $0 Reddit B2B pain-point fetcher (old.reddit JSON → Reddit Atom RSS → PullPush public archive) + optional SerpApi fallback."""
    core_q = _extract_core_b2b_seed(seed_topic)
    has_bpo_word = bool(re.search(r"\b(outsourc\w*|offshor\w*|nearshor\w*|bpo|staffing|virtual assistant)\b", core_q, re.I))
    reddit_q = core_q if has_bpo_word else f"{core_q} outsourcing"
    tf = time_filter if time_filter in ("month", "year", "all") else "year"
    after_epoch = int((datetime.now(timezone.utc) - timedelta(days=30 if tf == "month" else 365)).timestamp()) if tf != "all" else 0
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "application/json, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
    }

    # Tier 1: old.reddit.com JSON
    try:
        u1 = f"https://old.reddit.com/search.json?q={urllib.parse.quote(reddit_q)}&sort=relevance&t={tf}&limit=15"
        with urllib.request.urlopen(urllib.request.Request(u1, headers=headers), timeout=9) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        rows = []
        for child in (data.get("data") or {}).get("children", []):
            p = child.get("data") or {}
            title = str(p.get("title") or "").strip()
            if title:
                rows.append({
                    "Community": f"r/{p.get('subreddit', '')}",
                    "Buyer Question / Discussion": title,
                    "Comments": int(p.get("num_comments") or 0),
                    "Date": datetime.fromtimestamp(float(p.get("created_utc") or 0), tz=timezone.utc).strftime("%Y-%m-%d"),
                    "Thread": f"https://www.reddit.com{p.get('permalink', '')}",
                })
        if rows:
            return pd.DataFrame(rows).sort_values("Comments", ascending=False).head(12).reset_index(drop=True), f"Live Reddit JSON ('{reddit_q}')"
    except Exception:
        pass

    # Tier 2: Reddit Atom RSS (often accessible when JSON endpoint rate-limits cloud IPs)
    try:
        u2 = f"https://www.reddit.com/search.rss?q={urllib.parse.quote(reddit_q)}&sort=relevance&t={tf}"
        with urllib.request.urlopen(urllib.request.Request(u2, headers=headers), timeout=9) as resp:
            root = ET.fromstring(resp.read())
        rows = []
        for entry in root.iter():
            if not entry.tag.endswith("entry"):
                continue
            title_txt, link_href, upd_txt, sub_txt = "", "", "", "reddit"
            for ch in entry:
                if ch.tag.endswith("title") and ch.text:
                    title_txt = html.unescape(ch.text.strip())
                elif ch.tag.endswith("link") and ch.attrib.get("href"):
                    link_href = ch.attrib["href"].strip()
                elif ch.tag.endswith("updated") and ch.text:
                    upd_txt = ch.text.strip()[:10]
                elif ch.tag.endswith("category") and ch.attrib.get("term"):
                    sub_txt = f"r/{ch.attrib['term']}"
            if title_txt and link_href:
                rows.append({
                    "Community": sub_txt,
                    "Buyer Question / Discussion": title_txt,
                    "Comments": 0,
                    "Date": upd_txt or "—",
                    "Thread": link_href,
                })
            if len(rows) >= 12:
                break
        if rows:
            return pd.DataFrame(rows), f"Live Reddit RSS ('{reddit_q}')"
    except Exception:
        pass

    # Tier 3: PullPush Public Reddit Archive API ($0, cloud-IP friendly)
    try:
        _pp_after = f"&after={after_epoch}" if after_epoch > 0 else ""
        u3 = f"https://api.pullpush.io/reddit/search/submission/?q={urllib.parse.quote(reddit_q)}&size=15&sort=desc&sort_type=num_comments{_pp_after}"
        with urllib.request.urlopen(urllib.request.Request(u3, headers={"User-Agent": "ConnextSEOSuite/5.0"}), timeout=10) as resp:
            pp_data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        rows = []
        for p in (pp_data.get("data") or []):
            title = str(p.get("title") or "").strip()
            perm = str(p.get("permalink") or "").strip()
            if title and perm:
                rows.append({
                    "Community": f"r/{p.get('subreddit', '')}",
                    "Buyer Question / Discussion": title,
                    "Comments": int(p.get("num_comments") or 0),
                    "Date": datetime.fromtimestamp(float(p.get("created_utc") or 0), tz=timezone.utc).strftime("%Y-%m-%d"),
                    "Thread": f"https://www.reddit.com{perm}",
                })
        if rows:
            return pd.DataFrame(rows).sort_values("Comments", ascending=False).head(12).reset_index(drop=True), f"Reddit Public Archive ('{reddit_q}')"
    except Exception:
        pass

    # Tier 4: Optional SerpApi live site:reddit.com fallback (1 credit when explicitly opted in)
    if serpapi_key:
        try:
            _s_params = {"engine": "google", "q": f'site:reddit.com {reddit_q}', "location": "United States", "hl": "en", "gl": "us", "num": 10}
            if tf == "month":
                _s_params["tbs"] = "qdr:m"
            elif tf == "year":
                _s_params["tbs"] = "qdr:y"
            sdata = _serpapi_get(_s_params, serpapi_key)
            rows = []
            for res in (sdata.get("organic_results") or []):
                link = str(res.get("link") or "")
                title = str(res.get("title") or "").strip()
                if "reddit.com/r/" in link and title:
                    m_sub = re.search(r"reddit\.com/(r/[^/]+)", link, re.I)
                    rows.append({
                        "Community": m_sub.group(1) if m_sub else "r/reddit",
                        "Buyer Question / Discussion": re.sub(r"\s*:\s*r/\w+$", "", title),
                        "Comments": 0,
                        "Date": str(res.get("date") or "—")[:12],
                        "Thread": link,
                    })
            if rows:
                return pd.DataFrame(rows).head(10), f"Live Google → Reddit Search ('{reddit_q}' • 1 SerpApi credit)"
        except Exception:
            pass

    return pd.DataFrame(), f"Reddit rate-limited on cloud IP for '{reddit_q}' — use 'Open Live on Reddit ↗' or enable 1-credit SerpApi fallback."


# ==============================================================================
# MEMORY-SAFE CLUSTERING, MUTUALLY EXCLUSIVE SURGE/DECAY & INTERNAL LINKING
# ==============================================================================
@st.cache_data(show_spinner=False)
def cluster_queries(
    df: pd.DataFrame,
    distance_threshold: float,
    active_start: pd.Timestamp | None = None,
    active_end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    non_brand = df[~df["is_branded"]].copy()
    if not non_brand.empty:
        non_brand = non_brand[~non_brand["query"].apply(is_synthetic_bot_prompt)].copy()
    if non_brand.empty:
        return non_brand
    non_brand["norm_page"] = non_brand["page"].apply(normalize_url)
    non_brand["path"] = non_brand["norm_page"].apply(url_to_path)
    _end_dt = pd.Timestamp(active_end).normalize() if active_end is not None else non_brand["date"].max()
    _start_dt = pd.Timestamp(active_start).normalize() if active_start is not None else non_brand["date"].min()
    _rec7_cut = max(_start_dt, _end_dt - pd.Timedelta(days=6))
    _active_slice = non_brand[(non_brand["date"] >= _start_dt) & (non_brand["date"] <= _end_dt)]
    if _active_slice.empty:
        _active_slice = non_brand
    _tot_q = _active_slice.groupby("query", as_index=False).agg(total_impressions=("impressions", "sum"))
    _rec7_q = _active_slice[_active_slice["date"] >= _rec7_cut].groupby("query", as_index=False).agg(recent_7d_impr=("impressions", "sum"))
    _q_pool = _tot_q.merge(_rec7_q, on="query", how="left").fillna({"recent_7d_impr": 0})
    _top_recent_set = set(_q_pool.sort_values(["recent_7d_impr", "total_impressions"], ascending=False).head(1800)["query"].tolist())
    _top_total_set = set(_q_pool.sort_values("total_impressions", ascending=False).head(1500)["query"].tolist())
    top_queries = (
        _q_pool[_q_pool["query"].isin(_top_recent_set | _top_total_set)]
        .sort_values(["recent_7d_impr", "total_impressions"], ascending=False)
        .head(3000)
        .reset_index(drop=True)
    )
    if len(top_queries) < 2:
        non_brand["topic"] = non_brand["query"]
        non_brand["word_count"] = non_brand["query"].str.split().str.len()
        non_brand["is_long_tail"] = non_brand["word_count"] >= 4
        non_brand["is_ai_prompt"] = (non_brand["word_count"] >= 7) | non_brand["query"].str.contains(AI_PROMPT_REGEX, na=False)
        return non_brand

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=4000, token_pattern=r"(?u)\b\w+\b")
    sparse_mat = vec.fit_transform(top_queries["query"])
    valid_mask = np.asarray(sparse_mat.getnnz(axis=1)).ravel() > 0
    c_ids = np.arange(-1, -len(top_queries) - 1, -1, dtype=int)
    if int(np.sum(valid_mask)) >= 2:
        dist_mat = cosine_distances(sparse_mat[valid_mask]).astype(np.float32)
        dist_mat = np.clip(dist_mat, 0.0, 2.0)
        np.fill_diagonal(dist_mat, 0.0)
        c_ids[valid_mask] = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average", distance_threshold=distance_threshold
        ).fit_predict(dist_mat)
    top_queries["cluster_id"] = c_ids
    topic_names = top_queries.sort_values("total_impressions", ascending=False).groupby("cluster_id")["query"].first().to_dict()
    top_queries["topic"] = top_queries["cluster_id"].map(topic_names)

    merged = non_brand.merge(top_queries[["query", "topic"]], on="query", how="inner")
    merged["word_count"] = merged["query"].str.split().str.len()
    merged["is_long_tail"] = merged["word_count"] >= 4
    merged["is_ai_prompt"] = (merged["word_count"] >= 7) | merged["query"].str.contains(AI_PROMPT_REGEX, na=False)
    return merged


def analyze_trends_and_decay(
    non_brand_df: pd.DataFrame,
    live_set: set[str],
    live_df: pd.DataFrame,
    live_vec: TfidfVectorizer,
    live_mat,
    min_daily_imp: int,
    min_up_days: int,
    min_norm_slope: float,
    min_lift: float,
    strict_b2b: bool = True,
    active_start: pd.Timestamp | None = None,
    active_end: pd.Timestamp | None = None,
):
    """Uses 100% real GSC clicks, impressions, CTR, and position strictly coinciding with [active_start, active_end] (even for short custom ranges)."""
    if non_brand_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DatetimeIndex([])

    hist_min = non_brand_df["date"].min()
    hist_max = non_brand_df["date"].max()
    sel_start = max(hist_min, pd.Timestamp(active_start).normalize()) if active_start is not None else hist_min
    sel_end = min(hist_max, pd.Timestamp(active_end).normalize()) if active_end is not None else hist_max
    if sel_start > sel_end:
        sel_start, sel_end = sel_end, sel_start

    all_dates = pd.date_range(sel_start, sel_end, freq="D")
    n_days = len(all_dates)
    if n_days < 2:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), all_dates

    if n_days >= 14:
        today_dates = all_dates[-3:]
        week_dates = all_dates[-7:]
        prior_14_dates = all_dates[-21:-7] if n_days >= 21 else all_dates[:-7]
        month_dates = all_dates[-min(30, n_days):]
        month_comp = min(30, n_days // 2)
        month_recent = all_dates[-month_comp:]
        month_prior = all_dates[-(month_comp * 2):-month_comp] if n_days >= month_comp * 2 else all_dates[:-month_comp]
    else:
        # Short specific period (2-13 days): keep displayed metrics & charts strictly inside [sel_start, sel_end],
        # while pulling preceding history (up to 14d before sel_start) as the comparison baseline when available.
        today_dates = all_dates[-min(3, n_days):]
        week_dates = all_dates
        if hist_min < sel_start:
            pre_end = sel_start - pd.Timedelta(days=1)
            pre_start = max(hist_min, sel_start - pd.Timedelta(days=14))
            prior_14_dates = pd.date_range(pre_start, pre_end, freq="D")
        else:
            mid_pt = max(1, n_days // 2)
            prior_14_dates = all_dates[:mid_pt]
            week_dates = all_dates[mid_pt:] if n_days >= 4 else all_dates
        month_dates = all_dates
        month_recent = week_dates
        month_prior = prior_14_dates

    calc_dates = pd.date_range(min(all_dates[0], prior_14_dates[0], month_prior[0]), all_dates[-1], freq="D")

    df = non_brand_df.copy()
    if "clicks" not in df.columns:
        df["clicks"] = 0
    df["weighted_pos"] = df["position"] * df["impressions"]
    daily_topic = df.groupby(["topic", "date"], as_index=False).agg(
        clicks=("clicks", "sum"),
        impressions=("impressions", "sum"),
        weighted_pos=("weighted_pos", "sum"),
    )

    recent_df, prior_df, month_df = df[df["date"].isin(week_dates)], df[df["date"].isin(prior_14_dates)], df[df["date"].isin(month_dates)]
    top_q_map = recent_df.groupby(["topic", "query"], as_index=False)["impressions"].sum().sort_values("impressions", ascending=False).groupby("topic")["query"].apply(list).to_dict()
    lt_q_map = recent_df[recent_df["is_long_tail"]].groupby(["topic", "query"], as_index=False)["impressions"].sum().sort_values("impressions", ascending=False).groupby("topic")["query"].apply(list).to_dict()

    topic_q_imp_map = {}
    for t_name, grp in recent_df.groupby(["topic", "query"], as_index=False)["impressions"].sum().sort_values("impressions", ascending=False).groupby("topic"):
        topic_q_imp_map[t_name] = list(zip(grp["query"].tolist(), grp["impressions"].tolist()))

    pages_agg = recent_df.groupby(["topic", "norm_page", "path"], as_index=False).agg(
        page_clicks_7d=("clicks", "sum"),
        page_imp_7d=("impressions", "sum"),
        page_weighted_pos=("weighted_pos", "sum"),
        queries_on_page=("query", "nunique"),
    ).sort_values(["topic", "page_imp_7d"], ascending=[True, False])
    pages_agg["page_ctr_%"] = ((pages_agg["page_clicks_7d"] / np.maximum(pages_agg["page_imp_7d"], 1)) * 100).round(2)
    pages_agg["page_org_pos"] = (pages_agg["page_weighted_pos"] / np.maximum(pages_agg["page_imp_7d"], 1)).round(1)
    pages_agg["page_role"] = pages_agg["path"].apply(lambda p: classify_page_role(p, live_set))
    pages_agg["is_live_url"] = pages_agg["path"].isin(live_set)
    pages_agg["is_money_url"] = pages_agg["page_role"].isin(["Industry Page", "Team Solution Page", "Service Model Page", "Location Hub"])

    prior_pages_agg = prior_df.groupby(["topic", "norm_page"], as_index=False)["impressions"].sum().sort_values(["topic", "impressions"], ascending=[True, False])
    prior_page_map = prior_pages_agg.groupby("topic")["norm_page"].first().to_dict()

    top_page_map = pages_agg.groupby("topic")["norm_page"].first().to_dict()
    top_page_role_map = pages_agg.groupby("topic")["page_role"].first().to_dict()
    has_money_map = pages_agg.groupby("topic")["is_money_url"].any().to_dict()

    live_gsc_entries_by_topic, money_page_pos_by_topic = {}, {}
    for t_name, grp in pages_agg.groupby("topic"):
        live_rows = grp[grp["is_live_url"]]
        live_gsc_entries_by_topic[t_name] = list(zip(live_rows["norm_page"].tolist(), live_rows["page_org_pos"].tolist()))
        money_rows = grp[grp["is_money_url"]]
        if not money_rows.empty:
            money_page_pos_by_topic[t_name] = float(money_rows["page_org_pos"].min())

    topic_7d_totals = pages_agg.groupby("topic")["page_imp_7d"].transform("sum").replace(0, 1)
    pages_agg["share_ratio"] = pages_agg["page_imp_7d"] / topic_7d_totals
    significant_page_cnt_map = pages_agg[pages_agg["share_ratio"] >= 0.15].groupby("topic")["norm_page"].nunique().to_dict()
    page_cnt_map = pages_agg.groupby("topic")["norm_page"].nunique().to_dict()

    surge_results, decay_results = [], []

    for topic, group in daily_topic.groupby("topic"):
        if strict_b2b and not is_relevant_to_connext(topic, strict=True):
            continue

        series = group.set_index("date")["impressions"].reindex(calc_dates, fill_value=0)
        arr_today, arr_week, arr_prior14 = series.loc[today_dates].values, series.loc[week_dates].values, series.loc[prior_14_dates].values
        arr_m_rec, arr_m_base = series.loc[month_recent].values, series.loc[month_prior].values

        raw_m_prior = float(np.mean(arr_prior14))
        raw_m_mbase = float(np.mean(arr_m_base))
        m_today, m_week, m_prior = float(np.mean(arr_today)), float(np.mean(arr_week)), max(raw_m_prior, 1.0)
        m_mrec, m_mbase = float(np.mean(arr_m_rec)), max(raw_m_mbase, 1.0)

        rec_grp = group[group["date"].isin(week_dates)]
        pri_grp = group[group["date"].isin(prior_14_dates)]
        mon_grp = group[group["date"].isin(month_dates)]

        imp_7d = int(rec_grp["impressions"].sum())
        clicks_7d = int(rec_grp["clicks"].sum())
        real_ctr_7d = round((clicks_7d / max(imp_7d, 1)) * 100, 2)
        imp_30d = int(mon_grp["impressions"].sum())
        clicks_30d = int(mon_grp["clicks"].sum())
        real_ctr_30d = round((clicks_30d / max(imp_30d, 1)) * 100, 2)

        avg_pos_now = float(rec_grp["weighted_pos"].sum() / max(imp_7d, 1)) if imp_7d > 0 else 0.0
        avg_pos_prior = float(pri_grp["weighted_pos"].sum() / max(int(pri_grp["impressions"].sum()), 1)) if not pri_grp.empty else avg_pos_now
        rank_slip = round(avg_pos_now - avg_pos_prior, 1)

        lift_today = m_today / m_prior
        lift_week = m_week / m_prior
        drop_pct_7d = round((lift_week - 1.0) * 100, 1)

        # Weekend-safe 3-day spike check (avoids dropping valid spikes when the latest day is Sat/Sun)
        _t_tail_max = max(arr_today[-1], arr_today[-2]) if len(arr_today) >= 2 else arr_today[-1]
        is_today = bool(
            m_today >= min_daily_imp
            and lift_today >= (min_lift + 0.15)
            and (arr_today[-1] >= arr_today[0] or _t_tail_max > m_prior)
        )
        up_days = int(np.sum(np.diff(arr_week) > 0)) if len(arr_week) >= 2 else 0
        norm_slope_w = float(np.polyfit(np.arange(len(arr_week)), arr_week, 1)[0]) / max(m_week, 1.0) if len(arr_week) >= 2 else 0.0
        # Weekend-safe & step-change-safe weekly surge: scales cleanly if user picks a short custom window (<7d)
        days_above_base_w = int(np.sum(arr_week >= (m_prior * min_lift)))
        _eff_up_req = min(min_up_days, max(1, len(arr_week) - 1))
        _eff_above_req = min(max(4, min_up_days), max(2, len(arr_week) - 1)) if len(arr_week) >= 3 else max(1, len(arr_week))
        sustained_week_breakout = bool(
            days_above_base_w >= _eff_above_req
            and float(np.median(arr_week)) >= (m_prior * min_lift)
        )
        is_week = bool(
            m_week >= min_daily_imp
            and lift_week >= min_lift
            and ((up_days >= _eff_up_req and norm_slope_w >= min_norm_slope) or sustained_week_breakout)
        )
        lift_month = m_mrec / m_mbase
        norm_slope_m = float(np.polyfit(np.arange(len(arr_m_rec)), arr_m_rec, 1)[0]) / max(m_mrec, 1.0) if len(arr_m_rec) >= 2 else 0.0
        sustained_month_breakout = bool(
            lift_month >= max(1.35, min_lift)
            and float(np.median(arr_m_rec)) >= (m_mbase * 1.15)
        )
        # Allow flat-at-peak 7d momentum (lift_week >= 0.90) while excluding decaying topics (<= -22%)
        is_month = bool(
            m_mrec >= (min_daily_imp * 0.8)
            and lift_month >= max(1.25, min_lift - 0.15)
            and (norm_slope_m >= (min_norm_slope * 0.35) or sustained_month_breakout)
            and lift_week >= 0.90
        )

        is_decaying = (
            not (is_today or is_week)
            and m_prior >= max(min_daily_imp, 15)
            and (drop_pct_7d <= -22.0 or (not is_month and rank_slip >= 2.5 and avg_pos_prior <= 15.0 and drop_pct_7d <= 0))
        )
        if is_decaying:
            gsc_url_d = top_page_map.get(topic) or prior_page_map.get(topic, "")
            d_page_type = classify_page_role(url_to_path(gsc_url_d), live_set) if gsc_url_d else "Unknown"
            if avg_pos_now <= 0:
                d_rank_chg = "Lost"
            elif rank_slip > 0:
                d_rank_chg = f"▼ {rank_slip:.1f}"
            elif rank_slip < 0:
                d_rank_chg = f"▲ {abs(rank_slip):.1f}"
            else:
                d_rank_chg = "0.0"
            if d_page_type == "Archived / Historical URL":
                d_rec_act = "Verify 301 redirect → live Webflow page (old URL dropping)"
            elif avg_pos_prior <= 10.0:
                d_rec_act = "Update H1/H2s, refresh stats & add internal links"
            else:
                d_rec_act = "Expand page depth & add supporting blog links"
            decay_results.append({
                "Topic": topic,
                "Vertical": classify_sector(f"{topic} {gsc_url_d}"),
                "Page Type": d_page_type,
                "7d Impr.": imp_7d,
                "7d Clicks": clicks_7d,
                "Impr. Change": fmt_signed_pct(drop_pct_7d),
                "Prior Rank": f"#{avg_pos_prior:.1f}",
                "Current Rank": f"#{avg_pos_now:.1f}" if avg_pos_now > 0 else "Dropped",
                "Rank Change": d_rank_chg,
                "Affected Page": gsc_url_d,
                "Recommended Refresh": d_rec_act,
            })
            continue

        if imp_7d <= 0 or not (is_today or is_week or is_month):
            continue

        q_list = top_q_map.get(topic, [topic])
        lt_list = lt_q_map.get(topic, [])
        joined_q = ", ".join(q_list[:6])
        q_imp_pairs = topic_q_imp_map.get(topic, [(topic, imp_7d)])
        funnel, funnel_reason = classify_cluster_funnel(topic, q_imp_pairs, top_page_role_map.get(topic, ""))
        has_comm = bool(funnel == "BOFU — Ready to Buy")

        u_pages = int(page_cnt_map.get(topic, 1))
        sig_pages = int(significant_page_cnt_map.get(topic, 1))
        gsc_url = top_page_map.get(topic) or prior_page_map.get(topic, "")
        gsc_role = classify_page_role(url_to_path(gsc_url), live_set) if gsc_url else "Not Ranking"
        _t_sec = classify_sector(topic)
        if _t_sec != "General B2B Outsourcing & Staffing":
            sector = _t_sec
        else:
            _u_sec = classify_sector(gsc_url)
            if _u_sec != "General B2B Outsourcing & Staffing":
                sector = _u_sec
            else:
                _sec_w = {}
                for _q_txt, _q_imp in q_imp_pairs:
                    _qs = classify_sector(_q_txt)
                    _sec_w[_qs] = _sec_w.get(_qs, 0) + int(_q_imp)
                _tot_sw = sum(_sec_w.values()) or 1
                _best_qs, _best_qw = max(_sec_w.items(), key=lambda kv: kv[1])
                sector = _best_qs if (_best_qs != "General B2B Outsourcing & Staffing" and (_best_qw / _tot_sw) >= 0.45) else "General B2B Outsourcing & Staffing"
        site_chk = check_topic_against_sitemap(
            topic, joined_q, sector, live_set, live_df, live_vec, live_mat,
            gsc_live_entries=live_gsc_entries_by_topic.get(topic, []),
        )
        rec_lp = site_chk["best_money_url"]
        already_exists = site_chk["already_exists_in_sitemap"]

        if already_exists and has_money_map.get(topic, False) and "Blog" not in site_chk["closest_existing_role"]:
            cov_status = "Service Page Ranking"
        elif already_exists:
            cov_status = f"Covered ({site_chk['closest_existing_role']})"
        else:
            cov_status = "New Topic Gap"

        if has_comm and (avg_pos_now <= 0 or avg_pos_now > 5.0):
            action = "Launch Paid Ads"
        elif already_exists and 0 < avg_pos_now <= 3.5:
            action = "Defend Top 3 Rank"
        elif not already_exists:
            action = "Write New Page"
        else:
            action = "Update Existing Page"

        horizons_lbl = " | ".join([lbl for flag, lbl in [(is_today, "Today"), (is_week, "Week"), (is_month, "Month")] if flag])
        prio_score = min(100, int(
            (30 if funnel.startswith("BOFU") else (20 if funnel.startswith("MOFU") else 10))
            + min(30, int(np.log1p(imp_7d) * 4.5))
            + min(25, int(max(lift_today - 1.0, lift_week - 1.0, 0) * 18))
            + (15 if 4.0 <= avg_pos_now <= 15.0 else (10 if avg_pos_now > 15.0 else 5))
        ))

        surge_results.append({
            "topic": topic, "sector": sector, "funnel": funnel, "funnel_reason": funnel_reason,
            "priority_score": prio_score, "horizons": horizons_lbl,
            "is_today": is_today, "is_week": is_week, "is_month": is_month,
            "is_striking_distance": bool(4.0 <= avg_pos_now <= 15.0),
            "is_cannibalized": bool(sig_pages >= 2),
            "team_action": action,
            "growth_pct_3d": round(((m_today / raw_m_prior) - 1.0) * 100) if raw_m_prior > 0 else None,
            "growth_pct_week": round(((m_week / raw_m_prior) - 1.0) * 100) if raw_m_prior > 0 else None,
            "month_growth_pct": round(((m_mrec / raw_m_mbase) - 1.0) * 100) if raw_m_mbase > 0 else None,
            "impressions_7d": imp_7d, "clicks_7d": clicks_7d, "real_ctr_7d_%": real_ctr_7d,
            "impressions_30d": imp_30d, "clicks_30d": clicks_30d, "real_ctr_30d_%": real_ctr_30d,
            "sparkline_7d": [int(v) for v in arr_week],
            "connext_org_pos": round(avg_pos_now, 1), "google_rank_label": human_rank_label(avg_pos_now),
            "money_page_rank": money_page_pos_by_topic.get(topic, 0.0),
            "commercial_intent": has_comm, "coverage_status": cov_status,
            "already_exists_in_sitemap": already_exists,
            "closest_existing_url": site_chk["closest_existing_url"],
            "closest_existing_role": site_chk["closest_existing_role"],
            "closest_overlap_pct": site_chk["closest_overlap_pct"],
            "existing_sitemap_matches": site_chk["existing_sitemap_matches"],
            "ranking_pages_count": u_pages,
            "primary_page": gsc_url, "primary_page_role": gsc_role,
            "recommended_money_page": rec_lp, "best_money_role": site_chk["best_money_role"],
            "matching_money_pages": site_chk["top_money_pages"], "matching_content_pages": site_chk["top_content_pages"],
            "queries_list": q_list, "long_tail_list": lt_list,
            "total_queries": len(q_list), "long_tail_count": len(lt_list), "top_rising_queries": joined_q,
        })

    decay_df = pd.DataFrame(decay_results).sort_values("7d Impr.", ascending=False).reset_index(drop=True) if decay_results else pd.DataFrame()
    if not surge_results:
        return pd.DataFrame(), decay_df, daily_topic, pd.DataFrame(), pd.DataFrame(), all_dates

    trends_df = pd.DataFrame(surge_results).sort_values(["priority_score", "impressions_7d"], ascending=False).reset_index(drop=True)

    q_top_page_map = (
        recent_df.groupby(["query", "norm_page"], as_index=False)["impressions"].sum()
        .sort_values(["query", "impressions"], ascending=[True, False])
        .groupby("query")["norm_page"].first().to_dict()
    )
    q_recent = recent_df.groupby(["topic", "query", "is_long_tail", "is_ai_prompt"], as_index=False).agg(
        clicks_7d=("clicks", "sum"), imp_7d=("impressions", "sum"), weighted_pos=("weighted_pos", "sum")
    )
    q_recent["top_page"] = q_recent["query"].map(q_top_page_map).fillna("")

    q_mon_agg = month_df.groupby("query", as_index=False).agg(clicks_30d=("clicks", "sum"), imp_30d=("impressions", "sum"))
    q_merged = q_recent.merge(q_mon_agg, on="query", how="left").merge(prior_df.groupby("query", as_index=False).agg(imp_base14=("impressions", "sum")), on="query", how="left").fillna({"clicks_30d": 0, "imp_30d": 0, "imp_base14": 0})
    q_merged["clicks_30d"] = q_merged["clicks_30d"].astype(int)
    q_merged["imp_30d"] = q_merged["imp_30d"].astype(int)
    q_merged["real_ctr_30d_%"] = ((q_merged["clicks_30d"] / np.maximum(q_merged["imp_30d"], 1)) * 100).round(2)
    q_merged["daily_7d"] = (q_merged["imp_7d"] / max(len(week_dates), 1)).round(1)
    _q_base_d = q_merged["imp_base14"] / max(len(prior_14_dates), 1)
    q_merged["query_growth_pct"] = np.where(
        _q_base_d > 0,
        (((q_merged["daily_7d"] / np.maximum(_q_base_d, 1e-6)) - 1.0) * 100.0).round(0),
        np.nan,
    )
    q_merged["connext_org_pos"] = (q_merged["weighted_pos"] / np.maximum(q_merged["imp_7d"], 1)).round(1)
    q_merged["sector"] = q_merged.apply(lambda r: classify_sector(f"{r['query']} {r['top_page']}"), axis=1)
    q_merged["query_funnel"] = q_merged["query"].apply(lambda q: classify_single_query_funnel(q)[0])
    q_merged["is_commercial"] = q_merged["query_funnel"] == "BOFU — Ready to Buy"
    q_merged = q_merged.sort_values(["imp_7d", "imp_30d"], ascending=False)

    pages_merged = pages_agg[pages_agg["topic"].isin(trends_df["topic"])].copy()
    tot_map = trends_df.set_index("topic")["impressions_7d"].to_dict()
    pages_merged["topic_imp_share_%"] = ((pages_merged["page_imp_7d"] / pages_merged["topic"].map(tot_map).replace(0, 1)) * 100).round(1)
    daily_topic_scoped = daily_topic[(daily_topic["date"] >= all_dates[0]) & (daily_topic["date"] <= all_dates[-1])].copy()
    return trends_df, decay_df, daily_topic_scoped, q_merged, pages_merged, all_dates




# ==============================================================================
# DEEP AI OVERVIEW, NEW WEEKLY LONG-TAIL & QUERY FAN-OUT ENGINE (100% REAL GSC)
# ==============================================================================
def score_ai_overview_query(
    query: str,
    word_count: int,
    imp_recent: int,
    ctr_recent: float,
    avg_pos: float,
) -> tuple[int, str, str, str]:
    """Scores a real GSC query (0-100) for Google AI Overview / AI Mode likelihood & recommends the winning AEO format."""
    q = str(query or "").lower().strip()
    score = 10
    signals = []

    if word_count >= 9:
        score += 32
        signals.append(f"Deep Prompt ({word_count}w)")
    elif word_count >= 6:
        score += 24
        signals.append(f"Conversational ({word_count}w)")
    elif word_count >= 4:
        score += 14
        signals.append(f"Long-Tail ({word_count}w)")

    is_q = bool(AIO_QUESTION_RE.search(q))
    is_comp = bool(AIO_COMPARISON_RE.search(q))
    is_cost = bool(AIO_COST_RE.search(q))
    is_proc = bool(AIO_PROCESS_COMPLIANCE_RE.search(q))

    if is_q:
        score += 22
        signals.append("Question Syntax")
    if is_comp:
        score += 18
        signals.append("Comparison / Best-Of")
    if is_cost:
        score += 14
        signals.append("Cost / ROI")
    if is_proc:
        score += 14
        signals.append("Process / Compliance")

    if 0 < avg_pos <= 12.0 and imp_recent >= 10 and ctr_recent < 2.0:
        score += 18 if ctr_recent == 0.0 else 14
        signals.append("Low-CTR AIO Signal")

    score = min(100, score)

    if is_comp:
        category = "Comparison / Best-Of"
        rec_fmt = "Comparison Table + Pros/Cons Matrix + Verdict"
    elif is_cost:
        category = "Pricing, Cost & ROI"
        rec_fmt = "Transparent Cost Breakdown + ROI Calculator Link"
    elif is_q:
        category = "Direct Question"
        rec_fmt = "45-Word Direct Answer + FAQPage JSON-LD"
    elif is_proc:
        category = "Process & Compliance"
        rec_fmt = "Step-by-Step Checklist + Compliance Proof Block"
    elif word_count >= 5:
        category = "Conversational Long-Tail"
        rec_fmt = "Dedicated H2 Answer Section + Internal Link"
    else:
        category = "Core B2B Query"
        rec_fmt = "Entity Summary + Supporting FAQ Block"

    return score, category, " • ".join(signals[:4]) if signals else "Standard Search", rec_fmt


@st.cache_data(show_spinner=False)
def analyze_ai_overview_and_new_queries(
    raw_b2b_df: pd.DataFrame,
    live_paths_tuple: tuple[str, ...],
    new_window_days: int = 7,
) -> tuple[pd.DataFrame, dict]:
    """
    Mines ALL non-branded B2B queries from live GSC (including emerging long-tail prompts outside top-2500 clusters)
    to isolate brand-new weekly queries (0 prior impressions in earlier GSC history) vs. old recurring queries.
    """
    meta = {"new_start": "", "new_end": "", "prior_days": 0, "total_recent_queries": 0, "brand_new_count": 0}
    if raw_b2b_df is None or raw_b2b_df.empty:
        return pd.DataFrame(), meta

    nb = raw_b2b_df[~raw_b2b_df["is_branded"]].copy()
    if nb.empty:
        return pd.DataFrame(), meta

    all_dates = pd.date_range(nb["date"].min(), nb["date"].max(), freq="D")
    n_days = len(all_dates)
    eff_win = min(int(new_window_days), max(3, n_days - 7)) if n_days > 7 else max(1, n_days // 2)
    new_dates = all_dates[-eff_win:]
    prior_dates = all_dates[:-eff_win]

    meta["new_start"] = new_dates.min().strftime("%b %d")
    meta["new_end"] = new_dates.max().strftime("%b %d, %Y")
    meta["prior_days"] = len(prior_dates)
    meta["eff_win"] = int(eff_win)

    live_set_local = set(live_paths_tuple)
    nb["norm_page"] = nb["page"].apply(normalize_url)
    nb["wpos"] = nb["position"] * nb["impressions"]

    first_seen_map = nb.groupby("query")["date"].min().dt.strftime("%Y-%m-%d").to_dict()

    rec_nb = nb[nb["date"].isin(new_dates)]
    if rec_nb.empty:
        return pd.DataFrame(), meta

    pri_nb = nb[nb["date"].isin(prior_dates)]

    top_page_map = (
        rec_nb.groupby(["query", "norm_page"], as_index=False)["impressions"].sum()
        .sort_values(["query", "impressions"], ascending=[True, False])
        .groupby("query")["norm_page"].first().to_dict()
    )

    rec_agg = rec_nb.groupby("query", as_index=False).agg(
        recent_impr=("impressions", "sum"),
        recent_clicks=("clicks", "sum"),
        wpos=("wpos", "sum"),
        days_active=("date", "nunique"),
    )
    rec_agg["avg_pos"] = (rec_agg["wpos"] / np.maximum(rec_agg["recent_impr"], 1)).round(1)
    rec_agg["ctr_%"] = ((rec_agg["recent_clicks"] / np.maximum(rec_agg["recent_impr"], 1)) * 100).round(2)

    if not pri_nb.empty:
        pri_agg = pri_nb.groupby("query", as_index=False).agg(
            prior_impr=("impressions", "sum"),
            prior_days_seen=("date", "nunique"),
        )
        merged = rec_agg.merge(pri_agg, on="query", how="left").fillna({"prior_impr": 0, "prior_days_seen": 0})
    else:
        merged = rec_agg.copy()
        merged["prior_impr"] = 0
        merged["prior_days_seen"] = 0

    merged["prior_impr"] = merged["prior_impr"].astype(int)
    merged["prior_days_seen"] = merged["prior_days_seen"].astype(int)
    merged["word_count"] = merged["query"].str.split().str.len().astype(int)
    merged["first_seen"] = merged["query"].map(first_seen_map).fillna(new_dates.min().strftime("%Y-%m-%d"))
    merged["top_page"] = merged["query"].map(top_page_map).fillna("")
    merged["page_role"] = merged["top_page"].apply(lambda u: classify_page_role(url_to_path(u), live_set_local) if u else "Unknown")
    merged["vertical"] = merged.apply(lambda r: classify_sector(f"{r['query']} {r['top_page']}"), axis=1)

    prior_len = max(len(prior_dates), 1)
    rec_daily = merged["recent_impr"] / max(eff_win, 1)
    pri_daily = merged["prior_impr"] / prior_len
    merged["lift_vs_prior"] = np.where(merged["prior_impr"] == 0, 999.0, (rec_daily / np.maximum(pri_daily, 0.05)).round(2))

    def _novelty_label(row):
        if int(row["prior_impr"]) == 0:
            return "Brand-New (0 Prior)"
        if float(row["lift_vs_prior"]) >= 3.0 and int(row["prior_impr"]) <= 30:
            return "Weekly Breakout"
        return "Old / Recurring"

    merged["novelty"] = merged.apply(_novelty_label, axis=1)
    merged["is_synthetic_prompt"] = merged["query"].apply(is_synthetic_bot_prompt)
    merged["is_brand_new"] = merged["prior_impr"] == 0
    merged["is_zero_click_aio"] = (merged["avg_pos"] > 0) & (merged["avg_pos"] <= 12.0) & (merged["recent_impr"] >= 10) & (merged["ctr_%"] < 2.0)

    funnels = merged["query"].apply(classify_single_query_funnel)
    merged["funnel"] = [f[0] for f in funnels]
    merged["funnel_reason"] = [f[1] for f in funnels]

    aio_eval = [
        score_ai_overview_query(q, wc, imp, ctr, pos)
        for q, wc, imp, ctr, pos in zip(
            merged["query"], merged["word_count"], merged["recent_impr"], merged["ctr_%"], merged["avg_pos"]
        )
    ]
    merged["aio_score"] = [a[0] for a in aio_eval]
    merged["ai_pattern"] = [a[1] for a in aio_eval]
    merged["aio_signals"] = [a[2] for a in aio_eval]
    merged["rec_ai_format"] = [a[3] for a in aio_eval]
    merged["rank_label"] = merged["avg_pos"].apply(human_rank_label)

    meta["total_recent_queries"] = len(merged)
    meta["brand_new_count"] = int(merged["is_brand_new"].sum())

    out = merged.sort_values(["is_brand_new", "aio_score", "recent_impr"], ascending=[False, False, False]).reset_index(drop=True)
    return out, meta


def cluster_ai_topics_weekly(
    filtered_ai_df: pd.DataFrame,
    live_set: set[str],
    live_df: pd.DataFrame,
    live_vec: TfidfVectorizer,
    live_mat,
    distance_threshold: float = 0.60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Groups filtered weekly AI / long-tail queries into AI Topic Groups & computes Query Fan-Out coverage."""
    if filtered_ai_df is None or filtered_ai_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = filtered_ai_df.head(1500).copy().reset_index(drop=True)
    if len(work) < 2:
        work["ai_topic"] = work["query"]
    else:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000, token_pattern=r"(?u)\b\w+\b")
        mat = vec.fit_transform(work["query"])
        valid_mask = np.asarray(mat.getnnz(axis=1)).ravel() > 0
        c_ids = np.arange(-1, -len(work) - 1, -1, dtype=int)
        if int(np.sum(valid_mask)) >= 2:
            dist = cosine_distances(mat[valid_mask]).astype(np.float32)
            dist = np.clip(dist, 0.0, 2.0)
            np.fill_diagonal(dist, 0.0)
            c_ids[valid_mask] = AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=distance_threshold
            ).fit_predict(dist)
        work["cluster_id"] = c_ids
        rep_names = work.sort_values(["recent_impr", "aio_score"], ascending=[False, False]).groupby("cluster_id")["query"].first().to_dict()
        work["ai_topic"] = work["cluster_id"].map(rep_names)

    all_fanout_angles = {"Direct Question", "Comparison / Best-Of", "Pricing, Cost & ROI", "Process & Compliance"}
    group_rows = []
    for ai_t, grp in work.groupby("ai_topic"):
        grp_s = grp.sort_values(["is_brand_new", "recent_impr", "aio_score"], ascending=[False, False, False])
        tot_impr = int(grp_s["recent_impr"].sum())
        tot_clicks = int(grp_s["recent_clicks"].sum())
        ctr_val = round((tot_clicks / max(tot_impr, 1)) * 100, 2)
        wpos = float((grp_s["avg_pos"] * grp_s["recent_impr"]).sum() / max(tot_impr, 1))
        avg_aio = int(round(float(grp_s["aio_score"].mean())))
        avg_wc = round(float(grp_s["word_count"].mean()), 1)
        new_q_cnt = int(grp_s["is_brand_new"].sum())
        zc_cnt = int(grp_s["is_zero_click_aio"].sum())
        top_qs = grp_s["query"].tolist()
        joined_qs = " | ".join(top_qs[:5])
        top_page = grp_s["top_page"].iloc[0]
        sector = grp_s["vertical"].value_counts().index[0]
        q_pairs = list(zip(grp_s["query"].tolist(), grp_s["recent_impr"].tolist()))
        funnel, _ = classify_cluster_funnel(ai_t, q_pairs, grp_s["page_role"].iloc[0])

        present_angles = set(grp_s["ai_pattern"].tolist()) & all_fanout_angles
        missing_angles = sorted(all_fanout_angles - present_angles)

        site_chk = check_topic_against_sitemap(ai_t, " ".join(top_qs[:6]), sector, live_set, live_df, live_vec, live_mat)
        if not site_chk["already_exists_in_sitemap"]:
            cov_lbl = "New AI Content Gap"
            rec_act = "Write Dedicated AEO Guide + FAQ Schema"
        elif zc_cnt > 0 or (0 < wpos <= 12.0 and ctr_val < 2.0):
            cov_lbl = f"AIO Click Defense ({site_chk['closest_existing_role']})"
            rec_act = "Add 45-Word Answer Block + Comparison Table"
        else:
            cov_lbl = f"Expand ({site_chk['closest_existing_role']})"
            rec_act = "Add New Weekly Q&A Subheadings + FAQPage Schema"

        group_rows.append({
            "AI Topic Group": ai_t,
            "Vertical": sector,
            "Funnel": funnel,
            "Brand-New Queries": new_q_cnt,
            "Total AI Queries": len(grp_s),
            "Avg AIO Score": avg_aio,
            "Avg Words": avg_wc,
            "Recent Impr.": tot_impr,
            "Recent Clicks": tot_clicks,
            "CTR (%)": ctr_val,
            "Avg Rank": human_rank_label(wpos),
            "Zero-Click Risk": zc_cnt,
            "Coverage": cov_lbl,
            "Recommended AI Action": rec_act,
            "Fan-Out Angles Present": ", ".join(sorted(present_angles)) if present_angles else "Conversational Long-Tail",
            "Missing Fan-Out Gaps": ", ".join(missing_angles[:3]) if missing_angles else "Full Fan-Out Covered",
            "Top New Prompts & Questions": joined_qs,
            "Closest Existing URL": site_chk["closest_existing_url"],
            "Target Service Page": site_chk["best_money_url"],
            "_queries_list": top_qs,
            "_top_page": top_page,
        })

    groups_df = pd.DataFrame(group_rows).sort_values(["Brand-New Queries", "Avg AIO Score", "Recent Impr."], ascending=[False, False, False]).reset_index(drop=True)
    return groups_df, work


def _clean_topic_subject(topic: str) -> str:
    t = str(topic or "").strip().rstrip("?!. ")
    subj = re.sub(
        r"^(?:what\s+trends\s+are\s+shaping\s+the\s+future\s+of|what\s+is\s+the\s+best|what\s+are\s+the\s+best|"
        r"what\s+is|what\s+are|what's\s+the\s+best|how\s+to\s+choose|how\s+to\s+find|how\s+to|how\s+do\s+companies|"
        r"how\s+does|why\s+outsource|why\s+do|which\s+companies\s+offer|which|are\s+there\s+risks\s+in\s+relying\s+on|can\s+you)\s+",
        "",
        t,
        flags=re.I,
    ).strip(" ?!.,:-")
    return subj if len(subj) >= 4 else t


def build_local_aeo_blueprint(topic: str, sector: str, funnel: str, queries_list: list[str], target_service_url: str, missing_gaps: str) -> str:
    """Instant $0 AEO & Query Fan-Out Blueprint built strictly from real weekly GSC questions (clean grammar)."""
    clean_subj = _clean_topic_subject(topic)
    subj_title = clean_subj.title()
    top_qs = [q.strip().rstrip("?") for q in queries_list[:8] if q.strip()]
    h2_lines = "\n".join(
        f"  - H2: **{q[0].upper() + q[1:] + ('?' if AIO_QUESTION_RE.search(q) else '')}**"
        for q in top_qs[:6]
    )
    gap_list = [g.strip() for g in str(missing_gaps).split(",") if g.strip() and g.strip() != "Full Fan-Out Covered"]
    fanout_prompts = []
    if "Pricing, Cost & ROI" in gap_list:
        fanout_prompts.append(f"How much does {clean_subj} cost compared to US in-house hiring?")
    if "Comparison / Best-Of" in gap_list:
        fanout_prompts.append(f"Co-managed {clean_subj} vs. traditional BPO outsourcing: what is the difference?")
    if "Process & Compliance" in gap_list:
        fanout_prompts.append(f"How does Connext Global handle onboarding, SOC 2 / HIPAA compliance, and retention for {clean_subj}?")
    if "Direct Question" in gap_list or not fanout_prompts:
        fanout_prompts.append(f"What results and timeline should US businesses expect when scaling {clean_subj}?")
    fanout_md = "\n".join(f"  - `{fp}`" for fp in fanout_prompts)

    return f"""#### :material/auto_stories: Instant AI Overview & Query Fan-Out Blueprint
- **Focus Subject:** **{subj_title}** ({sector} • {funnel})
- **45-Word Citation-Ready Opening Block (Place Directly Under H1):**
  > **For {clean_subj}**, US companies increasingly choose co-managed offshore and nearshore teams built around their existing workflows, tools, and compliance standards. With Connext Global, organizations lower staffing overhead while keeping full operational control over hiring, training, and daily KPIs—backed by local HR, IT, and retention support.
- **Real Weekly GSC Questions & Long-Tail H2s to Answer Directly:**
{h2_lines}
- **Recommended Query Fan-Out Sub-Questions (Capture AI Mode Follow-Ups):**
{fanout_md}
- **Commercial Conversion Link:** Anchor `{clean_subj}` inside the first 250 words pointing to `{target_service_url}`."""


def resolve_gemini_api_key() -> tuple[str, str]:
    """Detects Google AI Studio / Gemini API key across common Streamlit Secrets layouts."""
    for section in ("gemini", "google_ai_studio", "ai_studio", "google"):
        try:
            if section in st.secrets:
                sec_obj = st.secrets[section]
                if hasattr(sec_obj, "get"):
                    for sub_k in ("api_key", "GEMINI_API_KEY", "GOOGLE_API_KEY", "key"):
                        val = str(sec_obj.get(sub_k, "")).strip()
                        if val:
                            return val, f"[{section}].{sub_k}"
        except Exception:
            continue
    for flat_k in (
        "GEMINI_API_KEY", "GOOGLE_AI_STUDIO_API_KEY", "GOOGLE_API_KEY",
        "gemini_api_key", "google_ai_studio_api_key", "google_api_key", "AI_STUDIO_API_KEY",
    ):
        try:
            val = str(st.secrets.get(flat_k, "")).strip()
            if val:
                return val, flat_k
        except Exception:
            continue
    return "", ""


@st.cache_data(ttl=86400, show_spinner=False)
def _discover_gemini_models(clean_key: str, mode: str = "balanced") -> list[str]:
    """Selects up-to-date Dec 2026 Gemini models (Gemini 4 Hydrogen, 3.8 Flash, 3.5 Flash-Lite)."""
    if mode == "fast":
        preferred = [
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
        ]
    else:
        preferred = [
            "gemini-4-hydrogen",
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
            "gemini-4-neon",
        ]
    try:
        list_url = f"https://generativelanguage.googleapis.com/v1beta/models?key={urllib.parse.quote(clean_key, safe='')}"
        with urllib.request.urlopen(urllib.request.Request(list_url, headers={"User-Agent": "ConnextTrendRadar/5.0"}), timeout=8) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
        active = [
            str(m.get("name", "")).replace("models/", "")
            for m in models_data.get("models", [])
            if "generateContent" in (m.get("supportedGenerationMethods") or [])
        ]
        pref_found = [m for m in preferred if m in active]
        other_found = [
            m for m in active
            if m not in pref_found
            and any(k in m.lower() for k in ("hydrogen", "flash", "neon", "carbon"))
            and not any(skip in m.lower() for skip in ("live", "tts", "image", "omni", "transcribe", "translate", "embedding", "2.0", "argon"))
        ]
        if pref_found or other_found:
            return pref_found + other_found[:5]
    except Exception:
        pass
    return preferred


def _parse_json_from_llm(raw_text: str):
    """Safely extracts JSON object or array from a Gemini response even if wrapped in code fences."""
    if not raw_text:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.I | re.S).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        m = re.search(r"([\[{].*[\]}])", cleaned, flags=re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except Exception:
                return None
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def query_gemini_deep_ai(
    prompt: str,
    api_key: str,
    mode: str = "balanced",
    response_mime_type: str | None = None,
) -> tuple[str | None, str]:
    """Queries Gemini 4 Hydrogen / 3.8 Flash / 3.5 Flash-Lite via REST (urllib only) — cached 24h."""
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return None, "No Gemini API key provided."

    candidates = _discover_gemini_models(clean_key, mode=mode)
    payload: dict = {"contents": [{"parts": [{"text": prompt}]}]}
    if response_mime_type:
        payload["generationConfig"] = {"responseMimeType": response_mime_type}
    body_bytes = json.dumps(payload).encode("utf-8")

    last_err = "Could not connect to Gemini API."
    for model_id in candidates[:6]:
        try:
            gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model_id, safe='')}:generateContent?key={urllib.parse.quote(clean_key, safe='')}"
            req = urllib.request.Request(
                gen_url,
                data=body_bytes,
                headers={"Content-Type": "application/json", "User-Agent": "ConnextTrendRadar/5.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
            cands = res_json.get("candidates") or []
            if cands:
                parts = (cands[0].get("content") or {}).get("parts") or []
                txt = "".join(str(p.get("text", "")) for p in parts).strip()
                if txt:
                    return txt, model_id
        except Exception as exc:
            last_err = str(exc)
            continue

    return None, f"Gemini API Error: {last_err}"


@st.cache_data(ttl=86400, show_spinner=False)
def query_gemini_grounded_aio(buyer_query: str, api_key: str) -> dict:
    """
    Runs Gemini with live Google Search Grounding (`tools: [{"google_search": {}}]`) to reveal:
    1) Exact live webSearchQueries Google's AI executed (real Query Fan-Out)
    2) Verified groundingChunks sources & whether connextglobal.com was cited
    3) The grounded AI answer + a concrete action gap analysis.
    """
    clean_key = str(api_key or "").strip()
    if not clean_key:
        return {"error": "No Gemini API key provided."}

    prompt = (
        f"Answer this US B2B buyer search query clearly, neutrally, and concisely in 3-5 sentences "
        f"using up-to-date Google Search results: '{buyer_query}'. "
        f"Include key cost/timeline/model nuances that B2B buyers care about."
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "tools": [{"google_search": {}}],
    }
    body_bytes = json.dumps(payload).encode("utf-8")
    candidates = _discover_gemini_models(clean_key, mode="balanced")

    last_err = "Could not run Google Search grounding."
    for model_id in candidates[:5]:
        try:
            gen_url = f"https://generativelanguage.googleapis.com/v1beta/models/{urllib.parse.quote(model_id, safe='')}:generateContent?key={urllib.parse.quote(clean_key, safe='')}"
            req = urllib.request.Request(
                gen_url,
                data=body_bytes,
                headers={"Content-Type": "application/json", "User-Agent": "ConnextTrendRadar/5.0"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=35) as resp:
                res_json = json.loads(resp.read().decode("utf-8"))
            cands = res_json.get("candidates") or []
            if not cands:
                continue
            cand0 = cands[0]
            parts = (cand0.get("content") or {}).get("parts") or []
            answer_txt = "".join(str(p.get("text", "")) for p in parts).strip()
            gmeta = cand0.get("groundingMetadata") or {}
            fanout_queries = [str(q).strip() for q in (gmeta.get("webSearchQueries") or []) if str(q).strip()]
            chunks = gmeta.get("groundingChunks") or []
            sources = []
            connext_cited = False
            seen_u = set()
            for ch in chunks:
                web = ch.get("web") or {}
                uri = str(web.get("uri") or "").strip()
                title = str(web.get("title") or "").strip()
                host = urlparse(uri).netloc.replace("www.", "").lower() if uri else ""
                if not uri or uri in seen_u:
                    continue
                seen_u.add(uri)
                is_cnxt = (
                    "connextglobal.com" in host
                    or "connextglobal.com" in title.lower()
                    or "connext global" in title.lower()
                )
                if is_cnxt:
                    connext_cited = True
                sources.append({
                    "Source Title / Domain": title or host or "Web Source",
                    "Connext?": "Yes (Cited)" if is_cnxt else "External / Rival",
                    "Source Link": uri,
                })
            if answer_txt:
                return {
                    "query": buyer_query,
                    "model": model_id,
                    "answer": answer_txt,
                    "fanout_queries": fanout_queries,
                    "sources": sources,
                    "connext_cited": connext_cited,
                }
        except Exception as exc:
            last_err = str(exc)
            continue
    return {"error": f"Grounded AI Search Error: {last_err}"}


@st.cache_data(ttl=86400, show_spinner=False)
def ai_classify_weekly_queries_json(queries_tuple: tuple[str, ...], api_key: str) -> tuple[pd.DataFrame, str]:
    """Uses Gemini 3.5 Flash-Lite in structured JSON mode to audit weekly new queries for hidden noise & B2B intent."""
    if not queries_tuple:
        return pd.DataFrame(), "No queries to audit."
    prompt = f"""You are a B2B SEO & Paid Search Auditor for Connext Global Solutions (US-focused offshore/nearshore staffing & BPO in Philippines, Colombia, Mexico, India across Healthcare RCM, Finance/Accounting, IT/AI, CX, Back Office, Insurance, Real Estate, Legal).

Audit each real Google Search Console query below and return a strict JSON array of objects with these exact keys:
- "query": exact input query string
- "verdict": one of "True B2B Buyer", "B2B Research / AEO", or "Hidden Noise / Job-Seeker"
- "aio_trigger": one of "High", "Medium", or "Low"
- "action": concise <=12 word recommended SEO/AEO/Ads action

Queries:
{json.dumps(list(queries_tuple[:40]), indent=2)}"""

    raw_txt, mod_id = query_gemini_deep_ai(prompt, api_key, mode="fast", response_mime_type="application/json")
    if not raw_txt:
        return pd.DataFrame(), mod_id
    parsed = _parse_json_from_llm(raw_txt)
    if not isinstance(parsed, list):
        return pd.DataFrame(), f"Could not parse structured JSON from {mod_id}."
    clean_rows = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        clean_rows.append({
            "Query": str(item.get("query", "")).strip(),
            "AI B2B Verdict": str(item.get("verdict", "")).strip(),
            "AI Overview Trigger": str(item.get("aio_trigger", "")).strip(),
            "Recommended Action": str(item.get("action", "")).strip(),
        })
    return pd.DataFrame(clean_rows), f"Audited {len(clean_rows)} new weekly queries via {mod_id} (cached 24h)"


@st.cache_data(ttl=86400, show_spinner=False)
def generate_gemini_rsa_json(topic: str, sector: str, funnel: str, kws_tuple: tuple[str, ...], target_url: str, api_key: str) -> tuple[dict | None, str]:
    """Generates strictly character-validated Google/Bing RSA copy & topic-specific B2B negatives via Gemini JSON mode."""
    prompt = f"""You are a Senior B2B Google Ads Copywriter for Connext Global Solutions (US co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Build a high-converting Responsive Search Ad (RSA) package for this topic:
- Topic: {topic}
- Vertical: {sector}
- Funnel: {funnel}
- Top Real GSC Keywords: {json.dumps(list(kws_tuple[:10]))}
- Landing Page: {target_url}

Return ONLY valid JSON with these exact keys:
{{
  "headlines": ["10 unique B2B headlines, STRICTLY <= 30 characters each, no exclamation marks"],
  "descriptions": ["4 persuasive B2B descriptions, STRICTLY <= 90 characters each"],
  "sitelinks": [{{"title": "<= 25 chars", "desc": "<= 35 chars"}}],
  "negative_keywords": ["15 topic-specific non-B2B / job-seeker / free-tool negative keywords to exclude"]
}}"""
    raw_txt, mod_id = query_gemini_deep_ai(prompt, api_key, mode="balanced", response_mime_type="application/json")
    if not raw_txt:
        return None, mod_id
    parsed = _parse_json_from_llm(raw_txt)
    if not isinstance(parsed, dict):
        return None, f"Could not parse RSA JSON from {mod_id}."
    headlines = [str(h).strip() for h in (parsed.get("headlines") or []) if 3 <= len(str(h).strip()) <= 30][:12]
    descriptions = [str(d).strip() for d in (parsed.get("descriptions") or []) if 10 <= len(str(d).strip()) <= 90][:4]
    sitelinks = [
        {"Title": str(s.get("title", "")).strip()[:25], "Description": str(s.get("desc", "")).strip()[:35]}
        for s in (parsed.get("sitelinks") or [])
        if isinstance(s, dict) and s.get("title")
    ][:4]
    negs = [str(n).strip().lower() for n in (parsed.get("negative_keywords") or []) if str(n).strip()][:20]
    return {"headlines": headlines, "descriptions": descriptions, "sitelinks": sitelinks, "negative_keywords": negs}, mod_id


@st.cache_data(ttl=604800, show_spinner=False)
def verify_live_ai_overviews_serpapi(api_key: str, queries_tuple: tuple[str, ...]) -> tuple[pd.DataFrame, str]:
    """On-demand verification of live US Google AI Overviews for brand-new weekly queries (cached 7 days)."""
    rows, errors = [], []
    credits = 0

    def check_one(q: str) -> dict:
        data = _serpapi_get({"engine": "google", "q": q, "location": "United States", "hl": "en", "gl": "us", "num": 10}, api_key)
        if "error" in data:
            raise RuntimeError(data["error"])
        aio = data.get("ai_overview") or {}
        has_aio = bool(aio)
        if has_aio and not aio.get("references") and aio.get("serpapi_link"):
            try:
                sep = "&" if "?" in aio["serpapi_link"] else "?"
                full_u = f"{aio['serpapi_link']}{sep}api_key={urllib.parse.quote(api_key, safe='')}"
                with urllib.request.urlopen(urllib.request.Request(full_u, headers={"User-Agent": "ConnextTrendRadar/4.5"}), timeout=15) as r_full:
                    full_d = json.loads(r_full.read().decode("utf-8"))
                aio = full_d.get("ai_overview") or aio
            except Exception:
                pass
        refs = aio.get("references") or []
        cited_domains = []
        connext_cited = False
        for ref in refs:
            link = str(ref.get("link") or "")
            if link:
                host = urlparse(link).netloc.replace("www.", "").lower()
                if host and host not in cited_domains:
                    cited_domains.append(host)
                if host == "connextglobal.com" or host.endswith(".connextglobal.com"):
                    connext_cited = True
        snippet = ""
        if isinstance(aio.get("snippet"), str):
            snippet = aio["snippet"][:220]
        elif isinstance(aio.get("text_blocks"), list):
            snippet = " ".join(str(tb.get("snippet", "")) for tb in aio["text_blocks"] if isinstance(tb, dict) and tb.get("snippet"))[:220]
        return {
            "New Weekly Query": q,
            "AI Overview Live?": "Yes — AIO Triggered" if has_aio else "No AIO Shown",
            "Connext Cited?": "Yes (Cited)" if connext_cited else ("Omitted" if has_aio else "—"),
            "Domains Cited by Google AI": ", ".join(cited_domains[:4]) if cited_domains else ("Summary Only" if has_aio else "—"),
            "AI Answer Preview": snippet or "—",
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(check_one, q): q for q in queries_tuple[:5]}
        for fut in concurrent.futures.as_completed(futs):
            credits += 1
            try:
                rows.append(fut.result())
            except Exception as exc:
                errors.append(str(exc))

    df_out = pd.DataFrame(rows)
    if errors and df_out.empty:
        return df_out, f"SerpApi Error: {errors[0]}"
    return df_out, f"Verified {len(df_out)} new weekly queries on live US Google ({credits} SerpApi credits • cached 7 days)"


def build_internal_linking_plan(trends_df: pd.DataFrame, all_pages_gsc_df: pd.DataFrame, all_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Maps live Editorial Blogs (both /blog/ and root-level) -> verified Commercial Service Pages using 30d source impressions."""
    if trends_df is None or trends_df.empty:
        return pd.DataFrame()
    if not all_pages_gsc_df.empty and len(all_dates) > 0:
        month_dates = all_dates[-min(30, len(all_dates)):]
        page_imp_map = all_pages_gsc_df[all_pages_gsc_df["date"].isin(month_dates)].groupby("norm_page")["impressions"].sum().to_dict()
    else:
        page_imp_map = {}

    links = []
    for _, r in trends_df.iterrows():
        target_money = r["recommended_money_page"]
        m_pos = float(r.get("money_page_rank", 0.0))
        if not target_money or (0 < m_pos <= 3.0):
            continue
        candidate_blogs = list(r["matching_content_pages"][:3])
        if "Blog" in r["primary_page_role"] and r["primary_page"]:
            candidate_blogs.insert(0, {"full_url": r["primary_page"], "role": r["primary_page_role"]})
        for c_page in candidate_blogs:
            src_url = c_page["full_url"]
            if src_url == target_money:
                continue
            links.append({
                "Source Blog Post (Edit This Post)": src_url,
                "Source Type": c_page["role"],
                "Source 30d Impr.": int(page_imp_map.get(src_url, 0)),
                "Anchor Text to Add": r["topic"],
                "Target Service / Industry Page": target_money,
                "Target Page Type": r["best_money_role"],
                "Service Page Rank": human_rank_label(m_pos),
                "Vertical": r["sector"],
            })
    if not links:
        return pd.DataFrame()
    return pd.DataFrame(links).drop_duplicates(subset=["Source Blog Post (Edit This Post)", "Target Service / Industry Page"]).sort_values("Source 30d Impr.", ascending=False).reset_index(drop=True)


# ==============================================================================
# PAGE 1 INTERNAL LINK HUBS (#1–#10) & DATE-FILTERED STRATEGY / REPORT ENGINES
# ==============================================================================
def build_page1_internal_link_hubs(
    raw_b2b_df: pd.DataFrame,
    live_set: set[str],
    lookback_days: int = 30,
    max_pos: float = 10.0,
    include_branded: bool = False,
) -> pd.DataFrame:
    """
    Identifies live connextglobal.com pages ranking on Google Page 1 (Organic Position <= max_pos)
    so writers can link TO high-authority commercial pages and FROM Page 1 editorial hubs for new blogs & pages.
    """
    if raw_b2b_df is None or raw_b2b_df.empty:
        return pd.DataFrame()
    df = raw_b2b_df if include_branded else raw_b2b_df[~raw_b2b_df["is_branded"]]
    if not df.empty:
        df = df[~df["query"].apply(is_synthetic_bot_prompt)]
    if df.empty:
        return pd.DataFrame()

    max_dt = df["date"].max()
    cut_dt = max_dt - pd.Timedelta(days=max(int(lookback_days) - 1, 0))
    win_df = df[df["date"] >= cut_dt].copy()
    if win_df.empty:
        return pd.DataFrame()

    win_df["norm_page"] = win_df["page"].apply(normalize_url)
    win_df["path"] = win_df["norm_page"].apply(url_to_path)
    win_df = win_df[win_df["path"].isin(live_set)].copy()
    if win_df.empty:
        return pd.DataFrame()

    win_df["page_role"] = win_df["path"].apply(lambda p: classify_page_role(p, live_set))
    win_df = win_df[~win_df["page_role"].isin({"Homepage", "Utility / Brand Page", "Archived / Historical URL"})].copy()
    if win_df.empty:
        return pd.DataFrame()

    win_df["wpos"] = win_df["position"] * win_df["impressions"]

    # Per-URL, per-query aggregation to isolate Page 1 queries and cleanest anchor text
    pq = win_df.groupby(["norm_page", "path", "page_role", "query"], as_index=False).agg(
        q_impr=("impressions", "sum"),
        q_clicks=("clicks", "sum"),
        q_wpos=("wpos", "sum"),
    )
    pq["q_pos"] = pq["q_wpos"] / np.maximum(pq["q_impr"], 1)

    page_agg = pq.groupby(["norm_page", "path", "page_role"], as_index=False).agg(
        impressions=("q_impr", "sum"),
        clicks=("q_clicks", "sum"),
        wpos=("q_wpos", "sum"),
        total_queries=("query", "nunique"),
    )
    page_agg["avg_pos"] = (page_agg["wpos"] / np.maximum(page_agg["impressions"], 1)).round(1)
    page_agg = page_agg[(page_agg["avg_pos"] > 0) & (page_agg["avg_pos"] <= float(max_pos))].copy()
    if page_agg.empty:
        return pd.DataFrame()

    p1_pq = pq[pq["q_pos"] <= 10.0].sort_values(["norm_page", "q_impr"], ascending=[True, False])
    p1_q_cnt_map = p1_pq.groupby("norm_page")["query"].nunique().to_dict()
    p1_top_qs_map = p1_pq.groupby("norm_page")["query"].apply(lambda s: s.tolist()[:6]).to_dict()
    all_top_qs_map = pq.sort_values(["norm_page", "q_impr"], ascending=[True, False]).groupby("norm_page")["query"].apply(lambda s: s.tolist()[:5]).to_dict()

    commercial_roles = {"Industry Page", "Team Solution Page", "Service Model Page", "Location Hub", "Interactive Tool"}
    rows = []
    for _, r in page_agg.iterrows():
        u = r["norm_page"]
        p_role = r["page_role"]
        impr = int(r["impressions"])
        clks = int(r["clicks"])
        ctr = round((clks / max(impr, 1)) * 100, 2)
        pos = float(r["avg_pos"])
        p1_qs = p1_top_qs_map.get(u) or all_top_qs_map.get(u) or []
        p1_cnt = int(p1_q_cnt_map.get(u, 0))
        anchor_q = p1_qs[0] if p1_qs else url_to_path(u).rsplit("/", 1)[-1].replace("-", " ")
        top_qs_str = ", ".join(p1_qs[:4])
        vert = classify_sector(f"{u} {top_qs_str}")
        is_comm = p_role in commercial_roles
        link_role = "Commercial Target (Link TO)" if is_comm else "Editorial Authority Hub (Link FROM & TO)"
        auth_tier = "Top 3 Authority (#1–#3)" if pos <= 3.0 else "Page 1 Hub (#4–#10)"
        guidance = (
            f"Link TO this Page 1 {p_role} from new {vert} blogs using '{anchor_q}'"
            if is_comm
            else f"Add contextual links FROM this Page 1 {p_role} into new {vert} blogs & money pages"
        )
        # Deterministic 0-100 Page 1 Link Authority Score (rank + log impr + log clicks + P1 query breadth)
        rank_pts = max(0.0, (11.0 - min(pos, 10.5)) * 4.0)
        imp_pts = min(32.0, float(np.log1p(impr)) * 4.2)
        clk_pts = min(18.0, float(np.log1p(clks)) * 3.8)
        q_pts = min(10.0, p1_cnt * 0.8)
        auth_score = int(min(100, round(rank_pts + imp_pts + clk_pts + q_pts)))
        slug_clean = re.sub(r"[/\-_]+", " ", r["path"]).strip()
        rows.append({
            "Authority Score": auth_score,
            "Page URL": u,
            "Page Type": p_role,
            "Link Role": link_role,
            "Authority Tier": auth_tier,
            "Vertical": vert,
            "Avg Rank": pos,
            "Google Rank": human_rank_label(pos),
            "Impressions": impr,
            "Clicks": clks,
            "CTR (%)": ctr,
            "Page 1 Queries": p1_cnt,
            "Suggested Anchor Text": anchor_q,
            "Top Page 1 Queries": top_qs_str,
            "How to Use for New Content": guidance,
            "_search_blob": f"{slug_clean} {vert} {top_qs_str}".lower(),
        })

    out_df = pd.DataFrame(rows).sort_values(["Authority Score", "Impressions"], ascending=[False, False]).reset_index(drop=True)
    return out_df


def match_page1_links_for_topic(
    topic_text: str,
    page1_df: pd.DataFrame,
    vertical_hint: str = "",
    top_n: int = 10,
) -> pd.DataFrame:
    """Finds the most semantically relevant Page 1 Connext pages to link TO or FROM a new blog or landing page."""
    if page1_df is None or page1_df.empty or not str(topic_text or "").strip():
        return pd.DataFrame()
    query_str = str(topic_text).strip().lower()
    inferred_vert = vertical_hint or classify_sector(query_str)
    q_tokens = {w for w in re.findall(r"[a-z0-9]+", query_str) if len(w) > 2 and w not in GENERIC_BRAND_STOPWORDS}

    corpus = page1_df["_search_blob"].fillna("").tolist()
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, token_pattern=r"(?u)\b\w+\b")
        mat = vec.fit_transform(corpus + [query_str])
        sims = cosine_similarity(mat[-1], mat[:-1]).flatten()
    except Exception:
        sims = np.zeros(len(page1_df))

    scored = page1_df.copy()
    scored["_sim"] = sims
    scored["_tok_ov"] = scored["_search_blob"].apply(
        lambda b: (len(q_tokens & set(re.findall(r"[a-z0-9]+", str(b)))) / len(q_tokens)) if q_tokens else 0.0
    )
    scored["_vert_hit"] = (
        (scored["Vertical"] == inferred_vert).astype(float)
        if inferred_vert and inferred_vert != "General B2B Outsourcing & Staffing"
        else 0.0
    )
    # Weighted relevance score: semantic overlap + vertical alignment + Page 1 authority
    raw_rel = (
        scored["_sim"] * 55.0
        + scored["_tok_ov"] * 30.0
        + scored["_vert_hit"] * 18.0
        + (scored["Authority Score"] / 100.0) * 12.0
    )
    scored["Match Score"] = np.clip(raw_rel.round(0), 1, 100).astype(int)
    scored = scored[(scored["_sim"] >= 0.05) | (scored["_tok_ov"] >= 0.25) | (scored["_vert_hit"] > 0)].copy()
    if scored.empty:
        scored = page1_df.copy()
        scored["Match Score"] = (scored["Authority Score"] * 0.5).round(0).astype(int)

    top_df = scored.sort_values(["Match Score", "Authority Score", "Impressions"], ascending=[False, False, False]).head(int(top_n)).copy()
    top_df["HTML Snippet"] = top_df.apply(
        lambda r: f'<a href="{html.escape(str(r["Page URL"]), quote=True)}">{html.escape(str(r["Suggested Anchor Text"]))}</a>',
        axis=1,
    )
    top_df["Markdown Snippet"] = top_df.apply(
        lambda r: f'[{r["Suggested Anchor Text"]}]({r["Page URL"]})',
        axis=1,
    )
    cols = [
        "Match Score", "Page URL", "Page Type", "Link Role", "Vertical",
        "Google Rank", "Impressions", "Clicks", "Suggested Anchor Text",
        "Top Page 1 Queries", "HTML Snippet", "Markdown Snippet",
    ]
    return top_df[cols].reset_index(drop=True)


def slice_gsc_by_date_range(
    raw_b2b_df: pd.DataFrame,
    unfiltered_gsc_df: pd.DataFrame,
    start_date,
    end_date,
    live_set: set[str],
    vertical_filter: str | None = None,
    exclude_local_ph: bool = True,
    custom_negatives: str = "",
) -> dict:
    """Computes complete, 100% real GSC metrics & tables strictly inside [start_date, end_date] plus prior-period deltas."""
    start_ts = pd.Timestamp(start_date).normalize()
    end_ts = pd.Timestamp(end_date).normalize()
    if start_ts > end_ts:
        start_ts, end_ts = end_ts, start_ts
    span_days = int((end_ts - start_ts).days) + 1
    prev_end = start_ts - pd.Timedelta(days=1)
    prev_start = prev_end - pd.Timedelta(days=span_days - 1)
    cal_dates = pd.date_range(start_ts, end_ts, freq="D")

    base = raw_b2b_df[~raw_b2b_df["query"].apply(is_synthetic_bot_prompt)].copy()
    base["norm_page"] = base["page"].apply(normalize_url)
    base["path"] = base["norm_page"].apply(url_to_path)

    curr = base[(base["date"] >= start_ts) & (base["date"] <= end_ts)].copy()
    prev = base[(base["date"] >= prev_start) & (base["date"] <= prev_end)].copy()

    # Tag vertical once per unique query/page combo inside the date slice
    if not curr.empty:
        curr["vertical"] = curr.apply(lambda r: classify_sector(f"{r['query']} {r['norm_page']}"), axis=1)
    if not prev.empty:
        prev["vertical"] = prev.apply(lambda r: classify_sector(f"{r['query']} {r['norm_page']}"), axis=1)

    if vertical_filter and vertical_filter != "All Verticals":
        if not curr.empty:
            curr = curr[curr["vertical"] == vertical_filter].copy()
        if not prev.empty:
            prev = prev[prev["vertical"] == vertical_filter].copy()

    has_prior = bool(not prev.empty and prev["date"].nunique() >= max(2, span_days // 3))

    def _agg_kpis(sub_df: pd.DataFrame) -> dict:
        if sub_df.empty:
            return {"impr": 0, "clicks": 0, "ctr": 0.0, "wpos": 0.0, "nb_impr": 0, "nb_clicks": 0, "br_impr": 0, "br_clicks": 0, "nb_share": 0.0}
        tot_i = int(sub_df["impressions"].sum())
        tot_c = int(sub_df["clicks"].sum())
        ctr = round((tot_c / max(tot_i, 1)) * 100, 2)
        wpos = round(float((sub_df["position"] * sub_df["impressions"]).sum() / max(tot_i, 1)), 1)
        nb = sub_df[~sub_df["is_branded"]]
        br = sub_df[sub_df["is_branded"]]
        nb_i = int(nb["impressions"].sum())
        nb_c = int(nb["clicks"].sum())
        br_i = int(br["impressions"].sum())
        br_c = int(br["clicks"].sum())
        return {
            "impr": tot_i,
            "clicks": tot_c,
            "ctr": ctr,
            "wpos": wpos,
            "nb_impr": nb_i,
            "nb_clicks": nb_c,
            "br_impr": br_i,
            "br_clicks": br_c,
            "nb_share": round((nb_i / max(tot_i, 1)) * 100, 1),
        }

    ck = _agg_kpis(curr)
    pk = _agg_kpis(prev) if has_prior else None

    def _pct_delta(now_v: float, old_v: float):
        if not has_prior or old_v <= 0:
            return None
        return round(((now_v - old_v) / old_v) * 100, 1)

    kpis = {
        **ck,
        "impr_delta_pct": _pct_delta(ck["impr"], pk["impr"]) if pk else None,
        "clicks_delta_pct": _pct_delta(ck["clicks"], pk["clicks"]) if pk else None,
        "nb_impr_delta_pct": _pct_delta(ck["nb_impr"], pk["nb_impr"]) if pk else None,
        "rank_delta": round(pk["wpos"] - ck["wpos"], 1) if (pk and pk["wpos"] > 0 and ck["wpos"] > 0) else None,
        "unique_b2b_queries": int(curr[~curr["is_branded"]]["query"].nunique()) if not curr.empty else 0,
        "active_pages": int(curr["norm_page"].nunique()) if not curr.empty else 0,
    }

    # Daily Branded vs Non-Branded series
    if not curr.empty:
        bnb_grid = pd.MultiIndex.from_product([cal_dates, [True, False]], names=["date", "is_branded"])
        d_agg = curr.groupby(["date", "is_branded"]).agg(impressions=("impressions", "sum"), clicks=("clicks", "sum")).reindex(bnb_grid, fill_value=0).reset_index()
        nb_d = d_agg[~d_agg["is_branded"]].set_index("date")
        br_d = d_agg[d_agg["is_branded"]].set_index("date")
        daily_df = pd.DataFrame({
            "Date": cal_dates,
            "Non-Branded Impr.": nb_d["impressions"].values,
            "Branded Impr.": br_d["impressions"].values,
            "Total Clicks": (nb_d["clicks"] + br_d["clicks"]).values,
        })
    else:
        daily_df = pd.DataFrame(columns=["Date", "Non-Branded Impr.", "Branded Impr.", "Total Clicks"])

    # Non-branded queries & pages strictly in window
    nb_curr = curr[~curr["is_branded"]].copy() if not curr.empty else pd.DataFrame()
    nb_prev = prev[~prev["is_branded"]].copy() if not prev.empty else pd.DataFrame()

    if not nb_curr.empty:
        nb_curr["wpos"] = nb_curr["position"] * nb_curr["impressions"]

        # Vertical breakdown
        v_df = nb_curr.groupby("vertical", as_index=False).agg(
            Impressions=("impressions", "sum"),
            Clicks=("clicks", "sum"),
            wpos=("wpos", "sum"),
            Queries=("query", "nunique"),
        )
        v_df["CTR (%)"] = ((v_df["Clicks"] / np.maximum(v_df["Impressions"], 1)) * 100).round(2)
        v_df["Avg Rank"] = (v_df["wpos"] / np.maximum(v_df["Impressions"], 1)).round(1)
        vertical_df = v_df.drop(columns=["wpos"]).rename(columns={"vertical": "Vertical"}).sort_values("Impressions", ascending=False).reset_index(drop=True)

        # Query-level breakdown
        q_top_p = (
            nb_curr.groupby(["query", "norm_page"], as_index=False)["impressions"].sum()
            .sort_values(["query", "impressions"], ascending=[True, False])
            .groupby("query")["norm_page"].first().to_dict()
        )
        q_df = nb_curr.groupby("query", as_index=False).agg(
            Impressions=("impressions", "sum"),
            Clicks=("clicks", "sum"),
            wpos=("wpos", "sum"),
            Days_Active=("date", "nunique"),
        )
        q_df["CTR (%)"] = ((q_df["Clicks"] / np.maximum(q_df["Impressions"], 1)) * 100).round(2)
        q_df["Avg Rank"] = (q_df["wpos"] / np.maximum(q_df["Impressions"], 1)).round(1)
        q_df["Google Rank"] = q_df["Avg Rank"].apply(human_rank_label)
        q_df["Top Page"] = q_df["query"].map(q_top_p).fillna("")
        q_df["Vertical"] = q_df.apply(lambda r: classify_sector(f"{r['query']} {r['Top Page']}"), axis=1)
        q_df["Funnel"] = q_df["query"].apply(lambda q: classify_single_query_funnel(q)[0])
        q_df["Word Count"] = q_df["query"].str.split().str.len().astype(int)
        q_df["Is AI Prompt"] = (q_df["Word Count"] >= 5) | q_df["query"].str.contains(AIO_QUESTION_RE, na=False)
        if not nb_prev.empty:
            pq_m = nb_prev.groupby("query", as_index=False)["impressions"].sum().rename(columns={"impressions": "Prior Impr."})
            q_df = q_df.merge(pq_m, on="query", how="left").fillna({"Prior Impr.": 0})
            q_df["Prior Impr."] = q_df["Prior Impr."].astype(int)
            q_df["Growth (%)"] = np.where(
                q_df["Prior Impr."] > 0,
                (((q_df["Impressions"] - q_df["Prior Impr."]) / np.maximum(q_df["Prior Impr."], 1)) * 100.0).round(0),
                np.nan,
            )
        else:
            q_df["Prior Impr."] = 0
            q_df["Growth (%)"] = np.nan
        queries_df = q_df.drop(columns=["wpos"]).rename(columns={"query": "Query"}).sort_values(["Impressions", "Clicks"], ascending=False).reset_index(drop=True)

        # Funnel breakdown
        f_df = queries_df.groupby("Funnel", as_index=False).agg(
            Impressions=("Impressions", "sum"),
            Clicks=("Clicks", "sum"),
            Queries=("Query", "nunique"),
        )
        f_df["CTR (%)"] = ((f_df["Clicks"] / np.maximum(f_df["Impressions"], 1)) * 100).round(2)
        funnel_df = f_df.sort_values("Impressions", ascending=False).reset_index(drop=True)

        # Page-level breakdown
        p_top_q = (
            nb_curr.groupby(["norm_page", "query"], as_index=False)["impressions"].sum()
            .sort_values(["norm_page", "impressions"], ascending=[True, False])
            .groupby("norm_page")["query"].first().to_dict()
        )
        p_df = nb_curr.groupby(["norm_page", "path"], as_index=False).agg(
            Impressions=("impressions", "sum"),
            Clicks=("clicks", "sum"),
            wpos=("wpos", "sum"),
            Queries=("query", "nunique"),
        )
        p_df["CTR (%)"] = ((p_df["Clicks"] / np.maximum(p_df["Impressions"], 1)) * 100).round(2)
        p_df["Avg Rank"] = (p_df["wpos"] / np.maximum(p_df["Impressions"], 1)).round(1)
        p_df["Google Rank"] = p_df["Avg Rank"].apply(human_rank_label)
        p_df["Page Type"] = p_df["path"].apply(lambda x: classify_page_role(x, live_set))
        p_df["Top Query"] = p_df["norm_page"].map(p_top_q).fillna("")
        p_df["Vertical"] = p_df.apply(lambda r: classify_sector(f"{r['norm_page']} {r['Top Query']}"), axis=1)
        p_df["Is Page 1"] = (p_df["Avg Rank"] > 0) & (p_df["Avg Rank"] <= 10.0) & (p_df["path"].isin(live_set))
        pages_df = p_df.drop(columns=["wpos", "path"]).rename(columns={"norm_page": "Page URL"}).sort_values(["Impressions", "Clicks"], ascending=False).reset_index(drop=True)
        kpis["page1_pages_count"] = int(pages_df["Is Page 1"].sum())

        # Day-of-Week rhythm strictly in selected date window
        dw_s = nb_curr.groupby("date")["impressions"].sum().reindex(cal_dates, fill_value=0).reset_index()
        dw_s.columns = ["date", "impressions"]
        dw_s["Day"] = dw_s["date"].dt.day_name()
        dw_ord = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_df = dw_s.groupby("Day", as_index=False)["impressions"].mean().round(0)
        dow_df["Day"] = pd.Categorical(dow_df["Day"], categories=dw_ord, ordered=True)
        dow_df = dow_df.sort_values("Day").reset_index(drop=True)
        dow_df["Period"] = dow_df["Day"].apply(lambda d: "Weekend" if str(d) in ("Saturday", "Sunday") else "Weekday")
    else:
        vertical_df = pd.DataFrame()
        funnel_df = pd.DataFrame()
        queries_df = pd.DataFrame()
        pages_df = pd.DataFrame()
        dow_df = pd.DataFrame()
        kpis["page1_pages_count"] = 0

    # Date-window harvested non-B2B / job-seeker negative keywords
    neg_df = pd.DataFrame(columns=["Wasted Non-B2B Query", "Wasted Impr."])
    if unfiltered_gsc_df is not None and not unfiltered_gsc_df.empty:
        u_win = unfiltered_gsc_df[(unfiltered_gsc_df["date"] >= start_ts) & (unfiltered_gsc_df["date"] <= end_ts)]
        if not u_win.empty:
            c_pat = compile_safe_pipe_regex(custom_negatives)
            def _is_wasted(q: str) -> bool:
                if STRICT_NON_INDUSTRY_REGEX.search(q) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(q):
                    return True
                if exclude_local_ph and is_local_ph_or_student_noise(q):
                    return True
                if c_pat and c_pat.search(q):
                    return True
                return False
            w_mask = u_win["query"].apply(_is_wasted)
            if w_mask.any():
                neg_df = (
                    u_win[w_mask].groupby("query", as_index=False)["impressions"].sum()
                    .sort_values("impressions", ascending=False).head(200)
                )
                neg_df.columns = ["Wasted Non-B2B Query", "Wasted Impr."]

    return {
        "meta": {
            "start_str": start_ts.strftime("%b %d, %Y"),
            "end_str": end_ts.strftime("%b %d, %Y"),
            "start_iso": start_ts.strftime("%Y-%m-%d"),
            "end_iso": end_ts.strftime("%Y-%m-%d"),
            "span_days": span_days,
            "has_prior": has_prior,
            "prior_label": f"{prev_start.strftime('%b %d')} – {prev_end.strftime('%b %d, %Y')}" if has_prior else "N/A",
            "vertical": vertical_filter or "All Verticals",
        },
        "kpis": kpis,
        "daily_df": daily_df,
        "vertical_df": vertical_df,
        "funnel_df": funnel_df,
        "pages_df": pages_df,
        "queries_df": queries_df,
        "dow_df": dow_df,
        "negatives_df": neg_df,
    }


def build_general_report_markdown(
    bundle: dict,
    decay_df: pd.DataFrame,
    new_ai_cnt: int,
    detail_level: str = "Executive Leadership Summary",
) -> str:
    """Formats a 100% data-grounded Markdown report directly from verified GSC numbers."""
    m, k = bundle["meta"], bundle["kpis"]
    v_df, f_df, p_df, q_df = bundle["vertical_df"], bundle["funnel_df"], bundle["pages_df"], bundle["queries_df"]
    delta_i = f" ({fmt_signed_pct(k['impr_delta_pct'])} vs. {m['prior_label']})" if k["impr_delta_pct"] is not None else ""
    delta_c = f" ({fmt_signed_pct(k['clicks_delta_pct'])} vs. prior)" if k["clicks_delta_pct"] is not None else ""
    delta_r = f" ({'▲ ' + str(abs(k['rank_delta'])) + ' pos' if k['rank_delta'] > 0 else ('▼ ' + str(abs(k['rank_delta'])) + ' pos' if k['rank_delta'] < 0 else 'flat')})" if k["rank_delta"] is not None else ""

    lines = [
        f"# Connext Global Search Performance Report",
        f"**Period:** {m['start_str']} – {m['end_str']} ({m['span_days']} days) | **Scope:** {m['vertical']} | **Source:** Verified Google Search Console",
        "",
        "## 1. Executive Performance Snapshot",
        f"- **Total Impressions:** {k['impr']:,}{delta_i}",
        f"- **Total Clicks:** {k['clicks']:,}{delta_c} | **Blended CTR:** {k['ctr']:.2f}%",
        f"- **Impression-Weighted Avg Position:** #{k['wpos']:.1f}{delta_r}",
        f"- **Non-Branded B2B Acquisition:** {k['nb_impr']:,} impr. ({k['nb_share']:.1f}% share) • {k['nb_clicks']:,} clicks across {k['unique_b2b_queries']:,} unique B2B queries",
        f"- **Branded Search Demand:** {k['br_impr']:,} impr. • {k['br_clicks']:,} clicks",
        f"- **Active Page 1 URLs (#1–#10):** {k['page1_pages_count']:,} live pages | **Brand-New Weekly AI Queries:** {new_ai_cnt:,} | **Active Decay Alerts:** {len(decay_df):,}",
        "",
    ]

    if not v_df.empty:
        lines.append("## 2. Performance by Business Vertical (Non-Branded B2B)")
        top_n = 8 if "Detailed" in detail_level else 5
        for _, r in v_df.head(top_n).iterrows():
            lines.append(f"- **{r['Vertical']}:** {int(r['Impressions']):,} impr. • {int(r['Clicks']):,} clicks ({r['CTR (%)']:.2f}% CTR) • Avg Rank #{r['Avg Rank']:.1f} ({int(r['Queries']):,} queries)")
        lines.append("")

    if not f_df.empty:
        lines.append("## 3. Buyer Funnel Mix (Non-Branded B2B)")
        for _, r in f_df.iterrows():
            lines.append(f"- **{r['Funnel']}:** {int(r['Impressions']):,} impr. • {int(r['Clicks']):,} clicks ({r['CTR (%)']:.2f}% CTR) • {int(r['Queries']):,} queries")
        lines.append("")

    if not p_df.empty:
        lines.append("## 4. Top Performing Connext Pages")
        p_lim = 10 if "Detailed" in detail_level else 5
        for _, r in p_df.head(p_lim).iterrows():
            lines.append(f"- `{url_to_path(r['Page URL'])}` ({r['Page Type']}): {int(r['Impressions']):,} impr., {int(r['Clicks']):,} clicks, {r['CTR (%)']:.2f}% CTR, Rank {r['Google Rank']} (Top query: *{r['Top Query']}*)")
        lines.append("")

    if not q_df.empty:
        lines.append("## 5. Top High-Demand Non-Branded Queries")
        q_lim = 12 if "Detailed" in detail_level else 6
        for _, r in q_df.head(q_lim).iterrows():
            g_tag = (", New vs prior" if pd.isna(r["Growth (%)"]) else f", {fmt_signed_pct(r['Growth (%)'])} vs prior") if m["has_prior"] else ""
            lines.append(f"- **{r['Query']}** ({r['Vertical']} • {r['Funnel']}): {int(r['Impressions']):,} impr.{g_tag}, {int(r['Clicks']):,} clicks, Rank {r['Google Rank']}")
        lines.append("")

    if decay_df is not None and not decay_df.empty:
        lines.append("## 6. Priority Content Decay Watchlist")
        for _, r in decay_df.head(5).iterrows():
            lines.append(f"- **{r['Topic']}** ({r['Vertical']}): {r['Impr. Change']} impr., {r['Prior Rank']} → {r['Current Rank']} on `{url_to_path(str(r['Affected Page']))}` — {r['Recommended Refresh']}")
        lines.append("")

    return "\n".join(lines).strip()


def build_date_filtered_content_strategy(
    bundle: dict,
    live_set: set[str],
    live_df: pd.DataFrame,
    live_vec: TfidfVectorizer,
    live_mat,
    page1_hubs_df: pd.DataFrame,
    funnel_filter: str = "All Funnel Stages",
    min_impr: int = 15,
    max_topics: int = 25,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """Builds a complete Content & AEO Strategy strictly from the selected GSC date window, paired with Page 1 Internal Links."""
    q_df = bundle["queries_df"].copy()
    if q_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "No non-branded B2B queries found in the selected date window."

    if funnel_filter == "BOFU + MOFU Priority":
        q_df = q_df[q_df["Funnel"].isin(["BOFU — Ready to Buy", "MOFU — Evaluating"])]
    elif funnel_filter != "All Funnel Stages":
        q_df = q_df[q_df["Funnel"] == funnel_filter]

    q_df = q_df[q_df["Impressions"] >= int(min_impr)].head(1200).reset_index(drop=True)
    if q_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "No queries met the minimum impressions & funnel filter in this date window."

    # Cluster window queries cleanly
    if len(q_df) >= 2:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000, token_pattern=r"(?u)\b\w+\b")
        mat = vec.fit_transform(q_df["Query"])
        valid_mask = np.asarray(mat.getnnz(axis=1)).ravel() > 0
        c_ids = np.arange(-1, -len(q_df) - 1, -1, dtype=int)
        if int(np.sum(valid_mask)) >= 2:
            dmat = np.clip(cosine_distances(mat[valid_mask]).astype(np.float32), 0.0, 2.0)
            np.fill_diagonal(dmat, 0.0)
            c_ids[valid_mask] = AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.56
            ).fit_predict(dmat)
        q_df["cid"] = c_ids
        rep_map = q_df.sort_values("Impressions", ascending=False).groupby("cid")["Query"].first().to_dict()
        q_df["Topic"] = q_df["cid"].map(rep_map)
    else:
        q_df["Topic"] = q_df["Query"]

    new_rows, refresh_rows = [], []
    m = bundle["meta"]

    grouped = q_df.groupby("Topic")
    topic_order = q_df.groupby("Topic")["Impressions"].sum().sort_values(ascending=False).head(int(max_topics) * 2).index.tolist()

    for topic in topic_order:
        grp = grouped.get_group(topic).sort_values("Impressions", ascending=False)
        tot_i = int(grp["Impressions"].sum())
        tot_c = int(grp["Clicks"].sum())
        ctr = round((tot_c / max(tot_i, 1)) * 100, 2)
        wpos = round(float((grp["Avg Rank"] * grp["Impressions"]).sum() / max(tot_i, 1)), 1)
        pri_i = int(grp["Prior Impr."].sum())
        growth_pct = int(round(((tot_i - pri_i) / max(pri_i, 1)) * 100)) if (m["has_prior"] and pri_i > 0) else None
        top_qs = grp["Query"].tolist()
        top_url = grp["Top Page"].iloc[0]
        top_role = classify_page_role(url_to_path(top_url), live_set) if top_url else "Not Ranking"
        vert = grp["Vertical"].value_counts().index[0]
        q_pairs = list(zip(grp["Query"].tolist(), grp["Impressions"].tolist()))
        funnel, _ = classify_cluster_funnel(topic, q_pairs, top_role)

        gsc_live = [(top_url, wpos)] if (top_url and url_to_path(top_url) in live_set) else []
        site_chk = check_topic_against_sitemap(topic, ", ".join(top_qs[:6]), vert, live_set, live_df, live_vec, live_mat, gsc_live_entries=gsc_live)

        # Pair with top 2 semantically matched Page 1 internal link pages
        p1_matches = match_page1_links_for_topic(f"{topic} {' '.join(top_qs[:3])}", page1_hubs_df, vertical_hint=vert, top_n=2)
        p1_paths = ", ".join(url_to_path(u) for u in p1_matches["Page URL"].tolist()) if not p1_matches.empty else url_to_path(site_chk["best_money_url"])

        if not site_chk["already_exists_in_sitemap"]:
            slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
            prio = "P1 — Write First" if (funnel.startswith("BOFU") or tot_i >= 150) else "P2 — Planned Guide"
            new_rows.append({
                "Priority": prio,
                "New Blog / Page Topic": topic,
                "Vertical": vert,
                "Funnel": funnel,
                "Window Impr.": tot_i,
                "Window Clicks": tot_c,
                "Period Growth": fmt_signed_pct(growth_pct) if m["has_prior"] else "—",
                "Current Rank": human_rank_label(wpos),
                "Suggested URL Slug": f"/blog/{slug}-guide",
                "Commercial Service Page": site_chk["best_money_url"],
                "Page 1 Internal Links to Use": p1_paths,
                "Target H2s / Buyer Queries": ", ".join(top_qs[:5]),
            })
        else:
            is_sd = 4.0 <= wpos <= 15.0
            prio = "P1 — Striking Distance (#4–#15)" if is_sd else ("P2 — Expand & Defend" if wpos <= 3.5 else "P2 — Lift From Page 2+")
            refresh_rows.append({
                "Priority": prio,
                "Topic": topic,
                "Vertical": vert,
                "Funnel": funnel,
                "Window Impr.": tot_i,
                "Window Clicks": tot_c,
                "CTR (%)": ctr,
                "Period Growth": fmt_signed_pct(growth_pct) if m["has_prior"] else "—",
                "Current Rank": human_rank_label(wpos),
                "Page Type": site_chk["closest_existing_role"],
                "Existing URL to Refresh": site_chk["closest_existing_url"],
                "Page 1 Internal Links to Use": p1_paths,
                "Recommended Action": f"Expand H2s for ({trunc_text(', '.join(top_qs[:4]), 60)}), add FAQPage schema & link to {url_to_path(site_chk['best_money_url'])}",
            })

    new_df = pd.DataFrame(new_rows).sort_values(["Priority", "Window Impr."], ascending=[True, False]).head(int(max_topics)).reset_index(drop=True) if new_rows else pd.DataFrame()
    ref_df = pd.DataFrame(refresh_rows).sort_values(["Priority", "Window Impr."], ascending=[True, False]).head(int(max_topics)).reset_index(drop=True) if refresh_rows else pd.DataFrame()

    aeo_q = q_df[q_df["Is AI Prompt"]].copy()
    aeo_df = aeo_q[["Query", "Vertical", "Funnel", "Impressions", "Clicks", "CTR (%)", "Google Rank", "Word Count", "Top Page"]].head(50).reset_index(drop=True) if not aeo_q.empty else pd.DataFrame()

    md_lines = [
        f"# Connext Global Content & AEO Strategy",
        f"**Date Window:** {m['start_str']} – {m['end_str']} ({m['span_days']} days) | **Vertical:** {m['vertical']} | **Funnel:** {funnel_filter}",
        "",
        f"- **New Content Gaps to Publish:** {len(new_df)} topics",
        f"- **Existing Pages & Blogs to Refresh:** {len(ref_df)} URLs",
        f"- **AI Overview & Question Targets:** {len(aeo_df)} conversational queries",
        "",
        "## Priority New Content Calendar (True Sitemap Gaps)",
    ]
    if new_df.empty:
        md_lines.append("- All high-demand topics in this date window already have existing sitemap coverage. Focus on the Refresh Queue below.")
    else:
        for i, r in new_df.head(10).iterrows():
            md_lines.append(f"{i+1}. **{r['New Blog / Page Topic'].title()}** ({r['Vertical']} • {r['Funnel']}) — {int(r['Window Impr.']):,} impr. | Slug: `{r['Suggested URL Slug']}` | Link to: `{url_to_path(r['Commercial Service Page'])}` | Page 1 Hubs: `{r['Page 1 Internal Links to Use']}`")

    md_lines.append("")
    md_lines.append("## Priority Existing Content Refreshes (Quick Wins)")
    if ref_df.empty:
        md_lines.append("- No refresh candidates under current cutoffs.")
    else:
        for i, r in ref_df.head(10).iterrows():
            md_lines.append(f"{i+1}. **{r['Topic'].title()}** (`{url_to_path(r['Existing URL to Refresh'])}`, {r['Current Rank']}, {int(r['Window Impr.']):,} impr., {r['CTR (%)']:.2f}% CTR) — {r['Recommended Action']}")

    if not aeo_df.empty:
        md_lines.append("")
        md_lines.append("## Top AI Overview / FAQ Questions to Embed")
        for _, r in aeo_df.head(10).iterrows():
            md_lines.append(f"- `{r['Query']}` ({int(r['Impressions']):,} impr., Rank {r['Google Rank']})")

    return new_df, ref_df, aeo_df, "\n".join(md_lines).strip()


def build_date_filtered_ads_strategy(
    bundle: dict,
    live_set: set[str],
    live_df: pd.DataFrame,
    live_vec: TfidfVectorizer,
    live_mat,
    kp_lookup: dict,
    platform_label: str = "Google Ads + Microsoft Advertising (Bing)",
    funnel_mode: str = "BOFU Ready-to-Buy Only (Recommended)",
    match_mode: str = "Exact + Phrase (Recommended B2B)",
    min_impr: int = 5,
    exclude_top3_organic: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], pd.DataFrame, str]:
    """Builds a ready-to-launch B2B Paid Search Campaign Strategy & Bulk Keyword Package from the selected date window."""
    q_df = bundle["queries_df"].copy()
    m = bundle["meta"]
    if q_df.empty:
        return pd.DataFrame(), pd.DataFrame(), [], pd.DataFrame(), "No non-branded B2B queries found in the selected date window."

    if funnel_mode.startswith("BOFU Ready-to-Buy Only"):
        q_df = q_df[q_df["Funnel"] == "BOFU — Ready to Buy"]
    else:
        q_df = q_df[q_df["Funnel"].isin(["BOFU — Ready to Buy", "MOFU — Evaluating"])]

    q_df = q_df[q_df["Impressions"] >= int(min_impr)].copy()
    if exclude_top3_organic:
        q_df = q_df[(q_df["Avg Rank"] <= 0) | (q_df["Avg Rank"] > 3.0)].copy()

    q_df = q_df.head(1000).reset_index(drop=True)
    if q_df.empty:
        return pd.DataFrame(), pd.DataFrame(), [], pd.DataFrame(), "No commercial B2B keywords matched the selected Ads criteria. Try lowering Min Impressions or including MOFU."

    # Group commercial keywords into clean Ad Groups
    if len(q_df) >= 2:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=3000, token_pattern=r"(?u)\b\w+\b")
        mat = vec.fit_transform(q_df["Query"])
        valid_mask = np.asarray(mat.getnnz(axis=1)).ravel() > 0
        c_ids = np.arange(-1, -len(q_df) - 1, -1, dtype=int)
        if int(np.sum(valid_mask)) >= 2:
            dmat = np.clip(cosine_distances(mat[valid_mask]).astype(np.float32), 0.0, 2.0)
            np.fill_diagonal(dmat, 0.0)
            c_ids[valid_mask] = AgglomerativeClustering(
                n_clusters=None, metric="precomputed", linkage="average", distance_threshold=0.52
            ).fit_predict(dmat)
        q_df["cid"] = c_ids
        rep_map = q_df.sort_values("Impressions", ascending=False).groupby("cid")["Query"].first().to_dict()
        q_df["Ad Group"] = q_df["cid"].map(rep_map)
    else:
        q_df["Ad Group"] = q_df["Query"]

    ad_group_rows, bulk_kw_rows, rsa_rows = [], [], []
    camp_prefix = "Connext B2B Search" if m["vertical"] == "All Verticals" else f"Connext B2B — {m['vertical']}"
    match_types = ["Exact", "Phrase"] if "Exact + Phrase" in match_mode else (["Exact"] if "Exact Match" in match_mode else ["Phrase"])
    prio_rank = {"P0 — High-Intent Gap": 0, "P1 — Core BOFU Capture": 1, "P2 — Defend Top 5": 2}

    for ag_name, grp in q_df.groupby("Ad Group"):
        grp_s = grp.sort_values("Impressions", ascending=False)
        tot_i = int(grp_s["Impressions"].sum())
        tot_c = int(grp_s["Clicks"].sum())
        ctr = round((tot_c / max(tot_i, 1)) * 100, 2)
        wpos = round(float((grp_s["Avg Rank"] * grp_s["Impressions"]).sum() / max(tot_i, 1)), 1)
        vert = grp_s["Vertical"].value_counts().index[0]
        funnel = grp_s["Funnel"].value_counts().index[0]
        sample_qs = ", ".join(grp_s["Query"].tolist()[:6])
        site_chk = check_topic_against_sitemap(ag_name, sample_qs, vert, live_set, live_df, live_vec, live_mat)
        lp_url = site_chk["best_money_url"]

        needs_paid = (wpos <= 0) or (wpos > 5.0)
        prio = "P0 — High-Intent Gap" if (funnel.startswith("BOFU") and needs_paid and tot_i >= 50) else ("P1 — Core BOFU Capture" if needs_paid else "P2 — Defend Top 5")
        ad_group_rows.append({
            "_ps": prio_rank[prio],
            "Priority": prio,
            "Campaign": camp_prefix,
            "Ad Group": ag_name.title(),
            "Vertical": vert,
            "Funnel": funnel,
            "Keywords": len(grp_s),
            "Window Impr.": tot_i,
            "Window Clicks": tot_c,
            "Organic CTR (%)": ctr,
            "Avg Organic Rank": human_rank_label(wpos),
            "Verified Landing Page": lp_url,
            "Landing Page Role": site_chk["best_money_role"],
        })

        for _, kr in grp_s.iterrows():
            kw = kr["Query"]
            kp = kp_lookup.get(kw.lower(), {}) if kp_lookup else {}
            for mt in match_types:
                fmt_kw = f"[{kw}]" if mt == "Exact" else f'"{kw}"'
                row_d = {
                    "Campaign": camp_prefix,
                    "Ad Group": ag_name.title(),
                    "Keyword": kw,
                    "Match Type": mt,
                    "Formatted Keyword": fmt_kw,
                    "Funnel": kr["Funnel"],
                    "Vertical": kr["Vertical"],
                    "Window Impr.": int(kr["Impressions"]),
                    "Window Clicks": int(kr["Clicks"]),
                    "Organic Rank": kr["Google Rank"],
                    "Final URL (Landing Page)": lp_url,
                }
                if kp_lookup:
                    row_d["KP Monthly Searches"] = kp.get("kp_volume", 0) or "—"
                    row_d["KP Top Bid Range"] = f"${kp.get('kp_low_bid', 0):.2f} – ${kp.get('kp_high_bid', 0):.2f}" if kp.get("kp_high_bid", 0) > 0 else "—"
                bulk_kw_rows.append(row_d)

    ag_df = pd.DataFrame(ad_group_rows).sort_values(["_ps", "Window Impr."], ascending=[True, False]).drop(columns=["_ps"]).reset_index(drop=True)
    bulk_df = pd.DataFrame(bulk_kw_rows).sort_values(["Window Impr.", "Ad Group"], ascending=[False, True]).reset_index(drop=True)

    # Build validated baseline RSAs for top 10 Ad Groups
    for _, agr in ag_df.head(10).iterrows():
        hl, ds = build_rsa_assets(agr["Ad Group"])
        rsa_rows.append({
            "Ad Group": agr["Ad Group"],
            "Final URL": agr["Verified Landing Page"],
            "Headlines (≤30 chars)": " | ".join(h for _, h in hl[:6]),
            "Descriptions (≤90 chars)": " | ".join(ds[:2]),
        })
    rsa_df = pd.DataFrame(rsa_rows)

    # Compile Negative Keyword Shield (Connext core B2B negatives + date-window real harvested waste)
    core_negs = [
        "jobs", "job", "careers", "career", '"now hiring"', '"urgent hiring"', '"we are hiring"',
        '"hiring near me"', "salary", "salaries", "resume", "cv",
        "internship", "intern", "glassdoor", "indeed", "jobstreet", '"work from home"', "wfh",
        '"no experience"', '"fresh graduate"', '"walk in"', '"free template"', "login", '"employee portal"',
    ]
    neg_list = list(core_negs)
    if not bundle["negatives_df"].empty:
        for qn in bundle["negatives_df"].iloc[:, 0].head(60).tolist():
            qc = str(qn).replace('"', "").strip().lower()
            if not qc:
                continue
            fmt_n = f'"{qc}"' if " " in qc else qc
            if fmt_n not in neg_list and qc not in neg_list:
                neg_list.append(fmt_n)

    # Day-of-week schedule note
    dow_df = bundle["dow_df"]
    sched_line = "Run standard Monday–Friday B2B business-hours focus."
    if dow_df is not None and not dow_df.empty:
        top_days = dow_df.sort_values("impressions", ascending=False).head(2)["Day"].astype(str).tolist()
        _wk_sub = dow_df[dow_df["Period"] == "Weekday"]
        _we_sub = dow_df[dow_df["Period"] == "Weekend"]
        if not _wk_sub.empty and not _we_sub.empty:
            wk_avg = float(_wk_sub["impressions"].mean())
            we_avg = float(_we_sub["impressions"].mean())
            we_shift_pct = round(((we_avg - wk_avg) / max(wk_avg, 1.0)) * 100) if wk_avg > 0 else 0
            sched_line = f"Peak search days in window: **{' & '.join(top_days)}** (Weekday avg {int(round(wk_avg)):,} vs. Weekend {int(round(we_avg)):,} impr./day; {we_shift_pct:+d}% weekend shift)."
        else:
            sched_line = f"Peak search days in window: **{' & '.join(top_days)}** (select >=7 days to compare weekday vs. weekend pacing)."

    md_lines = [
        f"# Connext Global Paid Search Campaign Strategy",
        f"**Platform:** {platform_label} | **Date Window:** {m['start_str']} – {m['end_str']} ({m['span_days']}d) | **Scope:** {m['vertical']}",
        "",
        "## Campaign Architecture & Guardrails",
        f"- **Ad Groups Built:** {len(ag_df):,} | **Total Bulk Keyword Rows:** {len(bulk_df):,} ({match_mode})",
        "- **Match & Targeting Discipline:** Exact and Phrase match only; exclude broad-match standalone brand terms; disable Audience Network and Audience Expansion on B2B campaigns to prevent job-seeker waste.",
        f"- **Landing Page Routing:** 100% routed to verified commercial Service, Industry, Team, or Location pages in `sitemap.xml` (zero blog URLs).",
        f"- **Ad Schedule Guidance:** {sched_line}",
        f"- **Negative Keyword Shield:** {len(neg_list)} core + date-window harvested non-B2B exclusions ready to apply at campaign level.",
        "",
        "## Top Priority Ad Groups",
    ]
    for i, r in ag_df.head(10).iterrows():
        md_lines.append(f"{i+1}. **{r['Ad Group']}** ({r['Priority']} • {r['Vertical']}) — {int(r['Keywords'])} kws, {int(r['Window Impr.']):,} impr., Organic Rank {r['Avg Organic Rank']} → `{url_to_path(r['Verified Landing Page'])}`")

    return ag_df, bulk_df, neg_list, rsa_df, "\n".join(md_lines).strip()


def build_real_ads_tables(trends_df: pd.DataFrame, queries_df: pd.DataFrame, kp_lookup: dict):
    """Builds Google/Bing Ads planning tables using 100% real GSC data + real Keyword Planner CSV (when uploaded)."""
    if trends_df is None or trends_df.empty:
        return pd.DataFrame(), pd.DataFrame()
    ads_topics, rec_kws = [], []
    lp_map = trends_df.set_index("topic")["recommended_money_page"].to_dict()
    prio_rank = {"P0 — Launch Today": 0, "P1 — Search Ad Group": 1, "P2 — Defend Top 5": 2, "P2 — Long-Tail": 3}

    for _, r in trends_df.iterrows():
        pos, comm = r["connext_org_pos"], r["commercial_intent"]
        needs_rank_boost = (pos <= 0) or (pos > 5.0)
        prio = "P0 — Launch Today" if (r["is_today"] and comm and needs_rank_boost) else ("P1 — Search Ad Group" if (comm and needs_rank_boost) else ("P2 — Defend Top 5" if comm else "P2 — Long-Tail"))
        ads_topics.append({
            "_prio_sort": prio_rank[prio],
            "Priority": prio,
            "Topic": r["topic"],
            "Funnel": r["funnel"],
            "Vertical": r["sector"],
            "Google Rank": r["google_rank_label"],
            "7d Impr. (GSC)": r["impressions_7d"],
            "30d Impr. (GSC)": r["impressions_30d"],
            "30d Clicks (GSC)": r["clicks_30d"],
            "30d CTR (%)": r["real_ctr_30d_%"],
            "Target Service Page": r["recommended_money_page"],
        })

    for _, q in queries_df.iterrows():
        kw, is_lt, is_comm = q["query"], q["is_long_tail"], q["is_commercial"]
        kp = kp_lookup.get(kw.lower(), {})
        kp_vol = kp.get("kp_volume", 0)
        kp_low = kp.get("kp_low_bid", 0.0)
        kp_high = kp.get("kp_high_bid", 0.0)
        kp_comp = kp.get("kp_competition", "—")
        mtype = '"Phrase" + [Exact]' if (is_comm and not is_lt) else ("[Exact Match]" if is_lt else '"Phrase Match"')

        row_dict = {
            "Keyword": kw,
            "Funnel": q["query_funnel"],
            "7d Impr. (GSC)": int(q["imp_7d"]),
            "30d Impr. (GSC)": int(q["imp_30d"]),
            "30d Clicks (GSC)": int(q["clicks_30d"]),
            "30d CTR (%)": float(q["real_ctr_30d_%"]),
            "Growth": fmt_signed_pct(q["query_growth_pct"]),
            "Google Rank": human_rank_label(q["connext_org_pos"]),
            "Match Type": mtype,
            "Topic": q["topic"],
            "Target Service Page": lp_map.get(q["topic"], "https://connextglobal.com/our-service-model"),
        }
        if kp_lookup:
            row_dict["KP Monthly Searches"] = kp_vol if kp_vol > 0 else "—"
            row_dict["KP Top Bid Range (Real)"] = f"${kp_low:.2f} – ${kp_high:.2f}" if kp_high > 0 else "—"
            row_dict["KP Competition"] = kp_comp
        rec_kws.append(row_dict)

    ads_df = pd.DataFrame(ads_topics).sort_values(["_prio_sort", "30d Impr. (GSC)"], ascending=[True, False]).drop(columns=["_prio_sort"]).reset_index(drop=True)
    kws_df = pd.DataFrame(rec_kws).sort_values(["7d Impr. (GSC)", "30d Impr. (GSC)"], ascending=False).reset_index(drop=True) if rec_kws else pd.DataFrame()
    return ads_df, kws_df


def build_content_tables(trends_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    new_ideas, blog_updates, service_updates = [], [], []
    for _, r in trends_df.iterrows():
        q_preview = trunc_text(r["top_rising_queries"], 58)
        if not r["already_exists_in_sitemap"]:
            slug_base = re.sub(r"[^a-z0-9]+", "-", r["topic"].lower()).strip("-")
            new_ideas.append({
                "Priority": "P1 — High Demand Gap" if r["impressions_7d"] >= 100 else "P2 — Emerging Topic",
                "New Blog Topic to Write": r["topic"],
                "Vertical": r["sector"],
                "Funnel Stage": r["funnel"],
                "7d Impr.": r["impressions_7d"],
                "30d Impr.": r["impressions_30d"],
                "Suggested Blog URL": f"/blog/{slug_base}-guide",
                "Service Page to Link To": r["recommended_money_page"],
                "Subheadings / Queries to Cover": r["top_rising_queries"],
            })
        elif "Blog" in r["closest_existing_role"] or r["closest_existing_role"] in {"Case Study", "White Paper", "One-Pager", "E-Book"}:
            _bpos = float(r.get("connext_org_pos", 0.0))
            prio = "P1 — Quick Win (#4–#15)" if r["is_striking_distance"] else ("P3 — Defend Top 3" if (0 < _bpos <= 3.5) else "P2 — Boost Rank (Page 2+)")
            blog_updates.append({
                "Priority": prio,
                "Topic": r["topic"],
                "Vertical": r["sector"],
                "7d Impr.": r["impressions_7d"],
                "Google Rank": r["google_rank_label"],
                "Blog Type": r["closest_existing_role"],
                "Existing Blog Post to Refresh": r["closest_existing_url"],
                "Service Page to Link To": r["recommended_money_page"],
                "How to Improve This Blog": f"Add H2s for ({q_preview}), add FAQ schema & link to Service Page.",
            })
        else:
            _spos = float(r.get("connext_org_pos", 0.0))
            prio = "P1 — Quick Win (#4–#15)" if r["is_striking_distance"] else ("P3 — Defend Top 3" if (0 < _spos <= 3.5) else "P2 — Boost Visibility (Page 2+)")
            service_updates.append({
                "Priority": prio,
                "Topic": r["topic"],
                "Vertical": r["sector"],
                "7d Impr.": r["impressions_7d"],
                "Google Rank": r["google_rank_label"],
                "Page Type": r["closest_existing_role"],
                "Service / Industry Page": r["closest_existing_url"],
                "Optimization Note": f"Add FAQPage JSON-LD schema & answer rising buyer queries ({q_preview}).",
            })

    new_df = pd.DataFrame(new_ideas).sort_values(["Priority", "7d Impr."], ascending=[True, False]).reset_index(drop=True) if new_ideas else pd.DataFrame()
    blog_df = pd.DataFrame(blog_updates).sort_values(["Priority", "7d Impr."], ascending=[True, False]).reset_index(drop=True) if blog_updates else pd.DataFrame()
    svc_df = pd.DataFrame(service_updates).sort_values(["Priority", "7d Impr."], ascending=[True, False]).reset_index(drop=True) if service_updates else pd.DataFrame()
    return new_df, blog_df, svc_df



# ==============================================================================
# CONNEXT B2B PPC SEARCH TERMS & SHARED NEGATIVE LIST AUDITOR ENGINE
# ==============================================================================
PPC_TARGET_SHARED_LISTS = [
    "Job Applicant Exclusion",
    "COMPETITORS - Negative KWs",
    "Generic Negative KWs",
    "Negative KWs - General Terms",
]

PPC_PROTECTED_GEO_TOKENS = {
    "philippines", "philippine", "filipino", "manila", "cebu", "clark", "davao",
    "colombia", "colombian", "medellin", "bogota", "latam", "latin", "america",
    "india", "indian", "mexico", "mexican", "nearshore", "offshore", "global",
}

PPC_PROTECTED_COMMERCIAL_PHRASES = [
    "outsourcing", "outsource", "offshore staffing", "nearshore staffing",
    "dedicated team", "dedicated teams", "staff augmentation", "virtual assistant",
    "virtual assistants", "co-management", "co management", "employer of record",
    "accounting outsourcing", "bookkeeping outsourcing", "rcm outsourcing",
    "medical billing", "medical coding", "revenue cycle", "prior authorization",
    "back office", "customer support outsourcing", "bpo partner", "bpo services",
    "bpo company", "bpo provider", "bpo providers", "outsourcing partner",
    "outsourcing partners", "us companies looking for outsourcing partners",
    "hire remote team", "build remote team", "managed operations",
    "contractor transition", "rebadging", "global capability center",
]

PPC_SECTOR_MAP = {
    "Category A: Healthcare / RCM": [
        "healthcare", "medical", "rcm", "revenue cycle", "medical billing", "dental billing",
        "coding", "prior authorization", "dental", "clinic", "patient", "hipaa", "ehr",
        "emr", "credentialing", "claims", "telehealth", "nursing", "rpm",
    ],
    "Category B: Finance / Accounting": [
        "accounting", "accountant", "bookkeeping", "bookkeeper", "cpa", "finance",
        "financial", "accounts payable", "accounts receivable", "payroll", "tax",
        "quickbooks", "netsuite", "xero", "sap", "audit", "controller", "debt collection",
    ],
    "Category C: Tech / IT": [
        "software", "developer", "developers", "engineering", "engineer", "it support",
        "helpdesk", "help desk", "devops", "qa testing", "cybersecurity", "cloud",
        "data analyst", "data engineer", "web developer", "tech support", "servicenow",
        "python", "machine learning", "ai staffing", "salesforce", "erp", "crm",
    ],
    "Category D: Customer Care / Back Office": [
        "customer service", "customer support", "call center", "contact center",
        "back office", "virtual assistant", "admin", "administrative", "dispatch",
        "order processing", "executive assistant", "chat support", "logistics",
        "data entry", "zendesk", "insurance", "mortgage", "real estate", "paralegal",
    ],
}

# Drift Type 2 -> Job Applicant Exclusion (overrides delivery-geo protection)
PPC_JOB_SEEKER_PHRASES = [
    "jobs", "job", "careers", "career", "now hiring", "we are hiring", "urgent hiring",
    "hiring now", "hiring near me", "hire me", "bpo hiring", "call center hiring",
    "hiring philippines", "hiring cebu", "hiring manila", "hiring wfh", "hiring no experience",
    "salary", "salaries", "wage", "work from home", "wfh", "remote job", "remote jobs",
    "apply for a job", "apply now", "apply online", "how to apply", "where to apply",
    "job application", "online application", "career application", "applicant",
    "resume", "cv", "cover letter", "glassdoor", "indeed", "linkedin jobs",
    "jobstreet", "kalibrr", "mynimo", "ziprecruiter", "internship", "intern",
    "login", "log in", "portal", "sign in", "sign up", "employee portal", "employee login",
    "employee handbook", "employee benefits", "employee reviews", "hmo", "payslip",
    "work at", "working at", "interview", "vacancies", "vacancy", "part time",
    "fresh graduate", "entry level", "no experience", "walk in", "philippines jobs",
    "pay rate", "careers page",
]

# Non-buyer local HR / directory / contact lookups (overrides Connext Brand protection -> Negative KWs - General Terms)
PPC_NON_BUYER_CONTACT_LOOKUPS = [
    "contact number", "phone number", "office address", "company address",
    "office location", "headquarters", "customer service number", "hr email",
]

# Drift Type 1 -> COMPETITORS - Negative KWs (rival BPOs, staffing agencies & marketplaces)
PPC_COMPETITOR_AND_BRAND_DRIFT = [
    "accenture", "shepherd", "panorama", "clutch", "cloudstaff", "taskus",
    "concentrix", "alorica", "teleperformance", "exl", "iqor", "kmc solutions",
    "microsourcing", "cmit solutions", "24-7 intouch", "intouchcx", "foundever",
    "sitel", "sykes", "ttec", "genpact", "wns", "cognizant", "infosys", "wipro",
    "hcl", "emapta", "solvo", "solvo global", "op360", "lean solutions", "toa global",
    "bairesdev", "outsourced ph", "joingenius", "hirewithnear", "bruntwork",
    "wing assistant", "belay", "time etc", "upwork", "fiverr", "toptal", "deel",
    "remote.com", "gusto", "adp", "bpo seats", "www",
]

# Drift Type 3 -> Generic Negative KWs (macro BPO, academic, free/DIY informational drift)
PPC_GENERIC_AND_MACRO_DRIFT = [
    "free", "template", "templates", "pdf", "download", "course", "courses",
    "certification", "tutorial", "how to become", "definition", "meaning",
    "what is", "wikipedia", "reddit", "youtube", "quora", "ebook", "sample",
    "examples", "diy", "cheap", "volunteer", "unpaid", "homework", "thesis",
    "case study pdf", "ppt", "slideshare", "stock price", "ipo", "news",
    "largest bpo", "top 100 bpo", "list of bpo", "bpo companies in",
]

PPC_UNSAFE_SINGLE_WORD_NGRAMS = {
    "remote", "global", "team", "teams", "staff", "staffing", "support", "service",
    "services", "company", "companies", "outsourcing", "outsource", "offshore",
    "nearshore", "virtual", "assistant", "billing", "medical", "accounting",
    "finance", "software", "developer", "philippines", "colombia", "mexico", "india",
    "bpo", "solutions", "partner", "partners", "dedicated", "managed", "cost", "pricing",
}

_CONNEXT_ADS_SCRIPT_TEMPLATE = '/**\n * ============================================================================\n * CONNEXT GLOBAL - AUTOMATED SHARED NEGATIVE KEYWORD LIST SYNC & AUTO-AUDITOR\n * ============================================================================\n * Generated from Connext SEO & Paid Search Intelligence Suite.\n *\n * Operating Modes (set CONFIG.MODE below):\n *   1. "INLINE_APPROVED" -> Immediately uploads the approved negatives embedded below\n *                           from your Streamlit audit session (zero Sheet setup needed!)\n *   2. "SYNC_FROM_SHEET" -> Syncs approved negatives from your Google Sheet ("PendingNegatives" tab)\n *                           Columns: Keyword | MatchType | TargetList | Status\n *   3. "AUTO_AUDIT"      -> Scheduled GAQL search_term_view scanner + optional Gemini API pass\n *   4. "BOTH"            -> Runs SYNC_FROM_SHEET first, then scheduled AUTO_AUDIT\n *\n * SAFETY: Keep DRY_RUN = true on your first run, inspect Logs / AuditLog tab,\n * then set DRY_RUN = false before scheduling daily/weekly.\n */\n\nconst CONFIG = {\n  MODE: "__DEFAULT_MODE__", // "INLINE_APPROVED" | "SYNC_FROM_SHEET" | "AUTO_AUDIT" | "BOTH"\n  DRY_RUN: true,            // Set to false to write changes to Google Ads Shared Lists\n\n  // Master Google Sheet (tabs: "PendingNegatives" & "AuditLog")\n  SPREADSHEET_URL: "__SHEET_URL__",\n  PENDING_TAB: "PendingNegatives",\n  AUDIT_LOG_TAB: "AuditLog",\n  EMAIL_RECIPIENT: "__EMAIL_RECIPIENT__",\n\n  // Account Safety Guardrails\n  MAX_ADDITIONS_PER_RUN: 250,\n  MAX_KEYWORDS_PER_SHARED_LIST: 4950, // Google Ads hard limit is 5,000 per shared list\n  AUTO_ATTACH_TO_SEARCH_CAMPAIGNS: true,\n  CREATE_MISSING_LISTS: true,\n\n  // Scheduled AUTO_AUDIT Settings\n  LOOKBACK_DURING: "LAST_14_DAYS", // LAST_7_DAYS | LAST_14_DAYS | LAST_30_DAYS\n  MIN_CLICKS_FOR_AUDIT: 1,\n  MIN_COST_FOR_GEMINI: 15.0,       // Ambiguous 0-conv spend threshold for Gemini review\n\n  // Optional Gemini API Key (leave "" to run deterministic B2B rules only)\n  GEMINI_API_KEY: "",\n  GEMINI_MODEL: "gemini-3.8-flash",\n};\n\n// Pre-loaded Approved Net-New Negatives from Connext SEO Suite (used when MODE === "INLINE_APPROVED")\nconst INLINE_APPROVED_NEGATIVES = __INLINE_JSON__;\n\n// Protected B2B commercial phrases & delivery geos (never auto-excluded unless Job Seeker intent)\nconst PROTECTED_COMMERCIAL = [\n  "outsourcing", "outsource", "offshore staffing", "nearshore staffing",\n  "dedicated team", "dedicated teams", "staff augmentation", "virtual assistant",\n  "co-management", "employer of record", "accounting outsourcing", "medical billing",\n  "revenue cycle", "rcm", "back office", "bpo partner", "bpo services",\n  "bpo company", "us companies looking for outsourcing partners", "outsourcing partners",\n];\n\nconst PROTECTED_GEOS = [\n  "philippines", "manila", "cebu", "colombia", "medellin", "bogota",\n  "india", "mexico", "latam", "nearshore", "offshore",\n];\n\nconst UNSAFE_SINGLE_WORDS = new Set([\n  "remote", "global", "team", "teams", "staff", "staffing", "support", "service",\n  "services", "company", "companies", "outsourcing", "outsource", "offshore",\n  "nearshore", "virtual", "assistant", "billing", "medical", "accounting",\n  "finance", "software", "developer", "philippines", "colombia", "mexico", "india",\n  "bpo", "solutions", "partner", "partners", "dedicated", "managed", "cost", "pricing",\n]);\n\nconst B2B_SALARY_BENCHMARK_RE = /\\b(?:salary\\s*(?:benchmark|comparison|guide|calculator|savings)|(?:offshore|nearshore|outsourc\\w*|remote\\s*teams?)\\s+.*\\b(?:salary|salaries|compensation|wage|pay\\s*rate)|(?:salary|salaries|compensation|wage|pay\\s*rate)\\s+.*\\b(?:offshore|nearshore|outsourc\\w*|benchmark|comparison|calculator|savings))\\b/i;\nconst CONNEXT_BRAND_RE = /\\b(?:connext|connext\\s*global(?:\\s*solutions)?|connextglobal)\\b/i;\n\nconst DRIFT_RULES = [\n  {\n    targetList: "Job Applicant Exclusion",\n    driftType: "Drift Type 2: Job Seeker",\n    overrideProtection: true,\n    overrideBrand: true,\n    matchType: "Phrase",\n    terms: [\n      "jobs", "job", "careers", "career", "now hiring", "urgent hiring", "hiring now",\n      "we are hiring", "hiring near me", "bpo hiring", "call center hiring",\n      "salary", "salaries", "work from home", "wfh", "remote job", "remote jobs",\n      "apply for a job", "apply now", "apply online", "how to apply", "job application",\n      "resume", "glassdoor", "indeed", "jobstreet", "kalibrr", "internship", "login",\n      "log in", "portal", "sign in", "sign up", "employee portal", "employee login",\n      "employee benefits", "work at", "vacancies", "interview", "philippines jobs", "fresh graduate",\n    ],\n  },\n  {\n    targetList: "Negative KWs - General Terms",\n    driftType: "Drift Type 2: HR / Directory Lookup",\n    overrideProtection: true,\n    overrideBrand: true,\n    matchType: "Phrase",\n    terms: [\n      "contact number", "phone number", "office address", "company address",\n      "office location", "headquarters", "customer service number", "hr email",\n    ],\n  },\n  {\n    targetList: "COMPETITORS - Negative KWs",\n    driftType: "Drift Type 1: Competitor / Brand",\n    overrideProtection: true,\n    overrideBrand: false,\n    matchType: "Phrase",\n    terms: [\n      "accenture", "shepherd", "panorama", "clutch", "cloudstaff", "taskus",\n      "concentrix", "alorica", "teleperformance", "exl", "iqor", "kmc solutions",\n      "microsourcing", "cmit solutions", "24-7 intouch", "foundever", "emapta",\n      "solvo", "op360", "lean solutions", "toa global", "bairesdev", "www",\n    ],\n  },\n  {\n    targetList: "Generic Negative KWs",\n    driftType: "Drift Type 3: Generic / Macro",\n    overrideProtection: false,\n    overrideBrand: false,\n    matchType: "Phrase",\n    terms: [\n      "free", "template", "pdf", "course", "tutorial", "what is",\n      "definition", "wikipedia", "reddit", "youtube", "how to become",\n      "homework", "unpaid", "volunteer", "largest bpo", "list of bpo",\n    ],\n  },\n];\n\nfunction main() {\n  const isPreview = AdsApp.getExecutionInfo().isPreview();\n  const effectiveDryRun = CONFIG.DRY_RUN || isPreview;\n  Logger.log(`Connext Negative Sync | Mode=${CONFIG.MODE} | DryRun=${effectiveDryRun}`);\n\n  // 1. Load ALL existing Shared Negative Keyword Lists in the account to prevent duplicates\n  const registry = loadAllSharedNegativeLists();\n  Logger.log(`Loaded ${Object.keys(registry.listsByName).length} shared lists (${registry.allNegatives.length} existing keywords).`);\n\n  const actionsLog = [];\n  let addedCounter = 0;\n\n  if (CONFIG.MODE === "INLINE_APPROVED") {\n    addedCounter += runInlineSync(registry, actionsLog, effectiveDryRun, addedCounter);\n  }\n  if (CONFIG.MODE === "SYNC_FROM_SHEET" || CONFIG.MODE === "BOTH") {\n    addedCounter += runSheetSync(registry, actionsLog, effectiveDryRun, addedCounter);\n  }\n  if (CONFIG.MODE === "AUTO_AUDIT" || CONFIG.MODE === "BOTH") {\n    addedCounter += runAutoAudit(registry, actionsLog, effectiveDryRun, addedCounter);\n  }\n\n  if (actionsLog.length > 0) {\n    appendToAuditLog(actionsLog);\n    sendSummaryEmail(actionsLog, effectiveDryRun);\n  } else {\n    Logger.log("CLEAN: Zero new negative keywords needed.");\n  }\n  Logger.log(`Finished. Total queued/added: ${addedCounter}`);\n}\n\nfunction loadAllSharedNegativeLists() {\n  const listsByName = {};\n  const allNegatives = [];\n  const iterator = AdsApp.negativeKeywordLists().get();\n  while (iterator.hasNext()) {\n    const list = iterator.next();\n    const name = list.getName().trim();\n    const key = name.toLowerCase();\n    const kwIt = list.negativeKeywords().get();\n    let count = 0;\n    while (kwIt.hasNext()) {\n      const kw = kwIt.next();\n      const parsed = parseNegativeEntry(kw.getText().trim(), kw.getMatchType(), name);\n      if (parsed) {\n        allNegatives.push(parsed);\n        count++;\n      }\n    }\n    listsByName[key] = { name: name, entity: list, count: count };\n  }\n  return { listsByName, allNegatives };\n}\n\nfunction tokenize(text) {\n  return String(text || "").toLowerCase().replace(/[^\\w\\s]/g, " ").split(/\\s+/).filter(Boolean);\n}\n\nfunction parseNegativeEntry(rawText, apiMatchType, listName) {\n  const core = String(rawText || "").trim().replace(/^-+\\s*/, "");\n  const clean = core.replace(/^\\[|\\]$/g, "").replace(/^"|"$/g, "").trim().toLowerCase();\n  const tokens = tokenize(clean);\n  if (!tokens.length) return null;\n  let matchType = String(apiMatchType || "BROAD").toUpperCase();\n  if (core.startsWith("[") && core.endsWith("]")) matchType = "EXACT";\n  else if (core.startsWith(\'"\') && core.endsWith(\'"\')) matchType = "PHRASE";\n  return { listName, raw: rawText, clean: tokens.join(" "), tokens, matchType };\n}\n\nfunction containsContiguous(haystack, needle) {\n  if (!needle.length || needle.length > haystack.length) return false;\n  for (let i = 0; i <= haystack.length - needle.length; i++) {\n    let ok = true;\n    for (let j = 0; j < needle.length; j++) {\n      if (haystack[i + j] !== needle[j]) { ok = false; break; }\n    }\n    if (ok) return true;\n  }\n  return false;\n}\n\nfunction isAlreadyCovered(term, allNegatives) {\n  const stTokens = tokenize(term);\n  if (!stTokens.length) return null;\n  const stNorm = stTokens.join(" ");\n  const stSet = new Set(stTokens);\n  for (let i = 0; i < allNegatives.length; i++) {\n    const neg = allNegatives[i];\n    if (neg.matchType === "EXACT" && neg.clean === stNorm) return neg;\n    if (neg.matchType === "PHRASE" && containsContiguous(stTokens, neg.tokens)) return neg;\n    if (neg.matchType === "BROAD" && neg.tokens.every(t => stSet.has(t))) return neg;\n  }\n  return null;\n}\n\nfunction isNegativeRedundant(keyword, matchType, allNegatives) {\n  const cand = parseNegativeEntry(formatForAdsApi(keyword, matchType), matchType, "");\n  if (!cand) return { listName: "Invalid" };\n  const candSet = new Set(cand.tokens);\n  for (let i = 0; i < allNegatives.length; i++) {\n    const neg = allNegatives[i];\n    if (neg.matchType === "EXACT") {\n      if (cand.matchType === "EXACT" && neg.clean === cand.clean) return neg;\n    } else if (neg.matchType === "PHRASE") {\n      if ((cand.matchType === "EXACT" || cand.matchType === "PHRASE") && containsContiguous(cand.tokens, neg.tokens)) return neg;\n    } else if (neg.matchType === "BROAD") {\n      if (neg.tokens.every(t => candSet.has(t))) return neg;\n    }\n  }\n  return null;\n}\n\nfunction formatForAdsApi(keyword, matchType) {\n  const clean = String(keyword).trim().replace(/^-+\\s*/, "").replace(/^\\[|\\]$/g, "").replace(/^"|"$/g, "").trim();\n  const mt = String(matchType || "Phrase").trim().toUpperCase();\n  if (mt === "EXACT") return `[${clean}]`;\n  if (mt === "PHRASE") return `"${clean}"`;\n  return clean;\n}\n\nfunction getOrCreateSharedList(registry, targetListName, effectiveDryRun) {\n  const key = targetListName.trim().toLowerCase();\n  if (registry.listsByName[key]) return registry.listsByName[key];\n  if (!CONFIG.CREATE_MISSING_LISTS) return null;\n  if (effectiveDryRun) {\n    Logger.log(`[DRY RUN] Would create shared list "${targetListName}" and attach to enabled Search campaigns.`);\n    const placeholder = { name: targetListName, entity: null, count: 0 };\n    registry.listsByName[key] = placeholder;\n    return placeholder;\n  }\n  const op = AdsApp.newNegativeKeywordListBuilder().withName(targetListName.trim()).build();\n  if (!op.isSuccessful()) {\n    Logger.log(`ERROR creating "${targetListName}": ${op.getErrors().join("; ")}`);\n    return null;\n  }\n  const newList = op.getResult();\n  if (CONFIG.AUTO_ATTACH_TO_SEARCH_CAMPAIGNS) {\n    const camps = AdsApp.campaigns()\n      .withCondition("campaign.status = ENABLED")\n      .withCondition("campaign.advertising_channel_type = SEARCH")\n      .get();\n    while (camps.hasNext()) {\n      try { camps.next().addNegativeKeywordList(newList); } catch (e) {}\n    }\n  }\n  const rec = { name: targetListName.trim(), entity: newList, count: 0 };\n  registry.listsByName[key] = rec;\n  return rec;\n}\n\nfunction pushNegativesToSharedList(registry, targetListName, formattedBatch, effectiveDryRun) {\n  const listObj = getOrCreateSharedList(registry, targetListName, effectiveDryRun);\n  if (!listObj) return false;\n  if (listObj.count + formattedBatch.length > CONFIG.MAX_KEYWORDS_PER_SHARED_LIST) {\n    Logger.log(`WARN: "${targetListName}" near 5,000 limit (${listObj.count}). Skipping batch.`);\n    return false;\n  }\n  if (effectiveDryRun || !listObj.entity) return true;\n  for (let i = 0; i < formattedBatch.length; i += 200) {\n    listObj.entity.addNegativeKeywords(formattedBatch.slice(i, i + 200));\n  }\n  listObj.count += formattedBatch.length;\n  return true;\n}\n\nfunction runInlineSync(registry, actionsLog, effectiveDryRun, currentCount) {\n  const batchesByList = {};\n  let queued = 0;\n  INLINE_APPROVED_NEGATIVES.forEach(item => {\n    if (currentCount + queued >= CONFIG.MAX_ADDITIONS_PER_RUN) return;\n    const kw = String(item.Keyword || "").trim();\n    const mt = String(item.MatchType || "Phrase").trim();\n    const targetList = String(item.TargetList || "Negative KWs - General Terms").trim();\n    if (!kw || isNegativeRedundant(kw, mt, registry.allNegatives)) return;\n    const formatted = formatForAdsApi(kw, mt);\n    const parsed = parseNegativeEntry(formatted, mt, targetList);\n    if (!parsed) return;\n    if (!batchesByList[targetList]) batchesByList[targetList] = [];\n    batchesByList[targetList].push({ formatted, logRow: [new Date(), "INLINE_STREAMLIT", kw, formatted, targetList, item.WastedSpend || 0, effectiveDryRun ? "DRY_RUN" : "ADDED", item.Reason || "Approved in Streamlit"] });\n    registry.allNegatives.push(parsed);\n    queued++;\n  });\n  let applied = 0;\n  Object.keys(batchesByList).forEach(ln => {\n    const itemsForList = batchesByList[ln];\n    if (pushNegativesToSharedList(registry, ln, itemsForList.map(x => x.formatted), effectiveDryRun)) {\n      itemsForList.forEach(x => actionsLog.push(x.logRow));\n      applied += itemsForList.length;\n    }\n  });\n  return applied;\n}\n\nfunction runSheetSync(registry, actionsLog, effectiveDryRun, currentCount) {\n  if (!CONFIG.SPREADSHEET_URL || CONFIG.SPREADSHEET_URL.includes("YOUR_SHEET_ID")) {\n    Logger.log("Skipping Sheet Sync: SPREADSHEET_URL not configured.");\n    return 0;\n  }\n  const ss = SpreadsheetApp.openByUrl(CONFIG.SPREADSHEET_URL);\n  const sheet = ss.getSheetByName(CONFIG.PENDING_TAB);\n  if (!sheet) return 0;\n  const values = sheet.getDataRange().getValues();\n  if (values.length < 2) return 0;\n\n  const headers = values[0].map(h => String(h).trim().toLowerCase());\n  const kwIdx = headers.indexOf("keyword");\n  const mtIdx = headers.indexOf("matchtype");\n  const listIdx = headers.indexOf("targetlist");\n  const statusIdx = headers.indexOf("status");\n  if (kwIdx === -1 || listIdx === -1) throw new Error("PendingNegatives tab needs: Keyword, MatchType, TargetList, Status");\n\n  const batchesByList = {};\n  const rowUpdates = [];\n  let added = 0;\n  for (let r = 1; r < values.length; r++) {\n    if (currentCount + added >= CONFIG.MAX_ADDITIONS_PER_RUN) break;\n    const status = statusIdx >= 0 ? String(values[r][statusIdx]).trim().toUpperCase() : "PENDING";\n    if (status && status !== "PENDING" && status !== "DRY_RUN_OK") continue;\n    const kw = String(values[r][kwIdx]).trim();\n    const mt = mtIdx >= 0 && values[r][mtIdx] ? String(values[r][mtIdx]).trim() : "Phrase";\n    const targetList = String(values[r][listIdx]).trim();\n    if (!kw || !targetList) continue;\n\n    const existing = isNegativeRedundant(kw, mt, registry.allNegatives);\n    if (existing) {\n      rowUpdates.push({ row: r + 1, status: `SKIPPED (In ${existing.listName})` });\n      continue;\n    }\n    const formatted = formatForAdsApi(kw, mt);\n    const parsed = parseNegativeEntry(formatted, mt, targetList);\n    if (!parsed) continue;\n    if (!batchesByList[targetList]) batchesByList[targetList] = [];\n    batchesByList[targetList].push({ row: r + 1, formatted, logRow: [new Date(), "SHEET_SYNC", kw, formatted, targetList, 0, effectiveDryRun ? "DRY_RUN" : "ADDED", "Streamlit Sheet Sync"] });\n    registry.allNegatives.push(parsed);\n    added++;\n  }\n  let applied = 0;\n  Object.keys(batchesByList).forEach(ln => {\n    const itemsForList = batchesByList[ln];\n    const ok = pushNegativesToSharedList(registry, ln, itemsForList.map(x => x.formatted), effectiveDryRun);\n    itemsForList.forEach(x => {\n      if (ok) {\n        rowUpdates.push({ row: x.row, status: effectiveDryRun ? "DRY_RUN_OK" : "ADDED" });\n        actionsLog.push(x.logRow);\n      } else {\n        rowUpdates.push({ row: x.row, status: "SKIPPED (List Full/Error)" });\n      }\n    });\n    if (ok) applied += itemsForList.length;\n  });\n  if (statusIdx >= 0 && !effectiveDryRun) {\n    rowUpdates.forEach(u => sheet.getRange(u.row, statusIdx + 1).setValue(u.status));\n  } else if (statusIdx >= 0 && effectiveDryRun && rowUpdates.length > 0) {\n    Logger.log(`[DRY RUN] Preserved PendingNegatives sheet Status column (${rowUpdates.length} rows previewed).`);\n  }\n  return applied;\n}\n\nfunction runAutoAudit(registry, actionsLog, effectiveDryRun, currentCount) {\n  const gaql = `\n    SELECT search_term_view.search_term, campaign.name, metrics.impressions, metrics.clicks, metrics.cost_micros, metrics.conversions\n    FROM search_term_view\n    WHERE segments.date DURING ${CONFIG.LOOKBACK_DURING}\n      AND campaign.status = \'ENABLED\'\n      AND campaign.advertising_channel_type = \'SEARCH\'\n      AND metrics.clicks >= ${CONFIG.MIN_CLICKS_FOR_AUDIT}\n      AND metrics.conversions = 0\n    ORDER BY metrics.cost_micros DESC\n    LIMIT 1000\n  `;\n  const rows = AdsApp.search(gaql);\n  const batchesByList = {};\n  const ambiguous = [];\n  let added = 0;\n\n  while (rows.hasNext() && currentCount + added < CONFIG.MAX_ADDITIONS_PER_RUN) {\n    const row = rows.next();\n    const term = row.searchTermView.searchTerm;\n    const cost = (row.metrics.costMicros || 0) / 1000000;\n    if (isAlreadyCovered(term, registry.allNegatives)) continue;\n\n    const tokens = tokenize(term);\n    const isCommercial = PROTECTED_COMMERCIAL.some(p => containsContiguous(tokens, tokenize(p)));\n    const isGeo = tokens.some(t => PROTECTED_GEOS.indexOf(t) !== -1);\n    const isSalaryBenchmark = B2B_SALARY_BENCHMARK_RE.test(term);\n    const isConnextBrand = CONNEXT_BRAND_RE.test(term);\n\n    let hitRule = null, hitTrigger = null;\n    for (const rule of DRIFT_RULES) {\n      const isJobRule = rule.targetList === "Job Applicant Exclusion";\n      if (isJobRule && isSalaryBenchmark) continue;\n      if (!rule.overrideBrand && isConnextBrand) continue;\n      if (!rule.overrideProtection && (isCommercial || isGeo)) continue;\n      const hit = rule.terms.find(t => containsContiguous(tokens, tokenize(t)));\n      if (hit) { hitRule = rule; hitTrigger = hit; break; }\n    }\n\n    if (hitRule) {\n      const formatted = formatForAdsApi(hitTrigger, hitRule.matchType);\n      const parsed = parseNegativeEntry(formatted, hitRule.matchType, hitRule.targetList);\n      if (parsed && !isAlreadyCovered(hitTrigger, registry.allNegatives)) {\n        if (!batchesByList[hitRule.targetList]) batchesByList[hitRule.targetList] = [];\n        batchesByList[hitRule.targetList].push({ formatted, logRow: [new Date(), "AUTO_RULE", term, formatted, hitRule.targetList, cost.toFixed(2), effectiveDryRun ? "DRY_RUN" : "ADDED", hitRule.driftType] });\n        registry.allNegatives.push(parsed);\n        added++;\n      }\n    } else if (CONFIG.GEMINI_API_KEY && !isCommercial && !isConnextBrand && cost >= CONFIG.MIN_COST_FOR_GEMINI) {\n      ambiguous.push({ search_term: term, cost: Number(cost.toFixed(2)) });\n    }\n  }\n\n  if (CONFIG.GEMINI_API_KEY && ambiguous.length > 0) {\n    const costByTerm = {};\n    ambiguous.forEach(a => { costByTerm[String(a.search_term).toLowerCase()] = a.cost; });\n    callGeminiClassifier(ambiguous.slice(0, 40)).forEach(item => {\n      if (!item || !item.exclude || currentCount + added >= CONFIG.MAX_ADDITIONS_PER_RUN) return;\n      const kw = String(item.recommended_negative || item.search_term || "").trim();\n      const mt = item.match_type || "Exact";\n      const tl = item.target_list || "Negative KWs - General Terms";\n      const formatted = formatForAdsApi(kw, mt);\n      const parsed = parseNegativeEntry(formatted, mt, tl);\n      if (!parsed) return;\n      const isProtComm = PROTECTED_COMMERCIAL.some(p => p.toLowerCase() === parsed.clean);\n      if (CONNEXT_BRAND_RE.test(parsed.clean) || isProtComm || UNSAFE_SINGLE_WORDS.has(parsed.clean)) return;\n      if (!isNegativeRedundant(parsed.clean, mt, registry.allNegatives)) {\n        const realCost = costByTerm[String(item.search_term || "").toLowerCase()] || item.cost || 0;\n        if (!batchesByList[tl]) batchesByList[tl] = [];\n        batchesByList[tl].push({ formatted, logRow: [new Date(), "AUTO_GEMINI", item.search_term, formatted, tl, Number(realCost).toFixed(2), effectiveDryRun ? "DRY_RUN" : "ADDED", item.reason || "Gemini mismatch"] });\n        registry.allNegatives.push(parsed);\n        added++;\n      }\n    });\n  }\n  let applied = 0;\n  Object.keys(batchesByList).forEach(ln => {\n    const itemsForList = batchesByList[ln];\n    if (pushNegativesToSharedList(registry, ln, itemsForList.map(x => x.formatted), effectiveDryRun)) {\n      itemsForList.forEach(x => actionsLog.push(x.logRow));\n      applied += itemsForList.length;\n    }\n  });\n  return applied;\n}\n\nfunction callGeminiClassifier(items) {\n  const url = `https://generativelanguage.googleapis.com/v1beta/models/${CONFIG.GEMINI_MODEL}:generateContent?key=${CONFIG.GEMINI_API_KEY}`;\n  const prompt = `Audit these 0-conversion Google Ads search terms for Connext Global (B2B offshore staffing). Never exclude commercial outsourcing/offshore staffing queries or Philippines/Colombia/India/Mexico unless job-seeker intent is present. Return ONLY valid JSON array: [{"search_term":"...","exclude":true,"recommended_negative":"...","match_type":"Exact","target_list":"Job Applicant Exclusion|COMPETITORS - Negative KWs|Generic Negative KWs|Negative KWs - General Terms","reason":"..."}]. Input: ${JSON.stringify(items)}`;\n  try {\n    const resp = UrlFetchApp.fetch(url, {\n      method: "post",\n      contentType: "application/json",\n      payload: JSON.stringify({ contents: [{ parts: [{ text: prompt }] }], generationConfig: { responseMimeType: "application/json" } }),\n      muteHttpExceptions: true,\n    });\n    if (resp.getResponseCode() !== 200) {\n      Logger.log(`Gemini HTTP ${resp.getResponseCode()}: ${resp.getContentText().slice(0, 200)}`);\n      return [];\n    }\n    const text = JSON.parse(resp.getContentText()).candidates[0].content.parts[0].text.replace(/^```(?:json)?\\s*|\\s*```$/gi, "").trim();\n    const parsed = JSON.parse(text);\n    return Array.isArray(parsed) ? parsed : [];\n  } catch (e) {\n    Logger.log(`Gemini call skipped: ${e.message}`);\n    return [];\n  }\n}\n\nfunction appendToAuditLog(rows) {\n  if (!CONFIG.SPREADSHEET_URL || CONFIG.SPREADSHEET_URL.includes("YOUR_SHEET_ID")) return;\n  const ss = SpreadsheetApp.openByUrl(CONFIG.SPREADSHEET_URL);\n  let sheet = ss.getSheetByName(CONFIG.AUDIT_LOG_TAB);\n  if (!sheet) {\n    sheet = ss.insertSheet(CONFIG.AUDIT_LOG_TAB);\n    sheet.appendRow(["Timestamp", "Source", "SearchTerm", "AddedNegative", "TargetSharedList", "WastedSpend", "Status", "Reason"]);\n  }\n  sheet.getRange(sheet.getLastRow() + 1, 1, rows.length, rows[0].length).setValues(rows);\n}\n\nfunction sendSummaryEmail(rows, effectiveDryRun) {\n  if (!CONFIG.EMAIL_RECIPIENT) return;\n  const tag = effectiveDryRun ? "[DRY RUN]" : "[APPLIED]";\n  const body = rows.map(r => `${r[3]} -> ${r[4]} | $${r[5]} | ${r[7]}`).join("\\n");\n  MailApp.sendEmail(CONFIG.EMAIL_RECIPIENT, `${tag} Connext Negative Sync: ${rows.length} terms`, body);\n}\n'


def _ppc_tokenize(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", str(text or "").lower())
    return [t for t in cleaned.split() if t]


def _ppc_contains_contiguous(haystack: list[str], needle: list[str]) -> bool:
    n = len(needle)
    if n == 0 or n > len(haystack):
        return False
    for i in range(len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return True
    return False


def _ppc_detect_header_row(df_preview: pd.DataFrame) -> int:
    markers = {
        "search term", "término de búsqueda", "termino de busqueda", "query",
        "keyword", "negative keyword", "palabra clave negativa", "palabra clave",
        "campaign", "campaña", "cost", "clicks", "impr.",
    }
    for idx, row in df_preview.iterrows():
        vals = {str(v).strip().lower() for v in row.values if pd.notna(v)}
        if vals & markers:
            return int(idx)
    return 0


def parse_google_ads_tabular_upload(uploaded_file) -> pd.DataFrame:
    """Safely parses Google Ads CSV/TSV/XLSX exports, auto-skipping 2-row metadata headers & UTF-16LE encodings."""
    raw_bytes = uploaded_file.getvalue()
    name = uploaded_file.name.lower()
    if name.endswith((".xlsx", ".xls")):
        xl = pd.ExcelFile(io.BytesIO(raw_bytes))
        preview = xl.parse(xl.sheet_names[0], header=None, nrows=12)
        hdr = _ppc_detect_header_row(preview)
        return xl.parse(xl.sheet_names[0], header=hdr, dtype=str)

    text = None
    for enc in ("utf-8-sig", "utf-16", "utf-16-le", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            if "\x00" in text[:200]:
                continue
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError(f"Could not decode file: {uploaded_file.name}")

    lines = text.splitlines()
    sample = "\n".join(lines[:15])
    sep = "\t" if sample.count("\t") > sample.count(",") else ","
    markers = {
        "search term", "término de búsqueda", "termino de busqueda", "query",
        "keyword", "negative keyword", "palabra clave negativa", "palabra clave",
        "campaign", "campaña", "cost", "clicks",
    }
    header_idx = 0
    for idx, line in enumerate(lines[:12]):
        cols = {c.strip().strip('"').lower() for c in line.split(sep)}
        if cols & markers:
            header_idx = idx
            break
    return pd.read_csv(
        io.StringIO("\n".join(lines[header_idx:])),
        sep=sep,
        dtype=str,
        on_bad_lines="skip",
    )


def _ppc_parse_num_series(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace(r"[\$€£,%<>]", "", regex=True)
        .str.replace("--", "0", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce").fillna(0.0)


def normalize_google_ads_search_terms(df: pd.DataFrame) -> pd.DataFrame:
    """Normalizes Google Ads Search Terms exports (EN/ES/API) and aggregates duplicates cleanly."""
    col_map = {str(c).strip().lower(): c for c in df.columns}

    def _pick(cands: list[str]) -> str | None:
        for cand in cands:
            if cand in col_map:
                return col_map[cand]
        for k, orig in col_map.items():
            for cand in cands:
                if cand in k:
                    return orig
        return None

    st_col = _pick(["search term", "término de búsqueda", "termino de busqueda", "query", "search_term"])
    if not st_col:
        raise ValueError(f"Could not find a 'Search term' column. Found columns: {list(df.columns)[:12]}")

    out = pd.DataFrame()
    out["search_term"] = df[st_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip().str.lower()
    out = out[
        out["search_term"].ne("")
        & ~out["search_term"].str.lower().str.startswith(("total:", "nan", "--", "all search terms"))
    ].copy()
    if out.empty:
        return pd.DataFrame(columns=["search_term", "campaigns", "ads_status", "impressions", "clicks", "cost", "conversions"])

    camp_col = _pick(["campaign", "campaña", "campana"])
    out["campaign"] = df.loc[out.index, camp_col].fillna("Unknown").astype(str) if camp_col else "All"

    status_col = _pick(["added/excluded", "añadida/excluida", "status"])
    out["ads_status"] = df.loc[out.index, status_col].fillna("").astype(str) if status_col else ""

    for target, cands in [
        ("impressions", ["impr.", "impressions", "impresiones"]),
        ("clicks", ["clicks", "clics"]),
        ("cost", ["cost", "coste", "costo", "spend"]),
        ("conversions", ["conversions", "conversiones", "conv."]),
    ]:
        src = _pick(cands)
        out[target] = _ppc_parse_num_series(df.loc[out.index, src]) if src else 0.0

    agg = (
        out.groupby("search_term", as_index=False)
        .agg(
            campaigns=("campaign", lambda s: ", ".join(sorted({str(x).strip() for x in s if str(x).strip() and str(x).lower() != "nan"})[:3])),
            ads_status=("ads_status", lambda s: ", ".join(sorted({str(x).strip() for x in s if str(x).strip() and str(x).lower() != "nan"}))),
            impressions=("impressions", "sum"),
            clicks=("clicks", "sum"),
            cost=("cost", "sum"),
            conversions=("conversions", "sum"),
        )
        .sort_values(["cost", "clicks", "impressions"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return agg


def _ppc_parse_single_neg(raw: str, list_name: str, explicit_mt: str = "") -> dict | None:
    s = str(raw or "").strip()
    if not s or s.lower() in {"nan", "--"} or s.lower().startswith("total:"):
        return None
    # Strip leading '-' used by Google Ads Editor exports (e.g. -"work from home", -[exact], -jobs)
    s_core = re.sub(r"^\s*-+\s*", "", s)
    mt_low = str(explicit_mt or "").strip().lower()
    if s_core.startswith("[") and s_core.endswith("]"):
        match_type = "Exact"
        clean_text = s_core[1:-1].strip().lower()
    elif s_core.startswith('"') and s_core.endswith('"'):
        match_type = "Phrase"
        clean_text = s_core[1:-1].strip().lower()
    else:
        clean_text = s_core.strip().strip('"').strip("[]").lower()
        if "exact" in mt_low:
            match_type = "Exact"
        elif "phrase" in mt_low or "frase" in mt_low:
            match_type = "Phrase"
        else:
            match_type = "Broad"
    tokens = _ppc_tokenize(clean_text)
    if not tokens:
        return None
    return {
        "list_name": list_name.strip() or "Uploaded Negative List",
        "raw_keyword": s,
        "clean_text": " ".join(tokens),
        "match_type": match_type,
        "tokens": tokens,
    }


def _ppc_extract_negs_from_df(df: pd.DataFrame, default_list_name: str) -> list[dict]:
    if df is None or df.empty:
        return []
    col_map = {str(c).strip().lower(): c for c in df.columns}
    kw_col = next(
        (col_map[k] for k in col_map if any(m in k for m in ("negative keyword", "keyword", "palabra clave", "term"))),
        df.columns[0],
    )
    mt_col = next((col_map[k] for k in col_map if "match" in k or "concordancia" in k or "criterion type" in k), None)
    ln_col = next((col_map[k] for k in col_map if any(m in k for m in ("list", "lista", "shared set"))), None)
    out = []
    for _, row in df.iterrows():
        raw_kw = str(row.get(kw_col, "")).strip()
        if not raw_kw or raw_kw.lower() in {"nan", "--"} or raw_kw.lower().startswith("total:"):
            continue
        lname = str(row.get(ln_col, default_list_name)).strip() if ln_col else default_list_name
        if not lname or lname.lower() == "nan":
            lname = default_list_name
        exp_mt = str(row.get(mt_col, "")).strip() if mt_col else ""
        rec = _ppc_parse_single_neg(raw_kw, lname, exp_mt)
        if rec:
            out.append(rec)
    return out


def parse_existing_negative_lists_uploads(uploaded_files, pasted_text: str = "") -> list[dict]:
    """Parses multiple uploaded negative list files (.csv/.xlsx multi-tab/.txt) plus optional pasted keywords."""
    negatives: list[dict] = []
    for f in (uploaded_files or []):
        default_name = re.sub(r"\.(csv|tsv|xlsx|xls|txt)$", "", f.name, flags=re.I)
        low_n = f.name.lower()
        if low_n.endswith(".txt"):
            for ln in f.getvalue().decode("utf-8-sig", errors="ignore").splitlines():
                rec = _ppc_parse_single_neg(ln, default_name)
                if rec:
                    negatives.append(rec)
        elif low_n.endswith((".xlsx", ".xls")):
            xl = pd.ExcelFile(io.BytesIO(f.getvalue()))
            for sh in xl.sheet_names:
                prev = xl.parse(sh, header=None, nrows=10)
                hdr = _ppc_detect_header_row(prev)
                df_sh = xl.parse(sh, header=hdr, dtype=str)
                sh_name = sh if len(xl.sheet_names) > 1 else default_name
                negatives.extend(_ppc_extract_negs_from_df(df_sh, sh_name))
        else:
            df_csv = parse_google_ads_tabular_upload(f)
            negatives.extend(_ppc_extract_negs_from_df(df_csv, default_name))

    if str(pasted_text or "").strip():
        for ln in str(pasted_text).splitlines():
            rec = _ppc_parse_single_neg(ln, "Pasted Existing Negatives")
            if rec:
                negatives.append(rec)

    seen = set()
    deduped = []
    for item in negatives:
        sig = (item["list_name"].lower(), item["clean_text"], item["match_type"])
        if sig not in seen:
            seen.add(sig)
            deduped.append(item)
    return deduped


def _ppc_find_existing_coverage(term: str, exact_idx: dict, phrase_negs: list[dict], broad_negs: list[dict]) -> dict | None:
    st_tokens = _ppc_tokenize(term)
    if not st_tokens:
        return None
    st_norm = " ".join(st_tokens)
    st_set = set(st_tokens)
    if st_norm in exact_idx:
        return exact_idx[st_norm][0]
    for neg in phrase_negs:
        if _ppc_contains_contiguous(st_tokens, neg["tokens"]):
            return neg
    for neg in broad_negs:
        if set(neg["tokens"]).issubset(st_set):
            return neg
    return None


def _ppc_detect_sector(term: str) -> str:
    tokens = _ppc_tokenize(term)
    for sec, kws in PPC_SECTOR_MAP.items():
        for kw in kws:
            if _ppc_contains_contiguous(tokens, _ppc_tokenize(kw)):
                return sec
    return "General B2B / Unclassified"


def _ppc_has_phrase(tokens: list[str], phrases: list[str]) -> str | None:
    for p in phrases:
        if _ppc_contains_contiguous(tokens, _ppc_tokenize(p)):
            return p
    return None


def _ppc_clean_keyword(kw: str) -> str:
    return re.sub(r"^\s*-+\s*", "", str(kw or "").strip()).strip("[]").strip('"').strip().lower()


def _ppc_format_negative(kw: str, match_type: str) -> str:
    clean = _ppc_clean_keyword(kw)
    mt = str(match_type or "Phrase").strip().lower()
    if mt == "exact":
        return f"[{clean}]"
    if mt == "phrase":
        return f'"{clean}"'
    return clean


def run_connext_ppc_search_term_audit(
    df_st: pd.DataFrame,
    existing_negatives: list[dict],
    min_waste_cost: float = 15.0,
    min_clicks_review: int = 2,
    brand_regex: str = DEFAULT_BRAND_REGEX,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Runs Connext Global's full B2B PPC Negative Keyword Audit with match-type-aware deduplication,
    Drift Type 1/2/3 routing, commercial & geo protection guardrails, and 1-3 gram waste rollup.
    """
    exact_idx: dict[str, list[dict]] = {}
    phrase_negs, broad_negs = [], []
    for neg in existing_negatives:
        if neg["match_type"] == "Exact":
            exact_idx.setdefault(neg["clean_text"], []).append(neg)
        elif neg["match_type"] == "Phrase":
            phrase_negs.append(neg)
        else:
            broad_negs.append(neg)

    brand_pat = compile_safe_pipe_regex(brand_regex)
    records = []

    for _, row in df_st.iterrows():
        term = str(row["search_term"]).strip()
        tokens = _ppc_tokenize(term)
        cost = float(row["cost"])
        clicks = float(row["clicks"])
        impr = float(row["impressions"])
        convs = float(row["conversions"])
        sector = _ppc_detect_sector(term)

        # 1. Existing shared negative list coverage (Exact / Phrase / Broad whole-token check)
        cov = _ppc_find_existing_coverage(term, exact_idx, phrase_negs, broad_negs)
        if cov:
            records.append({
                "search_term": term,
                "status": "Already Covered",
                "covered_by_list": cov["list_name"],
                "covered_by_kw": cov["raw_keyword"],
                "recommended_negative": "",
                "match_type": "",
                "target_list": cov["list_name"],
                "drift_type": "Already Blocked",
                "sector": sector,
                "reason": f"Blocked by {cov['raw_keyword']} ({cov['match_type']}) in '{cov['list_name']}'",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": False,
            })
            continue

        # 2. Protect converting queries
        if convs > 0:
            records.append({
                "search_term": term,
                "status": "Protected (Converting)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": "", "match_type": "", "target_list": "",
                "drift_type": "Clean", "sector": sector,
                "reason": f"Converted ({convs:g} conv.)",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": False,
            })
            continue

        # 3. Drift Type 2: Job Applicant Intent (Overrides geo & brand protection - e.g. 'connext jobs' or 'philippines jobs')
        job_hit = _ppc_has_phrase(tokens, PPC_JOB_SEEKER_PHRASES)
        if job_hit and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(term):
            rec_kw = job_hit if len(_ppc_tokenize(job_hit)) <= 3 else term.lower()
            mt = "Phrase" if rec_kw == job_hit else "Exact"
            records.append({
                "search_term": term,
                "status": "Exclude (Net-New)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": rec_kw,
                "match_type": mt,
                "target_list": "Job Applicant Exclusion",
                "drift_type": "Drift Type 2: Job Seeker",
                "sector": sector,
                "reason": f"Job-seeker signal '{job_hit}'",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": True,
            })
            continue

        # 3b. Non-Buyer HR / Contact Number / Office Address Lookups (overrides Brand protection)
        contact_hit = _ppc_has_phrase(tokens, PPC_NON_BUYER_CONTACT_LOOKUPS)
        if contact_hit:
            records.append({
                "search_term": term,
                "status": "Exclude (Net-New)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": contact_hit,
                "match_type": "Phrase",
                "target_list": "Negative KWs - General Terms",
                "drift_type": "Drift Type 2: HR / Directory Lookup",
                "sector": sector,
                "reason": f"Non-buyer contact/directory signal '{contact_hit}'",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": True,
            })
            continue

        # 4. Protect clean Connext branded searches (non-job-seeker, non-directory)
        if brand_pat and brand_pat.search(term):
            records.append({
                "search_term": term,
                "status": "Protected (Connext Brand)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": "", "match_type": "", "target_list": "",
                "drift_type": "Clean", "sector": sector,
                "reason": "Clean Connext Global branded query",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": False,
            })
            continue

        # 5. Drift Type 1: Competitor Brands & System/Contact Lookups
        comp_hit = _ppc_has_phrase(tokens, PPC_COMPETITOR_AND_BRAND_DRIFT)
        if comp_hit:
            records.append({
                "search_term": term,
                "status": "Exclude (Net-New)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": comp_hit,
                "match_type": "Phrase",
                "target_list": "COMPETITORS - Negative KWs",
                "drift_type": "Drift Type 1: Competitor / Brand",
                "sector": sector,
                "reason": f"Competitor/system brand signal '{comp_hit}'",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": True,
            })
            continue

        # 6. Check Commercial & Delivery Geo Guardrails
        comm_hit = _ppc_has_phrase(tokens, PPC_PROTECTED_COMMERCIAL_PHRASES)
        has_geo = bool(set(tokens) & PPC_PROTECTED_GEO_TOKENS)

        # 7. Drift Type 3: Generic / DIY / Free / Academic / Macro BPO Drift
        # Hard non-buyer modifiers (free, template, pdf, course, tutorial, wikipedia, reddit, etc.) override vertical terms like "medical billing"
        gen_hit = _ppc_has_phrase(tokens, PPC_GENERIC_AND_MACRO_DRIFT)
        _has_explicit_buyer_word = bool(re.search(r"\b(outsourc\w*|staffing|agency|company|companies|provider|partner|hire|hiring|pricing|cost)\b", term, re.I))
        _soft_macro_only = gen_hit in {"what is", "definition", "meaning", "news", "list of bpo"}
        if gen_hit and (not _soft_macro_only or not _has_explicit_buyer_word):
            records.append({
                "search_term": term,
                "status": "Exclude (Net-New)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": gen_hit,
                "match_type": "Phrase",
                "target_list": "Generic Negative KWs",
                "drift_type": "Drift Type 3: Generic / Macro",
                "sector": sector,
                "reason": f"Non-commercial/informational signal '{gen_hit}'",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": True,
            })
            continue

        # 8. Off-topic consumer / local PH noise check
        if OFF_TOPIC_NOISE_RE.search(term) or is_local_ph_or_student_noise(term):
            records.append({
                "search_term": term,
                "status": "Exclude (Net-New)",
                "covered_by_list": "", "covered_by_kw": "",
                "recommended_negative": term.lower(),
                "match_type": "Exact",
                "target_list": "Negative KWs - General Terms",
                "drift_type": "Drift Type 3: Off-Topic / Local",
                "sector": sector,
                "reason": "Off-topic consumer or local student/directory query",
                "campaigns": row.get("campaigns", ""),
                "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
                "approve": True,
            })
            continue

        # 9. Remaining: Protected B2B / Geo OR High-Spend Zero-Conv Review
        if comm_hit or has_geo:
            st_lbl = "Protected (B2B / Geo)"
            rsn = f"Protected B2B intent ('{comm_hit or 'delivery geo'}')"
            rec_neg, rec_mt, rec_list, drift_lbl = "", "", "", "Clean"
        elif cost >= float(min_waste_cost) and clicks >= int(min_clicks_review):
            st_lbl = "Review (0-Conv Spend)"
            rsn = f"Spent ${cost:,.2f} across {int(clicks)} clicks with 0 conversions"
            rec_neg, rec_mt, rec_list, drift_lbl = term.lower(), "Exact", "Negative KWs - General Terms", "Needs Review"
        else:
            st_lbl = "Clean / Low Volume"
            rsn = "No drift rule triggered"
            rec_neg, rec_mt, rec_list, drift_lbl = "", "", "", "Clean"

        records.append({
            "search_term": term,
            "status": st_lbl,
            "covered_by_list": "", "covered_by_kw": "",
            "recommended_negative": rec_neg,
            "match_type": rec_mt,
            "target_list": rec_list,
            "drift_type": drift_lbl,
            "sector": sector,
            "reason": rsn,
            "campaigns": row.get("campaigns", ""),
            "cost": cost, "clicks": clicks, "impressions": impr, "conversions": convs,
            "approve": False,
        })

    _audit_cols = [
        "search_term", "status", "covered_by_list", "covered_by_kw",
        "recommended_negative", "match_type", "target_list", "drift_type",
        "sector", "reason", "campaigns", "cost", "clicks", "impressions",
        "conversions", "approve",
    ]
    _ng_cols = ["N-Gram", "Words", "Queries", "Clicks", "Impressions", "Cost ($)", "Safety Check"]
    if not records:
        return pd.DataFrame(columns=_audit_cols), pd.DataFrame(columns=_ng_cols)

    audit_df = pd.DataFrame(records)

    # N-Gram Waste Rollup (1-, 2-, 3-grams across non-converting, non-covered queries)
    ng_stop = {"in", "of", "for", "to", "the", "and", "a", "an", "on", "at", "by", "with", "near", "me", "from", "how", "is", "are"}
    sub_ng = audit_df[(audit_df["conversions"] == 0) & (audit_df["status"] != "Already Covered")]
    ng_stats: dict[str, dict] = {}
    for _, r in sub_ng.iterrows():
        toks = [t for t in _ppc_tokenize(r["search_term"]) if t not in ng_stop and len(t) > 2]
        seen_q = set()
        for n in (1, 2, 3):
            for i in range(len(toks) - n + 1):
                ng = " ".join(toks[i : i + n])
                if ng not in seen_q:
                    seen_q.add(ng)
                    if ng not in ng_stats:
                        ng_stats[ng] = {"N-Gram": ng, "Words": n, "Queries": 0, "Clicks": 0.0, "Impressions": 0.0, "Cost ($)": 0.0}
                    ng_stats[ng]["Queries"] += 1
                    ng_stats[ng]["Clicks"] += float(r["clicks"])
                    ng_stats[ng]["Impressions"] += float(r["impressions"])
                    ng_stats[ng]["Cost ($)"] += float(r["cost"])

    if ng_stats:
        ngram_df = pd.DataFrame(list(ng_stats.values()))
        ngram_df = ngram_df[ngram_df["Queries"] >= 2].copy()
        if not ngram_df.empty:
            ngram_df["Safety Check"] = ngram_df["N-Gram"].apply(
                lambda g: "Caution (Core B2B/Geo Word — Use Exact/Longer Phrase)"
                if (g in PPC_UNSAFE_SINGLE_WORD_NGRAMS or any(g == p for p in PPC_PROTECTED_COMMERCIAL_PHRASES))
                else "Safe Phrase Candidate"
            )
            ngram_df = ngram_df.sort_values(["Cost ($)", "Queries"], ascending=[False, False]).head(50).reset_index(drop=True)
        else:
            ngram_df = pd.DataFrame(columns=["N-Gram", "Words", "Queries", "Clicks", "Impressions", "Cost ($)", "Safety Check"])
    else:
        ngram_df = pd.DataFrame(columns=["N-Gram", "Words", "Queries", "Clicks", "Impressions", "Cost ($)", "Safety Check"])

    return audit_df, ngram_df


@st.cache_data(ttl=86400, show_spinner=False)
def run_gemini_ppc_negative_audit(terms_json: str, api_key: str) -> tuple[list[dict], str]:
    """Uses native REST Gemini helper (zero extra dependencies) to semantically classify ambiguous 0-conv search terms."""
    prompt = f"""You are an Algorithmic B2B PPC Negative Keyword Auditor for Connext Global Solutions (US-focused offshore & nearshore staffing across Philippines, Colombia, India, Mexico for Category A: Healthcare/RCM, Category B: Finance/Accounting, Category C: Tech/IT, Category D: Customer Care/Back Office).

Review these 0-conversion Google Ads search terms and flag ONLY clear B2B intent mismatches.
STRICT RULES:
1. NEVER exclude valid B2B commercial outsourcing/offshore staffing/dedicated team queries (e.g., "us companies looking for outsourcing partners", "offshore accounting").
2. PROTECT delivery geos (Philippines, Colombia, India, Mexico) UNLESS job-seeker/career intent is present.
3. Route each flagged exclusion to one exact shared list:
   - "Job Applicant Exclusion" (Drift Type 2: Job Seekers / careers / portals)
   - "COMPETITORS - Negative KWs" (Drift Type 1: Rival BPOs / software/hardware brand mismatches / contact lookups)
   - "Generic Negative KWs" (Drift Type 3: DIY / free / academic / macro BPO listicles)
   - "Negative KWs - General Terms" (Other clear non-B2B consumer/irrelevant drift)
4. Return ONLY a strict JSON array of objects:
[{{"search_term":"exact input","exclude":true,"recommended_negative":"root phrase or exact term","match_type":"Phrase","target_list":"...","reason":"<=12 words"}}]

SEARCH TERMS:
{terms_json}"""
    raw_txt, mod_id = query_gemini_deep_ai(prompt, api_key, mode="fast", response_mime_type="application/json")
    if not raw_txt:
        return [], mod_id
    parsed = _parse_json_from_llm(raw_txt)
    if not isinstance(parsed, list):
        return [], f"Could not parse Gemini JSON response ({mod_id})."
    return [x for x in parsed if isinstance(x, dict)], mod_id


def build_connext_google_ads_negative_script(
    approved_payload: list[dict] | None = None,
    default_mode: str = "SYNC_FROM_SHEET",
    sheet_url: str = "https://docs.google.com/spreadsheets/d/YOUR_SHEET_ID_HERE/edit",
    email_recipient: str = "",
) -> str:
    """Generates a production-ready, GAQL-based Google Ads Script for automated Shared Negative List syncing & daily auto-auditing."""
    inline_json = json.dumps(approved_payload or [], indent=2)
    safe_mode = json.dumps(str(default_mode or "SYNC_FROM_SHEET"), ensure_ascii=True)[1:-1]
    safe_sheet = json.dumps(
        str(sheet_url or "https://docs.google.com/spreadsheets/d/YOUR_SHEET_ID_HERE/edit"),
        ensure_ascii=True,
    )[1:-1]
    safe_email = json.dumps(str(email_recipient or ""), ensure_ascii=True)[1:-1]
    return (
        _CONNEXT_ADS_SCRIPT_TEMPLATE
        .replace("__DEFAULT_MODE__", safe_mode)
        .replace("__SHEET_URL__", safe_sheet)
        .replace("__EMAIL_RECIPIENT__", safe_email)
        .replace("__INLINE_JSON__", inline_json)
    )


# ==============================================================================
# GOOGLE CORE UPDATES IMPACT LAB (2025–2026) — OFFICIAL REGISTRY, PILLARS & ENGINE
# ==============================================================================
# Verified directly against Google Search Status Dashboard (status.search.google.com) as of Dec 16, 2026
GOOGLE_CORE_UPDATES_2025_2026 = [
    {
        "id": "dec_2026_core",
        "name": "December 2026 Core Update",
        "short_label": "Dec 2026 Core",
        "year": 2026,
        "type": "Core Update",
        "start": "2026-12-02",
        "end": None,
        "duration_label": "Rolling Out (Up to 3 wks)",
        "status": "Active / Rolling Out",
        "focus": "Pre-announced Nov 24, 2026; Google confirmed Dec 16 that rollout began Dec 2, 2026 (up to 3 weeks). Targets longer & more complex queries and personalized search results.",
    },
    {
        "id": "nov_2026_core",
        "name": "November 2026 Core Update",
        "short_label": "Nov 2026 Core",
        "year": 2026,
        "type": "Core Update",
        "start": "2026-11-10",
        "end": "2026-11-24",
        "duration_label": "13d 20h",
        "status": "Completed",
        "focus": "Global, all languages; longest classic Search core update of 2026 designed to surface more relevant, satisfying content.",
    },
    {
        "id": "may_2026_core",
        "name": "May 2026 Core Update",
        "short_label": "May 2026 Core",
        "year": 2026,
        "type": "Core Update",
        "start": "2026-05-21",
        "end": "2026-06-02",
        "duration_label": "11d 21h",
        "status": "Completed",
        "focus": "Second broad core update of 2026; high industry-wide SERP volatility across commercial & editorial B2B queries.",
    },
    {
        "id": "mar_2026_core",
        "name": "March 2026 Core Update",
        "short_label": "Mar 2026 Core",
        "year": 2026,
        "type": "Core Update",
        "start": "2026-03-27",
        "end": "2026-04-08",
        "duration_label": "12d 4h",
        "status": "Completed",
        "focus": "First classic Search core update of 2026; staged rollout immediately following the March 24–25 spam update.",
    },
    {
        "id": "feb_2026_discover",
        "name": "February 2026 Discover Core Update",
        "short_label": "Feb 2026 Discover",
        "year": 2026,
        "type": "Discover Core",
        "start": "2026-02-05",
        "end": "2026-02-27",
        "duration_label": "21d 17h",
        "status": "Completed",
        "focus": "First-ever dedicated Google Discover core update (US English); rewards original, in-depth journalism & expertise.",
    },
    {
        "id": "dec_2025_core",
        "name": "December 2025 Core Update",
        "short_label": "Dec 2025 Core",
        "year": 2025,
        "type": "Core Update",
        "start": "2025-12-11",
        "end": "2025-12-29",
        "duration_label": "18d 2h",
        "status": "Completed",
        "focus": "Year-end global core update spanning 18 days across December holidays; re-evaluated helpfulness & site authority.",
    },
    {
        "id": "jun_2025_core",
        "name": "June 2025 Core Update",
        "short_label": "Jun 2025 Core",
        "year": 2025,
        "type": "Core Update",
        "start": "2025-06-30",
        "end": "2025-07-17",
        "duration_label": "16d 18h",
        "status": "Completed",
        "focus": "First core update after public AI Mode expansion; major re-ranking of informational guides, YMYL & B2B service pages.",
    },
    {
        "id": "mar_2025_core",
        "name": "March 2025 Core Update",
        "short_label": "Mar 2025 Core",
        "year": 2025,
        "type": "Core Update",
        "start": "2025-03-13",
        "end": "2025-03-27",
        "duration_label": "13d 21h",
        "status": "Completed",
        "focus": "First core update of 2025; regular global broad core ranking system recalibration.",
    },
]

GOOGLE_SPAM_UPDATES_2025_2026 = [
    {"name": "Dec 2026 Spam Update", "start": "2026-12-08", "end": "2026-12-09", "year": 2026},
    {"name": "Sep 2026 Spam Update", "start": "2026-09-24", "end": "2026-10-08", "year": 2026},
    {"name": "Aug 2026 Spam Update", "start": "2026-08-18", "end": "2026-08-21", "year": 2026},
    {"name": "Jun 2026 Spam Update", "start": "2026-06-24", "end": "2026-06-26", "year": 2026},
    {"name": "Mar 2026 Spam Update", "start": "2026-03-24", "end": "2026-03-25", "year": 2026},
    {"name": "Aug 2025 Spam Update", "start": "2025-08-26", "end": "2025-09-22", "year": 2025},
]

# 10 Connext B2B Pillar Topics & 83 Granular Industry/Segment Subtopics for Core Update Filtering
CORE_UPDATE_PILLAR_TAXONOMY = [
    ("Healthcare & Revenue Cycle (RCM)", [
        ("Medical Billing Outsourcing", r"\b(?:medical\s+billing|medical\s+billers?|physician\s+billing|healthcare\s+billing|patient\s+billing)\b"),
        ("Medical Coding (ICD-10 / CPT)", r"\b(?:medical\s+coding|medical\s+coders?|icd-?10|cpt\s+cod\w*|clinical\s+coding)\b"),
        ("Revenue Cycle Management (RCM)", r"\b(?:revenue\s+cycle|rcm\b|healthcare\s+rcm|medical\s+rcm)\b"),
        ("Prior Authorization Outsourcing", r"\b(?:prior\s+auth\w*|pre-?authorization|medical\s+authorization)\b"),
        ("Healthcare Credentialing & Enrollment", r"\b(?:credentialing|provider\s+enrollment|payer\s+enrollment)\b"),
        ("Medical Claims & Denial Management", r"\b(?:claims\s+management|denial\s+management|medical\s+claims|ar\s+follow[- ]?up|charge\s+entry)\b"),
        ("Dental Billing & Coding", r"\b(?:dental\s+billing|dental\s+coding|dental\s+outsourc\w*|dental\s+virtual\s+assistant|dental\s+rcm)\b"),
        ("Virtual Medical Assistants (VMA) & HIPAA", r"\b(?:virtual\s+medical\s+assistant|vma\b|hipaa\s+compliant|hipaa\s+outsourc\w*|medical\s+scribe)\b"),
        ("Virtual Nursing & Clinical Support", r"\b(?:virtual\s+nurs\w*|telehealth\s+staff\w*|remote\s+nurs\w*|clinical\s+support)\b"),
        ("Remote Patient Monitoring (RPM)", r"\b(?:remote\s+patient\s+monitoring|remote\s+monitoring|\brpm\b|chronic\s+care\s+management)\b"),
        ("Patient Scheduling, Intake & Eligibility", r"\b(?:patient\s+scheduling|patient\s+intake|eligibility\s+verification|insurance\s+verification|medical\s+receptionist)\b"),
        ("Healthcare Software & EHR / EMR Support", r"\b(?:healthcare\s+software|healthtech|\behr\b|\bemr\b|epic\s+billing|athenahealth|kareo|eclinicalworks|healthcare\s+bpo|healthcare\s+outsourc\w*|healthcare\s+staffing)\b"),
    ]),
    ("Finance, Accounting & Tax", [
        ("Offshore & Outsourced Accounting", r"\b(?:offshore\s+accounting|outsourced?\s+accounting|accounting\s+outsourc\w*|accounting\s+staffing|finance\s+and\s+accounting)\b"),
        ("Bookkeeping & Month-End Close", r"\b(?:bookkeeping|bookkeepers?|month[- ]end\s+close|bank\s+reconciliation|general\s+ledger)\b"),
        ("Certified Public Accountants (CPAs)", r"\b(?:\bcpa\b|\bcpas\b|certified\s+public\s+accountant|cpa\s+firm\s+outsourc\w*|offshore\s+cpa)\b"),
        ("Outsourced Controllers & Fractional CFO", r"\b(?:controller|financial\s+controller|fractional\s+cfo|outsourced\s+cfo)\b"),
        ("Accounts Payable (AP) & Receivable (AR)", r"\b(?:accounts\s+payable|accounts\s+receivable|\bap/ar\b|invoice\s+processing|billing\s+specialist)\b"),
        ("Payroll Processing & Global Payroll", r"\b(?:payroll\s+outsourc\w*|global\s+payroll|payroll\s+processing|payroll\s+specialist|offshore\s+payroll)\b"),
        ("Tax Preparation & Audit Support", r"\b(?:tax\s+prep\w*|tax\s+outsourc\w*|tax\s+support|audit\s+support|financial\s+audit)\b"),
        ("Debt Collection & Credit Control", r"\b(?:debt\s+collection|collections\s+outsourc\w*|credit\s+control|accounts\s+recovery)\b"),
        ("Accounting Software (QuickBooks / NetSuite / Xero)", r"\b(?:quickbooks|netsuite|xero|accounting\s+software|sage\s+intacct)\b"),
        ("Financial Services & FP&A Analytics", r"\b(?:financial\s+services|financial\s+analyst|fp&a|finance\s+outsourc\w*|finance\s+team)\b"),
    ]),
    ("Tech, IT, Software & AI Staffing", [
        ("Offshore & Nearshore Software Developers", r"\b(?:software\s+develop\w*|offshore\s+develop\w*|nearshore\s+develop\w*|software\s+engineer\w*|remote\s+develop\w*|full[- ]stack)\b"),
        ("AI Staffing & Machine Learning Engineers", r"\b(?:ai\s+staffing|machine\s+learning|machine[- ]learing|artificial\s+intelligence|ai\s+engineer\w*|llm\s+engineer|ml\s+engineer)\b"),
        ("Data Engineering, Analytics & Annotation", r"\b(?:data\s+engineer\w*|data\s+analyst\w*|data\s+scien\w*|data\s+annotation|data\s+labeling|business\s+intelligence)\b"),
        ("IT Staff Augmentation & Dedicated Dev Teams", r"\b(?:it\s+staff\s+augmentation|it\s+staffing|it\s+outsourc\w*|it\s+development|dedicated\s+development|tech\s+staffing)\b"),
        ("Python, Cloud & Modern Stack Staffing", r"\b(?:python\s+staffing|python\s+develop\w*|react\s+develop\w*|node\.?js|flutter|ruby\s+on\s+rails|cloud\s+engineer|aws|azure)\b"),
        ("ServiceNow & Enterprise Platform Staffing", r"\b(?:servicenow|sap\s+staffing|erp\s+support|enterprise\s+it)\b"),
        ("Help Desk, Service Desk & IT Support", r"\b(?:help\s?desk|service\s?desk|it\s+support|managed\s+it|tier\s*[123]\s+it|desktop\s+support)\b"),
        ("QA Testing & Quality Assurance", r"\b(?:qa\s+testing|qa\s+engineer\w*|quality\s+assurance|software\s+testing|test\s+automation)\b"),
        ("DevOps & Cybersecurity Specialists", r"\b(?:devops|cybersecurity|infosec|soc\s+analyst|network\s+engineer|sysadmin)\b"),
        ("Salesforce, HubSpot & CRM Engineering", r"\b(?:salesforce|hubspot\s+admin|crm\s+developer|crm\s+admin|revops)\b"),
    ]),
    ("Customer Experience (CX) & VAs", [
        ("Customer Support & Client Care Outsourcing", r"\b(?:customer\s+support|customer\s+service|customer\s+care|client\s+support|cx\s+outsourc\w*|customer\s+experience)\b"),
        ("Call Center & Contact Center Operations", r"\b(?:call\s+center|contact\s+center|inbound\s+call|outbound\s+call|bpo\s+call)\b"),
        ("Technical Support Outsourcing", r"\b(?:technical\s+support|tech\s+support|tier\s*1\s+support|tier\s*2\s+support|saas\s+support)\b"),
        ("Customer Success & Retention Teams", r"\b(?:customer\s+success|client\s+success|account\s+coordinator|onboarding\s+specialist)\b"),
        ("Virtual Assistants (General & Admin VAs)", r"\b(?:virtual\s+assistant|virtual\s+assistants|offshore\s+va|remote\s+assistant|dedicated\s+va)\b"),
        ("Executive Assistants (Remote EAs)", r"\b(?:executive\s+assistant|remote\s+ea|c-suite\s+assistant|admin\s+assistant)\b"),
        ("Omnichannel, Live Chat & Email Support", r"\b(?:omnichannel|live\s+chat\s+support|email\s+support|chat\s+support|multilingual\s+support)\b"),
        ("Zendesk & Support Platform Staffing", r"\b(?:zendesk|intercom|freshdesk|genesys|five9)\b"),
    ]),
    ("Back Office & Operations Support", [
        ("Back-Office Operations & Admin Support", r"\b(?:back[- ]office|business[- ]operation|operations\s+support|administrative\s+outsourc\w*|admin\s+support)\b"),
        ("Data Entry, Conversion & Indexing", r"\b(?:data\s+entry|data\s+conversion|data\s+processing|data\s+cleansing|indexing)\b"),
        ("Document & Order Processing", r"\b(?:document\s+processing|order\s+processing|fulfillment\s+support|forms\s+processing|transcription)\b"),
        ("Procurement & Vendor Support", r"\b(?:procurement|purchasing\s+support|vendor\s+management|sourcing\s+specialist)\b"),
        ("Supply Chain, Logistics & Freight", r"\b(?:supply\s+chain|logistics\s+outsourc\w*|freight\s+broker\w*|dispatch|dispatching|3pl\s+support)\b"),
        ("Shared Services & Process Support", r"\b(?:shared\s+services|process\s+support|workflow\s+operations|business\s+analyst)\b"),
        ("Content Moderation & Catalog Ops", r"\b(?:content\s+moderation|catalog\s+management|sku\s+management|trust\s+and\s+safety)\b"),
    ]),
    ("Insurance, Real Estate & Mortgage", [
        ("Insurance Outsourcing & Policy Admin", r"\b(?:insurance\s+outsourc\w*|insurance\s+bpo|policy\s+admin\w*|insurance\s+virtual\s+assistant|insurance\s+staffing)\b"),
        ("Insurance Claims Processing & Adjusters", r"\b(?:insurance\s+claims|claims\s+processing|claims\s+adjuster|fnol|claims\s+handler)\b"),
        ("Insurance Underwriting Support", r"\b(?:underwriting|underwriter\s+assistant|certificate\s+of\s+insurance|coi\s+processing|actuarial)\b"),
        ("Mortgage & Loan Processing Outsourcing", r"\b(?:mortgage|loan\s+processing|loan\s+processor|mortgage\s+underwriting|lending\s+support)\b"),
        ("Title & Escrow Operations", r"\b(?:title\s+and\s+escrow|title[- ]escrow|escrow\s+assistant|title\s+search|title\s+examination)\b"),
        ("Real Estate & Property Management VAs", r"\b(?:real\s+estate|property\s+management|hoa\s+management|commercial\s+real\s+estate)\b"),
        ("Leasing, Appraisal & Transaction Coord.", r"\b(?:leasing\s+coordinator|transaction\s+coordinator|appraisal|rent\s+roll)\b"),
    ]),
    ("Legal, Compliance, Fintech & PE", [
        ("Paralegal & Legal Support Outsourcing", r"\b(?:paralegal|legal\s+support|legal\s+outsourc\w*|legal\s+assistant|law\s+firm\s+outsourc\w*|\blpo\b)\b"),
        ("Litigation, Discovery & Contract Ops", r"\b(?:litigation\s+support|e-?discovery|contract\s+management|contract\s+review|legal\s+intake)\b"),
        ("Compliance, SOC 2 & Data Security", r"\b(?:trust[- ]compliance|soc\s*2|compliance\s+outsourc\w*|data\s+security|iso\s*27001|regulatory\s+compliance|kyc|aml)\b"),
        ("Fintech Operations & Payment Support", r"\b(?:fintech|payment\s+processing|fraud\s+ops|chargeback|banking\s+bpo)\b"),
        ("Private Equity Portfolio Staffing", r"\b(?:private\s+equity|portfolio\s+compan\w*|pe-?backed|venture\s+capital\s+ops)\b"),
        ("Wealth Management & RIA Support", r"\b(?:wealth\s+management|\bria\b|financial\s+advisor\s+support|investment\s+ops)\b"),
    ]),
    ("Engineering, Construction, Marketing & HR", [
        ("Engineering Outsourcing (Civil / MEP / Struct.)", r"\b(?:engineering\s+outsourc\w*|civil\s+engineering|structural\s+engineering|mechanical\s+engineering|electrical\s+engineering|mep\s+engineering)\b"),
        ("CAD Drafting & BIM Modeling", r"\b(?:cad\s+drafting|autocad|bim\s+modeling|revit|architectural\s+drafting|shop\s+drawings)\b"),
        ("Construction Estimating & Pre-Construction", r"\b(?:construction\s+estimat\w*|construction\s+outsourc\w*|takeoff|quantity\s+surveyor|pre-?construction)\b"),
        ("Digital Marketing, SEO & Paid Media", r"\b(?:digital\s+marketing|marketing\s+outsourc\w*|seo\s+outsourc\w*|ppc\s+specialist|paid\s+media|social\s+media\s+manager)\b"),
        ("E-Commerce & Marketplace Operations", r"\b(?:e-?commerce|shopify\s+support|amazon\s+va|marketplace\s+ops|product\s+listing)\b"),
        ("SDR, BDR & Lead Generation", r"\b(?:\bsdr\b|\bbdr\b|sales\s+development|lead\s+generation|appointment\s+setting|inside\s+sales)\b"),
        ("Creative, Graphic Design & Video Editing", r"\b(?:graphic\s+design\w*|video\s+edit\w*|copywrit\w*|ui/ux\s+design\w*|creative\s+outsourc\w*)\b"),
        ("HR, Recruiting, Education & Hospitality", r"\b(?:human\s+resources|hr\s+outsourc\w*|\brpo\b|recruiting\s+outsourc\w*|talent\s+acquisition|higher\s+education|education\s+outsourc\w*|hospitality\s+outsourc\w*)\b"),
    ]),
    ("Delivery Models, Pricing & Governance", [
        ("Co-Management Outsourcing Model", r"\b(?:co-?management|co-?managed|co-?sourc\w*|our[- ]service[- ]model|our[- ]differentiator|compare[- ]by[- ]model)\b"),
        ("Employer of Record (EOR) Solutions", r"\b(?:employer\s+of\s+record|\beor\b|global\s+eor|international\s+eor)\b"),
        ("Contractor Transitions & Rebadging", r"\b(?:contractor\s+transition\w*|rebadg\w*|independent\s+contractor\s+conversion)\b"),
        ("Staff Augmentation vs. Traditional BPO", r"\b(?:staff\s+augmentation|bpo\s+vs|outsourcing\s+models?|managed\s+services\s+vs|in-?house\s+vs)\b"),
        ("Dedicated Offshore Teams & Seat Leasing", r"\b(?:dedicated\s+teams?|dedicated\s+offshore|seat\s+leasing|staff\s+leasing|extended\s+teams?|remote\s+teams?|office[- ]space)\b"),
        ("Global Capability Centers (GCC / Captive)", r"\b(?:global\s+capability\s+center|\bgcc\b|offshore\s+captive|build[- ]operate[- ]transfer)\b"),
        ("Outsourcing Costs, Pricing & ROI Tools", r"\b(?:connext[- ]pricing|pricing[- ]calculator|roi[- ]calculator|outsourcing\s+cost|outsourcing\s+pricing|offshore\s+cost|how\s+much\s+does\s+outsourcing)\b"),
        ("Salary Benchmarks & Retention", r"\b(?:salary[- ]benchmark|offshore\s+salary|retention|hiring[- ]timeline|team[- ]readiness|roles[- ]we[- ]fill)\b"),
    ]),
    ("Offshore & Nearshore Locations", [
        ("Outsource to the Philippines", r"\b(?:philippines|filipino|manila|cebu|clark|davao|outsource[- ]to[- ]the[- ]philippines)\b"),
        ("Outsource to Colombia (Nearshore)", r"\b(?:colombia|colombian|bogota|medellin|outsource[- ]to[- ]colombia)\b"),
        ("Outsource to Mexico (Nearshore)", r"\b(?:mexico|mexican|monterrey|guadalajara|outsource[- ]to[- ]mexico)\b"),
        ("Outsource to India", r"\b(?:\bindia\b|indian\s+outsourc\w*|outsource[- ]to[- ]india|bangalore|hyderabad)\b"),
        ("LATAM Nearshore Staffing Hubs", r"\b(?:latam|latin\s+america|nearshor\w*|south\s+america|costa\s+rica|argentina|brazil)\b"),
        ("US Domestic & Hybrid Staffing", r"\b(?:united\s+states|outsource[- ]to[- ]united[- ]states|onshore\s+staffing|us[- ]based\s+bpo|country[- ]explorer)\b"),
        ("General Offshore / BPO Market", r"\b(?:offshor\w*|outsourc\w*|\bbpo\b|\bkpo\b|staffing\s+agency|staffing\s+company)\b"),
    ]),
]

_COMPILED_CORE_PILLAR_RULES = [
    (pillar_name, [(sub_name, re.compile(pat, re.I)) for sub_name, pat in subs])
    for pillar_name, subs in CORE_UPDATE_PILLAR_TAXONOMY
]
ALL_CORE_PILLARS = [p for p, _ in CORE_UPDATE_PILLAR_TAXONOMY]
PILLAR_TO_SUBTOPICS = {p: [s for s, _ in subs] for p, subs in CORE_UPDATE_PILLAR_TAXONOMY}
ALL_CORE_SUBTOPICS = [s for _, subs in CORE_UPDATE_PILLAR_TAXONOMY for s, _ in subs]

ISO3_COUNTRY_NAMES = {
    "usa": "United States", "phl": "Philippines", "ind": "India", "can": "Canada",
    "gbr": "United Kingdom", "aus": "Australia", "col": "Colombia", "mex": "Mexico",
    "deu": "Germany", "fra": "France", "sgp": "Singapore", "nld": "Netherlands",
    "irl": "Ireland", "bra": "Brazil", "pak": "Pakistan", "are": "United Arab Emirates",
    "zaf": "South Africa", "nzl": "New Zealand", "esp": "Spain", "ita": "Italy",
    "jpn": "Japan", "kor": "South Korea", "mys": "Malaysia", "idn": "Indonesia",
    "vnm": "Vietnam", "pol": "Poland", "arg": "Argentina", "chl": "Chile",
    "per": "Peru", "cri": "Costa Rica", "dom": "Dominican Republic", "che": "Switzerland",
    "swe": "Sweden", "bel": "Belgium", "isr": "Israel", "sau": "Saudi Arabia",
    "hkg": "Hong Kong", "twn": "Taiwan", "nga": "Nigeria", "ken": "Kenya",
    "egy": "Egypt", "prt": "Portugal", "aut": "Austria", "nor": "Norway", "dnk": "Denmark",
}


def format_gsc_country(iso3_code: str) -> str:
    c = str(iso3_code or "").lower().strip()
    if not c:
        return "Unknown"
    return ISO3_COUNTRY_NAMES.get(c, c.upper())


def classify_pillar_and_subtopic(text: str) -> tuple[str, str]:
    """Maps any GSC query or Connext URL path into one of the 10 Pillar Topics + 83 Subtopics."""
    t = str(text or "")
    for pillar_name, sub_rules in _COMPILED_CORE_PILLAR_RULES:
        for sub_name, pat in sub_rules:
            if pat.search(t):
                return pillar_name, sub_name
    v = classify_sector(t)
    v_map = {
        "Healthcare & RCM": ("Healthcare & Revenue Cycle (RCM)", "Healthcare Software & EHR / EMR Support"),
        "Finance, Accounting & Tax": ("Finance, Accounting & Tax", "Financial Services & FP&A Analytics"),
        "Tech, IT & AI Staffing": ("Tech, IT, Software & AI Staffing", "IT Staff Augmentation & Dedicated Dev Teams"),
        "Customer Experience (CX) & VAs": ("Customer Experience (CX) & VAs", "Customer Support & Client Care Outsourcing"),
        "Back Office & Operations Support": ("Back Office & Operations Support", "Back-Office Operations & Admin Support"),
        "Real Estate, Mortgage & Title/Escrow": ("Insurance, Real Estate & Mortgage", "Real Estate & Property Management VAs"),
        "Insurance & Claims": ("Insurance, Real Estate & Mortgage", "Insurance Outsourcing & Policy Admin"),
        "Legal & Compliance": ("Legal, Compliance, Fintech & PE", "Paralegal & Legal Support Outsourcing"),
        "Fintech & Private Equity": ("Legal, Compliance, Fintech & PE", "Fintech Operations & Payment Support"),
        "Engineering & Construction": ("Engineering, Construction, Marketing & HR", "Engineering Outsourcing (Civil / MEP / Struct.)"),
        "Sales, Marketing & E-Commerce": ("Engineering, Construction, Marketing & HR", "Digital Marketing, SEO & Paid Media"),
        "Hospitality, Education & HR": ("Engineering, Construction, Marketing & HR", "HR, Recruiting, Education & Hospitality"),
    }
    return v_map.get(v, ("Offshore & Nearshore Locations", "General Offshore / BPO Market"))


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_live_google_status_updates() -> tuple[list[dict], str]:
    """Checks Google Search Status Dashboard JSON ($0, cached 6h) to enrich ongoing/new Core Updates without overwriting verified rollout start dates."""
    base_list = [dict(u) for u in GOOGLE_CORE_UPDATES_2025_2026]
    try:
        req = urllib.request.Request(
            "https://status.search.google.com/incidents.json",
            headers={"User-Agent": "Mozilla/5.0 (compatible; ConnextSEOSuite/5.2)"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            incidents = json.loads(resp.read().decode("utf-8", errors="ignore"))
        if not isinstance(incidents, list):
            return base_list, "Official Verified Registry (2025–2026)"
        by_name = {u["name"].lower(): u for u in base_list}
        live_hits = 0
        for inc in incidents:
            if not isinstance(inc, dict):
                continue
            desc = str(inc.get("external_desc") or "").strip()
            if "core update" not in desc.lower():
                continue
            begin_iso = str(inc.get("begin") or "")[:10]
            try:
                begin_d = datetime.strptime(begin_iso, "%Y-%m-%d").date()
            except ValueError:
                continue
            if begin_iso < "2025-01-01":
                continue
            end_iso_raw = str(inc.get("end") or "")[:10] if inc.get("end") else None
            end_d = None
            end_iso = None
            if end_iso_raw:
                try:
                    end_d = datetime.strptime(end_iso_raw, "%Y-%m-%d").date()
                    end_iso = end_iso_raw
                except ValueError:
                    end_d = None
                    end_iso = None
            live_hits += 1
            key_n = desc.lower()
            if key_n in by_name:
                if end_d and end_iso and not by_name[key_n]["end"]:
                    by_name[key_n]["end"] = end_iso
                    by_name[key_n]["status"] = "Completed"
                    eff_start = by_name[key_n]["start"]
                    try:
                        d_span = (end_d - datetime.strptime(eff_start, "%Y-%m-%d").date()).days
                        by_name[key_n]["duration_label"] = f"{max(1, d_span)}d"
                    except Exception:
                        pass
            else:
                dur_lbl = "Ongoing" if not end_d else f"{max(1, (end_d - begin_d).days)}d"
                base_list.insert(0, {
                    "id": make_stable_key("live_cu", desc, begin_iso),
                    "name": desc,
                    "short_label": trunc_text(desc.replace(" update", ""), 18),
                    "year": begin_d.year,
                    "type": "Discover Core" if "discover" in key_n else "Core Update",
                    "start": begin_iso,
                    "end": end_iso,
                    "duration_label": dur_lbl,
                    "status": "Completed" if end_iso else "Active / Rolling Out",
                    "focus": "Synced live from Google Search Status Dashboard.",
                })
        base_list = sorted(base_list, key=lambda x: x["start"], reverse=True)
        return base_list, f"Synced Live with Google Search Status Dashboard ({live_hits} 2025–2026 core events verified)"
    except Exception:
        return base_list, "Official Verified Registry (2025–2026 • Google Search Status Dashboard)"


def _build_re2_brand_expression(brand_regex: str) -> str:
    """Converts brand_regex into a clean case-insensitive RE2 expression compatible with GSC API includingRegex."""
    pat = compile_safe_pipe_regex(brand_regex or DEFAULT_BRAND_REGEX)
    raw = pat.pattern if pat else r"connext|connextglobal"
    if not raw.startswith("(?i)"):
        raw = f"(?i){raw}"
    return raw


def _derive_nonbrand_site_daily(site_daily: pd.DataFrame, brand_daily: pd.DataFrame) -> pd.DataFrame:
    """Computes 100% untruncated Sitewide Non-Branded daily totals (Total Site − Branded) with exact algebraic rank."""
    if site_daily is None or site_daily.empty:
        return pd.DataFrame(columns=["date", "clicks", "impressions", "position", "site_clicks", "brand_clicks", "site_impressions", "brand_impressions"])
    s = site_daily[["date", "clicks", "impressions", "position"]].copy().rename(
        columns={"clicks": "site_clicks", "impressions": "site_impressions", "position": "site_position"}
    )
    if brand_daily is not None and not brand_daily.empty:
        b = brand_daily[["date", "clicks", "impressions", "position"]].copy().rename(
            columns={"clicks": "brand_clicks", "impressions": "brand_impressions", "position": "brand_position"}
        )
        m = s.merge(b, on="date", how="left")
        m["brand_clicks"] = m["brand_clicks"].fillna(0).astype(int)
        m["brand_impressions"] = m["brand_impressions"].fillna(0).astype(int)
        m["brand_position"] = m["brand_position"].fillna(0.0).astype(float)
    else:
        m = s.copy()
        m["brand_clicks"] = 0
        m["brand_impressions"] = 0
        m["brand_position"] = 0.0

    m["clicks"] = np.maximum(0, m["site_clicks"] - m["brand_clicks"]).astype(int)
    m["impressions"] = np.maximum(0, m["site_impressions"] - m["brand_impressions"]).astype(int)
    raw_nb_wpos = (m["site_position"] * m["site_impressions"]) - (m["brand_position"] * m["brand_impressions"])
    est_pos = np.where(m["impressions"] > 0, raw_nb_wpos / np.maximum(m["impressions"], 1), np.nan)
    m["position"] = np.where(
        (m["impressions"] > 0) & pd.notna(est_pos) & (est_pos >= 1.0) & (est_pos <= 100.0),
        np.round(est_pos, 2),
        np.where(m["impressions"] > 0, m["site_position"].round(2), np.nan),
    )
    return m[["date", "clicks", "impressions", "position", "site_clicks", "brand_clicks", "site_impressions", "brand_impressions"]].sort_values("date").reset_index(drop=True)


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_gsc_core_updates_bundle(creds_dict: dict, site_url: str, brand_regex: str = DEFAULT_BRAND_REGEX) -> dict:
    """
    Fetches 100% untruncated 16-month GSC history across 5 lightweight/micro-chunked slices in parallel:
      1) site_daily  ["date"]                        -> 100% exact total site clicks/impr/rank (0 anonymization loss, 0 truncation)
      2) brand_daily ["date"] + query includingRegex -> exact daily Connext brand clicks/impr to derive True Non-Branded Sitewide totals
      3) page        ["date", "page"] (21d chunks)   -> Page Winners/Losers & Page Type without 60-day row-cap starvation
      4) country     ["date", "country"] (60d chunks)-> Country Winners/Losers
      5) device      ["date", "device"]              -> Desktop vs Mobile vs Tablet shifts
    (Query-level rows are fetched per selected Core Update in 5-day micro-chunks via fetch_gsc_update_window_queries so zero days ever starve.)
    """
    today_d = datetime.now(timezone.utc).date()
    start_d = max(datetime(2025, 1, 1).date(), today_d - timedelta(days=485))
    brand_re2 = _build_re2_brand_expression(brand_regex)

    def _date_chunks(s_date, e_date, chunk_days: int) -> list[tuple]:
        windows = []
        cur = s_date
        while cur <= e_date:
            nxt = min(e_date, cur + timedelta(days=chunk_days - 1))
            windows.append((cur, nxt))
            cur = nxt + timedelta(days=1)
        return windows

    def _pull_window(dims: list[str], w_start, w_end, max_rows: int, dim_filters: list[dict] | None = None) -> tuple[pd.DataFrame, bool, bool]:
        creds = service_account.Credentials.from_service_account_info(
            creds_dict, scopes=["https://www.googleapis.com/auth/webmasters.readonly"]
        )
        svc = build("searchconsole", "v1", credentials=creds)
        rows = []
        start_row, row_limit = 0, 25000
        first_inc = None
        had_partial_err = False
        was_truncated = False
        while start_row < max_rows:
            body = {
                "startDate": w_start.isoformat(),
                "endDate": w_end.isoformat(),
                "dimensions": dims,
                "dataState": "all",
                "rowLimit": row_limit,
                "startRow": start_row,
            }
            if dim_filters:
                body["dimensionFilterGroups"] = dim_filters
            resp = None
            for attempt in range(2):
                try:
                    resp = svc.searchanalytics().query(siteUrl=site_url.strip(), body=body).execute()
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.6)
                    else:
                        had_partial_err = True
            if resp is None:
                break
            if first_inc is None:
                first_inc = str((resp.get("metadata") or {}).get("firstIncompleteDate") or "None")
            batch = resp.get("rows", [])
            if not batch:
                break
            for r in batch:
                keys = r["keys"]
                dt_s = keys[0]
                if (first_inc != "None" and dt_s >= first_inc) or r.get("impressions", 0) <= 0:
                    continue
                rec = {
                    "date": dt_s,
                    "clicks": int(round(float(r.get("clicks", 0)))),
                    "impressions": int(round(float(r.get("impressions", 0)))),
                    "position": float(r.get("position", 0.0)),
                }
                for idx_k, dim_name in enumerate(dims[1:], start=1):
                    val = str(keys[idx_k]).strip()
                    rec[dim_name] = normalize_url(val) if dim_name == "page" else val.lower()
                rows.append(rec)
            if len(batch) < row_limit:
                break
            start_row += row_limit
            if start_row >= max_rows:
                was_truncated = True
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df, had_partial_err, was_truncated

    brand_filter_grp = [{"filters": [{"dimension": "query", "operator": "includingRegex", "expression": brand_re2}]}]
    tasks = [
        ("site_daily", ["date"], start_d, today_d, 25000, None),
        ("brand_daily", ["date"], start_d, today_d, 25000, brand_filter_grp),
        ("device", ["date", "device"], start_d, today_d, 25000, None),
    ]
    for ws, we in _date_chunks(start_d, today_d, 21):
        tasks.append(("page", ["date", "page"], ws, we, 50000, None))
    for ws, we in _date_chunks(start_d, today_d, 60):
        tasks.append(("country", ["date", "country"], ws, we, 50000, None))

    parts = {"site_daily": [], "brand_daily": [], "page": [], "country": [], "device": []}
    failed_chunks = 0
    truncated_chunks = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(_pull_window, dims, ws, we, m, dfg): k for k, dims, ws, we, m, dfg in tasks}
        for fut in concurrent.futures.as_completed(futs):
            k = futs[fut]
            try:
                chunk_df, chunk_err, chunk_trunc = fut.result()
                if chunk_err:
                    failed_chunks += 1
                if chunk_trunc:
                    truncated_chunks += 1
                if not chunk_df.empty:
                    parts[k].append(chunk_df)
            except Exception:
                failed_chunks += 1

    out = {}
    for k in ("site_daily", "brand_daily"):
        if parts[k]:
            cat = pd.concat(parts[k], ignore_index=True)
            cat["_wpos"] = cat["position"] * cat["impressions"]
            agg = cat.groupby("date", as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wpos=("_wpos", "sum"))
            agg["position"] = (agg["_wpos"] / np.maximum(agg["impressions"], 1)).round(2)
            out[k] = agg.drop(columns=["_wpos"]).sort_values("date").reset_index(drop=True)
        else:
            out[k] = pd.DataFrame()

    # Safety fallback: if custom brand_regex returned 0 rows while site_daily succeeded, retry with guaranteed-RE2 '(?i)connext'
    if not out["site_daily"].empty and out["brand_daily"].empty:
        _fb_b_grp = [{"filters": [{"dimension": "query", "operator": "includingRegex", "expression": "(?i)connext"}]}]
        _fb_bdf, _fb_berr, _ = _pull_window(["date"], start_d, today_d, 25000, _fb_b_grp)
        if not _fb_bdf.empty:
            _fb_bdf["_wpos"] = _fb_bdf["position"] * _fb_bdf["impressions"]
            _fb_bagg = _fb_bdf.groupby("date", as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wpos=("_wpos", "sum"))
            _fb_bagg["position"] = (_fb_bagg["_wpos"] / np.maximum(_fb_bagg["impressions"], 1)).round(2)
            out["brand_daily"] = _fb_bagg.drop(columns=["_wpos"]).sort_values("date").reset_index(drop=True)
    out["brand_split_verified"] = bool(not out["brand_daily"].empty)
    out["nonbrand_site_daily"] = _derive_nonbrand_site_daily(out["site_daily"], out["brand_daily"])

    for k in ("page", "country", "device"):
        if parts[k]:
            cat = pd.concat(parts[k], ignore_index=True)
            cat["_wpos"] = cat["position"] * cat["impressions"]
            agg = cat.groupby(["date", k], as_index=False).agg(
                clicks=("clicks", "sum"),
                impressions=("impressions", "sum"),
                _wpos=("_wpos", "sum"),
            )
            agg["position"] = (agg["_wpos"] / np.maximum(agg["impressions"], 1)).round(2)
            out[k] = agg.drop(columns=["_wpos"]).reset_index(drop=True)
        else:
            out[k] = pd.DataFrame()

    out["failed_chunks"] = failed_chunks
    out["truncated_chunks"] = truncated_chunks
    out["synced_at_utc"] = datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC")
    out["source"] = (
        f"Live GSC API (16-Month Untruncated Sync • {failed_chunks} warning(s))"
        if failed_chunks > 0
        else "Live GSC API (16-Month Untruncated Sitewide + 21d Page Sync)"
    )
    return out


@st.cache_data(ttl=21600, show_spinner=False)
def fetch_gsc_update_window_queries(creds_dict: dict, site_url: str, start_iso: str, end_iso: str) -> dict:
    """
    Fetches 100% untruncated ["date", "query"] rows for a specific Core Update's Before/During/After window
    using 5-day micro-chunks (100,000-row ceiling per 5 days) so later dates are NEVER starved by earlier dates.
    """
    s_d = datetime.strptime(start_iso, "%Y-%m-%d").date()
    e_d = datetime.strptime(end_iso, "%Y-%m-%d").date()
    if s_d > e_d:
        s_d, e_d = e_d, s_d

    windows = []
    cur = s_d
    while cur <= e_d:
        nxt = min(e_d, cur + timedelta(days=4))
        windows.append((cur, nxt))
        cur = nxt + timedelta(days=1)

    def _pull_q_chunk(win_pair: tuple) -> tuple[pd.DataFrame, bool, bool]:
        w_start, w_end = win_pair
        creds = service_account.Credentials.from_service_account_info(
            creds_dict, scopes=["https://www.googleapis.com/auth/webmasters.readonly"]
        )
        svc = build("searchconsole", "v1", credentials=creds)
        rows = []
        start_row, row_limit, max_rows = 0, 25000, 100000
        first_inc = None
        had_err = False
        was_trunc = False
        while start_row < max_rows:
            resp = None
            for attempt in range(2):
                try:
                    resp = svc.searchanalytics().query(
                        siteUrl=site_url.strip(),
                        body={
                            "startDate": w_start.isoformat(),
                            "endDate": w_end.isoformat(),
                            "dimensions": ["date", "query"],
                            "dataState": "all",
                            "rowLimit": row_limit,
                            "startRow": start_row,
                        },
                    ).execute()
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(0.5)
                    else:
                        had_err = True
            if resp is None:
                break
            if first_inc is None:
                first_inc = str((resp.get("metadata") or {}).get("firstIncompleteDate") or "None")
            batch = resp.get("rows", [])
            if not batch:
                break
            for r in batch:
                dt_s, q_raw = r["keys"]
                if (first_inc != "None" and dt_s >= first_inc) or r.get("impressions", 0) <= 0:
                    continue
                q_c = str(q_raw).strip().lower()
                if not q_c:
                    continue
                rows.append({
                    "date": dt_s,
                    "query": q_c,
                    "clicks": int(round(float(r.get("clicks", 0)))),
                    "impressions": int(round(float(r.get("impressions", 0)))),
                    "position": float(r.get("position", 0.0)),
                })
            if len(batch) < row_limit:
                break
            start_row += row_limit
            if start_row >= max_rows:
                was_trunc = True
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        return df, had_err, was_trunc

    parts, failed_chunks, truncated_chunks = [], 0, 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for cdf, cerr, ctrunc in ex.map(_pull_q_chunk, windows):
            if cerr:
                failed_chunks += 1
            if ctrunc:
                truncated_chunks += 1
            if not cdf.empty:
                parts.append(cdf)

    if parts:
        cat = pd.concat(parts, ignore_index=True)
        cat["_wpos"] = cat["position"] * cat["impressions"]
        agg = cat.groupby(["date", "query"], as_index=False).agg(
            clicks=("clicks", "sum"),
            impressions=("impressions", "sum"),
            _wpos=("_wpos", "sum"),
        )
        agg["position"] = (agg["_wpos"] / np.maximum(agg["impressions"], 1)).round(2)
        q_out = agg.drop(columns=["_wpos"]).reset_index(drop=True)
    else:
        q_out = pd.DataFrame()

    return {
        "query": q_out,
        "chunks_total": len(windows),
        "failed_chunks": failed_chunks,
        "truncated_chunks": truncated_chunks,
    }


def _annotate_core_query_df(
    q_df: pd.DataFrame,
    brand_regex: str,
    excl_noise: bool,
    excl_ph: bool,
    custom_neg: str,
    strict_b2b: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Filters out Connext brand searches & job-seeker/PH-student noise, returning (clean_df, filter_audit_stats)."""
    stats = {"raw_queries": 0, "excl_branded": 0, "excl_noise": 0, "excl_non_b2b": 0, "kept_queries": 0}
    if q_df is None or q_df.empty:
        return pd.DataFrame(), stats
    df = q_df.copy()
    brand_pat = compile_safe_pipe_regex(brand_regex)
    custom_pat = compile_safe_pipe_regex(custom_neg)
    uniq_qs = df["query"].dropna().unique().tolist()
    stats["raw_queries"] = len(uniq_qs)

    q_meta = {}
    for q in uniq_qs:
        if brand_pat and brand_pat.search(q):
            stats["excl_branded"] += 1
            q_meta[q] = None
            continue
        is_noise = False
        if excl_noise:
            if is_synthetic_bot_prompt(q):
                is_noise = True
            elif STRICT_NON_INDUSTRY_REGEX.search(q) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(q):
                is_noise = True
            elif OFF_TOPIC_NOISE_RE.search(q):
                is_noise = True
            elif excl_ph and is_local_ph_or_student_noise(q):
                is_noise = True
            elif custom_pat and custom_pat.search(q):
                is_noise = True
        if is_noise:
            stats["excl_noise"] += 1
            q_meta[q] = None
            continue
        if strict_b2b and not is_relevant_to_connext(q, strict=True):
            stats["excl_non_b2b"] += 1
            q_meta[q] = None
            continue
        pil, sub = classify_pillar_and_subtopic(q)
        fun, _ = classify_single_query_funnel(q)
        q_meta[q] = (pil, sub, fun)

    keep_qs = {q for q, v in q_meta.items() if v is not None}
    stats["kept_queries"] = len(keep_qs)
    df = df[df["query"].isin(keep_qs)].copy()
    if df.empty:
        return df, stats
    df["pillar"] = df["query"].map(lambda x: q_meta[x][0])
    df["subtopic"] = df["query"].map(lambda x: q_meta[x][1])
    df["funnel"] = df["query"].map(lambda x: q_meta[x][2])
    return df, stats


_CORE_PAGE_NOISE_PATH_RE = re.compile(
    r"(?:^|/)(?:careers?|jobs?|apply(?:-now|-online)?|privacy(?:-policy)?|terms(?:-of-(?:service|use)|-and-conditions)?|cookie-policy|thank-you|sitemap|login|sign-?in|employee-(?:portal|login|handbook|benefits|reviews)|payslip)(?:/|$)",
    re.I,
)

def _annotate_core_page_df(
    p_df: pd.DataFrame,
    live_set: set[str],
    excl_noise: bool = True,
    excl_ph: bool = True,
    custom_neg: str = "",
    excl_brand_utility: bool = True,
) -> pd.DataFrame:
    """Annotates GSC page rows and filters out career/utility/local-PH-school/job-seeker slugs cleanly."""
    if p_df is None or p_df.empty:
        return pd.DataFrame()
    df = p_df.copy()
    custom_pat = compile_safe_pipe_regex(custom_neg)
    uniq_ps = df["page"].dropna().unique().tolist()
    p_meta = {}
    for u in uniq_ps:
        path = url_to_path(u)
        role = classify_page_role(path, live_set)
        slug_txt = re.sub(r"[/\-_]+", " ", path).strip().lower()
        if excl_brand_utility and role in {"Homepage", "Utility / Brand Page"}:
            p_meta[u] = None
            continue
        if excl_noise:
            if _CORE_PAGE_NOISE_PATH_RE.search(path):
                p_meta[u] = None
                continue
            if STRICT_NON_INDUSTRY_REGEX.search(slug_txt) and not B2B_SALARY_BENCHMARK_EXEMPT_RE.search(slug_txt):
                p_meta[u] = None
                continue
            if OFF_TOPIC_NOISE_RE.search(slug_txt):
                p_meta[u] = None
                continue
            if excl_ph and is_local_ph_or_student_noise(slug_txt):
                p_meta[u] = None
                continue
            if custom_pat and custom_pat.search(slug_txt):
                p_meta[u] = None
                continue
        pil, sub = classify_pillar_and_subtopic(slug_txt)
        p_meta[u] = (path, role, pil, sub)
    keep_ps = {u for u, v in p_meta.items() if v is not None}
    df = df[df["page"].isin(keep_ps)].copy()
    if df.empty:
        return df
    df["path"] = df["page"].map(lambda x: p_meta[x][0])
    df["page_type"] = df["page"].map(lambda x: p_meta[x][1])
    df["pillar"] = df["page"].map(lambda x: p_meta[x][2])
    df["subtopic"] = df["page"].map(lambda x: p_meta[x][3])
    return df


def compute_core_update_windows(update_obj: dict, data_min_ts: pd.Timestamp, data_max_ts: pd.Timestamp, window_days: int = 14) -> dict:
    """Computes exact Before-Update, During-Rollout, and After-Update date bounds and actual available GSC calendar days."""
    u_start = pd.Timestamp(update_obj["start"]).normalize()
    u_end = pd.Timestamp(update_obj["end"]).normalize() if update_obj.get("end") else data_max_ts
    is_ongoing = update_obj.get("end") is None

    pre_start = u_start - pd.Timedelta(days=int(window_days))
    pre_end = u_start - pd.Timedelta(days=1)

    roll_start = u_start
    roll_end = min(u_end, data_max_ts) if not is_ongoing else data_max_ts

    post_start = (u_end + pd.Timedelta(days=1)) if not is_ongoing else None
    post_end = (post_start + pd.Timedelta(days=int(window_days) - 1)) if post_start is not None else None

    def _overlap_days(s, e):
        if s is None or e is None:
            return 0, None, None
        os_ = max(s, data_min_ts)
        oe_ = min(e, data_max_ts)
        if os_ > oe_:
            return 0, None, None
        return int((oe_ - os_).days) + 1, os_, oe_

    pre_n, pre_s_eff, pre_e_eff = _overlap_days(pre_start, pre_end)
    roll_n, roll_s_eff, roll_e_eff = _overlap_days(roll_start, roll_end)
    post_n, post_s_eff, post_e_eff = _overlap_days(post_start, post_end)

    return {
        "u_start": u_start,
        "u_end": u_end,
        "is_ongoing": is_ongoing,
        "pre_start": pre_s_eff, "pre_end": pre_e_eff, "pre_days": pre_n,
        "roll_start": roll_s_eff, "roll_end": roll_e_eff, "roll_days": roll_n,
        "post_start": post_s_eff, "post_end": post_e_eff, "post_days": post_n,
        "has_pre": pre_n >= 3,
        "has_rollout": roll_n >= 2,
        "has_post": post_n >= 3,
        "chart_start": max(data_min_ts, pre_start - pd.Timedelta(days=7)),
        "chart_end": min(data_max_ts, (post_end + pd.Timedelta(days=7)) if post_end is not None else data_max_ts),
    }


def _classify_core_trajectory(roll_val: float | None, post_val: float | None, has_post: bool, metric_key: str = "clicks", base_val: float | None = None) -> str:
    """Classifies rollout -> post-update status in plain English for Clicks/Impressions (%) OR Google Rank (spots)."""
    if base_val is not None and float(base_val) <= 0.0:
        return "New (0 Baseline)"
    if roll_val is None or pd.isna(roll_val):
        return "New (0 Baseline)"
    if metric_key == "rank":
        up_thr, down_thr, flat_band = 1.0, -1.0, 0.5
    else:
        up_thr, down_thr, flat_band = 10.0, -10.0, 5.0

    if not has_post or post_val is None or pd.isna(post_val):
        if roll_val >= up_thr:
            return "Gaining (Rollout)"
        if roll_val <= down_thr:
            return "Dropping (Rollout)"
        return "Steady (Rollout)"

    if roll_val >= up_thr and post_val >= up_thr:
        return "Clear Winner"
    if roll_val <= down_thr and post_val >= -flat_band:
        return "Dipped → Recovered"
    if roll_val >= up_thr and post_val <= -flat_band:
        return "Spiked → Faded"
    if roll_val <= down_thr and post_val <= down_thr:
        return "Sustained Drop"
    if post_val >= (up_thr * 1.2):
        return "Post-Update Gain"
    if post_val <= (down_thr * 1.2):
        return "Post-Update Drop"
    return "Stable"


def compute_daily_weighted_rank_series(df: pd.DataFrame, cal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Computes daily clicks, impressions, CTR (%), and impression-weighted Google Rank (NaN on 0-impression days)."""
    base = pd.DataFrame({"date": cal_dates})
    if df is None or df.empty or len(cal_dates) == 0:
        base["clicks"] = 0
        base["impressions"] = 0
        base["ctr"] = 0.0
        base["organic_rank"] = np.nan
        return base
    w = df.copy()
    w["_wpos"] = w["position"] * w["impressions"]
    agg = w.groupby("date", as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wpos=("_wpos", "sum"))
    out = base.merge(agg, on="date", how="left")
    out["clicks"] = out["clicks"].fillna(0).astype(int)
    out["impressions"] = out["impressions"].fillna(0).astype(int)
    out["ctr"] = np.where(out["impressions"] > 0, ((out["clicks"] / np.maximum(out["impressions"], 1)) * 100.0).round(2), 0.0)
    out["organic_rank"] = np.where(out["impressions"] > 0, (out["_wpos"] / out["impressions"]).round(2), np.nan)
    return out[["date", "clicks", "impressions", "ctr", "organic_rank"]]


def build_core_rank_tier_distribution(df: pd.DataFrame, win: dict, entity_col: str = "query") -> pd.DataFrame:
    """Counts distinct ranking queries/pages in Top 3 (#1-3), Page 1 (#4-10), Page 2 (#11-20), and Page 3+ (#21+) per phase."""
    if df is None or df.empty or not win["has_pre"]:
        return pd.DataFrame()
    tiers_order = ["Top 3 (#1–#3)", "Page 1 (#4–#10)", "Page 2 (#11–#20)", "Page 3+ (#21+)"]
    phases = [("1. Before Update", win["pre_start"], win["pre_end"])]
    if win["has_rollout"]:
        phases.append(("2. During Rollout", win["roll_start"], win["roll_end"]))
    if win["has_post"]:
        phases.append(("3. After Update", win["post_start"], win["post_end"]))

    rows = []
    for p_lbl, s_ts, e_ts in phases:
        sub = df[(df["date"] >= s_ts) & (df["date"] <= e_ts)].copy()
        if sub.empty:
            for t in tiers_order:
                rows.append({"Phase": p_lbl, "Rank Tier": t, "Count": 0, "Share (%)": 0.0})
            continue
        sub["_wpos"] = sub["position"] * sub["impressions"]
        ent = sub.groupby(entity_col, as_index=False).agg(imp=("impressions", "sum"), _wpos=("_wpos", "sum"))
        ent = ent[ent["imp"] > 0].copy()
        ent["pos"] = ent["_wpos"] / ent["imp"]
        tot = max(len(ent), 1)
        counts = {
            "Top 3 (#1–#3)": int((ent["pos"] <= 3.0).sum()),
            "Page 1 (#4–#10)": int(((ent["pos"] > 3.0) & (ent["pos"] <= 10.0)).sum()),
            "Page 2 (#11–#20)": int(((ent["pos"] > 10.0) & (ent["pos"] <= 20.0)).sum()),
            "Page 3+ (#21+)": int((ent["pos"] > 20.0).sum()),
        }
        for t in tiers_order:
            rows.append({"Phase": p_lbl, "Rank Tier": t, "Count": counts[t], "Share (%)": round((counts[t] / tot) * 100.0, 1)})
    return pd.DataFrame(rows)


def build_core_phase_summary_table(df: pd.DataFrame, win: dict, query_df_for_p1: pd.DataFrame | None = None) -> pd.DataFrame:
    """Builds a clean, 3-row Before -> During -> After summary table (zero brand clutter) with Page-1 keyword counts."""
    if df is None or df.empty or not win["has_pre"]:
        return pd.DataFrame()
    _p1_src = query_df_for_p1 if query_df_for_p1 is not None else df

    def _stats_for(s_ts, e_ts, n_days: int):
        sub = df[(df["date"] >= s_ts) & (df["date"] <= e_ts)]
        clk_tot = int(sub["clicks"].sum()) if not sub.empty else 0
        imp_tot = int(sub["impressions"].sum()) if not sub.empty else 0
        clk_d = round(clk_tot / max(n_days, 1), 1)
        imp_d = round(imp_tot / max(n_days, 1), 1)
        ctr = round((clk_tot / max(imp_tot, 1)) * 100.0, 2) if imp_tot > 0 else 0.0
        wpos = round(float((sub["position"] * sub["impressions"]).sum() / imp_tot), 1) if imp_tot > 0 else np.nan
        p1_kws = 0
        if _p1_src is not None and not _p1_src.empty and "query" in _p1_src.columns:
            _qsub = _p1_src[(_p1_src["date"] >= s_ts) & (_p1_src["date"] <= e_ts)]
            if not _qsub.empty:
                _w = _qsub.assign(_wp=_qsub["position"] * _qsub["impressions"]).groupby("query", as_index=False).agg(imp=("impressions", "sum"), _wp=("_wp", "sum"))
                _w = _w[_w["imp"] > 0]
                if not _w.empty:
                    p1_kws = int(((_w["_wp"] / _w["imp"]) <= 10.0).sum())
        return {
            "clk_d": clk_d, "imp_d": imp_d, "ctr": ctr, "wpos": wpos,
            "p1_kws": p1_kws, "date_range": f"{s_ts.strftime('%b %d')} – {e_ts.strftime('%b %d, %Y')}", "days": int(n_days),
        }

    pre_s = _stats_for(win["pre_start"], win["pre_end"], win["pre_days"])
    rows = [{
        "Phase": "1. Before Update",
        "Date Range": pre_s["date_range"],
        "Days": pre_s["days"],
        "Clicks / Day": pre_s["clk_d"],
        "Click Change": np.nan,
        "Impr. / Day": pre_s["imp_d"],
        "Impr. Change": np.nan,
        "CTR (%)": pre_s["ctr"],
        "Avg Google Rank": pre_s["wpos"],
        "Rank Move": np.nan,
        "Page 1 Keywords": pre_s["p1_kws"],
    }]

    def _pct(now_v, old_v):
        if old_v > 0:
            return round(((now_v - old_v) / old_v) * 100.0, 1)
        return np.nan if now_v > 0 else 0.0

    for phase_lbl, has_flag, s_ts, e_ts, n_days in [
        ("2. During Rollout", win["has_rollout"], win["roll_start"], win["roll_end"], win["roll_days"]),
        ("3. After Update", win["has_post"], win["post_start"], win["post_end"], win["post_days"]),
    ]:
        if not has_flag or s_ts is None or e_ts is None:
            continue
        cur = _stats_for(s_ts, e_ts, n_days)
        rk_mv = round(pre_s["wpos"] - cur["wpos"], 1) if (pd.notna(pre_s["wpos"]) and pd.notna(cur["wpos"])) else np.nan
        rows.append({
            "Phase": phase_lbl,
            "Date Range": cur["date_range"],
            "Days": cur["days"],
            "Clicks / Day": cur["clk_d"],
            "Click Change": _pct(cur["clk_d"], pre_s["clk_d"]),
            "Impr. / Day": cur["imp_d"],
            "Impr. Change": _pct(cur["imp_d"], pre_s["imp_d"]),
            "CTR (%)": cur["ctr"],
            "Avg Google Rank": cur["wpos"],
            "Rank Move": rk_mv,
            "Page 1 Keywords": cur["p1_kws"],
        })
    return pd.DataFrame(rows)


def build_core_impact_table(
    df: pd.DataFrame,
    group_col: str,
    win: dict,
    extra_cols: list[str] | None = None,
    min_pre_or_post_impr_day: float = 0.0,
    metric_key: str = "clicks",
) -> pd.DataFrame:
    """Computes normalized daily-average Before vs. During-Rollout vs. After-Update impact table with exact NaN-safe Google Rank."""
    if df is None or df.empty or not win["has_pre"]:
        return pd.DataFrame()

    work = df.copy()
    work["wpos"] = work["position"] * work["impressions"]

    def _agg_slice(s_ts, e_ts, n_days: int, pfx: str) -> pd.DataFrame:
        cols = [group_col, f"{pfx}_clk_d", f"{pfx}_imp_d", f"{pfx}_ctr", f"{pfx}_pos", f"{pfx}_clk_tot", f"{pfx}_imp_tot"]
        if s_ts is None or e_ts is None or n_days <= 0:
            return pd.DataFrame(columns=cols)
        sub = work[(work["date"] >= s_ts) & (work["date"] <= e_ts)]
        if sub.empty:
            return pd.DataFrame(columns=cols)
        g = sub.groupby(group_col, as_index=False).agg(
            clk_tot=("clicks", "sum"),
            imp_tot=("impressions", "sum"),
            wpos=("wpos", "sum"),
        )
        g[f"{pfx}_clk_d"] = (g["clk_tot"] / float(n_days)).round(2)
        g[f"{pfx}_imp_d"] = (g["imp_tot"] / float(n_days)).round(1)
        g[f"{pfx}_ctr"] = np.where(g["imp_tot"] > 0, ((g["clk_tot"] / np.maximum(g["imp_tot"], 1)) * 100.0).round(2), 0.0)
        g[f"{pfx}_pos"] = np.where(g["imp_tot"] > 0, (g["wpos"] / np.maximum(g["imp_tot"], 1)).round(1), np.nan)
        g[f"{pfx}_clk_tot"] = g["clk_tot"].astype(int)
        g[f"{pfx}_imp_tot"] = g["imp_tot"].astype(int)
        return g[cols]

    pre_df = _agg_slice(win["pre_start"], win["pre_end"], win["pre_days"], "pre")
    rol_df = _agg_slice(win["roll_start"], win["roll_end"], win["roll_days"], "roll")
    pst_df = _agg_slice(win["post_start"], win["post_end"], win["post_days"], "post")

    merged = pre_df.merge(rol_df, on=group_col, how="outer").merge(pst_df, on=group_col, how="outer")
    if merged.empty:
        return pd.DataFrame()

    pos_cols = {"pre_pos", "roll_pos", "post_pos"}
    for c in merged.columns:
        if c == group_col:
            continue
        if c in pos_cols:
            merged[c] = pd.to_numeric(merged[c], errors="coerce")
        else:
            merged[c] = pd.to_numeric(merged[c], errors="coerce").fillna(0)

    if min_pre_or_post_impr_day > 0:
        merged = merged[
            (merged["pre_imp_d"] >= min_pre_or_post_impr_day)
            | (merged["roll_imp_d"] >= min_pre_or_post_impr_day)
            | (merged["post_imp_d"] >= min_pre_or_post_impr_day)
        ].copy()
        if merged.empty:
            return pd.DataFrame()

    def _safe_pct(now_s: pd.Series, base_s: pd.Series) -> pd.Series:
        return np.where(
            base_s > 0,
            (((now_s - base_s) / base_s) * 100.0).round(1),
            np.where(now_s > 0, np.nan, 0.0),
        )

    merged["roll_clk_delta"] = (merged["roll_clk_d"] - merged["pre_clk_d"]).round(2)
    merged["roll_clk_pct"] = _safe_pct(merged["roll_clk_d"], merged["pre_clk_d"])
    merged["roll_imp_delta"] = (merged["roll_imp_d"] - merged["pre_imp_d"]).round(1)
    merged["roll_imp_pct"] = _safe_pct(merged["roll_imp_d"], merged["pre_imp_d"])
    merged["roll_ctr_delta"] = (merged["roll_ctr"] - merged["pre_ctr"]).round(2)
    merged["roll_pos_shift"] = np.where(
        merged["pre_pos"].notna() & merged["roll_pos"].notna() & (merged["pre_pos"] > 0) & (merged["roll_pos"] > 0),
        (merged["pre_pos"] - merged["roll_pos"]).round(1),
        np.nan,
    )

    if win["has_post"]:
        merged["post_clk_delta"] = (merged["post_clk_d"] - merged["pre_clk_d"]).round(2)
        merged["post_clk_pct"] = _safe_pct(merged["post_clk_d"], merged["pre_clk_d"])
        merged["post_imp_delta"] = (merged["post_imp_d"] - merged["pre_imp_d"]).round(1)
        merged["post_imp_pct"] = _safe_pct(merged["post_imp_d"], merged["pre_imp_d"])
        merged["post_ctr_delta"] = (merged["post_ctr"] - merged["pre_ctr"]).round(2)
        merged["post_pos_shift"] = np.where(
            merged["pre_pos"].notna() & merged["post_pos"].notna() & (merged["pre_pos"] > 0) & (merged["post_pos"] > 0),
            (merged["pre_pos"] - merged["post_pos"]).round(1),
            np.nan,
        )
        _tr_b = merged["pre_imp_d"] if metric_key == "rank" else (merged["pre_clk_d"] if metric_key == "clicks" else merged["pre_imp_d"])
        _tr_r = merged["roll_pos_shift"] if metric_key == "rank" else (merged["roll_clk_pct"] if metric_key == "clicks" else merged["roll_imp_pct"])
        _tr_p = merged["post_pos_shift"] if metric_key == "rank" else (merged["post_clk_pct"] if metric_key == "clicks" else merged["post_imp_pct"])
        merged["trajectory"] = [_classify_core_trajectory(r_v, p_v, True, metric_key=metric_key, base_val=b_v) for b_v, r_v, p_v in zip(_tr_b, _tr_r, _tr_p)]
    else:
        for _nc in ("post_clk_d", "post_imp_d", "post_ctr", "post_pos", "post_clk_delta", "post_clk_pct", "post_imp_delta", "post_imp_pct", "post_ctr_delta", "post_pos_shift"):
            merged[_nc] = np.nan
        _tr_b = merged["pre_imp_d"] if metric_key == "rank" else (merged["pre_clk_d"] if metric_key == "clicks" else merged["pre_imp_d"])
        _tr_r = merged["roll_pos_shift"] if metric_key == "rank" else (merged["roll_clk_pct"] if metric_key == "clicks" else merged["roll_imp_pct"])
        merged["trajectory"] = [_classify_core_trajectory(r_v, None, False, metric_key=metric_key, base_val=b_v) for b_v, r_v in zip(_tr_b, _tr_r)]

    if extra_cols:
        meta_df = work.groupby(group_col, as_index=False)[extra_cols].first()
        merged = merged.merge(meta_df, on=group_col, how="left")

    return merged.sort_values("pre_imp_d", ascending=False).reset_index(drop=True)


def _fmt_pos_pair(pre_v, cur_v, shift_v) -> str:
    if pd.isna(pre_v) or pd.isna(cur_v) or float(pre_v) <= 0 or float(cur_v) <= 0:
        return "Rank n/a"
    s_txt = f" ({float(shift_v):+.1f})" if pd.notna(shift_v) else ""
    return f"Rank #{float(pre_v):.1f} → #{float(cur_v):.1f}{s_txt}"


def build_core_updates_insights(
    sel_upd: dict,
    win: dict,
    phase_tbl: pd.DataFrame,
    pillar_tbl: pd.DataFrame,
    page_tbl: pd.DataFrame,
    country_tbl: pd.DataFrame,
    device_tbl: pd.DataFrame,
    phase_mode: str,
    metric_key: str,
) -> tuple[list[dict], dict]:
    """Generates plain-English Core Update findings across Overall Verdict, Industries, Pages, Countries & Devices (brand-free)."""
    use_post = (phase_mode != "During Rollout") and win["has_post"]
    pfx = "post" if use_post else "roll"
    phase_lbl = "After Update" if use_post else "During Rollout"
    is_rank = (metric_key == "rank")
    pct_col = f"{pfx}_pos_shift" if is_rank else (f"{pfx}_clk_pct" if metric_key == "clicks" else f"{pfx}_imp_pct")
    abs_col = f"{pfx}_pos_shift" if is_rank else (f"{pfx}_clk_delta" if metric_key == "clicks" else f"{pfx}_imp_delta")
    base_col = "pre_imp_d" if is_rank else ("pre_clk_d" if metric_key == "clicks" else "pre_imp_d")
    unit_lbl = "spots" if is_rank else ("clicks/day" if metric_key == "clicks" else "impr./day")
    pos_cur_col = f"{pfx}_pos"
    pos_sh_col = f"{pfx}_pos_shift"

    def _fmt_delta_val(v, suffix: str = "%") -> str:
        return f"{float(v):+.1f}{suffix}" if pd.notna(v) else ("New" if suffix == "%" else "n/a")

    findings = []
    ctx = {"update": sel_upd["name"], "phase": phase_lbl, "metric": unit_lbl}

    # 1. Plain-English Overall Core Update Verdict
    if phase_tbl is not None and len(phase_tbl) >= 2:
        pre_r = phase_tbl.iloc[0]
        cur_lbl = "3. After Update" if (use_post and "3. After Update" in phase_tbl["Phase"].values) else "2. During Rollout"
        cur_rows = phase_tbl[phase_tbl["Phase"] == cur_lbl]
        cur_r = cur_rows.iloc[0] if not cur_rows.empty else phase_tbl.iloc[-1]
        clk_pct = float(cur_r["Click Change"]) if pd.notna(cur_r["Click Change"]) else None
        imp_pct = float(cur_r["Impr. Change"]) if pd.notna(cur_r["Impr. Change"]) else None
        rk_mv = float(cur_r["Rank Move"]) if pd.notna(cur_r["Rank Move"]) else None
        pre_clk_v = float(pre_r["Clicks / Day"])
        cur_clk_v = float(cur_r["Clicks / Day"])
        pre_imp_v = float(pre_r["Impr. / Day"])
        cur_imp_v = float(cur_r["Impr. / Day"])
        p1_pre = int(pre_r["Page 1 Keywords"]) if pd.notna(pre_r["Page 1 Keywords"]) else 0
        p1_cur = int(cur_r["Page 1 Keywords"]) if pd.notna(cur_r["Page 1 Keywords"]) else 0
        p1_diff = p1_cur - p1_pre
        rk_str = _fmt_pos_pair(pre_r["Avg Google Rank"], cur_r["Avg Google Rank"], cur_r["Rank Move"])
        clk_pct_txt = f"{clk_pct:+.1f}%" if clk_pct is not None else ("New (0 Baseline)" if cur_clk_v > 0 else "0.0%")
        imp_pct_txt = f"{imp_pct:+.1f}%" if imp_pct is not None else ("New (0 Baseline)" if cur_imp_v > 0 else "0.0%")
        primary_val = rk_mv if is_rank else (clk_pct if metric_key == "clicks" else imp_pct)
        primary_is_new_gain = (not is_rank) and (primary_val is None) and ((cur_clk_v > 0) if metric_key == "clicks" else (cur_imp_v > 0))
        up_lim, dn_lim = (0.8, -0.8) if is_rank else (8.0, -8.0)

        if primary_is_new_gain:
            v_tag, v_tone = "NEW VISIBILITY", "ok"
            v_act = "Newly gained traffic from a 0 baseline—keep expanding this subtopic's depth & internal links"
        elif primary_val is not None and primary_val >= up_lim:
            v_tag, v_tone = "POSITIVE IMPACT", "ok"
            v_act = "Double down on your winning industries & pages below to lock in these gains"
        elif primary_val is not None and primary_val <= dn_lim:
            v_tag, v_tone = "NEGATIVE IMPACT", "red"
            v_act = "Audit the biggest losing pages & subtopics below and refresh content depth + internal links"
        elif win.get("is_ongoing") and not win.get("has_post"):
            v_tag, v_tone = "ROLLING OUT NOW", "warn"
            v_act = "Update is still rolling out—monitor daily rank & click shifts before making reactive edits"
        else:
            v_tag, v_tone = "STABLE / NEUTRAL", "blue"
            v_act = "Site average stayed steady—check individual Industries & Pages below for hidden movers"

        findings.append({
            "tag": v_tag,
            "tone": v_tone,
            "title": f"Overall Organic Verdict ({phase_lbl})",
            "body_html": (
                f"Organic clicks: <strong>{clk_pct_txt}</strong> ({pre_clk_v:,.1f} → {cur_clk_v:,.1f}/day), "
                f"impressions <strong>{imp_pct_txt}</strong>, and Google position <strong>{rk_str}</strong> "
                f"(<strong>{p1_diff:+d}</strong> Page 1 keywords)."
            ),
            "action": v_act,
        })
        ctx["overall_verdict"] = {
            "clicks_pct": clk_pct_txt, "impressions_pct": imp_pct_txt,
            "rank_journey": rk_str, "page1_keywords_delta": p1_diff,
        }

    # 2. Top Winning vs. Biggest Declining Industry
    if pillar_tbl is not None and not pillar_tbl.empty:
        p_sig = pillar_tbl[pillar_tbl[abs_col].notna() & (pillar_tbl[base_col] >= (0.5 if metric_key == "clicks" else 10.0))].copy()
        if p_sig.empty:
            p_sig = pillar_tbl[pillar_tbl[abs_col].notna()].copy()
        if not p_sig.empty:
            win_p = p_sig.sort_values(abs_col, ascending=False).iloc[0]
            los_p = p_sig.sort_values(abs_col, ascending=True).iloc[0]
            w_r_txt = _fmt_pos_pair(win_p["pre_pos"], win_p[pos_cur_col], win_p[pos_sh_col])
            l_r_txt = _fmt_pos_pair(los_p["pre_pos"], los_p[pos_cur_col], los_p[pos_sh_col])
            w_m = f"<strong>{float(win_p[abs_col]):+.1f} spots</strong> ({w_r_txt})" if is_rank else f"<strong>{_fmt_delta_val(win_p[pct_col])}</strong> ({float(win_p[abs_col]):+.1f} {unit_lbl}; {w_r_txt})"
            l_m = f"<strong>{float(los_p[abs_col]):+.1f} spots</strong> ({l_r_txt})" if is_rank else f"<strong>{_fmt_delta_val(los_p[pct_col])}</strong> ({float(los_p[abs_col]):+.1f} {unit_lbl}; {l_r_txt})"
            if len(p_sig) == 1 or str(win_p["pillar"]) == str(los_p["pillar"]):
                _p_body = f"<strong>Focused Industry:</strong> {html.escape(str(win_p['pillar']))} — {w_m}."
                _p_title = f"Focused Industry Shift ({phase_lbl})"
                _p_tone = "ok" if float(win_p[abs_col]) > 0 else ("red" if float(win_p[abs_col]) < 0 else "blue")
            else:
                _w_lbl = "Winner" if float(win_p[abs_col]) > 0 else ("Flat / Unchanged" if float(win_p[abs_col]) == 0 else "Smallest Drop")
                _l_lbl = "Drop" if float(los_p[abs_col]) < 0 else ("Flat / Unchanged" if float(los_p[abs_col]) == 0 else "Smallest Gain")
                _p_body = f"<strong>{_w_lbl}:</strong> {html.escape(str(win_p['pillar']))} — {w_m}.<br/><strong>{_l_lbl}:</strong> {html.escape(str(los_p['pillar']))} — {l_m}."
                _p_title = f"Biggest Industry Winner vs. Drop ({phase_lbl})"
                _p_tone = "ok" if float(win_p[abs_col]) > abs(float(los_p[abs_col])) else "warn"
            findings.append({
                "tag": "INDUSTRY MOVERS",
                "tone": _p_tone,
                "title": _p_title,
                "body_html": _p_body,
                "action": "Open 'Industries & Subtopics' to see exact subtopics driving the change",
            })
            ctx["top_winning_pillar"] = {"pillar": win_p["pillar"], "delta": float(win_p[abs_col]), "rank": w_r_txt}
            if len(p_sig) > 1 and str(win_p["pillar"]) != str(los_p["pillar"]):
                ctx["top_losing_pillar"] = {"pillar": los_p["pillar"], "delta": float(los_p[abs_col]), "rank": l_r_txt}

    # 3. Most Impacted Connext URLs
    if page_tbl is not None and not page_tbl.empty:
        pg_sig = page_tbl[page_tbl[abs_col].notna() & (page_tbl[base_col] >= (0.5 if metric_key == "clicks" else 10.0))]
        if pg_sig.empty:
            pg_sig = page_tbl[page_tbl[abs_col].notna()]
        if not pg_sig.empty:
            w_pg = pg_sig.sort_values(abs_col, ascending=False).iloc[0]
            l_pg = pg_sig.sort_values(abs_col, ascending=True).iloc[0]
            wp_r = _fmt_pos_pair(w_pg["pre_pos"], w_pg[pos_cur_col], w_pg[pos_sh_col])
            lp_r = _fmt_pos_pair(l_pg["pre_pos"], l_pg[pos_cur_col], l_pg[pos_sh_col])
            wp_m = f"<strong>{float(w_pg[abs_col]):+.1f} spots</strong> ({wp_r})" if is_rank else f"<strong>{_fmt_delta_val(w_pg[pct_col])}</strong> ({wp_r})"
            lp_m = f"<strong>{float(l_pg[abs_col]):+.1f} spots</strong> ({lp_r})" if is_rank else f"<strong>{_fmt_delta_val(l_pg[pct_col])}</strong> ({lp_r})"
            l_pg_bad_pct = pd.notna(l_pg[pct_col]) and float(l_pg[pct_col]) <= -20
            if len(pg_sig) == 1 or str(w_pg["page"]) == str(l_pg["page"]):
                _pg_body = f"<strong>Focused Page:</strong> <code>{html.escape(url_to_path(str(w_pg['page'])))}</code> — {wp_m}."
            else:
                _pw_lbl = "Top Gainer" if float(w_pg[abs_col]) > 0 else ("Flat / Unchanged" if float(w_pg[abs_col]) == 0 else "Smallest Drop")
                _pl_lbl = "Top Drop" if float(l_pg[abs_col]) < 0 else ("Flat / Unchanged" if float(l_pg[abs_col]) == 0 else "Smallest Gain")
                _pg_body = (
                    f"<strong>{_pw_lbl}:</strong> <code>{html.escape(url_to_path(str(w_pg['page'])))}</code> — {wp_m}.<br/>"
                    f"<strong>{_pl_lbl}:</strong> <code>{html.escape(url_to_path(str(l_pg['page'])))}</code> — {lp_m}."
                )
            findings.append({
                "tag": "PAGE MOVERS",
                "tone": "red" if (float(l_pg[abs_col]) <= (-3.0 if is_rank else 0) and (is_rank or l_pg_bad_pct)) else "blue",
                "title": "Most Impacted Connext Pages",
                "body_html": _pg_body,
                "action": "Inspect both URLs in 'Pages & Page Types' and audit slipping pages in Webflow",
            })
            ctx["top_winning_page"] = {"path": url_to_path(str(w_pg["page"])), "delta": float(w_pg[abs_col]), "rank": wp_r}
            if len(pg_sig) > 1 and str(w_pg["page"]) != str(l_pg["page"]):
                ctx["top_losing_page"] = {"path": url_to_path(str(l_pg["page"])), "delta": float(l_pg[abs_col]), "rank": lp_r}

    # 4. Countries & Devices Impact
    if country_tbl is not None and not country_tbl.empty:
        c_sig = country_tbl[country_tbl[abs_col].notna() & (country_tbl[base_col] >= (1.0 if metric_key == "clicks" else 25.0))]
        if len(c_sig) < 2:
            c_sig = country_tbl[country_tbl[abs_col].notna() & (country_tbl[base_col] >= (0.3 if metric_key == "clicks" else 10.0))]
        if c_sig.empty:
            c_sig = country_tbl[country_tbl[abs_col].notna()]
        if not c_sig.empty:
            wc = c_sig.sort_values(abs_col, ascending=False).iloc[0]
            lc = c_sig.sort_values(abs_col, ascending=True).iloc[0]
            wc_r = _fmt_pos_pair(wc["pre_pos"], wc[pos_cur_col], wc[pos_sh_col])
            lc_r = _fmt_pos_pair(lc["pre_pos"], lc[pos_cur_col], lc[pos_sh_col])
            geo_sfx = " spots" if is_rank else "%"
            dev_note = ""
            if device_tbl is not None and not device_tbl.empty:
                d_bits = [
                    f"{str(r['device']).title()} <strong>{_fmt_delta_val(r[pct_col], geo_sfx)}</strong>"
                    for _, r in device_tbl.head(2).iterrows()
                    if pd.notna(r[pct_col])
                ]
                if d_bits:
                    dev_note = f" Devices: {' • '.join(d_bits)}."
            if len(c_sig) == 1 or str(wc["country_name"]) == str(lc["country_name"]):
                _geo_body = f"<strong>Focused Geo:</strong> {html.escape(str(wc['country_name']))} (<strong>{_fmt_delta_val(wc[pct_col], geo_sfx)}</strong>; {wc_r}).{dev_note}"
            else:
                _gw_lbl = "Rising Geo" if float(wc[abs_col]) > 0 else ("Flat Geo" if float(wc[abs_col]) == 0 else "Smallest Geo Drop")
                _gl_lbl = "Declining Geo" if float(lc[abs_col]) < 0 else ("Flat Geo" if float(lc[abs_col]) == 0 else "Smallest Geo Gain")
                _geo_body = (
                    f"<strong>{_gw_lbl}:</strong> {html.escape(str(wc['country_name']))} (<strong>{_fmt_delta_val(wc[pct_col], geo_sfx)}</strong>; {wc_r}) • "
                    f"<strong>{_gl_lbl}:</strong> {html.escape(str(lc['country_name']))} (<strong>{_fmt_delta_val(lc[pct_col], geo_sfx)}</strong>; {lc_r}).{dev_note}"
                )
            findings.append({
                "tag": "GEO & DEVICE",
                "tone": "ai",
                "title": f"Countries & Devices ({phase_lbl})",
                "body_html": _geo_body,
                "action": "Open 'Countries & Devices' to check US buyer traffic vs. international markets",
            })
            ctx["top_winning_country"] = {"country": wc["country_name"], "delta": float(wc[pct_col]) if pd.notna(wc[pct_col]) else None, "rank": wc_r}
            if len(c_sig) > 1 and str(wc["country_name"]) != str(lc["country_name"]):
                ctx["top_losing_country"] = {"country": lc["country_name"], "delta": float(lc[pct_col]) if pd.notna(lc[pct_col]) else None, "rank": lc_r}

    return findings, ctx


# ==============================================================================
# LOAD SITEMAP (ALWAYS FRESH ON EVERY LOGIN), LEFT SAAS NAVIGATION RAIL & DATA PIPELINE
# ==============================================================================
if st.session_state.pop("_force_sitemap_refresh", False) or "_sitemap_session_nonce" not in st.session_state:
    st.session_state["_sitemap_session_nonce"] = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    fetch_live_sitemap_paths.clear()
    _build_index_from_paths.clear()
    st.session_state.pop("_pipe_cache", None)

sitemap_paths, sitemap_source_label, sitemap_content_hash = fetch_live_sitemap_paths(
    st.session_state["_sitemap_session_nonce"]
)
live_set, live_df, live_vec, live_mat = _build_index_from_paths(tuple(sitemap_paths))

gemini_secret_key, gemini_secret_source = resolve_gemini_api_key()
has_secrets = "gcp_service_account" in st.secrets and "gsc_config" in st.secrets
has_bing_secret = "bing" in st.secrets and "api_key" in st.secrets["bing"] and bool(str(st.secrets["bing"]["api_key"]).strip())
has_serpapi_secret = "serpapi" in st.secrets and "api_key" in st.secrets["serpapi"] and bool(str(st.secrets["serpapi"]["api_key"]).strip())

# Sidebar Brand Identity + Placeholder for Live-Badged Grouped Navigation Rail
st.sidebar.image(CNXT_LOGO_WHITE, width=152)
st.sidebar.markdown('<div class="cnxt-nav-grp" style="margin-top:6px;color:#38BDF8 !important;">CONNEXT SEO SUITE</div>', unsafe_allow_html=True)

NAV_GROUPS = [
    ("ORGANIC & AI", [
        ("overview", "Overview & Demand", ":material/monitoring:"),
        ("pages", "Pages, Decay & Audit", ":material/troubleshoot:"),
        ("core_updates", "Google Core Updates", ":material/timeline:"),
        ("ai_topics", "AI Overview & New Qs", ":material/auto_awesome:"),
    ]),
    ("GROWTH EXECUTION", [
        ("content", "Content Gaps & Links", ":material/article:"),
        ("paid_ads", "Paid Search & PPC", ":material/campaign:"),
        ("strategy_studio", "Strategy & Report Studio", ":material/auto_stories:"),
    ]),
    ("COMPETITIVE INTEL", [
        ("comp_ads", "Competitor US Ads", ":material/ads_click:"),
        ("comp_blogs", "Rival Sitemaps & Blogs", ":material/hub:"),
    ]),
    ("RESOURCES", [
        ("guide", "User Guide & Playbooks", ":material/menu_book:"),
    ]),
]

if "nav_active_module" not in st.session_state:
    st.session_state["nav_active_module"] = "overview"
active_module = st.session_state["nav_active_module"]

nav_slot = st.sidebar.container()


def _select_nav_module(mod_id: str):
    st.session_state["nav_active_module"] = mod_id


def _render_sidebar_nav(counts: dict | None = None):
    c_map = counts or {}
    with nav_slot:
        for grp_lbl, items in NAV_GROUPS:
            st.markdown(f'<div class="cnxt-nav-grp">{grp_lbl}</div>', unsafe_allow_html=True)
            for mod_id, mod_lbl, mod_ico in items:
                badge = c_map.get(mod_id)
                btn_lbl = f"{mod_lbl}  ({badge})" if badge is not None else mod_lbl
                is_act = active_module == mod_id
                st.button(
                    btn_lbl,
                    icon=mod_ico,
                    key=f"nav_btn_{mod_id}",
                    type="primary" if is_act else "secondary",
                    width="stretch",
                    on_click=_select_nav_module,
                    args=(mod_id,),
                )


st.sidebar.divider()
st.sidebar.markdown('<div class="cnxt-nav-grp">WORKSPACE SETTINGS</div>', unsafe_allow_html=True)

_pe_ctrl = st.sidebar.toggle if hasattr(st.sidebar, "toggle") else st.sidebar.checkbox
plain_english_mode = _pe_ctrl(
    "Plain-English Guide Mode",
    value=True,
    key="sb_plain_english_mode",
    help="Shows concise, zero-jargon explanations and 'What to Do Next' coach cards at the top of each workspace. Turn off for a more compact power-user view.",
)

unfiltered_gsc_df = pd.DataFrame()
brand_regex = DEFAULT_BRAND_REGEX
site_url = DEFAULT_SITE_URL
lookback = 45
uploaded_json = None
uploaded_csv = None

with st.sidebar.expander("AI Analyst Settings", icon=":material/psychology:", expanded=False):
    auto_run_gemini_insights = st.checkbox(
        "Auto-Run Gemini Deep Findings",
        value=False,
        key="sb_auto_gemini",
        disabled=not bool(gemini_secret_key),
        help="When enabled, Gemini automatically synthesizes deep executive findings when you open each workspace (cached 24h per filter view). Off by default for instant browsing.",
    )
    sb_ai_mode_lbl = st.selectbox(
        "Gemini Analyst Speed:",
        ["Balanced (Gemini 4 Hydrogen / 3.8)", "Fast (Gemini 3.5 Flash-Lite)"],
        index=0,
        key="sb_ai_mode_lbl",
    )
    st.session_state["sb_ai_analyst_mode"] = "fast" if "Fast" in sb_ai_mode_lbl else "balanced"

with st.sidebar.expander("Data Source & Live Sync", icon=":material/cloud_sync:", expanded=False):
    data_source = st.selectbox(
        "Search Console Source",
        ["Live GSC API", "Upload GSC CSV / ZIP"],
        index=0,
        key="sb_data_source",
        help="Keep 'Live GSC API' selected for automatic live data (cached 1h).",
    )
    if data_source == "Live GSC API":
        if has_secrets:
            site_url = st.secrets["gsc_config"].get("site_url", DEFAULT_SITE_URL)
            brand_regex = st.secrets["gsc_config"].get("brand_regex", DEFAULT_BRAND_REGEX)
            lookback = st.slider("GSC History Window (Days)", 30, 180, 45, key="sb_lookback", help="Controls how many complete days of Google Search Console history are synced (30–180d) and available in the Global Date Picker.")
            if st.button("Force Refresh Live GSC & Sitemap", icon=":material/refresh:", type="primary", key="btn_force_gsc"):
                fetch_gsc_api_raw.clear()
                fetch_gsc_core_updates_bundle.clear()
                fetch_gsc_update_window_queries.clear()
                fetch_live_google_status_updates.clear()
                fetch_live_sitemap_paths.clear()
                _build_index_from_paths.clear()
                cluster_queries.clear()
                analyze_ai_overview_and_new_queries.clear()
                st.session_state["_force_sitemap_refresh"] = True
                st.session_state.pop("_pipe_cache", None)
                st.rerun()
            if st.button("Refresh Sitemap Only (2s)", icon=":material/account_tree:", key="btn_refresh_sm_sb"):
                st.session_state["_force_sitemap_refresh"] = True
                st.rerun()
        else:
            uploaded_json = st.file_uploader("Service Account JSON", type=["json"], key="sb_sa_json")
            site_url = st.text_input("GSC Property", value=DEFAULT_SITE_URL, key="sb_site_url")
            lookback = st.slider("GSC History Window (Days)", 30, 180, 45, key="sb_lookback_no_sec")
    else:
        uploaded_csv = st.file_uploader("Upload GSC Web CSV / ZIP", type=["csv", "zip"], key="sb_gsc_csv")

with st.sidebar.expander("B2B Scope & Noise Filters", icon=":material/filter_alt:", expanded=False):
    strict_b2b_filter = st.checkbox(
        "Strict Connext B2B Relevance",
        value=True,
        key="sb_strict_b2b",
        help="Blocks off-topic queries (holidays, weather, translations, personal tax/loans, tutorials). Updates instantly.",
    )
    exclude_local_ph = st.checkbox(
        "Filter Local PH / Student Noise",
        value=True,
        key="sb_excl_ph",
        help="Removes local PH directory and student searches. Updates instantly.",
    )
    exclude_glossary = st.checkbox(
        "Hide Glossary / 'Meaning' Queries",
        value=False,
        key="sb_excl_gloss",
        help="Hides TOFU definition lookups to focus on MOFU/BOFU demand. Updates instantly.",
    )
    custom_negatives = st.text_input(
        "Extra Excluded Words",
        placeholder="intern|sample|pdf",
        key="sb_custom_neg",
        help="Pipe- or comma-separated words to exclude globally. Updates instantly.",
    )

SENSITIVITY_PRESETS = {
    "Broad (All Verticals)": (15, 3, 1.18, 4),
    "Balanced": (30, 4, 1.30, 8),
    "Strict Breakouts": (50, 4, 1.40, 10),
}


def _sync_sensitivity_thresholds():
    sel_p = st.session_state.get("sb_preset_mode", "Broad (All Verticals)")
    p_imp, p_up, p_lift, p_slope = SENSITIVITY_PRESETS.get(sel_p, (15, 3, 1.18, 4))
    st.session_state["sb_min_daily_imp"] = p_imp
    st.session_state["sb_min_up_days"] = p_up
    st.session_state["sb_min_lift"] = p_lift
    st.session_state["sb_min_slope_pct"] = p_slope


if "sb_min_daily_imp" not in st.session_state:
    st.session_state["sb_min_daily_imp"] = 15
    st.session_state["sb_min_up_days"] = 3
    st.session_state["sb_min_lift"] = 1.18
    st.session_state["sb_min_slope_pct"] = 4

with st.sidebar.expander("Trend Sensitivity Thresholds", icon=":material/tune:", expanded=False):
    preset_mode = st.selectbox(
        "Preset",
        list(SENSITIVITY_PRESETS.keys()),
        index=0,
        key="sb_preset_mode",
        on_change=_sync_sensitivity_thresholds,
    )
    min_daily_imp = st.number_input("Min Avg Daily Impr.", 5, 5000, step=5, key="sb_min_daily_imp")
    min_up_days = st.slider("Weekly Upward Days", 2, 6, key="sb_min_up_days")
    min_lift = st.slider("Min Growth Multiplier", 1.05, 3.0, step=0.05, key="sb_min_lift")
    min_slope_pct = st.slider("Min Daily Slope (%)", 1, 40, step=1, key="sb_min_slope_pct")
    cluster_dist = st.slider("Topic Grouping Breadth", 0.30, 0.75, 0.55, 0.05, key="sb_cluster_dist")

st.sidebar.divider()
if st.sidebar.button("Lock / Sign Out", icon=":material/lock:", key="btn_signout"):
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.rerun()

# Execute Live GSC / CSV Sync (Memoized in session_state so tab switches are instant with zero redundant hashing)
_pc = st.session_state.setdefault("_pipe_cache", {})
_gsc_src_sig = None
_now_ts = datetime.now(timezone.utc).timestamp()
_gsc_cache_fresh = (_now_ts - float(_pc.get("gsc_fetched_at", 0.0))) < 3600.0

if data_source == "Live GSC API":
    if has_secrets:
        _gsc_src_sig = ("gsc_secrets", site_url, int(lookback))
        if _pc.get("gsc_sig") == _gsc_src_sig and _gsc_cache_fresh and "unfiltered_gsc_df" in _pc:
            unfiltered_gsc_df = _pc["unfiltered_gsc_df"]
        else:
            with st.spinner("Syncing Google Search Console & indexing connextglobal.com/sitemap.xml (30–60s on first load, cached 1h)..."):
                try:
                    unfiltered_gsc_df = fetch_gsc_api_raw(dict(st.secrets["gcp_service_account"]), site_url, lookback)
                except Exception as err:
                    _render_sidebar_nav()
                    st.error(f"GSC API Error: {err}")
                    st.stop()
            _pc.clear()
            _pc["gsc_sig"] = _gsc_src_sig
            _pc["gsc_fetched_at"] = _now_ts
            _pc["unfiltered_gsc_df"] = unfiltered_gsc_df
    elif uploaded_json:
        _gsc_src_sig = ("gsc_json", uploaded_json.name, uploaded_json.size, site_url, int(lookback))
        if _pc.get("gsc_sig") == _gsc_src_sig and _gsc_cache_fresh and "unfiltered_gsc_df" in _pc:
            unfiltered_gsc_df = _pc["unfiltered_gsc_df"]
        else:
            with st.spinner("Loading live Google Search Console data (30–60 seconds)..."):
                try:
                    _sa_creds_up = json.loads(_read_uploaded_bytes(uploaded_json).decode("utf-8-sig"))
                    unfiltered_gsc_df = fetch_gsc_api_raw(_sa_creds_up, site_url, lookback)
                except Exception as err:
                    _render_sidebar_nav()
                    st.error(f"GSC Service Account JSON Error: {err}")
                    st.stop()
            _pc.clear()
            _pc["gsc_sig"] = _gsc_src_sig
            _pc["gsc_fetched_at"] = _now_ts
            _pc["unfiltered_gsc_df"] = unfiltered_gsc_df
else:
    if uploaded_csv:
        _gsc_src_sig = ("gsc_csv", uploaded_csv.name, uploaded_csv.size)
        if _pc.get("gsc_sig") == _gsc_src_sig and "unfiltered_gsc_df" in _pc:
            unfiltered_gsc_df = _pc["unfiltered_gsc_df"]
        else:
            try:
                unfiltered_gsc_df = parse_gsc_web_upload(uploaded_csv)
                _pc.clear()
                _pc["gsc_sig"] = _gsc_src_sig
                _pc["gsc_fetched_at"] = _now_ts
                _pc["unfiltered_gsc_df"] = unfiltered_gsc_df
            except Exception as err:
                st.sidebar.error(str(err))

_mem_filt_sig = (_gsc_src_sig, brand_regex, custom_negatives, bool(exclude_local_ph), bool(strict_b2b_filter), bool(exclude_glossary))
if _pc.get("filt_sig") == _mem_filt_sig and "raw_df_full" in _pc:
    raw_df_full, harvested_neg_full_df = _pc["raw_df_full"], _pc["harvested_neg_full_df"]
else:
    raw_df_full, harvested_neg_full_df = apply_gsc_memory_filters(
        unfiltered_gsc_df, brand_regex, custom_negatives, exclude_local_ph, strict_b2b_filter, exclude_glossary
    )
    _pc["filt_sig"] = _mem_filt_sig
    _pc["raw_df_full"] = raw_df_full
    _pc["harvested_neg_full_df"] = harvested_neg_full_df

# Reserve topbar slot so it displays the exact active Global Date Picker window on the same render
_topbar_slot = st.empty()

def _render_site_topbar(win_lbl: str, is_custom_win: bool = False):
    _conn_pills = [
        '<span class="cnxt-chip cnxt-chip-ok">GSC Live</span>' if not raw_df_full.empty else '<span class="cnxt-chip cnxt-chip-warn">GSC Pending</span>',
        '<span class="cnxt-chip cnxt-chip-ai">Gemini AI</span>' if gemini_secret_key else '<span class="cnxt-chip">Gemini Off</span>',
    ]
    if is_custom_win:
        _conn_pills.insert(0, '<span class="cnxt-chip cnxt-chip-warn">Custom Period Active</span>')
    if has_serpapi_secret:
        _conn_pills.append('<span class="cnxt-chip cnxt-chip-blue">SerpApi Ready</span>')
    if has_bing_secret:
        _conn_pills.append('<span class="cnxt-chip cnxt-chip-blue">Bing WMT</span>')
    _topbar_slot.markdown(
        f"""<div class="cnxt-topbar">
<div class="cnxt-topbar-left">
  <span class="cnxt-domain-pill"><span class="cnxt-live-dot"></span>{svg_icon('globe', size=14, color='#005AAC')}connextglobal.com</span>
  <div class="cnxt-topbar-meta">
    <span><strong>Active Period:</strong> {html.escape(win_lbl)}</span>
    <span>•</span>
    <span><strong>Index:</strong> {html.escape(sitemap_source_label)}</span>
    <span>•</span>
    <span><strong>Data:</strong> 100% Verified GSC</span>
  </div>
</div>
<div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap;">{"".join(_conn_pills)}</div>
</div>""",
        unsafe_allow_html=True,
    )

if unfiltered_gsc_df.empty:
    _render_site_topbar("Not Synced")
    _render_sidebar_nav()
    st.info("Open **Data Source & Live Sync** in the left sidebar to connect Google Search Console or upload a GSC CSV.")
    st.stop()

if raw_df_full.empty:
    _render_site_topbar("Filtered Out")
    _render_sidebar_nav()
    st.warning("GSC data loaded successfully, but your current sidebar exclusions filtered out every row. Open **B2B Scope & Noise Filters** in the sidebar to relax exclusions.")
    st.stop()

# ==============================================================================
# GLOBAL DATE PICKER (SYNCS ALL TRENDS, DECAY, AI QUERIES, PAGE 1 HUBS & GOOGLE TRENDS)
# ==============================================================================
_sync_min_d = raw_df_full["date"].min().date()
_sync_max_d = raw_df_full["date"].max().date()
_sync_total_days = int((_sync_max_d - _sync_min_d).days) + 1

def _compute_global_preset_bounds(preset_name: str, min_d, max_d):
    if preset_name == "Last 7 Days":
        return max(min_d, max_d - timedelta(days=6)), max_d
    if preset_name == "Last 14 Days":
        return max(min_d, max_d - timedelta(days=13)), max_d
    if preset_name == "Last 30 Days":
        return max(min_d, max_d - timedelta(days=29)), max_d
    if preset_name == "This Month (MTD)":
        mtd_start = max_d.replace(day=1)
        return max(min_d, mtd_start), max_d
    if preset_name == "Previous Month":
        first_curr = max_d.replace(day=1)
        prev_end = first_curr - timedelta(days=1)
        prev_start = prev_end.replace(day=1)
        if prev_end < min_d:
            return min_d, max_d
        return max(min_d, prev_start), min(max_d, prev_end)
    return min_d, max_d

_GLOBAL_DT_PRESETS = [
    "Full Synced Window",
    "Last 7 Days",
    "Last 14 Days",
    "Last 30 Days",
    "This Month (MTD)",
    "Previous Month",
    "Custom Date Range",
]

if "global_dt_preset" not in st.session_state or st.session_state["global_dt_preset"] not in _GLOBAL_DT_PRESETS:
    st.session_state["global_dt_preset"] = "Full Synced Window"
if st.session_state.get("_global_dt_bounds_sig") != (_sync_min_d, _sync_max_d):
    st.session_state["_global_dt_bounds_sig"] = (_sync_min_d, _sync_max_d)
    if st.session_state["global_dt_preset"] != "Custom Date Range":
        _ps, _pe = _compute_global_preset_bounds(st.session_state["global_dt_preset"], _sync_min_d, _sync_max_d)
        st.session_state["global_dt_start"] = _ps
        st.session_state["global_dt_end"] = _pe
    else:
        _gs_cur = st.session_state.get("global_dt_start", _sync_min_d)
        _ge_cur = st.session_state.get("global_dt_end", _sync_max_d)
        if not (isinstance(_gs_cur, type(_sync_min_d)) and not isinstance(_gs_cur, datetime)):
            _gs_cur = _sync_min_d
        if not (isinstance(_ge_cur, type(_sync_max_d)) and not isinstance(_ge_cur, datetime)):
            _ge_cur = _sync_max_d
        st.session_state["global_dt_start"] = min(max(_gs_cur, _sync_min_d), _sync_max_d)
        st.session_state["global_dt_end"] = min(max(_ge_cur, _sync_min_d), _sync_max_d)

if "global_dt_start" not in st.session_state or not (isinstance(st.session_state["global_dt_start"], type(_sync_min_d)) and not isinstance(st.session_state["global_dt_start"], datetime)):
    st.session_state["global_dt_start"] = _sync_min_d
else:
    st.session_state["global_dt_start"] = min(max(st.session_state["global_dt_start"], _sync_min_d), _sync_max_d)
if "global_dt_end" not in st.session_state or not (isinstance(st.session_state["global_dt_end"], type(_sync_max_d)) and not isinstance(st.session_state["global_dt_end"], datetime)):
    st.session_state["global_dt_end"] = _sync_max_d
else:
    st.session_state["global_dt_end"] = min(max(st.session_state["global_dt_end"], _sync_min_d), _sync_max_d)

def _on_global_preset_change():
    _p_lbl = st.session_state.get("global_dt_preset", "Full Synced Window")
    if _p_lbl != "Custom Date Range":
        _ps, _pe = _compute_global_preset_bounds(_p_lbl, _sync_min_d, _sync_max_d)
        st.session_state["global_dt_start"] = _ps
        st.session_state["global_dt_end"] = _pe

def _on_global_date_manual_change():
    st.session_state["global_dt_preset"] = "Custom Date Range"

def _reset_global_date_full():
    st.session_state["global_dt_preset"] = "Full Synced Window"
    st.session_state["global_dt_start"] = _sync_min_d
    st.session_state["global_dt_end"] = _sync_max_d

with st.container(border=True):
    _gd1, _gd2, _gd3, _gd4 = st.columns([1.45, 1.0, 1.0, 0.78])
    _gd1.selectbox(
        "Global Date Period (Syncs Trends & All Modules)",
        _GLOBAL_DT_PRESETS,
        key="global_dt_preset",
        on_change=_on_global_preset_change,
        help="Choose a specific period or edit Start/End dates. All surging trends, decay alerts, charts, AI queries, Page 1 link hubs, and Google Trends coincide with this exact window.",
    )
    _global_start_d = _gd2.date_input(
        "Start Date",
        min_value=_sync_min_d,
        max_value=_sync_max_d,
        key="global_dt_start",
        on_change=_on_global_date_manual_change,
    )
    _global_end_d = _gd3.date_input(
        "End Date",
        min_value=_sync_min_d,
        max_value=_sync_max_d,
        key="global_dt_end",
        on_change=_on_global_date_manual_change,
    )
    with _gd4:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button(
            "Full Window",
            icon=":material/date_range:",
            on_click=_reset_global_date_full,
            key="btn_reset_global_dt",
            width="stretch",
            disabled=(_global_start_d == _sync_min_d and _global_end_d == _sync_max_d),
        )

if _global_start_d > _global_end_d:
    _global_start_d, _global_end_d = _global_end_d, _global_start_d
    st.caption("Start Date was after End Date — automatically swapped to a valid period.")

_g_start_ts = pd.Timestamp(_global_start_d).normalize()
_g_end_ts = pd.Timestamp(_global_end_d).normalize()
_global_span_days = int((_global_end_d - _global_start_d).days) + 1
_is_custom_global_period = (_global_start_d != _sync_min_d) or (_global_end_d != _sync_max_d)
_gsc_cal_days = _global_span_days
_gsc_win_lbl = f"{_global_start_d.strftime('%b %d')} – {_global_end_d.strftime('%b %d, %Y')} ({_global_span_days}d)"
_render_site_topbar(_gsc_win_lbl, is_custom_win=_is_custom_global_period)

if _is_custom_global_period:
    st.caption(
        f"Global period active: **{_gsc_win_lbl}** (from **{_sync_min_d.strftime('%b %d')} – {_sync_max_d.strftime('%b %d, %Y')}** synced GSC history; "
        "widen **Sidebar → Data Source → GSC History Window** up to 180d for older periods)."
    )

_date_slice_sig = (_mem_filt_sig, str(_global_start_d), str(_global_end_d))
if _pc.get("date_slice_sig") == _date_slice_sig and "raw_df_sliced" in _pc:
    raw_df, raw_df_upto_end, harvested_neg_df, _raw_period_cnt = _pc["raw_df_sliced"]
else:
    raw_df = raw_df_full[(raw_df_full["date"] >= _g_start_ts) & (raw_df_full["date"] <= _g_end_ts)].copy()
    raw_df_upto_end = raw_df_full[raw_df_full["date"] <= _g_end_ts].copy()
    if _is_custom_global_period:
        _unf_period = unfiltered_gsc_df[(unfiltered_gsc_df["date"] >= _g_start_ts) & (unfiltered_gsc_df["date"] <= _g_end_ts)]
        _raw_period_cnt = len(_unf_period)
        _, harvested_neg_df = apply_gsc_memory_filters(
            _unf_period, brand_regex, custom_negatives, exclude_local_ph, strict_b2b_filter, exclude_glossary
        )
    else:
        _raw_period_cnt = len(unfiltered_gsc_df)
        harvested_neg_df = harvested_neg_full_df
    _pc["date_slice_sig"] = _date_slice_sig
    _pc["raw_df_sliced"] = (raw_df, raw_df_upto_end, harvested_neg_df, _raw_period_cnt)

if raw_df.empty:
    _render_sidebar_nav()
    st.warning(f"No B2B GSC data exists inside **{_gsc_win_lbl}**. Click **Full Window** above or pick a different date range.")
    st.stop()

if _global_span_days < 3:
    _render_sidebar_nav()
    st.warning("Select at least **3 calendar days** in the Global Date Picker so trend velocity and surge comparisons can be computed.")
    st.stop()

_trend_pipe_sig = (_date_slice_sig, sitemap_content_hash, int(min_daily_imp), int(min_up_days), int(min_slope_pct), float(min_lift), float(cluster_dist), bool(strict_b2b_filter))
if _pc.get("trend_sig") == _trend_pipe_sig and "trends_bundle" in _pc:
    clustered_df, trends_df, decay_df, daily_topic_df, all_queries_df, pages_df, all_cal_dates = _pc["trends_bundle"]
else:
    with st.spinner(f"Analyzing trends & verified Service Pages for {_gsc_win_lbl}..."):
        # Pass raw_df_upto_end when custom period <14d so preceding baseline days remain available while all outputs strictly coincide with [_g_start_ts, _g_end_ts]
        _cluster_src_df = raw_df_upto_end if _global_span_days < 14 else raw_df
        clustered_df = cluster_queries(_cluster_src_df, cluster_dist, active_start=_g_start_ts, active_end=_g_end_ts)
        if clustered_df.empty:
            _render_sidebar_nav()
            st.warning("Only branded Connext searches remained in this date period. Widen the Global Date Picker or relax sidebar exclusions.")
            st.stop()
        trends_df, decay_df, daily_topic_df, all_queries_df, pages_df, all_cal_dates = analyze_trends_and_decay(
            clustered_df, live_set, live_df, live_vec, live_mat,
            min_daily_imp, min_up_days, min_slope_pct / 100.0, min_lift,
            strict_b2b=strict_b2b_filter,
            active_start=_g_start_ts,
            active_end=_g_end_ts,
        )
    _pc["trend_sig"] = _trend_pipe_sig
    _pc["trends_bundle"] = (clustered_df, trends_df, decay_df, daily_topic_df, all_queries_df, pages_df, all_cal_dates)

# ==============================================================================
# UNIFIED GLOBAL FILTER TOOLBAR (SHOWN ON GSC-DRIVEN WORKSPACES)
# ==============================================================================
def _reset_global_filters():
    st.session_state["gf_vert"] = "All Verticals"
    st.session_state["gf_act"] = "All Actions"
    st.session_state["gf_funnel"] = "All Funnel Stages"
    st.session_state["gf_search"] = ""


# Pre-load weekly AI queries (memoized & strictly coinciding with active Global Date Picker)
_ai_default_win = min(7, _global_span_days)
_ai_src_df = raw_df_upto_end
_ai7_sig = (_date_slice_sig, sitemap_content_hash, int(_ai_default_win))
if _pc.get("ai7_sig") == _ai7_sig and "ai7_bundle" in _pc:
    ai_weekly_all_df, ai_weekly_meta = _pc["ai7_bundle"]
else:
    ai_weekly_all_df, ai_weekly_meta = analyze_ai_overview_and_new_queries(_ai_src_df, tuple(sorted(live_set)), new_window_days=_ai_default_win)
    _pc["ai7_sig"] = _ai7_sig
    _pc["ai7_bundle"] = (ai_weekly_all_df, ai_weekly_meta)

v_counts = trends_df["sector"].value_counts().to_dict() if not trends_df.empty else {}
d_v_counts = decay_df["Vertical"].value_counts().to_dict() if not decay_df.empty else {}
ai_v_counts = ai_weekly_all_df["vertical"].value_counts().to_dict() if not ai_weekly_all_df.empty else {}
v_keys = ["All Verticals"] + [v for v in ALL_CONNEXT_VERTICALS if v_counts.get(v, 0) > 0 or d_v_counts.get(v, 0) > 0 or ai_v_counts.get(v, 0) > 0]
if st.session_state.get("gf_vert") not in v_keys:
    st.session_state["gf_vert"] = "All Verticals"

a_counts = trends_df["team_action"].value_counts().to_dict() if not trends_df.empty else {}
sd_count = int(trends_df["is_striking_distance"].sum()) if not trends_df.empty else 0
a_keys = [
    "All Actions",
    "Launch Paid Ads",
    "Update Existing Page",
    "Write New Page",
    "Defend Top 3 Rank",
    "Striking Distance",
]
a_labels = {
    "All Actions": "All Actions",
    "Launch Paid Ads": f"Launch Paid Ads ({a_counts.get('Launch Paid Ads', 0)})",
    "Update Existing Page": f"Update Existing Page ({a_counts.get('Update Existing Page', 0)})",
    "Write New Page": f"Write New Page ({a_counts.get('Write New Page', 0)})",
    "Defend Top 3 Rank": f"Defend Top 3 Rank ({a_counts.get('Defend Top 3 Rank', 0)})",
    "Striking Distance": f"Striking Distance #4–#15 ({sd_count})",
}

show_global_toolbar = active_module in ("overview", "pages", "ai_topics", "content", "paid_ads")
if show_global_toolbar:
    with st.container(border=True):
        fc1, fc2, fc3, fc4 = st.columns([1.35, 1.35, 1.05, 1.35])
        sel_vert = fc1.selectbox(
            "Vertical",
            v_keys,
            format_func=lambda v: "All Verticals" if v == "All Verticals" else f"{v} ({v_counts.get(v, 0)})",
            key="gf_vert",
        )
        sel_act = fc2.selectbox(
            "Action Queue",
            a_keys,
            format_func=lambda a: a_labels.get(a, a),
            key="gf_act",
        )
        sel_funnel = fc3.selectbox(
            "Buyer Funnel",
            ["All Funnel Stages", "BOFU — Ready to Buy", "MOFU — Evaluating", "TOFU — Awareness"],
            key="gf_funnel",
        )
        search_box = fc4.text_input(
            "Keyword or URL Filter",
            placeholder="e.g., medical billing, cpa, -dental",
            help="Comma = OR terms. Prefix '-' to exclude.",
            key="gf_search",
        )
else:
    sel_vert = st.session_state.get("gf_vert", "All Verticals")
    sel_act = st.session_state.get("gf_act", "All Actions")
    sel_funnel = st.session_state.get("gf_funnel", "All Funnel Stages")
    search_box = st.session_state.get("gf_search", "")

active_vertical_name = None if sel_vert == "All Verticals" else sel_vert
inc_search, exc_search = _parse_search_terms(search_box)

f_trends = trends_df.copy()
if not f_trends.empty:
    if active_vertical_name:
        f_trends = f_trends[f_trends["sector"] == active_vertical_name]
    if sel_act != "All Actions":
        f_trends = f_trends[f_trends["is_striking_distance"]] if sel_act == "Striking Distance" else f_trends[f_trends["team_action"] == sel_act]
    if sel_funnel != "All Funnel Stages":
        f_trends = f_trends[f_trends["funnel"] == sel_funnel]
    if inc_search or exc_search:
        def _topic_matches_global_search(r) -> bool:
            core_hay = " ".join([
                str(r.get("topic", "")),
                str(r.get("primary_page", "")),
                str(r.get("recommended_money_page", "")),
                str(r.get("closest_existing_url", "")),
            ]).lower()
            # Apply -exclude strictly on topic & URLs so a single stray sub-query never nukes an entire valid cluster
            if exc_search and any(ex in core_hay for ex in exc_search):
                return False
            if inc_search:
                full_hay = core_hay + " " + " ".join(r.get("queries_list") or []).lower()
                return any(term in full_hay for term in inc_search)
            return True

        f_trends = f_trends[f_trends.apply(_topic_matches_global_search, axis=1)]
    f_trends = f_trends.reset_index(drop=True)

f_queries = all_queries_df[all_queries_df["topic"].isin(f_trends["topic"])].copy() if (not all_queries_df.empty and not f_trends.empty) else pd.DataFrame()
if not f_queries.empty and exc_search:
    f_queries = f_queries[
        f_queries.apply(
            lambda r: _matches_search_terms(f"{r.get('query', '')} {r.get('top_page', '')}", [], exc_search),
            axis=1,
        )
    ].reset_index(drop=True)
f_pages = pages_df[pages_df["topic"].isin(f_trends["topic"])].copy() if (not pages_df.empty and not f_trends.empty) else pd.DataFrame()
f_decay = decay_df.copy()
if not f_decay.empty:
    if active_vertical_name:
        f_decay = f_decay[f_decay["Vertical"] == active_vertical_name]
    if inc_search or exc_search:
        f_decay = f_decay[
            f_decay.apply(
                lambda r: _matches_search_terms(f"{r.get('Topic', '')} {r.get('Affected Page', '')}", inc_search, exc_search),
                axis=1,
            )
        ]
    f_decay = f_decay.reset_index(drop=True)

has_active_global_filter = bool(active_vertical_name or sel_act != "All Actions" or sel_funnel != "All Funnel Stages" or search_box.strip())
if show_global_toolbar:
    active_chips = []
    if active_vertical_name:
        active_chips.append(f'<span class="cnxt-chip cnxt-chip-blue">Vertical: {html.escape(active_vertical_name)}</span>')
    if sel_act != "All Actions":
        active_chips.append(f'<span class="cnxt-chip cnxt-chip-warn">Action: {html.escape(sel_act)}</span>')
    if sel_funnel != "All Funnel Stages":
        active_chips.append(f'<span class="cnxt-chip cnxt-chip-ai">Funnel: {html.escape(sel_funnel)}</span>')
    if search_box.strip():
        active_chips.append(f'<span class="cnxt-chip">Query: {html.escape(search_box.strip())}</span>')

    strip_c1, strip_c2 = st.columns([4.4, 0.85])
    if active_chips:
        strip_c1.markdown(
            f'<div class="cnxt-filter-chips">{"".join(active_chips)}'
            f'<span style="font-size:0.75rem;color:#64748B;margin-left:4px;">Showing <strong>{len(f_trends)}</strong>/{len(trends_df)} topics • <strong>{len(f_decay)}</strong> decay</span></div>',
            unsafe_allow_html=True,
        )
        strip_c2.button("Reset Filters", icon=":material/filter_alt_off:", on_click=_reset_global_filters, width="stretch", key="btn_reset_gf")
    else:
        strip_c1.caption(
            f"Scope ({_global_span_days}d): **{_raw_period_cnt:,}** raw GSC rows → **{len(raw_df):,}** B2B rows → "
            f"**{len(trends_df)}** surging topics • **{len(f_decay)}** decay alerts"
        )

    if trends_df.empty:
        st.warning("No surging B2B topics matched your sidebar sensitivity thresholds. Open **Trend Sensitivity Thresholds** in the sidebar and choose **Broad (All Verticals)**.")
    elif f_trends.empty and active_module in ("overview", "content", "paid_ads"):
        st.info("No surging topics match your active global filters. Click **Reset Filters** above or switch workspace in the left rail.")

# --- PAGE 1 INTERNAL LINK HUBS (ORGANIC POSITION #1-#10, STRICTLY INSIDE GLOBAL DATE PICKER) ---
_p1_sig = (_date_slice_sig, sitemap_content_hash, int(_global_span_days))
if _pc.get("p1_sig") == _p1_sig and "page1_hubs_all_df" in _pc:
    page1_hubs_all_df = _pc["page1_hubs_all_df"]
else:
    page1_hubs_all_df = build_page1_internal_link_hubs(raw_df, live_set, lookback_days=_global_span_days, max_pos=10.0, include_branded=False)
    _pc["p1_sig"] = _p1_sig
    _pc["page1_hubs_all_df"] = page1_hubs_all_df

f_page1_hubs = page1_hubs_all_df.copy()
if not f_page1_hubs.empty:
    if active_vertical_name:
        f_page1_hubs = f_page1_hubs[f_page1_hubs["Vertical"] == active_vertical_name]
    if inc_search or exc_search:
        f_page1_hubs = f_page1_hubs[
            f_page1_hubs.apply(
                lambda r: _matches_search_terms(
                    f"{r.get('Page URL', '')} {r.get('Top Page 1 Queries', '')} {r.get('Suggested Anchor Text', '')}",
                    inc_search,
                    exc_search,
                ),
                axis=1,
            )
        ]
    f_page1_hubs = f_page1_hubs.reset_index(drop=True)

kp_lookup_dict = st.session_state.get("kp_lookup_dict", {})
_gf_sig = (_trend_pipe_sig, active_vertical_name, sel_act, sel_funnel, search_box.strip(), st.session_state.get("kp_file_sig"))
if _pc.get("derived_sig") == _gf_sig and "derived_bundle" in _pc:
    ads_topics_df, rec_kws_df, truly_new_df, existing_blogs_df, existing_services_df, internal_links_df = _pc["derived_bundle"]
else:
    ads_topics_df, rec_kws_df = build_real_ads_tables(f_trends, f_queries, kp_lookup_dict)
    truly_new_df, existing_blogs_df, existing_services_df = build_content_tables(f_trends)
    internal_links_df = build_internal_linking_plan(f_trends, clustered_df, all_cal_dates)
    _pc["derived_sig"] = _gf_sig
    _pc["derived_bundle"] = (ads_topics_df, rec_kws_df, truly_new_df, existing_blogs_df, existing_services_df, internal_links_df)

# --- WEEKLY AI OVERVIEW & BRAND-NEW QUERY PREVIEW (SCOPED TO ACTIVE GLOBAL FILTERS) ---
f_ai_weekly_preview = ai_weekly_all_df.copy()
if not f_ai_weekly_preview.empty:
    if active_vertical_name:
        f_ai_weekly_preview = f_ai_weekly_preview[f_ai_weekly_preview["vertical"] == active_vertical_name]
    if sel_funnel != "All Funnel Stages":
        f_ai_weekly_preview = f_ai_weekly_preview[f_ai_weekly_preview["funnel"] == sel_funnel]
    if inc_search or exc_search:
        f_ai_weekly_preview = f_ai_weekly_preview[
            f_ai_weekly_preview.apply(
                lambda r: _matches_search_terms(f"{r.get('query', '')} {r.get('top_page', '')}", inc_search, exc_search),
                axis=1,
            )
        ]
brand_new_ai_badge = int(
    (
        (f_ai_weekly_preview["is_brand_new"])
        & (f_ai_weekly_preview["aio_score"] >= 35)
        & (f_ai_weekly_preview["word_count"] >= 4)
        & (~f_ai_weekly_preview["is_synthetic_prompt"])
    ).sum()
) if not f_ai_weekly_preview.empty else 0
weighted_rank_kpi = compute_weighted_avg_rank(f_trends)

_nav_bofu_cnt = int((f_trends["funnel"] == "BOFU — Ready to Buy").sum()) if not f_trends.empty else 0
_nav_content_tasks = len(truly_new_df) + len(existing_blogs_df) + len(existing_services_df)
_render_sidebar_nav({
    "overview": len(f_trends),
    "pages": len(f_decay),
    "core_updates": "25–26",
    "ai_topics": brand_new_ai_badge,
    "content": _nav_content_tasks,
    "paid_ads": _nav_bofu_cnt,
    "strategy_studio": "3 Tools",
    "comp_ads": len(COMPETITORS_REGISTRY),
    "comp_blogs": len(COMPETITORS_REGISTRY),
})

# ==============================================================================
# MODULE 1: OVERVIEW & DEMAND RADAR
# ==============================================================================
if active_module == "overview":
    render_workspace_header(
        "ORGANIC RESEARCH / OVERVIEW",
        "Domain Overview & Demand Radar",
        "Real-time Google Search Console demand velocity, SERP position distribution, funnel mix, and verified commercial page routing.",
        "Shows Connext-relevant B2B topics gaining search visibility on Google using 100% real GSC Impressions, Clicks, CTR, and Rank.",
        "Unified domain KPI strip, Ahrefs-style SERP position distribution bar, branded vs. non-branded visibility curves, and a multi-sheet Excel workbook.",
        "Review surging B2B topics by horizon, inspect individual daily trend curves, export the Excel report, or generate an Executive Teams Brief.",
    )
    render_plain_english_guide(
        "Real Google searches where US B2B buyers are seeing Connext right now, filtered to your active Global Date Period.",
        "<strong>Impressions</strong> = views on Google; <strong>CTR</strong> = % who clicked; <strong>Rank #1–#10</strong> = Google Page 1; <strong>BOFU</strong> = buyers ready to hire now.",
        "Check the <strong>Next Step</strong> column in the table below, export Excel for leadership, or use a 1-click goal shortcut below.",
        role_tag="Leadership, Marketing, Sales & Writers",
    )
    if st.session_state.get("sb_plain_english_mode", True):
        with st.expander("What Do You Want to Do Today? (1-Click Shortcuts)", icon=":material/explore:", expanded=False):
            render_goal_launcher("ov_gl")

    top_bar1, top_bar2 = st.columns([2.9, 1.1])
    with top_bar1:
        horizon = render_segmented(
            "Surge Window:",
            ["All Surging", "Today (3-Day Spike)", "This Week (7-Day)", "This Month (30-Day)"],
            default="All Surging",
            key="seg_horizon",
        )

    vdf = f_trends.copy()
    g_lbl = "Peak Surge"
    _h_pill = "ALL SURGING"
    _use_30d_view = "This Month" in horizon
    if not vdf.empty:
        if "Today" in horizon:
            vdf = vdf[vdf["is_today"]].reset_index(drop=True).copy()
            g_lbl = "3d Surge"
            _h_pill = "3D SPIKE"
            if not vdf.empty:
                vdf["signed_growth"] = vdf["growth_pct_3d"].apply(fmt_signed_pct)
        elif "This Week" in horizon:
            vdf = vdf[vdf["is_week"]].reset_index(drop=True).copy()
            g_lbl = "7d Growth"
            _h_pill = "7D TREND"
            if not vdf.empty:
                vdf["signed_growth"] = vdf["growth_pct_week"].apply(fmt_signed_pct)
        elif _use_30d_view:
            vdf = vdf[vdf["is_month"]].reset_index(drop=True).copy()
            g_lbl = "30d Growth"
            _h_pill = "30D TREND"
            if not vdf.empty:
                vdf["signed_growth"] = vdf["month_growth_pct"].apply(fmt_signed_pct)
        else:
            vdf["signed_growth"] = vdf.apply(format_peak_surge, axis=1)

    _eff_recent_d = min(7, _global_span_days)
    _eff_month_d = min(30, _global_span_days)
    _imp_col = "impressions_30d" if _use_30d_view else "impressions_7d"
    _clk_col = "clicks_30d" if _use_30d_view else "clicks_7d"
    _ctr_col = "real_ctr_30d_%" if _use_30d_view else "real_ctr_7d_%"
    _win_tag = f"{_eff_month_d}d" if _use_30d_view else f"{_eff_recent_d}d"
    _win_long = f"{_eff_month_d}-Day" if _use_30d_view else f"{_eff_recent_d}-Day"

    _imp_view_tot = int(vdf[_imp_col].sum()) if not vdf.empty else 0
    _clk_view_tot = int(vdf[_clk_col].sum()) if not vdf.empty else 0
    _ctr_view_tot = round((_clk_view_tot / max(_imp_view_tot, 1)) * 100, 2) if _imp_view_tot > 0 else 0.0
    _vdf_w_rank = compute_weighted_avg_rank(vdf, weight_col=_imp_col)

    with top_bar2:
        exec_summary_df = pd.DataFrame([
            {"Metric": "Report Date (UTC)", "Value": datetime.now(timezone.utc).strftime("%Y-%m-%d")},
            {"Metric": "GSC History Window", "Value": _gsc_win_lbl},
            {"Metric": "Active Surge Window", "Value": horizon},
            {"Metric": "Surging B2B Topics (Active Window)", "Value": len(vdf)},
            {"Metric": "Content Decay Alerts", "Value": len(f_decay)},
            {"Metric": f"Real {_win_tag} Impressions (GSC)", "Value": _imp_view_tot},
            {"Metric": f"Real {_win_tag} Clicks (GSC)", "Value": _clk_view_tot},
            {"Metric": "Impression-Weighted Avg Google Rank", "Value": _vdf_w_rank},
        ])
        surging_export = vdf[["topic", "horizons", "top_rising_queries", "sector", "funnel", "funnel_reason", "priority_score", "team_action", "impressions_7d", "clicks_7d", "real_ctr_7d_%", "impressions_30d", "clicks_30d", "real_ctr_30d_%", "google_rank_label", "primary_page", "primary_page_role", "recommended_money_page"]] if not vdf.empty else pd.DataFrame()
        _xlsx_sig = (_gf_sig, horizon)
        if _pc.get("xlsx_sig") == _xlsx_sig and "xlsx_bytes" in _pc:
            excel_bytes = _pc["xlsx_bytes"]
        else:
            excel_bytes = build_enterprise_excel_bytes({
                "Executive Summary": exec_summary_df,
                "Surging Topics": surging_export,
                "Content Decay Alerts": f_decay,
                "Ads Topic Queue": ads_topics_df,
                "Suggested Keywords": rec_kws_df.head(500) if not rec_kws_df.empty else pd.DataFrame(),
                "Harvested Negatives": harvested_neg_df,
                "New Blog Topics": truly_new_df,
                "Existing Blog Refreshes": existing_blogs_df,
                "Service Page Optimizations": existing_services_df,
                "Page 1 Link Hubs": f_page1_hubs.drop(columns=["_search_blob"], errors="ignore") if not f_page1_hubs.empty else pd.DataFrame(),
                "Internal Linking": internal_links_df,
                "New Weekly AI Queries": f_ai_weekly_preview[f_ai_weekly_preview["is_brand_new"] & (~f_ai_weekly_preview["is_synthetic_prompt"])].head(500) if not f_ai_weekly_preview.empty else pd.DataFrame(),
            })
            _pc["xlsx_sig"] = _xlsx_sig
            _pc["xlsx_bytes"] = excel_bytes
        st.download_button(
            "Export Full Workbook (.xlsx)",
            excel_bytes,
            icon=":material/download:",
            file_name=f"connext_enterprise_search_report_{datetime.now(timezone.utc).strftime('%Y%m%d')}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_exec_xlsx",
            width="stretch",
        )

    render_kpi_strip([
        {"label": "Surging B2B Topics", "value": f"{len(vdf):,}", "pill": _h_pill, "tone": "blue", "sub": f"{int(vdf['is_striking_distance'].sum()) if not vdf.empty else 0} in striking distance (#4–15)"},
        {"label": f"New {_ai_default_win}d AI Queries", "value": f"{brand_new_ai_badge:,}", "pill": "0 PRIOR", "tone": "ai", "sub": f"Brand-new {_ai_default_win}d prompts (AIO score >= 35)"},
        {"label": "Content Decay Alerts", "value": f"{len(f_decay):,}", "pill": "WATCH" if len(f_decay) > 0 else "CLEAN", "tone": "red" if len(f_decay) > 0 else "ok", "sub": "Drop >= 22% impr. or >= 2.5 ranks"},
        {"label": f"{_win_tag} Organic Impressions", "value": f"{_imp_view_tot:,}", "pill": f"{_clk_view_tot:,} CLICKS", "tone": "ok", "sub": f"Blended {_win_tag} CTR: {_ctr_view_tot:.2f}%"},
        {"label": "Weighted Avg Position", "value": f"#{_vdf_w_rank:.1f}" if _vdf_w_rank > 0 else "—", "pill": f"{_win_tag.upper()} RANK", "tone": "warn" if _vdf_w_rank > 10 else "ok", "sub": f"Weighted across {len(vdf)} active topics"},
    ])

    render_serp_distribution_bar(vdf)

    ov_findings, ov_ctx = build_overview_insights(vdf, f_decay, raw_df, all_cal_dates, brand_new_ai_badge, horizon)
    render_ai_insights_panel("overview", f"Domain Overview Findings ({horizon})", ov_findings, ov_ctx, gemini_secret_key, auto_run_gemini_insights)

    if vdf.empty:
        st.info(f"No topics flagged under **{horizon}**.")
    else:
        # Row 1: Visibility Area Curve + Funnel Stage Breakdown (Classic SEO Suite Overview)
        h_c1, h_c2 = st.columns([1.55, 1])
        with h_c1:
            with st.container(border=True):
                st.markdown("#### :material/show_chart: Organic Search Visibility (Branded vs. Non-Branded)")
                if has_active_global_filter:
                    st.caption("Sitewide Connext Branded vs. Non-Branded curve for the active date period (unfiltered by Vertical/Action).")
                bnb_grid = pd.MultiIndex.from_product([all_cal_dates, [True, False]], names=["date", "is_branded"])
                _bnb_clean = raw_df[~raw_df["query"].apply(is_synthetic_bot_prompt)] if not raw_df.empty else raw_df
                bnb = _bnb_clean.groupby(["date", "is_branded"])["impressions"].sum().reindex(bnb_grid, fill_value=0).reset_index()
                nb_s = bnb[~bnb["is_branded"]].sort_values("date")
                br_s = bnb[bnb["is_branded"]].sort_values("date")
                fig_bnb = go.Figure()
                fig_bnb.add_trace(go.Scatter(
                    x=nb_s["date"], y=nb_s["impressions"], name="Non-Branded (B2B Acquisition)",
                    mode="lines", line=dict(color=CNXT_COLORS["blue"], width=2.4, shape="spline"),
                    fill="tozeroy", fillcolor="rgba(0, 90, 172, 0.10)",
                ))
                fig_bnb.add_trace(go.Scatter(
                    x=br_s["date"], y=br_s["impressions"], name="Branded (Connext Awareness)",
                    mode="lines", line=dict(color=CNXT_COLORS["sun"], width=2.2, shape="spline"),
                    fill="tozeroy", fillcolor="rgba(229, 139, 37, 0.08)",
                ))
                fig_bnb.update_layout(margin=dict(l=6, r=8, t=8, b=48), yaxis_title="Daily Impressions", xaxis=dict(tickformat="%b %d"))
                st.plotly_chart(style_plotly_light(fig_bnb, height=270, legend_bottom=True, unified_hover=True), width="stretch")

        with h_c2:
            with st.container(border=True):
                st.markdown(f"#### :material/donut_large: Demand by Buyer Funnel Stage ({_win_long})")
                f_agg = vdf.groupby("funnel", as_index=False).agg(topics=("topic", "count"), impr=(_imp_col, "sum"))
                fig_f = px.pie(
                    f_agg, names="funnel", values="impr", hole=0.58, color="funnel",
                    color_discrete_map={"BOFU — Ready to Buy": CNXT_COLORS["sun"], "MOFU — Evaluating": CNXT_COLORS["blue"], "TOFU — Awareness": CNXT_COLORS["teal"]},
                )
                fig_f.update_traces(textposition="inside", textinfo="percent", textfont=dict(size=11, color="#FFFFFF"))
                fig_f.update_layout(margin=dict(l=8, r=8, t=8, b=36))
                st.plotly_chart(style_plotly_light(fig_f, height=270, legend_bottom=True), width="stretch")

        # Row 2: Top Surging Topics + Vertical Distribution
        c1, c2 = st.columns([1.25, 1])
        with c1:
            with st.container(border=True):
                st.markdown(f"#### :material/trending_up: Top Surging B2B Topics ({_win_long} Impressions)")
                top_bar_df = vdf.sort_values(_imp_col, ascending=False).head(10)
                fig_t = px.bar(
                    top_bar_df, x=_imp_col, y="topic", orientation="h", color="team_action", text="signed_growth",
                    color_discrete_map={"Launch Paid Ads": CNXT_COLORS["sun"], "Update Existing Page": CNXT_COLORS["blue"], "Write New Page": CNXT_COLORS["indigo"], "Defend Top 3 Rank": CNXT_COLORS["emerald"]},
                    custom_data=["google_rank_label", _clk_col, "funnel", "signed_growth"],
                    labels={_imp_col: f"{_win_long} Impressions", "topic": "", "team_action": ""},
                )
                fig_t.update_traces(textposition="outside", cliponaxis=False, hovertemplate=f"<b>%{{y}}</b><br>{_win_tag} Impr: <b>%{{x:,}}</b><br>{_win_tag} Clicks: <b>%{{customdata[1]:,}}</b><br>Surge: <b>%{{customdata[3]}}</b><br>Rank: <b>%{{customdata[0]}}</b><br>Funnel: %{{customdata[2]}}<extra></extra>")
                _max_t = float(top_bar_df[_imp_col].max()) if not top_bar_df.empty else 100.0
                fig_t.update_layout(margin=dict(l=5, r=85, t=8, b=46), yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, max(_max_t, 1.0) * 1.24]))
                st.plotly_chart(style_plotly_light(fig_t, height=345, legend_bottom=True), width="stretch")

        with c2:
            with st.container(border=True):
                st.markdown(f"#### :material/business_center: {_win_long} Impressions by Business Vertical")
                sec_df = vdf.groupby("sector", as_index=False).agg(topics=("topic", "count"), impr=(_imp_col, "sum")).sort_values("impr", ascending=True)
                sec_df["lbl"] = sec_df["topics"].apply(lambda n: f"{n} topic" if int(n) == 1 else f"{n} topics")
                fig_s = px.bar(sec_df, x="impr", y="sector", orientation="h", text="lbl", color_discrete_sequence=[CNXT_COLORS["twilight"]], labels={"impr": f"{_win_long} Impressions", "sector": ""})
                fig_s.update_traces(textposition="outside", cliponaxis=False)
                _max_s = float(sec_df["impr"].max()) if not sec_df.empty else 100.0
                fig_s.update_layout(margin=dict(l=5, r=78, t=8, b=46), xaxis=dict(range=[0, max(_max_s, 1.0) * 1.26]))
                st.plotly_chart(style_plotly_light(fig_s, height=345), width="stretch")

        # Row 3: Topic Daily Trend Inspector Card
        with st.container(border=True):
            st.markdown("#### :material/query_stats: Topic Trend Inspector")
            sel_t = st.selectbox("Select a topic cluster to inspect daily search velocity:", vdf["topic"].tolist(), key="sel_ov_topic")
            sr = vdf[vdf["topic"] == sel_t].iloc[0]
            st.markdown(
                f"""<div class="cnxt-callout">
<div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px;">
  <strong style="font-size:0.95rem;">{html.escape(sr['topic'].title())}</strong>
  <span class="cnxt-chip cnxt-chip-blue">{html.escape(str(sr['sector']))}</span>
  <span class="cnxt-chip cnxt-chip-warn">{html.escape(str(sr['funnel']))}</span>
  <span class="cnxt-chip cnxt-chip-ok">Priority {sr['priority_score']}/100</span>
  <span class="cnxt-chip">{html.escape(str(sr['google_rank_label']))}</span>
  <span class="cnxt-chip">{html.escape(str(sr['signed_growth']))}</span>
</div>
<div><strong>{_win_tag} Metrics:</strong> {sr[_imp_col]:,} impr. • {sr[_clk_col]:,} clicks • {sr[_ctr_col]:.2f}% CTR • Horizons: {html.escape(str(sr['horizons']))}</div>
<div><strong>Ranking ({html.escape(str(sr['primary_page_role']))}):</strong> <code>{html.escape(str(sr['primary_page']))}</code> &nbsp;→&nbsp; <strong>Target ({html.escape(str(sr['best_money_role']))}):</strong> <code>{html.escape(str(sr['recommended_money_page']))}</code></div>
</div>""",
                unsafe_allow_html=True,
            )
            ts_raw = daily_topic_df[daily_topic_df["topic"] == sel_t].set_index("date")["impressions"]
            ts = ts_raw.reindex(all_cal_dates, fill_value=0).reset_index()
            ts.columns = ["date", "impressions"]
            ts["avg7"] = ts["impressions"].rolling(7, min_periods=1).mean().round(1)
            fig_l = go.Figure()
            fig_l.add_trace(go.Bar(x=ts["date"], y=ts["impressions"], name="Daily Impressions", marker_color="rgba(0, 90, 172, 0.22)"))
            fig_l.add_trace(go.Scatter(x=ts["date"], y=ts["avg7"], mode="lines+markers", name="7-Day Rolling Avg", line=dict(color=CNXT_COLORS["blue"], width=2.6, shape="spline"), marker=dict(color=CNXT_COLORS["twilight"], size=4)))
            fig_l.update_layout(margin=dict(l=8, r=8, t=8, b=48), xaxis=dict(tickformat="%b %d"))
            st.plotly_chart(style_plotly_light(fig_l, height=245, legend_bottom=True, unified_hover=True), width="stretch")

        # Row 4: Full Surging Topics Explorer Table with Dedicated Multi-Facet Filters
        with st.container(border=True):
            def _reset_explorer_filters():
                for _ek in ("exp_ms_surging", "exp_ms_funnel", "exp_ms_rank", "exp_ms_action", "exp_ms_vert", "exp_ms_prole"):
                    st.session_state[_ek] = []
                st.session_state["exp_sl_prio"] = 0
                st.session_state["exp_in_q"] = ""

            _exp_hdr_slot = st.empty()

            # Explorer Filter Row 1: Surging In, Funnel Stage, Google Rank Tier, Next Step
            _ex1, _ex2, _ex3, _ex4 = st.columns([1.2, 1.15, 1.25, 1.15])
            _exp_surging_opts = [
                "Today",
                "Week",
                "Month",
                "Multi-Horizon (2+)",
                "All 3 (Today | Week | Month)",
            ]
            _exp_sel_surging = _ex1.multiselect(
                "Surging In:",
                _exp_surging_opts,
                placeholder="All horizons...",
                key="exp_ms_surging",
            )
            _exp_funnel_opts = [f for f in ["BOFU — Ready to Buy", "MOFU — Evaluating", "TOFU — Awareness"] if f in set(vdf["funnel"].tolist())]
            if st.session_state.get("exp_ms_funnel"):
                st.session_state["exp_ms_funnel"] = [x for x in st.session_state["exp_ms_funnel"] if x in _exp_funnel_opts]
            _exp_sel_funnel = _ex2.multiselect(
                "Funnel Stage:",
                _exp_funnel_opts,
                placeholder="All funnel stages...",
                key="exp_ms_funnel",
            )
            _exp_rank_opts = [
                "Top 3 (#1–3)",
                "Page 1 (#4–10)",
                "Striking Distance (#4–15)",
                "Page 2 (#11–20)",
                "Page 3+ (#21+)",
                "Not Ranking",
            ]
            _exp_sel_rank = _ex3.multiselect(
                "Google Rank:",
                _exp_rank_opts,
                placeholder="All rank tiers...",
                key="exp_ms_rank",
            )
            _exp_act_opts = sorted(vdf["team_action"].dropna().unique().tolist())
            if st.session_state.get("exp_ms_action"):
                st.session_state["exp_ms_action"] = [x for x in st.session_state["exp_ms_action"] if x in _exp_act_opts]
            _exp_sel_act = _ex4.multiselect(
                "Next Step:",
                _exp_act_opts,
                placeholder="All actions...",
                key="exp_ms_action",
            )

            # Explorer Filter Row 2: Vertical, Ranking Page Type, Min Priority, Quick Search
            _ex5, _ex6, _ex7, _ex8 = st.columns([1.25, 1.15, 1.0, 1.35])
            _exp_vert_opts = sorted(vdf["sector"].dropna().unique().tolist())
            if st.session_state.get("exp_ms_vert"):
                st.session_state["exp_ms_vert"] = [x for x in st.session_state["exp_ms_vert"] if x in _exp_vert_opts]
            _exp_sel_vert = _ex5.multiselect(
                "Vertical:",
                _exp_vert_opts,
                placeholder="All verticals...",
                key="exp_ms_vert",
            )
            _exp_prole_opts = sorted(vdf["primary_page_role"].dropna().unique().tolist())
            if st.session_state.get("exp_ms_prole"):
                st.session_state["exp_ms_prole"] = [x for x in st.session_state["exp_ms_prole"] if x in _exp_prole_opts]
            _exp_sel_prole = _ex6.multiselect(
                "Ranking Page Type:",
                _exp_prole_opts,
                placeholder="All page types...",
                key="exp_ms_prole",
            )
            _exp_min_prio = _ex7.slider(
                "Min Priority:",
                0, 100, 0, step=5,
                key="exp_sl_prio",
            )
            _exp_q_txt = _ex8.text_input(
                "Search Explorer:",
                placeholder="e.g., billing, philippines, -dental",
                key="exp_in_q",
            )

            exp_vdf = vdf.copy()
            if _exp_sel_surging:
                _s_mask = pd.Series(False, index=exp_vdf.index)
                _h_cnt = exp_vdf["is_today"].astype(int) + exp_vdf["is_week"].astype(int) + exp_vdf["is_month"].astype(int)
                if "Today" in _exp_sel_surging:
                    _s_mask |= exp_vdf["is_today"]
                if "Week" in _exp_sel_surging:
                    _s_mask |= exp_vdf["is_week"]
                if "Month" in _exp_sel_surging:
                    _s_mask |= exp_vdf["is_month"]
                if "Multi-Horizon (2+)" in _exp_sel_surging:
                    _s_mask |= (_h_cnt >= 2)
                if "All 3 (Today | Week | Month)" in _exp_sel_surging:
                    _s_mask |= (_h_cnt == 3)
                exp_vdf = exp_vdf[_s_mask]

            if _exp_sel_funnel:
                exp_vdf = exp_vdf[exp_vdf["funnel"].isin(_exp_sel_funnel)]

            if _exp_sel_rank:
                _r_mask = pd.Series(False, index=exp_vdf.index)
                _pos_s = exp_vdf["connext_org_pos"].astype(float)
                if "Top 3 (#1–3)" in _exp_sel_rank:
                    _r_mask |= ((_pos_s > 0) & (_pos_s <= 3.0))
                if "Page 1 (#4–10)" in _exp_sel_rank:
                    _r_mask |= ((_pos_s > 3.0) & (_pos_s <= 10.0))
                if "Striking Distance (#4–15)" in _exp_sel_rank:
                    _r_mask |= ((_pos_s >= 4.0) & (_pos_s <= 15.0))
                if "Page 2 (#11–20)" in _exp_sel_rank:
                    _r_mask |= ((_pos_s > 10.0) & (_pos_s <= 20.0))
                if "Page 3+ (#21+)" in _exp_sel_rank:
                    _r_mask |= (_pos_s > 20.0)
                if "Not Ranking" in _exp_sel_rank:
                    _r_mask |= (_pos_s <= 0)
                exp_vdf = exp_vdf[_r_mask]

            if _exp_sel_act:
                exp_vdf = exp_vdf[exp_vdf["team_action"].isin(_exp_sel_act)]

            if _exp_sel_vert:
                exp_vdf = exp_vdf[exp_vdf["sector"].isin(_exp_sel_vert)]

            if _exp_sel_prole:
                exp_vdf = exp_vdf[exp_vdf["primary_page_role"].isin(_exp_sel_prole)]

            if _exp_min_prio > 0:
                exp_vdf = exp_vdf[exp_vdf["priority_score"] >= int(_exp_min_prio)]

            if _exp_q_txt.strip():
                _ei, _ee = _parse_search_terms(_exp_q_txt)
                exp_vdf = exp_vdf[
                    exp_vdf.apply(
                        lambda r: _matches_search_terms(
                            f"{r['topic']} {r['top_rising_queries']} {r['sector']} {r['primary_page']} {r['recommended_money_page']}",
                            _ei, _ee,
                        ),
                        axis=1,
                    )
                ]

            exp_vdf = exp_vdf.reset_index(drop=True)
            _exp_has_filters = any([
                _exp_sel_surging, _exp_sel_funnel, _exp_sel_rank, _exp_sel_act,
                _exp_sel_vert, _exp_sel_prole, _exp_min_prio > 0, bool(_exp_q_txt.strip()),
            ])

            _ov_export_df = exp_vdf[[
                "priority_score", "topic", "horizons", "top_rising_queries", "sector",
                "funnel", "funnel_reason", "team_action", _imp_col, _clk_col, _ctr_col,
                "signed_growth", "google_rank_label", "primary_page", "primary_page_role",
                "recommended_money_page",
            ]].rename(columns={
                "priority_score": "Priority",
                "topic": "Topic",
                "horizons": "Surging In",
                "top_rising_queries": "Top Keywords in Cluster",
                "sector": "Vertical",
                "funnel": "Funnel Stage",
                "funnel_reason": "Why This Funnel",
                "team_action": "Next Step",
                _imp_col: f"{_win_tag} Impr.",
                _clk_col: f"{_win_tag} Clicks",
                _ctr_col: f"{_win_tag} CTR (%)",
                "signed_growth": g_lbl,
                "google_rank_label": "Google Rank",
                "primary_page": "Currently Ranking URL",
                "primary_page_role": "Ranking Page Type",
                "recommended_money_page": "Target Service Page",
            })
            _h_slug = re.sub(r"[^a-z0-9]+", "_", horizon.lower()).strip("_")

            with _exp_hdr_slot.container():
                _ov_tbl_h1, _ov_tbl_h2, _ov_tbl_h3 = st.columns([2.7, 0.85, 1.15])
                _cnt_str = f"Showing {len(exp_vdf)} of {len(vdf)}" if _exp_has_filters else f"{len(vdf)}"
                _ov_tbl_h1.markdown(f"#### :material/table_chart: All Surging Topics Explorer ({_cnt_str})")
                if _exp_has_filters:
                    _ov_tbl_h2.button(
                        "Reset Table",
                        icon=":material/filter_alt_off:",
                        on_click=_reset_explorer_filters,
                        key="btn_reset_exp_tbl",
                        width="stretch",
                    )
                _ov_tbl_h3.download_button(
                    "Download Explorer CSV",
                    _ov_export_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"connext_surging_topics_{_h_slug}_{_global_start_d.strftime('%Y%m%d')}_{_global_end_d.strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    disabled=_ov_export_df.empty,
                    key="dl_overview_explorer_csv",
                    width="stretch",
                )

            if exp_vdf.empty:
                st.info("No surging topics match your Explorer table filters above. Click **Reset Table** to clear table filters.")
            else:
                st.dataframe(
                    exp_vdf[["priority_score", "topic", "horizons", "top_rising_queries", "sector", "funnel", "funnel_reason", "team_action", "sparkline_7d", _imp_col, _clk_col, _ctr_col, "signed_growth", "google_rank_label", "primary_page", "primary_page_role", "recommended_money_page"]],
                    width="stretch", hide_index=True, key="tbl_overview",
                    column_config={
                        "priority_score": st.column_config.ProgressColumn("Priority", min_value=0, max_value=100, format="%d", help="0–100 score combining buyer readiness (BOFU/MOFU/TOFU), search volume, surge speed, and ranking opportunity."),
                        "topic": st.column_config.TextColumn("Topic", help="Grouped B2B search theme discovered from live Google Search Console."),
                        "horizons": st.column_config.TextColumn("Surging In", help="Which timeframe triggered the surge: Today (3-day spike), Week (7-day), or Month (30-day)."),
                        "top_rising_queries": st.column_config.TextColumn("Top Keywords in Cluster", width="medium", help="Exact phrases real Google searchers typed inside this topic."),
                        "sector": st.column_config.TextColumn("Vertical", help="Connext industry or service vertical mapped to this search theme."),
                        "funnel": st.column_config.TextColumn("Funnel Stage", help="BOFU = ready to buy/hire; MOFU = comparing options; TOFU = early awareness/definitions."),
                        "funnel_reason": st.column_config.TextColumn("Why This Funnel", help="Plain-English clue explaining why this topic was classified as BOFU, MOFU, or TOFU."),
                        "team_action": st.column_config.TextColumn("Next Step", help="Recommended owner action: Launch Paid Ads, Update Existing Page, Write New Page, or Defend Top 3 Rank."),
                        "sparkline_7d": st.column_config.LineChartColumn(f"{_eff_recent_d}d Trend", width="small", help="Daily impression curve across the recent window."),
                        _imp_col: st.column_config.NumberColumn(f"{_win_tag} Impr.", help="How many times a Connext page appeared on Google screens."),
                        _clk_col: st.column_config.NumberColumn(f"{_win_tag} Clicks", help="Actual visits to connextglobal.com from Google Search."),
                        _ctr_col: st.column_config.NumberColumn(f"{_win_tag} CTR", format="%.2f%%", help="Click-Through Rate = Clicks divided by Impressions. Under 2% on Page 1 means titles/descriptions can be improved."),
                        "signed_growth": st.column_config.TextColumn(g_lbl, help="Percentage acceleration compared to the preceding baseline period."),
                        "google_rank_label": st.column_config.TextColumn("Google Rank", help="Average unpaid Google position. Top 3 (#1–3) gets peak clicks; Page 1 is #1–10; Page 2 is #11–20."),
                        "primary_page": st.column_config.LinkColumn("Currently Ranking URL", help="The actual Connext page currently getting the most impressions for this topic."),
                        "primary_page_role": st.column_config.TextColumn("Ranking Page Type", help="Whether Google is ranking a commercial Service/Industry page or an editorial Blog post."),
                        "recommended_money_page": st.column_config.LinkColumn("Target Service Page", help="Best verified commercial Connext page to send Paid Ads or internal blog links to."),
                    },
                )

        with st.expander("1-Click Teams Executive Summary & Gemini Leadership Brief", icon=":material/summarize:", expanded=False):
            lines = [f"{i+1}. **{r['topic'].title()}** ({r['sector']}, {r['funnel']}) — {r[_imp_col]:,} {_win_tag} impr., {r[_clk_col]:,} clicks ({r['signed_growth']}), Rank {r['google_rank_label']} → **{r['team_action']}**" for i, r in vdf.head(5).iterrows()]
            decay_note = f"\n• Content Decay Alerts Requiring Refresh: **{len(f_decay)}** topics" if not f_decay.empty else ""
            st.code(f"Connext Search Trend Summary ({datetime.now(timezone.utc).strftime('%b %d, %Y')} • {horizon}){decay_note}\n\n" + "\n".join(lines), language="markdown")
            if gemini_secret_key:
                _eb_state_k = make_stable_key("gem_exec_brief", _gf_sig, horizon)
                if st.button("Polish into Executive Leadership Brief (Gemini AI)", icon=":material/auto_awesome:", type="primary", key="btn_gem_exec_brief"):
                    with st.spinner("Drafting executive leadership brief from live GSC metrics..."):
                        top_surge_json = vdf.head(6)[["topic", "sector", "funnel", _imp_col, _clk_col, "signed_growth", "google_rank_label", "team_action"]].to_dict(orient="records")
                        top_decay_json = f_decay.head(4)[["Topic", "Vertical", "Impr. Change", "Prior Rank", "Current Rank"]].to_dict(orient="records") if not f_decay.empty else []
                        top_new_ai = f_ai_weekly_preview[f_ai_weekly_preview["is_brand_new"] & (~f_ai_weekly_preview["is_synthetic_prompt"])].head(5)["query"].tolist() if not f_ai_weekly_preview.empty else []
                        exec_prompt = f"""You are Marketing Analytics Lead at Connext Global Solutions writing a crisp Microsoft Teams weekly update for leadership (keep under 220 words, scannable bullets, 100% grounded in the exact numbers below—do not invent any metric).
- Surging B2B Topics ({horizon}): {json.dumps(top_surge_json)}
- Content Decay Alerts ({len(f_decay)} total): {json.dumps(top_decay_json)}
- Brand-New Weekly AI Queries ({brand_new_ai_badge} total): {json.dumps(top_new_ai)}

Format as:
1) **Executive Headline** (1 sentence)
2) **Top 3 Growth Wins & Opportunities** (with exact numbers)
3) **Immediate Actions for SEO/Content & Paid Media This Week** (3 bullets)."""
                        eb_txt, eb_mod = query_gemini_deep_ai(exec_prompt, gemini_secret_key, mode="balanced")
                        st.session_state[_eb_state_k] = (eb_txt, eb_mod)
                if _eb_state_k in st.session_state:
                    eb_txt, eb_mod = st.session_state[_eb_state_k]
                    if eb_txt:
                        st.caption(f"Generated via `{eb_mod}` (cached 24h):")
                        st.code(eb_txt, language="markdown")
                    else:
                        st.error(eb_mod)

# ==============================================================================
# TAB 2: PAGES, CONTENT DECAY, SITE STRUCTURE & LIVE ON-PAGE AUDIT
# ==============================================================================
elif active_module == "pages":
    render_workspace_header(
        "ORGANIC RESEARCH / SITE AUDIT",
        "Pages, Content Decay & Live On-Page Audit",
        "Catch slipping organic rankings early, diagnose CTR quick-wins & multi-URL cannibalization, and grade live Webflow HTML.",
        "Shows (1) topics losing real GSC impressions or rank (Content Decay), (2) which Connext URLs rank with accurate Page Types, and (3) a live On-Page SEO & AI-Readiness Grader.",
        "Actionable decay alerts, exact URLs ranking on Google, a sitemap breakdown, and a 0–100 HTML audit checklist with optional Gemini Webflow rewrites.",
        "Fix Decay pages on Page 1 first, audit slipping URLs with the Live On-Page Grader, and ship Title/H1/FAQ schema fixes to Webflow.",
    )
    render_plain_english_guide(
        "Health monitor for your website: pages losing Google visibility (<strong>Content Decay</strong>), pages people see but don't click (<strong>CTR Quick-Wins</strong>), and a live HTML page grader.",
        "<strong>▼</strong> means rank dropped (e.g., #5 → #9); <strong>Live Webflow Page</strong> needs content updates; <strong>Archived URL</strong> simply needs a 301 redirect check.",
        "Filter Decay Alerts to <strong>Live Webflow Pages Only</strong>, then test any slipping URL in the <strong>URL Inspector &amp; HTML Audit</strong> tab to get an instant Webflow fix list.",
        role_tag="Web Team, Content Editors & SEO",
    )
    _ctr_qw_cnt = int(((f_trends["is_striking_distance"]) & (f_trends["real_ctr_7d_%"] < 2.0)).sum()) if not f_trends.empty else 0
    _cann_cnt = int(f_trends["is_cannibalized"].sum()) if not f_trends.empty else 0
    render_kpi_strip([
        {"label": "Content Decay Alerts", "value": f"{len(f_decay):,}", "pill": "ACTION" if len(f_decay) > 0 else "OK", "tone": "red" if len(f_decay) > 0 else "ok", "sub": "Lost >=22% impr. or >=2.5 rank spots"},
        {"label": "CTR Quick-Wins (#4–15)", "value": f"{_ctr_qw_cnt:,}", "pill": "< 2% CTR", "tone": "warn", "sub": "High-visibility pages ready for Title/H1 test"},
        {"label": "Multi-URL Splits", "value": f"{_cann_cnt:,}", "pill": "CANNIBAL", "tone": "warn" if _cann_cnt > 0 else "ok", "sub": "2+ URLs each holding >=15% topic share"},
        {"label": "Live Sitemap Index", "value": f"{len(live_df):,}", "pill": "INDEXED", "tone": "blue", "sub": f"{int(live_df['is_money_page'].sum())} commercial • {int(live_df['is_content_page'].sum())} editorial"},
    ])

    pg_findings, pg_ctx = build_pages_insights(f_trends, f_decay, live_df)
    render_ai_insights_panel("pages", "Site Audit & Content Decay Findings", pg_findings, pg_ctx, gemini_secret_key, auto_run_gemini_insights)

    p_tab1, p_tab2, p_tab3 = st.tabs([
        f":material/warning: Decay & Risk Alerts ({len(f_decay)})",
        ":material/manage_search: URL Inspector & HTML Audit",
        f":material/account_tree: Sitemap Architecture ({len(live_df):,})",
    ])

    with p_tab1:
        with st.container(border=True):
            _dc_h1, _dc_h2 = st.columns([2.4, 1.4])
            _dc_h1.markdown(f"#### :material/trending_down: Content Decay Early Warning ({len(f_decay)} Slipping Topics)")
            if not f_decay.empty:
                _live_d_cnt = int((f_decay["Page Type"] != "Archived / Historical URL").sum())
                _arch_d_cnt = int((f_decay["Page Type"] == "Archived / Historical URL").sum())
                _dec_scope_lbls = {
                    "all": f"All Decay Alerts ({len(f_decay)})",
                    "live": f"Live Webflow Pages Only ({_live_d_cnt})",
                    "archived": f"Archived / Migrated URLs ({_arch_d_cnt})",
                }
                if st.session_state.get("sel_decay_scope") not in _dec_scope_lbls:
                    st.session_state["sel_decay_scope"] = "all"
                _dec_scope = _dc_h2.selectbox(
                    "Filter Decay Scope:",
                    ["all", "live", "archived"],
                    format_func=lambda k: _dec_scope_lbls.get(k, k),
                    key="sel_decay_scope",
                    label_visibility="collapsed",
                )
                _view_decay = f_decay[f_decay["Page Type"] != "Archived / Historical URL"] if _dec_scope == "live" else (f_decay[f_decay["Page Type"] == "Archived / Historical URL"] if _dec_scope == "archived" else f_decay)
                st.dataframe(
                    _view_decay,
                    width="stretch",
                    hide_index=True,
                    key="tbl_decay",
                    column_config={
                        "Page Type": st.column_config.TextColumn("Page Type", help="Live Webflow pages need content updates; 'Archived / Historical URL' means an old pre-migration URL that just needs a 301 redirect check."),
                        "Impr. Change": st.column_config.TextColumn("Impr. Change", help="Percentage drop in Google views compared to the prior baseline."),
                        "Rank Change": st.column_config.TextColumn("Rank Change", help="▼ shows how many Google positions were lost; ▲ shows positions gained."),
                        "Affected Page": st.column_config.LinkColumn("Affected Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)", help="Exact Connext page experiencing the drop."),
                        "Recommended Refresh": st.column_config.TextColumn("Recommended Refresh", help="Plain-English fix recommended for Webflow or content editors."),
                    },
                )
                st.download_button("Export Decay Alerts CSV", _view_decay.to_csv(index=False).encode("utf-8"), file_name="connext_content_decay_alerts.csv", mime="text/csv", disabled=_view_decay.empty, key="dl_decay_csv", icon=":material/download:")
            else:
                st.success("No major content decay alerts detected under current filters over the last 7 days.")

        if not f_trends.empty:
            ctr_gap_df = f_trends[(f_trends["is_striking_distance"]) & (f_trends["real_ctr_7d_%"] < 2.0)].sort_values("impressions_7d", ascending=False)
            cann_df = f_trends[f_trends["is_cannibalized"]]
            d_c1, d_c2 = st.columns(2)
            with d_c1:
                with st.container(border=True):
                    st.markdown(f"#### :material/bolt: Striking-Distance CTR Quick-Wins ({len(ctr_gap_df)})")
                    st.caption("Ranking #4–#15 with < 2.0% CTR — prime candidates for Title/Meta & FAQ schema tests.")
                    if ctr_gap_df.empty:
                        st.info("No Page 1–2 CTR quick-wins under active filters.")
                    else:
                        st.dataframe(
                            ctr_gap_df[["topic", "sector", "google_rank_label", "impressions_7d", "clicks_7d", "real_ctr_7d_%", "primary_page"]],
                            width="stretch", hide_index=True, key="tbl_ctr_gap",
                            column_config={"impressions_7d": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"), "clicks_7d": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Clicks", format="%d"), "real_ctr_7d_%": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d CTR", format="%.2f%%"), "primary_page": st.column_config.LinkColumn("Ranking URL", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)")},
                        )
            with d_c2:
                with st.container(border=True):
                    st.markdown(f"#### :material/call_split: Multi-URL Split / Cannibalization ({len(cann_df)})")
                    st.caption("Topics where 2+ Connext URLs each hold >= 15% of 7-day impressions.")
                    if cann_df.empty:
                        st.success("Zero significant multi-URL splits detected under active filters.")
                    else:
                        st.dataframe(
                            cann_df[["topic", "ranking_pages_count", "google_rank_label", "impressions_7d", "primary_page", "recommended_money_page"]],
                            width="stretch", hide_index=True, key="tbl_cann",
                            column_config={"primary_page": st.column_config.LinkColumn("Top Ranking URL", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"), "recommended_money_page": st.column_config.LinkColumn("Target Service Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)")},
                        )

    with p_tab2:
        if f_trends.empty:
            with st.container(border=True):
                st.markdown("#### :material/health_and_safety: Live On-Page SEO & AI-Readiness Grader ($0 On-Demand)")
                default_decay_u = f_decay["Affected Page"].iloc[0] if (not f_decay.empty and f_decay["Affected Page"].iloc[0]) else "https://connextglobal.com/our-service-model"
                default_decay_kw = (f_decay["Topic"].iloc[0],) if not f_decay.empty else ("bpo outsourcing",)
                audit_col1, audit_col2 = st.columns([2.4, 1])
                audit_url = audit_col1.text_input("URL to Audit (connextglobal.com):", value=default_decay_u, key="in_audit_empty").strip()
                if "onpage_audits" not in st.session_state:
                    st.session_state["onpage_audits"] = {}
                if audit_col2.button("Run Live On-Page Audit", icon=":material/troubleshoot:", type="primary", key="btn_run_audit_empty", width="stretch"):
                    with st.spinner(f"Auditing {audit_url} (~5 seconds)..."):
                        st.session_state["onpage_audits"][audit_url] = run_live_onpage_seo_audit(audit_url, default_decay_kw)
                if audit_url in st.session_state["onpage_audits"]:
                    ares = st.session_state["onpage_audits"][audit_url]
                    if "error" in ares:
                        st.warning(ares["error"])
                    else:
                        _sc_val = int(ares["score"])
                        _sc_col = "#059669" if _sc_val >= 80 else ("#D97706" if _sc_val >= 55 else "#DC2626")
                        st.markdown(
                            f'<div class="cnxt-callout" style="border-left-color:{_sc_col};">'
                            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                            f'<span><strong>On-Page SEO &amp; AI-Readiness Score</strong> • <code>{html.escape(str(ares.get("url", audit_url)))}</code></span>'
                            f'<span style="font-family:var(--font-mono);font-size:1.25rem;font-weight:700;color:{_sc_col};">{_sc_val} / 100</span></div>'
                            f'<div class="cnxt-score-bar-bg"><div style="width:{_sc_val}%;height:100%;background:{_sc_col};"></div></div></div>',
                            unsafe_allow_html=True,
                        )
                        st.dataframe(ares["checks"], width="stretch", hide_index=True, key="tbl_audit_empty")
        else:
            sel_c = st.selectbox("Select Topic Cluster to Inspect Ranking URLs, Exact Queries & Audit Live HTML:", f_trends["topic"].tolist(), key="sel_pages_topic")
            tm = f_trends[f_trends["topic"] == sel_c].iloc[0]

            p1, p2 = st.columns([1.25, 1])
            with p1:
                with st.container(border=True):
                    st.markdown("#### :material/language: Ranking URLs on Google (Real GSC)")
                    tp = f_pages[f_pages["topic"] == sel_c].sort_values("page_imp_7d", ascending=False).copy()
                    tp["rank_lbl"] = tp["page_org_pos"].apply(human_rank_label)
                    st.dataframe(tp[["norm_page", "page_role", "page_imp_7d", "page_clicks_7d", "page_ctr_%", "rank_lbl"]], width="stretch", hide_index=True, key="tbl_tp", column_config={"norm_page": st.column_config.LinkColumn("Ranking Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"), "page_role": "Page Type", "page_imp_7d": f"{min(7, _global_span_days)}d Impr.", "page_clicks_7d": "Clicks", "page_ctr_%": st.column_config.NumberColumn("CTR", format="%.2f%%"), "rank_lbl": "Rank"})
            with p2:
                with st.container(border=True):
                    st.markdown("#### :material/verified: Verified Matches in `sitemap.xml`")
                    recs, seen = [], set()
                    cover_sources = []
                    if tm["already_exists_in_sitemap"]:
                        cover_sources.append({"full_url": tm["closest_existing_url"], "role": tm["closest_existing_role"]})
                    cover_sources.extend(tm["existing_sitemap_matches"])
                    for lbl, src_list in [("Verified Service Page", [{"full_url": tm["recommended_money_page"], "role": tm["best_money_role"]}]), ("Covers Topic", cover_sources), ("Related Blog / Guide", tm["matching_content_pages"])]:
                        for item in src_list:
                            if item["full_url"] not in seen:
                                recs.append({"URL": item["full_url"], "Page Type": item["role"], "Role": lbl})
                                seen.add(item["full_url"])
                    st.dataframe(pd.DataFrame(recs), width="stretch", hide_index=True, key="tbl_sm_m", column_config={"URL": st.column_config.LinkColumn("Live Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)")})

            with st.container(border=True):
                st.markdown("#### :material/health_and_safety: Live On-Page SEO & AI-Readiness Grader ($0 On-Demand)")
                _live_dec_df = f_decay[f_decay["Page Type"] != "Archived / Historical URL"] if not f_decay.empty else pd.DataFrame()
                _live_dec_urls = [u for u in (_live_dec_df["Affected Page"].dropna().unique().tolist() if not _live_dec_df.empty else []) if str(u).startswith("https://")]
                _default_au = tm["primary_page"] or tm["recommended_money_page"]
                _aud_topic = sel_c
                _aud_sector = tm["sector"]
                _aud_funnel = tm["funnel"]
                _aud_kws = list(tm["queries_list"][:8])
                if _live_dec_urls:
                    _pick_au = st.selectbox(
                        "Quick-Pick URL to Audit (Selected Topic or Slipping Decay Page):",
                        [f"Selected Topic: {url_to_path(_default_au)}"] + [f"Decay Alert: {url_to_path(u)}" for u in _live_dec_urls[:12]],
                        key=f"qp_au_{make_stable_key('qp', sel_c)}",
                    )
                    if _pick_au.startswith("Decay Alert: "):
                        _sel_path = _pick_au.replace("Decay Alert: ", "", 1)
                        _default_au = next((u for u in _live_dec_urls if url_to_path(u) == _sel_path), _default_au)
                        _dm = _live_dec_df[_live_dec_df["Affected Page"] == _default_au]
                        if not _dm.empty:
                            _aud_topic = str(_dm.iloc[0]["Topic"])
                            _aud_sector = str(_dm.iloc[0]["Vertical"])
                            _aud_funnel = classify_single_query_funnel(_aud_topic)[0]
                            _dec_qs = clustered_df[clustered_df["topic"] == _aud_topic].groupby("query")["impressions"].sum().sort_values(ascending=False).head(8).index.tolist() if not clustered_df.empty else []
                            _aud_kws = _dec_qs or [_aud_topic]
                audit_col1, audit_col2 = st.columns([2.4, 1])
                safe_key = make_stable_key("audit", _aud_topic, _default_au)
                audit_url = audit_col1.text_input("URL to Audit (connextglobal.com):", value=_default_au, key=f"in_{safe_key}").strip()
                res_key = make_stable_key("audit_res", _aud_topic, audit_url)
                if "onpage_audits" not in st.session_state:
                    st.session_state["onpage_audits"] = {}
                _audit_cache_k = f"{audit_url}|{_aud_kws[0] if _aud_kws else ''}"
                if audit_col2.button("Run Live On-Page Audit", icon=":material/troubleshoot:", type="primary", key="btn_run_audit", width="stretch"):
                    with st.spinner(f"Auditing {audit_url} for '{_aud_topic}' (~5 seconds)..."):
                        st.session_state["onpage_audits"][_audit_cache_k] = run_live_onpage_seo_audit(audit_url, tuple(_aud_kws[:3]))
                if _audit_cache_k in st.session_state["onpage_audits"]:
                    ares = st.session_state["onpage_audits"][_audit_cache_k]
                    if "error" in ares:
                        st.warning(ares["error"])
                    else:
                        _sc_val = int(ares["score"])
                        _sc_col = "#059669" if _sc_val >= 80 else ("#D97706" if _sc_val >= 55 else "#DC2626")
                        st.markdown(
                            f'<div class="cnxt-callout" style="border-left-color:{_sc_col};">'
                            f'<div style="display:flex;justify-content:space-between;align-items:center;">'
                            f'<span><strong>On-Page SEO &amp; AI-Readiness Score</strong> • <code>{html.escape(str(ares.get("url", audit_url)))}</code> (Target: <em>{html.escape(_aud_topic)}</em>)</span>'
                            f'<span style="font-family:var(--font-mono);font-size:1.25rem;font-weight:700;color:{_sc_col};">{_sc_val} / 100</span></div>'
                            f'<div class="cnxt-score-bar-bg"><div style="width:{_sc_val}%;height:100%;background:{_sc_col};"></div></div></div>',
                            unsafe_allow_html=True,
                        )
                        st.dataframe(ares["checks"], width="stretch", hide_index=True, key=f"tbl_{res_key}")
                        if gemini_secret_key:
                            if st.button("Generate Gemini Webflow SEO & AEO Page Rewrite", icon=":material/auto_awesome:", type="primary", key=f"btn_gem_fix_{res_key}"):
                                with st.spinner(f"Drafting Webflow Title, Meta, H1/H2 & AEO fixes for {audit_url}..."):
                                    failed_checks = ares["checks"][ares["checks"]["Status"] != "Pass"].to_dict(orient="records")
                                    fix_prompt = f"""You are a Senior Technical SEO & AEO Specialist for Connext Global Solutions (Webflow CMS).
Rewrite the on-page elements for this live page based ONLY on the real HTML audit and live GSC queries below:
- Live URL: {ares.get('url', audit_url)}
- Topic & Vertical: {_aud_topic} ({_aud_sector} • {_aud_funnel})
- Target Real GSC Queries: {json.dumps(_aud_kws[:8])}
- Current Title ({len(ares.get('title', ''))} chars): {ares.get('title', '')}
- Current Meta Desc ({len(ares.get('meta_desc', ''))} chars): {ares.get('meta_desc', '')}
- Current H1s: {json.dumps(ares.get('h1s', []))}
- Current H2s: {json.dumps(ares.get('h2s', []))}
- Word Count: {ares.get('word_count', 0)} | FAQ Schema Active: {ares.get('has_faq_schema', False)}
- Audit Issues to Fix: {json.dumps(failed_checks)}

Provide copy-paste Webflow fixes:
1. **Optimized Title Tag** (strictly 50–60 chars, show char count)
2. **Optimized Meta Description** (strictly 140–155 chars, show char count)
3. **Recommended H1 & 4 Question-Based H2 Subheadings**
4. **45-Word Direct Answer Block** (designed to win Google AI Overviews)
5. **Top 2 Quick Technical/Content Fixes** based on the audit score ({ares['score']}/100)."""
                                    pf_txt, pf_mod = query_gemini_deep_ai(fix_prompt, gemini_secret_key, mode="balanced")
                                    st.session_state[f"gem_page_fix_{res_key}"] = (pf_txt, pf_mod)
                            if f"gem_page_fix_{res_key}" in st.session_state:
                                pf_txt, pf_mod = st.session_state[f"gem_page_fix_{res_key}"]
                                if pf_txt:
                                    st.success(f"Webflow SEO & AEO Fix Plan generated ({pf_mod})")
                                    st.markdown(pf_txt)
                                else:
                                    st.error(pf_mod)

            with st.container(border=True):
                st.markdown("#### :material/manage_search: Exact Search Queries & AI Prompts in Cluster (Real GSC)")
                tqs = f_queries[f_queries["topic"] == sel_c].sort_values("imp_7d", ascending=False).copy()
                if tqs.empty:
                    st.info("No 7-day query rows recorded for this topic.")
                else:
                    tqs["growth"] = tqs["query_growth_pct"].apply(fmt_signed_pct)
                    tqs["rank"] = tqs["connext_org_pos"].apply(human_rank_label)
                    st.dataframe(tqs[["query", "query_funnel", "is_ai_prompt", "imp_7d", "clicks_7d", "imp_30d", "clicks_30d", "real_ctr_30d_%", "growth", "rank", "top_page"]], width="stretch", hide_index=True, key="tbl_tqs", column_config={"query_funnel": "Funnel", "is_ai_prompt": st.column_config.CheckboxColumn("AI Prompt"), "imp_7d": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"), "clicks_7d": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Clicks", format="%d"), "imp_30d": st.column_config.NumberColumn(f"{min(30, _global_span_days)}d Impr.", format="%d"), "clicks_30d": st.column_config.NumberColumn(f"{min(30, _global_span_days)}d Clicks", format="%d"), "real_ctr_30d_%": st.column_config.NumberColumn(f"{min(30, _global_span_days)}d CTR", format="%.2f%%"), "top_page": st.column_config.LinkColumn("Top Ranking Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)")})

    with p_tab3:
        with st.container(border=True):
            _sma1, _sma2 = st.columns([3.8, 1.2])
            _sma1.markdown(f"#### :material/account_tree: Connext Live Sitemap Architecture ({len(live_df):,} URLs)")
            if _sma2.button("Re-Fetch Latest Sitemap", icon=":material/refresh:", key="btn_refetch_sm_arch", width="stretch"):
                st.session_state["_force_sitemap_refresh"] = True
                st.rerun()
            st.caption(f"Source: **{sitemap_source_label}** • Automatically re-fetched on every login. Root-level blog posts without a `/blog/` folder are separated as `Blog / Guide (Root URL)`.")
            role_counts = live_df["role"].value_counts().reset_index()
            role_counts.columns = ["Classified Page Role", "Live URL Count"]
            role_counts["Share (%)"] = ((role_counts["Live URL Count"] / max(len(live_df), 1)) * 100).round(1)
            rc_c1, rc_c2 = st.columns([1.25, 1])
            with rc_c1:
                fig_roles = px.bar(role_counts.sort_values("Live URL Count", ascending=True), x="Live URL Count", y="Classified Page Role", orientation="h", text="Live URL Count", color_discrete_sequence=[CNXT_COLORS["blue"]], labels={"Live URL Count": "URLs", "Classified Page Role": ""})
                fig_roles.update_traces(texttemplate="%{text:,}", textposition="outside", cliponaxis=False)
                _max_rc = float(role_counts["Live URL Count"].max()) if not role_counts.empty else 100.0
                fig_roles.update_layout(margin=dict(l=5, r=65, t=8, b=20), xaxis=dict(range=[0, max(_max_rc, 1.0) * 1.22]))
                st.plotly_chart(style_plotly_light(fig_roles, height=360), width="stretch")
            with rc_c2:
                st.dataframe(
                    role_counts,
                    width="stretch",
                    hide_index=True,
                    key="tbl_site_roles",
                    column_config={
                        "Live URL Count": st.column_config.NumberColumn("URLs", format="%d"),
                        "Share (%)": st.column_config.NumberColumn("Site Share", format="%.1f%%"),
                    },
                )

# ==============================================================================
# TAB 3: GOOGLE & BING ADS BUILDER (100% REAL GSC + NON-LOOPING KEYWORD PLANNER)
# ==============================================================================
elif active_module == "paid_ads":
    render_workspace_header(
        "GROWTH & PAID / PPC BUILDER",
        "Paid Search & PPC Campaign Builder",
        "Convert real B2B search demand into Exact/Phrase keyword lists, audit full Google Ads Search Terms against Shared Negative Lists, generate automated Google Ads upload scripts, and build validated RSAs.",
        "Turns Connext's real GSC search demand into ready-to-launch Google & Bing Ads keyword lists routed to verified commercial Service Pages, plus a full Search Terms & Shared Negative Keyword List Auditor.",
        "Real GSC Impressions, Clicks, CTR, Rank, harvested non-B2B negatives, full Google Ads Search Terms auditing (Drift Types 1/2/3), match-type deduplication against existing Shared Lists, and an automated Google Ads Script.",
        "Keep BOFU-only checked to protect ad spend, upload your Google Ads Search Terms & existing Shared Negative Lists in Tab 4 to isolate net-new exclusions, and export directly to Google Ads Editor or the automated Google Ads Script.",
    )
    render_plain_english_guide(
        "Turns proven buyer searches into ready-to-launch Google &amp; Bing Ads campaigns—and audits full Google Ads Search Term exports against your Shared Negative Lists to stop wasted spend.",
        "<strong>P0 / P1</strong> = ready-to-buy searches where Connext ranks below #5 organically (highest ad ROI); <strong>[Exact] / &ldquo;Phrase&rdquo;</strong> = strict B2B targeting; <strong>Shared Negative Lists</strong> = Job Applicant Exclusion, COMPETITORS, Generic &amp; General Terms.",
        "Use Tabs 1–3 to launch new B2B Ad Groups &amp; RSAs, and open <strong>Tab 4 (Search Terms &amp; Shared Negative Lists Auditor)</strong> to upload full Google Ads search terms + existing negative lists and get your automated upload script.",
        role_tag="Paid Media, Growth & Marketing Managers",
    )

    with st.expander("Optional: Upload Free Google Keyword Planner CSV for Real Monthly Volume & Top-of-Page Bid Ranges ($)", icon=":material/upload_file:", expanded=bool(kp_lookup_dict)):
        st.caption("Download the clean .txt keyword list below → paste into Google Ads → Keyword Planner → 'Get search volume and forecasts' → export CSV and upload here.")
        _kp_c1, _kp_c2 = st.columns([3.4, 1.0])
        kp_up = _kp_c1.file_uploader("Upload Google Keyword Planner CSV / XLSX", type=["csv", "xlsx", "xls"], key="inline_kp_upload")
        if kp_up is not None:
            kp_sig = (kp_up.name, kp_up.size)
            if kp_sig != st.session_state.get("kp_file_sig"):
                try:
                    parsed_kp = parse_keyword_planner_csv(kp_up)
                    st.session_state["kp_lookup_dict"] = parsed_kp
                    st.session_state["kp_file_sig"] = kp_sig
                    st.session_state["kp_file_name"] = kp_up.name
                    st.rerun()
                except Exception as err:
                    st.error(str(err))
        if kp_lookup_dict:
            _kp_fname = st.session_state.get("kp_file_name", "Keyword Planner CSV")
            st.success(f"Loaded **{len(kp_lookup_dict):,}** real Keyword Planner rows from `{_kp_fname}` (persists across tabs).")
            if _kp_c2.button("Clear KP CSV", icon=":material/delete:", key="btn_clear_kp_csv", width="stretch"):
                for _kpk in ("kp_lookup_dict", "kp_file_sig", "kp_file_name"):
                    st.session_state.pop(_kpk, None)
                st.rerun()

    only_bofu_ads = st.checkbox("Show BOFU Ready-to-Buy Topics & Exclude TOFU Definition Queries (Recommended for Paid Search)", value=True, key="chk_only_bofu_ads")
    view_ads_topics = (
        ads_topics_df[ads_topics_df["Funnel"] == "BOFU — Ready to Buy"].copy()
        if (only_bofu_ads and not ads_topics_df.empty)
        else ads_topics_df.copy()
    )
    base_ads_kws_all = (
        rec_kws_df[rec_kws_df["Funnel"] != "TOFU — Awareness"].copy()
        if (only_bofu_ads and not rec_kws_df.empty)
        else rec_kws_df.copy()
    )

    _bofu_cnt = int((f_trends["funnel"] == "BOFU — Ready to Buy").sum()) if not f_trends.empty else 0
    _ads_m_days = min(30, _global_span_days)
    _kpi_trends_scope = f_trends[f_trends["funnel"] == "BOFU — Ready to Buy"] if (only_bofu_ads and not f_trends.empty) else f_trends
    _imp_30d = int(_kpi_trends_scope["impressions_30d"].sum()) if not _kpi_trends_scope.empty else 0
    _clk_30d = int(_kpi_trends_scope["clicks_30d"].sum()) if not _kpi_trends_scope.empty else 0
    _ctr_30d = round((_clk_30d / max(_imp_30d, 1)) * 100, 2) if _imp_30d > 0 else 0.0
    _wasted_impr_kpi = int(harvested_neg_df.iloc[:, 1].sum()) if not harvested_neg_df.empty else 0
    render_kpi_strip([
        {"label": "BOFU Buyer Topics", "value": f"{_bofu_cnt:,}", "pill": "HIGH INTENT", "tone": "warn", "sub": f"{len(base_ads_kws_all):,} eligible paid keywords"},
        {"label": f"{_ads_m_days}d {'BOFU ' if only_bofu_ads else ''}Organic Demand", "value": f"{_imp_30d:,}", "pill": f"{_clk_30d:,} CLICKS", "tone": "blue", "sub": f"Blended {_ads_m_days}d organic CTR: {_ctr_30d:.2f}%"},
        {"label": "Harvested Negatives", "value": f"{len(harvested_neg_df):,}", "pill": "WASTE SHIELD", "tone": "red" if len(harvested_neg_df) > 0 else "ok", "sub": f"{_wasted_impr_kpi:,} wasted GSC impr. blocked"},
        {"label": "Keyword Planner CSV", "value": f"{len(kp_lookup_dict):,}" if kp_lookup_dict else "Standby", "pill": "LOADED" if kp_lookup_dict else "OPTIONAL", "tone": "ok" if kp_lookup_dict else "blue", "sub": "Real CPC bid ranges & monthly volume"},
    ])

    # Pre-compute Day-of-Week rhythm consistently (memoized & deduplicated over unique query/page pairs for speed)
    dow_scope_lbl = active_vertical_name or "All Connext Verticals"
    _dow_sig = (_trend_pipe_sig, active_vertical_name)
    if _pc.get("pa_dow_sig") == _dow_sig and "pa_dow_agg" in _pc:
        dow_agg = _pc["pa_dow_agg"]
    else:
        if active_vertical_name and not clustered_df.empty:
            _uniq_qp = clustered_df[["query", "norm_page"]].drop_duplicates().copy()
            _uniq_qp["_sec"] = _uniq_qp.apply(lambda r: classify_sector(f"{r['query']} {r['norm_page']}"), axis=1)
            _match_qp = _uniq_qp[_uniq_qp["_sec"] == active_vertical_name][["query", "norm_page"]]
            dow_base = clustered_df.merge(_match_qp, on=["query", "norm_page"], how="inner")
        else:
            dow_base = clustered_df
        dow_series = dow_base.groupby("date")["impressions"].sum().reindex(all_cal_dates, fill_value=0).reset_index()
        dow_series.columns = ["date", "impressions"]
        dow_series["Day"] = dow_series["date"].dt.day_name()
        dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow_agg = dow_series.groupby("Day", as_index=False)["impressions"].mean().round(0)
        dow_agg["Day"] = pd.Categorical(dow_agg["Day"], categories=dow_order, ordered=True)
        dow_agg = dow_agg.sort_values("Day")
        _pc["pa_dow_sig"] = _dow_sig
        _pc["pa_dow_agg"] = dow_agg

    pa_findings, pa_ctx = build_paid_ads_insights(view_ads_topics, base_ads_kws_all, harvested_neg_df, dow_agg, kp_lookup_dict)
    render_ai_insights_panel("paid_ads", "Paid Search & PPC Efficiency Findings", pa_findings, pa_ctx, gemini_secret_key, auto_run_gemini_insights)

    ad_t1, ad_t2, ad_t3, ad_t4 = st.tabs([
        f":material/campaign: Priority Ad Topics & Pacing ({len(view_ads_topics)})",
        f":material/key: Keywords & Negatives ({len(base_ads_kws_all)})",
        ":material/auto_awesome: Ad Group & Gemini RSA Studio",
        ":material/fact_check: Search Terms & Shared Negative Lists Auditor",
    ])

    with ad_t1:
        with st.container(border=True):
            st.markdown(f"#### :material/rocket_launch: Priority Ad Topics ({len(view_ads_topics)})")
            if view_ads_topics.empty:
                st.info("No BOFU topics in this narrow filter. Uncheck 'Show BOFU Ready-to-Buy Topics' above to view MOFU topics.")
            else:
                _ads_t_view = view_ads_topics.drop(columns=["Funnel"], errors="ignore") if only_bofu_ads else view_ads_topics
                st.dataframe(
                    _ads_t_view, width="stretch", hide_index=True, key="tbl_ads_t",
                    column_config={
                        "7d Impr. (GSC)": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"),
                        "30d Impr. (GSC)": st.column_config.NumberColumn(f"{_ads_m_days}d Impr.", format="%d"),
                        "30d Clicks (GSC)": st.column_config.NumberColumn(f"{_ads_m_days}d Clicks", format="%d"),
                        "30d CTR (%)": st.column_config.NumberColumn(f"{_ads_m_days}d CTR", format="%.2f%%"),
                        "Target Service Page": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
        with st.container(border=True):
            st.markdown(f"#### :material/schedule: Day-of-Week Search Rhythm ({dow_scope_lbl})")
            st.caption(f"Daily averages computed across **{_gsc_win_lbl}** (controlled by the Global Date Picker at the top).")
            dow_plot = dow_agg.copy()
            dow_plot["Period"] = dow_plot["Day"].apply(lambda d: "Weekend" if str(d) in ("Saturday", "Sunday") else "Weekday")
            fig_dow = px.bar(
                dow_plot, x="Day", y="impressions", text="impressions", color="Period",
                color_discrete_map={"Weekday": CNXT_COLORS["blue"], "Weekend": "#94A3B8"},
                labels={"impressions": "Avg Daily B2B Impr.", "Day": "", "Period": ""},
            )
            fig_dow.update_traces(texttemplate="%{text:,.0f}", textposition="outside", cliponaxis=False)
            _max_dow = float(dow_plot["impressions"].max()) if not dow_plot.empty else 0.0
            fig_dow.update_layout(margin=dict(l=10, r=10, t=22, b=36), yaxis=dict(range=[0, max(_max_dow, 1.0) * 1.18]))
            st.plotly_chart(style_plotly_light(fig_dow, height=295, legend_bottom=True), width="stretch")

    with ad_t2:
        with st.container(border=True):
            st.markdown("#### :material/key: Suggested Paid Keywords")
            if rec_kws_df.empty:
                st.info("No individual keyword rows available for the current topic filters.")
            else:
                base_ads_kws = base_ads_kws_all
                kf1, kf2, kf3 = st.columns([1.8, 1.0, 0.8])
                all_rec_topics = sorted(base_ads_kws["Topic"].unique().tolist())
                ms_kw_key = make_stable_key("ms_kw_v3", _date_slice_sig, sel_vert, sel_act, sel_funnel, search_box, only_bofu_ads)
                kw_topics = kf1.multiselect(
                    "Filter by Topic (leave empty for all):",
                    all_rec_topics,
                    default=[],
                    placeholder="All eligible topics (click to narrow)...",
                    key=ms_kw_key,
                )
                kw_inline_search = kf2.text_input("Search Keywords:", placeholder="e.g., cost, -free", key="in_ads_kw_search")
                min_k_imp = kf3.number_input(f"Min {min(7, _global_span_days)}d Impr.:", 1, 10000, 5, 5, key="num_min_kw")
                _eff_topics = kw_topics if kw_topics else all_rec_topics
                scoped_kws = base_ads_kws[(base_ads_kws["Topic"].isin(_eff_topics)) & (base_ads_kws["7d Impr. (GSC)"] >= min_k_imp)]
                if kw_inline_search.strip():
                    k_inc, k_exc = _parse_search_terms(kw_inline_search)
                    scoped_kws = scoped_kws[scoped_kws["Keyword"].apply(lambda k: _matches_search_terms(k, k_inc, k_exc))]
                st.caption(f"Showing **{len(scoped_kws):,}** of **{len(base_ads_kws):,}** eligible keywords.")

                if scoped_kws.empty:
                    max_avail_imp = int(base_ads_kws[base_ads_kws["Topic"].isin(_eff_topics)]["7d Impr. (GSC)"].max()) if (not base_ads_kws.empty and _eff_topics and not base_ads_kws[base_ads_kws["Topic"].isin(_eff_topics)].empty) else 0
                    st.info(f"No keywords match those filters (highest 7d impressions in selected topics: **{max_avail_imp:,}**). Lower 'Min 7d Impr.' or broaden topic selection.")
                else:
                    st.dataframe(
                        scoped_kws, width="stretch", hide_index=True, key="tbl_ads_k",
                        column_config={
                            "Funnel": st.column_config.TextColumn("Funnel", help="BOFU = high buyer intent (best for Paid Ads); MOFU = evaluating options."),
                            "7d Impr. (GSC)": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d", help="Recent Google Search appearances inside your active period."),
                            "30d Impr. (GSC)": st.column_config.NumberColumn(f"{_ads_m_days}d Impr.", format="%d", help="Broader Google Search appearances in your active window."),
                            "30d Clicks (GSC)": st.column_config.NumberColumn(f"{_ads_m_days}d Clicks", format="%d"),
                            "30d CTR (%)": st.column_config.NumberColumn(f"{_ads_m_days}d CTR", format="%.2f%%"),
                            "Match Type": st.column_config.TextColumn("Match Type", help="[Exact] matches only that exact search; \"Phrase\" allows close words before/after. Keeps B2B spend tight."),
                            "Target Service Page": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)", help="Verified commercial landing page to send ad clicks to (never a blog)."),
                        },
                    )
                    d1, d2 = st.columns(2)
                    d1.download_button("Download Paid Keywords CSV", scoped_kws.to_csv(index=False).encode("utf-8"), file_name="connext_paid_keywords.csv", mime="text/csv", key="dl_pk", icon=":material/download:")
                    d2.download_button("Export Clean List for Google Keyword Planner (.txt)", "\n".join(scoped_kws["Keyword"].head(500).tolist()).encode("utf-8"), file_name="keywords_for_keyword_planner.txt", mime="text/plain", key="dl_kp", icon=":material/download:")

        with st.container(border=True):
            _nh1, _nh2 = st.columns([2.2, 1.1])
            _nh1.markdown(f"#### :material/block: Live Negative Keyword Harvester ({len(harvested_neg_df)} Real Non-B2B Terms)")
            if not harvested_neg_df.empty:
                _neg_q = _nh2.text_input("Filter Negatives:", placeholder="e.g., careers, nursing, baguio", key="in_neg_search", label_visibility="collapsed")
                _view_neg = harvested_neg_df.copy()
                if _neg_q.strip():
                    _n_inc, _n_exc = _parse_search_terms(_neg_q)
                    _view_neg = _view_neg[_view_neg.iloc[:, 0].apply(lambda q: _matches_search_terms(q, _n_inc, _n_exc))]
                st.caption(f"Showing **{min(len(_view_neg), 40)}** of **{len(_view_neg):,}** real job-seeker & non-B2B terms seen on connextglobal.com — apply as Negative Keywords in Google & Bing Ads.")
                st.dataframe(
                    _view_neg.head(40),
                    width="stretch",
                    hide_index=True,
                    key="tbl_neg_harv",
                    height=260,
                    column_config={"Wasted GSC Impr.": st.column_config.NumberColumn("Wasted GSC Impr.", format="%d")},
                )
                neg_export_lines = [
                    f'"{str(q).replace(chr(34), "").strip()}"' if " " in str(q).strip() else str(q).strip()
                    for q in _view_neg.iloc[:, 0].tolist()
                    if str(q).strip()
                ]
                st.download_button(
                    f"Export {len(neg_export_lines)} Negative Keywords (.txt)",
                    "\n".join(neg_export_lines).encode("utf-8"),
                    file_name="connext_gsc_negative_keywords.txt",
                    mime="text/plain",
                    key="dl_all_negs",
                    icon=":material/download:",
                )
            else:
                st.info("No wasted non-B2B queries captured in this date range.")

    with ad_t3:
        with st.container(border=True):
            st.markdown("#### :material/auto_awesome: Ad Group Copy-Paste Builder & Gemini RSA Studio")
            base_ads_kws_b = rec_kws_df[rec_kws_df["Funnel"] != "TOFU — Awareness"].copy() if (only_bofu_ads and not rec_kws_df.empty) else rec_kws_df.copy()
            builder_topics = view_ads_topics["Topic"].tolist() if not view_ads_topics.empty else (ads_topics_df["Topic"].tolist() if not ads_topics_df.empty else [])
            if not builder_topics:
                st.info("No topics available for Ad Group generation under the current filters.")
            else:
                if st.session_state.get("sel_ad_grp") not in builder_topics:
                    st.session_state["sel_ad_grp"] = builder_topics[0]
                sel_ad = st.selectbox("Select Topic for Ad Group & RSA Generation:", builder_topics, key="sel_ad_grp")
                _ad_match = f_trends[f_trends["topic"] == sel_ad] if not f_trends.empty else pd.DataFrame()
                if _ad_match.empty and not trends_df.empty:
                    _ad_match = trends_df[trends_df["topic"] == sel_ad]
                if _ad_match.empty:
                    st.info("Selected topic is outside active filters. Pick another topic above.")
                else:
                    ad_row = _ad_match.iloc[0]
                    kws = base_ads_kws_b[base_ads_kws_b["Topic"] == sel_ad]["Keyword"].tolist() if not base_ads_kws_b.empty else [sel_ad]
                    kws = kws or [sel_ad]
                    st.markdown(f"<div class='cnxt-callout'><strong>Verified Landing Page ({html.escape(str(ad_row['best_money_role']))}):</strong> <code>{html.escape(str(ad_row['recommended_money_page']))}</code> • <strong>{html.escape(str(ad_row['sector']))}</strong> • <strong>{html.escape(str(ad_row['funnel']))}</strong></div>", unsafe_allow_html=True)
                    ce, cp, cn = st.columns(3)
                    ce.markdown("**[Exact Match]**")
                    _render_code_safe(ce, "\n".join(f"[{q}]" for q in kws), language="text", wrap_lines=True)
                    cp.markdown('**"Phrase Match"**')
                    _render_code_safe(cp, "\n".join(f'"{q}"' for q in kws), language="text", wrap_lines=True)
                    cn.markdown("**Negative Keywords**")
                    base_negs = ["jobs", "careers", "salary", "salaries", "internship", "resume", "glassdoor", "indeed", "free", "template"]
                    if not harvested_neg_df.empty:
                        col0 = harvested_neg_df.columns[0]
                        for q in harvested_neg_df[col0].head(10).tolist():
                            q_safe = str(q).replace('"', "").strip()
                            if not q_safe:
                                continue
                            formatted = f'"{q_safe}"' if " " in q_safe else q_safe
                            if formatted not in base_negs:
                                base_negs.append(formatted)
                    _render_code_safe(cn, "\n".join(base_negs), language="text", wrap_lines=True)
                    hl, desc = build_rsa_assets(sel_ad)
                    ch, cd = st.columns([1.0, 1.15])
                    ch.markdown("**Baseline Headlines (≤ 30 chars)**")
                    ch.dataframe(
                        pd.DataFrame([{"Slot": cat, "Headline": h, "Chars": f"{len(h)}/30"} for cat, h in hl]),
                        width="stretch",
                        hide_index=True,
                        key=make_stable_key("tbl_base_hl", sel_ad),
                    )
                    cd.markdown("**Baseline Descriptions (≤ 90 chars)**")
                    cd.dataframe(
                        pd.DataFrame([{"Description": d, "Chars": f"{len(d)}/90"} for d in desc]),
                        width="stretch",
                        hide_index=True,
                        key=make_stable_key("tbl_base_ds", sel_ad),
                    )
                    if gemini_secret_key:
                        st.markdown("---")
                        rsa_btn_key = make_stable_key("btn_gem_rsa", sel_ad)
                        rsa_state_key = make_stable_key("gem_rsa_out", sel_ad)
                        if st.button(f"Generate Custom B2B RSA Copy, Sitelinks & Smart Negatives ({sel_ad})", icon=":material/auto_awesome:", type="primary", key=rsa_btn_key):
                            with st.spinner(f"Generating strictly character-validated B2B RSA copy for '{sel_ad}'..."):
                                rsa_data, rsa_mod = generate_gemini_rsa_json(
                                    sel_ad, ad_row["sector"], ad_row["funnel"], tuple(kws[:10]), ad_row["recommended_money_page"], gemini_secret_key
                                )
                                st.session_state[rsa_state_key] = (rsa_data, rsa_mod)
                        if rsa_state_key in st.session_state:
                            rsa_data, rsa_mod = st.session_state[rsa_state_key]
                            if rsa_data:
                                st.success(f"Validated Connext B2B RSA Package generated via `{rsa_mod}` (cached 24h)")
                                gr1, gr2 = st.columns(2)
                                gr1.markdown("**AI Headlines (Validated ≤ 30 chars — Copy-Ready)**")
                                gr1.dataframe(
                                    pd.DataFrame([{"Headline": h, "Chars": f"{len(h)}/30"} for h in rsa_data["headlines"]]),
                                    width="stretch",
                                    hide_index=True,
                                    key=make_stable_key("tbl_ai_hl", sel_ad),
                                )
                                _render_code_safe(gr1, "\n".join(rsa_data["headlines"]), language="text", wrap_lines=True)
                                gr2.markdown("**AI Descriptions (Validated ≤ 90 chars — Copy-Ready)**")
                                gr2.dataframe(
                                    pd.DataFrame([{"Description": d, "Chars": f"{len(d)}/90"} for d in rsa_data["descriptions"]]),
                                    width="stretch",
                                    hide_index=True,
                                    key=make_stable_key("tbl_ai_ds", sel_ad),
                                )
                                _render_code_safe(gr2, "\n".join(rsa_data["descriptions"]), language="text", wrap_lines=True)
                                gs1, gs2 = st.columns(2)
                                if rsa_data["sitelinks"]:
                                    gs1.markdown("**Recommended Sitelink Extensions**")
                                    gs1.dataframe(pd.DataFrame(rsa_data["sitelinks"]), width="stretch", hide_index=True, key=make_stable_key("tbl_sl", sel_ad))
                                if rsa_data["negative_keywords"]:
                                    gs2.markdown("**AI Topic-Specific B2B Negative Keywords**")
                                    gs2.code("\n".join(rsa_data["negative_keywords"]), language="text")
                            else:
                                st.error(rsa_mod)

    # SUB-TAB 4: FULL GOOGLE ADS SEARCH TERMS & SHARED NEGATIVE LIST AUDITOR + AUTOMATED SCRIPT
    with ad_t4:
        with st.container(border=True):
            st.markdown("#### :material/fact_check: Full Search Terms & Shared Negative Keyword List Auditor")
            st.caption(
                "Upload your full Google Ads Search Terms export alongside ALL existing Shared Negative Keyword Lists. "
                "The engine deduplicates via real Google Ads match rules ([Exact], \"Phrase\", Broad), classifies Drift Types 1/2/3 across Connext's 4 B2B verticals, "
                "protects commercial B2B & delivery-geo terms (Philippines, Colombia, India, Mexico), and generates an automated Google Ads upload script."
            )
            _u1, _u2 = st.columns(2)
            with _u1:
                ppc_st_file = st.file_uploader(
                    "1. Upload Full Google Ads Search Terms Report (.csv / .tsv / .xlsx)",
                    type=["csv", "tsv", "xlsx", "xls"],
                    key="ppc_aud_st_upload",
                    help="Directly export from Google Ads → Insights and reports → Search terms. Automatically skips Google Ads' 2-row metadata headers & UTF-16 encoding.",
                )
            with _u2:
                ppc_neg_files = st.file_uploader(
                    "2. Upload ALL Existing Shared Negative Lists (Multi-file .csv / .xlsx / .txt)",
                    type=["csv", "tsv", "xlsx", "xls", "txt"],
                    accept_multiple_files=True,
                    key="ppc_aud_neg_uploads",
                    help="Upload all shared lists at once (e.g., Job Applicant Exclusion, COMPETITORS - Negative KWs, Generic Negative KWs, Negative KWs - General Terms) or one multi-tab Excel workbook.",
                )

            with st.expander("Optional: Paste Additional Existing Negative Keywords or Configure Audit Cutoffs", icon=":material/tune:", expanded=False):
                _pa1, _pa2, _pa3 = st.columns([2.2, 0.9, 0.9])
                ppc_pasted_negs = _pa1.text_area(
                    "Paste existing negatives (1 per line, supports [exact], \"phrase\", broad):",
                    height=95,
                    placeholder='jobs\n"work from home"\n[accenture]',
                    key="ppc_aud_pasted_negs",
                )
                ppc_min_spend = _pa2.number_input("Flag 0-Conv Spend ≥ ($)", min_value=0.0, max_value=5000.0, value=15.0, step=5.0, key="ppc_aud_min_spend")
                ppc_min_clicks = _pa3.number_input("Min 0-Conv Clicks", min_value=1, max_value=100, value=2, step=1, key="ppc_aud_min_clicks")

            if ppc_st_file is not None:
                _h_aud = hashlib.md5()
                _h_aud.update(ppc_st_file.name.encode("utf-8", errors="ignore"))
                _h_aud.update(ppc_st_file.getvalue())
                for _nf in (ppc_neg_files or []):
                    _h_aud.update(_nf.name.encode("utf-8", errors="ignore"))
                    _h_aud.update(_nf.getvalue())
                _h_aud.update(f"{ppc_pasted_negs}|{ppc_min_spend}|{ppc_min_clicks}|{brand_regex}".encode("utf-8", errors="ignore"))
                _ppc_sig = _h_aud.hexdigest()

                if st.session_state.get("ppc_aud_sig") != _ppc_sig:
                    with st.spinner("Auditing Google Ads search terms & cross-checking existing Shared Negative Lists..."):
                        try:
                            _raw_st_df = parse_google_ads_tabular_upload(ppc_st_file)
                            _norm_st_df = normalize_google_ads_search_terms(_raw_st_df)
                            _exist_negs = parse_existing_negative_lists_uploads(ppc_neg_files, ppc_pasted_negs)
                            _aud_df, _ng_df = run_connext_ppc_search_term_audit(
                                _norm_st_df, _exist_negs, min_waste_cost=float(ppc_min_spend), min_clicks_review=int(ppc_min_clicks), brand_regex=brand_regex
                            )
                            st.session_state["ppc_aud_df"] = _aud_df
                            st.session_state["ppc_aud_ngram_df"] = _ng_df
                            st.session_state["ppc_aud_exist_negs"] = _exist_negs
                            st.session_state["ppc_aud_exist_cnt"] = len(_exist_negs)
                            st.session_state["ppc_aud_exist_lists"] = sorted({n["list_name"] for n in _exist_negs})
                            st.session_state["ppc_aud_st_name"] = ppc_st_file.name
                            st.session_state["ppc_aud_sig"] = _ppc_sig
                            st.session_state["ppc_aud_rev"] = 0
                            st.session_state.pop("ppc_aud_approved_df", None)
                        except Exception as _ppc_err:
                            st.error(f"Could not parse uploaded Google Ads file(s): {_ppc_err}")

        if "ppc_aud_df" not in st.session_state or st.session_state["ppc_aud_df"].empty:
            st.info(
                "Upload your Google Ads Search Terms export above to run a full B2B exclusion audit. "
                "You can also download the standalone automated Google Ads Script below right away to run daily/weekly in Google Ads."
            )
            with st.expander("Preview & Download Standalone Automated Google Ads Script (.js)", icon=":material/code:", expanded=False):
                _sa_c1, _sa_c2 = st.columns(2)
                _sa_sheet = _sa_c1.text_input("Google Sheet URL (Optional):", value="https://docs.google.com/spreadsheets/d/YOUR_SHEET_ID_HERE/edit", key="ppc_sa_sheet")
                _sa_email = _sa_c2.text_input("Email Summary Recipient (Optional):", placeholder="andres@connextglobal.com", key="ppc_sa_email")
                _sa_js = build_connext_google_ads_negative_script([], default_mode="AUTO_AUDIT", sheet_url=_sa_sheet, email_recipient=_sa_email)
                st.download_button(
                    "Download Standalone Connext Google Ads Auto-Excluder Script (.js)",
                    _sa_js.encode("utf-8"),
                    file_name="connext_google_ads_negative_auto_excluder.js",
                    mime="application/javascript",
                    type="primary",
                    icon=":material/download:",
                    key="dl_ppc_sa_js",
                )
                _render_code_safe(st, _sa_js, language="javascript", wrap_lines=False)
        else:
            ppc_aud_df = st.session_state["ppc_aud_df"]
            ppc_ng_df = st.session_state.get("ppc_aud_ngram_df", pd.DataFrame())
            ppc_exist_cnt = int(st.session_state.get("ppc_aud_exist_cnt", 0))
            ppc_exist_lists = st.session_state.get("ppc_aud_exist_lists", [])

            _net_new_m = ppc_aud_df["status"].isin(["Exclude (Net-New)", "Exclude (AI Flagged)"])
            _app_m = ppc_aud_df["approve"].fillna(False).astype(bool) & (ppc_aud_df["recommended_negative"].apply(_ppc_clean_keyword) != "")
            _cov_m = ppc_aud_df["status"] == "Already Covered"
            _rev_m = (ppc_aud_df["status"] == "Review (0-Conv Spend)") & (~_app_m)
            _prot_m = ppc_aud_df["status"].str.startswith("Protected")
            _tot_spend_ppc = float(ppc_aud_df["cost"].sum())
            _app_waste_ppc = float(ppc_aud_df.loc[_app_m, "cost"].sum())
            _cov_spend_ppc = float(ppc_aud_df.loc[_cov_m, "cost"].sum())
            _rev_spend_ppc = float(ppc_aud_df.loc[_rev_m, "cost"].sum())
            _waste_pct_ppc = round((_app_waste_ppc / max(_tot_spend_ppc, 0.01)) * 100.0, 1) if _tot_spend_ppc > 0 else 0.0

            render_kpi_strip([
                {"label": "Search Terms Audited", "value": f"{len(ppc_aud_df):,}", "pill": f"${_tot_spend_ppc:,.0f} SPEND", "tone": "blue", "sub": f"{int(_prot_m.sum()):,} protected B2B / converting terms"},
                {"label": "Existing Negatives", "value": f"{ppc_exist_cnt:,}", "pill": f"{len(ppc_exist_lists)} LISTS", "tone": "ok" if ppc_exist_cnt > 0 else "warn", "sub": "Match-type-aware deduplication active"},
                {"label": "Already Blocked", "value": f"{int(_cov_m.sum()):,}", "pill": f"${_cov_spend_ppc:,.2f}", "tone": "ok", "sub": "Already covered by uploaded shared lists"},
                {"label": "Approved Exclusions", "value": f"{int(_app_m.sum()):,}", "pill": f"{int(_net_new_m.sum())} AUTO-FLAG", "tone": "red" if int(_app_m.sum()) > 0 else "ok", "sub": f"+ {int(_rev_m.sum()):,} unapproved 0-conv to review (${_rev_spend_ppc:,.0f})"},
                {"label": "Recoverable Waste", "value": f"${_app_waste_ppc:,.2f}", "pill": f"{_waste_pct_ppc:.1f}% OF SPEND", "tone": "red" if _app_waste_ppc > 0 else "ok", "sub": "Direct savings from approved exclusions"},
            ])

            _ov_c1, _ov_c2 = st.columns([3.8, 1.0])
            if ppc_exist_lists:
                _ov_c1.caption(f"**Source File:** `{st.session_state.get('ppc_aud_st_name', 'Search Terms')}` &nbsp;•&nbsp; **Uploaded Shared Lists ({len(ppc_exist_lists)}):** {' | '.join(ppc_exist_lists)}")
            else:
                _ov_c1.caption(f"**Source File:** `{st.session_state.get('ppc_aud_st_name', 'Search Terms')}` &nbsp;•&nbsp; No existing negative lists uploaded yet (upload in Box 2 above to skip already-blocked keywords).")
            if _ov_c2.button("Clear Audit Data", icon=":material/delete_sweep:", key="btn_ppc_aud_clear", width="stretch"):
                for _ck in ("ppc_aud_df", "ppc_aud_ngram_df", "ppc_aud_exist_negs", "ppc_aud_exist_cnt", "ppc_aud_exist_lists", "ppc_aud_st_name", "ppc_aud_sig", "ppc_aud_rev", "ppc_aud_approved_df"):
                    st.session_state.pop(_ck, None)
                st.rerun()

            # Optional 1-click Gemini AI Semantic Review for Ambiguous 0-Conversion High-Spend Terms
            if gemini_secret_key and int(_rev_m.sum()) > 0:
                with st.container(border=True):
                    _ai_r1, _ai_r2 = st.columns([3.2, 1.5])
                    _ai_r1.markdown(f"**✦ Gemini AI Semantic Review:** `{int(_rev_m.sum())}` ambiguous 0-conversion terms (${_rev_spend_ppc:,.2f}) didn't trigger deterministic rules—let Gemini check them for hidden B2B intent mismatches while protecting Connext's commercial & geo terms.")
                    if _ai_r2.button(f"Audit {min(int(_rev_m.sum()), 60)} Ambiguous Terms (Gemini AI)", icon=":material/auto_awesome:", type="primary", key="btn_ppc_aud_gem", width="stretch"):
                        with st.spinner("Running Gemini AI semantic audit on ambiguous 0-conversion search terms..."):
                            _amb_payload = [
                                {"search_term": r["search_term"], "cost": round(float(r["cost"]), 2), "clicks": int(r["clicks"])}
                                for _, r in ppc_aud_df[_rev_m].head(60).iterrows()
                            ]
                            _ai_flags, _ai_mod = run_gemini_ppc_negative_audit(json.dumps(_amb_payload), gemini_secret_key)
                            if _ai_flags:
                                _ai_map = {str(x.get("search_term", "")).strip().lower(): x for x in _ai_flags if x.get("exclude")}
                                _upd_df = ppc_aud_df.copy()
                                _ai_applied_cnt = 0
                                _ai_skipped_guard = 0
                                _brand_pat_ai = compile_safe_pipe_regex(brand_regex)
                                _ex_list_ai = st.session_state.get("ppc_aud_exist_negs") or []
                                _ex_exact_ai = {n["clean_text"]: n for n in _ex_list_ai if n.get("match_type") == "Exact"}
                                _ex_phrase_ai = [n for n in _ex_list_ai if n.get("match_type") == "Phrase"]
                                _ex_broad_ai = [n for n in _ex_list_ai if n.get("match_type") == "Broad"]
                                _prot_comm_set = {p.lower().strip() for p in PPC_PROTECTED_COMMERCIAL_PHRASES}
                                for _idx_u, _ru in _upd_df[_upd_df["status"] == "Review (0-Conv Spend)"].iterrows():
                                    _hit = _ai_map.get(str(_ru["search_term"]).strip().lower())
                                    if _hit:
                                        _cand_neg = _ppc_clean_keyword(_hit.get("recommended_negative") or _ru["search_term"])
                                        if not _cand_neg:
                                            _cand_neg = _ppc_clean_keyword(_ru["search_term"])
                                        if not _cand_neg:
                                            continue
                                        # Guardrail: never let Gemini auto-add Connext brand, protected core B2B phrases, or already-covered negatives
                                        if (_brand_pat_ai and _brand_pat_ai.search(_cand_neg)) or (_cand_neg in _prot_comm_set) or (_cand_neg in PPC_UNSAFE_SINGLE_WORD_NGRAMS):
                                            _ai_skipped_guard += 1
                                            continue
                                        if _ex_list_ai and _ppc_find_existing_coverage(_cand_neg, _ex_exact_ai, _ex_phrase_ai, _ex_broad_ai):
                                            _ai_skipped_guard += 1
                                            continue
                                        _raw_mt_ai = str(_hit.get("match_type") or "Exact").strip().lower()
                                        _norm_mt_ai = "Exact" if "exact" in _raw_mt_ai else ("Broad" if "broad" in _raw_mt_ai else "Phrase")
                                        _upd_df.at[_idx_u, "status"] = "Exclude (AI Flagged)"
                                        _upd_df.at[_idx_u, "recommended_negative"] = _cand_neg
                                        _upd_df.at[_idx_u, "match_type"] = _norm_mt_ai
                                        _tl_ai = str(_hit.get("target_list") or "Negative KWs - General Terms").strip()
                                        _upd_df.at[_idx_u, "target_list"] = _tl_ai if _tl_ai in PPC_TARGET_SHARED_LISTS else "Negative KWs - General Terms"
                                        _upd_df.at[_idx_u, "drift_type"] = "AI Semantic Mismatch"
                                        _upd_df.at[_idx_u, "reason"] = f"Gemini ({_ai_mod}): {str(_hit.get('reason') or 'Intent mismatch')}"
                                        _upd_df.at[_idx_u, "approve"] = True
                                        _ai_applied_cnt += 1
                                st.session_state["ppc_aud_df"] = _upd_df
                                st.session_state["ppc_aud_rev"] = int(st.session_state.get("ppc_aud_rev", 0)) + 1
                                st.session_state.pop("ppc_aud_approved_df", None)
                                _g_note = f" ({_ai_skipped_guard} blocked by B2B/duplicate guardrails)" if _ai_skipped_guard > 0 else ""
                                st.success(f"Gemini ({_ai_mod}) flagged **{_ai_applied_cnt}** additional non-B2B terms for exclusion{_g_note}.")
                                st.rerun()
                            elif any(k in str(_ai_mod) for k in ("Error", "Could not", "No Gemini")):
                                st.error(str(_ai_mod))
                            else:
                                st.info(f"Gemini review completed ({_ai_mod}): no extra terms required exclusion.")

            # General Overview Visual Summary (Shared List & Sector Breakdown)
            _cand_all = ppc_aud_df[ppc_aud_df["status"].isin(["Exclude (Net-New)", "Exclude (AI Flagged)", "Review (0-Conv Spend)"])].copy()
            if not _cand_all.empty and _app_m.any():
                _vc1, _vc2 = st.columns([1.25, 1.0])
                with _vc1:
                    with st.container(border=True):
                        st.markdown("#### :material/bar_chart: Approved Wasted Spend by Target Shared List")
                        _list_sum = (
                            ppc_aud_df[_app_m]
                            .groupby("target_list", as_index=False)
                            .agg(Terms=("search_term", "count"), Wasted_Spend=("cost", "sum"), Clicks=("clicks", "sum"))
                            .sort_values("Wasted_Spend", ascending=True)
                        )
                        fig_nl = px.bar(
                            _list_sum, x="Wasted_Spend", y="target_list", orientation="h",
                            text=_list_sum.apply(lambda r: f"${r['Wasted_Spend']:,.0f} ({int(r['Terms'])} terms)", axis=1),
                            color_discrete_sequence=[CNXT_COLORS["red"]],
                            labels={"Wasted_Spend": "Recoverable Spend ($)", "target_list": ""},
                        )
                        fig_nl.update_traces(textposition="outside", cliponaxis=False)
                        _max_nl = float(_list_sum["Wasted_Spend"].max()) if not _list_sum.empty else 1.0
                        fig_nl.update_layout(margin=dict(l=8, r=110, t=8, b=28), xaxis=dict(range=[0, max(_max_nl, 1.0) * 1.32]))
                        st.plotly_chart(style_plotly_light(fig_nl, height=max(210, len(_list_sum) * 44 + 60)), width="stretch")
                with _vc2:
                    with st.container(border=True):
                        st.markdown("#### :material/pie_chart: Exclusion Breakdown by Vertical & Drift")
                        _sec_sum = (
                            ppc_aud_df[_app_m]
                            .groupby(["sector", "drift_type"], as_index=False)
                            .agg(Terms=("search_term", "count"), Spend=("cost", "sum"), Clicks=("clicks", "sum"))
                            .sort_values("Spend", ascending=False)
                        )
                        st.dataframe(
                            _sec_sum, width="stretch", hide_index=True, key="tbl_ppc_aud_sec_sum",
                            column_config={
                                "sector": "Connext Sector",
                                "drift_type": "Drift Type",
                                "Terms": st.column_config.NumberColumn("Terms", format="%d"),
                                "Spend": st.column_config.NumberColumn("Wasted Spend", format="$%.2f"),
                                "Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                            },
                        )

            # Detailed Auditor Sub-Views
            _nt1, _nt2, _nt3, _nt4 = st.tabs([
                f":material/checklist: 1. Net-New Negatives ({len(_cand_all)})",
                f":material/verified: 2. Already Covered ({int(_cov_m.sum())})",
                f":material/analytics: 3. N-Gram Waste Patterns ({len(ppc_ng_df)})",
                ":material/code: 4. Exports & Google Ads Auto-Script",
            ])

            with _nt1:
                with st.container(border=True):
                    if _cand_all.empty:
                        st.success("CLEAN — Zero net-new negative keywords flagged across your uploaded Search Terms!")
                    else:
                        _nf1, _nf2, _nf3 = st.columns([1.3, 1.3, 1.1])
                        _f_list = _nf1.multiselect("Filter Target Shared List:", PPC_TARGET_SHARED_LISTS, default=[], placeholder="All Target Lists...", key="ppc_aud_f_list")
                        _f_stat = _nf2.multiselect("Filter Audit Status:", ["Exclude (Net-New)", "Exclude (AI Flagged)", "Review (0-Conv Spend)"], default=[], placeholder="All Flagged & Review...", key="ppc_aud_f_stat")
                        _f_q = _nf3.text_input("Search Terms:", placeholder="e.g., accenture, jobs", key="ppc_aud_f_q")

                        _view_cand = _cand_all.copy()
                        if _f_list:
                            _view_cand = _view_cand[_view_cand["target_list"].isin(_f_list)]
                        if _f_stat:
                            _view_cand = _view_cand[_view_cand["status"].isin(_f_stat)]
                        if _f_q.strip():
                            _ci, _ce = _parse_search_terms(_f_q)
                            _view_cand = _view_cand[_view_cand["search_term"].apply(lambda s: _matches_search_terms(s, _ci, _ce))]

                        st.caption("Edit Match Type, Target Shared List, or uncheck **Approve** before downloading or generating your Google Ads upload script.")
                        _ed_cols = ["approve", "search_term", "recommended_negative", "match_type", "target_list", "drift_type", "sector", "cost", "clicks", "impressions", "reason"]
                        _ppc_ed_key = make_stable_key(
                            "ppc_aud_ed",
                            st.session_state.get("ppc_aud_sig", "")[:10],
                            int(st.session_state.get("ppc_aud_rev", 0)),
                            tuple(sorted(_f_list)),
                            tuple(sorted(_f_stat)),
                            _f_q.strip().lower(),
                        )
                        _edited_ppc = st.data_editor(
                            _view_cand[_ed_cols],
                            width="stretch",
                            hide_index=True,
                            key=_ppc_ed_key,
                            column_config={
                                "approve": st.column_config.CheckboxColumn("Approve", default=True),
                                "search_term": st.column_config.TextColumn("Search Term", disabled=True),
                                "recommended_negative": st.column_config.TextColumn("Negative Keyword to Add"),
                                "match_type": st.column_config.SelectboxColumn("Match Type", options=["Phrase", "Exact", "Broad"]),
                                "target_list": st.column_config.SelectboxColumn("Target Shared List", options=PPC_TARGET_SHARED_LISTS),
                                "drift_type": st.column_config.TextColumn("Drift Type", disabled=True),
                                "sector": st.column_config.TextColumn("Sector", disabled=True),
                                "cost": st.column_config.NumberColumn("Cost ($)", format="$%.2f", disabled=True),
                                "clicks": st.column_config.NumberColumn("Clicks", format="%d", disabled=True),
                                "impressions": st.column_config.NumberColumn("Impr.", format="%d", disabled=True),
                                "reason": st.column_config.TextColumn("Audit Reason", disabled=True),
                            },
                        )
                        # Merge edits from the current (possibly filtered) view back into master ppc_aud_df without dropping hidden rows
                        _edit_sync_cols = ["approve", "recommended_negative", "match_type", "target_list"]
                        if not _edited_ppc.empty and not _view_cand.empty:
                            _ed_by_term = _edited_ppc.drop_duplicates(subset=["search_term"], keep="last").set_index("search_term")[_edit_sync_cols]
                            _master_sync = st.session_state["ppc_aud_df"].copy()
                            _m_hit = _master_sync["search_term"].isin(_ed_by_term.index)
                            _did_ed_change = False
                            for _ec in _edit_sync_cols:
                                _mapped = _master_sync.loc[_m_hit, "search_term"].map(_ed_by_term[_ec])
                                if _ec == "approve":
                                    _mapped = _mapped.fillna(False).astype(bool)
                                    _old_vals = _master_sync.loc[_m_hit, _ec].fillna(False).astype(bool)
                                else:
                                    _mapped = _mapped.fillna("").astype(str)
                                    _old_vals = _master_sync.loc[_m_hit, _ec].fillna("").astype(str)
                                if not (_old_vals.values == _mapped.values).all():
                                    _did_ed_change = True
                                _master_sync.loc[_m_hit, _ec] = _mapped
                            if _did_ed_change:
                                st.session_state["ppc_aud_df"] = _master_sync
                                st.rerun()
                            ppc_aud_df = _master_sync
                            _cand_all = ppc_aud_df[ppc_aud_df["status"].isin(["Exclude (Net-New)", "Exclude (AI Flagged)", "Review (0-Conv Spend)"])].copy()

                        _approved_view = _edited_ppc[_edited_ppc["approve"].fillna(False).astype(bool) & (_edited_ppc["recommended_negative"].apply(_ppc_clean_keyword) != "")].copy()
                        _approved_all = _cand_all[_cand_all["approve"].fillna(False).astype(bool) & (_cand_all["recommended_negative"].apply(_ppc_clean_keyword) != "")].copy()
                        st.session_state["ppc_aud_approved_df"] = _approved_all
                        st.caption(
                            f"**{len(_approved_view):,}** approved in this view • "
                            f"**{len(_approved_all):,}** total approved across all audited terms "
                            f"(**${float(_approved_all['cost'].sum()):,.2f}** in recoverable wasted spend)."
                        )

            with _nt2:
                with st.container(border=True):
                    st.markdown("#### :material/verified_user: Search Terms Already Covered by Your Existing Shared Negative Lists")
                    _cov_df = ppc_aud_df[_cov_m][["search_term", "covered_by_list", "covered_by_kw", "cost", "clicks", "impressions", "reason"]]
                    if _cov_df.empty:
                        st.info("No search terms matched uploaded existing negative lists (upload your shared negative lists in Box 2 above to enable deduplication).")
                    else:
                        st.caption("These terms are already blocked by your uploaded shared lists and are automatically excluded from exports so you never add duplicates.")
                        st.dataframe(
                            _cov_df, width="stretch", hide_index=True, key="tbl_ppc_aud_cov",
                            column_config={
                                "search_term": "Search Term",
                                "covered_by_list": "Covered By Shared List",
                                "covered_by_kw": "Matched Negative",
                                "cost": st.column_config.NumberColumn("Historical Cost ($)", format="$%.2f"),
                                "clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                                "impressions": st.column_config.NumberColumn("Impr.", format="%d"),
                                "reason": "Match Explanation",
                            },
                        )

            with _nt3:
                with st.container(border=True):
                    st.markdown("#### :material/analytics: Recurring N-Gram Waste Patterns (1–3 Word Roots, 0 Conversions)")
                    st.caption("Spots fragmented long-tail spend leaks that individual search terms hide. Always inspect the **Safety Check** column before adding a 1-word Phrase negative.")
                    if ppc_ng_df.empty:
                        st.info("Not enough multi-query 0-conversion patterns to aggregate N-grams.")
                    else:
                        st.dataframe(
                            ppc_ng_df, width="stretch", hide_index=True, key="tbl_ppc_aud_ngrams",
                            column_config={
                                "Cost ($)": st.column_config.NumberColumn("Total 0-Conv Spend ($)", format="$%.2f"),
                                "Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                                "Impressions": st.column_config.NumberColumn("Impr.", format="%d"),
                            },
                        )

            with _nt4:
                _app_df = _cand_all[
                    _cand_all["approve"].fillna(False).astype(bool)
                    & (_cand_all["recommended_negative"].astype(str).str.strip() != "")
                ].copy() if not _cand_all.empty else pd.DataFrame()

                if _app_df.empty:
                    st.warning("Approve at least one net-new negative keyword in Tab 1 to build your upload exports.")
                    _dedup_exp = pd.DataFrame()
                else:
                    _app_clean = _app_df.assign(
                        Keyword=lambda d: d["recommended_negative"].apply(_ppc_clean_keyword),
                        MatchType=lambda d: d["match_type"].astype(str).str.strip().replace("", "Phrase"),
                        TargetList=lambda d: d["target_list"].astype(str).str.strip().replace("", "Negative KWs - General Terms"),
                    )
                    _app_clean = _app_clean[_app_clean["Keyword"].ne("")]
                    _dedup_exp = (
                        _app_clean
                        .groupby(["TargetList", "Keyword", "MatchType"], as_index=False)
                        .agg(WastedSpend=("cost", "sum"), TriggerQueries=("search_term", "count"), Reason=("reason", "first"))
                        .sort_values(["TargetList", "WastedSpend"], ascending=[True, False])
                        .reset_index(drop=True)
                    ) if not _app_clean.empty else pd.DataFrame()
                    _dedup_exp["WastedSpend"] = _dedup_exp["WastedSpend"].round(2)
                    _dedup_exp["FormattedNegative"] = _dedup_exp.apply(lambda r: _ppc_format_negative(r["Keyword"], r["MatchType"]), axis=1)
                    _dedup_exp["Status"] = "PENDING"

                    if _dedup_exp.empty:
                        st.warning("All approved rows had empty negative keywords after removing brackets/quotes. Edit at least one keyword in Tab 1.")
                    else:
                      with st.container(border=True):
                        st.markdown(f"#### :material/download: Ready-to-Upload Deduplicated Negative Package ({len(_dedup_exp):,} Unique Negatives)")
                        st.dataframe(
                            _dedup_exp[["TargetList", "FormattedNegative", "MatchType", "TriggerQueries", "WastedSpend", "Reason"]],
                            width="stretch", hide_index=True, key="tbl_ppc_aud_final_pkg",
                            column_config={
                                "TargetList": "Target Shared List",
                                "FormattedNegative": "Negative Keyword",
                                "MatchType": "Match Type",
                                "TriggerQueries": st.column_config.NumberColumn("Queries Blocked", format="%d"),
                                "WastedSpend": st.column_config.NumberColumn("Wasted Spend ($)", format="$%.2f"),
                                "Reason": "Reason",
                            },
                        )
                        _ex1, _ex2, _ex3 = st.columns(3)
                        _sheet_sync_csv = _dedup_exp[["Keyword", "MatchType", "TargetList", "Status", "WastedSpend", "Reason"]].to_csv(index=False).encode("utf-8")
                        _ex1.download_button(
                            "1. Google Sheet Sync CSV (For Ads Script)",
                            _sheet_sync_csv,
                            file_name="connext_negatives_sheet_sync.csv",
                            mime="text/csv",
                            type="primary",
                            icon=":material/table_view:",
                            key="dl_ppc_sheet_csv",
                            width="stretch",
                        )
                        _editor_bulk = pd.DataFrame({
                            "Shared set": _dedup_exp["TargetList"],
                            "Keyword": _dedup_exp["Keyword"],
                            "Criterion Type": _dedup_exp["MatchType"].map({"Exact": "Negative Exact", "Phrase": "Negative Phrase", "Broad": "Negative Broad"}).fillna("Negative Phrase"),
                        })
                        _ex2.download_button(
                            "2. Google Ads Editor Bulk CSV",
                            _editor_bulk.to_csv(index=False).encode("utf-8"),
                            file_name="connext_negatives_ads_editor.csv",
                            mime="text/csv",
                            icon=":material/upload_file:",
                            key="dl_ppc_editor_csv",
                            width="stretch",
                        )
                        _ppc_xl_sig = (
                            st.session_state.get("ppc_aud_sig", ""),
                            int(st.session_state.get("ppc_aud_rev", 0)),
                            tuple(_dedup_exp[["TargetList", "Keyword", "MatchType"]].itertuples(index=False, name=None)),
                        )
                        if _pc.get("ppc_aud_xlsx_sig") == _ppc_xl_sig and "ppc_aud_xlsx" in _pc:
                            _ppc_xlsx = _pc["ppc_aud_xlsx"]
                        else:
                            _ppc_xlsx = build_enterprise_excel_bytes({
                                "Approved Net-New Negatives": _dedup_exp,
                                "Full Search Term Audit": ppc_aud_df,
                                "Already Covered": ppc_aud_df[_cov_m],
                                "N-Gram Waste Patterns": ppc_ng_df,
                            })
                            _pc["ppc_aud_xlsx_sig"] = _ppc_xl_sig
                            _pc["ppc_aud_xlsx"] = _ppc_xlsx
                        _ex3.download_button(
                            "3. Full Audit Workbook (.xlsx)",
                            _ppc_xlsx,
                            file_name=f"connext_ppc_negative_audit_{datetime.now(timezone.utc).strftime('%Y%m%d')}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            icon=":material/download:",
                            key="dl_ppc_audit_xlsx",
                            width="stretch",
                        )

                with st.container(border=True):
                    st.markdown("#### :material/code: Automated Google Ads Upload & Scheduled Auto-Excluder Script (.js)")
                    st.caption(
                        "Paste into **Google Ads → Tools → Bulk Actions → Scripts → New Script**. "
                        "Keep `DRY_RUN: true` on your first run to verify Logs safely, then flip to `false`. "
                        "**`INLINE_APPROVED`** uploads your approved negatives above immediately with zero Sheet setup; **`SYNC_FROM_SHEET`** reads your master Google Sheet; **`AUTO_AUDIT`** runs scheduled daily/weekly GAQL checks."
                    )
                    _sc1, _sc2, _sc3 = st.columns([1.15, 1.55, 1.1])
                    _js_mode = _sc1.selectbox(
                        "Script Default Mode",
                        ["INLINE_APPROVED", "SYNC_FROM_SHEET", "AUTO_AUDIT", "BOTH"],
                        index=0 if not _dedup_exp.empty else 1,
                        key="ppc_js_mode",
                    )
                    _js_sheet = _sc2.text_input(
                        "Master Google Sheet URL (for SYNC_FROM_SHEET / AuditLog):",
                        value="https://docs.google.com/spreadsheets/d/YOUR_SHEET_ID_HERE/edit",
                        key="ppc_js_sheet_url",
                    )
                    _js_email = _sc3.text_input(
                        "Email Digest Recipient (Optional):",
                        placeholder="andres@connextglobal.com",
                        key="ppc_js_email",
                    )
                    _inline_payload = (
                        _dedup_exp[["Keyword", "MatchType", "TargetList", "WastedSpend", "Reason"]].to_dict(orient="records")
                        if not _dedup_exp.empty else []
                    )
                    _final_ads_js = build_connext_google_ads_negative_script(
                        approved_payload=_inline_payload,
                        default_mode=_js_mode,
                        sheet_url=_js_sheet,
                        email_recipient=_js_email,
                    )
                    st.download_button(
                        f"Download Automated Google Ads Script ({_js_mode} • {len(_inline_payload)} inline negatives) (.js)",
                        _final_ads_js.encode("utf-8"),
                        file_name=f"connext_google_ads_negative_script_{_js_mode.lower()}.js",
                        mime="application/javascript",
                        type="primary",
                        icon=":material/download:",
                        key="dl_ppc_final_js",
                        width="stretch",
                    )
                    with st.expander("View / Copy Full Google Ads Script Code", icon=":material/terminal:", expanded=False):
                        _render_code_safe(st, _final_ads_js, language="javascript", wrap_lines=False)

# ==============================================================================
# TAB 4: NEW CONTENT PLAN, BLOG REFRESHES, SERVICE PAGES & INTERNAL LINKING
# ==============================================================================
elif active_module == "content":
    render_workspace_header(
        "GROWTH & CONTENT / ARCHITECTURE",
        "Content Gaps, Refreshes & Internal Linking",
        "Sitemap-verified editorial roadmap separating new blog gaps, existing blog refreshes, commercial pages, internal link equity, and FAQ schema.",
        "Separates your content roadmap into sitemap-verified buckets: New Blog Gaps, Existing Blog Refreshes (including root-level blogs), Page 1 Link Hubs, Service Page Optimizations, and Contextual Internal Links.",
        "Zero duplicate content: every topic is checked against live GSC URLs and connextglobal.com/sitemap.xml before flagging a gap.",
        "Assign True Content Gaps to writers, update existing blogs, add Page 1 internal links in Webflow, and paste FAQPage JSON-LD schema.",
    )
    render_plain_english_guide(
        "Your complete content to-do list: what <strong>new blogs to write</strong>, which <strong>existing articles to refresh</strong>, and which <strong>Google Page 1 pages</strong> to link together.",
        "<strong>True Content Gaps</strong> = Connext has no page yet; <strong>Refreshes</strong> = update an existing URL instead of writing a duplicate; <strong>Page 1 Hubs</strong> = your strongest pages (#1–#10) that boost new articles when linked.",
        "Assign <strong>P1</strong> items to writers, look up Page 1 links before publishing any new blog, and copy ready-made outlines from <strong>Writer Brief &amp; FAQ Schema</strong>.",
        role_tag="Content Writers, Editors & SEO",
    )
    _p1_top3_cnt = int((f_page1_hubs["Avg Rank"] <= 3.0).sum()) if not f_page1_hubs.empty else 0
    render_kpi_strip([
        {"label": "True Content Gaps", "value": f"{len(truly_new_df):,}", "pill": "WRITE NEW", "tone": "ai", "sub": "Topics missing from sitemap.xml"},
        {"label": "Existing Blog Refreshes", "value": f"{len(existing_blogs_df):,}", "pill": "EXPAND", "tone": "blue", "sub": "Live /blog/ & root-level articles"},
        {"label": "Page 1 Link Hubs (#1–10)", "icon": "rank", "value": f"{len(f_page1_hubs):,}", "pill": f"{_p1_top3_cnt} TOP 3", "tone": "ok", "sub": "Live Page 1 pages ready for internal linking"},
        {"label": "Blog → Service Links", "value": f"{len(internal_links_df):,}", "pill": "EQUITY", "tone": "warn", "sub": "Surging blog → commercial URL links"},
    ])

    ct_findings, ct_ctx = build_content_insights(truly_new_df, existing_blogs_df, existing_services_df, internal_links_df)
    render_ai_insights_panel("content", "Content Architecture & Internal Linking Findings", ct_findings, ct_ctx, gemini_secret_key, auto_run_gemini_insights)

    c_tab1, c_tab2, c_tab_p1, c_tab3, c_tab4 = st.tabs([
        f":material/edit_note: True Content Gaps ({len(truly_new_df)})",
        f":material/update: Refreshes & Service Pages ({len(existing_blogs_df) + len(existing_services_df)})",
        f":material/workspace_premium: Page 1 Link Hubs ({len(f_page1_hubs)})",
        f":material/link: Blog → Service Links ({len(internal_links_df)})",
        ":material/code: Writer Brief & FAQ Schema",
    ])

    with c_tab1:
        with st.container(border=True):
            st.markdown(f"#### :material/edit_note: New Content to Write — True Content Gaps ({len(truly_new_df)})")
            st.markdown(
                """<div class="cnxt-callout">
<strong>Why Write These:</strong> Buyers are searching for these B2B topics on Google, and neither a blog post nor a dedicated subpage in <code>connextglobal.com/sitemap.xml</code> covers them yet. Write a new guide and link readers to the verified <strong>Service Page to Link To</strong>.
</div>""",
                unsafe_allow_html=True,
            )
            if truly_new_df.empty:
                st.success("All currently surging B2B topics already have a dedicated live page in connextglobal.com/sitemap.xml!")
            else:
                st.dataframe(
                    truly_new_df, width="stretch", hide_index=True, key="tbl_new_c",
                    column_config={
                        "7d Impr.": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"),
                        "30d Impr.": st.column_config.NumberColumn(f"{min(30, _global_span_days)}d Impr.", format="%d"),
                        "Service Page to Link To": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button("Download New Blog Topics CSV", truly_new_df.to_csv(index=False).encode("utf-8"), file_name="connext_new_blog_topics.csv", mime="text/csv", key="dl_new_c", icon=":material/download:")

    with c_tab2:
        with st.container(border=True):
            st.markdown(f"#### :material/update: Existing Blog Posts to Refresh & Expand ({len(existing_blogs_df)})")
            st.caption("Covers both `/blog/` posts and migrated root-level articles so writers expand existing URLs instead of creating duplicates.")
            if existing_blogs_df.empty:
                st.info("No existing blog post refreshes queued under current filters.")
            else:
                _p1_b_cnt = int(existing_blogs_df["Priority"].str.startswith("P1").sum())
                _root_b_cnt = int((existing_blogs_df["Blog Type"] == "Blog / Guide (Root URL)").sum())
                _bf_lbls = {
                    "all": f"All Refreshes ({len(existing_blogs_df)})",
                    "p1": f"P1 Quick Wins Only — #4–#15 ({_p1_b_cnt})",
                    "root": f"Root-Level Migrated Blogs ({_root_b_cnt})",
                }
                if st.session_state.get("sel_blog_ref_filt") not in _bf_lbls:
                    st.session_state["sel_blog_ref_filt"] = "all"
                _bf_sel = st.selectbox(
                    "Filter Blog Refreshes:",
                    ["all", "p1", "root"],
                    format_func=lambda k: _bf_lbls.get(k, k),
                    key="sel_blog_ref_filt",
                    label_visibility="collapsed",
                )
                _view_ex_b = existing_blogs_df[existing_blogs_df["Priority"].str.startswith("P1")] if _bf_sel == "p1" else (existing_blogs_df[existing_blogs_df["Blog Type"] == "Blog / Guide (Root URL)"] if _bf_sel == "root" else existing_blogs_df)
                st.dataframe(
                    _view_ex_b, width="stretch", hide_index=True, key="tbl_ex_blogs",
                    column_config={
                        "7d Impr.": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"),
                        "Existing Blog Post to Refresh": st.column_config.LinkColumn("Blog Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                        "Service Page to Link To": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button("Download Existing Blog Refreshes CSV", _view_ex_b.to_csv(index=False).encode("utf-8"), file_name="connext_existing_blog_refreshes.csv", mime="text/csv", disabled=_view_ex_b.empty, key="dl_ex_blogs", icon=":material/download:")

        with st.container(border=True):
            st.markdown(f"#### :material/storefront: Commercial Service, Industry & Tool Pages ({len(existing_services_df)})")
            if existing_services_df.empty:
                st.info("No Service/Industry page optimizations queued under current filters.")
            else:
                st.dataframe(
                    existing_services_df, width="stretch", hide_index=True, key="tbl_ex_svcs",
                    column_config={
                        "7d Impr.": st.column_config.NumberColumn(f"{min(7, _global_span_days)}d Impr.", format="%d"),
                        "Service / Industry Page": st.column_config.LinkColumn("Service Page Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button("Download Service Page Optimizations CSV", existing_services_df.to_csv(index=False).encode("utf-8"), file_name="connext_service_page_optimizations.csv", mime="text/csv", key="dl_ex_svcs", icon=":material/download:")

    with c_tab_p1:
        with st.container(border=True):
            st.markdown(f"#### :material/workspace_premium: Most Relevant Page 1 Pages for New Blogs & Pages ({len(f_page1_hubs)})")
            st.markdown(
                f"""<div class="cnxt-callout">
<strong>How to Use Page 1 Link Hubs:</strong> Every URL below is a live <code>connextglobal.com</code> page averaging <strong>Google Page 1 (Organic Position #1–#10)</strong> on real non-branded B2B queries during <strong>{html.escape(_gsc_win_lbl)}</strong>.
Link <strong>TO</strong> Commercial Targets from every new blog post, and add outbound links <strong>FROM</strong> Page 1 Editorial Hubs into newly published blogs and service pages to pass immediate ranking authority.
</div>""",
                unsafe_allow_html=True,
            )
            if f_page1_hubs.empty:
                st.info("No live Page 1 (#1–#10) Connext pages match your current Vertical or Keyword filter. Click **Reset Filters** above to view all Page 1 hubs.")
            else:
                # 1. Interactive Topic Matcher for Any New Blog or Landing Page
                st.markdown("##### :material/search: Instant Page 1 Internal Link Finder for a New Blog or Page")
                _gap_topics_list = truly_new_df["New Blog Topic to Write"].tolist() if not truly_new_df.empty else []
                _lm1, _lm2 = st.columns([1.3, 1.5])
                _pick_gap = _lm1.selectbox(
                    "Pick a New Blog Gap (or type your own below):",
                    ["Custom New Blog / Page Topic..."] + _gap_topics_list,
                    key="sel_p1_gap_pick",
                )
                _default_topic_txt = "" if _pick_gap == "Custom New Blog / Page Topic..." else _pick_gap
                _custom_topic_txt = _lm2.text_input(
                    "New Blog / Page Title or Target Keyword:",
                    value=_default_topic_txt,
                    placeholder="e.g., outsourced dental billing cost, nearshore python developers colombia",
                    key=make_stable_key("in_p1_topic", _pick_gap),
                )
                if _custom_topic_txt.strip():
                    _matched_p1 = match_page1_links_for_topic(_custom_topic_txt.strip(), page1_hubs_all_df, vertical_hint=active_vertical_name or "", top_n=10)
                    if not _matched_p1.empty:
                        st.caption(f"Top **{len(_matched_p1)}** most relevant Page 1 Connext pages for **`{_custom_topic_txt.strip()}`** (ranked by semantic match, vertical alignment & Page 1 authority):")
                        st.dataframe(
                            _matched_p1,
                            width="stretch",
                            hide_index=True,
                            key=make_stable_key("tbl_p1_match", _custom_topic_txt.strip()),
                            column_config={
                                "Match Score": st.column_config.ProgressColumn("Relevance", min_value=0, max_value=100, format="%d", help="0–100 topical + Page 1 authority match score for your new blog/page."),
                                "Page URL": st.column_config.LinkColumn("Page 1 Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                                "Link Role": st.column_config.TextColumn("Link Role", help="'Link TO' = point your new blog to this commercial page; 'Link FROM & TO' = edit this strong Page 1 blog to link into your new page."),
                                "Impressions": st.column_config.NumberColumn(f"{_global_span_days}d Impr.", format="%d"),
                                "Clicks": st.column_config.NumberColumn(f"{_global_span_days}d Clicks", format="%d"),
                            },
                        )
                        _md_snips = "\n".join(
                            f"- {r['Link Role']} ({r['Google Rank']}): {r['Markdown Snippet']}"
                            for _, r in _matched_p1.head(6).iterrows()
                        )
                        with st.expander("Copy-Paste Internal Link Snippets (Markdown & HTML)", expanded=False):
                            _sc1, _sc2 = st.columns(2)
                            _sc1.markdown("**Markdown Links**")
                            _render_code_safe(_sc1, _md_snips, language="markdown", wrap_lines=True)
                            _sc2.markdown("**HTML Anchor Tags**")
                            _render_code_safe(_sc2, "\n".join(_matched_p1["HTML Snippet"].head(6).tolist()), language="html", wrap_lines=True)

                st.markdown("---")
                st.markdown("##### :material/table_chart: Full Page 1 Internal Link Directory (Organic Position #1–#10)")
                _p1_f1, _p1_f2, _p1_f3 = st.columns([1.4, 0.9, 1.1])
                _p1_scope_lbls = {
                    "all": f"All Page 1 Pages ({len(f_page1_hubs)})",
                    "top3": f"Top 3 Authority Only — #1–#3 ({int((f_page1_hubs['Avg Rank'] <= 3.0).sum())})",
                    "comm": f"Commercial Targets Only — Link TO ({int(f_page1_hubs['Link Role'].str.startswith('Commercial').sum())})",
                    "edit": f"Editorial Hubs Only — Link FROM & TO ({int(f_page1_hubs['Link Role'].str.startswith('Editorial').sum())})",
                }
                if st.session_state.get("sel_p1_scope") not in _p1_scope_lbls:
                    st.session_state["sel_p1_scope"] = "all"
                _p1_scope = _p1_f1.selectbox(
                    "Filter Page 1 Scope:",
                    ["all", "top3", "comm", "edit"],
                    format_func=lambda k: _p1_scope_lbls.get(k, k),
                    key="sel_p1_scope",
                )
                _p1_min_imp = _p1_f2.number_input(f"Min {_global_span_days}d Impr.:", min_value=1, max_value=50000, value=10, step=10, key="num_p1_min_imp")
                _p1_search = _p1_f3.text_input("Search Page 1 URLs or Anchors:", placeholder="e.g., billing, colombia, -dental", key="in_p1_search")

                _vp1 = f_page1_hubs.copy()
                if _p1_scope == "top3":
                    _vp1 = _vp1[_vp1["Avg Rank"] <= 3.0]
                elif _p1_scope == "comm":
                    _vp1 = _vp1[_vp1["Link Role"].str.startswith("Commercial")]
                elif _p1_scope == "edit":
                    _vp1 = _vp1[_vp1["Link Role"].str.startswith("Editorial")]
                _vp1 = _vp1[_vp1["Impressions"] >= int(_p1_min_imp)]
                if _p1_search.strip():
                    _p_inc, _p_exc = _parse_search_terms(_p1_search)
                    _vp1 = _vp1[_vp1.apply(lambda r: _matches_search_terms(f"{r['Page URL']} {r['Suggested Anchor Text']} {r['Top Page 1 Queries']} {r['Vertical']}", _p_inc, _p_exc), axis=1)]

                _disp_p1 = _vp1.drop(columns=["_search_blob", "Avg Rank"], errors="ignore")
                st.caption(f"Showing **{len(_disp_p1):,}** of **{len(f_page1_hubs):,}** live Page 1 internal link hubs.")
                st.dataframe(
                    _disp_p1,
                    width="stretch",
                    hide_index=True,
                    key="tbl_p1_hubs",
                    column_config={
                        "Authority Score": st.column_config.ProgressColumn("Authority", min_value=0, max_value=100, format="%d", help="0–100 strength score based on Google Page 1 rank, impressions, clicks, and Page 1 query breadth."),
                        "Page URL": st.column_config.LinkColumn("Page 1 Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                        "Impressions": st.column_config.NumberColumn(f"{_global_span_days}d Impr.", format="%d"),
                        "Clicks": st.column_config.NumberColumn(f"{_global_span_days}d Clicks", format="%d"),
                        "CTR (%)": st.column_config.NumberColumn(f"{_global_span_days}d CTR", format="%.2f%%"),
                        "Page 1 Queries": st.column_config.NumberColumn("P1 Queries", format="%d", help="How many distinct B2B searches this URL currently ranks on Google Page 1 for."),
                        "Top Page 1 Queries": st.column_config.TextColumn("Top Page 1 Queries", width="medium"),
                    },
                )
                st.download_button(
                    "Download Page 1 Internal Link Hubs CSV",
                    _disp_p1.to_csv(index=False).encode("utf-8"),
                    file_name=f"connext_page1_internal_link_hubs_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    disabled=_disp_p1.empty,
                    key="dl_p1_hubs",
                    icon=":material/download:",
                )

    with c_tab3:
        with st.container(border=True):
            st.markdown(f"#### :material/link: Internal Linking — Blogs → Verified Service Pages ({len(internal_links_df)})")
            st.markdown(
                """<div class="cnxt-callout">
<strong>Authority Flow:</strong> Adding a contextual hyperlink inside a live blog post pointing to our commercial <strong>Target Service / Industry Page</strong> passes ranking strength to pages not yet in Top 3 and drives consultation clicks.
</div>""",
                unsafe_allow_html=True,
            )
            if internal_links_df.empty:
                st.info("No internal link additions needed under current filters.")
            else:
                _il_c1, _il_c2 = st.columns([1.4, 1.0])
                _tgt_opts = ["All Target Service Pages"] + sorted(internal_links_df["Target Service / Industry Page"].unique().tolist())
                _sel_il_tgt = _il_c1.selectbox(
                    "Filter by Target Service Page:",
                    _tgt_opts,
                    format_func=lambda u: u if u == "All Target Service Pages" else url_to_path(u),
                    key="sel_il_tgt",
                )
                _il_search = _il_c2.text_input("Search Source Blog or Anchor:", placeholder="e.g., billing, payroll", key="in_il_search")
                _view_il = internal_links_df.copy()
                if _sel_il_tgt != "All Target Service Pages":
                    _view_il = _view_il[_view_il["Target Service / Industry Page"] == _sel_il_tgt]
                if _il_search.strip():
                    _i_inc, _i_exc = _parse_search_terms(_il_search)
                    _view_il = _view_il[_view_il.apply(lambda r: _matches_search_terms(f"{r['Source Blog Post (Edit This Post)']} {r['Anchor Text to Add']} {r['Target Service / Industry Page']}", _i_inc, _i_exc), axis=1)]
                st.caption(f"Showing **{len(_view_il):,}** of **{len(internal_links_df):,}** internal link opportunities.")
                st.dataframe(
                    _view_il, width="stretch", hide_index=True, key="tbl_int_links",
                    column_config={
                        "Source 30d Impr.": st.column_config.NumberColumn(f"Source {min(30, _global_span_days)}d Impr.", format="%d"),
                        "Source Blog Post (Edit This Post)": st.column_config.LinkColumn("Source Blog Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                        "Target Service / Industry Page": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button("Download Internal Linking Plan CSV", _view_il.to_csv(index=False).encode("utf-8"), file_name="connext_internal_linking_plan.csv", mime="text/csv", disabled=_view_il.empty, key="dl_int_links", icon=":material/download:")

    with c_tab4:
        with st.container(border=True):
            st.markdown("#### :material/code: 1-Click Writer Brief & Webflow `FAQPage` JSON-LD Generator")
            if f_trends.empty:
                st.info("No surging topics available under current filters to build a Writer Brief. Click **Reset Filters** above.")
            else:
                sel_b = st.selectbox("Select Topic to Generate Writer Brief:", f_trends["topic"].tolist(), key="sel_brief")
                br = f_trends[f_trends["topic"] == sel_b].iloc[0]
                lt_b = "\n".join(f"  - `{q}`" for q in (br["long_tail_list"] or br["queries_list"]))
                is_new_post = not br["already_exists_in_sitemap"]
                if is_new_post or br["closest_existing_url"] != br["recommended_money_page"]:
                    link_line = f"- **Verified Commercial Service Page to Link To ({br['best_money_role']}):** `{br['recommended_money_page']}`"
                else:
                    link_line = "- **Internal Link Note:** This page *is* the primary commercial Service Page—add incoming links *from* blogs listed in the **Blog → Service Links** tab."
                bc1, bc2 = st.columns([1.1, 1])
                with bc1:
                    st.markdown(
                        f"""**Writer Brief: {br['topic'].title()}** ({br['sector']} • {br['funnel']})
- **Deliverable:** {'Write a New Blog Post (True Content Gap)' if is_new_post else 'Refresh Existing ' + br['closest_existing_role'] + ': `' + br['closest_existing_url'] + '`'}
- **Current Rank & Demand:** {br['google_rank_label']} • **{br['impressions_7d']:,}** {min(7, _global_span_days)}d impr. • **{br['clicks_7d']:,}** {min(7, _global_span_days)}d clicks
{link_line}
- **Exact Rising Searches to Answer (Use as H2s / FAQs):**
{lt_b}"""
                    )
                with bc2:
                    st.markdown("**Ready-to-Paste `FAQPage` JSON-LD Schema (For Webflow Custom Code)**")
                    _faq_code_str = build_faq_jsonld(br["topic"], br["queries_list"])
                    try:
                        st.code(_faq_code_str, language="html", wrap_lines=True)
                    except TypeError:
                        st.code(_faq_code_str, language="html")
                if gemini_secret_key:
                    st.markdown("---")
                    _wb_k = make_stable_key("gem_wb", _date_slice_sig, sel_b)
                    if st.button(f"Generate Full Gemini Writer Brief & Custom FAQ Copy ({sel_b})", icon=":material/auto_awesome:", type="primary", key=f"btn_{_wb_k}"):
                        with st.spinner(f"Drafting SEO/AEO writer brief for '{sel_b}'..."):
                            _wb_prompt = f"""You are Head of Content & AEO at Connext Global Solutions (US-focused co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Build a ready-to-assign SEO & AEO Writer Brief based ONLY on these real GSC metrics:
- Topic: {br['topic']} ({br['sector']} • {br['funnel']})
- Action: {'New Blog Post' if is_new_post else 'Refresh ' + br['closest_existing_role'] + ' (' + br['closest_existing_url'] + ')'}
- Current Rank & {min(7, _global_span_days)}d Demand: {br['google_rank_label']} | {br['impressions_7d']:,} impr. | {br['clicks_7d']:,} clicks
- Target Commercial Service Page to Link To: {br['recommended_money_page']}
- Exact Rising GSC Queries to Cover: {json.dumps((br['long_tail_list'] or br['queries_list'])[:10])}

Deliver:
1. **SEO Title (50–60 chars)** & **Meta Description (140–155 chars)**
2. **45-Word Citation-Ready Opening Block** (neutral, authoritative for Google AI Overviews)
3. **Structured H2/H3 Outline (6–8 headings)** integrating the exact GSC queries
4. **3 Custom FAQ Questions & Concise 2-Sentence Answers** tailored to Connext's co-management model
5. **Exact Internal Link Placement & Anchor Text** pointing to `{br['recommended_money_page']}`."""
                            _wb_txt, _wb_mod = query_gemini_deep_ai(_wb_prompt, gemini_secret_key, mode="balanced")
                            st.session_state[_wb_k] = (_wb_txt, _wb_mod)
                    if _wb_k in st.session_state:
                        _wb_txt, _wb_mod = st.session_state[_wb_k]
                        if _wb_txt:
                            st.success(f"Gemini Writer Brief generated via `{_wb_mod}` (cached 24h)")
                            st.markdown(_wb_txt)
                        else:
                            st.error(_wb_mod)

# ==============================================================================
# TAB 5: DEEP AI TOPICS, NEW WEEKLY LONG-TAIL QUERIES & AI OVERVIEW STRATEGIST
# ==============================================================================
elif active_module == "ai_topics":
    render_workspace_header(
        "ORGANIC RESEARCH / AI & AEO INTELLIGENCE",
        "AI Overview Topics & Weekly New Queries",
        "Isolate brand-new weekly long-tail questions (0 prior GSC history), diagnose Query Fan-Out gaps, and run live Google Search grounding via Gemini.",
        "Mines all non-branded B2B GSC queries to separate brand-new weekly long-tail prompts likely triggering Google AI Overviews & AI Mode from old recurring queries.",
        "0–100 AI Overview Likelihood Score, Query Fan-Out angle gaps, Zero-Click AIO risk flags, Live Google Search Grounding, and Semantic Noise Auditing.",
        "Keep 'Brand-New Only' active to exclude all old queries, filter by word count or Zero-Click risk, and launch the Gemini Studio below.",
    )
    render_plain_english_guide(
        "Brand-new, conversational buyer questions appearing on Google for the first time—the exact prompts that trigger <strong>Google AI Overviews</strong> and AI chat answers.",
        "<strong>AIO Score (0–100)</strong> = how likely Google shows an AI summary; <strong>Zero-Click Risk</strong> = people read the AI answer without clicking; <strong>Fan-Out Gaps</strong> = follow-up questions (cost, comparison, compliance) missing from your page.",
        "Pick a high-scoring group and open <strong>Gemini, Grounding &amp; AIO Studio</strong> to see whether Google AI cites Connext and copy a 45-word answer block.",
        role_tag="Content Strategy, AEO/SEO & Product Marketing",
    )

    with st.container(border=True):
        st.markdown("#### :material/filter_alt: New-Query Exclusion & AI Overview Filters")
        ai_f1, ai_f2, ai_f3 = st.columns([1.2, 1.8, 1.3])
        ai_win_label = ai_f1.selectbox(
            "New-Query Window:",
            ["Last 7 Days (Weekly)", "Last 14 Days", "Last 3 Days (Fresh)"],
            index=0,
            key="sel_ai_win",
            help="Queries appearing inside this window are compared against every earlier day in your GSC history.",
        )
        ai_win_days = 7 if "7 Days" in ai_win_label else (14 if "14 Days" in ai_win_label else 3)

        ai_novelty_mode = ai_f2.selectbox(
            "Old-Query Exclusion Mode:",
            [
                "Brand-New Only — Exclude All Old Queries (0 Prior Impr.)",
                "Brand-New + Weekly Breakouts (Exclude Steady Old Queries)",
                "All AI-Likely Queries (Include Established)",
            ],
            index=0,
            key="sel_ai_novelty",
            help="Strict 'Brand-New Only' hides every query that had impressions in earlier GSC history so you only see new weekly discoveries.",
        )
        ai_pattern_filter = ai_f3.selectbox(
            "AI Prompt / Question Pattern:",
            [
                "All AI Patterns",
                "Direct Question",
                "Comparison / Best-Of",
                "Pricing, Cost & ROI",
                "Process & Compliance",
                "Conversational Long-Tail",
            ],
            index=0,
            key="sel_ai_pattern",
        )

        ai_f4, ai_f5, ai_f6, ai_f7 = st.columns([1.0, 1.0, 1.1, 1.2])
        ai_min_words = ai_f4.slider("Min Words (Long-Tail):", 1, 10, 4, key="sl_ai_words")
        ai_min_score = ai_f5.slider("Min AIO Likelihood Score:", 0, 90, 35, 5, key="sl_ai_score")
        _ai_is_all_mode = ai_novelty_mode.startswith("All AI-Likely")
        ai_max_prior = ai_f6.number_input(
            "Max Prior History Impr.:",
            min_value=0,
            max_value=1000000,
            value=0 if ai_novelty_mode.startswith("Brand-New Only") else (30 if "Breakouts" in ai_novelty_mode else 1000000),
            step=5,
            disabled=_ai_is_all_mode,
            key=make_stable_key("num_ai_prior", ai_novelty_mode),
            help="Set to 0 to exclude ALL old queries that appeared before this window (automatically unlimited in 'All AI-Likely' mode).",
        )
        ai_extra_exclude = ai_f7.text_input(
            "Exclude Extra Old Terms:",
            placeholder="e.g., definition, glossary",
            key="in_ai_excl",
            help="Comma or pipe-separated terms to hide strictly inside this AI Topics tab.",
        )

        _eff_req_ai_win = min(int(ai_win_days), int(_global_span_days))
        if _eff_req_ai_win == _ai_default_win:
            ai_base_df, ai_meta = ai_weekly_all_df, ai_weekly_meta
        else:
            _aiw_cache = _pc.setdefault("ai_win_cache", {})
            _aiw_sig = (_date_slice_sig, sitemap_content_hash, _eff_req_ai_win)
            if _aiw_sig in _aiw_cache:
                ai_base_df, ai_meta = _aiw_cache[_aiw_sig]
            else:
                _ai_custom_src = raw_df_upto_end
                ai_base_df, ai_meta = analyze_ai_overview_and_new_queries(_ai_custom_src, tuple(sorted(live_set)), new_window_days=_eff_req_ai_win)
                _aiw_cache[_aiw_sig] = (ai_base_df, ai_meta)
        ai_eff_days = int(ai_meta.get("eff_win") or ai_win_days)
        _synth_cnt = int(ai_base_df["is_synthetic_prompt"].sum()) if (not ai_base_df.empty and "is_synthetic_prompt" in ai_base_df.columns) else 0
        ai_c1, ai_c2 = st.columns([1.5, 1.5])
        hide_synthetic_prompts = ai_c1.checkbox(
            f"Hide Synthetic Bot / Persona Prompts ({_synth_cnt} detected — e.g., 'about me:', 25+ words)",
            value=True,
            key="chk_ai_synth",
            help="Filters out automated GEO/AEO persona-testing prompts leaking into GSC so only real human buyer queries appear.",
        )
        only_zero_click_aio = ai_c2.checkbox(
            "Zero-Click / Low-CTR AI Overview Risk Only (Rank #1–#12 & CTR < 2%)",
            value=False,
            key="chk_ai_zc",
            help="Isolates Page 1–2 queries with >= 10 impressions and < 2% CTR where Google AI Overviews are likely absorbing clicks.",
        )
        st.caption(
            f"Comparing **{ai_meta['new_start']} – {ai_meta['new_end']}** against **{ai_meta['prior_days']} prior days** • "
            f"**{ai_meta['brand_new_count']:,}** brand-new B2B queries out of **{ai_meta['total_recent_queries']:,}** active queries."
        )

    f_ai = ai_base_df.copy()
    if not f_ai.empty:
        if active_vertical_name:
            f_ai = f_ai[f_ai["vertical"] == active_vertical_name]
        if sel_funnel != "All Funnel Stages":
            f_ai = f_ai[f_ai["funnel"] == sel_funnel]
        if inc_search or exc_search:
            f_ai = f_ai[
                f_ai.apply(
                    lambda r: _matches_search_terms(f"{r.get('query', '')} {r.get('top_page', '')}", inc_search, exc_search),
                    axis=1,
                )
            ]
        if ai_novelty_mode.startswith("Brand-New Only"):
            f_ai = f_ai[f_ai["prior_impr"] <= int(ai_max_prior)]
        elif "Breakouts" in ai_novelty_mode:
            f_ai = f_ai[(f_ai["novelty"].isin(["Brand-New (0 Prior)", "Weekly Breakout"])) & (f_ai["prior_impr"] <= int(ai_max_prior))]
        elif not _ai_is_all_mode:
            f_ai = f_ai[f_ai["prior_impr"] <= int(ai_max_prior)]

        if ai_pattern_filter != "All AI Patterns":
            f_ai = f_ai[f_ai["ai_pattern"] == ai_pattern_filter]
        f_ai = f_ai[(f_ai["word_count"] >= ai_min_words) & (f_ai["aio_score"] >= ai_min_score)]
        if hide_synthetic_prompts and "is_synthetic_prompt" in f_ai.columns:
            f_ai = f_ai[~f_ai["is_synthetic_prompt"]]
        if only_zero_click_aio:
            f_ai = f_ai[f_ai["is_zero_click_aio"]]
        if ai_extra_exclude.strip():
            ex_pat_ai = compile_safe_pipe_regex(ai_extra_exclude)
            if ex_pat_ai:
                f_ai = f_ai[~f_ai["query"].apply(lambda q: bool(ex_pat_ai.search(q)))]
        f_ai = f_ai.reset_index(drop=True)

    _ai_grp_sig = (
        _date_slice_sig, sitemap_content_hash, active_vertical_name, sel_funnel, search_box.strip(),
        int(ai_win_days), ai_novelty_mode, ai_pattern_filter, int(ai_min_words), int(ai_min_score),
        int(ai_max_prior), ai_extra_exclude.strip(), bool(hide_synthetic_prompts), bool(only_zero_click_aio),
    )
    if _pc.get("ai_grp_sig") == _ai_grp_sig and "ai_grp_bundle" in _pc:
        ai_groups_df, ai_clustered_q_df = _pc["ai_grp_bundle"]
    else:
        ai_groups_df, ai_clustered_q_df = cluster_ai_topics_weekly(f_ai, live_set, live_df, live_vec, live_mat, distance_threshold=0.60)
        _pc["ai_grp_sig"] = _ai_grp_sig
        _pc["ai_grp_bundle"] = (ai_groups_df, ai_clustered_q_df)

    _ai_impr_tot = int(f_ai["recent_impr"].sum()) if not f_ai.empty else 0
    _ai_zc_tot = int(f_ai["is_zero_click_aio"].sum()) if not f_ai.empty else 0
    render_kpi_strip([
        {"label": "Filtered AI / New Queries", "value": f"{len(f_ai):,}", "pill": f"{ai_eff_days}D WINDOW", "tone": "ai", "sub": f"{ai_meta['new_start']} – {ai_meta['new_end']} ({ai_meta['brand_new_count']:,} brand-new)"},
        {"label": f"{ai_eff_days}d AI Topic Groups", "value": f"{len(ai_groups_df):,}", "pill": "CLUSTERED", "tone": "blue", "sub": "Grouped buyer prompts & questions"},
        {"label": f"{ai_eff_days}d AI Query Impressions", "value": f"{_ai_impr_tot:,}", "pill": "REAL GSC", "tone": "ok", "sub": f"Compared vs. {ai_meta['prior_days']} prior days"},
        {"label": "Zero-Click AIO Risk", "value": f"{_ai_zc_tot:,}", "pill": "CTR < 2%", "tone": "red" if _ai_zc_tot > 0 else "ok", "sub": "Rank #1–12 queries losing clicks to AIO"},
    ])

    ai_findings, ai_ctx = build_ai_topics_insights(f_ai, ai_groups_df, ai_meta, ai_eff_days)
    render_ai_insights_panel("ai_topics", f"AI Overview & New-Query Findings ({ai_eff_days}d • {ai_meta['new_start']} – {ai_meta['new_end']})", ai_findings, ai_ctx, gemini_secret_key, auto_run_gemini_insights)

    if f_ai.empty:
        st.info("No queries match those exact AI filters. Try lowering **Min Words** to `3`, lowering **Min AIO Likelihood Score** to `20`, or switching **Old-Query Exclusion Mode** to **Brand-New + Weekly Breakouts**.")
    else:
        ai_t1, ai_t2, ai_t3 = st.tabs([
            f":material/hub: AI Topic Groups & Fan-Out ({len(ai_groups_df)})",
            f":material/manage_search: New Long-Tail Queries ({len(f_ai):,})",
            ":material/auto_awesome: Gemini, Grounding & AIO Studio",
        ])

        with ai_t1:
            ai_ch1, ai_ch2 = st.columns([1.3, 1])
            with ai_ch1:
                with st.container(border=True):
                    st.markdown(f"#### :material/bar_chart: Top {ai_eff_days}-Day AI Topic Groups by Impressions")
                    top_ai_g = ai_groups_df.sort_values("Recent Impr.", ascending=False).head(10).copy()
                    _seen_st: dict[str, int] = {}
                    _uniq_st = []
                    for _s_raw in top_ai_g["AI Topic Group"].tolist():
                        _base_st = trunc_text(_s_raw, 36)
                        _cnt_st = _seen_st.get(_base_st, 0) + 1
                        _seen_st[_base_st] = _cnt_st
                        _uniq_st.append(_base_st if _cnt_st == 1 else f"{trunc_text(_s_raw, 31)} ({_cnt_st})")
                    top_ai_g["short_topic"] = _uniq_st
                    top_ai_g["q_lbl"] = top_ai_g["Brand-New Queries"].apply(lambda n: f"{n} new Q" if int(n) == 1 else f"{n} new Qs")
                    fig_aig = px.bar(
                        top_ai_g,
                        x="Recent Impr.",
                        y="short_topic",
                        orientation="h",
                        color="Funnel",
                        text="q_lbl",
                        custom_data=["AI Topic Group", "Brand-New Queries", "Avg AIO Score", "Avg Rank"],
                        color_discrete_map={"BOFU — Ready to Buy": CNXT_COLORS["sun"], "MOFU — Evaluating": CNXT_COLORS["blue"], "TOFU — Awareness": CNXT_COLORS["teal"]},
                        labels={"Recent Impr.": f"{ai_eff_days}d Impressions", "short_topic": "", "Funnel": ""},
                    )
                    fig_aig.update_traces(
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate="<b>%{customdata[0]}</b><br>Impressions: <b>%{x:,}</b><br>Brand-New Queries: <b>%{customdata[1]}</b><br>Avg AIO Score: <b>%{customdata[2]}/100</b><br>Rank: %{customdata[3]}<extra></extra>",
                    )
                    _max_aig = float(top_ai_g["Recent Impr."].max()) if not top_ai_g.empty else 10.0
                    fig_aig.update_layout(margin=dict(l=5, r=80, t=8, b=48), yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, max(_max_aig, 1.0) * 1.32]))
                    st.plotly_chart(style_plotly_light(fig_aig, height=345, legend_bottom=True), width="stretch")

            with ai_ch2:
                with st.container(border=True):
                    st.markdown(f"#### :material/category: New {ai_eff_days}-Day Queries by AI Pattern")
                    pat_agg = f_ai.groupby("ai_pattern", as_index=False).agg(queries=("query", "count"), impr=("recent_impr", "sum")).sort_values("queries", ascending=True)
                    fig_aip = px.bar(
                        pat_agg, x="queries", y="ai_pattern", orientation="h", text="impr",
                        color_discrete_sequence=[CNXT_COLORS["twilight"]],
                        labels={"queries": "Unique Queries", "ai_pattern": ""},
                    )
                    fig_aip.update_traces(texttemplate="%{text:,} impr.", textposition="outside", cliponaxis=False)
                    _max_aip = float(pat_agg["queries"].max()) if not pat_agg.empty else 10.0
                    fig_aip.update_layout(margin=dict(l=5, r=85, t=8, b=48), xaxis=dict(range=[0, max(_max_aip, 1.0) * 1.32]))
                    st.plotly_chart(style_plotly_light(fig_aip, height=345), width="stretch")

            with st.container(border=True):
                st.markdown(f"#### :material/workspaces: {ai_eff_days}-Day AI Topic Groups & Query Fan-Out Coverage ({len(ai_groups_df)})")
                display_ai_groups = ai_groups_df.drop(columns=["_queries_list", "_top_page"], errors="ignore")
                st.dataframe(
                    display_ai_groups,
                    width="stretch",
                    hide_index=True,
                    key="tbl_ai_groups",
                    column_config={
                        "Avg AIO Score": st.column_config.ProgressColumn("AIO Score", min_value=0, max_value=100, format="%d", help="0–100 likelihood that Google shows an AI Overview summary for these questions."),
                        "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%", help="Clicks divided by impressions. Very low CTR on Page 1 signals Google's AI box may be absorbing clicks."),
                        "Zero-Click Risk": st.column_config.NumberColumn("Zero-Click Risk", help="Count of Page 1–2 queries with <2% CTR where adding a concise 45-word answer block helps win AI citations."),
                        "Missing Fan-Out Gaps": st.column_config.TextColumn("Missing Fan-Out Gaps", help="Follow-up buyer angles (Cost, Comparison, Compliance, Direct Q&A) to add as H2 sections."),
                        "Top New Prompts & Questions": st.column_config.TextColumn("Top New Prompts & Questions", width="large"),
                        "Closest Existing URL": st.column_config.LinkColumn("Existing Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                        "Target Service Page": st.column_config.LinkColumn("Target Service Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button(
                    "Download Weekly AI Topic Groups CSV",
                    display_ai_groups.to_csv(index=False).encode("utf-8"),
                    file_name=f"connext_weekly_ai_topic_groups_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    key="dl_ai_groups",
                    icon=":material/download:",
                )

        with ai_t2:
            with st.container(border=True):
                st.markdown(f"#### :material/manage_search: Brand-New Long-Tail Keywords & Questions Explorer ({len(f_ai):,})")
                q_cols_ai = [
                    "query", "novelty", "first_seen", "prior_impr", "word_count", "aio_score",
                    "ai_pattern", "aio_signals", "vertical", "funnel", "recent_impr",
                    "recent_clicks", "ctr_%", "rank_label", "rec_ai_format", "top_page",
                ]
                st.dataframe(
                    f_ai[q_cols_ai],
                    width="stretch",
                    hide_index=True,
                    key="tbl_ai_queries",
                    column_config={
                        "query": st.column_config.TextColumn("New Long-Tail Query / Question", width="large"),
                        "novelty": "Novelty",
                        "first_seen": "First Seen",
                        "prior_impr": st.column_config.NumberColumn("Prior Impr."),
                        "word_count": st.column_config.NumberColumn("Words"),
                        "aio_score": st.column_config.ProgressColumn("AIO Score", min_value=0, max_value=100, format="%d"),
                        "ai_pattern": "AI Pattern",
                        "aio_signals": "Why AI Overview Likely",
                        "vertical": "Vertical",
                        "funnel": "Funnel",
                        "recent_impr": st.column_config.NumberColumn(f"{ai_eff_days}d Impr."),
                        "recent_clicks": st.column_config.NumberColumn(f"{ai_eff_days}d Clicks"),
                        "ctr_%": st.column_config.NumberColumn("CTR", format="%.2f%%"),
                        "rank_label": "Google Rank",
                        "rec_ai_format": "Best AI Content Format",
                        "top_page": st.column_config.LinkColumn("Ranking Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )
                st.download_button(
                    "Download Filtered New AI Queries CSV",
                    f_ai[q_cols_ai].to_csv(index=False).encode("utf-8"),
                    file_name=f"connext_new_weekly_ai_queries_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv",
                    mime="text/csv",
                    key="dl_ai_queries",
                    icon=":material/download:",
                )

        with ai_t3:
            with st.container(border=True):
                st.markdown("#### :material/psychology: Deep AI Overview Strategist & Query Fan-Out Studio")
                sel_ai_topic = st.selectbox("Select Weekly AI Topic Group to Strategize:", ai_groups_df["AI Topic Group"].tolist(), key="sel_ai_studio_topic")
                ag_row = ai_groups_df[ai_groups_df["AI Topic Group"] == sel_ai_topic].iloc[0]
                ag_qs_list = ag_row["_queries_list"]

                st_c1, st_c2 = st.columns([1.25, 1])
                with st_c1:
                    st.markdown(
                        build_local_aeo_blueprint(
                            sel_ai_topic,
                            ag_row["Vertical"],
                            ag_row["Funnel"],
                            ag_qs_list,
                            ag_row["Target Service Page"],
                            ag_row["Missing Fan-Out Gaps"],
                        )
                    )
                with st_c2:
                    st.markdown("**Ready-to-Paste `FAQPage` JSON-LD (From Real Weekly Questions)**")
                    _ai_faq_s = build_faq_jsonld(sel_ai_topic, ag_qs_list)
                    try:
                        st.code(_ai_faq_s, language="html", wrap_lines=True)
                    except TypeError:
                        st.code(_ai_faq_s, language="html")

            with st.container(border=True):
                st.markdown("#### :material/auto_awesome: Deep Gemini AI Studio (Grounding, Fan-Out & Semantic Audit)")
                gem_col1, gem_col2 = st.columns([1.8, 1.2])
                if gemini_secret_key:
                    active_gemini_key = gemini_secret_key
                    gem_col1.caption(f"Google AI Studio API connected via `{gemini_secret_source}` (on-demand only — runs when you click a button, cached 24h).")
                else:
                    active_gemini_key = gem_col1.text_input(
                        "Optional Gemini API Key (or add `GEMINI_API_KEY` in Streamlit Secrets):",
                        type="password",
                        placeholder="Paste AI Studio Gemini key to unlock deep AI copy generation...",
                        key="in_gemini_key_ai",
                    )
                gem_mode_lbl = gem_col2.selectbox(
                    "Gemini Model Mode:",
                    ["Balanced (Gemini 4 Hydrogen / 3.8 Flash)", "Fast / High-Volume (Gemini 3.5 Flash-Lite)"],
                    index=0,
                    key="sel_gem_mode",
                )
                gem_mode_val = "fast" if "Fast" in gem_mode_lbl else "balanced"

                _ai_topic_state_k = make_stable_key("gem_topic_out", _ai_grp_sig, sel_ai_topic)
                _ai_wk_state_k = make_stable_key("gem_weekly_out", _ai_grp_sig)
                _ai_ground_state_k = make_stable_key("gem_ground_out", sel_ai_topic)
                _ai_sem_state_k = make_stable_key("gem_sem_audit", _ai_grp_sig)

                gem_btn_col1, gem_btn_col2, gem_btn_col3, gem_btn_col4 = st.columns([1.2, 1.2, 1.3, 1.2])
                if gem_btn_col1.button("Generate AI Strategy & Copy", icon=":material/auto_awesome:", type="primary", disabled=not bool(active_gemini_key.strip()), key="btn_gem_topic", width="stretch"):
                    with st.spinner(f"Running Deep Gemini AI Strategist on '{sel_ai_topic}'..."):
                        topic_prompt = f"""You are a Senior B2B AEO (Answer Engine Optimization) & SEO Strategist for Connext Global Solutions (a US-focused co-managed offshore/nearshore staffing & BPO partner with operations in the Philippines, Colombia, Mexico, and India).

We just detected a NEW weekly AI-likely search topic group directly from Connext's Google Search Console:
- Topic Group: {sel_ai_topic}
- Vertical: {ag_row['Vertical']}
- Buyer Funnel: {ag_row['Funnel']}
- Real GSC New/Long-Tail Queries ({ai_eff_days}d): {json.dumps(ag_qs_list[:12])}
- Recent Impressions / Clicks / Avg Rank: {ag_row['Recent Impr.']:,} impr. | {ag_row['Recent Clicks']:,} clicks | {ag_row['Avg Rank']}
- Current Coverage: {ag_row['Coverage']} ({ag_row['Closest Existing URL']})
- Verified Target Commercial Service Page: {ag_row['Target Service Page']}
- Missing Query Fan-Out Angles: {ag_row['Missing Fan-Out Gaps']}

Deliver a crisp, executive-ready AEO execution plan:
1. **Why Buyers Are Asking This Right Now (2 bullets):** Commercial intent & pain points behind these new queries.
2. **45-Word Citation-Ready AI Overview Answer Block:** Factual, neutral, authoritative answer designed to be quoted directly by Google AI Overviews, AI Mode, ChatGPT, and Perplexity (no marketing fluff).
3. **Query Fan-Out H2/H3 Outline (6–8 headings):** Combine the real GSC questions above with the highest-value missing follow-up questions Google AI Mode fans out to.
4. **3 Ready-to-Publish Q&As:** Direct 2–3 sentence answers tailored to Connext's co-management model.
5. **Internal Linking & Conversion Hook:** Exact anchor text and CTA placement linking to `{ag_row['Target Service Page']}`."""
                        g_txt, g_mod = query_gemini_deep_ai(topic_prompt, active_gemini_key, mode=gem_mode_val)
                        st.session_state[_ai_topic_state_k] = (sel_ai_topic, g_txt, g_mod)

                if gem_btn_col2.button("Weekly Top-10 AI Roadmap", icon=":material/map:", disabled=not bool(active_gemini_key.strip()), key="btn_gem_weekly", width="stretch"):
                    with st.spinner("Synthesizing weekly AI editorial & AEO roadmap across your top 10 new topic groups..."):
                        top10_payload = ai_groups_df.head(10)[
                            ["AI Topic Group", "Vertical", "Funnel", "Brand-New Queries", "Recent Impr.", "Avg AIO Score", "Avg Rank", "Coverage", "Top New Prompts & Questions", "Target Service Page"]
                        ].to_dict(orient="records")
                        weekly_prompt = f"""You are Head of SEO & Generative Engine Optimization (GEO/AEO) for Connext Global Solutions.
Review these TOP 10 NEW weekly AI-likely search topic groups pulled directly from Connext's Google Search Console ({ai_meta['new_start']} – {ai_meta['new_end']}, old recurring queries excluded):
{json.dumps(top10_payload, indent=2)}

Create a concise Weekly AI Topics Action Brief for Connext's Content & Paid Search teams:
1. **Top 3 Emerging AI Buyer Themes This Week** (what changed and which verticals are accelerating).
2. **Weekly Publishing Queue (Top 5 Priority Pieces):** For each piece, specify Exact Working Title, Target Format (New AEO Guide / Blog Refresh / Comparison Table), Primary New Long-Tail Keyword, and Verified Target Service Page to link to.
3. **5 Predicted Next-Week Long-Tail Follow-Up Questions** buyers will ask in Google AI Mode next based on these signals."""
                        w_txt, w_mod = query_gemini_deep_ai(weekly_prompt, active_gemini_key, mode=gem_mode_val)
                        st.session_state[_ai_wk_state_k] = (w_txt, w_mod)

                if gem_btn_col3.button("Live Google Search Grounding", icon=":material/travel_explore:", disabled=not bool(active_gemini_key.strip()), key="btn_gem_ground", width="stretch", help="Runs Gemini with live Google Search Grounding to reveal exact webSearchQueries (real Query Fan-Out) and verified cited sources."):
                    with st.spinner(f"Running Live Google Search Grounding via Gemini for '{sel_ai_topic}'..."):
                        st.session_state[_ai_ground_state_k] = query_gemini_grounded_aio(sel_ai_topic, active_gemini_key)

                if gem_btn_col4.button("AI Semantic Noise Audit (Top 40)", icon=":material/fact_check:", disabled=not bool(active_gemini_key.strip()), key="btn_gem_sem_audit", width="stretch", help="Uses Gemini 3.5 Flash-Lite structured JSON to catch hidden job-seeker noise and classify true B2B buyer intent across your top 40 filtered new queries."):
                    with st.spinner("Running Gemini 3.5 Flash-Lite semantic audit on top 40 new weekly queries..."):
                        aud_df, aud_msg = ai_classify_weekly_queries_json(tuple(f_ai["query"].head(40).tolist()), active_gemini_key)
                        st.session_state[_ai_sem_state_k] = (aud_df, aud_msg)

                if _ai_ground_state_k in st.session_state:
                    gr = st.session_state[_ai_ground_state_k]
                    if "error" in gr:
                        st.error(gr["error"])
                    else:
                        cite_badge = "Connext Cited!" if gr.get("connext_cited") else "Connext Not Cited Yet"
                        st.success(f"Live Google-Grounded AI Answer for `{gr['query']}` via `{gr['model']}` — **{cite_badge}**")
                        st.markdown(f"<div class='cnxt-callout'><strong>Grounded AI Answer:</strong><br/>{html.escape(gr['answer'])}</div>", unsafe_allow_html=True)
                        gr_c1, gr_c2 = st.columns([1, 1.4])
                        with gr_c1:
                            st.markdown("**Real Google Search Fan-Out Queries Executed (`webSearchQueries`)**")
                            if gr.get("fanout_queries"):
                                st.code("\n".join(gr["fanout_queries"]), language="text")
                            else:
                                st.caption("Model answered directly without additional sub-queries.")
                        with gr_c2:
                            st.markdown("**Verified Grounded Web Sources Cited (`groundingChunks`)**")
                            if gr.get("sources"):
                                st.dataframe(
                                    pd.DataFrame(gr["sources"]),
                                    width="stretch",
                                    hide_index=True,
                                    key="tbl_gem_ground_src",
                                    column_config={"Source Link": st.column_config.LinkColumn("Open Cited Source", display_text="Open Source ↗")},
                                )
                            else:
                                st.caption("No external web chunks returned.")

                if _ai_sem_state_k in st.session_state:
                    aud_df, aud_msg_s = st.session_state[_ai_sem_state_k]
                    if aud_df.empty:
                        st.error(aud_msg_s)
                    else:
                        st.success(aud_msg_s)
                        hidden_noise_cnt = int((aud_df["AI B2B Verdict"] == "Hidden Noise / Job-Seeker").sum())
                        st.caption(f"Found **{hidden_noise_cnt}** hidden non-B2B / job-seeker queries that slipped past regexes.")
                        st.dataframe(aud_df, width="stretch", hide_index=True, key="tbl_gem_sem_audit")
                        st.download_button(
                            "Download AI Semantic Audit CSV",
                            aud_df.to_csv(index=False).encode("utf-8"),
                            file_name="connext_ai_semantic_query_audit.csv",
                            mime="text/csv",
                            key="dl_gem_sem_audit",
                            icon=":material/download:",
                        )

                if _ai_topic_state_k in st.session_state:
                    gt_topic, gt_txt, gt_mod = st.session_state[_ai_topic_state_k]
                    if gt_txt:
                        st.success(f"Deep AI Strategy generated for `{gt_topic}` ({gt_mod})")
                        st.markdown(gt_txt)
                    else:
                        st.error(gt_mod)

                if _ai_wk_state_k in st.session_state:
                    gw_txt, gw_mod = st.session_state[_ai_wk_state_k]
                    if gw_txt:
                        st.success(f"Weekly AI Topics Roadmap generated ({gw_mod})")
                        st.markdown(gw_txt)
                    else:
                        st.error(gw_mod)

            with st.container(border=True):
                st.markdown("#### :material/fact_check: Optional: Verify Brand-New Weekly Questions in Live US Google AI Overviews")
                if has_serpapi_secret:
                    top_new_verify_qs = f_ai["query"].head(5).tolist()
                    st.caption(f"Button-triggered only (cached 7 days). Checks top **{len(top_new_verify_qs)}** filtered new queries on live US Google to confirm whether an AI Overview triggers and if `connextglobal.com` is cited.")
                    if top_new_verify_qs:
                        _aio_q_chips = " ".join(f'<span class="cnxt-chip cnxt-chip-ai">{html.escape(q)}</span>' for q in top_new_verify_qs)
                        st.markdown(
                            f'<div class="cnxt-callout" style="padding:9px 13px;"><strong>Queued for Live AIO Check ({len(top_new_verify_qs)}):</strong><div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">{_aio_q_chips}</div></div>',
                            unsafe_allow_html=True,
                        )
                    v_c1, v_c2 = st.columns([2, 1])
                    if v_c1.button(f"Verify Top {len(top_new_verify_qs)} New Queries in Live Google AI Overviews ({len(top_new_verify_qs)} credits)", type="primary", icon=":material/fact_check:", disabled=not bool(top_new_verify_qs), key="btn_verify_aio", width="stretch"):
                        with st.spinner("Checking live US Google AI Overviews..."):
                            v_df, v_msg = verify_live_ai_overviews_serpapi(str(st.secrets["serpapi"]["api_key"]).strip(), tuple(top_new_verify_qs))
                            st.session_state["live_aio_verify_df"] = v_df
                            st.session_state["live_aio_verify_msg"] = v_msg
                    if v_c2.button("Clear 7d AIO Cache", icon=":material/delete_sweep:", key="btn_clr_aio_v", width="stretch"):
                        verify_live_ai_overviews_serpapi.clear()
                        st.session_state.pop("live_aio_verify_df", None)
                        st.session_state.pop("live_aio_verify_msg", None)
                        st.rerun()
                    if "live_aio_verify_msg" in st.session_state:
                        if str(st.session_state["live_aio_verify_msg"]).startswith("SerpApi Error"):
                            st.error(st.session_state["live_aio_verify_msg"])
                        else:
                            st.success(st.session_state["live_aio_verify_msg"])
                    if "live_aio_verify_df" in st.session_state and not st.session_state["live_aio_verify_df"].empty:
                        st.dataframe(st.session_state["live_aio_verify_df"], width="stretch", hide_index=True, key="tbl_live_aio_v")
                        st.download_button(
                            "Download Live AIO Verification CSV",
                            st.session_state["live_aio_verify_df"].to_csv(index=False).encode("utf-8"),
                            file_name="connext_live_aio_verification.csv",
                            mime="text/csv",
                            icon=":material/download:",
                            key="dl_live_aio_v",
                        )
                else:
                    st.caption("Optional: Add `[serpapi] api_key` in Streamlit Secrets to live-verify whether Google AI Overviews trigger and cite Connext for your new weekly questions.")

# ==============================================================================
# TAB 6: DEDICATED COMPETITOR US GOOGLE ADS TRANSPARENCY TAB (ALL 12 RIVALS)
# ==============================================================================
elif active_module == "comp_ads":
    render_workspace_header(
        "COMPETITIVE INTEL / PAID SEARCH",
        "Competitor US Google Ads Transparency",
        "Direct US Google Ads Transparency Center directory for all 12 tracked BPO rivals plus on-demand US ad auction checks.",
        "Dedicated view of all 12 Connext BPO competitors in Google Ads Transparency Center (US Region).",
        "Instant 1-click US Ads Transparency links ($0) plus optional button-triggered US Transparency & Live Auction scan via SerpApi (cached 7d).",
        "Inspect rival US Search, Display, and YouTube creatives, compare messaging angles, and spot which competitors bid on Connext's BOFU keywords.",
    )
    render_plain_english_guide(
        "Direct links to see every active US ad run by Connext's 12 BPO competitors across <strong>Google, LinkedIn, and Meta</strong>—plus an optional automated live auction scan.",
        "Section 1 links are <strong>100% free ($0)</strong> and open live ad libraries in your browser. Section 2 uses SerpApi credits only when you click Run (results stay cached 7 days).",
        "Click any rival's <strong>Google / LinkedIn / Meta Ads ↗</strong> link to review their offers and headlines, then counter their positioning in Connext's Paid Search campaigns.",
        role_tag="Paid Media, Sales Enablement & Leadership",
    )

    _us_t_df = st.session_state.get("us_trans_df", pd.DataFrame())
    _us_p_df = st.session_state.get("us_paid_df", pd.DataFrame())
    _active_us_adv = int((_us_t_df["Active US Creatives"] > 0).sum()) if not _us_t_df.empty else 0
    _rival_auc_cnt = int((_us_p_df["Tracked 12 Rival?"] == "Yes (Tracked Rival)").sum()) if not _us_p_df.empty else 0
    render_kpi_strip([
        {"label": "Tracked BPO Rivals", "icon": "globe", "value": f"{len(COMPETITORS_REGISTRY)}", "pill": "US REGION", "tone": "blue", "sub": "Google, LinkedIn & Meta Ad Libraries"},
        {"label": "Active US Search Rivals", "icon": "megaphone", "value": f"{_active_us_adv} / 12" if not _us_t_df.empty else "On-Demand", "pill": "TRANSPARENCY", "tone": "warn" if _active_us_adv > 0 else "blue", "sub": "Run scan below to count active creatives"},
        {"label": "Live Rival Auction Hits", "icon": "target", "value": f"{_rival_auc_cnt:,}" if not _us_p_df.empty else "On-Demand", "pill": "BOFU SERP", "tone": "red" if _rival_auc_cnt > 0 else "ok", "sub": "Tracked rivals bidding on BOFU keywords"},
        {"label": "SerpApi Connector", "icon": "zap", "value": "Ready" if has_serpapi_secret else "Manual $0", "pill": "7D CACHE", "tone": "ok" if has_serpapi_secret else "blue", "sub": "Never runs automatically on load"},
    ])

    ca_findings, ca_ctx = build_comp_ads_insights(_us_t_df, _us_p_df, trends_df, all_queries_df)
    render_ai_insights_panel("comp_ads", "Competitor US Paid Search Findings", ca_findings, ca_ctx, gemini_secret_key, auto_run_gemini_insights)

    with st.container(border=True):
        st.markdown("#### :material/public: 1. Direct Multi-Channel US Ad Library Directory ($0 Free)")
        st.caption("All 12 tracked BPO rivals — inspect live US Google Search/Display/YouTube creatives, B2B LinkedIn ads (last 30d), and Meta ads with zero API credits.")
        _rival_focus_map = {
            "Solvo": "LATAM Nearshore Staffing",
            "Genius": "Global Recruiting / Headhunting",
            "Microsourcing": "Philippines Offshore BPO",
            "Emapta": "Dedicated Offshore Teams",
            "Outsourced": "Philippines Remote Staffing",
            "OP360": "CX, Back Office & Healthcare BPO",
            "Lean Solutions": "Nearshore Logistics & BPO",
            "TaskUs": "Enterprise CX & AI Ops",
            "TOA Global": "Accounting & Finance BPO",
            "Cloudstaff": "Philippines Managed Staffing",
            "Near": "LATAM Nearshore Recruiting",
            "BairesDev": "LATAM Nearshore Software Dev",
        }
        dir_df = pd.DataFrame([
            {
                "Competitor": cname,
                "Domain": dom,
                "Market Focus": _rival_focus_map.get(cname, "B2B Outsourcing & Staffing"),
                "Google Ads (US)": f"https://adstransparency.google.com/?region=US&domain={dom}",
                "LinkedIn Ads (US)": f"https://www.linkedin.com/ad-library/search?accountOwner={urllib.parse.quote(cname)}&countries=US&dateOption=last-30-days",
                "Meta Ads (US)": f"https://www.facebook.com/ads/library/?active_status=active&ad_type=all&country=US&q={urllib.parse.quote(dom)}&search_type=keyword_unordered",
            }
            for cname, dom, _ in COMPETITORS_REGISTRY
        ])
        st.dataframe(
            dir_df,
            width="stretch",
            hide_index=True,
            height=458,
            key="tbl_ad_dir_main",
            column_config={
                "Google Ads (US)": st.column_config.LinkColumn("Google Ads (US)", display_text="Google Ads ↗"),
                "LinkedIn Ads (US)": st.column_config.LinkColumn("LinkedIn Ads (US)", display_text="LinkedIn Ads ↗"),
                "Meta Ads (US)": st.column_config.LinkColumn("Meta Ads (US)", display_text="Meta Ads ↗"),
            },
        )

    with st.container(border=True):
        st.markdown("#### :material/radar: 2. Automated US Ads Transparency & Live Auction Scan")
        if has_serpapi_secret:
            st.caption("Button-triggered only (cached 7 days to protect your 1,000 monthly SerpApi credits).")
            sc1, sc2, sc3 = st.columns([1.15, 1.0, 1.1])
            num_kw_ads = sc1.slider("Top BOFU Keywords to Check (US Ads):", 0, 10, 5, step=1, key="sl_us_ad_kws")
            _ca_verts = ["All Verticals"] + (
                sorted(all_queries_df[all_queries_df["is_commercial"]]["sector"].dropna().unique().tolist())
                if (not all_queries_df.empty and all_queries_df["is_commercial"].any()) else []
            )
            _ca_sel_vert = sc2.selectbox("Scope Auction Keywords by Vertical:", _ca_verts, index=0, key="sel_ca_vert")
            with sc3:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                chk_12_trans = st.checkbox("Check All 12 Rivals Transparency (+12 cr)", value=True, key="chk_12_trans")
            custom_ad_kws_raw = st.text_input(
                "Optional: Override With Custom US Auction Keywords (comma-separated, max 10):",
                placeholder="Leave blank to auto-check your top BOFU GSC keywords above...",
                key="in_custom_ad_kws",
            )
            if custom_ad_kws_raw.strip():
                bofu_kws = [k.strip().lower() for k in custom_ad_kws_raw.split(",") if k.strip()][:10]
            else:
                _ad_q_src = all_queries_df[all_queries_df["is_commercial"]] if not all_queries_df.empty else pd.DataFrame()
                if _ca_sel_vert != "All Verticals" and not _ad_q_src.empty:
                    _ad_q_src = _ad_q_src[_ad_q_src["sector"] == _ca_sel_vert]
                bofu_kws = _ad_q_src["query"].head(num_kw_ads).tolist() if (num_kw_ads > 0 and not _ad_q_src.empty) else []

            if bofu_kws:
                _kw_chips = " ".join(f'<span class="cnxt-chip cnxt-chip-blue">{html.escape(k)}</span>' for k in bofu_kws)
                st.markdown(
                    f'<div class="cnxt-callout" style="padding:9px 13px;"><strong>Queued for Live US Auction Check ({len(bofu_kws)}):</strong><div style="display:flex;flex-wrap:wrap;gap:6px;margin-top:6px;">{_kw_chips}</div></div>',
                    unsafe_allow_html=True,
                )
            est_c = (12 if chk_12_trans else 0) + len(bofu_kws)

            b_ad1, b_ad2 = st.columns([2.2, 1.0])
            with b_ad1:
                if st.button(f"Run On-Demand US Ads Scan ({est_c} credits, cached 7d)", icon=":material/radar:", type="primary", disabled=(est_c == 0), key="btn_run_us_ads", width="stretch"):
                    with st.spinner("Scanning Google Ads Transparency Center (US) & live US Google Ads..."):
                        t_df, p_df, s_msg = run_on_demand_us_ads_transparency_scan(
                            str(st.secrets["serpapi"]["api_key"]).strip(),
                            tuple(bofu_kws),
                            scan_all_12_transparency=chk_12_trans,
                        )
                        st.session_state["us_trans_df"] = t_df
                        st.session_state["us_paid_df"] = p_df
                        st.session_state["us_ads_msg"] = s_msg
                        st.rerun()
            with b_ad2:
                if st.button("Clear 7-Day Ad Cache", icon=":material/delete_sweep:", key="btn_clr_us_ads", width="stretch"):
                    run_on_demand_us_ads_transparency_scan.clear()
                    for _kpop in ("us_trans_df", "us_paid_df", "us_ads_msg", "gem_ad_counter"):
                        st.session_state.pop(_kpop, None)
                    st.rerun()

            if "us_ads_msg" in st.session_state:
                if str(st.session_state["us_ads_msg"]).startswith("SerpApi Error"):
                    st.error(st.session_state["us_ads_msg"])
                else:
                    st.success(st.session_state["us_ads_msg"])
            if not _us_t_df.empty:
                st.markdown("##### :material/bar_chart: Competitor US Google Search Ads Activity (Ads Transparency Center)")
                _active_plot = _us_t_df[_us_t_df["Active US Creatives"] > 0].sort_values("Active US Creatives", ascending=True)
                if not _active_plot.empty:
                    fig_us_ad = px.bar(
                        _active_plot,
                        x="Active US Creatives",
                        y="Competitor",
                        orientation="h",
                        text="Active US Creatives",
                        color_discrete_sequence=[CNXT_COLORS["sun"]],
                        labels={"Active US Creatives": "Active US Creatives", "Competitor": ""},
                    )
                    fig_us_ad.update_traces(texttemplate="%{text:,}+", textposition="outside", cliponaxis=False)
                    _max_ac = float(_active_plot["Active US Creatives"].max())
                    fig_us_ad.update_layout(margin=dict(l=5, r=65, t=8, b=24), xaxis=dict(range=[0, max(_max_ac, 1.0) * 1.24]))
                    st.plotly_chart(style_plotly_light(fig_us_ad, height=max(220, len(_active_plot) * 32 + 60)), width="stretch")
                st.dataframe(
                    _us_t_df,
                    width="stretch",
                    hide_index=True,
                    key="tbl_us_trans",
                    column_config={
                        "Active US Creatives": st.column_config.NumberColumn("Active Creatives", format="%d"),
                        "Google Ads Transparency (US)": st.column_config.LinkColumn("View US Ads", display_text="Open US Ads ↗"),
                    },
                )
                st.download_button("Download Competitor Transparency Status CSV", _us_t_df.to_csv(index=False).encode("utf-8"), file_name="connext_competitor_us_ads_transparency.csv", mime="text/csv", key="dl_us_trans", icon=":material/download:")
            if not _us_p_df.empty:
                st.markdown("##### :material/ads_click: Live US Google Paid Search Ads Detected on Trending Keywords")
                st.dataframe(_us_p_df, width="stretch", hide_index=True, key="tbl_us_paid", column_config={"Landing Page": st.column_config.LinkColumn("Ad Landing Page")})
                _pdl1, _pdl2 = st.columns([1.2, 1.4])
                _pdl1.download_button("Download Live US Paid Ads CSV", _us_p_df.to_csv(index=False).encode("utf-8"), file_name="connext_live_us_paid_ads.csv", mime="text/csv", key="dl_us_paid", icon=":material/download:")
                if gemini_secret_key and _pdl2.button("Generate Gemini Paid Ad Counter-Strategy", icon=":material/auto_awesome:", type="primary", key="btn_gem_ad_counter"):
                    with st.spinner("Analyzing competitor US ad headlines & drafting Connext counter-angles..."):
                        _ad_snap = _us_p_df.head(18)[["Trending Keyword", "Advertiser", "Ad Headline", "Ad Description"]].to_dict(orient="records")
                        _ad_prompt = f"""You are Head of Paid Search for Connext Global Solutions (US co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Analyze these LIVE US Google Search ads captured from competitors on Connext's trending BOFU keywords:
{json.dumps(_ad_snap, indent=2)}

Return a sharp competitive counter-strategy:
1. **Rival Messaging Patterns (2–3 bullets):** What promises/hooks rivals repeat (e.g., speed, price %, talent guarantees).
2. **Connext Differentiation Angles (3 bullets):** How to beat them using Connext's co-management, high retention, transparent pricing & compliance.
3. **5 Counter-Headlines (<= 30 chars each, show char count)** & **2 Counter-Descriptions (<= 90 chars each)** ready for Google/Bing RSAs."""
                        _ac_txt, _ac_mod = query_gemini_deep_ai(_ad_prompt, gemini_secret_key, mode="balanced")
                        st.session_state["gem_ad_counter"] = (_ac_txt, _ac_mod)
                if "gem_ad_counter" in st.session_state:
                    _ac_txt, _ac_mod = st.session_state["gem_ad_counter"]
                    if _ac_txt:
                        st.success(f"Paid Ad Counter-Strategy generated via `{_ac_mod}` (cached 24h)")
                        st.markdown(_ac_txt)
                    else:
                        st.error(_ac_mod)
        else:
            st.info("Add `[serpapi] api_key` in Streamlit Secrets to run automated US Google Ads Transparency checks here.")

# ==============================================================================
# TAB 6: ON-DEMAND COMPETITOR NEW BLOGS & B2B INDUSTRY TRENDS ($0)
# ==============================================================================
elif active_module == "comp_blogs":
    render_workspace_header(
        "COMPETITIVE INTEL / SITEMAPS & CONTENT",
        "Competitor Sitemaps, Blogs & Market Trends",
        "Audit all 12 rivals' XML sitemaps, blog velocity, AI bot policies, new commercial launches, H2 outlines, and B2B trend signals ($0).",
        "Audits 12 competitors' robots.txt + XML sitemaps, newly launched commercial pages, and full blog content metadata (H2s, word count, schemas, FAQs).",
        "On-demand scans (~15–20s, $0, cached 24h) plus Google Trends, Bing Webmaster queries, Autocomplete, and Reddit B2B buyer discussions.",
        "Benchmark rival sitemap velocity, filter blogs to Content Gaps Only, and generate Gemini Counter-Article AEO Briefs to outrank competitors.",
    )
    render_plain_english_guide(
        "4 free ($0) market-research labs: (1) what your 12 rivals just published, (2) <strong>Google Trends &amp; B2B News</strong>, (3) <strong>Bing/ChatGPT Search</strong>, and (4) <strong>Autocomplete &amp; Reddit</strong> buyer questions.",
        "Everything here runs <strong>strictly on-demand</strong> when you click a button (zero credits wasted). In Blogs, <strong>Content Gap</strong> means a rival wrote an article on a B2B topic Connext hasn't covered yet.",
        "Scan rival sitemaps monthly to spot competitor content pushes, or combine up to 5 B2B topics in <strong>Google Trends &amp; News</strong> to see which verticals are rising fastest.",
        role_tag="Content Strategy, Competitive Intel & Marketing",
    )

    r_sub1, r_sub2, r_sub3, r_sub4 = st.tabs([
        ":material/hub: Blogs & Sitemap Intel ($0)",
        ":material/trending_up: Google Trends & News ($0)",
        ":material/language: Bing Search ($0)",
        ":material/forum: Autocomplete & Reddit ($0)",
    ])

    with r_sub1:
        with st.container(border=True):
            b_top1, b_top2, b_top3 = st.columns([2.2, 1.35, 0.8])
            blog_days = b_top1.slider("Competitor Blogs & Pages Published / Updated Within (Days):", 14, 90, 45, key="sl_blog_days")
            with b_top2:
                st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
                _do_scan_b = st.button("Scan 12 Competitors' Sitemaps & Blogs", icon=":material/travel_explore:", type="primary", key="btn_scan_blogs", width="stretch")
            with b_top3:
                st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
                _do_clr_b = st.button("Clear Cache", icon=":material/delete_sweep:", key="btn_clr_blogs", width="stretch")

            if _do_scan_b:
                with st.spinner("Auditing 12 competitor robots.txt + XML sitemaps, scraping new B2B blogs, H2 outlines, word counts & schemas (~15–25s)..."):
                    bdf, sm_df, comm_df, bnotes = scan_competitor_new_blogs_auto(lookback_days=blog_days)
                    if not bdf.empty:
                        cov_l, cls_l, svc_l = [], [], []
                        for _, row in bdf.iterrows():
                            chk = check_topic_against_sitemap(row["Main Target Keywords"], row["Blog Headline"], row["Vertical"], live_set, live_df, live_vec, live_mat)
                            is_cov = chk["already_exists_in_sitemap"]
                            cov_l.append("Connext Covers" if is_cov else "Content Gap")
                            cls_l.append(chk["closest_existing_url"] if is_cov else "")
                            svc_l.append(chk["best_money_url"])
                        bdf["Connext Status"] = cov_l
                        bdf["Connext Existing Match"] = cls_l
                        bdf["Connext Service Page"] = svc_l
                    st.session_state["comp_blogs_df"] = bdf
                    st.session_state["comp_sitemap_df"] = sm_df
                    st.session_state["comp_comm_pages_df"] = comm_df
                    st.session_state["comp_blog_notes"] = bnotes
                    st.session_state["comp_blog_days_used"] = blog_days
                    st.session_state["comp_blog_scan_id"] = datetime.now(timezone.utc).strftime("%H%M%S")
            if _do_clr_b:
                scan_competitor_new_blogs_auto.clear()
                deep_scrape_competitor_blog.clear()
                for k_pop in ("comp_blogs_df", "comp_sitemap_df", "comp_comm_pages_df", "comp_blog_notes", "comp_counter_brief", "comp_deep_teardown_ai", "comp_deep_scrapes", "comp_blog_days_used", "comp_blog_scan_id", "_comp_bview_ref", "sel_comp_blog_xray"):
                    st.session_state.pop(k_pop, None)
                for _dk in [k for k in list(st.session_state.keys()) if str(k).startswith(("comp_deep_td_ai_", "comp_deep_cb_ai_"))]:
                    st.session_state.pop(_dk, None)

        comp_sitemap_df = st.session_state.get("comp_sitemap_df", pd.DataFrame())
        comp_blogs_df = st.session_state.get("comp_blogs_df", pd.DataFrame())
        comp_comm_df = st.session_state.get("comp_comm_pages_df", pd.DataFrame())
        used_days = st.session_state.get("comp_blog_days_used", blog_days)
        if (not comp_sitemap_df.empty or not comp_blogs_df.empty) and int(blog_days) != int(used_days):
            st.info(f"Showing cached **{used_days}-day** scan results. Click **Scan 12 Competitors' Sitemaps & Blogs** above to update for **{blog_days} days**.")

        if comp_sitemap_df.empty and comp_blogs_df.empty:
            st.info("Click **Scan 12 Competitors' Sitemaps & Blogs** above to audit all 12 competitors' XML sitemaps, blog archive sizes, publishing velocity, AI bot policies, new commercial pages, and new blog content (cached 24 hours, $0).")
        else:
            # --- SECTION 1: COMPETITOR SITEMAP & CRAWL INTELLIGENCE MATRIX ---
            if not comp_sitemap_df.empty:
                connext_blog_cnt = int(live_df["is_content_page"].sum()) if "is_content_page" in live_df.columns else 0
                st.markdown("#### :material/account_tree: 1. Competitor XML Sitemap & Publishing Intelligence (12 Rivals)")
                st.caption(
                    f"Connext Live Reference: **{len(live_df):,}** total sitemap URLs (**{connext_blog_cnt:,}** editorial/blog pages) • "
                    f"Rival sitemaps inspected across `robots.txt`, sitemap indexes, child blog sitemaps & AI crawler rules."
                )
                active_sm_cnt = int(comp_sitemap_df["Sitemap Status"].str.contains("Active|Sampled|No lastmod", na=False).sum())
                tot_rival_archive = int(comp_sitemap_df["Total Blog Archive"].sum())
                avg_rival_vel = round(float(comp_sitemap_df["Velocity (Posts/Mo)"].mean()), 1)
                ai_blocked_cnt = int(comp_sitemap_df["AI Bots (robots.txt)"].str.contains("Blocked", na=False).sum())
                render_kpi_strip([
                    {"label": "Accessible Rival Sitemaps", "icon": "sitemap", "value": f"{active_sm_cnt} / {len(comp_sitemap_df)}", "pill": "XML AUDIT", "tone": "blue", "sub": f"Connext index: {len(live_df):,} URLs"},
                    {"label": "Combined Rival Blog Archive", "icon": "file", "value": f"{tot_rival_archive:,}", "pill": "POSTS", "tone": "ok", "sub": f"Connext editorial: {connext_blog_cnt:,}"},
                    {"label": "Avg Rival Velocity", "icon": "trending", "value": f"{avg_rival_vel}/mo", "pill": f"{used_days}D PACE", "tone": "warn", "sub": "Normalized monthly publishing rate"},
                    {"label": "Rivals Blocking AI Bots", "icon": "alert", "value": f"{ai_blocked_cnt} / {len(comp_sitemap_df)}", "pill": "ROBOTS.TXT", "tone": "ai", "sub": "GPTBot / ClaudeBot / PerplexityBot"},
                ])
                cb_findings, cb_ctx = build_comp_blogs_insights(comp_sitemap_df, comp_blogs_df, comp_comm_df, live_df, used_days)
                render_ai_insights_panel("comp_blogs", f"Competitor Sitemap & Content Findings ({used_days}d)", cb_findings, cb_ctx, gemini_secret_key, auto_run_gemini_insights)

                with st.container(border=True):
                    st.dataframe(
                        comp_sitemap_df,
                        width="stretch",
                        hide_index=True,
                        height=458,
                        key="tbl_comp_sitemaps",
                        column_config={
                            "Total Sitemap URLs": st.column_config.NumberColumn("Total URLs", format="%d"),
                            "Total Blog Archive": st.column_config.NumberColumn("Blog Archive", format="%d"),
                            "Velocity (Posts/Mo)": st.column_config.NumberColumn("Posts/Mo", format="%.1f"),
                            "Root Sitemap URL": st.column_config.LinkColumn("XML Sitemap", display_text="Open XML ↗"),
                        },
                    )
                    st.download_button(
                        "Download Competitor Sitemap Intelligence CSV",
                        comp_sitemap_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"connext_competitor_sitemap_intel_{datetime.now(timezone.utc).strftime('%Y%m%d')}.csv",
                        mime="text/csv",
                        key="dl_comp_sitemaps",
                        icon=":material/download:",
                    )

            if not comp_comm_df.empty:
                with st.expander(f"New / Updated Competitor Commercial & Solution Pages ({len(comp_comm_df)} Non-Blog URLs in Last {used_days}d)", icon=":material/new_releases:", expanded=False):
                    _cm_c1, _cm_c2 = st.columns([1.8, 1.0])
                    _cm_c1.caption("Non-blog commercial, service, industry, location, or tool URLs added or updated in competitors' XML sitemaps—watch for rival launches.")
                    _cm_rivals = ["All Competitors"] + sorted(comp_comm_df["Competitor"].unique().tolist())
                    _cm_pick = _cm_c2.selectbox("Filter Rival:", _cm_rivals, key="sel_comm_rival", label_visibility="collapsed")
                    _cm_view = comp_comm_df[comp_comm_df["Competitor"] == _cm_pick] if _cm_pick != "All Competitors" else comp_comm_df
                    st.dataframe(
                        _cm_view,
                        width="stretch",
                        hide_index=True,
                        key="tbl_comp_comm_pages",
                        column_config={"Page URL": st.column_config.LinkColumn("Inspect Page", display_text="Open Page ↗")},
                    )
                    st.download_button(
                        "Download Competitor New Commercial Pages CSV",
                        _cm_view.to_csv(index=False).encode("utf-8"),
                        file_name="connext_competitor_new_commercial_pages.csv",
                        mime="text/csv",
                        disabled=_cm_view.empty,
                        key="dl_comp_comm_pages",
                        icon=":material/download:",
                    )

            st.divider()
            # --- SECTION 2: COMPETITOR NEW BLOG CONTENT & METADATA EXPLORER ---
            st.markdown("#### :material/newspaper: 2. Competitor New Blog Content, Outlines, Schemas & Gaps")
            if comp_blogs_df.empty:
                st.info("No new competitor blog posts were detected within this lookback window. Try widening the day slider above or inspect the Sitemap Intelligence Matrix to see which rivals omit `<lastmod>` dates.")
            else:
                only_b2b_blogs = st.checkbox("Connext B2B Topics Only (Hide Competitor Company/Culture News)", value=strict_b2b_filter, key="chk_b2b_comp_blogs")
                base_blogs = comp_blogs_df[comp_blogs_df["is_b2b_relevant"]].copy() if only_b2b_blogs else comp_blogs_df.copy()

                if base_blogs.empty:
                    st.session_state["_comp_bview_ref"] = pd.DataFrame()
                    st.info("No B2B-matched competitor blogs in this window. Uncheck 'Connext B2B Topics Only' above to view all rival posts.")
                else:
                    scan_id = st.session_state.get("comp_blog_scan_id", "0")
                    bf1, bf2, bf3, bf4, bf5 = st.columns([1.15, 1.15, 0.95, 0.95, 1.1])
                    all_bc = sorted(base_blogs["Competitor"].unique().tolist())
                    all_bv = sorted(base_blogs["Vertical"].unique().tolist())
                    all_bfmt = ["All Formats"] + sorted(base_blogs["Content Format"].unique().tolist()) if "Content Format" in base_blogs.columns else ["All Formats"]
                    b_comps = bf1.multiselect("Competitor:", all_bc, default=[], placeholder="All competitors...", key=make_stable_key("ms_bc_v2", scan_id, only_b2b_blogs))
                    b_verts = bf2.multiselect("Vertical:", all_bv, default=[], placeholder="All verticals...", key=make_stable_key("ms_bv_v2", scan_id, only_b2b_blogs))
                    b_fmt = bf3.selectbox("Content Format:", all_bfmt, key="sel_b_fmt")
                    b_gap = bf4.selectbox("Connext Coverage:", ["All New Blogs", "Content Gaps Only", "Already Covered"], key="sel_b_gap")
                    b_kw_q = bf5.text_input("Search Blogs:", placeholder="e.g., hipaa, pricing, -culture", key="in_comp_blog_search")

                    _eff_bc = b_comps if b_comps else all_bc
                    _eff_bv = b_verts if b_verts else all_bv
                    bview = base_blogs[(base_blogs["Competitor"].isin(_eff_bc)) & (base_blogs["Vertical"].isin(_eff_bv))].copy()
                    if b_fmt != "All Formats" and "Content Format" in bview.columns:
                        bview = bview[bview["Content Format"] == b_fmt]
                    if b_gap == "Content Gaps Only":
                        bview = bview[bview["Connext Status"] == "Content Gap"]
                    elif b_gap == "Already Covered":
                        bview = bview[bview["Connext Status"] == "Connext Covers"]
                    if b_kw_q.strip():
                        b_inc, b_exc = _parse_search_terms(b_kw_q)
                        bview = bview[
                            bview.apply(
                                lambda r: _matches_search_terms(
                                    f"{r.get('Blog Headline', '')} {r.get('Main Target Keywords', '')} {r.get('H2 Outline Preview', '')} {r.get('Meta Summary', '')}",
                                    b_inc,
                                    b_exc,
                                ),
                                axis=1,
                            )
                        ]
                    bview = bview.reset_index(drop=True)

                    _gap_b_cnt = int((bview["Connext Status"] == "Content Gap").sum()) if not bview.empty else 0
                    _act_riv_cnt = bview["Competitor"].nunique() if not bview.empty else 0
                    avg_bw = int(round(bview[bview["Est. Words"] > 0]["Est. Words"].mean())) if (not bview.empty and "Est. Words" in bview.columns and (bview["Est. Words"] > 0).any()) else 0
                    faq_pct = int(round(bview["Has FAQ?"].mean() * 100)) if (not bview.empty and "Has FAQ?" in bview.columns) else 0
                    render_kpi_strip([
                        {"label": "Filtered Rival Blogs", "icon": "file", "value": f"{len(bview):,}", "pill": f"{_act_riv_cnt} RIVALS", "tone": "blue", "sub": "Newly published / updated posts"},
                        {"label": "True Content Gaps", "icon": "zap", "value": f"{_gap_b_cnt:,}", "pill": "OPPORTUNITY", "tone": "warn", "sub": "Topics missing from Connext"},
                        {"label": "Avg Rival Depth", "icon": "rank", "value": f"{avg_bw:,}w" if avg_bw > 0 else "—", "pill": "BENCHMARK", "tone": "ok", "sub": "Estimated body word count"},
                        {"label": "FAQ / Q&A Adoption", "icon": "sparkles", "value": f"{faq_pct}%", "pill": "AEO SIGNAL", "tone": "ai", "sub": "Posts with FAQPage or Q&A H2s"},
                    ])

                    st.session_state["_comp_bview_ref"] = bview
                    if bview.empty:
                        st.info("No competitor blogs match those filters.")
                    else:
                        bc_ch1, bc_ch2 = st.columns([1.05, 1.15])
                        with bc_ch1:
                            with st.container(border=True):
                                st.markdown("##### :material/bar_chart: Publishing Activity by Competitor")
                                c_pub = bview.groupby(["Competitor", "Connext Status"], as_index=False).size().rename(columns={"size": "Posts"})
                                fig_cpub = px.bar(
                                    c_pub, x="Posts", y="Competitor", color="Connext Status", orientation="h",
                                    color_discrete_map={"Content Gap": CNXT_COLORS["sun"], "Connext Covers": CNXT_COLORS["blue"]},
                                    labels={"Posts": "New Blogs", "Competitor": "", "Connext Status": ""},
                                )
                                fig_cpub.update_layout(margin=dict(l=5, r=20, t=8, b=42), yaxis=dict(categoryorder="total ascending"))
                                st.plotly_chart(style_plotly_light(fig_cpub, height=300, legend_bottom=True), width="stretch")
                        with bc_ch2:
                            with st.container(border=True):
                                st.markdown("##### :material/business_center: Competitor Blog Focus by Vertical")
                                v_pub = bview.groupby(["Vertical", "Connext Status"], as_index=False).size().rename(columns={"size": "Posts"})
                                fig_vpub = px.bar(
                                    v_pub, x="Posts", y="Vertical", color="Connext Status", orientation="h",
                                    color_discrete_map={"Content Gap": CNXT_COLORS["sun"], "Connext Covers": CNXT_COLORS["blue"]},
                                    labels={"Posts": "New Blogs", "Vertical": "", "Connext Status": ""},
                                )
                                fig_vpub.update_layout(margin=dict(l=5, r=20, t=8, b=42), yaxis=dict(categoryorder="total ascending"))
                                st.plotly_chart(style_plotly_light(fig_vpub, height=300, legend_bottom=True), width="stretch")

                        blog_display_cols = [
                            c for c in [
                                "Competitor", "Published", "Connext Status", "Blog Headline",
                                "Vertical", "Est. Words", "Has FAQ?", "Blog URL",
                                "Main Target Keywords", "Content Format", "Funnel", "H2 Count",
                                "Schemas", "Connext Service Page", "Connext Existing Match",
                                "H2 Outline Preview", "Meta Summary", "Source Sitemap",
                            ] if c in bview.columns
                        ]
                        with st.container(border=True):
                            st.dataframe(
                                bview[blog_display_cols],
                                width="stretch", hide_index=True, key="tbl_comp_blogs",
                                column_config={
                                    "Blog Headline": st.column_config.TextColumn("Blog Headline", width="large"),
                                    "Main Target Keywords": st.column_config.TextColumn("Main Target Keywords", width="medium"),
                                    "Est. Words": st.column_config.NumberColumn("Words", format="%d"),
                                    "H2 Count": st.column_config.NumberColumn("H2s", format="%d"),
                                    "Has FAQ?": st.column_config.CheckboxColumn("FAQ?"),
                                    "Blog URL": st.column_config.LinkColumn("Post", display_text="Read ↗"),
                                    "H2 Outline Preview": st.column_config.TextColumn("H2 Subheadings", width="large"),
                                    "Meta Summary": st.column_config.TextColumn("Meta Summary", width="large"),
                                    "Connext Existing Match": st.column_config.LinkColumn("Connext Match", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                                    "Connext Service Page": st.column_config.LinkColumn("Target Service Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                                },
                            )
                            st.download_button(
                                "Download Competitor New Blogs & Full Metadata CSV",
                                bview[blog_display_cols].to_csv(index=False).encode("utf-8"),
                                file_name="connext_competitor_new_blogs_keywords.csv",
                                mime="text/csv",
                                key="dl_comp_blogs",
                                icon=":material/download:",
                            )

        # --- SECTION 3: DEEP COMPETITOR BLOG SCRAPER, TONE, MODULES, LINKED PAGES & COUNTER-ARTICLE STUDIO ---
        st.divider()
        st.markdown("#### :material/biotech: 3. Deep Competitor Blog Scraper & Content Teardown ($0 On-Demand)")
        st.caption("Scrape any specific competitor blog post in depth: editorial tone & readability, opening overview, key stats quoted, extra UX/AEO modules (TOC, Key Takeaways, tables, FAQs, CTAs, forms, videos, alt-text %), every internal & external page linked, plus Gemini Teardown & Counter-Article Briefs.")

        _bview_avail = st.session_state.get("_comp_bview_ref", pd.DataFrame())
        if comp_blogs_df.empty:
            _bview_avail = pd.DataFrame()

        _cb_meta_row = None
        _target_scrape_url = ""
        with st.container(border=True):
            if not _bview_avail.empty:
                _src_mode = render_segmented(
                    "Blog Source:",
                    ["Pick from Scanned Rival Blogs", "Paste Any Competitor Blog URL"],
                    default="Pick from Scanned Rival Blogs",
                    key="seg_comp_xray_src",
                )
            else:
                _src_mode = "Paste Any Competitor Blog URL"

            _sc_c1, _sc_c2 = st.columns([2.55, 1.0])
            if _src_mode == "Pick from Scanned Rival Blogs" and not _bview_avail.empty:
                _b_url_to_lbl = {
                    str(r["Blog URL"]).strip(): f"[{r['Competitor']}] {r['Blog Headline']} ({r['Connext Status']})"
                    for _, r in _bview_avail.iterrows()
                }
                _b_url_opts = list(_b_url_to_lbl.keys())
                if st.session_state.get("sel_comp_blog_xray") not in _b_url_opts:
                    st.session_state["sel_comp_blog_xray"] = _b_url_opts[0]
                _target_scrape_url = _sc_c1.selectbox(
                    "Select a Competitor Blog to Deep-Scrape:",
                    _b_url_opts,
                    format_func=lambda u: _b_url_to_lbl.get(u, u),
                    key="sel_comp_blog_xray",
                )
                _cb_match_rows = _bview_avail[_bview_avail["Blog URL"].astype(str).str.strip() == _target_scrape_url]
                _cb_meta_row = _cb_match_rows.iloc[0] if not _cb_match_rows.empty else _bview_avail.iloc[0]
            else:
                _target_scrape_url = _sc_c1.text_input(
                    "Paste Any Competitor Blog URL to Deep-Scrape:",
                    placeholder="e.g., https://emapta.com/blog/... or https://www.cloudstaff.com/...",
                    key="in_custom_comp_blog_url",
                ).strip()

            with _sc_c2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                _run_deep_scrape = st.button(
                    "Deep-Scrape Blog ($0)",
                    icon=":material/biotech:",
                    type="primary",
                    key="btn_run_deep_blog_scrape",
                    width="stretch",
                    disabled=not bool(_target_scrape_url),
                )

            if _cb_meta_row is not None:
                st.caption(
                    f"Selected: **{_cb_meta_row['Competitor']}** • {_cb_meta_row['Vertical']} • {_cb_meta_row.get('Content Format', '—')} • "
                    f"Connext Status: **{_cb_meta_row['Connext Status']}** • Target Connext Page: `{url_to_path(str(_cb_meta_row['Connext Service Page']))}`"
                )

            if "comp_deep_scrapes" not in st.session_state:
                st.session_state["comp_deep_scrapes"] = {}

            if _run_deep_scrape and _target_scrape_url:
                with st.spinner(f"Deep-scraping HTML structure, tone, modules & linked pages from {_target_scrape_url}..."):
                    st.session_state["comp_deep_scrapes"][_target_scrape_url] = deep_scrape_competitor_blog(_target_scrape_url)

        _ds = st.session_state.get("comp_deep_scrapes", {}).get(_target_scrape_url) if _target_scrape_url else None

        if _ds is not None:
            if "error" in _ds:
                st.warning(_ds["error"])
            else:
                _t_info = _ds["tone"]
                render_kpi_strip([
                    {"label": "Article Depth & Pace", "icon": "file", "value": f"{_ds['word_count']:,}w", "pill": f"{_ds['read_time_min']} MIN READ", "tone": "blue", "sub": f"{_ds['paragraph_count']} paragraphs (~{_ds['avg_words_per_para']}w/para)"},
                    {"label": "Editorial Tone", "icon": "sparkles", "value": trunc_text(_t_info["primary_tone"].split("&")[0].strip(), 18), "pill": f"FLESCH {_t_info['flesch_score']:.0f}", "tone": "ai", "sub": trunc_text(_t_info["pov"], 38)},
                    {"label": "Extra Modules Active", "icon": "layers", "value": f"{_ds['detected_modules_count']} / {_ds['total_modules_checked']}", "pill": f"{len(_ds['h2_list'])} H2 • {len(_ds['h3_list'])} H3", "tone": "ok", "sub": f"{len(_ds['cta_texts'])} inline CTAs • {len(_ds['schemas'])} schemas"},
                    {"label": "Internal Pages Linked", "icon": "link", "value": f"{_ds['internal_links_count']:,}", "pill": f"{_ds['internal_commercial_count']} COMMERCIAL", "tone": "warn", "sub": f"{_ds['internal_blog_count']} related blogs linked inside body"},
                    {"label": "External Citations", "icon": "globe", "value": f"{_ds['external_links_count']:,}", "pill": "OUTBOUND", "tone": "blue", "sub": f"{_t_info['stat_signals']} numeric proof/stat cues"},
                ])

                # Export full teardown workbook
                _ds_overview_sheet = pd.DataFrame([
                    {"Field": "Scraped URL", "Value": _ds["url"]},
                    {"Field": "Domain", "Value": _ds["domain"]},
                    {"Field": "H1 Headline", "Value": _ds["h1"]},
                    {"Field": "SEO Title", "Value": _ds["title"]},
                    {"Field": "Meta Description", "Value": _ds["meta_desc"]},
                    {"Field": "Author / Byline", "Value": _ds["author"]},
                    {"Field": "Publish / Modified Date", "Value": _ds["pub_date"]},
                    {"Field": "Word Count", "Value": _ds["word_count"]},
                    {"Field": "Est. Reading Time (Min)", "Value": _ds["read_time_min"]},
                    {"Field": "Primary Tone", "Value": _t_info["primary_tone"]},
                    {"Field": "Secondary Tone", "Value": _t_info["secondary_tone"]},
                    {"Field": "Perspective (POV)", "Value": _t_info["pov"]},
                    {"Field": "Readability", "Value": _t_info["readability_label"]},
                    {"Field": "Avg Words / Sentence", "Value": _t_info["avg_words_per_sentence"]},
                    {"Field": "Inline CTAs Detected", "Value": " | ".join(_ds["cta_texts"]) or "None"},
                    {"Field": "Active Schemas", "Value": ", ".join(_ds["schemas"]) or "None"},
                    {"Field": "Opening Content Overview", "Value": _ds["opening_overview"]},
                ])
                _ds_xl_sig = (_ds["url"], _ds["word_count"], _ds["internal_links_count"], _ds["external_links_count"])
                if _pc.get("ds_xlsx_sig") == _ds_xl_sig and "ds_xlsx" in _pc:
                    _ds_xlsx = _pc["ds_xlsx"]
                else:
                    _ds_xlsx = build_enterprise_excel_bytes({
                        "Overview & Tone": _ds_overview_sheet,
                        "Extra Modules & UX": _ds["modules_df"],
                        "H2-H3 Section Outline": _ds["outline_df"],
                        "Internal Pages Linked": _ds["internal_links_df"],
                        "External Citations": _ds["external_links_df"],
                    })
                    _pc["ds_xlsx_sig"] = _ds_xl_sig
                    _pc["ds_xlsx"] = _ds_xlsx
                _ds_slug = re.sub(r"[^a-z0-9]+", "_", urlparse(_ds["url"]).path.lower()).strip("_")[:40] or "blog"
                st.download_button(
                    "Download Full Blog Teardown Workbook (.xlsx)",
                    _ds_xlsx,
                    file_name=f"competitor_blog_teardown_{_ds['domain']}_{_ds_slug}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    icon=":material/download:",
                    key=make_stable_key("dl_ds_xlsx", _ds["url"]),
                )

                _xt1, _xt2, _xt3, _xt4 = st.tabs([
                    ":material/record_voice_over: Tone & Content Overview",
                    f":material/widgets: Extra Modules & Sections ({_ds['detected_modules_count']}/{_ds['total_modules_checked']})",
                    f":material/link: Pages Linked ({_ds['internal_links_count']} Int • {_ds['external_links_count']} Ext)",
                    ":material/auto_awesome: AI Teardown & Counter-Article Brief",
                ])

                with _xt1:
                    _ov_c1, _ov_c2 = st.columns([1.15, 1.0])
                    with _ov_c1:
                        with st.container(border=True):
                            st.markdown("##### :material/record_voice_over: Editorial Tone & Voice Profile")
                            st.markdown(
                                f"""<div class="cnxt-callout">
<strong>Primary Tone:</strong> {html.escape(_t_info['primary_tone'])} &nbsp;•&nbsp; <strong>Secondary:</strong> {html.escape(_t_info['secondary_tone'])}<br/>
<strong>Voice Perspective:</strong> {html.escape(_t_info['pov'])}<br/>
<strong>Readability:</strong> {html.escape(_t_info['readability_label'])} (avg {_t_info['avg_words_per_sentence']} words/sentence)<br/>
<strong>Diagnosis:</strong> {html.escape(_t_info['diagnosis'])}
</div>""",
                                unsafe_allow_html=True,
                            )
                            _sig_df = pd.DataFrame([
                                {"Signal": "Data & Proof Signals (stats, %, $, studies)", "Count": _t_info["stat_signals"]},
                                {"Signal": "Instructional / Action Cues (how-to, steps, checklists)", "Count": _t_info["instructional_signals"]},
                                {"Signal": "Executive / Strategic Terms (ROI, SLA, compliance)", "Count": _t_info["executive_signals"]},
                                {"Signal": "Sales / Conversion Cues (CTAs, book a call, demo)", "Count": _t_info["sales_signals"]},
                                {"Signal": "2nd-Person Buyer Address ('you/your')", "Count": _t_info["you_count"]},
                                {"Signal": "1st-Person Brand Voice ('we/our')", "Count": _t_info["we_count"]},
                            ])
                            st.dataframe(_sig_df, width="stretch", hide_index=True, key=make_stable_key("tbl_tone_sig", _ds["url"]))
                    with _ov_c2:
                        with st.container(border=True):
                            st.markdown("##### :material/article: Article Metadata & Opening Overview")
                            st.markdown(
                                f"""<div class="cnxt-callout">
<strong>H1:</strong> {html.escape(_ds['h1'])}<br/>
<strong>Author:</strong> {html.escape(_ds['author'])} &nbsp;•&nbsp; <strong>Date:</strong> {html.escape(_ds['pub_date'])} &nbsp;•&nbsp; <strong>Domain:</strong> <code>{html.escape(_ds['domain'])}</code><br/>
<strong>Meta Description:</strong> {html.escape(_ds['meta_desc'] or '—')}
</div>""",
                                unsafe_allow_html=True,
                            )
                            st.markdown("**Opening Content Overview (First Substantive Paragraphs):**")
                            st.markdown(_ds["opening_overview"] or "_No opening body paragraphs extracted._")

                    _st_c1, _st_c2 = st.columns([1.25, 1.0])
                    with _st_c1:
                        with st.container(border=True):
                            st.markdown(f"##### :material/query_stats: Key Statistics & Numeric Proofs Quoted ({len(_ds['stat_sentences'])})")
                            if _ds["stat_sentences"]:
                                st.markdown("\n".join(f"- {s}" for s in _ds["stat_sentences"]))
                            else:
                                st.info("No explicit numeric percentages, dollar figures, or multiplier stats detected in the body — strong opportunity for Connext to win with concrete benchmark data.")
                    with _st_c2:
                        with st.container(border=True):
                            st.markdown(f"##### :material/ads_click: Inline Conversion CTAs Detected ({len(_ds['cta_texts'])})")
                            if _ds["cta_texts"]:
                                st.markdown("\n".join(f"- `{c}`" for c in _ds["cta_texts"][:12]))
                            else:
                                st.info("No explicit inline CTA buttons or conversion links detected inside the article body.")

                with _xt2:
                    _md_c1, _md_c2 = st.columns([1.05, 1.2])
                    with _md_c1:
                        with st.container(border=True):
                            st.markdown(f"##### :material/widgets: Extra UX, Conversion & AEO Modules ({_ds['detected_modules_count']}/{_ds['total_modules_checked']} Active)")
                            st.dataframe(
                                _ds["modules_df"],
                                width="stretch",
                                hide_index=True,
                                height=495,
                                key=make_stable_key("tbl_ds_mods", _ds["url"]),
                            )
                    with _md_c2:
                        with st.container(border=True):
                            st.markdown(f"##### :material/format_list_numbered: Full H2 & H3 Section Outline ({len(_ds['outline_df'])} Headings)")
                            if _ds["outline_df"].empty:
                                st.info("No H2/H3 subheadings detected inside the article body.")
                            else:
                                st.dataframe(
                                    _ds["outline_df"],
                                    width="stretch",
                                    hide_index=True,
                                    height=495,
                                    key=make_stable_key("tbl_ds_out", _ds["url"]),
                                    column_config={
                                        "Level": st.column_config.TextColumn("Tag", width="small"),
                                        "Section Heading": st.column_config.TextColumn("Section Heading", width="medium"),
                                        "Section Preview": st.column_config.TextColumn("First-Sentence Preview", width="large"),
                                    },
                                )

                with _xt3:
                    _il_df = _ds["internal_links_df"]
                    _el_df = _ds["external_links_df"]
                    with st.container(border=True):
                        st.markdown(f"##### :material/link: Internal Pages Linked Inside Article Body ({len(_il_df)} Unique URLs)")
                        st.caption("Reveals exactly which commercial service pages, pricing/CTA pages, tools, and supporting blogs the competitor pushes link equity and readers toward.")
                        if _il_df.empty:
                            st.info("No internal hyperlinks detected inside the main article body.")
                        else:
                            _role_counts_il = _il_df["Inferred Page Role"].value_counts().to_dict()
                            _role_summary = " • ".join(f"**{k}:** {v}" for k, v in _role_counts_il.items())
                            st.markdown(f"Internal Link Mix: {_role_summary}")
                            _lf1, _lf2 = st.columns([1.2, 1.2])
                            _il_roles = ["All Link Roles"] + sorted(_il_df["Inferred Page Role"].unique().tolist())
                            _sel_il_r = _lf1.selectbox("Filter by Page Role:", _il_roles, key=make_stable_key("sel_ds_ilr", _ds["url"]))
                            _il_q = _lf2.text_input("Search Path or Anchor Text:", placeholder="e.g., pricing, billing, guide", key=make_stable_key("in_ds_ilq", _ds["url"]))
                            _vil = _il_df.copy()
                            if _sel_il_r != "All Link Roles":
                                _vil = _vil[_vil["Inferred Page Role"] == _sel_il_r]
                            if _il_q.strip():
                                _li, _le = _parse_search_terms(_il_q)
                                _vil = _vil[_vil.apply(lambda r: _matches_search_terms(f"{r['Path']} {r['Anchor Text']} {r['Inferred Page Role']}", _li, _le), axis=1)]
                            st.dataframe(
                                _vil,
                                width="stretch",
                                hide_index=True,
                                key=make_stable_key("tbl_ds_il", _ds["url"]),
                                column_config={
                                    "Destination URL": st.column_config.LinkColumn("Open Page", display_text="Open ↗"),
                                    "Anchor Text": st.column_config.TextColumn("Anchor Text Used", width="large"),
                                    "Link Count": st.column_config.NumberColumn("Count", format="%d"),
                                },
                            )
                            st.download_button(
                                "Download Internal Pages Linked CSV",
                                _vil.to_csv(index=False).encode("utf-8"),
                                file_name=f"competitor_internal_links_{_ds['domain']}.csv",
                                mime="text/csv",
                                disabled=_vil.empty,
                                icon=":material/download:",
                                key=make_stable_key("dl_ds_il", _ds["url"]),
                            )

                    with st.container(border=True):
                        st.markdown(f"##### :material/public: External Outbound Citations & Sources Linked ({len(_el_df)} Unique URLs)")
                        if _el_df.empty:
                            st.info("No external outbound citations found inside the article body (opportunity for Connext to strengthen E-E-A-T by citing authoritative US industry data).")
                        else:
                            st.dataframe(
                                _el_df,
                                width="stretch",
                                hide_index=True,
                                key=make_stable_key("tbl_ds_el", _ds["url"]),
                                column_config={
                                    "Destination URL": st.column_config.LinkColumn("Open Source", display_text="Open ↗"),
                                    "Anchor Text": st.column_config.TextColumn("Anchor Text Used", width="large"),
                                    "Link Count": st.column_config.NumberColumn("Count", format="%d"),
                                },
                            )
                            st.download_button(
                                "Download External Citations CSV",
                                _el_df.to_csv(index=False).encode("utf-8"),
                                file_name=f"competitor_external_citations_{_ds['domain']}.csv",
                                mime="text/csv",
                                icon=":material/download:",
                                key=make_stable_key("dl_ds_el", _ds["url"]),
                            )

                with _xt4:
                    _infer_vert = str(_cb_meta_row["Vertical"]) if _cb_meta_row is not None else classify_sector(f"{_ds['h1']} {_ds['meta_desc']}")
                    _infer_chk = check_topic_against_sitemap(_ds["h1"], _ds["meta_desc"], _infer_vert, live_set, live_df, live_vec, live_mat)
                    _cnxt_svc_url = str(_cb_meta_row["Connext Service Page"]) if _cb_meta_row is not None else _infer_chk["best_money_url"]
                    _cnxt_p1_matches = match_page1_links_for_topic(f"{_ds['h1']} {_ds['meta_desc']}", page1_hubs_all_df, vertical_hint=_infer_vert, top_n=4)
                    _cnxt_p1_list = [url_to_path(u) for u in _cnxt_p1_matches["Page URL"].tolist()] if not _cnxt_p1_matches.empty else [url_to_path(_cnxt_svc_url)]

                    st.markdown(
                        f"""<div class="cnxt-callout">
<strong>Connext Counter-Positioning Context:</strong> Vertical: <strong>{html.escape(_infer_vert)}</strong> • Target Connext Commercial Page: <code>{html.escape(_cnxt_svc_url)}</code><br/>
<strong>Suggested Connext Page 1 Internal Links to Use:</strong> {', '.join(f'<code>{html.escape(p)}</code>' for p in _cnxt_p1_list)}
</div>""",
                        unsafe_allow_html=True,
                    )

                    if gemini_secret_key:
                        _ai_c1, _ai_c2 = st.columns(2)
                        _td_key = make_stable_key("comp_deep_td_ai", _ds["url"])
                        _cb_key = make_stable_key("comp_deep_cb_ai", _ds["url"])

                        _ds_payload = {
                            "url": _ds["url"],
                            "domain": _ds["domain"],
                            "h1": _ds["h1"],
                            "meta_desc": _ds["meta_desc"],
                            "author": _ds["author"],
                            "word_count": _ds["word_count"],
                            "tone": _t_info,
                            "modules": _ds["modules_df"].to_dict(orient="records"),
                            "ctas": _ds["cta_texts"][:8],
                            "h2_h3_outline": _ds["outline_df"].head(20).to_dict(orient="records"),
                            "internal_links_sample": _ds["internal_links_df"].head(15).to_dict(orient="records"),
                            "external_citations_sample": _ds["external_links_df"].head(10).to_dict(orient="records"),
                            "opening_excerpt": _ds["body_excerpt"][:2400],
                        }

                        if _ai_c1.button("Run Gemini Deep Qualitative Teardown", icon=":material/psychology:", key=f"btn_{_td_key}", width="stretch"):
                            with st.spinner(f"Analyzing {_ds['domain']}'s tone, modules, CTAs & linking strategy with Gemini..."):
                                _td_prompt = f"""You are Principal Competitive SEO & Content Strategist at Connext Global Solutions.
Analyze this LIVE SCRAPED competitor blog post strictly using the extracted HTML facts below (do not invent elements not in the data):
{json.dumps(_ds_payload, default=str)}

Deliver a sharp, practical teardown:
1. **Tone, Positioning & Reader Psychology** (how they speak to the buyer, persuasion hooks, strengths & blind spots)
2. **Content & Module Architecture Audit** (which extra UX/AEO modules they use well—tables, TOC, FAQs, CTAs, forms—and which critical AEO modules they missed)
3. **Internal Linking & Conversion Funnel Analysis** (which commercial pages they push from this article and how aggressively they convert)
4. **3 Concrete Ways Connext Can Beat This Exact Page** (using Connext's co-management model, verified Service Page `{_cnxt_svc_url}`, and Page 1 link hubs `{_cnxt_p1_list}`)."""
                                _td_txt, _td_mod = query_gemini_deep_ai(_td_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                                st.session_state[_td_key] = (_td_txt, _td_mod)

                        if _ai_c2.button("Generate Superior Counter-Article AEO Brief", icon=":material/auto_awesome:", type="primary", key=f"btn_{_cb_key}", width="stretch"):
                            with st.spinner(f"Drafting superior Connext counter-article AEO brief vs. {_ds['domain']}..."):
                                _cb_prompt = f"""You are Head of SEO & AEO Content Strategy at Connext Global Solutions (US-focused co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Build a superior Counter-Article AEO Brief to outrank this live-scraped competitor article:
{json.dumps(_ds_payload, default=str)}

Connext Internal Architecture:
- Vertical: {_infer_vert}
- Verified Connext Commercial Service Page: {_cnxt_svc_url}
- Verified Connext Page 1 Internal Link Hubs to weave in: {json.dumps(_cnxt_p1_list)}

Deliver:
1. **Exact Gaps to Exploit** (3 concrete weaknesses in the rival's modules, depth, proof, or tone)
2. **Winning Connext SEO Title (50–60 chars)** & **Meta Description (140–155 chars)**
3. **45-Word Citation-Ready AI Overview Opening Block** (neutral, authoritative, directly quotable)
4. **Superior H2/H3 Outline (7–9 sections)** + **Required Extra Modules** (e.g., Key Takeaways box, Comparison Table, FAQPage schema, inline CTA) that clearly outperform the rival's module set
5. **Internal Linking Blueprint** specifying exact anchor text to `{_cnxt_svc_url}` and Connext's Page 1 hubs."""
                                _cb_txt, _cb_mod = query_gemini_deep_ai(_cb_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                                st.session_state[_cb_key] = (_cb_txt, _cb_mod)

                        if _td_key in st.session_state:
                            _td_txt, _td_mod = st.session_state[_td_key]
                            if _td_txt:
                                with st.container(border=True):
                                    st.success(f"Gemini Qualitative Teardown (`{_td_mod}` • cached 24h)")
                                    st.markdown(_td_txt)
                            else:
                                st.error(_td_mod)

                        if _cb_key in st.session_state:
                            _cb_txt, _cb_mod = st.session_state[_cb_key]
                            if _cb_txt:
                                with st.container(border=True):
                                    st.success(f"Superior Connext Counter-Article AEO Brief (`{_cb_mod}` • cached 24h)")
                                    st.markdown(_cb_txt)
                                    st.download_button("Download Counter-Article Brief (.md)", _cb_txt.encode("utf-8"), file_name=f"connext_counter_brief_{_ds_slug}.md", mime="text/markdown", icon=":material/download:", key=f"dl_{_cb_key}")
                            else:
                                st.error(_cb_mod)
                    else:
                        st.caption("Connect your Google AI Studio Gemini key in Streamlit Secrets to unlock 1-Click Gemini Qualitative Teardowns & Counter-Article AEO Briefs.")
        elif _cb_meta_row is not None:
            # Show lightweight preview from sitemap scan before user clicks Deep-Scrape
            _h2_prev_l = _cb_meta_row["_h2_list"] if "_h2_list" in _cb_meta_row and isinstance(_cb_meta_row["_h2_list"], list) else []
            _xr1, _xr2 = st.columns([1.2, 1])
            with _xr1:
                st.markdown(
                    f"""<div class="cnxt-callout">
<strong>{html.escape(str(_cb_meta_row['Blog Headline']))}</strong><br/>
<strong>Quick Sitemap Preview:</strong> ~{int(_cb_meta_row.get('Est. Words', 0)):,} words • {int(_cb_meta_row.get('H2 Count', 0))} H2s • Schemas: <code>{html.escape(str(_cb_meta_row.get('Schemas', 'None')))}</code> • FAQ: <strong>{'Yes' if _cb_meta_row.get('Has FAQ?') else 'No'}</strong><br/>
<strong>Meta Summary:</strong> {html.escape(str(_cb_meta_row.get('Meta Summary', '—')))}<br/>
<em>Click <strong>Deep-Scrape Blog ($0)</strong> above to extract full editorial tone, opening overview, key stats, extra UX/AEO modules, CTAs, and every internal &amp; external page linked.</em>
</div>""",
                    unsafe_allow_html=True,
                )
            with _xr2:
                st.markdown("**Quick H2 Preview (From Sitemap Scan)**")
                if _h2_prev_l:
                    st.markdown("\n".join(f"- {h}" for h in _h2_prev_l))
                else:
                    st.caption("Click Deep-Scrape Blog ($0) to inspect full headings & page modules.")

    with r_sub2:
        _gt_g_end = _global_end_d
        _gt_g_start = _global_start_d if _global_start_d < _gt_g_end else (_gt_g_end - timedelta(days=6))
        _gt_global_tf_lbl = f"Match Global Date Picker ({_gt_g_start.strftime('%b %d')} – {_gt_g_end.strftime('%b %d, %Y')})"
        _gt_tf_labels = {
            _gt_global_tf_lbl: f"{_gt_g_start.strftime('%Y-%m-%d')} {_gt_g_end.strftime('%Y-%m-%d')}",
            "Last 30 Days": "today 1-m",
            "Last 90 Days": "today 3-m",
            "Last 12 Months": "today 12-m",
            "Last 5 Years": "today 5-y",
        }

        # Build comprehensive topic pool: 75+ curated Connext B2B topics + top 20 live surging GSC topics
        _live_gsc_gt_topics = []
        if not trends_df.empty:
            _live_gsc_gt_topics = [
                str(t).strip().lower()
                for t in trends_df.sort_values("impressions_7d", ascending=False)["topic"].head(20).tolist()
                if str(t).strip()
            ]
        _cat_pool = {**GOOGLE_TRENDS_TOPIC_LIBRARY}
        if _live_gsc_gt_topics:
            _cat_pool["Live Surging GSC Topics (Connext)"] = _live_gsc_gt_topics

        _all_gt_topics_ordered = []
        _seen_gt_opt = set()
        for _tlist in _cat_pool.values():
            for _t in _tlist:
                if _t not in _seen_gt_opt:
                    _seen_gt_opt.add(_t)
                    _all_gt_topics_ordered.append(_t)

        # Build dynamic preset packs (including Top 5 Surging from Live GSC)
        _gt_packs_live = {k: list(v) for k, v in GOOGLE_TRENDS_PRESET_PACKS.items()}
        _gt_packs_live["Top 5 Surging Topics From Live GSC"] = (
            _live_gsc_gt_topics[:5] if _live_gsc_gt_topics else GOOGLE_TRENDS_PRESET_PACKS["Core Connext Verticals (5)"]
        )

        if "gt_selected_topics" not in st.session_state:
            st.session_state["gt_selected_topics"] = list(_gt_packs_live["Core Connext Verticals (5)"])

        def _apply_gt_preset_pack():
            _chosen_pack = st.session_state.get("sel_gt_preset_pack", "Core Connext Verticals (5)")
            if _chosen_pack in _gt_packs_live:
                st.session_state["gt_selected_topics"] = list(_gt_packs_live[_chosen_pack])[:5]

        with st.container(border=True):
            st.markdown("#### :material/trending_up: Google Trends Topic Combiner & B2B Industry Radar")
            st.caption(
                f"Pick a 1-click strategic comparison pack OR mix and combine up to **5 topics** from **{len(_all_gt_topics_ordered)}** curated Connext B2B, location, model, competitor & live GSC topics. "
                "Strict on-demand execution — **0 credits spent** unless you explicitly choose a SerpApi mode."
            )

            # Row 1: Quick-Load Pack + Category Browser + Region + Window
            pr1, pr2, pr3, pr4 = st.columns([1.45, 1.35, 0.72, 0.88])
            pr1.selectbox(
                "Quick-Load Comparison Pack:",
                list(_gt_packs_live.keys()),
                index=0,
                key="sel_gt_preset_pack",
                on_change=_apply_gt_preset_pack,
                help="1-click strategic topic combinations. You can customize any topic in the selector below afterward.",
            )
            _cat_filter_opts = [f"All Categories ({len(_all_gt_topics_ordered)} Topics)"] + [
                f"{k} ({len(v)})" for k, v in _cat_pool.items()
            ]
            _sel_cat_lbl = pr2.selectbox(
                "Browse Topic Category:",
                _cat_filter_opts,
                index=0,
                key="sel_gt_cat_filter",
                help="Filter the selector below by vertical, delivery model, location, competitor, or live GSC — your already-picked topics stay selected so you can combine across categories.",
            )
            gt_geo = pr3.selectbox("Region:", ["US", "CA", "AU", "GB", "Worldwide"], index=0, key="gt_geo")
            gt_tf_lbl = pr4.selectbox("Timeframe:", list(_gt_tf_labels.keys()), index=0, key="gt_tf_lbl")
            gt_tf = _gt_tf_labels[gt_tf_lbl]

            # Build scoped multiselect options while always preserving currently selected topics (cross-category combining!)
            if _sel_cat_lbl.startswith("All Categories"):
                _ms_base_opts = _all_gt_topics_ordered
            else:
                _raw_cat_key = _sel_cat_lbl.rsplit(" (", 1)[0]
                _ms_base_opts = list(_cat_pool.get(_raw_cat_key, _all_gt_topics_ordered))

            _cur_picked = [t for t in st.session_state.get("gt_selected_topics", []) if str(t).strip()]
            _ms_options = list(dict.fromkeys(_cur_picked + _ms_base_opts))

            # Row 2: Big Multi-Select Topic Combiner + Optional Custom Topic Input
            ms_c1, ms_c2 = st.columns([2.55, 1.15])
            _picked_topics = ms_c1.multiselect(
                "Select & Combine Topics to Compare (Up to 5 — Searchable):",
                options=_ms_options,
                max_selections=5,
                key="gt_selected_topics",
                placeholder="Search any vertical, role, location, competitor, or GSC topic...",
            )
            _custom_gt_raw = ms_c2.text_input(
                "Optional Custom Topic(s):",
                placeholder="e.g., dental va, medical scribing",
                key="in_gt_custom_extra",
                help="Add comma-separated custom topics not in the list above (combined total capped at 5 per Google Trends limit).",
            )

            _extra_customs = [s.strip().lower() for s in _custom_gt_raw.split(",") if s.strip()]
            _combined_all = list(dict.fromkeys([t.strip().lower() for t in _picked_topics if t.strip()] + _extra_customs))
            if len(_combined_all) > 5:
                st.caption(f"Google Trends compares up to **5 topics** at once — using the first 5: `{', '.join(_combined_all[:5])}`.")
            seed_preview_list = _combined_all[:5]

            # Live visual preview of queued topics
            if seed_preview_list:
                _slot_chips = "".join(
                    f'<span class="cnxt-chip cnxt-chip-blue">{idx+1}. {html.escape(t)}</span>'
                    for idx, t in enumerate(seed_preview_list)
                )
                st.markdown(
                    f'<div class="cnxt-filter-chips"><span style="font-size:0.74rem;font-weight:600;color:#475569;">Queued Comparison ({len(seed_preview_list)}/5):</span>{_slot_chips}</div>',
                    unsafe_allow_html=True,
                )

            # Row 3: Credit-Safe Execution Mode Selector (On-Demand Only — Zero Wasted Credits!)
            _exec_modes = [
                "Free Trends + News ($0)",
                "News Headlines Only ($0)",
            ]
            if has_serpapi_secret:
                _exec_modes.extend([
                    "SerpApi Chart Only (1 Credit • 7d Cache)",
                    "SerpApi Chart + Rising Queries (2 Credits • 7d Cache)",
                ])
            _gt_mode = render_segmented(
                "Execution & Credit Mode:",
                _exec_modes,
                default="Free Trends + News ($0)",
                key="seg_gt_exec_mode",
            )

            _rising_focus_kw = seed_preview_list[0] if seed_preview_list else ""
            if _gt_mode == "SerpApi Chart + Rising Queries (2 Credits • 7d Cache)" and len(seed_preview_list) >= 2:
                _rf1, _rf2 = st.columns([1.8, 2.2])
                _rising_focus_kw = _rf1.selectbox(
                    "Focus Topic for Rising Breakout Queries (2nd Credit):",
                    seed_preview_list,
                    index=0,
                    key="sel_gt_rising_focus",
                )
                _rf2.caption("Credit #1 pulls the full 5-topic comparison chart. Credit #2 pulls Rising Breakout Queries specifically for your chosen focus topic (both cached 7 days).")

            # Row 4: News Radar Controls
            nf1, nf2, nf3 = st.columns([1.55, 0.85, 1.15])
            news_vert = nf1.selectbox("B2B Industry News Feed:", list(INDUSTRY_NEWS_FEEDS.keys()), index=0, key="sel_news_vert")
            _news_win_map = {"Last 7 Days": 7, "Last 14 Days": 14, "Last 30 Days": 30}
            news_win_lbl = nf2.selectbox("News Window:", list(_news_win_map.keys()), index=1, key="sel_news_win")
            news_win_days = _news_win_map[news_win_lbl]
            with nf3:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                hide_news_spam = st.checkbox("Filter PR & Directory Spam", value=True, key="chk_hide_news_spam")

            # Live $0 Google Trends Explore Deep Link
            _geo_url_param = "" if gt_geo == "Worldwide" else f"&geo={urllib.parse.quote(gt_geo)}"
            gt_explore_url = f"https://trends.google.com/trends/explore?date={urllib.parse.quote(gt_tf)}{_geo_url_param}&q={urllib.parse.quote(','.join(seed_preview_list or ['bpo outsourcing']))}"

            _btn_label_map = {
                "Free Trends + News ($0)": "Run Free Trends & News ($0)",
                "News Headlines Only ($0)": "Load B2B News Only ($0)",
                "SerpApi Chart Only (1 Credit • 7d Cache)": "Run SerpApi Chart + News (1 Credit)",
                "SerpApi Chart + Rising Queries (2 Credits • 7d Cache)": "Run Full Trends + Rising Queries (2 Credits)",
            }
            _run_btn_lbl = _btn_label_map.get(_gt_mode, "Run Trends & Industry Headlines")
            _need_topics = _gt_mode != "News Headlines Only ($0)"

            gb1, gb2, gb3 = st.columns([1.75, 1.25, 0.72])
            _do_load_gt = gb1.button(
                _run_btn_lbl,
                icon=":material/trending_up:",
                type="primary",
                key="btn_load_gt",
                width="stretch",
                disabled=(_need_topics and not bool(seed_preview_list)),
            )
            gb2.link_button("Open Live in Google Trends ↗", gt_explore_url, icon=":material/open_in_new:", width="stretch")
            _do_clr_gt = gb3.button("Clear Cache", icon=":material/delete_sweep:", key="btn_clr_gt", width="stretch")

        if _do_clr_gt:
            fetch_free_google_trends_b2b.clear()
            fetch_serpapi_google_trends_b2b.clear()
            fetch_b2b_industry_trending_feed.clear()
            for _kpop in (
                "gt_iot_df", "gt_ris_df", "gt_scorecard_df", "gt_notes", "b2b_news_df",
                "gt_loaded", "gem_news_angles", "gt_geo_used", "gt_tf_lbl_used",
                "gt_seeds_used", "gt_mode_used", "gt_gsc_span_used", "b2b_news_days_used", "b2b_news_vert_lbl", "b2b_news_spam_used",
            ):
                st.session_state.pop(_kpop, None)
            for _dk in [k for k in list(st.session_state.keys()) if str(k).startswith("gem_news_angles_")]:
                st.session_state.pop(_dk, None)
            st.rerun()

        if _do_load_gt:
            seed_tup = tuple(seed_preview_list)
            with st.spinner(f"Executing '{_gt_mode}'..."):
                if _gt_mode == "News Headlines Only ($0)":
                    iot_d, ris_d, g_n = pd.DataFrame(), pd.DataFrame(), ["Loaded B2B Industry News only ($0 — Google Trends skipped to save credits)."]
                elif _gt_mode == "Free Trends + News ($0)":
                    iot_d, ris_d, g_n = fetch_free_google_trends_b2b(seed_tup, geo=gt_geo, timeframe=gt_tf, strict_b2b=strict_b2b_filter)
                elif _gt_mode == "SerpApi Chart Only (1 Credit • 7d Cache)" and has_serpapi_secret:
                    iot_d, ris_d, g_n = fetch_serpapi_google_trends_b2b(
                        str(st.secrets["serpapi"]["api_key"]).strip(),
                        seed_tup,
                        geo=gt_geo,
                        timeframe=gt_tf,
                        strict_b2b=strict_b2b_filter,
                        include_rising=False,
                    )
                elif _gt_mode == "SerpApi Chart + Rising Queries (2 Credits • 7d Cache)" and has_serpapi_secret:
                    iot_d, ris_d, g_n = fetch_serpapi_google_trends_b2b(
                        str(st.secrets["serpapi"]["api_key"]).strip(),
                        seed_tup,
                        geo=gt_geo,
                        timeframe=gt_tf,
                        strict_b2b=strict_b2b_filter,
                        include_rising=True,
                        rising_focus_kw=_rising_focus_kw,
                    )
                else:
                    iot_d, ris_d, g_n = pd.DataFrame(), pd.DataFrame(), ["Select at least one B2B topic above to chart Google Trends."]

                if not ris_d.empty:
                    sm_s, sm_l = [], []
                    for _, rr in ris_d.iterrows():
                        vert_r = classify_sector(rr["Rising B2B Query"])
                        chk = check_topic_against_sitemap(rr["Rising B2B Query"], "", vert_r, live_set, live_df, live_vec, live_mat)
                        sm_s.append("Already Covered" if chk["already_exists_in_sitemap"] else "New Topic Gap")
                        sm_l.append(chk["best_money_url"])
                    ris_d["Connext Status"] = sm_s
                    ris_d["Target Service Page"] = sm_l

                sc_d = build_google_trends_scorecard(iot_d, live_set, live_df, live_vec, live_mat, raw_df) if not iot_d.empty else pd.DataFrame()

                st.session_state["gt_iot_df"] = iot_d
                st.session_state["gt_ris_df"] = ris_d
                st.session_state["gt_scorecard_df"] = sc_d
                st.session_state["gt_notes"] = g_n
                st.session_state["b2b_news_df"] = fetch_b2b_industry_trending_feed(news_vert, hide_pr_spam=hide_news_spam, days_window=news_win_days)
                st.session_state["b2b_news_vert_lbl"] = news_vert
                st.session_state["b2b_news_days_used"] = news_win_days
                st.session_state["b2b_news_spam_used"] = bool(hide_news_spam)
                st.session_state["gt_geo_used"] = gt_geo
                st.session_state["gt_tf_lbl_used"] = gt_tf_lbl
                st.session_state["gt_seeds_used"] = seed_tup
                st.session_state["gt_mode_used"] = _gt_mode
                st.session_state["gt_gsc_span_used"] = int(_global_span_days)
                st.session_state["gt_loaded"] = True

        if not st.session_state.get("gt_loaded"):
            st.info(
                "Choose a **Quick-Load Comparison Pack** or combine up to **5 topics** from the selector above, pick your credit-safe mode "
                "(**Free $0**, **News Only $0**, **1-Credit Chart**, or **2-Credit Full**), and click **Run** — or click **Open Live in Google Trends ↗** anytime at $0."
            )
        else:
            iot_df = st.session_state.get("gt_iot_df", pd.DataFrame())
            ris_df = st.session_state.get("gt_ris_df", pd.DataFrame())
            sc_df = st.session_state.get("gt_scorecard_df", pd.DataFrame())
            b2b_news_df = st.session_state.get("b2b_news_df", pd.DataFrame())
            gt_notes_list = st.session_state.get("gt_notes") or []
            _used_geo = st.session_state.get("gt_geo_used", gt_geo)
            _used_tf_lbl = st.session_state.get("gt_tf_lbl_used", gt_tf_lbl)
            _used_seeds = st.session_state.get("gt_seeds_used", tuple(seed_preview_list))
            _used_mode = st.session_state.get("gt_mode_used", _gt_mode)
            _used_news_days = int(st.session_state.get("b2b_news_days_used", news_win_days))
            _used_news_vert = st.session_state.get("b2b_news_vert_lbl", news_vert)
            _used_news_spam = bool(st.session_state.get("b2b_news_spam_used", hide_news_spam))
            _used_gsc_span = int(st.session_state.get("gt_gsc_span_used", _global_span_days))

            if (
                (_used_geo != gt_geo)
                or (_used_tf_lbl != gt_tf_lbl)
                or (_used_mode != _gt_mode)
                or (_used_seeds != tuple(seed_preview_list) and _gt_mode != "News Headlines Only ($0)")
                or (_used_news_days != news_win_days)
                or (_used_news_vert != news_vert)
                or (_used_news_spam != bool(hide_news_spam))
                or (not sc_df.empty and _used_gsc_span != int(_global_span_days))
            ):
                st.info(
                    f"Showing previously loaded results (**{_used_geo} • {_used_tf_lbl}**, News: **Last {_used_news_days}d**). "
                    f"Click **{_run_btn_lbl}** above to run your updated combination."
                )

            _lead_gt_kw, _lead_gt_avg = "—", 0
            _mom_win_kw, _mom_win_lbl = "—", "—"
            if not sc_df.empty:
                _lead_gt_kw = trunc_text(str(sc_df.iloc[0]["Topic"]).title(), 26)
                _lead_gt_avg = int(round(float(sc_df.iloc[0]["Avg Interest"])))
                _m_best = sc_df.sort_values("_mom_num", ascending=False).iloc[0]
                _mom_win_kw = trunc_text(str(_m_best["Topic"]).title(), 24)
                _mom_win_lbl = str(_m_best["Momentum"])
            _news_cnt = len(b2b_news_df)
            _news_srcs = int(b2b_news_df["Source"].nunique()) if not b2b_news_df.empty else 0
            _gt_gaps_cnt = int((ris_df["Connext Status"] == "New Topic Gap").sum()) if (not ris_df.empty and "Connext Status" in ris_df.columns) else 0
            _sc_gaps_cnt = int((sc_df["Connext Status"] == "New Topic Gap").sum()) if (not sc_df.empty and "Connext Status" in sc_df.columns) else 0

            render_kpi_strip([
                {
                    "label": "Demand Leader",
                    "icon": "trending",
                    "value": f"{_lead_gt_avg}/100" if not sc_df.empty else ("News Only" if _used_mode == "News Headlines Only ($0)" else "Rate-Limited"),
                    "pill": _used_geo,
                    "tone": "ok" if not sc_df.empty else "warn",
                    "sub": f"{_lead_gt_kw}" if not sc_df.empty else "Switch to SerpApi 1-Credit or Open Live ↗",
                },
                {
                    "label": "Fastest Momentum",
                    "icon": "zap",
                    "value": _mom_win_lbl if not sc_df.empty else "—",
                    "pill": "2ND VS 1ST HALF",
                    "tone": "blue" if not sc_df.empty else "warn",
                    "sub": f"{_mom_win_kw}" if not sc_df.empty else f"{_sc_gaps_cnt} sitemap gaps in selection",
                },
                {
                    "label": "Rising Breakout Queries",
                    "icon": "sparkles",
                    "value": f"{len(ris_df):,}",
                    "pill": f"{_gt_gaps_cnt} GAPS",
                    "tone": "ai" if _gt_gaps_cnt > 0 else "blue",
                    "sub": "Checked against connextglobal.com/sitemap.xml",
                },
                {
                    "label": "Verified B2B Headlines",
                    "icon": "file",
                    "value": f"{_news_cnt:,}",
                    "pill": f"LAST {_used_news_days}D",
                    "tone": "ok" if _news_cnt > 0 else "blue",
                    "sub": f"Across {_news_srcs} sources ({trunc_text(_used_news_vert, 22)})",
                },
            ])

            _gt_findings = []
            if not sc_df.empty:
                _top_r = sc_df.iloc[0]
                _gt_findings.append({
                    "tag": "DEMAND LEADER",
                    "tone": "ok",
                    "title": f"Highest Search Volume ({_used_geo}): {trunc_text(str(_top_r['Topic']).title(), 36)}",
                    "body_html": f"Averaged <strong>{_top_r['Avg Interest']:.1f}/100</strong> ({_top_r['Demand Share (%)']:.0f}% relative share, peak <strong>{_top_r['Peak']}</strong> on {html.escape(str(_top_r['Peak Date']))}). Connext GSC ({_used_gsc_span}d): <strong>{int(_top_r.get('Connext GSC Impr.', _top_r.get('Connext GSC 30d Impr.', 0))):,}</strong> impr. ({html.escape(str(_top_r['Connext Google Rank']))}).",
                    "action": f"Route paid & organic demand to {url_to_path(str(_top_r['Target Connext Page']))}",
                })
                _m_top = sc_df.sort_values("_mom_num", ascending=False).iloc[0]
                _gap_rows = sc_df[sc_df["Connext Status"] == "New Topic Gap"]
                if not _gap_rows.empty:
                    _g0 = _gap_rows.iloc[0]
                    _gt_findings.append({
                        "tag": "CONTENT GAP",
                        "tone": "warn",
                        "title": f"Gap in Compared Topics: {trunc_text(str(_g0['Topic']).title(), 34)}",
                        "body_html": f"<strong>{html.escape(str(_g0['Topic']))}</strong> averaged <strong>{_g0['Avg Interest']:.1f}/100</strong> ({html.escape(str(_g0['Momentum']))} momentum) with no dedicated match in <code>sitemap.xml</code>.",
                        "action": f"Publish a dedicated guide & link to {url_to_path(str(_g0['Target Connext Page']))}",
                    })
                else:
                    _gt_findings.append({
                        "tag": "MOMENTUM SHIFT",
                        "tone": "ai",
                        "title": f"Fastest Accelerating: {trunc_text(str(_m_top['Topic']).title(), 34)} ({_m_top['Momentum']})",
                        "body_html": f"Second-half vs. first-half interest shifted <strong>{html.escape(str(_m_top['Momentum']))}</strong> over <strong>{html.escape(_used_tf_lbl)}</strong> (latest score: <strong>{_m_top['Latest']}/100</strong>).",
                        "action": "Prioritize this topic for Paid Search & fresh Q&A content updates",
                    })
            elif _used_mode != "News Headlines Only ($0)":
                _gt_findings.append({
                    "tag": "CLOUD IP LIMIT ($0)",
                    "tone": "warn",
                    "title": "Free Google Trends Rate-Limited on Cloud IP (0 Credits Used)",
                    "body_html": "No SerpApi credits were spent. Click <strong>Open Live in Google Trends ↗</strong> for free in your browser, or select <strong>SerpApi Chart Only (1 Credit • 7d Cache)</strong> above.",
                    "action": "Use 1-Credit Chart Only mode to save 50% vs. full scan",
                })
            if not b2b_news_df.empty:
                _n0 = b2b_news_df.iloc[0]
                _top_nv = b2b_news_df["Vertical"].value_counts().index[0]
                _gt_findings.append({
                    "tag": "INDUSTRY PULSE",
                    "tone": "blue",
                    "title": f"Latest Story ({_n0['Date']}) • Top Vertical: {trunc_text(str(_top_nv), 24)}",
                    "body_html": f"Newest headline from <strong>{html.escape(str(_n0['Source']))}</strong>: <em>&ldquo;{html.escape(trunc_text(str(_n0['Trending B2B Headline']), 65))}&rdquo;</em>.",
                    "action": "Generate timely blog & LinkedIn angles combining Trends + News below",
                })
            _gt_ctx = {
                "region": _used_geo,
                "window": _used_tf_lbl,
                "compared_topics": list(_used_seeds),
                "scorecard": sc_df.drop(columns=["_mom_num"], errors="ignore").to_dict(orient="records") if not sc_df.empty else [],
                "rising_queries": ris_df.head(8).to_dict(orient="records") if not ris_df.empty else [],
                "top_headlines": b2b_news_df.head(8)[["Date", "Trending B2B Headline", "Vertical", "Source"]].to_dict(orient="records") if not b2b_news_df.empty else [],
            }
            render_ai_insights_panel("gt_news", "Google Trends & B2B Industry Findings", _gt_findings, _gt_ctx, gemini_secret_key, auto_run_gemini_insights)

            if gt_notes_list:
                st.caption(" • ".join(gt_notes_list))

            if not iot_df.empty and not sc_df.empty:
                _gc1, _gc2 = st.columns([1.48, 1.0])
                with _gc1:
                    with st.container(border=True):
                        st.markdown(f"#### :material/show_chart: Relative Search Interest ({_used_geo} • {_used_tf_lbl})")
                        fig_gt = px.line(
                            iot_df, x="date", y="interest_score", color="keyword",
                            color_discrete_sequence=[CNXT_COLORS["blue"], CNXT_COLORS["sun"], CNXT_COLORS["teal"], CNXT_COLORS["indigo"], CNXT_COLORS["red"]],
                            labels={"date": "", "interest_score": "Search Interest (0–100)", "keyword": ""},
                        )
                        fig_gt.update_traces(line=dict(width=2.4, shape="spline"))
                        fig_gt.update_layout(margin=dict(l=8, r=8, t=8, b=48), xaxis=dict(tickformat="%b %d"))
                        st.plotly_chart(style_plotly_light(fig_gt, height=325, legend_bottom=True, unified_hover=True), width="stretch")
                with _gc2:
                    with st.container(border=True):
                        st.markdown("#### :material/leaderboard: Demand Share & Momentum")
                        _bar_sc = sc_df.sort_values("Avg Interest", ascending=True).copy()
                        _bar_sc["bar_lbl"] = _bar_sc.apply(lambda r: f"{r['Avg Interest']:.0f}/100 ({r['Momentum']})", axis=1)
                        fig_sc = px.bar(
                            _bar_sc, x="Avg Interest", y="Topic", orientation="h", text="bar_lbl",
                            color_discrete_sequence=[CNXT_COLORS["blue"]],
                            labels={"Avg Interest": "Avg Interest (0–100)", "Topic": ""},
                        )
                        fig_sc.update_traces(textposition="outside", cliponaxis=False)
                        _max_bi = max(float(_bar_sc["Avg Interest"].max()), 10.0)
                        fig_sc.update_layout(margin=dict(l=4, r=92, t=8, b=32), xaxis=dict(range=[0, _max_bi * 1.38]))
                        st.plotly_chart(style_plotly_light(fig_sc, height=325), width="stretch")

                with st.container(border=True):
                    _sh1, _sh2 = st.columns([2.6, 1.1])
                    _sh1.markdown("#### :material/compare_arrows: Topic Momentum & Connext Readiness Scorecard")
                    _gt_wb_bytes = build_enterprise_excel_bytes({
                        "Topic Scorecard": sc_df.drop(columns=["_mom_num"], errors="ignore"),
                        "Daily Interest Curves": iot_df,
                        "Rising Breakout Queries": ris_df,
                        "B2B Industry News": b2b_news_df,
                    })
                    _sh2.download_button(
                        "Export Trends Workbook (.xlsx)",
                        _gt_wb_bytes,
                        file_name=f"connext_google_trends_{_used_geo}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/download:",
                        key="dl_gt_workbook",
                        width="stretch",
                    )
                    st.dataframe(
                        sc_df.drop(columns=["_mom_num"], errors="ignore"),
                        width="stretch",
                        hide_index=True,
                        key="tbl_gt_scorecard",
                        column_config={
                            "Avg Interest": st.column_config.NumberColumn("Avg /100", format="%.1f", help="Google Trends relative search popularity (0–100) compared against the other selected topics."),
                            "Demand Share (%)": st.column_config.NumberColumn("Share %", format="%.1f%%", help="Share of combined search interest among the topics you compared."),
                            "Momentum": st.column_config.TextColumn("Momentum", help="2nd half vs. 1st half change in search interest during the selected timeframe."),
                            "Connext GSC Impr.": st.column_config.NumberColumn(f"GSC {_used_gsc_span}d Impr.", format="%d", help="Actual times Connext appeared on Google for this topic during the Global Date Period active when this scan ran."),
                            "Connext Google Rank": st.column_config.TextColumn("Connext Rank", help="Connext's average unpaid Google position for this topic (#1–#10 is Page 1)."),
                            "Target Connext Page": st.column_config.LinkColumn("Target Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)", help="Recommended commercial Connext page to capture demand for this topic."),
                        },
                    )

            if not ris_df.empty:
                with st.container(border=True):
                    st.markdown(f"#### :material/bolt: Rising B2B Breakout Queries ({len(ris_df)})")
                    st.dataframe(
                        ris_df,
                        width="stretch",
                        hide_index=True,
                        key="tbl_gt_r",
                        column_config={
                            "Target Service Page": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                        },
                    )
                    st.download_button(
                        "Download Rising Breakout Queries CSV",
                        ris_df.to_csv(index=False).encode("utf-8"),
                        file_name="connext_google_trends_rising_queries.csv",
                        mime="text/csv",
                        icon=":material/download:",
                        key="dl_gt_rising_csv",
                    )

            if not b2b_news_df.empty:
                with st.container(border=True):
                    _nh_c1, _nh_c2 = st.columns([2.2, 1.1])
                    _nh_c1.markdown(f"#### :material/newspaper: Live B2B Industry Trend Headlines — {_used_news_vert} ({len(b2b_news_df)})")
                    _news_q = _nh_c2.text_input("Filter Headlines:", placeholder="e.g., hipaa, ai, colombia", key="in_b2b_news_filter", label_visibility="collapsed")
                    _view_news = b2b_news_df.copy()
                    if _news_q.strip():
                        _ni, _ne = _parse_search_terms(_news_q)
                        _view_news = _view_news[_view_news.apply(lambda r: _matches_search_terms(f"{r['Trending B2B Headline']} {r['Vertical']} {r['Source']}", _ni, _ne), axis=1)]
                    st.dataframe(
                        _view_news,
                        width="stretch",
                        hide_index=True,
                        key="tbl_b2b_news",
                        column_config={
                            "Trending B2B Headline": st.column_config.TextColumn("Trending B2B Headline", width="large"),
                            "Article Link": st.column_config.LinkColumn("Article", display_text="Read ↗"),
                        },
                    )
                    _nb1, _nb2 = st.columns([1.1, 1.6])
                    _nb1.download_button(
                        "Download B2B Industry News CSV",
                        _view_news.to_csv(index=False).encode("utf-8"),
                        file_name="connext_b2b_industry_news.csv",
                        mime="text/csv",
                        disabled=_view_news.empty,
                        key="dl_b2b_news",
                        icon=":material/download:",
                    )
                    _na_state_k = make_stable_key("gem_news_angles", _used_geo, _used_tf_lbl, _used_seeds, _used_news_vert, _used_news_days, _news_q.strip().lower())
                    if gemini_secret_key and _nb2.button("Generate 3 Campaign & Newsjacking Angles (Gemini AI)", icon=":material/auto_awesome:", type="primary", disabled=(_view_news.empty and sc_df.empty), key="btn_gem_news_angles"):
                        with st.spinner("Synthesizing Google Trends momentum + B2B headlines into Connext campaign angles..."):
                            _nh_snap = _view_news.head(10)[["Date", "Trending B2B Headline", "Vertical", "Source"]].to_dict(orient="records") if not _view_news.empty else []
                            _sc_snap = sc_df.drop(columns=["_mom_num"], errors="ignore").to_dict(orient="records") if not sc_df.empty else []
                            _nh_prompt = f"""You are Content & Paid Growth Strategy Lead at Connext Global Solutions (US co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Review these live market signals:
- Google Trends Topic Comparison ({_used_geo} • {_used_tf_lbl}): {json.dumps(_sc_snap, indent=2)}
- Latest B2B Industry Headlines (Last {_used_news_days}d): {json.dumps(_nh_snap, indent=2)}

Propose **3 timely Blog, LinkedIn & Paid Search Angles** for Connext:
For each angle, provide:
- **Working Headline / Campaign Hook**
- **Market Signal** (which Google Trends momentum shift or news headline it leverages)
- **Connext Co-Management POV** (2 concise sentences)
- **Best Commercial Service Page CTA**"""
                            _na_txt, _na_mod = query_gemini_deep_ai(_nh_prompt, gemini_secret_key, mode="balanced")
                            st.session_state[_na_state_k] = (_na_txt, _na_mod)
                    if _na_state_k in st.session_state:
                        _na_txt, _na_mod = st.session_state[_na_state_k]
                        if _na_txt:
                            st.success(f"Campaign & Newsjacking Angles generated via `{_na_mod}` (cached 24h)")
                            st.markdown(_na_txt)
                        else:
                            st.error(_na_mod)
            elif iot_df.empty and ris_df.empty:
                st.info("No Google Trends or industry news rows were returned right now. Try adjusting your topics or switching to **SerpApi Chart Only (1 Credit)**.")

    with r_sub3:
        if has_bing_secret:
            with st.container(border=True):
                st.markdown("#### :material/language: Bing & ChatGPT / Copilot Search Performance ($0)")
                st.caption("Bing Webmaster Tools powers Microsoft Copilot & ChatGPT Search discovery. Spot Bing-unique queries & Top-3 citation wins.")
                _bing_win_map = {"Recent ~14 Days (2 WMT periods)": 2, "Recent ~28 Days (4 WMT periods)": 4, "Recent ~60 Days (8 WMT periods)": 8, "All Available WMT History": 0}
                _b_top1, _b_top2, _b_top3 = st.columns([1.65, 1.35, 0.75])
                _bing_win_lbl = _b_top1.selectbox("Bing Lookback Window:", list(_bing_win_map.keys()), index=0, key="sel_bing_win")
                _bing_periods = _bing_win_map[_bing_win_lbl]
                with _b_top2:
                    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                    _do_ref_bing = st.button("Load / Refresh Bing Queries", icon=":material/sync:", type="primary", key="btn_ref_bing", width="stretch")
                with _b_top3:
                    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                    _do_clr_bing = st.button("Clear Cache", icon=":material/delete_sweep:", key="btn_clr_bing", width="stretch")

            if _do_clr_bing:
                fetch_free_bing_webmaster_queries.clear()
                for _kpop in ("bing_wmt_df", "bing_wmt_stat", "bing_wmt_win_used"):
                    st.session_state.pop(_kpop, None)
                st.rerun()

            if _do_ref_bing:
                with st.spinner("Syncing Bing Webmaster Tools (~8s)..."):
                    bdf, b_stat = fetch_free_bing_webmaster_queries(
                        str(st.secrets["bing"]["api_key"]),
                        st.secrets["bing"].get("site_url", "https://connextglobal.com/"),
                        brand_regex,
                        exclude_local_ph,
                        custom_negatives,
                        strict_b2b_filter,
                        recent_periods=_bing_periods,
                    )
                    if not bdf.empty:
                        _gsc_q_set = set(raw_df_full["query"].unique().tolist()) if not raw_df_full.empty else set()
                        bdf["In Google GSC?"] = bdf["query"].apply(lambda q: "Also in GSC" if q in _gsc_q_set else "Bing-Unique")
                        bdf["Target Service Page"] = bdf.apply(
                            lambda r: check_topic_against_sitemap(r["query"], "", r["vertical"], live_set, live_df, live_vec, live_mat)["best_money_url"],
                            axis=1,
                        )
                    st.session_state["bing_wmt_df"] = bdf
                    st.session_state["bing_wmt_stat"] = b_stat
                    st.session_state["bing_wmt_win_used"] = _bing_win_lbl

            if "bing_wmt_stat" not in st.session_state:
                st.info("Click **Load / Refresh Bing Queries** above to pull real Bing Search impressions, clicks, rankings, and Bing-unique Copilot/ChatGPT queries ($0).")
            else:
                bing_df = st.session_state.get("bing_wmt_df", pd.DataFrame())
                if bing_df.empty:
                    st.warning(st.session_state["bing_wmt_stat"])
                else:
                    _b_impr = int(bing_df["bing_impr_recent"].sum())
                    _b_clks = int(bing_df["bing_clicks"].sum())
                    _b_top3 = int(((bing_df["bing_rank"] > 0) & (bing_df["bing_rank"] <= 3.0)).sum())
                    _b_sd = int(((bing_df["bing_rank"] > 3.0) & (bing_df["bing_rank"] <= 15.0)).sum())
                    _b_uniq = int((bing_df["In Google GSC?"] == "Bing-Unique").sum()) if "In Google GSC?" in bing_df.columns else 0
                    st.caption(st.session_state.get("bing_wmt_stat", ""))
                    if st.session_state.get("bing_wmt_win_used") and st.session_state["bing_wmt_win_used"] != _bing_win_lbl:
                        st.info(f"Showing cached **{st.session_state['bing_wmt_win_used']}** Bing data. Click **Load / Refresh Bing Queries** above to update for **{_bing_win_lbl}**.")
                    render_kpi_strip([
                        {"label": "B2B Bing Queries", "icon": "globe", "value": f"{len(bing_df):,}", "pill": "BING WMT", "tone": "blue", "sub": f"{_b_uniq} Bing-unique (not seen in Google GSC)"},
                        {"label": "Recent Bing Impressions", "icon": "eye", "value": f"{_b_impr:,}", "pill": f"{_b_clks:,} CLICKS", "tone": "ok", "sub": f"Blended Bing CTR: {round((_b_clks / max(_b_impr, 1)) * 100, 2):.2f}%"},
                        {"label": "Top 3 Bing Rankings", "icon": "rank", "value": f"{_b_top3:,}", "pill": "COPILOT / GPT", "tone": "ai", "sub": "High citation probability in ChatGPT Search"},
                        {"label": "Striking Distance (#4–15)", "icon": "zap", "value": f"{_b_sd:,}", "pill": "QUICK WINS", "tone": "warn", "sub": "Push to Top 3 for Bing & Copilot visibility"},
                    ])

                    _bf_list = []
                    _b0 = bing_df.iloc[0]
                    _bf_list.append({
                        "tag": "TOP BING DEMAND",
                        "tone": "blue",
                        "title": f"Lead Bing Query: {trunc_text(str(_b0['query']).title(), 38)}",
                        "body_html": f"<strong>{int(_b0['bing_impr_recent']):,}</strong> recent impr., <strong>{int(_b0['bing_clicks']):,}</strong> clicks ({fmt_signed_pct(_b0['growth_pct'])}) at <strong>{html.escape(str(_b0['bing_rank_label']))}</strong> in <strong>{html.escape(str(_b0['vertical']))}</strong>.",
                        "action": f"Reinforce page depth & Bing Ads coverage for {url_to_path(str(_b0.get('Target Service Page', '/our-service-model')))}",
                    })
                    if _b_uniq > 0:
                        _u0 = bing_df[bing_df["In Google GSC?"] == "Bing-Unique"].iloc[0]
                        _bf_list.append({
                            "tag": "BING-UNIQUE SIGNAL",
                            "tone": "ai",
                            "title": f"{_b_uniq} Queries Seen Only on Bing / Copilot",
                            "body_html": f"Top Bing-only query missing from your Google GSC window: <strong>&ldquo;{html.escape(str(_u0['query']))}&rdquo;</strong> ({int(_u0['bing_impr_recent']):,} impr., {html.escape(str(_u0['bing_rank_label']))}).",
                            "action": "Add these Bing-unique phrases to Microsoft Ads & AEO FAQ sections",
                        })
                    _b_ctx = {
                        "total_bing_queries": len(bing_df),
                        "top3_count": _b_top3,
                        "bing_unique_count": _b_uniq,
                        "top_10_bing": bing_df.head(10)[["query", "vertical", "bing_impr_recent", "bing_clicks", "growth_pct", "bing_rank_label"]].to_dict(orient="records"),
                    }
                    render_ai_insights_panel("bing_wmt", "Bing & ChatGPT Search Findings", _bf_list, _b_ctx, gemini_secret_key, auto_run_gemini_insights)

                    with st.container(border=True):
                        _bf1, _bf2, _bf3 = st.columns([1.2, 1.0, 1.1])
                        _b_verts = ["All Verticals"] + sorted(bing_df["vertical"].unique().tolist())
                        _sel_bv = _bf1.selectbox("Vertical:", _b_verts, key="sel_bing_vert")
                        _sel_buniq = _bf2.selectbox("GSC Overlap:", ["All Bing Queries", "Bing-Unique Only", "Also in Google GSC"], key="sel_bing_uniq")
                        _b_q_in = _bf3.text_input("Search Bing Queries:", placeholder="e.g., call center, -meaning", key="in_bing_search")

                        _bview = bing_df.copy()
                        if _sel_bv != "All Verticals":
                            _bview = _bview[_bview["vertical"] == _sel_bv]
                        if _sel_buniq == "Bing-Unique Only" and "In Google GSC?" in _bview.columns:
                            _bview = _bview[_bview["In Google GSC?"] == "Bing-Unique"]
                        elif _sel_buniq == "Also in Google GSC" and "In Google GSC?" in _bview.columns:
                            _bview = _bview[_bview["In Google GSC?"] == "Also in GSC"]
                        if _b_q_in.strip():
                            _bi, _be = _parse_search_terms(_b_q_in)
                            _bview = _bview[_bview["query"].apply(lambda q: _matches_search_terms(q, _bi, _be))]

                        _bview["Growth"] = _bview["growth_pct"].apply(fmt_signed_pct)
                        st.caption(f"Showing **{len(_bview):,}** of **{len(bing_df):,}** non-branded B2B Bing queries.")
                        _b_cols = [c for c in ["query", "vertical", "funnel", "In Google GSC?", "bing_impr_recent", "bing_clicks", "Growth", "bing_rank_label", "Target Service Page"] if c in _bview.columns]
                        st.dataframe(
                            _bview[_b_cols],
                            width="stretch",
                            hide_index=True,
                            key="tbl_bing",
                            column_config={
                                "query": st.column_config.TextColumn("Bing Query", width="medium"),
                                "vertical": "Vertical",
                                "funnel": "Funnel",
                                "bing_impr_recent": st.column_config.NumberColumn("Recent Impr.", format="%d"),
                                "bing_clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                                "bing_rank_label": "Bing Rank",
                                "Target Service Page": st.column_config.LinkColumn("Target Service Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                            },
                        )
                        st.download_button(
                            "Download Bing Search Queries CSV",
                            _bview[_b_cols].to_csv(index=False).encode("utf-8"),
                            file_name="connext_bing_search_queries.csv",
                            mime="text/csv",
                            disabled=_bview.empty,
                            key="dl_bing",
                            icon=":material/download:",
                        )
        else:
            st.markdown("""<div class="cnxt-callout"><strong>Connect Free Bing Webmaster Tools ($0):</strong> Go to <strong>bing.com/webmasters → Settings → API Access → Generate API Key</strong>, then add <code>[bing]</code> with <code>api_key</code> and <code>site_url = "https://connextglobal.com/"</code> in Streamlit Secrets.</div>""", unsafe_allow_html=True)

    with r_sub4:
        with st.container(border=True):
            st.markdown("#### :material/forum: Autocomplete Question Miner & Reddit B2B Pain-Point Finder")
            rc1, rc2, rc3 = st.columns([1.3, 1.3, 0.9])
            seed_options = trends_df["topic"].tolist() if not trends_df.empty else ["medical billing outsourcing", "offshore accounting", "virtual assistant outsourcing", "nearshore software developers"]
            picked_seed = rc1.selectbox("Pick Surging GSC Topic:", seed_options, key="sel_res_seed")
            custom_seed = rc2.text_input("Or Type Custom B2B Topic:", placeholder="e.g., dental billing outsourcing", key="in_res_seed")
            active_seed = (custom_seed.strip() or picked_seed or "").strip()
            with rc3:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                _do_mine = st.button("Mine Questions & Reddit", icon=":material/forum:", type="primary", disabled=not bool(active_seed), key="btn_mine_res", width="stretch")

            _opt_c0, _opt_c1, _opt_c2 = st.columns([0.95, 1.45, 0.9])
            _red_tf_map = {"Past Year": "year", "Past 30 Days": "month", "All Time": "all"}
            _red_tf_lbl = _opt_c0.selectbox("Reddit Window:", list(_red_tf_map.keys()), index=0, key="sel_red_tf")
            _red_tf_val = _red_tf_map[_red_tf_lbl]
            _use_serp_reddit = False
            if has_serpapi_secret:
                with _opt_c1:
                    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                    _use_serp_reddit = st.checkbox(
                        "SerpApi `site:reddit.com` Fallback (1 cr • 24h cache)",
                        value=True,
                        key="chk_serp_reddit",
                    )
            _core_preview = _extract_core_b2b_seed(active_seed)
            _has_bpo_prev = bool(re.search(r"\b(outsourc\w*|offshor\w*|nearshor\w*|bpo|staffing|virtual assistant)\b", _core_preview, re.I))
            _reddit_live_q = _core_preview if _has_bpo_prev else f"{_core_preview} outsourcing"
            _reddit_live_url = f"https://www.reddit.com/search/?q={urllib.parse.quote(_reddit_live_q)}&sort=relevance&t={_red_tf_val}"
            with _opt_c2:
                st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
                st.link_button("Open Live on Reddit ↗", _reddit_live_url, icon=":material/open_in_new:", width="stretch")

        if _do_mine:
            with st.spinner(f"Mining cleaned Google/Bing Autocomplete & Reddit discussions for '{active_seed}' (~10s)..."):
                s_df, s_note = fetch_free_google_and_bing_suggestions(active_seed, strict_b2b=strict_b2b_filter, exclude_local_ph=exclude_local_ph)
                if not s_df.empty:
                    s_df["Status"] = [
                        "Covered" if check_topic_against_sitemap(q, "", classify_sector(q), live_set, live_df, live_vec, live_mat)["already_exists_in_sitemap"] else "New Gap"
                        for q in s_df["Search Suggestion"]
                    ]
                r_df, r_note = fetch_free_reddit_b2b_discussions(
                    active_seed,
                    serpapi_key=(str(st.secrets["serpapi"]["api_key"]).strip() if (has_serpapi_secret and _use_serp_reddit) else ""),
                    time_filter=_red_tf_val,
                )
                st.session_state["res_sugg_df"] = s_df
                st.session_state["res_sugg_note"] = s_note
                st.session_state["res_red_df"] = r_df
                st.session_state["res_red_note"] = r_note
                st.session_state["res_seed_lbl"] = active_seed
                st.session_state["res_red_tf_used"] = _red_tf_val
                for _pk in [k for k in list(st.session_state.keys()) if str(k).startswith("gem_pain_brief_")]:
                    st.session_state.pop(_pk, None)

        if "res_seed_lbl" not in st.session_state:
            st.info("Pick a topic above and click **Mine Questions & Reddit** to discover cleaned Google/Bing autocomplete queries (job-seeker spam removed) and real Reddit buyer pain points.")
        else:
            sdf = st.session_state.get("res_sugg_df", pd.DataFrame())
            rdf = st.session_state.get("res_red_df", pd.DataFrame())
            s_lbl = st.session_state["res_seed_lbl"]
            _s_gaps = int((sdf["Status"] == "New Gap").sum()) if (not sdf.empty and "Status" in sdf.columns) else 0
            _s_qcnt = int((sdf["Intent"] == "Question / AEO").sum()) if (not sdf.empty and "Intent" in sdf.columns) else 0
            render_kpi_strip([
                {"label": "Clean B2B Suggestions", "icon": "sparkles", "value": f"{len(sdf):,}", "pill": "GOOGLE + BING", "tone": "blue", "sub": "Job-seeker & student spam filtered"},
                {"label": "New Content Gaps", "icon": "zap", "value": f"{_s_gaps:,}", "pill": "MISSING", "tone": "warn" if _s_gaps > 0 else "ok", "sub": "Not yet covered in connextglobal.com"},
                {"label": "Question / AEO Prompts", "icon": "file", "value": f"{_s_qcnt:,}", "pill": "FAQ READY", "tone": "ai", "sub": "Direct buyer questions for H2s & schema"},
                {"label": "Reddit Buyer Threads", "icon": "globe", "value": f"{len(rdf):,}", "pill": "PAIN POINTS", "tone": "ok" if not rdf.empty else "warn", "sub": trunc_text(st.session_state.get("res_red_note", ""), 42)},
            ])

            _ar_findings = []
            if not sdf.empty:
                _gap_rows = sdf[sdf["Status"] == "New Gap"] if "Status" in sdf.columns else sdf
                _top_s = _gap_rows.iloc[0]["Search Suggestion"] if not _gap_rows.empty else sdf.iloc[0]["Search Suggestion"]
                _ar_findings.append({
                    "tag": "AUTOCOMPLETE GAP",
                    "tone": "ai",
                    "title": f"{len(sdf)} Clean Suggestions ({_s_gaps} New Gaps)",
                    "body_html": f"Top uncaptured B2B autocomplete suggestion for <strong>{html.escape(s_lbl)}</strong>: <code>{html.escape(str(_top_s))}</code>.",
                    "action": "Add top Question/Pricing suggestions as H2 FAQs on your target page",
                })
            if not rdf.empty:
                _r0 = rdf.iloc[0]
                _ar_findings.append({
                    "tag": "BUYER PAIN POINT",
                    "tone": "warn",
                    "title": f"{len(rdf)} Real Reddit Buyer Discussions Found",
                    "body_html": f"Top thread in <strong>{html.escape(str(_r0['Community']))}</strong>: <em>&ldquo;{html.escape(trunc_text(str(_r0['Buyer Question / Discussion']), 64))}&rdquo;</em>.",
                    "action": "Synthesize real buyer objections into sales/content copy with Gemini below",
                })
            if _ar_findings:
                _ar_ctx = {
                    "seed": s_lbl,
                    "suggestions": sdf.head(15).to_dict(orient="records") if not sdf.empty else [],
                    "reddit_threads": rdf.head(8)[["Community", "Buyer Question / Discussion", "Comments"]].to_dict(orient="records") if not rdf.empty else [],
                }
                render_ai_insights_panel("auto_reddit", f"Autocomplete & Reddit Findings ({s_lbl})", _ar_findings, _ar_ctx, gemini_secret_key, auto_run_gemini_insights)

            col_sugg, col_red = st.columns([1.1, 1.0])
            with col_sugg:
                with st.container(border=True):
                    st.markdown(f"#### :material/manage_search: Google & Bing Autocomplete ({len(sdf)})")
                    st.caption(f"Query scope: `{st.session_state.get('res_sugg_note', s_lbl)}`")
                    if sdf.empty:
                        st.info("No B2B autocomplete suggestions returned—try a shorter 2-word topic like `offshore staffing` or `medical billing`.")
                    else:
                        st.dataframe(
                            sdf,
                            width="stretch",
                            hide_index=True,
                            key="tbl_sugg",
                            column_config={
                                "Search Suggestion": st.column_config.TextColumn("Suggestion", width="medium"),
                                "Engine": st.column_config.TextColumn("Src", width="small"),
                                "Intent": st.column_config.TextColumn("Intent", width="small"),
                                "Funnel": st.column_config.TextColumn("Funnel", width="small"),
                                "Status": st.column_config.TextColumn("Connext", width="small"),
                            },
                        )
                        st.download_button("Download Autocomplete Ideas CSV", sdf.to_csv(index=False).encode("utf-8"), file_name="connext_autocomplete_ideas.csv", mime="text/csv", key="dl_sugg", icon=":material/download:")
            with col_red:
                with st.container(border=True):
                    st.markdown(f"#### :material/forum: Reddit B2B Buyer Discussions ({len(rdf)})")
                    st.caption(st.session_state.get("res_red_note", ""))
                    if rdf.empty:
                        st.info("No threads returned automatically. Click **Open Live on Reddit ↗** above or enable the 1-credit SerpApi fallback.")
                    else:
                        st.dataframe(
                            rdf,
                            width="stretch",
                            hide_index=True,
                            key="tbl_reddit",
                            column_config={
                                "Buyer Question / Discussion": st.column_config.TextColumn("Buyer Question / Thread", width="large"),
                                "Comments": st.column_config.NumberColumn("Replies", format="%d"),
                                "Thread": st.column_config.LinkColumn("Link", display_text="Open ↗"),
                            },
                        )
                        st.download_button("Download Reddit Discussions CSV", rdf.to_csv(index=False).encode("utf-8"), file_name="connext_reddit_discussions.csv", mime="text/csv", key="dl_reddit", icon=":material/download:")

            if gemini_secret_key and (not sdf.empty or not rdf.empty):
                _pb_state_k = make_stable_key("gem_pain_brief", s_lbl, st.session_state.get("res_red_tf_used", _red_tf_val))
                if st.button(f"Synthesize Buyer Objections & FAQ Copy from Autocomplete + Reddit ({s_lbl})", icon=":material/auto_awesome:", type="primary", key="btn_gem_pain_brief"):
                    with st.spinner("Turning real autocomplete queries & Reddit buyer discussions into AEO FAQ copy..."):
                        _pb_prompt = f"""You are AEO & B2B Messaging Strategist for Connext Global Solutions (US co-managed offshore & nearshore staffing).
Topic: {s_lbl}
Real Google/Bing Autocomplete Queries: {json.dumps(sdf['Search Suggestion'].head(15).tolist() if not sdf.empty else [])}
Real Reddit Buyer Discussions: {json.dumps(rdf['Buyer Question / Discussion'].head(10).tolist() if not rdf.empty else [])}

Deliver:
1. **Top 3 Real Buyer Objections / Pain Points** revealed by these questions.
2. **4 Ready-to-Publish FAQ Questions & Concise 2-Sentence Answers** tailored to Connext's co-management, compliance, and retention model.
3. **2 High-Converting LinkedIn / Paid Ad Hooks** addressing the #1 buyer fear."""
                        _pb_txt, _pb_mod = query_gemini_deep_ai(_pb_prompt, gemini_secret_key, mode="balanced")
                        st.session_state[_pb_state_k] = (_pb_txt, _pb_mod)
                if _pb_state_k in st.session_state:
                    _pb_txt, _pb_mod = st.session_state[_pb_state_k]
                    if _pb_txt:
                        with st.container(border=True):
                            st.markdown(f"##### :material/auto_awesome: Buyer Objections & FAQ Copy (`{_pb_mod}` • cached 24h)")
                            st.markdown(_pb_txt)
                    else:
                        st.error(_pb_mod)


# ==============================================================================
# MODULE: STRATEGY & REPORT STUDIO (3 OPTIONS — DATE-FILTERED GENERATORS)
# ==============================================================================
elif active_module == "strategy_studio":
    render_workspace_header(
        "GROWTH EXECUTION / STRATEGY & REPORT STUDIO",
        "Strategy & Report Studio",
        "Generate executive general reports, date-filtered content & AEO roadmaps, and ready-to-launch B2B Paid Search campaign keyword packages.",
        "Three dedicated generators operating strictly on your chosen GSC date range: (1) General Performance Report, (2) Date-Filtered Content Strategy paired with Page 1 internal links, and (3) Paid Ads Strategy & Bulk Campaign Keywords.",
        "100% verifiable GSC metrics with period-over-period comparisons, multi-sheet Excel workbooks, copy-paste Markdown briefs, and optional Gemini AI synthesis.",
        "Select your exact date range and vertical below, then switch between the 3 option tabs to generate, refine, and export each deliverable.",
    )
    render_plain_english_guide(
        "One-stop export studio that builds complete deliverables strictly for your chosen dates: (1) <strong>Leadership Report</strong>, (2) <strong>Content Calendar</strong>, and (3) <strong>Paid Ads Launch Sheet</strong>.",
        "Automatically compares your selected date range against the immediately preceding period of the same length (e.g., Last 14d vs. Prior 14d) using 100% real GSC data.",
        "Leave Date Preset on <strong>Match Global Date Picker</strong> (or pick custom dates), choose one of the 3 tabs below, and download ready-to-share Excel/Markdown files or polish with Gemini AI.",
        role_tag="Leadership, Account Managers, Content & Paid Media",
    )

    _min_d = raw_df_full["date"].min().date()
    _max_d = raw_df_full["date"].max().date()
    _avail_days = int((_max_d - _min_d).days) + 1

    with st.container(border=True):
        st.markdown("#### :material/date_range: Shared Date Range & Scope Filter")
        _sr1, _sr2, _sr3, _sr4 = st.columns([1.35, 1.0, 1.0, 1.35])
        _dt_preset = _sr1.selectbox(
            "Date Window Preset:",
            ["Match Global Date Picker", "Last 7 Days", "Last 14 Days", "Last 30 Days", "Full GSC History", "Custom Date Range"],
            index=0,
            key="st_dt_preset",
        )
        if _dt_preset == "Match Global Date Picker":
            _d_start, _d_end = _global_start_d, _global_end_d
        elif _dt_preset == "Last 7 Days":
            _d_start, _d_end = max(_min_d, _max_d - timedelta(days=6)), _max_d
        elif _dt_preset == "Last 14 Days":
            _d_start, _d_end = max(_min_d, _max_d - timedelta(days=13)), _max_d
        elif _dt_preset == "Last 30 Days":
            _d_start, _d_end = max(_min_d, _max_d - timedelta(days=29)), _max_d
        elif _dt_preset == "Full GSC History":
            _d_start, _d_end = _min_d, _max_d
        else:
            _cur_cs = st.session_state.get("st_custom_start", _global_start_d)
            _cur_ce = st.session_state.get("st_custom_end", _global_end_d)
            if not (isinstance(_cur_cs, type(_min_d)) and not isinstance(_cur_cs, datetime)):
                _cur_cs = _global_start_d
            if not (isinstance(_cur_ce, type(_min_d)) and not isinstance(_cur_ce, datetime)):
                _cur_ce = _global_end_d
            st.session_state["st_custom_start"] = min(max(_cur_cs, _min_d), _max_d)
            st.session_state["st_custom_end"] = min(max(_cur_ce, _min_d), _max_d)
            _d_start = _sr2.date_input("Start Date:", min_value=_min_d, max_value=_max_d, key="st_custom_start")
            _d_end = _sr3.date_input("End Date:", min_value=_min_d, max_value=_max_d, key="st_custom_end")

        if _dt_preset != "Custom Date Range":
            _sr2.text_input("Start Date:", value=_d_start.strftime("%Y-%m-%d"), disabled=True, key=make_stable_key("st_ro_s", _dt_preset, _d_start))
            _sr3.text_input("End Date:", value=_d_end.strftime("%Y-%m-%d"), disabled=True, key=make_stable_key("st_ro_e", _dt_preset, _d_end))

        if _d_start > _d_end:
            _d_start, _d_end = _d_end, _d_start
            st.warning("Start Date was after End Date — automatically swapped to a valid date range.")

        _st_vert_opts = ["All Verticals"] + ALL_CONNEXT_VERTICALS
        _st_vert = _sr4.selectbox("Vertical Scope:", _st_vert_opts, index=0, key="st_vert_scope")

    _st_sig = (_mem_filt_sig, sitemap_content_hash, str(_d_start), str(_d_end), _st_vert)
    if _pc.get("st_slice_sig") == _st_sig and "st_slice_bundle" in _pc:
        st_bundle = _pc["st_slice_bundle"]
    else:
        with st.spinner(f"Computing verified GSC metrics for {_d_start.strftime('%b %d')} – {_d_end.strftime('%b %d, %Y')}..."):
            st_bundle = slice_gsc_by_date_range(
                raw_df_full, unfiltered_gsc_df, _d_start, _d_end, live_set,
                vertical_filter=None if _st_vert == "All Verticals" else _st_vert,
                exclude_local_ph=exclude_local_ph,
                custom_negatives=custom_negatives,
            )
        _pc["st_slice_sig"] = _st_sig
        _pc["st_slice_bundle"] = st_bundle

    _sm, _sk = st_bundle["meta"], st_bundle["kpis"]
    st.caption(
        f"Data Basis: Filtered visible B2B queries (`date + query + page`, synthetic bot & job-seeker noise excluded) for **{_sm['start_str']} – {_sm['end_str']}**. "
        "Note: Google Search Console omits anonymized rare queries at query+page granularity—for untruncated sitewide daily totals, see **Google Core Updates**."
    )
    _imp_pill = fmt_signed_pct(_sk["impr_delta_pct"]) if _sk["impr_delta_pct"] is not None else f"{_sm['span_days']}D WINDOW"
    _clk_pill = fmt_signed_pct(_sk["clicks_delta_pct"]) if _sk["clicks_delta_pct"] is not None else f"{_sk['ctr']:.2f}% CTR"
    render_kpi_strip([
        {"label": f"Total Impressions ({_sm['span_days']}d)", "value": f"{_sk['impr']:,}", "pill": _imp_pill, "tone": "ok" if (_sk["impr_delta_pct"] or 0) >= 0 else "red", "sub": f"{_sm['start_str']} – {_sm['end_str']}"},
        {"label": f"Total Clicks ({_sm['span_days']}d)", "value": f"{_sk['clicks']:,}", "pill": _clk_pill, "tone": "blue", "sub": f"Blended CTR: {_sk['ctr']:.2f}%"},
        {"label": "Non-Branded B2B Share", "value": f"{_sk['nb_share']:.1f}%", "pill": f"{_sk['unique_b2b_queries']:,} QUERIES", "tone": "ai", "sub": f"{_sk['nb_impr']:,} B2B impr. • {_sk['nb_clicks']:,} clicks"},
        {"label": "Weighted Avg Position", "value": f"#{_sk['wpos']:.1f}" if _sk["wpos"] > 0 else "—", "pill": f"{_sk['page1_pages_count']} PAGE 1", "tone": "ok" if 0 < _sk["wpos"] <= 10 else "warn", "sub": f"{_sk['active_pages']:,} active URLs in window"},
    ])

    st_opt1, st_opt2, st_opt3 = st.tabs([
        ":material/summarize: 1. Generate General Report",
        ":material/edit_calendar: 2. Content Strategy (Date-Filtered)",
        ":material/campaign: 3. Ads Strategy & Campaign Keywords",
    ])

    # --------------------------------------------------------------------------
    # OPTION 1: GENERATE GENERAL REPORT
    # --------------------------------------------------------------------------
    with st_opt1:
        _gr_c1, _gr_c2 = st.columns([1.4, 2.2])
        _rep_depth = _gr_c1.selectbox(
            "Report Depth:",
            ["Executive Leadership Summary", "Detailed SEO & Paid Media Audit"],
            index=0,
            key="st_rep_depth",
        )
        _rep_decay = decay_df[decay_df["Vertical"] == _st_vert] if (_st_vert != "All Verticals" and not decay_df.empty) else decay_df
        if _d_start == _global_start_d and _d_end == _global_end_d:
            _st_ai_src_df = ai_weekly_all_df
        else:
            _st_ai_win = min(7, int(_sm["span_days"]))
            _st_ai_sig = (_mem_filt_sig, sitemap_content_hash, str(_d_end), int(_st_ai_win))
            if _pc.get("st_ai_sig") == _st_ai_sig and "st_ai_df" in _pc:
                _st_ai_src_df = _pc["st_ai_df"]
            else:
                _st_raw_upto = raw_df_full[raw_df_full["date"] <= pd.Timestamp(_d_end).normalize()]
                _st_ai_src_df, _ = analyze_ai_overview_and_new_queries(_st_raw_upto, tuple(sorted(live_set)), new_window_days=_st_ai_win)
                _pc["st_ai_sig"] = _st_ai_sig
                _pc["st_ai_df"] = _st_ai_src_df
        _st_ai_df = _st_ai_src_df[_st_ai_src_df["vertical"] == _st_vert] if (_st_vert != "All Verticals" and not _st_ai_src_df.empty) else _st_ai_src_df
        _st_new_ai_cnt = int(
            (
                (_st_ai_df["is_brand_new"])
                & (_st_ai_df["aio_score"] >= 35)
                & (_st_ai_df["word_count"] >= 4)
                & (~_st_ai_df["is_synthetic_prompt"])
            ).sum()
        ) if not _st_ai_df.empty else 0
        _gen_rep_md = build_general_report_markdown(st_bundle, _rep_decay, _st_new_ai_cnt, detail_level=_rep_depth)
        if (_d_start != _global_start_d) or (_d_end != _global_end_d):
            st.caption(f"Studio dates (**{_sm['start_str']} – {_sm['end_str']}**) override the Global Date Picker (**{_gsc_win_lbl}**). All KPIs, vertical/funnel charts, pages & queries below use Studio dates; the optional Decay Watchlist reflects your Global Date Picker window.")

        _gr_ch1, _gr_ch2 = st.columns([1.4, 1.0])
        with _gr_ch1:
            with st.container(border=True):
                st.markdown(f"#### :material/show_chart: Daily Visibility ({_sm['start_str']} – {_sm['end_str']})")
                if not st_bundle["daily_df"].empty:
                    _df_d = st_bundle["daily_df"]
                    fig_st_d = go.Figure()
                    fig_st_d.add_trace(go.Scatter(x=_df_d["Date"], y=_df_d["Non-Branded Impr."], name="Non-Branded B2B", mode="lines", line=dict(color=CNXT_COLORS["blue"], width=2.4, shape="spline"), fill="tozeroy", fillcolor="rgba(0,90,172,0.10)"))
                    fig_st_d.add_trace(go.Scatter(x=_df_d["Date"], y=_df_d["Branded Impr."], name="Branded", mode="lines", line=dict(color=CNXT_COLORS["sun"], width=2.1, shape="spline"), fill="tozeroy", fillcolor="rgba(229,139,37,0.08)"))
                    fig_st_d.update_layout(margin=dict(l=6, r=8, t=8, b=46), yaxis_title="Daily Impressions", xaxis=dict(tickformat="%b %d"))
                    st.plotly_chart(style_plotly_light(fig_st_d, height=260, legend_bottom=True, unified_hover=True), width="stretch")
                else:
                    st.info("No daily search data in this date range.")
        with _gr_ch2:
            with st.container(border=True):
                st.markdown("#### :material/business_center: Top Business Verticals")
                if not st_bundle["vertical_df"].empty:
                    _tv = st_bundle["vertical_df"].head(8).sort_values("Impressions", ascending=True)
                    fig_st_v = px.bar(_tv, x="Impressions", y="Vertical", orientation="h", text="Clicks", color_discrete_sequence=[CNXT_COLORS["twilight"]], labels={"Impressions": "Impressions", "Vertical": ""})
                    fig_st_v.update_traces(texttemplate="%{text:,} clk", textposition="outside", cliponaxis=False)
                    _mv = float(_tv["Impressions"].max()) if not _tv.empty else 100.0
                    fig_st_v.update_layout(margin=dict(l=5, r=70, t=8, b=36), xaxis=dict(range=[0, max(_mv, 1.0) * 1.28]))
                    st.plotly_chart(style_plotly_light(fig_st_v, height=260), width="stretch")
                else:
                    st.info("No vertical breakdown available for this selection.")

        with st.container(border=True):
            _rh1, _rh2, _rh3 = st.columns([2.2, 1.0, 1.0])
            _rh1.markdown("#### :material/description: General Performance Report (100% Verified GSC)")
            _rep_summary_sheet = pd.DataFrame([
                {"Metric": "Date Window", "Value": f"{_sm['start_str']} – {_sm['end_str']} ({_sm['span_days']}d)"},
                {"Metric": "Comparison Prior Window", "Value": _sm["prior_label"]},
                {"Metric": "Vertical Scope", "Value": _sm["vertical"]},
                {"Metric": "Total Impressions", "Value": _sk["impr"]},
                {"Metric": "Total Clicks", "Value": _sk["clicks"]},
                {"Metric": "Blended CTR (%)", "Value": _sk["ctr"]},
                {"Metric": "Weighted Avg Position", "Value": _sk["wpos"]},
                {"Metric": "Non-Branded B2B Impressions", "Value": _sk["nb_impr"]},
                {"Metric": "Non-Branded B2B Clicks", "Value": _sk["nb_clicks"]},
                {"Metric": "Non-Branded Share (%)", "Value": _sk["nb_share"]},
                {"Metric": "Branded Impressions", "Value": _sk["br_impr"]},
                {"Metric": "Unique Non-Branded B2B Queries", "Value": _sk["unique_b2b_queries"]},
                {"Metric": "Active Page 1 URLs (#1-#10)", "Value": _sk["page1_pages_count"]},
                {"Metric": "Brand-New Weekly AI Queries", "Value": _st_new_ai_cnt},
                {"Metric": "Active Content Decay Alerts", "Value": len(_rep_decay)},
            ])
            _rep_xlsx_sig = (_st_sig, len(_rep_decay), _st_new_ai_cnt)
            if _pc.get("st_gen_xlsx_sig") == _rep_xlsx_sig and "st_gen_xlsx" in _pc:
                _rep_xlsx = _pc["st_gen_xlsx"]
            else:
                _rep_xlsx = build_enterprise_excel_bytes({
                    "Executive Summary": _rep_summary_sheet,
                    "Daily Trend": st_bundle["daily_df"],
                    "Vertical Breakdown": st_bundle["vertical_df"],
                    "Funnel Breakdown": st_bundle["funnel_df"],
                    "Top Pages": st_bundle["pages_df"].head(200),
                    "Top B2B Queries": st_bundle["queries_df"].head(500),
                    "Content Decay": _rep_decay,
                })
                _pc["st_gen_xlsx_sig"] = _rep_xlsx_sig
                _pc["st_gen_xlsx"] = _rep_xlsx
            _rh2.download_button(
                "Download Report (.xlsx)",
                _rep_xlsx,
                file_name=f"connext_general_report_{_sm['start_iso']}_to_{_sm['end_iso']}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
                key="dl_st_gen_xlsx",
                width="stretch",
            )
            _rh3.download_button(
                "Download Report (.md)",
                _gen_rep_md.encode("utf-8"),
                file_name=f"connext_general_report_{_sm['start_iso']}_to_{_sm['end_iso']}.md",
                mime="text/markdown",
                icon=":material/download:",
                key="dl_st_gen_md",
                width="stretch",
            )
            st.markdown(_gen_rep_md)

            if gemini_secret_key:
                st.markdown("---")
                _gr_ai_k = make_stable_key("gem_gen_rep", _st_sig, _rep_depth)
                if st.button("Generate Executive Narrative Polish (Gemini AI)", icon=":material/auto_awesome:", type="primary", key=f"btn_{_gr_ai_k}"):
                    with st.spinner("Synthesizing executive general report from verified date-window metrics..."):
                        _gr_prompt = f"""You are Principal Digital Visibility Strategist at Connext Global Solutions writing a clear, human-sounding {_rep_depth} for leadership.
Strict rules: use ONLY the exact verified data below, write in natural executive prose with tight bullets, zero fluff, zero emojis, and zero invented ROI or traffic projections.

Verified GSC Report Data ({_sm['start_str']} – {_sm['end_str']}):
{_gen_rep_md}

Deliver:
1. **Executive Summary** (3–4 grounded sentences highlighting what grew, what stayed flat, and where visibility is concentrated)
2. **Key Wins & Vertical Performance** (3–4 bullets with exact numbers)
3. **Priority Risks & Gaps** (2–3 bullets covering decay, low CTR, or non-branded rank opportunities)
4. **Recommended Next-Week Focus** (3 concrete SEO, AEO & Paid Media priorities)."""
                        _gt, _gm = query_gemini_deep_ai(_gr_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                        st.session_state[_gr_ai_k] = (_gt, _gm)
                if _gr_ai_k in st.session_state:
                    _gt, _gm = st.session_state[_gr_ai_k]
                    if _gt:
                        st.success(f"Executive Narrative generated via `{_gm}` (cached 24h)")
                        st.markdown(_gt)
                        st.download_button("Download Polished Narrative (.md)", _gt.encode("utf-8"), file_name=f"connext_executive_narrative_{_sm['start_iso']}.md", mime="text/markdown", key=f"dl_{_gr_ai_k}", icon=":material/download:")
                    else:
                        st.error(_gm)

        with st.expander(f"Inspect Underlying Date-Window Tables ({len(st_bundle['pages_df'])} Pages • {len(st_bundle['queries_df']):,} Queries)", expanded=False):
            _rt1, _rt2 = st.tabs(["Top Pages in Date Window", "Top B2B Queries in Date Window"])
            with _rt1:
                if not st_bundle["pages_df"].empty:
                    st.dataframe(st_bundle["pages_df"].head(100), width="stretch", hide_index=True, key="tbl_st_rep_pages", column_config={"Page URL": st.column_config.LinkColumn("Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"), "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%")})
            with _rt2:
                if not st_bundle["queries_df"].empty:
                    st.dataframe(st_bundle["queries_df"].head(200), width="stretch", hide_index=True, key="tbl_st_rep_qs", column_config={"Top Page": st.column_config.LinkColumn("Top Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"), "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%")})

    # --------------------------------------------------------------------------
    # OPTION 2: GENERATE CONTENT STRATEGY (BASED ON DATE FILTERS)
    # --------------------------------------------------------------------------
    with st_opt2:
        with st.container(border=True):
            st.markdown("#### :material/tune: Content Strategy Parameters (Scoped to Date Filter Above)")
            _cs1, _cs2, _cs3 = st.columns([1.3, 1.0, 1.0])
            _cs_funnel = _cs1.selectbox(
                "Funnel Focus:",
                ["All Funnel Stages", "BOFU + MOFU Priority", "BOFU — Ready to Buy", "MOFU — Evaluating", "TOFU — Awareness"],
                index=0,
                key="st_cs_funnel",
            )
            _cs_min_imp = _cs2.number_input("Min Impr. in Date Window:", min_value=1, max_value=5000, value=15, step=5, key="st_cs_min_imp")
            _cs_max_t = _cs3.slider("Max Topics per Queue:", 5, 50, 25, 5, key="st_cs_max_t")

        _st_p1_sig = (_mem_filt_sig, sitemap_content_hash, str(_d_start), str(_d_end))
        if _pc.get("st_p1_sig") == _st_p1_sig and "st_p1_hubs_df" in _pc:
            _st_p1_hubs_df = _pc["st_p1_hubs_df"]
        else:
            _st_raw_slice = raw_df_full[(raw_df_full["date"] >= pd.Timestamp(_d_start).normalize()) & (raw_df_full["date"] <= pd.Timestamp(_d_end).normalize())]
            _st_p1_hubs_df = build_page1_internal_link_hubs(_st_raw_slice, live_set, lookback_days=_sm["span_days"], max_pos=10.0, include_branded=False)
            _pc["st_p1_sig"] = _st_p1_sig
            _pc["st_p1_hubs_df"] = _st_p1_hubs_df

        _cs_sig = (_st_sig, _cs_funnel, int(_cs_min_imp), int(_cs_max_t))
        if _pc.get("st_cs_sig") == _cs_sig and "st_cs_bundle" in _pc:
            _cs_new_df, _cs_ref_df, _cs_aeo_df, _cs_md = _pc["st_cs_bundle"]
        else:
            with st.spinner(f"Clustering {_sm['start_str']} – {_sm['end_str']} demand & matching Page 1 internal links..."):
                _cs_new_df, _cs_ref_df, _cs_aeo_df, _cs_md = build_date_filtered_content_strategy(
                    st_bundle, live_set, live_df, live_vec, live_mat, _st_p1_hubs_df,
                    funnel_filter=_cs_funnel, min_impr=int(_cs_min_imp), max_topics=int(_cs_max_t),
                )
            _pc["st_cs_sig"] = _cs_sig
            _pc["st_cs_bundle"] = (_cs_new_df, _cs_ref_df, _cs_aeo_df, _cs_md)

        _csm1, _csm2, _csm3 = st.columns(3)
        _csm1.metric("New Blog / Page Gaps", f"{len(_cs_new_df):,}")
        _csm2.metric("Existing Pages to Refresh", f"{len(_cs_ref_df):,}")
        _csm3.metric("AI Overview / Q&A Targets", f"{len(_cs_aeo_df):,}")

        if _pc.get("st_cs_xlsx_sig") == _cs_sig and "st_cs_xlsx" in _pc:
            _cs_xlsx = _pc["st_cs_xlsx"]
        else:
            _cs_xlsx = build_enterprise_excel_bytes({
                "New Content Calendar": _cs_new_df,
                "Existing Page Refreshes": _cs_ref_df,
                "AEO Question Targets": _cs_aeo_df,
                "Page 1 Internal Link Hubs": (
                    (
                        _st_p1_hubs_df[_st_p1_hubs_df["Vertical"] == _st_vert]
                        if (_st_vert != "All Verticals" and not _st_p1_hubs_df[_st_p1_hubs_df["Vertical"] == _st_vert].empty)
                        else _st_p1_hubs_df
                    ).drop(columns=["_search_blob"], errors="ignore").head(150)
                    if not _st_p1_hubs_df.empty else pd.DataFrame()
                ),
            })
            _pc["st_cs_xlsx_sig"] = _cs_sig
            _pc["st_cs_xlsx"] = _cs_xlsx
        _csd1, _csd2 = st.columns(2)
        _csd1.download_button(
            "Download Content Strategy Workbook (.xlsx)",
            _cs_xlsx,
            file_name=f"connext_content_strategy_{_sm['start_iso']}_to_{_sm['end_iso']}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            icon=":material/download:",
            key="dl_st_cs_xlsx",
            width="stretch",
        )
        _csd2.download_button(
            "Download Content Strategy Brief (.md)",
            _cs_md.encode("utf-8"),
            file_name=f"connext_content_strategy_{_sm['start_iso']}_to_{_sm['end_iso']}.md",
            mime="text/markdown",
            icon=":material/download:",
            key="dl_st_cs_md",
            width="stretch",
        )

        with st.container(border=True):
            st.markdown(f"#### :material/edit_note: 1. New Content to Publish — Sitemap Gaps ({len(_cs_new_df)})")
            if _cs_new_df.empty:
                st.success("All clustered B2B topics in this date window are already covered in connextglobal.com/sitemap.xml. Focus on refreshes below.")
            else:
                st.dataframe(
                    _cs_new_df,
                    width="stretch",
                    hide_index=True,
                    key="tbl_st_cs_new",
                    column_config={
                        "Window Impr.": st.column_config.NumberColumn("Impr.", format="%d"),
                        "Window Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                        "Commercial Service Page": st.column_config.LinkColumn("Target Service Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )

        with st.container(border=True):
            st.markdown(f"#### :material/update: 2. Existing Pages & Blogs to Refresh ({len(_cs_ref_df)})")
            if _cs_ref_df.empty:
                st.info("No existing page refreshes matched your current date-window cutoffs.")
            else:
                st.dataframe(
                    _cs_ref_df,
                    width="stretch",
                    hide_index=True,
                    key="tbl_st_cs_ref",
                    column_config={
                        "Window Impr.": st.column_config.NumberColumn("Impr.", format="%d"),
                        "Window Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                        "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%"),
                        "Existing URL to Refresh": st.column_config.LinkColumn("Existing Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )

        with st.container(border=True):
            st.markdown(f"#### :material/auto_awesome: 3. Emerging AI Overview & FAQ Questions ({len(_cs_aeo_df)})")
            if _cs_aeo_df.empty:
                st.info("No conversational/question queries found in this date slice.")
            else:
                st.dataframe(
                    _cs_aeo_df,
                    width="stretch",
                    hide_index=True,
                    key="tbl_st_cs_aeo",
                    column_config={
                        "Impressions": st.column_config.NumberColumn("Impr.", format="%d"),
                        "Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                        "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%"),
                        "Top Page": st.column_config.LinkColumn("Ranking Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )

        if gemini_secret_key and (not _cs_new_df.empty or not _cs_ref_df.empty):
            with st.container(border=True):
                _cs_ai_k = make_stable_key("gem_cs_plan", _cs_sig)
                st.markdown("#### :material/psychology: Gemini AI 4-Week Content & AEO Editorial Calendar")
                if st.button("Generate 4-Week Content Strategy Roadmap (Gemini AI)", icon=":material/auto_awesome:", type="primary", key=f"btn_{_cs_ai_k}"):
                    with st.spinner("Building 4-week Connext Content & AEO strategy from date-filtered GSC data..."):
                        _cs_prompt = f"""You are Head of Content & AEO at Connext Global Solutions (US co-managed offshore & nearshore staffing in Philippines, Colombia, Mexico, India).
Build a practical, prioritized 4-Week Content & AEO Strategy based strictly on this verified date-window data ({_sm['start_str']} – {_sm['end_str']}, Scope: {_sm['vertical']}, Funnel: {_cs_funnel}).
Rules: natural human writing, zero fluff, zero emojis, zero invented traffic/ROI projections. Reference exact slugs, existing URLs, and Page 1 internal link hubs from the data.

New Content Gaps:
{json.dumps(_cs_new_df.head(8).to_dict(orient='records'), default=str)}

Existing Page Refreshes:
{json.dumps(_cs_ref_df.head(8).to_dict(orient='records'), default=str)}

Top AI / FAQ Questions:
{json.dumps(_cs_aeo_df.head(10)[['Query', 'Impressions', 'Google Rank']].to_dict(orient='records') if not _cs_aeo_df.empty else [], default=str)}

Deliver:
1. **Strategic Focus for Next 4 Weeks** (2–3 sentences explaining the content mix)
2. **Week-by-Week Publishing & Refresh Plan (Weeks 1–4):** exact titles, New vs Refresh, target keywords, commercial Service Page CTA, and exact Page 1 internal link hubs to connect
3. **AEO & FAQ Schema Checklist** (how to capture the listed conversational questions)."""
                        _cst, _csm = query_gemini_deep_ai(_cs_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                        st.session_state[_cs_ai_k] = (_cst, _csm)
                if _cs_ai_k in st.session_state:
                    _cst, _csm = st.session_state[_cs_ai_k]
                    if _cst:
                        st.success(f"4-Week Content Strategy generated via `{_csm}` (cached 24h)")
                        st.markdown(_cst)
                        st.download_button("Download AI Content Roadmap (.md)", _cst.encode("utf-8"), file_name=f"connext_4week_content_roadmap_{_sm['start_iso']}.md", mime="text/markdown", key=f"dl_{_cs_ai_k}", icon=":material/download:")
                    else:
                        st.error(_csm)

    # --------------------------------------------------------------------------
    # OPTION 3: ADS STRATEGY & KEYWORDS FOR ADS CAMPAIGN
    # --------------------------------------------------------------------------
    with st_opt3:
        with st.container(border=True):
            st.markdown("#### :material/tune: Paid Search Campaign Parameters (Scoped to Date Filter Above)")
            _ap1, _ap2, _ap3, _ap4 = st.columns([1.3, 1.2, 1.1, 0.8])
            _ads_plat = _ap1.selectbox(
                "Target Platform:",
                ["Google Ads + Microsoft Advertising (Bing)", "Google Ads Search Only", "Microsoft Advertising (Bing) Only"],
                index=0,
                key="st_ads_plat",
            )
            _ads_funnel = _ap2.selectbox(
                "Buyer Intent Scope:",
                ["BOFU Ready-to-Buy Only (Recommended)", "BOFU + MOFU Commercial"],
                index=0,
                key="st_ads_funnel",
            )
            _ads_match = _ap3.selectbox(
                "Match Type Architecture:",
                ["Exact + Phrase (Recommended B2B)", "Exact Match Only", "Phrase Match Only"],
                index=0,
                key="st_ads_match",
            )
            _ads_min_imp = _ap4.number_input("Min Impr.:", min_value=1, max_value=5000, value=5, step=5, key="st_ads_min_imp")
            _ads_excl_top3 = st.checkbox(
                "Exclude Keywords Where Connext Already Ranks Top 3 Organically (#1–#3) to Prioritize Paid Spend on Rank Gaps",
                value=False,
                key="st_ads_excl_top3",
            )
            if kp_lookup_dict:
                st.caption(f"Real Google Keyword Planner data active ({len(kp_lookup_dict):,} terms merged into Bulk Keyword Sheet).")
            else:
                st.caption("Tip: Upload a free Google Keyword Planner CSV in **Paid Search & PPC** to enrich the campaign sheet below with real monthly volumes and Top-of-Page bid ranges ($).")

        _as_sig = (_st_sig, _ads_plat, _ads_funnel, _ads_match, int(_ads_min_imp), bool(_ads_excl_top3), st.session_state.get("kp_file_sig"))
        if _pc.get("st_as_sig") == _as_sig and "st_as_bundle" in _pc:
            _ag_df, _bulk_kw_df, _neg_list, _rsa_prev_df, _ads_md = _pc["st_as_bundle"]
        else:
            with st.spinner(f"Building B2B Paid Search Campaign Architecture for {_sm['start_str']} – {_sm['end_str']}..."):
                _ag_df, _bulk_kw_df, _neg_list, _rsa_prev_df, _ads_md = build_date_filtered_ads_strategy(
                    st_bundle, live_set, live_df, live_vec, live_mat, kp_lookup_dict,
                    platform_label=_ads_plat, funnel_mode=_ads_funnel, match_mode=_ads_match,
                    min_impr=int(_ads_min_imp), exclude_top3_organic=bool(_ads_excl_top3),
                )
            _pc["st_as_sig"] = _as_sig
            _pc["st_as_bundle"] = (_ag_df, _bulk_kw_df, _neg_list, _rsa_prev_df, _ads_md)

        if _ag_df.empty:
            st.info(_ads_md)
        else:
            _asm1, _asm2, _asm3, _asm4 = st.columns(4)
            _asm1.metric("Ad Groups Built", f"{len(_ag_df):,}")
            _asm2.metric("Bulk Keyword Rows", f"{len(_bulk_kw_df):,}")
            _asm3.metric("Unique Keywords", f"{_bulk_kw_df['Keyword'].nunique():,}")
            _asm4.metric("Negative Keywords", f"{len(_neg_list):,}")

            if _pc.get("st_as_xlsx_sig") == _as_sig and "st_as_xlsx" in _pc:
                _ads_xlsx = _pc["st_as_xlsx"]
            else:
                _ads_xlsx = build_enterprise_excel_bytes({
                    "Ad Groups Blueprint": _ag_df,
                    "Bulk Campaign Keywords": _bulk_kw_df,
                    "Baseline RSA Copy": _rsa_prev_df,
                    "Negative Keyword Shield": pd.DataFrame({"Negative Keyword": _neg_list}),
                    "Day-of-Week Schedule": st_bundle["dow_df"],
                })
                _pc["st_as_xlsx_sig"] = _as_sig
                _pc["st_as_xlsx"] = _ads_xlsx
            _ad1, _ad2, _ad3, _ad4 = st.columns(4)
            _ad1.download_button("Campaign Workbook (.xlsx)", _ads_xlsx, file_name=f"connext_ads_campaign_{_sm['start_iso']}_to_{_sm['end_iso']}.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", icon=":material/download:", key="dl_st_ads_xlsx", width="stretch")
            _ad2.download_button("Bulk Keywords CSV", _bulk_kw_df.to_csv(index=False).encode("utf-8"), file_name=f"connext_bulk_ads_keywords_{_sm['start_iso']}.csv", mime="text/csv", icon=":material/download:", key="dl_st_ads_csv", width="stretch")
            _ad3.download_button("Negative Keywords (.txt)", "\n".join(_neg_list).encode("utf-8"), file_name=f"connext_campaign_negatives_{_sm['start_iso']}.txt", mime="text/plain", icon=":material/download:", key="dl_st_ads_neg", width="stretch")
            _ad4.download_button("Ads Strategy Brief (.md)", _ads_md.encode("utf-8"), file_name=f"connext_ads_strategy_{_sm['start_iso']}.md", mime="text/markdown", icon=":material/download:", key="dl_st_ads_md", width="stretch")

            with st.container(border=True):
                st.markdown(f"#### :material/account_tree: 1. Campaign Ad Group Architecture ({len(_ag_df)})")
                st.dataframe(
                    _ag_df,
                    width="stretch",
                    hide_index=True,
                    key="tbl_st_ads_ag",
                    column_config={
                        "Window Impr.": st.column_config.NumberColumn("Impr.", format="%d"),
                        "Window Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                        "Organic CTR (%)": st.column_config.NumberColumn("Org CTR", format="%.2f%%"),
                        "Verified Landing Page": st.column_config.LinkColumn("Commercial Landing Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )

            with st.container(border=True):
                st.markdown(f"#### :material/key: 2. Ready-to-Import Bulk Campaign Keywords ({len(_bulk_kw_df):,} rows)")
                _ag_filter_opts = ["All Ad Groups"] + _ag_df["Ad Group"].tolist()
                _kf_a1, _kf_a2 = st.columns([1.4, 1.2])
                _sel_st_ag = _kf_a1.selectbox("Filter by Ad Group:", _ag_filter_opts, key="sel_st_ads_ag_filt")
                _kw_st_search = _kf_a2.text_input("Search Campaign Keywords:", placeholder="e.g., billing, philippines, -free", key="in_st_ads_kw_s")
                _vbk = _bulk_kw_df.copy()
                if _sel_st_ag != "All Ad Groups":
                    _vbk = _vbk[_vbk["Ad Group"] == _sel_st_ag]
                if _kw_st_search.strip():
                    _ki, _ke = _parse_search_terms(_kw_st_search)
                    _vbk = _vbk[_vbk["Keyword"].apply(lambda k: _matches_search_terms(k, _ki, _ke))]
                st.dataframe(
                    _vbk.head(300),
                    width="stretch",
                    hide_index=True,
                    key="tbl_st_ads_bulk",
                    column_config={
                        "Window Impr.": st.column_config.NumberColumn("Impr.", format="%d"),
                        "Window Clicks": st.column_config.NumberColumn("Clicks", format="%d"),
                        "Final URL (Landing Page)": st.column_config.LinkColumn("Final URL", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    },
                )

            _ab1, _ab2 = st.columns([1.25, 1.0])
            with _ab1:
                with st.container(border=True):
                    st.markdown("#### :material/text_fields: 3. Baseline Validated RSAs (Top 10 Ad Groups)")
                    st.dataframe(
                        _rsa_prev_df,
                        width="stretch",
                        hide_index=True,
                        key="tbl_st_ads_rsa",
                        column_config={"Final URL": st.column_config.LinkColumn("Landing Page", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)")},
                    )
            with _ab2:
                with st.container(border=True):
                    st.markdown(f"#### :material/block: 4. Negative Keyword Shield ({len(_neg_list)} Terms)")
                    if len(_neg_list) > 45:
                        st.caption(f"Previewing first 45 of **{len(_neg_list)}** negatives — click **Negative Keywords (.txt)** above for the full list.")
                    _render_code_safe(st, "\n".join(_neg_list[:45]), language="text", wrap_lines=True)

            if gemini_secret_key:
                with st.container(border=True):
                    _ads_ai_k = make_stable_key("gem_ads_strat", _as_sig)
                    st.markdown("#### :material/psychology: Gemini AI Paid Search Campaign Playbook")
                    if st.button("Generate Full Campaign Launch Strategy (Gemini AI)", icon=":material/auto_awesome:", type="primary", key=f"btn_{_ads_ai_k}"):
                        with st.spinner("Drafting B2B Paid Search campaign playbook from date-filtered keywords..."):
                            _ads_prompt = f"""You are a Senior B2B Paid Acquisition Strategist for Connext Global Solutions managing {_ads_plat}.
Create a tight, immediately executable Paid Search Campaign Launch Playbook strictly from the verified date-window data below ({_sm['start_str']} – {_sm['end_str']}, Scope: {_sm['vertical']}).
Strict rules: natural human phrasing, zero fluff, zero emojis, NEVER invent CPC/CPA/ROAS/budget forecasts if Keyword Planner bids are not present. Enforce B2B guardrails (no broad-match standalone brand terms, disable Audience Network/Expansion, strict job-seeker negatives).

Top Ad Groups:
{json.dumps(_ag_df.head(10).to_dict(orient='records'), default=str)}

Sample High-Demand Keywords:
{json.dumps(_bulk_kw_df.drop_duplicates(subset=['Keyword']).head(20)[['Ad Group', 'Keyword', 'Window Impr.', 'Organic Rank']].to_dict(orient='records'), default=str)}

Day-of-Week Data:
{json.dumps(st_bundle['dow_df'].to_dict(orient='records'), default=str)}

Deliver:
1. **Campaign Structure & Bidding Strategy** (Exact vs Phrase split, landing page routing, organic rank defense vs gap capture)
2. **Ad Copy & Value Proposition Angles by Top Ad Group** (focusing on Connext's US co-managed model, retention, compliance)
3. **Ad Schedule & Waste-Prevention Checklist** (based on the real day-of-week distribution and negative keyword shield)."""
                            _at, _am = query_gemini_deep_ai(_ads_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                            st.session_state[_ads_ai_k] = (_at, _am)
                    if _ads_ai_k in st.session_state:
                        _at, _am = st.session_state[_ads_ai_k]
                        if _at:
                            st.success(f"Paid Search Campaign Playbook generated via `{_am}` (cached 24h)")
                            st.markdown(_at)
                            st.download_button("Download AI Campaign Playbook (.md)", _at.encode("utf-8"), file_name=f"connext_ai_ads_playbook_{_sm['start_iso']}.md", mime="text/markdown", key=f"dl_{_ads_ai_k}", icon=":material/download:")
                        else:
                            st.error(_am)


# ==============================================================================
# MODULE: GOOGLE CORE UPDATES IMPACT LAB (2025–2026)
# ==============================================================================
elif active_module == "core_updates":
    render_workspace_header(
        "ORGANIC RESEARCH / CORE UPDATES LAB",
        "Google Core Updates Impact Lab (2025–2026)",
        f"See clearly whether each 2025–2026 Google Core Update helped or hurt Connext's non-branded organic traffic, Google rankings, {len(ALL_CORE_PILLARS)} Industries, Pages, Keywords & Countries.",
        "Overlays official 2025–2026 Google Core & Spam Updates onto Connext's verified Google Search Console history—automatically excluding brand searches and job-seeker noise so you see true organic SEO impact.",
        "A plain-English Before → During → After verdict, Google Rank & Page-1 keyword shifts, Industry/Page/Keyword/Country winners & drops, and a 1-click Excel workbook.",
        "Pick any Core Update below, read the Verdict banner and Before → After summary, then click Industries, Pages, or Keywords to see exactly what moved up or down.",
    )
    render_plain_english_guide(
        "Shows in plain English whether each <strong>2025–2026 Google Core Update</strong> lifted or lowered Connext's <strong>non-branded organic traffic and Google rankings</strong> (brand &amp; job-seeker searches are automatically excluded).",
        "<strong>Lower rank # is better</strong> (#1 = top of Google). <strong>Rank Move (+)</strong> means Connext climbed UP on Google (e.g., #14 → #10 = <strong>+4.0 spots</strong>); <strong>(-)</strong> means slipped down. <strong>Page 1 Keywords</strong> counts how many B2B terms rank in spots #1–#10.",
        "1) Choose a Core Update below &nbsp;•&nbsp; 2) Read the color-coded <strong>Update Verdict</strong> &nbsp;•&nbsp; 3) Open <strong>Industries</strong>, <strong>Pages</strong>, or <strong>Keywords</strong> to see your biggest winners and pages to refresh.",
        role_tag="SEO Team, Content Writers & Marketing Leadership",
    )

    cu_updates_list, cu_status_note = fetch_live_google_status_updates()

    cu_bundle = None
    _cu_live_api_ready = (data_source == "Live GSC API") and (has_secrets or uploaded_json is not None)
    _cu_creds_active = None
    if _cu_live_api_ready:
        _cu_sig = ("cu_gsc_secrets_v2", site_url, brand_regex) if has_secrets else ("cu_gsc_json_v2", uploaded_json.name, uploaded_json.size, site_url, brand_regex)
        try:
            _cu_creds_active = dict(st.secrets["gcp_service_account"]) if has_secrets else json.loads(_read_uploaded_bytes(uploaded_json).decode("utf-8-sig"))
        except Exception:
            _cu_creds_active = None
        if _pc.get("cu_sig") == _cu_sig and "cu_bundle" in _pc:
            cu_bundle = _pc["cu_bundle"]
        elif _cu_creds_active is not None:
            with st.spinner("Syncing untruncated 2025–2026 GSC history (Sitewide Totals, Branded Split, 21d Pages, Countries & Devices — cached 6h)..."):
                try:
                    cu_bundle = fetch_gsc_core_updates_bundle(_cu_creds_active, site_url, brand_regex=brand_regex)
                    _pc["cu_sig"] = _cu_sig
                    _pc["cu_bundle"] = cu_bundle
                except Exception as cu_err:
                    st.warning(f"Could not sync extended 16-month GSC history ({cu_err}). Falling back to your active GSC window.")

    _cu_using_fallback = False
    if cu_bundle is None or (cu_bundle.get("nonbrand_site_daily", pd.DataFrame()).empty and cu_bundle.get("page", pd.DataFrame()).empty):
        _cu_using_fallback = True
        _fb_src = unfiltered_gsc_df.copy()
        if not _fb_src.empty:
            _fb_src = _fb_src[_fb_src["impressions"] > 0].copy()
            _fb_src["_wp"] = _fb_src["position"] * _fb_src["impressions"]
            _fb_q = _fb_src.groupby(["date", "query"], as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wp=("_wp", "sum"))
            _fb_q["position"] = _fb_q["_wp"] / np.maximum(_fb_q["impressions"], 1)
            _fb_q = _fb_q.drop(columns=["_wp"])
            _fb_p = _fb_src.groupby(["date", "page"], as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wp=("_wp", "sum"))
            _fb_p["position"] = _fb_p["_wp"] / np.maximum(_fb_p["impressions"], 1)
            _fb_p = _fb_p.drop(columns=["_wp"])
            _fb_sd = _fb_src.groupby("date", as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wp=("_wp", "sum"))
            _fb_sd["position"] = (_fb_sd["_wp"] / np.maximum(_fb_sd["impressions"], 1)).round(2)
            _fb_sd = _fb_sd.drop(columns=["_wp"])
            _bp_fb = compile_safe_pipe_regex(brand_regex)
            _fb_bsrc = _fb_src[_fb_src["query"].apply(lambda q: bool(_bp_fb.search(q)))] if _bp_fb else pd.DataFrame()
            if not _fb_bsrc.empty:
                _fb_bd = _fb_bsrc.groupby("date", as_index=False).agg(clicks=("clicks", "sum"), impressions=("impressions", "sum"), _wp=("_wp", "sum"))
                _fb_bd["position"] = (_fb_bd["_wp"] / np.maximum(_fb_bd["impressions"], 1)).round(2)
                _fb_bd = _fb_bd.drop(columns=["_wp"])
            else:
                _fb_bd = pd.DataFrame()
            _fb_nb_sd = _derive_nonbrand_site_daily(_fb_sd, _fb_bd)
        else:
            _fb_q, _fb_p, _fb_sd, _fb_bd, _fb_nb_sd = pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        cu_bundle = {
            "query": _fb_q,
            "site_daily": _fb_sd,
            "brand_daily": _fb_bd,
            "nonbrand_site_daily": _fb_nb_sd,
            "page": _fb_p,
            "country": pd.DataFrame(),
            "device": pd.DataFrame(),
            "brand_split_verified": bool(not _fb_bd.empty),
            "failed_chunks": 0,
            "truncated_chunks": 0,
            "synced_at_utc": datetime.now(timezone.utc).strftime("%b %d, %Y %H:%M UTC"),
            "source": "Active Loaded GSC Dataset (Connect Live GSC API for 16-month Sitewide, Countries & Devices)",
        }

    cu_nb_site_daily = cu_bundle.get("nonbrand_site_daily", pd.DataFrame())
    cu_p_raw = cu_bundle.get("page", pd.DataFrame())
    cu_c_raw = cu_bundle.get("country", pd.DataFrame())
    cu_d_raw = cu_bundle.get("device", pd.DataFrame())

    _date_ref_df = cu_nb_site_daily if not cu_nb_site_daily.empty else cu_p_raw
    if _date_ref_df.empty:
        st.warning("No Google Search Console history is available to analyze Core Updates.")
        st.stop()

    cu_min_ts = _date_ref_df["date"].min()
    cu_max_ts = _date_ref_df["date"].max()

    _cuh1, _cuh2 = st.columns([4.1, 1.1])
    _cuh1.caption(
        f"**GSC History Loaded:** {cu_min_ts.strftime('%b %d, %Y')} – {cu_max_ts.strftime('%b %d, %Y')} "
        f"({int((cu_max_ts - cu_min_ts).days) + 1} days • Untruncated Sitewide Non-Branded + 5-Day Micro-Chunked Update Queries) • {cu_status_note}"
    )
    if _cuh2.button("Refresh 25–26 Data", icon=":material/refresh:", key="btn_refresh_cu_hist", width="stretch"):
        fetch_gsc_core_updates_bundle.clear()
        fetch_gsc_update_window_queries.clear()
        fetch_live_google_status_updates.clear()
        for _k_clr in ("cu_sig", "cu_bundle", "cu_qwin_sig", "cu_qwin_res", "cu_ann_sig", "cu_ann_bundle", "cu_xlsx_sig", "cu_xlsx"):
            _pc.pop(_k_clr, None)
        st.rerun()

    # Clean, Easy-to-Scan Filter Panel (Primary Controls Visible; Technical Options Inside Expander)
    with st.container(border=True):
        _fh1, _fh2 = st.columns([3.8, 1.1])
        _fh1.markdown("#### :material/tune: Choose Core Update & Industry Focus")
        _has_any_cu_narrow = bool(
            st.session_state.get("cu_ms_pillars")
            or st.session_state.get("cu_ms_subtopics")
            or st.session_state.get("cu_ms_ptypes")
            or st.session_state.get("cu_ms_countries")
        )
        if _has_any_cu_narrow and _fh2.button("Reset Filters", icon=":material/filter_alt_off:", key="btn_cu_reset_f", width="stretch"):
            for _rk in ("cu_ms_pillars", "cu_ms_subtopics", "cu_ms_ptypes", "cu_ms_countries"):
                st.session_state[_rk] = []
            st.rerun()

        _cf1, _cf2, _cf3, _cf4 = st.columns([0.95, 2.25, 1.35, 1.25])
        cu_year_filter = _cf1.selectbox("Year", ["All (2025 & 2026)", "2026 Only", "2025 Only"], index=0, key="cu_sel_year")
        _yr_updates = [
            u for u in cu_updates_list
            if cu_year_filter == "All (2025 & 2026)" or (cu_year_filter == "2026 Only" and u["year"] == 2026) or (cu_year_filter == "2025 Only" and u["year"] == 2025)
        ] or cu_updates_list

        _sel_win_preview = int(st.session_state.get("cu_sel_win_days", 14))
        _upd_labels = {}
        _default_upd_idx = 0
        _found_complete_default = False
        for idx_u, u in enumerate(_yr_updates):
            _w_chk = compute_core_update_windows(u, cu_min_ts, cu_max_ts, window_days=_sel_win_preview)
            _rng_txt = f"{u['start']} → {u['end'] or 'Ongoing'}"
            if _w_chk["has_pre"] and _w_chk["has_rollout"] and _w_chk["has_post"]:
                _cov_tag = "Full Data"
                if not _found_complete_default:
                    _default_upd_idx = idx_u
                    _found_complete_default = True
            elif _w_chk["has_pre"] and _w_chk["has_rollout"]:
                _cov_tag = "Rolling Out"
                if not _found_complete_default:
                    _default_upd_idx = idx_u
            elif _w_chk["has_post"] or _w_chk["has_rollout"]:
                _cov_tag = "Partial Data"
            else:
                _cov_tag = "Outside 16m GSC"
            _upd_labels[u["id"]] = f"{u['name']} ({_rng_txt}) • {_cov_tag}"

        _upd_ids = [u["id"] for u in _yr_updates]
        if st.session_state.get("cu_sel_upd_id") not in _upd_ids:
            st.session_state["cu_sel_upd_id"] = _upd_ids[_default_upd_idx]
        sel_upd_id = _cf2.selectbox(
            "Google Core Update",
            _upd_ids,
            format_func=lambda uid: _upd_labels.get(uid, uid),
            key="cu_sel_upd_id",
        )
        sel_upd = next(u for u in _yr_updates if u["id"] == sel_upd_id)

        cu_phase_options = ["After Update (Settled)", "During Rollout", "Both Phases"]
        if st.session_state.get("cu_sel_phase") not in cu_phase_options:
            st.session_state["cu_sel_phase"] = "After Update (Settled)"
        cu_phase_mode = _cf3.selectbox(
            "Compare Against",
            cu_phase_options,
            key="cu_sel_phase",
            help="'After Update (Settled)' compares the days after rollout finished vs. before it started. 'During Rollout' checks mid-update volatility.",
        )

        cu_metric_options = ["Clicks / Day", "Impressions / Day", "Google Position (Rank)"]
        if st.session_state.get("cu_sel_metric") not in cu_metric_options:
            st.session_state["cu_sel_metric"] = "Clicks / Day"
        cu_metric_lbl = _cf4.selectbox(
            "What to Measure",
            cu_metric_options,
            key="cu_sel_metric",
            help="Sets the primary chart & winner/loser ranking metric. Google Position is always visible in KPIs and tables.",
        )
        cu_metric_key = "rank" if "Rank" in cu_metric_lbl else ("clicks" if "Clicks" in cu_metric_lbl else "impressions")

        _pf1, _pf2 = st.columns([1.0, 1.15])
        sel_cu_pillars = _pf1.multiselect(
            "Industry / Pillar Focus (Optional — 10 Segments)",
            ALL_CORE_PILLARS,
            placeholder="All 10 Industries (click to focus on specific verticals)...",
            key="cu_ms_pillars",
        )
        _avail_subs = (
            [s for p in sel_cu_pillars for s in PILLAR_TO_SUBTOPICS.get(p, [])]
            if sel_cu_pillars else ALL_CORE_SUBTOPICS
        )
        if st.session_state.get("cu_ms_subtopics"):
            st.session_state["cu_ms_subtopics"] = [s for s in st.session_state["cu_ms_subtopics"] if s in _avail_subs]
        sel_cu_subs = _pf2.multiselect(
            f"Specific Subtopic (Optional — {len(_avail_subs)} Available)",
            _avail_subs,
            placeholder="All Subtopics (e.g., Medical Billing, Offshore Accounting)...",
            key="cu_ms_subtopics",
        )

        _adv_cnt = len(st.session_state.get("cu_ms_ptypes", [])) + len(st.session_state.get("cu_ms_countries", [])) + (1 if st.session_state.get("cu_sel_win_days", 14) != 14 else 0)
        _adv_lbl = f"Advanced Filters (Before/After Days, Page Types, Countries & Spam Overlay){f' • {_adv_cnt} Active' if _adv_cnt else ''}"
        with st.expander(_adv_lbl, icon=":material/sliders:", expanded=False):
            _default_ptypes = [
                "Industry Page", "Team Solution Page", "Service Model Page", "Location Hub",
                "Interactive Tool", "Blog / Guide", "Blog / Guide (Root URL)", "Case Study",
                "White Paper", "One-Pager", "E-Book", "Content Hub / Glossary", "Homepage",
                "Utility / Brand Page", "Archived / Historical URL",
            ]
            _avail_countries = (
                cu_c_raw.groupby("country")["impressions"].sum().sort_values(ascending=False).head(40).index.tolist()
                if not cu_c_raw.empty else []
            )
            _af1, _af2, _af3 = st.columns([0.9, 1.4, 1.4])
            cu_win_days = _af1.selectbox(
                "Before/After Window",
                [7, 14, 28],
                index=1,
                format_func=lambda d: f"{d} Days",
                key="cu_sel_win_days",
                help="How many days before the update start (baseline) and after completion (settled result) to average.",
            )
            sel_cu_ptypes = _af2.multiselect(
                "Filter Page Types (Pages Tab)",
                _default_ptypes,
                placeholder="All Page Types...",
                key="cu_ms_ptypes",
            )
            if st.session_state.get("cu_ms_countries"):
                st.session_state["cu_ms_countries"] = [c for c in st.session_state["cu_ms_countries"] if c in _avail_countries]
            sel_cu_countries = _af3.multiselect(
                "Filter Countries (Countries Tab)",
                _avail_countries,
                format_func=format_gsc_country,
                placeholder="All Countries (US, PH, CA, UK...)...",
                key="cu_ms_countries",
            )
            _ac1, _ac2, _ac3 = st.columns(3)
            cu_excl_noise = _ac1.checkbox("Exclude Job-Seeker, PH School & Off-Topic Noise", value=True, key="cu_chk_noise")
            cu_excl_home_util = _ac2.checkbox("Exclude Homepage & Utility Pages (Pages Tab)", value=True, key="cu_chk_home_util", help="Removes Homepage (/) and /about-us, /contact from Page Movers so branded homepage clicks don't skew non-branded SEO analysis.")
            cu_strict_b2b = _ac3.checkbox("Strict Connext B2B Queries Only", value=False, key="cu_chk_strict_b2b", help="Off by default so Core Updates tracks ALL clean non-branded organic traffic (excluding brand, job-seekers & PH school noise). Turn ON to isolate strictly B2B staffing/outsourcing queries.")
            cu_show_spam = st.checkbox("Show Google Spam Updates on Historical Timeline", value=True, key="cu_chk_spam")

    cu_win = compute_core_update_windows(sel_upd, cu_min_ts, cu_max_ts, window_days=int(cu_win_days))

    # Fetch 100% untruncated 5-day micro-chunked ["date", "query"] rows specifically for the selected Core Update window
    cu_q_trunc_cnt = 0
    cu_q_fail_cnt = 0
    if not _cu_using_fallback and _cu_creds_active is not None and cu_win["has_pre"] and cu_win["has_rollout"]:
        _qw_s_iso = cu_win["chart_start"].strftime("%Y-%m-%d")
        _qw_e_iso = cu_win["chart_end"].strftime("%Y-%m-%d")
        _qwin_sig = (site_url, _qw_s_iso, _qw_e_iso)
        if _pc.get("cu_qwin_sig") == _qwin_sig and "cu_qwin_res" in _pc:
            _qwin_res = _pc["cu_qwin_res"]
        else:
            with st.spinner(f"Syncing untruncated 5-day query history for {sel_upd['name']} ({_qw_s_iso} → {_qw_e_iso}, cached 6h)..."):
                try:
                    _qwin_res = fetch_gsc_update_window_queries(_cu_creds_active, site_url, _qw_s_iso, _qw_e_iso)
                    _pc["cu_qwin_sig"] = _qwin_sig
                    _pc["cu_qwin_res"] = _qwin_res
                except Exception as _qerr:
                    st.warning(f"Could not pull window query details ({_qerr}).")
                    _qwin_res = {"query": pd.DataFrame(), "failed_chunks": 1, "truncated_chunks": 0}
        cu_q_raw = _qwin_res.get("query", pd.DataFrame())
        cu_q_trunc_cnt = int(_qwin_res.get("truncated_chunks", 0))
        cu_q_fail_cnt = int(_qwin_res.get("failed_chunks", 0))
    else:
        cu_q_raw = cu_bundle.get("query", pd.DataFrame())

    # Surface any API truncation or chunk warning prominently (never silently show corrupted drops!)
    _tot_trunc_warn = cu_q_trunc_cnt + int(cu_bundle.get("truncated_chunks", 0))
    _tot_fail_warn = cu_q_fail_cnt + int(cu_bundle.get("failed_chunks", 0))
    if _tot_trunc_warn > 0 or _tot_fail_warn > 0:
        st.warning(
            f"GSC Sync Notice: {_tot_fail_warn} chunk retry warning(s) and {_tot_trunc_warn} high-volume chunk cap(s) detected. "
            "Headline Sitewide Non-Branded metrics remain 100% untruncated; click **Refresh 25–26 Data** if any sub-table looks incomplete."
        )

    # Annotate pure non-branded queries & pages (cached in session pipeline cache)
    _q_impr_sig = int(cu_q_raw["impressions"].sum()) if not cu_q_raw.empty else 0
    _cu_ann_sig = (
        "nobrand_v4", data_source, sel_upd["id"], int(cu_win_days), len(cu_q_raw), _q_impr_sig,
        len(cu_p_raw), sitemap_content_hash, brand_regex, bool(cu_excl_noise), bool(exclude_local_ph),
        custom_negatives, bool(cu_strict_b2b), bool(cu_excl_home_util),
    )
    if _pc.get("cu_ann_sig") == _cu_ann_sig and "cu_ann_bundle" in _pc:
        cu_q_ann, cu_q_fstats, cu_p_ann = _pc["cu_ann_bundle"]
    else:
        with st.spinner(f"Classifying non-branded organic queries & pages across {len(ALL_CORE_PILLARS)} Industries..."):
            cu_q_ann, cu_q_fstats = _annotate_core_query_df(
                cu_q_raw, brand_regex, cu_excl_noise, exclude_local_ph, custom_negatives, strict_b2b=bool(cu_strict_b2b)
            )
            cu_p_ann = _annotate_core_page_df(
                cu_p_raw, live_set, excl_noise=bool(cu_excl_noise), excl_ph=bool(exclude_local_ph),
                custom_neg=custom_negatives, excl_brand_utility=bool(cu_excl_home_util),
            )
        _pc["cu_ann_sig"] = _cu_ann_sig
        _pc["cu_ann_bundle"] = (cu_q_ann, cu_q_fstats, cu_p_ann)

    # Apply Industry / Subtopic / Page Type / Country filters cleanly
    _has_topic_filter = bool(sel_cu_pillars or sel_cu_subs)
    cu_q_filt = cu_q_ann.copy()
    if sel_cu_pillars and not cu_q_filt.empty:
        cu_q_filt = cu_q_filt[cu_q_filt["pillar"].isin(sel_cu_pillars)]
    if sel_cu_subs and not cu_q_filt.empty:
        cu_q_filt = cu_q_filt[cu_q_filt["subtopic"].isin(sel_cu_subs)]

    cu_p_filt = cu_p_ann.copy()
    if sel_cu_pillars and not cu_p_filt.empty:
        cu_p_filt = cu_p_filt[cu_p_filt["pillar"].isin(sel_cu_pillars)]
    if sel_cu_subs and not cu_p_filt.empty:
        cu_p_filt = cu_p_filt[cu_p_filt["subtopic"].isin(sel_cu_subs)]
    if sel_cu_ptypes and not cu_p_filt.empty:
        cu_p_filt = cu_p_filt[cu_p_filt["page_type"].isin(sel_cu_ptypes)]

    cu_c_filt = cu_c_raw.copy()
    if not cu_c_filt.empty:
        cu_c_filt["country_name"] = cu_c_filt["country"].apply(format_gsc_country)
        if sel_cu_countries:
            cu_c_filt = cu_c_filt[cu_c_filt["country"].isin(sel_cu_countries)]

    _roll_str = f"{sel_upd['start']} → {sel_upd['end'] or 'Ongoing'}"
    _pre_str = f"{cu_win['pre_start'].strftime('%b %d')} – {cu_win['pre_end'].strftime('%b %d, %Y')} ({cu_win['pre_days']}d)" if cu_win["has_pre"] else "Outside GSC window"
    _post_str = f"{cu_win['post_start'].strftime('%b %d')} – {cu_win['post_end'].strftime('%b %d, %Y')} ({cu_win['post_days']}d)" if cu_win["has_post"] else ("Still rolling out" if cu_win["is_ongoing"] else "Not enough post days yet")

    if not cu_win["has_pre"] or not cu_win["has_rollout"]:
        st.markdown(
            f'<div class="cnxt-callout"><strong>{html.escape(sel_upd["name"])}</strong> ({html.escape(sel_upd["status"])} • {html.escape(sel_upd["duration_label"])}) — {html.escape(sel_upd["focus"])}</div>',
            unsafe_allow_html=True,
        )
        st.warning(
            f"**{sel_upd['name']}** ({_roll_str}) falls outside your currently loaded GSC date range "
            f"({cu_min_ts.strftime('%b %d, %Y')} – {cu_max_ts.strftime('%b %d, %Y')}). "
            "Google Search Console retains up to 16 rolling months of daily data; select a covered update above (e.g., **December 2026**, **November 2026**, **May 2026**, **March 2026**, or **December 2025 Core Update**)."
        )
    elif cu_q_filt.empty and cu_nb_site_daily.empty:
        st.info("No non-branded organic data matched your current Industry/Subtopic filters. Clear a filter above to see Core Update results.")
    else:
        if cu_phase_mode == "After Update (Settled)" and not cu_win["has_post"]:
            st.info(f"**{sel_upd['name']}** is still rolling out (or lacks enough post-update days yet) — showing **During Rollout vs. Before Update** impact.")

        _cu_use_post = (cu_phase_mode != "During Rollout") and cu_win["has_post"]
        _cu_pfx = "post" if _cu_use_post else "roll"
        _cu_phase_lbl = "After Update" if _cu_use_post else "During Rollout"
        _cu_is_rank = (cu_metric_key == "rank")
        _cu_pos_cur_c = f"{_cu_pfx}_pos"
        _cu_pos_sh_c = f"{_cu_pfx}_pos_shift"
        _cu_pct_c = _cu_pos_sh_c if _cu_is_rank else (f"{_cu_pfx}_clk_pct" if cu_metric_key == "clicks" else f"{_cu_pfx}_imp_pct")
        _cu_abs_c = _cu_pos_sh_c if _cu_is_rank else (f"{_cu_pfx}_clk_delta" if cu_metric_key == "clicks" else f"{_cu_pfx}_imp_delta")
        _cu_unit = "spots" if _cu_is_rank else ("clicks/day" if cu_metric_key == "clicks" else "impr./day")
        _cu_m_raw = "impressions" if cu_metric_key == "impressions" else "clicks"

        # Dynamic visibility flags so ongoing updates NEVER display empty "After" columns full of blanks
        _show_roll_cols = (cu_phase_mode != "After Update (Settled)") or (not cu_win["has_post"])
        _show_post_cols = (cu_phase_mode != "During Rollout") and cu_win["has_post"]

        # Use 100% Untruncated Sitewide Non-Branded (Total Site - Branded) for overall headline KPIs & timeline when not filtered to a single Industry/Subtopic/Strict-B2B
        _brand_split_ok = bool(cu_bundle.get("brand_split_verified", True))
        _use_sitewide_headline = (not _has_topic_filter) and (not cu_strict_b2b) and (not cu_nb_site_daily.empty) and _brand_split_ok
        _headline_src_df = cu_nb_site_daily if _use_sitewide_headline else cu_q_filt
        phase_summary_df = build_core_phase_summary_table(_headline_src_df, cu_win, query_df_for_p1=cu_q_filt)
        _q_only_summary_df = build_core_phase_summary_table(cu_q_filt, cu_win) if not cu_q_filt.empty else pd.DataFrame()
        pillar_impact_df = build_core_impact_table(cu_q_filt, "pillar", cu_win, metric_key=cu_metric_key)
        subtopic_impact_df = build_core_impact_table(cu_q_filt, "subtopic", cu_win, extra_cols=["pillar"], metric_key=cu_metric_key)
        funnel_impact_df = build_core_impact_table(cu_q_filt, "funnel", cu_win, metric_key=cu_metric_key)
        kw_impact_df = build_core_impact_table(cu_q_filt, "query", cu_win, extra_cols=["pillar", "subtopic", "funnel"], min_pre_or_post_impr_day=1.0, metric_key=cu_metric_key)
        page_impact_df = build_core_impact_table(cu_p_filt, "page", cu_win, extra_cols=["page_type", "pillar", "subtopic"], min_pre_or_post_impr_day=1.0, metric_key=cu_metric_key)
        ptype_impact_df = build_core_impact_table(cu_p_filt, "page_type", cu_win, metric_key=cu_metric_key)
        country_impact_df = build_core_impact_table(cu_c_filt, "country_name", cu_win, metric_key=cu_metric_key) if not cu_c_filt.empty else pd.DataFrame()
        if not cu_d_raw.empty:
            _cu_d_clean = cu_d_raw.copy()
            _cu_d_clean["device"] = _cu_d_clean["device"].astype(str).str.title()
            device_impact_df = build_core_impact_table(_cu_d_clean, "device", cu_win, metric_key=cu_metric_key)
        else:
            device_impact_df = pd.DataFrame()

        if phase_summary_df.empty or len(phase_summary_df) < 2:
            st.info(
                f"Not enough Before vs. Rollout daily data for **{sel_upd['name']}** under your active filters. "
                "Clear an Industry/Subtopic filter above or pick another Core Update."
            )
            st.stop()

        # Extract headline numbers directly from phase_summary_df so Banner, KPIs & Tables are 100% consistent
        _pre_row_s = phase_summary_df.iloc[0]
        _cur_phase_key = "3. After Update" if (_cu_use_post and "3. After Update" in phase_summary_df["Phase"].values) else "2. During Rollout"
        _cur_rows_s = phase_summary_df[phase_summary_df["Phase"] == _cur_phase_key]
        _cur_row_s = _cur_rows_s.iloc[0] if not _cur_rows_s.empty else phase_summary_df.iloc[-1]

        _pre_clk_d = float(_pre_row_s["Clicks / Day"])
        _cur_clk_d = float(_cur_row_s["Clicks / Day"])
        _cur_clk_pct = float(_cur_row_s["Click Change"]) if pd.notna(_cur_row_s["Click Change"]) else None
        _pre_imp_d = float(_pre_row_s["Impr. / Day"])
        _cur_imp_d = float(_cur_row_s["Impr. / Day"])
        _cur_imp_pct = float(_cur_row_s["Impr. Change"]) if pd.notna(_cur_row_s["Impr. Change"]) else None
        _clk_pct_txt = f"{_cur_clk_pct:+.1f}%" if _cur_clk_pct is not None else ("New (0 Baseline)" if _cur_clk_d > 0 else "0.0%")
        _imp_pct_txt = f"{_cur_imp_pct:+.1f}%" if _cur_imp_pct is not None else ("New (0 Baseline)" if _cur_imp_d > 0 else "0.0%")
        _pre_wpos = float(_pre_row_s["Avg Google Rank"]) if pd.notna(_pre_row_s["Avg Google Rank"]) else None
        _cur_wpos = float(_cur_row_s["Avg Google Rank"]) if pd.notna(_cur_row_s["Avg Google Rank"]) else None
        _act_pos_shift_kpi = float(_cur_row_s["Rank Move"]) if pd.notna(_cur_row_s["Rank Move"]) else None
        _pre_p1 = int(_pre_row_s["Page 1 Keywords"]) if pd.notna(_pre_row_s["Page 1 Keywords"]) else 0
        _cur_p1 = int(_cur_row_s["Page 1 Keywords"]) if pd.notna(_cur_row_s["Page 1 Keywords"]) else 0
        _p1_delta = _cur_p1 - _pre_p1

        # Rollout Stability (CV% & daily Google rank swing) — matches headline data source
        _tot_rol_d = _headline_src_df[(_headline_src_df["date"] >= cu_win["roll_start"]) & (_headline_src_df["date"] <= cu_win["roll_end"])]
        _roll_cal = pd.date_range(cu_win["roll_start"], cu_win["roll_end"], freq="D")
        _rol_daily_full = compute_daily_weighted_rank_series(_tot_rol_d, _roll_cal)
        _vol_cv = round((float(_rol_daily_full["impressions"].std()) / max(float(_rol_daily_full["impressions"].mean()), 1.0)) * 100.0, 1) if len(_rol_daily_full) >= 2 else 0.0
        _vol_lbl = "Volatile" if _vol_cv >= 28 else ("Moderate" if _vol_cv >= 15 else "Calm")
        _rk_valid = _rol_daily_full["organic_rank"].dropna()
        _rk_swing = round(float(_rk_valid.max() - _rk_valid.min()), 1) if len(_rk_valid) >= 2 else 0.0

        # Plain-English Color-Coded Verdict Banner (0-baseline safe)
        _v_score = _act_pos_shift_kpi if _cu_is_rank else (_cur_clk_pct if cu_metric_key == "clicks" else _cur_imp_pct)
        _v_is_new_gain = (not _cu_is_rank) and (_v_score is None) and ((_cur_clk_d > 0) if cu_metric_key == "clicks" else (_cur_imp_d > 0))
        _v_up, _v_dn = (0.8, -0.8) if _cu_is_rank else (8.0, -8.0)
        if _v_is_new_gain:
            _vb_bg, _vb_bdr, _vb_tag, _vb_col = "#ECFDF5", "#059669", "NEW VISIBILITY", "#065F46"
            _vb_headline = f"Connext gained new visibility from a 0 baseline ({_cu_phase_lbl})"
        elif _v_score is not None and _v_score >= _v_up:
            _vb_bg, _vb_bdr, _vb_tag, _vb_col = "#ECFDF5", "#059669", "POSITIVE IMPACT", "#065F46"
            _vb_headline = f"Connext gained visibility during this update ({_cu_phase_lbl})"
        elif _v_score is not None and _v_score <= _v_dn:
            _vb_bg, _vb_bdr, _vb_tag, _vb_col = "#FEF2F2", "#DC2626", "NEGATIVE IMPACT", "#991B1B"
            _vb_headline = f"Connext lost visibility during this update ({_cu_phase_lbl})"
        elif cu_win["is_ongoing"] and not cu_win["has_post"]:
            _vb_bg, _vb_bdr, _vb_tag, _vb_col = "#FFFBEB", "#D97706", "ROLLING OUT NOW", "#92400E"
            _vb_headline = "Update is still rolling out — monitor daily until completion"
        else:
            _vb_bg, _vb_bdr, _vb_tag, _vb_col = "#EFF6FF", "#005AAC", "STABLE / NEUTRAL", "#1E40AF"
            _vb_headline = f"Traffic and Google rankings stayed steady ({_cu_phase_lbl})"

        _rk_plain = (
            f"Google Rank moved from <strong>#{_pre_wpos:.1f} → #{_cur_wpos:.1f}</strong> "
            f"({'climbed +' + f'{_act_pos_shift_kpi:.1f} spots' if (_act_pos_shift_kpi or 0) > 0 else ('slipped ' + f'{_act_pos_shift_kpi:.1f} spots' if (_act_pos_shift_kpi or 0) < 0 else 'unchanged')})"
            if (_pre_wpos is not None and _cur_wpos is not None) else "Google Rank data unavailable"
        )
        st.markdown(
            f'<div style="background:{_vb_bg};border:1px solid {_vb_bdr}40;border-left:4px solid {_vb_bdr};border-radius:10px;padding:12px 16px;margin-bottom:12px;color:#0F172A;font-size:0.86rem;line-height:1.55;">'
            f'<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">'
            f'<span style="background:{_vb_bdr};color:#FFFFFF;font-family:var(--font-mono);font-size:0.68rem;font-weight:700;padding:2px 8px;border-radius:4px;letter-spacing:0.06em;">{_vb_tag}</span>'
            f'<strong style="font-size:0.95rem;color:{_vb_col};">{html.escape(sel_upd["name"])}: {html.escape(_vb_headline)}</strong>'
            f'<span style="color:#64748B;font-size:0.78rem;">({html.escape(sel_upd["status"])} • {html.escape(sel_upd["duration_label"])})</span>'
            f'</div>'
            f'<div>Non-branded organic clicks: <strong>{_pre_clk_d:,.1f} → {_cur_clk_d:,.1f}/day ({_clk_pct_txt})</strong> &nbsp;•&nbsp; '
            f'Impressions: <strong>{_imp_pct_txt}</strong> &nbsp;•&nbsp; {_rk_plain} &nbsp;•&nbsp; '
            f'Page 1 Keywords: <strong>{_pre_p1:,} → {_cur_p1:,} ({_p1_delta:+d})</strong>.</div>'
            f'<div style="margin-top:4px;font-size:0.79rem;color:#475569;">'
            f'<strong>Before:</strong> {_pre_str} &nbsp;|&nbsp; <strong>During Rollout:</strong> {_roll_str} ({cu_win["roll_days"]}d) &nbsp;|&nbsp; <strong>After:</strong> {_post_str}'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Transparent Data & Filter Audit Strip (shows exact reconciliation between Sitewide GSC, Branded, and Visible Query rows)
        _audit_bits = []
        if _use_sitewide_headline and not cu_nb_site_daily.empty:
            _cur_s_ts = cu_win["post_start"] if _cu_use_post else cu_win["roll_start"]
            _cur_e_ts = cu_win["post_end"] if _cu_use_post else cu_win["roll_end"]
            _cur_n_d = cu_win["post_days"] if _cu_use_post else cu_win["roll_days"]
            _sd_cur = cu_nb_site_daily[(cu_nb_site_daily["date"] >= _cur_s_ts) & (cu_nb_site_daily["date"] <= _cur_e_ts)]
            if not _sd_cur.empty:
                _s_tot_cd = float(_sd_cur["site_clicks"].sum()) / max(_cur_n_d, 1)
                _b_tot_cd = float(_sd_cur["brand_clicks"].sum()) / max(_cur_n_d, 1)
                _nb_tot_cd = float(_sd_cur["clicks"].sum()) / max(_cur_n_d, 1)
                _audit_bits.append(f"**Headline Basis:** True Sitewide Non-Branded (`{_s_tot_cd:,.1f}` total − `{_b_tot_cd:,.1f}` branded = **`{_nb_tot_cd:,.1f}` clicks/day** • zero GSC anonymization loss)")
        else:
            _audit_bits.append("**Headline Basis:** Filtered Visible GSC Queries (`date + query` 5-day micro-chunks • note: GSC hides anonymized rare queries at query level)")
        if not _q_only_summary_df.empty and _use_sitewide_headline:
            _q_cur_rows = _q_only_summary_df[_q_only_summary_df["Phase"] == _cur_phase_key]
            if not _q_cur_rows.empty:
                _q_cd = float(_q_cur_rows.iloc[0]["Clicks / Day"])
                _audit_bits.append(f"Visible Clean Queries: `{_q_cd:,.1f}` clicks/day")
        if cu_q_fstats.get("raw_queries", 0) > 0:
            _audit_bits.append(
                f"Query Filter Audit: `{cu_q_fstats['kept_queries']:,}` kept / `{cu_q_fstats['raw_queries']:,}` raw "
                f"(`-{cu_q_fstats['excl_branded']:,}` branded, `-{cu_q_fstats['excl_noise']:,}` job/PH-school/off-topic"
                + (f", `-{cu_q_fstats['excl_non_b2b']:,}` non-strict-B2B)" if cu_strict_b2b else ")")
            )
        if _audit_bits:
            st.caption(" &nbsp;•&nbsp; ".join(_audit_bits))

        # 4 Clean, Easy-to-Understand KPI Cards (0-baseline safe)
        if cu_metric_key == "impressions":
            _k1_lbl, _k1_val, _k1_pct, _k1_cur_num, _k1_sub = f"Impressions / Day ({_cu_phase_lbl})", f"{_cur_imp_d:,.1f}", _cur_imp_pct, _cur_imp_d, f"Before: {_pre_imp_d:,.1f}/day • Clicks: {_clk_pct_txt}"
        else:
            _k1_lbl, _k1_val, _k1_pct, _k1_cur_num, _k1_sub = f"Clicks / Day ({_cu_phase_lbl})", f"{_cur_clk_d:,.1f}", _cur_clk_pct, _cur_clk_d, f"Before: {_pre_clk_d:,.1f}/day • Impr.: {_imp_pct_txt}"

        if _k1_pct is None:
            _k1_pill = "NEW (0 BASE)" if _k1_cur_num > 0 else "FLAT 0.0%"
            _k1_tone = "ok" if _k1_cur_num > 0 else "blue"
        else:
            _k1_pill = f"{'UP' if _k1_pct >= 0 else 'DOWN'} {_k1_pct:+.1f}%"
            _k1_tone = "ok" if _k1_pct >= 5 else ("red" if _k1_pct <= -5 else "blue")

        _rk_val = f"#{_pre_wpos:.1f} → #{_cur_wpos:.1f}" if (_pre_wpos is not None and _cur_wpos is not None) else "—"
        _rk_pill = (
            (f"CLIMBED +{_act_pos_shift_kpi:.1f}" if _act_pos_shift_kpi > 0 else (f"SLIPPED {_act_pos_shift_kpi:.1f}" if _act_pos_shift_kpi < 0 else "STEADY"))
            if _act_pos_shift_kpi is not None else "NO DATA"
        )
        render_kpi_strip([
            {
                "label": _k1_lbl,
                "value": _k1_val,
                "pill": _k1_pill,
                "tone": _k1_tone,
                "sub": _k1_sub,
            },
            {
                "label": f"Google Position ({_cu_phase_lbl})",
                "value": _rk_val,
                "pill": _rk_pill,
                "tone": ("ok" if _act_pos_shift_kpi >= 0.5 else ("red" if _act_pos_shift_kpi <= -0.5 else "blue")) if _act_pos_shift_kpi is not None else "blue",
                "sub": "Lower # = higher on Google (#1 = top spot)",
            },
            {
                "label": "Page 1 Keywords (#1–#10)",
                "value": f"{_cur_p1:,}",
                "pill": f"{_p1_delta:+d} VS BEFORE",
                "tone": "ok" if _p1_delta > 0 else ("red" if _p1_delta < 0 else "blue"),
                "sub": f"Before update: {_pre_p1:,} Page 1 B2B keywords",
            },
            {
                "label": "Rollout Stability",
                "value": _vol_lbl,
                "pill": f"±{_rk_swing:.1f} SPOTS",
                "tone": "red" if _vol_cv >= 28 else ("warn" if _vol_cv >= 15 else "ok"),
                "sub": f"Daily traffic swing: {_vol_cv:.0f}% across {cu_win['roll_days']}d rollout",
            },
        ])

        cu_findings, cu_ctx = build_core_updates_insights(
            sel_upd, cu_win, phase_summary_df, pillar_impact_df,
            page_impact_df, country_impact_df, device_impact_df, cu_phase_mode, cu_metric_key,
        )
        render_ai_insights_panel(
            "core_updates",
            f"{sel_upd['name']} — Key Takeaways ({_cu_phase_lbl})",
            cu_findings,
            cu_ctx,
            gemini_secret_key,
            auto_run_gemini_insights,
        )

        cu_t1, cu_t2, cu_t3, cu_t4, cu_t5, cu_t6 = st.tabs([
            ":material/show_chart: Overview & Rank Trend",
            f":material/category: Industries & Subtopics ({len(pillar_impact_df)})",
            f":material/description: Pages & Page Types ({len(page_impact_df):,})",
            f":material/manage_search: Keywords & AI Zero-Click ({len(kw_impact_df):,})",
            f":material/public: Countries & Devices ({len(country_impact_df)})",
            ":material/history: All 25–26 Updates & Export",
        ])

        # Plotly-Safe Overlay Helper (ISO strings for add_vrect & epoch ms for add_vline — zero Pandas 2.0 TypeError!)
        def _add_update_overlays(fig_obj: go.Figure, min_d: pd.Timestamp, max_d: pd.Timestamp):
            for u_item in _yr_updates:
                _us = pd.Timestamp(u_item["start"])
                _ue = pd.Timestamp(u_item["end"]) if u_item.get("end") else max_d
                if _ue < min_d or _us > max_d:
                    continue
                _is_sel = (u_item["id"] == sel_upd["id"])
                _x0_s = max(_us, min_d).strftime("%Y-%m-%d")
                _x1_s = min(_ue, max_d).strftime("%Y-%m-%d")
                fig_obj.add_vrect(
                    x0=_x0_s, x1=_x1_s,
                    fillcolor="rgba(220,38,38,0.15)" if _is_sel else "rgba(79,70,229,0.08)",
                    line_width=1.5 if _is_sel else 0.8,
                    line_color="#DC2626" if _is_sel else "#6366F1",
                    annotation_text=u_item["short_label"],
                    annotation_position="top left",
                    annotation_font=dict(size=10, color="#991B1B" if _is_sel else "#3730A3"),
                )
            if cu_show_spam:
                for sp in GOOGLE_SPAM_UPDATES_2025_2026:
                    if cu_year_filter == "2026 Only" and sp["year"] != 2026:
                        continue
                    if cu_year_filter == "2025 Only" and sp["year"] != 2025:
                        continue
                    _sps = pd.Timestamp(sp["start"])
                    if min_d <= _sps <= max_d:
                        fig_obj.add_vline(
                            x=int(_sps.timestamp() * 1000),
                            line_width=1.1, line_dash="dot", line_color="#D97706",
                            annotation_text=sp["name"].replace(" Update", ""),
                            annotation_position="bottom right",
                            annotation_font=dict(size=9, color="#B45309"),
                        )

        def _metric_bar_fmt(val) -> str:
            if pd.isna(val):
                return "—"
            return f"{float(val):+.1f} spots" if _cu_is_rank else f"{float(val):+.1f}%"

        # Helper to build dynamic Before / During / After columns (never shows empty After columns on ongoing updates!)
        def _build_dynamic_cols(id_cols: list[str]) -> tuple[list[str], dict]:
            cols = list(id_cols) + ["pre_pos"]
            if _show_roll_cols:
                cols.append("roll_pos")
            if _show_post_cols:
                cols.append("post_pos")
            cols.append(_cu_pos_sh_c)
            cols.append("pre_clk_d")
            if _show_roll_cols:
                cols.append("roll_clk_pct")
            if _show_post_cols:
                cols.append("post_clk_pct")
            cols.append("pre_imp_d")
            if _show_roll_cols:
                cols.append("roll_imp_pct")
            if _show_post_cols:
                cols.append("post_imp_pct")
            cols.append("trajectory")

            cfg = {
                "pre_pos": st.column_config.NumberColumn("Before Rank", format="#%.1f"),
                "roll_pos": st.column_config.NumberColumn("During Rank", format="#%.1f"),
                "post_pos": st.column_config.NumberColumn("After Rank", format="#%.1f"),
                _cu_pos_sh_c: st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google; - = slipped DOWN"),
                "pre_clk_d": st.column_config.NumberColumn("Before Clicks/d", format="%.1f"),
                "roll_clk_pct": st.column_config.NumberColumn("During Clicks %", format="%+.1f%%"),
                "post_clk_pct": st.column_config.NumberColumn("After Clicks %", format="%+.1f%%"),
                "pre_imp_d": st.column_config.NumberColumn("Before Impr./d", format="%.1f"),
                "roll_imp_pct": st.column_config.NumberColumn("During Impr. %", format="%+.1f%%"),
                "post_imp_pct": st.column_config.NumberColumn("After Impr. %", format="%+.1f%%"),
                "trajectory": "Status",
            }
            return cols, cfg

        # Sync Zoom Curve toggle automatically whenever Primary Metric changes
        _cu_zoom_opts = ["Traffic", "Google Position (Rank)"]
        if (
            st.session_state.get("_cu_prev_metric_key") != cu_metric_key
            or st.session_state.get("cu_zoom_toggle") not in _cu_zoom_opts
        ):
            st.session_state["cu_zoom_toggle"] = "Google Position (Rank)" if _cu_is_rank else "Traffic"
            st.session_state["_cu_prev_metric_key"] = cu_metric_key

        # ======================================================================
        # SUB-TAB 1: OVERVIEW & GOOGLE RANK TREND (CRYSTAL CLEAR, ZERO BRAND CLUTTER)
        # ======================================================================
        with cu_t1:
            _cal_full = pd.date_range(cu_min_ts, cu_max_ts, freq="D")
            _org_daily = compute_daily_weighted_rank_series(_headline_src_df, _cal_full)

            # 1. Clean 3-Row Before -> During -> After Summary Table
            with st.container(border=True):
                st.markdown(f"#### :material/table_chart: Before → During → After Summary ({sel_upd['name']})")
                _disp_ps = phase_summary_df.copy()
                if cu_phase_mode == "During Rollout":
                    _disp_ps = _disp_ps[_disp_ps["Phase"].isin(["1. Before Update", "2. During Rollout"])]
                elif cu_phase_mode == "After Update (Settled)" and cu_win["has_post"]:
                    _disp_ps = _disp_ps[_disp_ps["Phase"].isin(["1. Before Update", "3. After Update"])]
                st.dataframe(
                    _disp_ps, width="stretch", hide_index=True, key="tbl_cu_phase_sum",
                    column_config={
                        "Clicks / Day": st.column_config.NumberColumn("Clicks / Day", format="%.1f"),
                        "Click Change": st.column_config.NumberColumn("Clicks vs Before", format="%+.1f%%"),
                        "Impr. / Day": st.column_config.NumberColumn("Impr. / Day", format="%.1f"),
                        "Impr. Change": st.column_config.NumberColumn("Impr. vs Before", format="%+.1f%%"),
                        "CTR (%)": st.column_config.NumberColumn("CTR", format="%.2f%%"),
                        "Avg Google Rank": st.column_config.NumberColumn("Avg Google Rank", format="#%.1f", help="Lower # = higher on Google"),
                        "Rank Move": st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google; - = slipped DOWN"),
                        "Page 1 Keywords": st.column_config.NumberColumn("Page 1 Keywords (#1–#10)", format="%d"),
                    },
                )

            # 2. Zoomed Core Update Impact Curve + Page 1 Visibility Tier Shift (Side by Side)
            _zc1, _zc2 = st.columns([1.45, 1.0])
            with _zc1:
                with st.container(border=True):
                    _zh1, _zh2 = st.columns([2.0, 1.35])
                    _zh1.markdown(f"#### :material/zoom_in: Zoomed Impact Curve: {sel_upd['short_label']}")
                    _zoom_view = _zh2.radio(
                        "Zoom Metric:",
                        _cu_zoom_opts,
                        horizontal=True,
                        key="cu_zoom_toggle",
                        label_visibility="collapsed",
                    )
                    _z_df = _org_daily[(_org_daily["date"] >= cu_win["chart_start"]) & (_org_daily["date"] <= cu_win["chart_end"])]
                    fig_z = go.Figure()
                    if _zoom_view == "Google Position (Rank)":
                        fig_z.add_trace(go.Scatter(
                            x=_z_df["date"], y=_z_df["organic_rank"], name="Daily Google Rank",
                            mode="lines+markers", connectgaps=True,
                            line=dict(color=CNXT_COLORS["emerald"], width=2.5), marker=dict(size=4.5),
                        ))
                        if _pre_wpos is not None:
                            fig_z.add_hline(y=_pre_wpos, line_dash="dash", line_color="#64748B", line_width=1.1, annotation_text=f"Before Avg (#{_pre_wpos:.1f})", annotation_position="top right", annotation_font=dict(size=10, color="#475569"))
                    else:
                        _base_line_v = _pre_imp_d if _cu_m_raw == "impressions" else _pre_clk_d
                        fig_z.add_trace(go.Scatter(
                            x=_z_df["date"], y=_z_df[_cu_m_raw], name=f"Daily Organic {_cu_m_raw.title()}",
                            mode="lines+markers", line=dict(color=CNXT_COLORS["blue"], width=2.4),
                            fill="tozeroy", fillcolor="rgba(0,90,172,0.08)", marker=dict(size=4.5),
                        ))
                        fig_z.add_hline(y=_base_line_v, line_dash="dash", line_color="#64748B", line_width=1.1, annotation_text=f"Before Avg ({_base_line_v:,.1f})", annotation_position="top right", annotation_font=dict(size=10, color="#475569"))

                    fig_z.add_vrect(
                        x0=cu_win["roll_start"].strftime("%Y-%m-%d"), x1=cu_win["roll_end"].strftime("%Y-%m-%d"),
                        fillcolor="rgba(220,38,38,0.14)", line_width=1.5, line_color="#DC2626",
                        annotation_text="ROLLOUT", annotation_position="top left",
                        annotation_font=dict(size=10, color="#991B1B"),
                    )
                    if cu_win["has_post"]:
                        fig_z.add_vrect(
                            x0=cu_win["post_start"].strftime("%Y-%m-%d"), x1=cu_win["post_end"].strftime("%Y-%m-%d"),
                            fillcolor="rgba(5,150,105,0.08)", line_width=0.9, line_color="#059669",
                            annotation_text="AFTER UPDATE", annotation_position="top left",
                            annotation_font=dict(size=10, color="#065F46"),
                        )
                    if _zoom_view == "Google Position (Rank)":
                        fig_z.update_layout(margin=dict(l=8, r=8, t=26, b=42), yaxis_title="Google Rank (#1 = Top)", yaxis=dict(autorange="reversed"), xaxis=dict(tickformat="%b %d"))
                    else:
                        fig_z.update_layout(margin=dict(l=8, r=8, t=26, b=42), yaxis_title=f"Daily {_cu_m_raw.title()}", xaxis=dict(tickformat="%b %d"))
                    st.plotly_chart(style_plotly_light(fig_z, height=315, legend_bottom=True, unified_hover=True), width="stretch")

            with _zc2:
                with st.container(border=True):
                    st.markdown("#### :material/stacked_bar_chart: Keyword Visibility Shift (Page 1 vs. Page 2+)")
                    st.caption("How many non-branded B2B keywords sat in Top 3, Page 1, Page 2, and Page 3+ before vs. after the update.")
                    _tier_df = build_core_rank_tier_distribution(cu_q_filt, cu_win, entity_col="query")
                    if not _tier_df.empty:
                        if cu_phase_mode == "During Rollout":
                            _tier_df = _tier_df[_tier_df["Phase"].isin(["1. Before Update", "2. During Rollout"])]
                        elif cu_phase_mode == "After Update (Settled)" and cu_win["has_post"]:
                            _tier_df = _tier_df[_tier_df["Phase"].isin(["1. Before Update", "3. After Update"])]
                        fig_tier = px.bar(
                            _tier_df, x="Rank Tier", y="Count", color="Phase", barmode="group", text_auto=",d",
                            color_discrete_map={"1. Before Update": "#94A3B8", "2. During Rollout": CNXT_COLORS["red"], "3. After Update": CNXT_COLORS["emerald"]},
                            labels={"Count": "B2B Keywords", "Rank Tier": ""},
                        )
                        fig_tier.update_traces(textposition="outside", cliponaxis=False)
                        fig_tier.update_layout(margin=dict(l=8, r=8, t=14, b=42))
                        st.plotly_chart(style_plotly_light(fig_tier, height=290, legend_bottom=True), width="stretch")
                    else:
                        st.info("Not enough ranking keywords to render tier distribution.")

            # 3. Full Historical Timeline (Traffic + Dedicated Google Rank Curve)
            if cu_year_filter == "2026 Only":
                _tl_min, _tl_max = max(cu_min_ts, pd.Timestamp("2025-12-18")), cu_max_ts
            elif cu_year_filter == "2025 Only":
                _tl_min, _tl_max = cu_min_ts, min(cu_max_ts, pd.Timestamp("2026-01-15"))
            else:
                _tl_min, _tl_max = cu_min_ts, cu_max_ts
            # Full 2025-2026 16-month timeline always uses 16-month untruncated sitewide non-branded series when query slice is window-scoped
            _tl_daily_src = (
                compute_daily_weighted_rank_series(cu_nb_site_daily, _cal_full)
                if (not cu_nb_site_daily.empty and not _use_sitewide_headline)
                else _org_daily
            )
            _org_tl = _tl_daily_src[(_tl_daily_src["date"] >= _tl_min) & (_tl_daily_src["date"] <= _tl_max)]

            with st.container(border=True):
                _tl1, _tl2 = st.columns([3.5, 1.3])
                _tl_scope_tag = "Sitewide Non-Branded" if (not _use_sitewide_headline and not cu_nb_site_daily.empty) else "Non-Branded Organic"
                _tl1.markdown(f"#### :material/timeline: Full {cu_year_filter} {_tl_scope_tag} Timeline ({cu_metric_lbl})")
                _smooth_7d = _tl2.checkbox("7-Day Smooth Average (Hide Weekend Dips)", value=True, key="cu_chk_smooth7")
                if _org_tl.empty:
                    st.info(f"No GSC daily history loaded inside **{cu_year_filter}**. Switch Year Filter to **All 2025–2026** to view the full timeline.")
                else:
                  fig_master = go.Figure()
                  if _cu_is_rank:
                      _y_m = _org_tl["organic_rank"].rolling(7, min_periods=1).mean().round(2) if _smooth_7d else _org_tl["organic_rank"]
                      fig_master.add_trace(go.Scatter(x=_org_tl["date"], y=_y_m, name="Organic Google Rank", mode="lines", connectgaps=True, line=dict(color=CNXT_COLORS["emerald"], width=2.5)))
                      _add_update_overlays(fig_master, _tl_min, _tl_max)
                      fig_master.update_layout(margin=dict(l=8, r=12, t=28, b=46), yaxis_title="Avg Google Rank (#1 = Top)", yaxis=dict(autorange="reversed"), xaxis=dict(tickformat="%b %d, %Y"))
                  else:
                      _y_m = _org_tl[_cu_m_raw].rolling(7, min_periods=1).mean().round(1) if _smooth_7d else _org_tl[_cu_m_raw]
                      fig_master.add_trace(go.Scatter(x=_org_tl["date"], y=_y_m, name=f"Organic {_cu_m_raw.title()}", mode="lines", line=dict(color=CNXT_COLORS["blue"], width=2.5), fill="tozeroy", fillcolor="rgba(0,90,172,0.08)"))
                      _add_update_overlays(fig_master, _tl_min, _tl_max)
                      fig_master.update_layout(margin=dict(l=8, r=12, t=28, b=46), yaxis_title=f"{'7d Avg ' if _smooth_7d else 'Daily '}{_cu_m_raw.title()}", xaxis=dict(tickformat="%b %d, %Y"))
                  st.plotly_chart(style_plotly_light(fig_master, height=310, legend_bottom=True, unified_hover=True), width="stretch")
                  st.caption("Red band = selected Core Update; indigo bands = other 2025–2026 Core Updates; amber dotted lines = Google Spam Updates.")

            if not _cu_is_rank and not _org_tl.empty:
                with st.container(border=True):
                    st.markdown(f"#### :material/leaderboard: Full {cu_year_filter} Google Position Trend (Higher Line = Better Rank)")
                    _rk_s = _org_tl["organic_rank"].rolling(7, min_periods=1).mean().round(2) if _smooth_7d else _org_tl["organic_rank"]
                    fig_rk_full = go.Figure()
                    fig_rk_full.add_trace(go.Scatter(x=_org_tl["date"], y=_rk_s, name="Non-Branded Organic Rank", mode="lines", connectgaps=True, line=dict(color=CNXT_COLORS["emerald"], width=2.4)))
                    _add_update_overlays(fig_rk_full, _tl_min, _tl_max)
                    fig_rk_full.update_layout(margin=dict(l=8, r=12, t=26, b=46), yaxis_title="Avg Google Rank (#1 = Top)", yaxis=dict(autorange="reversed"), xaxis=dict(tickformat="%b %d, %Y"))
                    st.plotly_chart(style_plotly_light(fig_rk_full, height=255, legend_bottom=True, unified_hover=True), width="stretch")

        # ======================================================================
        # SUB-TAB 2: INDUSTRIES (PILLARS) & SUBTOPICS
        # ======================================================================
        with cu_t2:
            if pillar_impact_df.empty:
                st.info("No industry data under your active filters.")
            else:
                with st.container(border=True):
                    st.markdown(f"#### :material/leaderboard: Which Connext Industries Won or Dropped? ({_cu_phase_lbl} • {cu_metric_lbl})")
                    _p_plot = pillar_impact_df[pillar_impact_df[_cu_pct_c].notna()].sort_values(_cu_pct_c, ascending=True).copy()
                    if not _p_plot.empty:
                        _p_plot["Direction"] = np.where(_p_plot[_cu_pct_c] >= 0, "Gained (+)", "Dropped (-)")
                        _p_plot["_rk_lbl"] = [_fmt_pos_pair(a, b, c) for a, b, c in zip(_p_plot["pre_pos"], _p_plot[_cu_pos_cur_c], _p_plot[_cu_pos_sh_c])]
                        fig_pil = px.bar(
                            _p_plot, x=_cu_pct_c, y="pillar", orientation="h", color="Direction",
                            text=_p_plot[_cu_pct_c].apply(_metric_bar_fmt),
                            color_discrete_map={"Gained (+)": CNXT_COLORS["emerald"], "Dropped (-)": CNXT_COLORS["red"]},
                            custom_data=["pre_clk_d", "pre_imp_d", "_rk_lbl", "trajectory"],
                            labels={_cu_pct_c: f"{'Google Rank Move (+ = Higher)' if _cu_is_rank else f'% Change ({_cu_phase_lbl})'}", "pillar": "", "Direction": ""},
                        )
                        fig_pil.update_traces(
                            textposition="outside", cliponaxis=False,
                            hovertemplate=f"<b>%{{y}}</b><br>{'Rank Move' if _cu_is_rank else 'Change'}: <b>%{{x:+.1f}}{' spots' if _cu_is_rank else '%'}</b><br>Google Rank: <b>%{{customdata[2]}}</b><br>Before Update: %{{customdata[0]:,.1f}} clicks/d • %{{customdata[1]:,.1f}} impr./d<br>Status: %{{customdata[3]}}<extra></extra>",
                        )
                        fig_pil.update_layout(margin=dict(l=8, r=86, t=10, b=42))
                        st.plotly_chart(style_plotly_light(fig_pil, height=max(290, len(_p_plot) * 34), legend_bottom=True), width="stretch")

                _pw1, _pw2 = st.columns(2)
                _p_win_cols = ["pillar", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, "pre_clk_d", f"{_cu_pfx}_clk_pct", "pre_imp_d", f"{_cu_pfx}_imp_pct", "trajectory"]
                _p_col_cfg = {
                    "pillar": "Industry (Pillar)",
                    "pre_pos": st.column_config.NumberColumn("Before Rank", format="#%.1f"),
                    _cu_pos_cur_c: st.column_config.NumberColumn(f"{_cu_phase_lbl.split()[0]} Rank", format="#%.1f"),
                    _cu_pos_sh_c: st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google"),
                    "pre_clk_d": st.column_config.NumberColumn("Before Clicks/d", format="%.1f"),
                    f"{_cu_pfx}_clk_pct": st.column_config.NumberColumn("Clicks %", format="%+.1f%%"),
                    "pre_imp_d": st.column_config.NumberColumn("Before Impr./d", format="%.1f"),
                    f"{_cu_pfx}_imp_pct": st.column_config.NumberColumn("Impr. %", format="%+.1f%%"),
                    "trajectory": "Status",
                }
                with _pw1:
                    with st.container(border=True):
                        st.markdown(f"#### :material/trending_up: Winning Industries ({_cu_phase_lbl})")
                        _p_win = pillar_impact_df[pillar_impact_df[_cu_abs_c].notna() & (pillar_impact_df[_cu_abs_c] > 0)].sort_values(_cu_abs_c, ascending=False)
                        if _p_win.empty:
                            st.info("No positive industry gainers in this phase.")
                        else:
                            st.dataframe(_p_win[_p_win_cols], width="stretch", hide_index=True, key="tbl_cu_pil_win", column_config=_p_col_cfg)
                with _pw2:
                    with st.container(border=True):
                        st.markdown(f"#### :material/trending_down: Declining Industries ({_cu_phase_lbl})")
                        _p_los = pillar_impact_df[pillar_impact_df[_cu_abs_c].notna() & (pillar_impact_df[_cu_abs_c] < 0)].sort_values(_cu_abs_c, ascending=True)
                        if _p_los.empty:
                            st.success("Zero declining industries in this phase.")
                        else:
                            st.dataframe(_p_los[_p_win_cols], width="stretch", hide_index=True, key="tbl_cu_pil_los", column_config=_p_col_cfg)

                with st.container(border=True):
                    _sh1, _sh2, _sh3 = st.columns([2.2, 1.2, 1.1])
                    _sh1.markdown(f"#### :material/hub: Subtopic Impact Explorer ({len(subtopic_impact_df)} Active Subtopics)")
                    _sub_q = _sh2.text_input("Search Subtopics:", placeholder="e.g., billing, accounting", key="cu_sub_search", label_visibility="collapsed")
                    _sub_dir = _sh3.selectbox("Filter Subtopics:", ["All Subtopics", "Winners Only (+)", "Drops Only (-)"], key="cu_sub_dir", label_visibility="collapsed")
                    _sv = subtopic_impact_df.copy()
                    if _sub_q.strip():
                        _si, _se = _parse_search_terms(_sub_q)
                        _sv = _sv[_sv.apply(lambda r: _matches_search_terms(f"{r['subtopic']} {r['pillar']}", _si, _se), axis=1)]
                    if "Winners" in _sub_dir:
                        _sv = _sv[_sv[_cu_abs_c].notna() & (_sv[_cu_abs_c] > 0)].sort_values(_cu_abs_c, ascending=False)
                    elif "Drops" in _sub_dir:
                        _sv = _sv[_sv[_cu_abs_c].notna() & (_sv[_cu_abs_c] < 0)].sort_values(_cu_abs_c, ascending=True)
                    else:
                        _sv = _sv.sort_values(_cu_abs_c, key=lambda s: s.abs().fillna(-1), ascending=False)
                    _sub_cols, _sub_cfg = _build_dynamic_cols(["subtopic", "pillar"])
                    _sub_cfg.update({"subtopic": st.column_config.TextColumn("Subtopic", width="medium"), "pillar": "Industry"})
                    st.dataframe(_sv[_sub_cols], width="stretch", hide_index=True, key="tbl_cu_subtopics", column_config=_sub_cfg)

        # ======================================================================
        # SUB-TAB 3: PAGES & PAGE TYPES
        # ======================================================================
        with cu_t3:
            if page_impact_df.empty:
                st.info("No page-level GSC data matched your active Industry/Subtopic/Page Type filters.")
            else:
                with st.container(border=True):
                    st.markdown(f"#### :material/account_tree: Impact by Page Type — Commercial Pages vs. Blogs ({_cu_phase_lbl})")
                    st.caption("Page totals come from GSC's page-level endpoint (career/legal utility URLs excluded when Noise filter is active; use Advanced Filters above to isolate specific Page Types).")
                    if not ptype_impact_df.empty:
                        _pt_p = ptype_impact_df[ptype_impact_df[_cu_pct_c].notna()].sort_values(_cu_pct_c, ascending=True).copy()
                        if not _pt_p.empty:
                            _pt_p["Direction"] = np.where(_pt_p[_cu_pct_c] >= 0, "Gained (+)", "Dropped (-)")
                            _pt_p["_rk_lbl"] = [_fmt_pos_pair(a, b, c) for a, b, c in zip(_pt_p["pre_pos"], _pt_p[_cu_pos_cur_c], _pt_p[_cu_pos_sh_c])]
                            fig_pt = px.bar(
                                _pt_p, x=_cu_pct_c, y="page_type", orientation="h", color="Direction",
                                text=_pt_p[_cu_pct_c].apply(_metric_bar_fmt),
                                custom_data=["_rk_lbl", "pre_clk_d", "pre_imp_d"],
                                color_discrete_map={"Gained (+)": CNXT_COLORS["emerald"], "Dropped (-)": CNXT_COLORS["red"]},
                                labels={_cu_pct_c: f"{'Rank Move (+ = Higher)' if _cu_is_rank else f'% Change ({_cu_phase_lbl})'}", "page_type": "", "Direction": ""},
                            )
                            fig_pt.update_traces(
                                textposition="outside", cliponaxis=False,
                                hovertemplate=f"<b>%{{y}}</b><br>{'Rank Move' if _cu_is_rank else 'Change'}: <b>%{{x:+.1f}}{' spots' if _cu_is_rank else '%'}</b><br>Google Rank: <b>%{{customdata[0]}}</b><br>Before: %{{customdata[1]:,.1f}} clicks/d • %{{customdata[2]:,.1f}} impr./d<extra></extra>",
                            )
                            fig_pt.update_layout(margin=dict(l=8, r=86, t=10, b=42))
                            st.plotly_chart(style_plotly_light(fig_pt, height=max(250, len(_pt_p) * 32), legend_bottom=True), width="stretch")

                        _pt_cols, _pt_cfg = _build_dynamic_cols(["page_type"])
                        _pt_cfg["page_type"] = "Page Type"
                        st.dataframe(ptype_impact_df[_pt_cols], width="stretch", hide_index=True, key="tbl_cu_ptypes", column_config=_pt_cfg)

                _pgf1, _pgf2 = st.columns([2.2, 1.0])
                _pg_q = _pgf1.text_input("Search Connext URLs:", placeholder="e.g., /industries/healthcare, medical-billing, -blog", key="cu_pg_search")
                _pg_min_imp = _pgf2.number_input("Min Impr./Day (Filter Low-Vol Noise):", min_value=1.0, max_value=500.0, value=1.0, step=1.0, key="cu_pg_min_imp")
                _pg_scoped = page_impact_df[(page_impact_df["pre_imp_d"] >= _pg_min_imp) | (page_impact_df[f"{_cu_pfx}_imp_d"] >= _pg_min_imp)].copy()
                if _pg_q.strip():
                    _pi, _pe = _parse_search_terms(_pg_q)
                    _pg_scoped = _pg_scoped[_pg_scoped["page"].apply(lambda u: _matches_search_terms(u, _pi, _pe))]

                _pg1, _pg2 = st.columns(2)
                _pg_cols = ["page", "page_type", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, "pre_clk_d", f"{_cu_pfx}_clk_pct", "pre_imp_d", f"{_cu_pfx}_imp_pct", "trajectory"]
                _pg_cfg = {
                    "page": st.column_config.LinkColumn("Connext Path", display_text=r"https?://(?:www\.)?connextglobal\.com(.*)"),
                    "page_type": "Type",
                    "pre_pos": st.column_config.NumberColumn("Before Rank", format="#%.1f"),
                    _cu_pos_cur_c: st.column_config.NumberColumn(f"{_cu_phase_lbl.split()[0]} Rank", format="#%.1f"),
                    _cu_pos_sh_c: st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google"),
                    "pre_clk_d": st.column_config.NumberColumn("Before Clicks/d", format="%.1f"),
                    f"{_cu_pfx}_clk_pct": st.column_config.NumberColumn("Clicks %", format="%+.1f%%"),
                    "pre_imp_d": st.column_config.NumberColumn("Before Impr./d", format="%.1f"),
                    f"{_cu_pfx}_imp_pct": st.column_config.NumberColumn("Impr. %", format="%+.1f%%"),
                    "trajectory": "Status",
                }
                with _pg1:
                    with st.container(border=True):
                        st.markdown(f"#### :material/arrow_upward: Top Winning Pages ({_cu_phase_lbl})")
                        _pg_win = _pg_scoped[_pg_scoped[_cu_abs_c].notna() & (_pg_scoped[_cu_abs_c] > 0)].sort_values([_cu_abs_c, "pre_imp_d"], ascending=[False, False]).head(35)
                        if _pg_win.empty:
                            st.info("No winning pages detected in this phase under current filters.")
                        else:
                            st.dataframe(_pg_win[_pg_cols], width="stretch", hide_index=True, key="tbl_cu_pg_win", column_config=_pg_cfg)
                with _pg2:
                    with st.container(border=True):
                        st.markdown(f"#### :material/arrow_downward: Top Declining Pages ({_cu_phase_lbl})")
                        _pg_los = _pg_scoped[_pg_scoped[_cu_abs_c].notna() & (_pg_scoped[_cu_abs_c] < 0)].sort_values([_cu_abs_c, "pre_imp_d"], ascending=[True, False]).head(35)
                        if _pg_los.empty:
                            st.success("Zero declining pages detected in this phase.")
                        else:
                            st.dataframe(_pg_los[_pg_cols], width="stretch", hide_index=True, key="tbl_cu_pg_los", column_config=_pg_cfg)

        # ======================================================================
        # SUB-TAB 4: KEYWORDS, BUYER FUNNEL & AI ZERO-CLICK DETECTOR
        # ======================================================================
        with cu_t4:
            _fk1, _fk2 = st.columns([1.05, 1.30])
            with _fk1:
                with st.container(border=True):
                    st.markdown(f"#### :material/filter_alt: Buyer Funnel Impact ({_cu_phase_lbl})")
                    st.caption("Did Google shift Ready-to-Buy (BOFU), Comparing (MOFU), or Educational (TOFU) searches differently?")
                    if not funnel_impact_df.empty:
                        _fn_cols, _fn_cfg = _build_dynamic_cols(["funnel"])
                        _fn_cfg["funnel"] = "Funnel Stage"
                        st.dataframe(funnel_impact_df[_fn_cols], width="stretch", hide_index=True, key="tbl_cu_funnel", column_config=_fn_cfg)
            with _fk2:
                with st.container(border=True):
                    st.markdown("#### :material/scatter_plot: AI Overview / Zero-Click Impact Detector")
                    st.caption("Red dots in the bottom-right kept or improved their Google Rank, yet lost CTR — a clear sign Google AI Overviews took the clicks.")
                    _ctr_dc = f"{_cu_pfx}_ctr_delta"
                    _sc_kw = (
                        kw_impact_df[
                            (kw_impact_df["pre_imp_d"] >= 5.0)
                            & kw_impact_df["pre_imp_d"].notna()
                            & kw_impact_df[_cu_pos_sh_c].notna()
                            & kw_impact_df[_ctr_dc].notna()
                        ]
                        .head(150)
                        .copy()
                        if not kw_impact_df.empty else pd.DataFrame()
                    )
                    if not _sc_kw.empty:
                        def _zc_signal(r):
                            if float(r[_cu_pos_sh_c]) >= -0.5 and float(r[_ctr_dc]) <= -1.0:
                                return "Zero-Click Risk (AI Overview)"
                            if float(r[_cu_pos_sh_c]) >= 0.5 and float(r[_ctr_dc]) >= 0.0:
                                return "Healthy Gain (Rank & CTR Up)"
                            if float(r[_cu_pos_sh_c]) <= -1.5:
                                return "Rank Slip (Lost Position)"
                            return "Stable / Mixed"
                        _sc_kw["Impact Signal"] = _sc_kw.apply(_zc_signal, axis=1)
                        fig_sc = px.scatter(
                            _sc_kw, x=_cu_pos_sh_c, y=_ctr_dc,
                            size="pre_imp_d", color="Impact Signal",
                            hover_name="query",
                            hover_data={"pre_pos": ":.1f", _cu_pos_cur_c: ":.1f", "pre_imp_d": ":.1f", "pillar": True},
                            color_discrete_map={
                                "Zero-Click Risk (AI Overview)": CNXT_COLORS["red"],
                                "Healthy Gain (Rank & CTR Up)": CNXT_COLORS["emerald"],
                                "Rank Slip (Lost Position)": CNXT_COLORS["sun"],
                                "Stable / Mixed": CNXT_COLORS["blue"],
                            },
                            labels={_cu_pos_sh_c: "Google Rank Move (+ = Climbed Higher)", _ctr_dc: "CTR Change (percentage pts)", "Impact Signal": ""},
                        )
                        fig_sc.add_hline(y=0, line_dash="dash", line_color="#CBD5E1")
                        fig_sc.add_vline(x=0, line_dash="dash", line_color="#CBD5E1")
                        fig_sc.update_layout(margin=dict(l=8, r=8, t=10, b=42))
                        st.plotly_chart(style_plotly_light(fig_sc, height=280, legend_bottom=True), width="stretch")
                    else:
                        st.info("Not enough high-volume keywords with Before & After rankings to render the Zero-Click detector.")

            _kwf1, _kwf2 = st.columns([2.2, 1.0])
            _kw_q = _kwf1.text_input("Search Keywords:", placeholder="e.g., medical billing, accounting, -free", key="cu_kw_search")
            _kw_min_imp = _kwf2.number_input("Min Impr./Day (Filter Long-Tail Noise):", min_value=1.0, max_value=500.0, value=1.0, step=1.0, key="cu_kw_min_imp")
            _kw_scoped = kw_impact_df[(kw_impact_df["pre_imp_d"] >= _kw_min_imp) | (kw_impact_df[f"{_cu_pfx}_imp_d"] >= _kw_min_imp)].copy() if not kw_impact_df.empty else pd.DataFrame()
            if _kw_q.strip() and not _kw_scoped.empty:
                _ki, _ke = _parse_search_terms(_kw_q)
                _kw_scoped = _kw_scoped[_kw_scoped["query"].apply(lambda q: _matches_search_terms(q, _ki, _ke))]

            _kw1, _kw2 = st.columns(2)
            _kw_cols = ["query", "pillar", "subtopic", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, "pre_clk_d", f"{_cu_pfx}_clk_pct", "pre_imp_d", f"{_cu_pfx}_imp_pct"]
            _kw_cfg = {
                "query": "Keyword", "pillar": "Industry", "subtopic": "Subtopic",
                "pre_pos": st.column_config.NumberColumn("Before Rank", format="#%.1f"),
                _cu_pos_cur_c: st.column_config.NumberColumn(f"{_cu_phase_lbl.split()[0]} Rank", format="#%.1f"),
                _cu_pos_sh_c: st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google"),
                "pre_clk_d": st.column_config.NumberColumn("Before Clicks/d", format="%.1f"),
                f"{_cu_pfx}_clk_pct": st.column_config.NumberColumn("Clicks %", format="%+.1f%%"),
                "pre_imp_d": st.column_config.NumberColumn("Before Impr./d", format="%.1f"),
                f"{_cu_pfx}_imp_pct": st.column_config.NumberColumn("Impr. %", format="%+.1f%%"),
            }
            with _kw1:
                with st.container(border=True):
                    st.markdown(f"#### :material/trending_up: Top Winning Keywords ({_cu_phase_lbl})")
                    _k_win = _kw_scoped[_kw_scoped[_cu_abs_c].notna() & (_kw_scoped[_cu_abs_c] > 0)].sort_values([_cu_abs_c, "pre_imp_d"], ascending=[False, False]).head(40) if not _kw_scoped.empty else pd.DataFrame()
                    if _k_win.empty:
                        st.info("No winning keywords in this view.")
                    else:
                        st.dataframe(_k_win[_kw_cols], width="stretch", hide_index=True, key="tbl_cu_kw_win", column_config=_kw_cfg)
            with _kw2:
                with st.container(border=True):
                    st.markdown(f"#### :material/trending_down: Biggest Losing Keywords ({_cu_phase_lbl})")
                    _k_los = _kw_scoped[_kw_scoped[_cu_abs_c].notna() & (_kw_scoped[_cu_abs_c] < 0)].sort_values([_cu_abs_c, "pre_imp_d"], ascending=[True, False]).head(40) if not _kw_scoped.empty else pd.DataFrame()
                    if _k_los.empty:
                        st.success("Zero losing keywords in this view.")
                    else:
                        st.dataframe(_k_los[_kw_cols], width="stretch", hide_index=True, key="tbl_cu_kw_los", column_config=_kw_cfg)

        # ======================================================================
        # SUB-TAB 5: COUNTRIES & DEVICES
        # ======================================================================
        with cu_t5:
            if country_impact_df.empty and device_impact_df.empty:
                st.info("Country and Device breakdowns require Live Google Search Console API sync.")
            else:
                st.caption(
                    "Note: Country & Device totals come directly from GSC's sitewide endpoints (**All Organic Search — Branded + Non-Branded**, zero privacy sampling"
                    + (", not narrowed by Industry/Subtopic" if _has_topic_filter else "")
                    + ")."
                )
                _gc1, _gc2 = st.columns([1.4, 1.0])
                with _gc1:
                    with st.container(border=True):
                        st.markdown(f"#### :material/public: Top 15 Countries Impact ({_cu_phase_lbl} • {cu_metric_lbl})")
                        if not country_impact_df.empty:
                            _top_c = country_impact_df[country_impact_df[_cu_pct_c].notna()].sort_values("pre_imp_d", ascending=False).head(15).sort_values(_cu_pct_c, ascending=True).copy()
                            if not _top_c.empty:
                                _top_c["Direction"] = np.where(_top_c[_cu_pct_c] >= 0, "Gained (+)", "Dropped (-)")
                                _top_c["_rk_lbl"] = [_fmt_pos_pair(a, b, c) for a, b, c in zip(_top_c["pre_pos"], _top_c[_cu_pos_cur_c], _top_c[_cu_pos_sh_c])]
                                fig_geo = px.bar(
                                    _top_c, x=_cu_pct_c, y="country_name", orientation="h", color="Direction",
                                    text=_top_c[_cu_pct_c].apply(_metric_bar_fmt),
                                    custom_data=["_rk_lbl", "pre_clk_d", "pre_imp_d"],
                                    color_discrete_map={"Gained (+)": CNXT_COLORS["emerald"], "Dropped (-)": CNXT_COLORS["red"]},
                                    labels={_cu_pct_c: f"{'Rank Move (+ = Higher)' if _cu_is_rank else f'% Change ({_cu_phase_lbl})'}", "country_name": "", "Direction": ""},
                                )
                                fig_geo.update_traces(
                                    textposition="outside", cliponaxis=False,
                                    hovertemplate=f"<b>%{{y}}</b><br>{'Rank Move' if _cu_is_rank else 'Change'}: <b>%{{x:+.1f}}{' spots' if _cu_is_rank else '%'}</b><br>Google Rank: <b>%{{customdata[0]}}</b><br>Before: %{{customdata[1]:,.1f}} clicks/d • %{{customdata[2]:,.1f}} impr./d<extra></extra>",
                                )
                                fig_geo.update_layout(margin=dict(l=8, r=84, t=10, b=42))
                                st.plotly_chart(style_plotly_light(fig_geo, height=380, legend_bottom=True), width="stretch")
                with _gc2:
                    with st.container(border=True):
                        st.markdown("#### :material/devices: Desktop vs. Mobile vs. Tablet")
                        if not device_impact_df.empty:
                            _dv_rows = []
                            _d_pre = "pre_pos" if _cu_is_rank else ("pre_clk_d" if cu_metric_key == "clicks" else "pre_imp_d")
                            _d_rol = "roll_pos" if _cu_is_rank else ("roll_clk_d" if cu_metric_key == "clicks" else "roll_imp_d")
                            _d_pst = "post_pos" if _cu_is_rank else ("post_clk_d" if cu_metric_key == "clicks" else "post_imp_d")
                            for _, dr in device_impact_df.iterrows():
                                _dlbl = str(dr["device"]).title()
                                if pd.notna(dr[_d_pre]):
                                    _dv_rows.append({"Device": _dlbl, "Phase": "1. Before Update", "Value": float(dr[_d_pre])})
                                if _show_roll_cols and pd.notna(dr[_d_rol]):
                                    _dv_rows.append({"Device": _dlbl, "Phase": "2. During Rollout", "Value": float(dr[_d_rol])})
                                if _show_post_cols and pd.notna(dr[_d_pst]):
                                    _dv_rows.append({"Device": _dlbl, "Phase": "3. After Update", "Value": float(dr[_d_pst])})
                            if _dv_rows:
                                _dv_df = pd.DataFrame(_dv_rows)
                                _dv_df["Lbl"] = _dv_df["Value"].apply(lambda v: f"#{v:.1f}" if _cu_is_rank else f"{v:,.1f}")
                                fig_dev = px.bar(
                                    _dv_df, x="Device", y="Value", color="Phase", barmode="group", text="Lbl",
                                    color_discrete_map={"1. Before Update": "#94A3B8", "2. During Rollout": CNXT_COLORS["red"], "3. After Update": CNXT_COLORS["emerald"]},
                                    labels={"Value": "Avg Google Rank (Lower # = Better)" if _cu_is_rank else _cu_unit, "Device": ""},
                                )
                                fig_dev.update_traces(textposition="outside", cliponaxis=False)
                                fig_dev.update_layout(margin=dict(l=8, r=8, t=18, b=46))
                                st.plotly_chart(style_plotly_light(fig_dev, height=265, legend_bottom=True), width="stretch")
                            _dv_cols, _dv_cfg = _build_dynamic_cols(["device"])
                            _dv_cfg["device"] = "Device"
                            st.dataframe(device_impact_df[_dv_cols], width="stretch", hide_index=True, key="tbl_cu_devices", column_config=_dv_cfg)

                if not country_impact_df.empty:
                    with st.container(border=True):
                        st.markdown(f"#### :material/flag: Complete Country Breakdown ({len(country_impact_df)} Countries)")
                        _cn_cols, _cn_cfg = _build_dynamic_cols(["country_name"])
                        _cn_cfg["country_name"] = "Country"
                        st.dataframe(country_impact_df[_cn_cols].head(60), width="stretch", hide_index=True, key="tbl_cu_countries", column_config=_cn_cfg)

        # ======================================================================
        # SUB-TAB 6: ALL 2025-2026 CORE UPDATES SCORECARD, EXCEL EXPORT & GEMINI AI
        # ======================================================================
        with cu_t6:
            with st.container(border=True):
                st.markdown(f"#### :material/history: All 2025–2026 Google Core Updates at a Glance ({cu_year_filter})")
                st.caption(
                    "Compare Connext's untruncated **sitewide non-branded** organic traffic and Google position across every official 2025–2026 Core Update (16-month GSC history"
                    + ("; Industry/Subtopic filters apply to the selected update above" if _has_topic_filter else "")
                    + ")."
                )
                _all_u_src_df = cu_nb_site_daily if (not cu_nb_site_daily.empty and _brand_split_ok) else cu_q_filt
                _all_u_rows = []
                for u_item in _yr_updates:
                    _w_i = compute_core_update_windows(u_item, cu_min_ts, cu_max_ts, window_days=int(cu_win_days))
                    _ps_i = build_core_phase_summary_table(_all_u_src_df, _w_i) if (_w_i["has_pre"] and _w_i["has_rollout"]) else pd.DataFrame()
                    if not _ps_i.empty:
                        _pre_i = _ps_i.iloc[0]
                        _rol_i = _ps_i[_ps_i["Phase"] == "2. During Rollout"].iloc[0] if "2. During Rollout" in _ps_i["Phase"].values else None
                        _pst_i = _ps_i[_ps_i["Phase"] == "3. After Update"].iloc[0] if "3. After Update" in _ps_i["Phase"].values else None
                        _m_chg_col = "Impr. Change" if cu_metric_key == "impressions" else "Click Change"
                        _m_base_col = "Impr. / Day" if (_cu_is_rank or cu_metric_key == "impressions") else "Clicks / Day"
                        _r_pct = float(_rol_i[_m_chg_col]) if (_rol_i is not None and pd.notna(_rol_i[_m_chg_col])) else np.nan
                        _p_pct = float(_pst_i[_m_chg_col]) if (_pst_i is not None and pd.notna(_pst_i[_m_chg_col])) else np.nan
                        _r_sh = float(_rol_i["Rank Move"]) if (_rol_i is not None and pd.notna(_rol_i["Rank Move"])) else np.nan
                        _p_sh = float(_pst_i["Rank Move"]) if (_pst_i is not None and pd.notna(_pst_i["Rank Move"])) else np.nan
                        _verdict_i = _classify_core_trajectory(
                            _r_sh if _cu_is_rank else _r_pct,
                            (_p_sh if _cu_is_rank else _p_pct) if _pst_i is not None else None,
                            _pst_i is not None,
                            metric_key=cu_metric_key,
                            base_val=float(_pre_i[_m_base_col]),
                        )
                        _all_u_rows.append({
                            "Core Update": u_item["name"],
                            "Dates": f"{u_item['start']} → {u_item['end'] or 'Ongoing'}",
                            "Status": u_item["status"],
                            "Before Rank": float(_pre_i["Avg Google Rank"]) if pd.notna(_pre_i["Avg Google Rank"]) else np.nan,
                            "After / Current Rank": float(_pst_i["Avg Google Rank"]) if (_pst_i is not None and pd.notna(_pst_i["Avg Google Rank"])) else (float(_rol_i["Avg Google Rank"]) if (_rol_i is not None and pd.notna(_rol_i["Avg Google Rank"])) else np.nan),
                            "Rank Move": _p_sh if pd.notna(_p_sh) else _r_sh,
                            "During %": _r_pct,
                            "After %": _p_pct,
                            "Outcome": _verdict_i,
                            "Official Focus": u_item["focus"],
                        })
                    else:
                        _all_u_rows.append({
                            "Core Update": u_item["name"],
                            "Dates": f"{u_item['start']} → {u_item['end'] or 'Ongoing'}",
                            "Status": "Outside 16m GSC",
                            "Before Rank": np.nan, "After / Current Rank": np.nan, "Rank Move": np.nan,
                            "During %": np.nan, "After %": np.nan,
                            "Outcome": "Outside GSC Window",
                            "Official Focus": u_item["focus"],
                        })
                _all_u_df = pd.DataFrame(_all_u_rows)
                st.dataframe(
                    _all_u_df, width="stretch", hide_index=True, key="tbl_cu_all_25_26",
                    column_config={
                        "Before Rank": st.column_config.NumberColumn("Before Rank", format="#%.1f"),
                        "After / Current Rank": st.column_config.NumberColumn("After Rank", format="#%.1f"),
                        "Rank Move": st.column_config.NumberColumn("Rank Move", format="%+.1f", help="+ = climbed UP on Google"),
                        "During %": st.column_config.NumberColumn(f"During {'Impr.' if cu_metric_key == 'impressions' else 'Clicks'} %", format="%+.1f%%"),
                        "After %": st.column_config.NumberColumn(f"After {'Impr.' if cu_metric_key == 'impressions' else 'Clicks'} %", format="%+.1f%%"),
                        "Official Focus": st.column_config.TextColumn("What Google Targeted", width="large"),
                    },
                )

            with st.container(border=True):
                st.markdown("#### :material/download: Export Complete Core Update Report (.xlsx)")
                _cu_xlsx_sig = (_cu_ann_sig, sel_upd["id"], cu_year_filter, cu_phase_mode, cu_metric_key, int(cu_win_days), tuple(sel_cu_pillars), tuple(sel_cu_subs), tuple(sel_cu_ptypes), tuple(sel_cu_countries))
                if _pc.get("cu_xlsx_sig") == _cu_xlsx_sig and "cu_xlsx" in _pc:
                    _cu_xlsx = _pc["cu_xlsx"]
                else:
                    _cu_xlsx = build_enterprise_excel_bytes({
                        "Phase Summary": phase_summary_df,
                        "All 2025-2026 Core Updates": _all_u_df,
                        "Industries Impact": pillar_impact_df,
                        "Subtopics Impact": subtopic_impact_df,
                        "Page Type Impact": ptype_impact_df,
                        "Page Winners & Losers": page_impact_df.head(250) if not page_impact_df.empty else pd.DataFrame(),
                        "Country Impact": country_impact_df.head(100) if not country_impact_df.empty else pd.DataFrame(),
                        "Device Impact": device_impact_df,
                        "Funnel Stage Impact": funnel_impact_df,
                        "Keyword Movers": kw_impact_df.head(300) if not kw_impact_df.empty else pd.DataFrame(),
                    })
                    _pc["cu_xlsx_sig"] = _cu_xlsx_sig
                    _pc["cu_xlsx"] = _cu_xlsx
                st.download_button(
                    f"Download {sel_upd['short_label']} Full Multi-Sheet Report (.xlsx)",
                    _cu_xlsx,
                    file_name=f"connext_core_update_{sel_upd['id']}_{datetime.now(timezone.utc).strftime('%Y%m%d')}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    icon=":material/download:",
                    type="primary",
                    key="dl_cu_full_xlsx",
                    width="stretch",
                )

            if gemini_secret_key:
                with st.container(border=True):
                    st.markdown("#### :material/psychology: Gemini AI Root-Cause & Recovery Action Plan")
                    _cu_ai_k = make_stable_key("gem_cu_pm_v3", sel_upd["id"], cu_phase_mode, cu_metric_key, int(cu_win_days), ",".join(sel_cu_pillars), ",".join(sel_cu_subs), ",".join(sel_cu_ptypes), ",".join(sel_cu_countries), bool(cu_excl_noise))
                    if st.button(f"Generate Plain-English Post-Mortem & Recovery Plan for {sel_upd['name']} (Gemini AI)", icon=":material/auto_awesome:", type="primary", key=f"btn_{_cu_ai_k}"):
                        with st.spinner("Synthesizing Core Update post-mortem from verified non-branded organic data..."):
                            _pm_traf_c = f"{_cu_pfx}_imp_pct" if cu_metric_key == "impressions" else f"{_cu_pfx}_clk_pct"
                            _pm_payload = {
                                "update": sel_upd,
                                "phase_focus": _cu_phase_lbl,
                                "metric": _cu_unit,
                                "overall_phase_summary": phase_summary_df.to_dict(orient="records") if not phase_summary_df.empty else [],
                                "top_winning_industries": pillar_impact_df[pillar_impact_df[_cu_abs_c].notna()].sort_values(_cu_abs_c, ascending=False).head(4)[["pillar", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, _pm_traf_c, "trajectory"]].to_dict(orient="records") if not pillar_impact_df.empty else [],
                                "top_losing_industries": pillar_impact_df[pillar_impact_df[_cu_abs_c].notna()].sort_values(_cu_abs_c, ascending=True).head(4)[["pillar", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, _pm_traf_c, "trajectory"]].to_dict(orient="records") if not pillar_impact_df.empty else [],
                                "top_losing_pages": page_impact_df[page_impact_df[_cu_abs_c].notna()].sort_values(_cu_abs_c, ascending=True).head(6)[["page", "page_type", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, _pm_traf_c]].to_dict(orient="records") if not page_impact_df.empty else [],
                                "top_countries": country_impact_df.head(6)[["country_name", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, _pm_traf_c]].to_dict(orient="records") if not country_impact_df.empty else [],
                                "page_types": ptype_impact_df[["page_type", "pre_pos", _cu_pos_cur_c, _cu_pos_sh_c, _pm_traf_c]].to_dict(orient="records") if not ptype_impact_df.empty else [],
                            }
                            _pm_prompt = f"""You are Principal Technical SEO & Algorithm Recovery Strategist for Connext Global Solutions (US-focused offshore/nearshore BPO & staffing).
Write a clear, easy-to-read Executive Post-Mortem & Recovery Plan for the **{sel_upd['name']}** using ONLY the verified non-branded organic GSC numbers below (never invent metrics):
{json.dumps(_pm_payload, default=str)}

Include:
1. **Plain-English Verdict:** Summarize clearly whether this update helped, hurt, or stayed neutral—citing exact Before vs. {_cu_phase_lbl} clicks/day, impressions %, Google rank (#Before → #After), and Page 1 keyword changes.
2. **What Won & Why:** Top winning industries and page types to scale.
3. **What Dropped & Root Cause:** Biggest declining industries, page types, countries, and exact URLs with their rank drops.
4. **Top 5 Actions for the Next 30 Days (Webflow + Content + AEO):** Concrete, easy-to-execute steps assigned by role."""
                            _pm_txt, _pm_mod = query_gemini_deep_ai(_pm_prompt, gemini_secret_key, mode=st.session_state.get("sb_ai_analyst_mode", "balanced"))
                            st.session_state[_cu_ai_k] = (_pm_txt, _pm_mod)
                    if _cu_ai_k in st.session_state:
                        _pm_txt, _pm_mod = st.session_state[_cu_ai_k]
                        if _pm_txt:
                            st.success(f"Core Update Post-Mortem generated via `{_pm_mod}` (cached 24h)")
                            st.markdown(_pm_txt)
                            st.download_button("Download Core Update Post-Mortem (.md)", _pm_txt.encode("utf-8"), file_name=f"connext_core_update_postmortem_{sel_upd['id']}.md", mime="text/markdown", key=f"dl_{_cu_ai_k}", icon=":material/download:")
                        else:
                            st.error(_pm_mod)


# ==============================================================================
# TAB 8: COMPLETE USER GUIDE, SYSTEM HEALTH, GLOSSARY & TEAM PLAYBOOKS
# ==============================================================================
elif active_module == "guide":
    render_workspace_header(
        "WORKSPACE / DOCUMENTATION",
        "User Guide, Metrics Glossary & Weekly Playbooks",
        "Live connector status, plain-English SEO/AEO metric definitions, and role-based weekly operating workflows.",
        "Complete onboarding documentation and system health overview for SEO, Content, Paid Media, and Leadership.",
        "Live connector telemetry, searchable plain-English glossary, and 10–15 minute weekly operating playbooks.",
        "Share with new team members, verify connected APIs, or reference exact metric formulas during weekly standups.",
    )

    _opt_conn_cnt = int(bool(has_serpapi_secret)) + int(bool(has_bing_secret))
    render_kpi_strip([
        {"label": "Google Search Console", "icon": "check", "value": f"{len(raw_df):,}", "pill": "LIVE 1H", "tone": "ok", "sub": f"B2B rows active ({_gsc_win_lbl})"},
        {"label": "Sitemap & Crawl Index", "icon": "sitemap", "value": f"{len(live_df):,}", "pill": "INDEXED", "tone": "blue", "sub": f"{int(live_df['is_money_page'].sum())} commercial • {int(live_df['is_content_page'].sum())} editorial"},
        {"label": "Gemini AI Analyst", "icon": "sparkles", "value": "Connected" if gemini_secret_key else "Standby", "pill": "24H CACHE" if gemini_secret_key else "OPTIONAL", "tone": "ai" if gemini_secret_key else "warn", "sub": f"Source: {gemini_secret_source}" if gemini_secret_key else "Add GEMINI_API_KEY in Secrets"},
        {"label": "External Connectors", "icon": "zap", "value": f"{_opt_conn_cnt} / 2", "pill": "SERPAPI + BING", "tone": "ok" if _opt_conn_cnt == 2 else "blue", "sub": f"SerpApi: {'Ready' if has_serpapi_secret else 'Off'} • Bing WMT: {'Ready' if has_bing_secret else 'Off'}"},
    ])

    g_tab1, g_tab2, g_tab3 = st.tabs([
        ":material/rocket_launch: Quick Start & Data Guarantees",
        ":material/menu_book: Searchable Metrics Glossary",
        ":material/assignment_turned_in: Role-Based Weekly Playbooks",
    ])

    with g_tab1:
        with st.container(border=True):
            st.markdown("#### :material/explore: What Do You Want to Do Today? (1-Click Goal Launcher)")
            st.caption("New to SEO or Paid Search? Click the goal that matches what you need right now to jump straight to the right tool.")
            render_goal_launcher("guide_gl")
        _ico_zap = svg_icon("zap", size=16, color="#005AAC", stroke=2.0)
        _ico_rad = svg_icon("radar", size=16, color="#005AAC", stroke=2.0)
        st.markdown(
            f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(360px,1fr));gap:14px;align-items:stretch;margin-bottom:14px;">
<div class="cnxt-info-card" style="height:100%;margin-bottom:0;">
<h3 style="display:flex;align-items:center;gap:8px;">{_ico_zap}<span>1. What to Expect (Speed &amp; 100% Real Data)</span></h3>
<ul>
<li><strong>Initial Login Load (30–60 seconds):</strong> Pulls 30–180 days (default 45d) of live Google Search Console rows, filters out job-seeker and off-topic noise, clusters Connext B2B topics, and indexes <code>connextglobal.com/sitemap.xml</code>.</li>
<li><strong>Instant In-Memory Filtering:</strong> Every sidebar toggle under <em>B2B Scope &amp; Noise Filters</em> (Strict B2B Relevance, Local PH Noise, Glossary Toggle, Extra Excluded Words) updates instantaneously without re-calling GSC.</li>
<li><strong>Zero Invented Numbers:</strong> Every impression, click, CTR, and Google rank comes directly from Google Search Console. Keyword Planner search volumes and bid ranges appear only when you upload a real Keyword Planner CSV.</li>
<li><strong>On-Demand AI &amp; Competitive Scans:</strong> Deep Gemini AI synthesis, Live Google Search Grounding, US Ads Transparency scans, 12-Rival XML Sitemap audits, On-Page HTML audits, Google Trends, Bing WMT, and Reddit run only when clicked (cached 24h–7d).</li>
</ul>
</div>
<div class="cnxt-info-card" style="height:100%;margin-bottom:0;">
<h3 style="display:flex;align-items:center;gap:8px;">{_ico_rad}<span>2. Step-by-Step: How to Use the Suite in 5 Minutes</span></h3>
<ul>
<li><strong>Step 1 — Pick Your Period &amp; Mode:</strong> Use the <strong>Global Date Picker</strong> at the top to lock every trend, chart, and report to any specific period (up to 180 days), and keep <strong>Plain-English Guide Mode</strong> enabled in the sidebar for zero-jargon explanations on every screen.</li>
<li><strong>Step 2 — Spot Momentum (Overview &amp; Demand):</strong> Check the SERP Position Distribution bar, review auto-generated <em>AI Insights &amp; Findings</em>, and inspect daily trend curves.</li>
<li><strong>Step 3 — Protect Rankings (Pages, Decay &amp; Audit):</strong> Filter Decay Alerts to Live Webflow pages vs. Archived 301 redirects, run the <em>Live On-Page Audit</em>, and ship Gemini rewrites.</li>
<li><strong>Step 4 — Mine Fresh Prompts (AI Overview &amp; New Qs):</strong> Keep <em>Brand-New Only</em> and <em>Hide Synthetic Bot Prompts</em> active to isolate human weekly prompts, run Live Google Search Grounding, and close Query Fan-Out gaps.</li>
<li><strong>Step 5 — Execute Growth (Content Gaps &amp; Paid Search):</strong> Assign sitemap-verified gaps, refreshes, and internal links in <em>Content Gaps &amp; Links</em>; export BOFU Exact/Phrase lists and negatives in <em>Paid Search &amp; PPC</em>.</li>
<li><strong>Step 6 — Export Reports &amp; Benchmark Rivals:</strong> Open <em>Strategy &amp; Report Studio</em> for date-filtered executive reports, content calendars, and bulk campaign keywords; use <em>Competitor US Ads</em> and <em>Rival Sitemaps &amp; Blogs</em> (with the 80+ topic Google Trends Combiner) to track all 12 BPO rivals.</li>
</ul>
</div>
</div>""",
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            st.markdown("#### :material/tune: Cache Windows & Data Governance Reference")
            gov_df = pd.DataFrame([
                {"Data Source": "Google Search Console (API)", "Cost": "$0", "Cache TTL": "1 Hour", "Notes": "Excludes incomplete latest day automatically; force refresh available in Sidebar."},
                {"Data Source": "Connext Live sitemap.xml & On-Page Audit", "Cost": "$0", "Cache TTL": "Fresh on Every Login", "Notes": "Automatically pulls the latest published sitemap.xml with no-cache headers every time you sign in (plus a 2-second manual refresh button)."},
                {"Data Source": "Google Core Updates Lab (2025–2026 GSC + Status Feed)", "Cost": "$0", "Cache TTL": "6 Hours", "Notes": "4-dimension 16-month GSC sync (Queries, Pages, Countries, Devices) overlaid with official Google Search Status Dashboard Core & Spam Updates."},
                {"Data Source": "Gemini AI Synthesis, Grounding & Copy Studios", "Cost": "AI Studio Key", "Cache TTL": "24 Hours", "Notes": "Strictly button-triggered (unless Auto-Run is toggled on in AI Analyst Settings)."},
                {"Data Source": "12-Rival XML Sitemaps, Blogs, Bing WMT & Reddit", "Cost": "$0", "Cache TTL": "24 Hours", "Notes": "Audits robots.txt AI crawler rules, uncapped blog velocity, H2s, word count & schemas."},
                {"Data Source": "SerpApi (US Ads Transparency, Live AIO, Trends Fallback)", "Cost": "SerpApi Credits", "Cache TTL": "7 Days", "Notes": "Never runs on page load; displays exact credit count & queued keywords before scanning."},
            ])
            st.dataframe(gov_df, width="stretch", hide_index=True, key="tbl_data_gov")

    with g_tab2:
        with st.container(border=True):
            _gl_h1, _gl_h2 = st.columns([2.2, 1.1])
            _gl_h1.markdown("#### :material/menu_book: Plain-English Metrics Glossary (No SEO Jargon)")
            _gl_q = _gl_h2.text_input("Search Glossary:", placeholder="e.g., BOFU, decay, fan-out, CTR", key="in_glossary_search", label_visibility="collapsed")
            glossary_df = pd.DataFrame([
                {"Metric / Term": "Impressions (7d / 30d)", "Workspace": "All Organic & Paid", "Plain-English Meaning": "Real Google Search Console count of how many times a connextglobal.com URL appeared on a searcher's screen."},
                {"Metric / Term": "Clicks & CTR (%)", "Workspace": "Overview, Site Audit, PPC", "Plain-English Meaning": "Actual organic clicks from Google Search divided by impressions for that exact window (7d CTR in Overview/Audit, 30d CTR in Paid Search)."},
                {"Metric / Term": "Google Rank & Striking Distance", "Workspace": "Overview & Site Audit", "Plain-English Meaning": "Unpaid organic position. Top 3 (#1–3) earns peak CTR; #4–#15 ('Striking Distance') are fastest SEO wins; Page 2+ (#11+) needs Paid Search or a content refresh."},
                {"Metric / Term": "Peak Surge / 3d / 7d / 30d Growth", "Workspace": "Overview & Demand", "Plain-English Meaning": "How fast daily impressions accelerated vs. the prior baseline. Under 'All Surging', the tag shows which horizon drove the spike—e.g. +190% (3d)."},
                {"Metric / Term": "Priority Score (0–100)", "Workspace": "Overview & Demand", "Plain-English Meaning": "Combines buyer funnel intent (BOFU/MOFU/TOFU), real search volume, surge speed, and organic rank gap so highest-ROI opportunities rise to the top."},
                {"Metric / Term": "Funnel Stage (BOFU / MOFU / TOFU)", "Workspace": "All Workspaces", "Plain-English Meaning": "BOFU = Ready to buy ('pricing', 'hire', 'outsourcing company'); MOFU = Comparing options ('best', 'vs', 'dedicated team'); TOFU = Early awareness/definitions ('what is', 'meaning', 'trends')."},
                {"Metric / Term": "Content Decay & Rank Arrows (▼ / ▲)", "Workspace": "Pages, Decay & Audit", "Plain-English Meaning": "Topics losing >=22% real impressions or slipping >=2.5 rank spots. ▼ shows positions dropped; ▲ shows positions improved. Archived URLs flag 301 redirect checks instead of Webflow edits."},
                {"Metric / Term": "Blog / Guide (Root URL)", "Workspace": "Pages & Content Gaps", "Plain-English Meaning": "Migrated editorial articles published directly at connextglobal.com/<slug> without '/blog/'—automatically separated so they are never treated as commercial Service Pages."},
                {"Metric / Term": "Internal Linking (Blogs → Service Pages)", "Workspace": "Content Gaps & Links", "Plain-English Meaning": "Contextual links placed inside live blog posts pointing to verified commercial Service/Industry pages not yet in Top 3 to pass ranking equity and drive consultations."},
                {"Metric / Term": "New Weekly AI Queries & AIO Score", "Workspace": "AI Overview & New Qs", "Plain-English Meaning": "Brand-new non-branded B2B queries with 0 prior impressions in earlier GSC history, scored 0–100 on Google AI Overview likelihood (word length, question/comparison syntax, low-CTR risk)."},
                {"Metric / Term": "Synthetic Bot / Persona Prompts", "Workspace": "AI Overview & New Qs", "Plain-English Meaning": "Automated 25+ word GEO rank-tracker prompts (e.g., 'about me:mid-market...') leaking into GSC—hidden by default so only real human buyer queries surface."},
                {"Metric / Term": "Query Fan-Out Gaps", "Workspace": "AI Overview & New Qs", "Plain-English Meaning": "Follow-up sub-question angles (Cost/ROI, Comparison, Process/Compliance, Direct Question) Google AI Mode expands into so writers cover every angle on one authoritative page."},
                {"Metric / Term": "Dual-Layer AI Insights & Findings", "Workspace": "All 9 Data Modules", "Plain-English Meaning": "Layer 1 auto-detects live data anomalies instantaneously ($0); Layer 2 ('Deepen with Gemini AI') synthesizes executive strategy cached 24h per filter state."},
                {"Metric / Term": "Bing-Unique Queries", "Workspace": "Rival Sitemaps → Bing", "Plain-English Meaning": "Real non-branded B2B queries generating visibility on Bing (which powers Microsoft Copilot & ChatGPT Search) that did not appear in your recent Google GSC window."},
                {"Metric / Term": "Global Date Period", "Workspace": "Top of Every Screen", "Plain-English Meaning": "Locks all surging trends, decay alerts, Page 1 link hubs, AI queries, Google Trends timeframes, and Strategy Studio reports to one exact date range."},
                {"Metric / Term": "Page 1 Link Hubs (#1–#10)", "Workspace": "Content Gaps & Strategy Studio", "Plain-English Meaning": "Your live Connext pages already ranking on Google Page 1. Linking new blogs TO commercial hubs and FROM editorial hubs helps new pages rank faster."},
                {"Metric / Term": "Google Core Update (Rollout vs. After)", "Workspace": "Google Core Updates", "Plain-English Meaning": "Broad changes to Google's main ranking systems. Comparing Pre-Update daily averages against During Rollout and Post-Update Aftermath shows whether traffic shifts stuck or recovered."},
                {"Metric / Term": "Page 1 Keywords & Rank Move", "Workspace": "Google Core Updates", "Plain-English Meaning": "Tracks how many non-branded B2B keywords ranked in Google Positions #1–#10 before vs. after an update. Rank Move (+) means climbed higher on Google; (-) means slipped lower."},
            ])
            _gview = glossary_df.copy()
            if _gl_q.strip():
                _gi, _ge = _parse_search_terms(_gl_q)
                _gview = _gview[_gview.apply(lambda r: _matches_search_terms(f"{r['Metric / Term']} {r['Workspace']} {r['Plain-English Meaning']}", _gi, _ge), axis=1)]
            st.caption(f"Showing **{len(_gview)}** of **{len(glossary_df)}** terms.")
            st.dataframe(
                _gview,
                width="stretch",
                hide_index=True,
                key="tbl_glossary",
                column_config={
                    "Metric / Term": st.column_config.TextColumn("Metric / Term", width="medium"),
                    "Workspace": st.column_config.TextColumn("Workspace", width="small"),
                    "Plain-English Meaning": st.column_config.TextColumn("Plain-English Meaning", width="large"),
                },
            )

    with g_tab3:
        _ico_seo = svg_icon("layers", size=16, color="#005AAC", stroke=2.0)
        _ico_ppc = svg_icon("target", size=16, color="#D97706", stroke=2.0)
        _ico_ldr = svg_icon("trending", size=16, color="#059669", stroke=2.0)
        st.markdown(
            f"""<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:14px;align-items:stretch;">
<div class="cnxt-info-card" style="height:100%;margin-bottom:0;">
<h3 style="display:flex;align-items:center;gap:8px;">{_ico_seo}<span>Content &amp; SEO / AEO Team</span></h3>
<ul>
<li><strong>Monday (10 min):</strong> Open <strong>Pages, Decay &amp; Audit</strong> → filter Decay Alerts to <em>Live Webflow Pages Only</em> (and verify 301s on Archived URLs), then run the <em>Live On-Page Audit</em> + Gemini Rewrite on slipping Page-1 URLs.</li>
<li><strong>Tuesday (15 min):</strong> Open <strong>Content Gaps &amp; Links</strong> → assign <em>True Content Gaps</em>, prioritize <em>P1 Quick Win</em> blog refreshes, add <em>Internal Links</em> to target Service Pages in Webflow, and paste <em>FAQPage JSON-LD</em>.</li>
<li><strong>Wednesday (10 min):</strong> Open <strong>AI Overview &amp; New Qs</strong> → inspect brand-new weekly buyer questions, run <em>Live Google Search Grounding</em> to check citations, and close <em>Query Fan-Out Gaps</em>.</li>
<li><strong>Thursday (10 min):</strong> Open <strong>Rival Sitemaps &amp; Blogs</strong> → scan all 12 competitors' XML sitemaps, filter to <em>Content Gaps Only</em>, and generate Gemini Counter-Article AEO Briefs.</li>
</ul>
</div>
<div class="cnxt-info-card" style="height:100%;margin-bottom:0;">
<h3 style="display:flex;align-items:center;gap:8px;">{_ico_ppc}<span>Paid Media (Google, Bing &amp; LinkedIn Ads)</span></h3>
<ul>
<li><strong>Build High-ROI Ad Groups:</strong> Open <strong>Paid Search &amp; PPC</strong> with <em>BOFU Ready-to-Buy</em> checked. Target <em>P0 / P1</em> topics where Connext ranks below #5 organically and copy validated Exact/Phrase + Gemini RSA packages.</li>
<li><strong>Verify Real CPC Bids ($0):</strong> In <em>Keywords &amp; Negatives</em>, click <em>Export Clean List for Google Keyword Planner (.txt)</em>, pull real forecasts in Google Ads, and upload the CSV back into Paid Search &amp; PPC.</li>
<li><strong>Eliminate Wasted Spend:</strong> Upload full Google Ads Search Terms &amp; Shared Negative Lists in <em>Paid Search → Tab 4</em> to isolate net-new exclusions and export the automated Google Ads Script (.js), and check the <em>Day-of-Week Search Rhythm</em> chart for bid adjustments.</li>
<li><strong>Audit Rival US Creatives:</strong> Open <strong>Competitor US Ads</strong> for $0 Google, LinkedIn, and Meta Ad Libraries across all 12 rivals—plus optional 7-day cached US auction checks and Gemini Counter-Headlines.</li>
</ul>
</div>
<div class="cnxt-info-card" style="height:100%;margin-bottom:0;">
<h3 style="display:flex;align-items:center;gap:8px;">{_ico_ldr}<span>Leadership &amp; Marketing Managers</span></h3>
<ul>
<li><strong>Weekly Pulse Check:</strong> Open <strong>Overview &amp; Demand</strong> to review Surging B2B Topics, New Weekly AI Queries, Content Decay count, 7d Organic Impressions/Clicks, and SERP Position Distribution.</li>
<li><strong>Acquisition Mix Health:</strong> Review the <em>Organic Search Visibility (Branded vs. Non-Branded)</em> curve and <em>Demand by Buyer Funnel Stage</em> donut to verify non-branded BOFU demand growth.</li>
<li><strong>AI Executive Synthesis:</strong> Scan the auto-generated <em>AI Insights &amp; Findings</em> cards on any module—or click <em>Deepen with Gemini AI</em> for a 1-click executive memo grounded strictly in your live filter view.</li>
<li><strong>Share in 10 Seconds:</strong> Expand <em>1-Click Teams Executive Summary &amp; Gemini Leadership Brief</em> to paste into Microsoft Teams, or click <em>Export Full Workbook (.xlsx)</em> for leadership decks.</li>
</ul>
</div>
</div>""",
            unsafe_allow_html=True,
        )
