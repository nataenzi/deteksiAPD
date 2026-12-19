"""
SafeVision — Deteksi APD & Keselamatan Konstruksi (Tema Gradasi Burgundy #800020)
Satu file mandiri tanpa memerlukan file .streamlit/config.toml.

Jalankan:
    streamlit run app.py
"""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import ultralytics
from PIL import Image, ImageOps
from ultralytics import YOLO

st.set_page_config(
    page_title="SafeVision — Deteksi APD Konstruksi",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Konfigurasi
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "best_model.pt"
INFO_PATH = BASE_DIR / "model_info.json"
MAX_UPLOAD_MB = 20
MAX_VIDEO_MB = 200
DETECTION_COLUMNS = ["no", "kelas", "label", "confidence", "x1", "y1", "x2", "y2"]
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm", "m4v"]
TOP_RISK_FRAMES = 6

DISPLAY_META = {
    "Hardhat": {"label": "Helm Keselamatan", "emoji": "🪖"},
    "Mask": {"label": "Masker", "emoji": "😷"},
    "NO-Hardhat": {"label": "Tanpa Helm", "emoji": "⚠️"},
    "NO-Mask": {"label": "Tanpa Masker", "emoji": "⚠️"},
    "NO-Safety Vest": {"label": "Tanpa Rompi Keselamatan", "emoji": "⚠️"},
    "Person": {"label": "Orang", "emoji": "👷"},
    "Safety Cone": {"label": "Kerucut Keselamatan", "emoji": "🚧"},
    "Safety Vest": {"label": "Rompi Keselamatan", "emoji": "🦺"},
    "machinery": {"label": "Mesin/Alat Berat", "emoji": "🚜"},
    "vehicle": {"label": "Kendaraan", "emoji": "🚚"},
}
RISK_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}
PPE_PAIRS = [
    ("Helm", "🪖", "Hardhat", "NO-Hardhat"),
    ("Masker", "😷", "Mask", "NO-Mask"),
    ("Rompi", "🦺", "Safety Vest", "NO-Safety Vest"),
]

try:
    from packaging.version import Version

    _NEW_ST = Version(st.__version__.split("+")[0]) >= Version("1.50.0")
except Exception:  # pragma: no cover
    _NEW_ST = False
STRETCH = {"width": "stretch"} if _NEW_ST else {"use_container_width": True}

# --------------------------------------------------------------------------- #
# Tema Gradasi Burgundy (#800020) — Mandiri Tanpa config.toml
# --------------------------------------------------------------------------- #
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

html, body, .stApp, [class*="css"] {
  font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
}
.stApp {
  background:
    radial-gradient(900px 440px at 8% -6%, var(--glow1), transparent 60%),
    radial-gradient(760px 420px at 95% 10%, var(--glow2), transparent 60%),
    var(--bg) !important;
  color: var(--text) !important;
}
.stApp p, .stApp li, .stApp label, .stApp span {
  color: var(--text);
}
.stApp code {
  background: var(--accent-soft) !important;
  color: var(--accent-text) !important;
  padding: .1rem .38rem !important;
  border-radius: 6px !important;
  font-weight: 600;
}
h1, h2, h3, h4 {
  font-family: 'Outfit', 'Plus Jakarta Sans', sans-serif !important;
  letter-spacing: -0.02em;
  color: var(--text) !important;
}
.block-container, [data-testid="stMainBlockContainer"] {
  max-width: 1220px;
  padding-top: 2.2rem !important;
  padding-bottom: 3.2rem;
}
footer {visibility: hidden;}
[data-testid="stHeader"] {
  background: color-mix(in srgb, var(--bg) 88%, transparent) !important;
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
  border-bottom: 1px solid var(--line);
}
[data-testid="stHeaderActionElements"], .banner h1 a {display: none !important;}
[data-testid="stCaptionContainer"] p, .stCaption {color: var(--muted) !important;}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {
  background: var(--side) !important;
  border-right: 1px solid var(--line);
}
[data-testid="stSidebarUserContent"] {padding: .4rem .95rem 1.8rem !important;}
.sb-brand {
  display: flex; align-items: center; gap: .75rem;
  padding: .85rem .95rem; margin-bottom: .9rem;
  border-radius: 18px;
  background: linear-gradient(135deg, #540015 0%, #800020 65%, #a81d3f 100%);
  box-shadow: 0 10px 24px var(--accent-shadow);
}
.sb-icon {
  width: 40px; height: 40px; border-radius: 12px;
  display: grid; place-items: center; font-size: 1.25rem;
  background: rgba(255, 255, 255, 0.16);
  border: 1px solid rgba(255, 255, 255, 0.25);
  color: #ffffff;
}
.sb-name {
  font-family: 'Outfit', sans-serif; font-weight: 700; font-size: 1.16rem;
  line-height: 1.15; color: #ffffff !important;
}
.sb-tag {font-size: .72rem; color: rgba(255, 232, 237, 0.85) !important;}
.sb-sec {
  font-size: .68rem; font-weight: 700; letter-spacing: .12em;
  text-transform: uppercase; color: var(--accent-text) !important;
  margin: .95rem 0 .4rem;
}
[class*="st-key-sb_box"] {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 16px; padding: .75rem .8rem .8rem; margin-bottom: .75rem;
  box-shadow: 0 4px 14px var(--shadow2);
}
[class*="st-key-sb_box"] [data-testid="stSlider"] {padding-bottom: 0;}
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"],
[data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {display: none !important;}

/* Rapikan tombol preset & tema di sidebar */
[class*="st-key-sb_box_classes"] [data-testid="stHorizontalBlock"] {gap: .35rem !important;}
[class*="st-key-sb_box_classes"] .stButton > button {
  padding: .3rem .25rem !important; min-height: 2rem !important; border-radius: 10px !important;
}
[class*="st-key-sb_box_classes"] .stButton > button p {
  font-size: .76rem !important; white-space: nowrap !important;
}
[class*="st-key-sb_box_theme"] [data-testid="stButtonGroup"] {
  display: flex !important; flex-wrap: nowrap !important; gap: .25rem !important;
}
[class*="st-key-sb_box_theme"] [data-testid="stButtonGroup"] button {
  padding: .3rem .48rem !important; min-height: 2rem !important;
}
[class*="st-key-sb_box_theme"] [data-testid="stButtonGroup"] button p {
  font-size: .75rem !important; white-space: nowrap !important;
}

/* ---------- Hero Banner Gradasi Burgundy (#800020) ---------- */
.banner {
  position: relative; overflow: hidden; border-radius: 24px; margin-bottom: 1.1rem;
  background: linear-gradient(125deg, #470011 0%, #800020 52%, #ad2245 100%);
  border: 1px solid rgba(255, 255, 255, 0.14);
  box-shadow: 0 18px 46px var(--shadow);
  padding: 1.8rem 2.1rem 1.6rem;
}
.banner::after {
  content: ""; position: absolute; right: -70px; top: -80px;
  width: 300px; height: 300px; border-radius: 50%;
  background: radial-gradient(circle, rgba(255, 182, 198, 0.24), transparent 68%);
  pointer-events: none;
}
.banner-top {
  display: flex; align-items: center; justify-content: space-between;
  gap: 1rem; flex-wrap: wrap; margin-bottom: .8rem; position: relative; z-index: 1;
}
.ribbon {
  display: inline-flex; align-items: center; gap: .45rem;
  padding: .28rem .85rem; border-radius: 999px;
  font-size: .73rem; font-weight: 700; letter-spacing: .09em;
  background: rgba(255, 255, 255, 0.14); color: #ffe8ed !important;
  border: 1px solid rgba(255, 255, 255, 0.24);
}
.ribbon-dot {
  width: 8px; height: 8px; border-radius: 50%;
  background: #ff9eb5; display: inline-block;
}
.banner-pills {display: flex; gap: .4rem; flex-wrap: wrap;}
.bpill {
  padding: .22rem .72rem; border-radius: 999px; font-size: .73rem; font-weight: 600;
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.20);
  color: #fff2f5 !important;
}
.banner h1 {
  margin: .1rem 0 .45rem; font-size: 2.35rem; line-height: 1.1;
  color: #ffffff !important; position: relative; z-index: 1;
}
.banner h1 span {color: #ffc2d0 !important;}
.banner p {
  margin: 0; max-width: 680px; color: rgba(255, 236, 240, 0.90) !important;
  font-size: .97rem; line-height: 1.6; position: relative; z-index: 1;
}
.banner-metrics {
  display: flex; gap: .75rem; flex-wrap: wrap;
  margin-top: 1.25rem; padding-top: 1.05rem;
  border-top: 1px dashed rgba(255, 255, 255, 0.24);
  position: relative; z-index: 1;
}
.bm {
  display: flex; align-items: baseline; gap: .55rem;
  padding: .5rem .95rem; border-radius: 14px;
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.20);
  backdrop-filter: blur(6px);
}
.bm .v {font-family: 'Outfit', sans-serif; font-size: 1.25rem; font-weight: 700; color: #ffffff !important;}
.bm .l {font-size: .74rem; color: rgba(255, 230, 236, 0.88) !important; font-weight: 600;}

/* ---------- Tabs Kapsul Gradasi Burgundy ---------- */
[data-baseweb="tab-list"], div[role="tablist"] {
  gap: 6px !important; background: var(--panel) !important;
  padding: 6px !important; border-radius: 999px !important;
  border: 1px solid var(--line) !important; width: fit-content !important;
  max-width: 100%; overflow-x: auto; scrollbar-width: none;
  box-shadow: 0 6px 20px var(--shadow2);
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"],
.react-aria-SelectionIndicator, [role="tab"] [class*="SelectionIndicator"] {
  display: none !important; height: 0 !important;
}
[data-baseweb="tab-list"] > div:not([role]) {display: none !important;}
button[role="tab"], [role="tab"] {
  height: auto !important; padding: .5rem 1.25rem !important;
  border-radius: 999px !important; background: transparent !important;
  color: var(--muted) !important; transition: all .18s ease;
}
button[role="tab"]::before, button[role="tab"]::after {display: none !important; content: none !important;}
button[role="tab"] *, [role="tab"] * {color: inherit !important; font-weight: 600 !important; font-size: .9rem !important;}
button[role="tab"]:hover, [role="tab"]:hover {
  background: var(--accent-soft) !important; color: var(--accent-text) !important;
}
button[role="tab"][aria-selected="true"], [role="tab"][aria-selected="true"] {
  background: linear-gradient(135deg, #800020 0%, #a81d3f 100%) !important;
  color: #ffffff !important;
  box-shadow: 0 6px 16px var(--accent-shadow) !important;
}
button[role="tab"][aria-selected="true"] *, [role="tab"][aria-selected="true"] * {
  color: #ffffff !important;
}

/* ---------- Kartu Konten ---------- */
[class*="st-key-card"] {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 22px; padding: 1.35rem 1.45rem; margin-bottom: 1.1rem;
  box-shadow: 0 10px 28px var(--shadow2);
}
.card-head {
  display: flex; align-items: center; justify-content: space-between;
  gap: .9rem; flex-wrap: wrap;
  padding-bottom: .75rem; margin-bottom: .9rem;
  border-bottom: 1px solid var(--line);
}
.card-title {font-family: 'Outfit', sans-serif; font-size: 1.15rem; font-weight: 600; color: var(--text) !important;}
.card-title small {
  display: inline-block; padding: .12rem .5rem; margin-right: .45rem;
  border-radius: 8px; background: var(--accent-soft); color: var(--accent-text) !important;
  font-weight: 700; font-size: .78rem;
}
.badge {display: inline-block; padding: .28rem .85rem; border-radius: 999px; font-size: .77rem; font-weight: 700;}
.badge.ok {background: var(--ok-bg); color: var(--ok-text) !important; border: 1px solid var(--ok-line);}
.badge.bad {background: var(--risk-bg); color: var(--risk-text) !important; border: 1px solid var(--risk-line);}
.sec {
  font-size: .71rem; font-weight: 700; letter-spacing: .11em;
  text-transform: uppercase; color: var(--accent-text) !important; margin: .9rem 0 .45rem;
}

/* ---------- KPI ---------- */
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .85rem; margin: .5rem 0 1.15rem;}
@media (max-width: 900px) {.kpis {grid-template-columns: repeat(2, 1fr);}}
.kpi {
  padding: 1.05rem 1.15rem; border-radius: 20px;
  background: var(--panel); border: 1px solid var(--line);
  border-top: 4px solid #800020;
  box-shadow: 0 8px 22px var(--shadow2);
}
.kpi.danger {border-top-color: var(--red);}
.kpi.good {border-top-color: var(--green);}
.kpi.info {border-top-color: #a81d3f;}
.kpi .l {font-size: .71rem; color: var(--muted) !important; text-transform: uppercase; letter-spacing: .08em; font-weight: 700;}
.kpi .v {font-family: 'Outfit', sans-serif; font-size: 1.9rem; font-weight: 700; margin: .15rem 0; color: var(--text) !important;}
.kpi .s {font-size: .77rem; color: var(--muted) !important;}

/* ---------- Chip ---------- */
.chips {display: flex; flex-wrap: wrap; gap: .42rem;}
.chip {
  display: inline-flex; align-items: center; gap: .4rem;
  padding: .32rem .78rem; border-radius: 999px; font-size: .82rem;
  background: var(--panel2); border: 1px solid var(--line); color: var(--text) !important;
}
.chip b {
  background: var(--panel); color: var(--accent-text) !important;
  padding: .02rem .48rem; border-radius: 999px; font-size: .78rem;
}
.chip.risk {background: var(--risk-bg); border-color: var(--risk-line); color: var(--risk-text) !important;}
.chip.risk b {background: var(--panel); color: var(--risk-text) !important;}

/* ---------- Bar Kepatuhan ---------- */
.bar-row {
  padding: .65rem .8rem; border-radius: 14px;
  background: var(--panel2); border: 1px solid var(--line);
  margin-bottom: .6rem;
}
.bar-top {display: flex; justify-content: space-between; font-size: .86rem; font-weight: 600; margin-bottom: .35rem;}
.track {height: 10px; background: var(--track); border-radius: 999px; overflow: hidden;}
.fill {height: 100%; border-radius: 999px;}
.fill.g {background: linear-gradient(90deg, #1b8a64, #38b88c);}
.fill.y {background: linear-gradient(90deg, #c97b28, #ebb05b);}
.fill.r {background: linear-gradient(90deg, #800020, #c92a4f);}
.bar-sub {font-size: .73rem; color: var(--muted) !important; margin-top: .28rem;}

/* ---------- Tabel Detail HTML ---------- */
.tbl-wrap {
  max-height: 280px; overflow: auto;
  border: 1px solid var(--line); border-radius: 14px;
  background: var(--panel);
}
table.sv-table {width: 100%; border-collapse: collapse; font-size: .8rem;}
table.sv-table thead th {
  position: sticky; top: 0; z-index: 1;
  background: linear-gradient(135deg, #68001a, #8c0d2e);
  color: #ffffff !important; font-weight: 600;
  text-align: left; padding: .5rem .65rem; white-space: nowrap;
}
table.sv-table td {
  padding: .45rem .65rem; border-bottom: 1px solid var(--line);
  color: var(--text) !important; white-space: nowrap;
}
table.sv-table tbody tr:nth-child(even) td {background: var(--panel2);}
table.sv-table tbody tr:last-child td {border-bottom: none;}
table.sv-table td.num {text-align: right; font-variant-numeric: tabular-nums;}
table.sv-table tr.is-risk td:first-child {color: var(--risk-text) !important; font-weight: 700;}

/* ---------- Grafik SVG Mandiri ---------- */
.svg-chart-wrap {
  background: var(--panel2); border: 1px solid var(--line);
  border-radius: 16px; padding: .9rem 1rem .7rem;
}
.svg-legend {
  display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: .5rem;
  font-size: .78rem; font-weight: 600; color: var(--text) !important;
}
.svg-leg-item {display: inline-flex; align-items: center; gap: .38rem;}
.svg-dot {width: 10px; height: 10px; border-radius: 999px; display: inline-block;}

/* ---------- Blok JSON Mandiri ---------- */
.json-box {
  margin: 0; padding: .9rem 1rem; border-radius: 14px;
  background: var(--panel2); border: 1px solid var(--line);
  color: var(--text) !important; font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: .78rem; line-height: 1.5; max-height: 360px; overflow: auto;
  white-space: pre;
}

/* ---------- Kelas (Horizontal List Cards) ---------- */
.cgrid {display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: .8rem;}
.cc {
  display: flex; align-items: center; gap: .85rem;
  padding: .9rem 1rem; border-radius: 18px;
  background: var(--panel); border: 1px solid var(--line);
  box-shadow: 0 6px 18px var(--shadow2);
}
.cc.risk {border-color: var(--risk-line); background: linear-gradient(135deg, var(--risk-bg), var(--panel));}
.cc-ic {
  width: 46px; height: 46px; flex-shrink: 0; border-radius: 14px;
  display: grid; place-items: center; font-size: 1.45rem;
  background: var(--panel2); border: 1px solid var(--line);
}
.cc.risk .cc-ic {background: var(--panel); border-color: var(--risk-line);}
.cc .n {font-weight: 700; font-size: .92rem; line-height: 1.25; color: var(--text) !important;}
.cc .d {font-size: .75rem; color: var(--muted) !important; font-family: ui-monospace, monospace;}
.cc .t {
  display: inline-block; margin-top: .32rem; font-size: .65rem; font-weight: 700;
  padding: .1rem .55rem; border-radius: 999px;
  background: var(--accent-soft); color: var(--accent-text) !important;
}
.cc.risk .t {background: var(--risk-bg); color: var(--risk-text) !important; border: 1px solid var(--risk-line);}

/* ---------- Empty State ---------- */
.empty {
  padding: 1.5rem 1.7rem; border-radius: 22px;
  background: linear-gradient(135deg, var(--panel), var(--panel2));
  border: 1.5px dashed var(--line-strong); margin-top: 1rem;
}
.empty h4 {margin: 0 0 .85rem; font-size: 1.05rem;}
.steps {display: flex; flex-direction: column; gap: .6rem;}
.step {
  display: flex; align-items: center; gap: .85rem;
  padding: .75rem 1rem; border-radius: 14px;
  background: var(--panel); border: 1px solid var(--line);
  font-size: .88rem; color: var(--step) !important;
}
.step b {
  width: 30px; height: 30px; flex-shrink: 0; border-radius: 50%;
  display: grid; place-items: center;
  font-family: 'Outfit', sans-serif; font-size: .85rem;
  background: linear-gradient(135deg, #800020, #a81d3f);
  color: #ffffff !important;
}

/* ---------- Override Penuh Widget Streamlit (Tanpa config.toml) ---------- */
[data-testid="stHeader"] *, [data-testid="stToolbar"] * {color: var(--text) !important;}

/* Dropzone & chip file terunggah (Fix latar hitam & teks samar di Mode Terang) */
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
  border: 2px dashed var(--line-strong) !important;
  background: var(--panel2) !important;
  background-color: var(--panel2) !important;
  border-radius: 20px !important;
  padding: 1.35rem !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] *:not(button):not(svg):not(path),
[data-testid="stFileUploader"] ul,
[data-testid="stFileUploader"] [role="list"] {
  background: transparent !important;
  background-color: transparent !important;
  box-shadow: none !important;
}
[data-testid="stFileUploader"] [data-testid="stFileUploaderFile"],
[data-testid="stFileUploader"] [data-testid*="FileChip"],
[data-testid="stFileUploader"] li,
[data-testid="stFileUploader"] [role="listitem"] {
  background: var(--panel) !important;
  background-color: var(--panel) !important;
  border: 1px solid var(--line-strong) !important;
  border-radius: 14px !important;
  padding: .45rem .75rem !important;
}
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] p,
[data-testid="stFileUploader"] div,
[data-testid="stFileUploader"] label,
[data-testid="stFileUploaderFileName"] {
  color: var(--text) !important;
  opacity: 1 !important;
}
[data-testid="stFileUploader"] small {
  color: var(--muted) !important;
  opacity: 1 !important;
}
[data-testid="stFileUploader"] svg {
  color: var(--accent-text) !important;
}
[data-testid="stFileUploader"] button {
  background: var(--panel) !important;
  border: 1px solid var(--line-strong) !important;
  color: var(--accent-text) !important;
  border-radius: 999px !important;
}
[data-testid="stFileUploader"] button * {
  color: var(--accent-text) !important;
}

/* Perjelas ikon tanda tanya (?) tooltip pada slider & widget di Mode Terang */
[data-testid="stTooltipIcon"] svg,
[data-testid="stTooltipHoverTarget"] svg,
[data-testid="stSlider"] svg {
  color: var(--muted) !important;
  stroke: var(--muted) !important;
  opacity: 0.88 !important;
}

.stButton > button, .stDownloadButton > button {
  border-radius: 14px !important; border: 1px solid var(--line-strong) !important;
  background: var(--panel2) !important; color: var(--text) !important;
  font-weight: 600; transition: all .16s ease;
}
.stButton > button *, .stDownloadButton > button * {color: inherit !important;}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: #800020 !important;
  background: var(--accent-soft) !important;
  color: var(--accent-text) !important;
  transform: translateY(-1px);
}
.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #800020 0%, #a81d3f 100%) !important;
  color: #ffffff !important; border: none !important;
  box-shadow: 0 8px 20px var(--accent-shadow) !important;
}
.stButton > button[kind="primary"] * {color: #ffffff !important;}

/* Segmented control & pills (aktif & tidak aktif) */
[data-testid="stButtonGroup"] {gap: .35rem !important; flex-wrap: wrap;}
[data-testid="stButtonGroup"] button,
[data-testid="stBaseButton-segmented_control"],
[data-testid="stBaseButton-pills"],
button[kind="segmented_control"],
button[kind="pills"] {
  background: var(--panel2) !important;
  border: 1px solid var(--line-strong) !important;
  color: var(--text) !important;
  border-radius: 999px !important;
  transition: all .15s ease;
}
[data-testid="stButtonGroup"] button *,
[data-testid="stBaseButton-segmented_control"] *,
[data-testid="stBaseButton-pills"] * {
  color: var(--text) !important;
}
[data-testid="stButtonGroup"] button:hover {
  border-color: #800020 !important;
  background: var(--accent-soft) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stBaseButton-pillsActive"],
button[kind="segmented_controlActive"],
button[kind="pillsActive"] {
  background: linear-gradient(135deg, #800020 0%, #a81d3f 100%) !important;
  border: 1px solid transparent !important;
  color: #ffffff !important;
  font-weight: 700 !important;
  box-shadow: 0 4px 14px var(--accent-shadow) !important;
}
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[aria-pressed="true"] *,
[data-testid="stBaseButton-segmented_controlActive"] *,
[data-testid="stBaseButton-pillsActive"] *,
button[kind="segmented_controlActive"] *,
button[kind="pillsActive"] * {
  color: #ffffff !important;
}

/* Slider & Progress Bar Gradasi Burgundy */
[data-testid="stSlider"] [data-baseweb="slider"] > div > div {
  background: var(--track) !important;
}
[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
  background: linear-gradient(90deg, #540015, #800020, #b8254a) !important;
}
[data-testid="stSlider"] [role="slider"] {
  background-color: #800020 !important;
  border: 2px solid #ffffff !important;
  box-shadow: 0 0 0 2px rgba(128, 0, 32, 0.35) !important;
}
[data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSlider"] [data-testid="stSliderThumbValue"] {
  color: var(--accent-text) !important;
  font-weight: 700 !important;
}
[data-testid="stProgress"] [role="progressbar"] > div,
[data-testid="stProgress"] div[data-baseweb="progress-bar"] > div > div {
  background: linear-gradient(90deg, #540015, #800020, #b8254a) !important;
}

/* Alert, Expander, Input, Kamera */
[data-testid="stAlert"] {
  background: var(--panel2) !important;
  border: 1px solid var(--line-strong) !important;
  border-left: 4px solid #800020 !important;
  border-radius: 14px !important;
  color: var(--text) !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div {color: var(--text) !important;}
[data-testid="stExpander"] {
  border: 1px solid var(--line) !important;
  border-radius: 16px !important;
  background: var(--panel) !important;
}
[data-testid="stExpander"] details, [data-testid="stExpander"] summary {
  background: var(--panel) !important;
  color: var(--text) !important;
  border-radius: 16px !important;
}
[data-testid="stExpander"] summary:hover {color: var(--accent-text) !important;}
[data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] {
  background: var(--panel2) !important; color: var(--text) !important; border-color: var(--line-strong) !important;
}
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"], [data-baseweb="popover"] ul {
  background: var(--panel) !important; color: var(--text) !important;
}
[data-testid="stCameraInput"] > div {
  background: var(--panel2) !important; border: 1px solid var(--line-strong) !important; border-radius: 16px !important;
}
[data-testid="stImage"] img, video {border-radius: 16px;}
.foot {opacity: .72; text-align: center; font-size: .8rem; margin-top: 2.5rem; color: var(--muted) !important;}

@media (max-width: 640px) {
  .block-container, [data-testid="stMainBlockContainer"] {padding-left: .9rem !important; padding-right: .9rem !important;}
  .banner {padding: 1.25rem 1.25rem;}
  .banner h1 {font-size: 1.85rem;}
  [data-baseweb="tab-list"], div[role="tablist"] {width: 100% !important; border-radius: 18px !important;}
  button[role="tab"], [role="tab"] {padding: .45rem .8rem !important;}
  [class*="st-key-card"] {padding: 1rem .95rem;}
}
</style>
"""

PALETTES = {
    "light": """
      color-scheme: light;
      --primary-color:#800020; --background-color:#faf5f6; --secondary-background-color:#f6ecef; --text-color:#261217;
      --bg:#faf5f6; --side:#ffffff; --panel:#ffffff; --panel2:#f6ecef;
      --line:rgba(128,0,32,.14); --line-strong:rgba(128,0,32,.32);
      --text:#261217; --muted:#73535b; --step:#3f232a;
      --accent:#800020; --accent2:#a81d3f; --accent-text:#800020;
      --accent-soft:rgba(128,0,32,.09); --accent-shadow:rgba(128,0,32,.26);
      --red:#b81d3a; --green:#1f8f69;
      --glow1:rgba(128,0,32,.11); --glow2:rgba(173,34,69,.09);
      --track:rgba(128,0,32,.14);
      --ok-bg:rgba(31,143,105,.12); --ok-text:#166c4f; --ok-line:rgba(31,143,105,.38);
      --risk-bg:rgba(128,0,32,.10); --risk-text:#800020; --risk-line:rgba(128,0,32,.36);
      --shadow:rgba(84,0,21,.18); --shadow2:rgba(84,0,21,.07);
      --chart-grid:rgba(128,0,32,.15); --chart-axis:#73535b;
    """,
    "dark": """
      color-scheme: dark;
      --primary-color:#b8254a; --background-color:#130a0d; --secondary-background-color:#231318; --text-color:#faf0f2;
      --bg:#130a0d; --side:#1b0e12; --panel:#231318; --panel2:#2f1a21;
      --line:rgba(240,155,176,.16); --line-strong:rgba(240,155,176,.34);
      --text:#faf0f2; --muted:#c49fa8; --step:#ebd7dc;
      --accent:#800020; --accent2:#b8254a; --accent-text:#ff9eb5;
      --accent-soft:rgba(184,37,74,.20); --accent-shadow:rgba(0,0,0,.45);
      --red:#f25c78; --green:#4ad2a3;
      --glow1:rgba(128,0,32,.28); --glow2:rgba(184,37,74,.14);
      --track:rgba(240,155,176,.14);
      --ok-bg:rgba(74,210,163,.14); --ok-text:#8be8c7; --ok-line:rgba(74,210,163,.35);
      --risk-bg:rgba(242,92,120,.16); --risk-text:#ffb5c3; --risk-line:rgba(242,92,120,.42);
      --shadow:rgba(0,0,0,.48); --shadow2:rgba(0,0,0,.26);
      --chart-grid:rgba(240,155,176,.16); --chart-axis:#c49fa8;
    """,
}

_choice = str(st.session_state.get("tema", "☀️ Terang"))
if "Terang" in _choice:
    _mode = "light"
elif "Gelap" in _choice:
    _mode = "dark"
else:
    _mode = None
    try:
        _mode = st.context.theme.type
    except Exception:
        _mode = None

if _mode in ("light", "dark"):
    _root = f":root{{{PALETTES[_mode]}}}"
else:
    _root = (
        f":root{{{PALETTES['light']}}} "
        f"@media (prefers-color-scheme: dark){{:root{{{PALETTES['dark']}}}}}"
    )
st.markdown(f"<style>{_root}</style>", unsafe_allow_html=True)
st.markdown(CSS, unsafe_allow_html=True)


def build_logo_svg(mode) -> str:
    if mode == "dark":
        style = "text{fill:#faf0f2}"
    elif mode == "light":
        style = "text{fill:#261217}"
    else:
        style = "text{fill:#261217}@media (prefers-color-scheme:dark){text{fill:#faf0f2}}"
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="196" height="44" viewBox="0 0 196 44">'
        f"<style>{style}</style>"
        '<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#540015"/><stop offset="0.55" stop-color="#800020"/>'
        '<stop offset="1" stop-color="#b8254a"/></linearGradient></defs>'
        '<rect x="2" y="2" width="40" height="40" rx="13" fill="url(#bg)"/>'
        '<path d="M22 9l12 5v8c0 7.2-5 12.2-12 14.5C15 34.2 10 29.2 10 22v-8l12-5z" fill="#ffffff" fill-opacity="0.95"/>'
        '<path d="M17.5 22l3 3 6.5-6.5" fill="none" stroke="#800020" stroke-width="2.7" stroke-linecap="round" stroke-linejoin="round"/>'
        '<text x="52" y="30" font-family="Outfit, Plus Jakarta Sans, Arial, sans-serif" '
        'font-size="23" font-weight="700">SafeVision</text></svg>'
    )


try:
    _logo = build_logo_svg(_mode)
    st.logo(_logo, size="large", icon_image=_logo)
except Exception:
    pass


def meta(name: str) -> dict:
    return DISPLAY_META.get(name, {"label": name, "emoji": "•"})


def fmt(v, nd=3) -> str:
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


# --------------------------------------------------------------------------- #
# Model & metadata
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Memuat model deteksi...")
def load_model(path: str, mtime: float):
    return YOLO(path)


@st.cache_data
def load_info(path: str, mtime: float):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if not MODEL_PATH.exists() or not INFO_PATH.exists():
    st.error("File model belum lengkap.")
    st.markdown("Letakkan **best_model.pt** dan **model_info.json** di folder yang sama dengan `app.py`.")
    st.stop()

MODEL_MTIME = MODEL_PATH.stat().st_mtime
info = load_info(str(INFO_PATH), INFO_PATH.stat().st_mtime)
model = load_model(str(MODEL_PATH), MODEL_MTIME)
raw_names = model.names

if isinstance(raw_names, dict):
    CLASS_ID_TO_NAME = {int(k): str(v) for k, v in raw_names.items()}
else:
    CLASS_ID_TO_NAME = {i: str(v) for i, v in enumerate(raw_names)}

CLASS_IDS = sorted(CLASS_ID_TO_NAME)
CLASS_NAMES = [CLASS_ID_TO_NAME[i] for i in CLASS_IDS]
NAME_TO_CLASS_ID = {name: cls_id for cls_id, name in CLASS_ID_TO_NAME.items()}
IMGSZ = int(info.get("imgsz", 640))

expected_names = info.get("class_names")
if expected_names and list(expected_names) != CLASS_NAMES:
    st.error("Urutan kelas pada model tidak sama dengan metadata eksperimen. Gunakan file ekspor dari run yang sama.")
    st.stop()

trained_ultralytics = str(info.get("ultralytics_version", ""))
if trained_ultralytics and trained_ultralytics != ultralytics.__version__:
    st.warning(
        f"Versi Ultralytics saat ini {ultralytics.__version__}, sedangkan model diekspor dengan "
        f"{trained_ultralytics}. Gunakan `requirements.txt` agar hasil konsisten."
    )


# --------------------------------------------------------------------------- #
# Fungsi bantu umum
# --------------------------------------------------------------------------- #
def open_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    image.load()
    return ImageOps.exif_transpose(image).convert("RGB")


def image_to_png_bytes(image: Image.Image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def boxes_to_rows(boxes) -> list[dict]:
    rows: list[dict] = []
    if boxes is None or len(boxes) == 0:
        return rows
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for i, (box, score, cls_id) in enumerate(zip(xyxy, confs, clss), start=1):
        name = CLASS_ID_TO_NAME[int(cls_id)]
        rows.append(
            {
                "no": i,
                "kelas": name,
                "label": meta(name)["label"],
                "confidence": float(score),
                "x1": int(round(box[0])),
                "y1": int(round(box[1])),
                "x2": int(round(box[2])),
                "y2": int(round(box[3])),
            }
        )
    return rows


def risk_count(counts: Counter) -> int:
    return sum(counts.get(r, 0) for r in RISK_CLASSES)


# --------------------------------------------------------------------------- #
# Komponen UI (HTML & SVG Mandiri)
# --------------------------------------------------------------------------- #
def html(s: str) -> None:
    st.markdown(" ".join(line.strip() for line in s.strip().splitlines()), unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", tone: str = "") -> str:
    return (
        f'<div class="kpi {tone}"><div class="l">{escape(label)}</div>'
        f'<div class="v">{escape(str(value))}</div><div class="s">{escape(sub)}</div></div>'
    )


def render_kpis(items: list[str]) -> None:
    html(f'<div class="kpis">{"".join(items)}</div>')


def chips_html(counts: Counter) -> str:
    out = []
    for cls_name, n in counts.most_common():
        m = meta(cls_name)
        cls = "chip risk" if cls_name in RISK_CLASSES else "chip"
        out.append(f'<span class="{cls}">{m["emoji"]} {escape(m["label"])} <b>{n}</b></span>')
    return f'<div class="chips">{"".join(out)}</div>'


def badge(n_risk: int) -> str:
    if n_risk > 0:
        return f'<span class="badge bad">⚠️ {n_risk} indikator NO-*</span>'
    return '<span class="badge ok">✅ Tidak ada NO-*</span>'


def compliance_html(counts: Counter) -> str:
    rows = []
    for title, emoji, ok_cls, bad_cls in PPE_PAIRS:
        ok, bad = counts.get(ok_cls, 0), counts.get(bad_cls, 0)
        if ok + bad == 0:
            rows.append(
                f'<div class="bar-row"><div class="bar-top"><span>{emoji} {title}</span><span>—</span></div>'
                f'<div class="track"></div><div class="bar-sub">belum terdeteksi</div></div>'
            )
            continue
        pct = ok / (ok + bad) * 100
        tone = "g" if pct >= 90 else "y" if pct >= 60 else "r"
        rows.append(
            f'<div class="bar-row"><div class="bar-top"><span>{emoji} {title}</span><span>{pct:.0f}%</span></div>'
            f'<div class="track"><div class="fill {tone}" style="width:{pct:.0f}%"></div></div>'
            f'<div class="bar-sub">{ok} terdeteksi · {bad} tanpa</div></div>'
        )
    return "".join(rows)


def render_compliance(counts: Counter, caption: str | None = None) -> None:
    html('<div class="sec">Rasio kepatuhan APD</div>')
    html(compliance_html(counts))
    if caption:
        st.caption(caption)


def render_detail_table(df: pd.DataFrame) -> None:
    body_rows = []
    for _, r in df.iterrows():
        cls = "is-risk" if r["kelas"] in RISK_CLASSES else ""
        conf_pct = f"{float(r['confidence']) * 100:.1f}%"
        bbox = f"({int(r['x1'])}, {int(r['y1'])}) – ({int(r['x2'])}, {int(r['y2'])})"
        body_rows.append(
            f'<tr class="{cls}">'
            f'<td>{escape(str(r["label"]))}</td>'
            f'<td class="num">{conf_pct}</td>'
            f'<td class="num">{bbox}</td>'
            f"</tr>"
        )
    table_html = (
        '<div class="tbl-wrap"><table class="sv-table">'
        "<thead><tr><th>Objek</th><th style='text-align:right'>Keyakinan</th>"
        "<th style='text-align:right'>Koordinat (x1, y1 – x2, y2)</th></tr></thead>"
        f'<tbody>{"".join(body_rows)}</tbody></table></div>'
    )
    html(table_html)


def render_timeline_svg(tl: pd.DataFrame) -> None:
    if tl.empty:
        return
    w, h = 840, 240
    pl, pr, pt, pb = 42, 18, 16, 30
    cw, ch = w - pl - pr, h - pt - pb

    xs = tl["waktu_detik"].astype(float).tolist()
    x_min, x_max = min(xs), max(xs)
    x_span = max(x_max - x_min, 1e-6)

    series = [
        ("Total objek", "objek", "#9c7e86", 1.8),
        ("Orang", "orang", "#c44569", 2.2),
        ("Indikator NO-*", "indikator_no", "#800020", 2.6),
    ]
    y_max = max(1, int(max(tl[col].max() for _, col, _, _ in series)))

    def _px(x: float) -> float:
        return pl + (0.5 * cw if len(xs) == 1 else (x - x_min) / x_span * cw)

    def _py(y: float) -> float:
        return pt + ch - (y / y_max) * ch

    grid = []
    for step in range(5):
        val = y_max * step / 4
        y = _py(val)
        grid.append(f'<line x1="{pl}" y1="{y:.1f}" x2="{w - pr}" y2="{y:.1f}" stroke="var(--chart-grid)" stroke-dasharray="3 3"/>')
        grid.append(f'<text x="{pl - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="var(--chart-axis)">{val:.0f}</text>')

    x_ticks = []
    tick_n = min(6, len(xs))
    for i in range(tick_n):
        t_val = x_min + (x_span * i / max(1, tick_n - 1)) if tick_n > 1 else x_min
        tx = _px(t_val)
        x_ticks.append(f'<text x="{tx:.1f}" y="{h - 8}" text-anchor="middle" font-size="11" fill="var(--chart-axis)">{t_val:.1f}s</text>')

    lines = []
    for _, col, color, sw in series:
        ys = tl[col].astype(float).tolist()
        pts = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(xs, ys))
        if len(xs) == 1:
            lines.append(f'<circle cx="{_px(xs[0]):.1f}" cy="{_py(ys[0]):.1f}" r="4.5" fill="{color}"/>')
        else:
            lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" points="{pts}"/>')

    legend = "".join(
        f'<span class="svg-leg-item"><span class="svg-dot" style="background:{color}"></span>{escape(label)}</span>'
        for label, _, color, _ in series
    )
    svg = (
        f'<div class="svg-chart-wrap"><div class="svg-legend">{legend}</div>'
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="display:block;height:auto;">'
        f'{"".join(grid)}{"".join(x_ticks)}{"".join(lines)}</svg></div>'
    )
    html(svg)


# --------------------------------------------------------------------------- #
# Deteksi foto & warna anotasi
# --------------------------------------------------------------------------- #
SHORT_LABEL = {
    "Hardhat": "Helm", "Mask": "Masker", "NO-Hardhat": "Tanpa Helm", "NO-Mask": "Tanpa Masker",
    "NO-Safety Vest": "Tanpa Rompi", "Person": "Orang", "Safety Cone": "Kerucut",
    "Safety Vest": "Rompi", "machinery": "Alat Berat", "vehicle": "Kendaraan",
}


def _hex_bgr(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


BOX_COLORS = {
    "Hardhat": _hex_bgr("#1f9d74"), "Mask": _hex_bgr("#0e9aa7"), "Safety Vest": _hex_bgr("#6ea832"),
    "Person": _hex_bgr("#3b6fd8"), "Safety Cone": _hex_bgr("#d9822b"), "machinery": _hex_bgr("#8c4cb8"),
    "vehicle": _hex_bgr("#7a6870"),
    "NO-Hardhat": _hex_bgr("#9e0b2e"), "NO-Mask": _hex_bgr("#9e0b2e"), "NO-Safety Vest": _hex_bgr("#9e0b2e"),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def draw_detections(frame, rows: list[dict], scale: float = 1.0):
    h, w = frame.shape[:2]
    base = min(h, w)
    thick = max(1, int(round(base / 520 * scale)))
    fs = max(0.30, base / 1300 * scale)
    tt = 1 if fs < 0.9 else 2
    for r in rows:
        name = r["kelas"]
        color = BOX_COLORS.get(name, _hex_bgr("#800020"))
        x1, y1, x2, y2 = int(r["x1"]), int(r["y1"]), int(r["x2"]), int(r["y2"])
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick + (1 if name in RISK_CLASSES else 0), cv2.LINE_AA)
        text = f'{SHORT_LABEL.get(name, name)} {r["confidence"]:.2f}'
        (tw, th), bl = cv2.getTextSize(text, FONT, fs, tt)
        pad = max(2, int(th * 0.35))
        bw, bh = tw + 2 * pad, th + bl + pad
        ty1 = y1 - bh if y1 - bh >= 0 else y1
        tx1 = min(max(0, x1), max(0, w - bw))
        cv2.rectangle(frame, (tx1, ty1), (tx1 + bw, ty1 + bh), color, -1)
        lum = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
        tcol = (24, 14, 18) if lum > 155 else (255, 255, 255)
        cv2.putText(frame, text, (tx1 + pad, ty1 + th + pad // 2), FONT, fs, tcol, tt, cv2.LINE_AA)
    return frame


def draw_hud(frame, t_sec: float, n_obj: int, n_risk: int, scale: float = 1.0):
    h, w = frame.shape[:2]
    fs = max(0.30, min(h, w) / 1500 * scale)
    text = f"{t_sec:.1f}s | objek {n_obj} | NO-* {n_risk}"
    (tw, th), bl = cv2.getTextSize(text, FONT, fs, 1)
    pad = max(3, int(th * 0.5))
    x0, y0 = pad, h - pad - (th + bl + 2 * pad)
    cv2.rectangle(frame, (x0, y0), (x0 + tw + 2 * pad, y0 + th + bl + 2 * pad), (32, 0, 84), -1)
    color = (180, 160, 255) if n_risk > 0 else (255, 245, 247)
    cv2.putText(frame, text, (x0 + pad, y0 + pad + th), FONT, fs, color, 1, cv2.LINE_AA)


@st.cache_data(show_spinner=False, max_entries=48)
def analyze_cached(data: bytes, conf: float, iou: float, ids: tuple, label_scale: float, model_key: float):
    image = open_image(data)
    results = model.predict(
        source=image, conf=conf, iou=iou, imgsz=IMGSZ, classes=list(ids), verbose=False
    )
    rows = boxes_to_rows(results[0].boxes) if results else []
    frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    draw_detections(frame, rows, label_scale)
    annotated = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return image_to_png_bytes(annotated), pd.DataFrame(rows, columns=DETECTION_COLUMNS)


# --------------------------------------------------------------------------- #
# Deteksi video (Auto H.264 via imageio-ffmpeg / FFmpeg sistem / fallback codec)
# --------------------------------------------------------------------------- #
def _find_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            return exe
    except Exception:
        pass
    return shutil.which("ffmpeg")


def _probe_codec(tmp_dir: str, fourcc: str, ext: str, fps: float, size: tuple[int, int]) -> bool:
    probe_path = os.path.join(tmp_dir, f"probe_{fourcc}.{ext}")
    w = cv2.VideoWriter(probe_path, cv2.VideoWriter_fourcc(*fourcc), fps, size)
    if not w.isOpened():
        return False
    try:
        w.write(np.zeros((size[1], size[0], 3), dtype=np.uint8))
    finally:
        w.release()
    ok = os.path.exists(probe_path) and os.path.getsize(probe_path) > 100
    try:
        os.remove(probe_path)
    except OSError:
        pass
    return ok


def reencode_h264(raw_path: str, out_path: str, ffmpeg: str | None) -> bool:
    if not ffmpeg:
        return False
    try:
        subprocess.run(
            [
                ffmpeg, "-y", "-i", raw_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-preset", "veryfast", "-crf", "23",
                "-movflags", "+faststart", "-an", out_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=900,
        )
        return os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception:
        return False


def process_video(
    video_path: str,
    conf: float,
    iou: float,
    ids: list[int],
    stride: int,
    max_seconds: int,
    max_width: int,
    on_progress,
    on_preview,
    label_scale: float = 1.0,
) -> dict:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Video tidak dapat dibuka. Coba format MP4 (H.264).")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or math.isnan(fps) or fps <= 0 or fps > 120:
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w <= 0 or src_h <= 0:
        raise ValueError("Ukuran frame video tidak valid.")

    scale = min(1.0, max_width / src_w)
    out_w = max(2, int(src_w * scale) // 2 * 2)
    out_h = max(2, int(src_h * scale) // 2 * 2)

    limit = int(max_seconds * fps)
    target = min(total_frames, limit) if total_frames > 0 else limit

    tmp_dir = tempfile.mkdtemp(prefix="safevision_")
    ffmpeg_exe = _find_ffmpeg()

    chosen_fourcc, chosen_ext, chosen_mime, direct_playable = "mp4v", "mp4", "video/mp4", False
    if not ffmpeg_exe:
        for fcc, ext, mime in (
            ("VP80", "webm", "video/webm"),
            ("avc1", "mp4", "video/mp4"),
            ("H264", "mp4", "video/mp4"),
        ):
            if _probe_codec(tmp_dir, fcc, ext, fps, (out_w, out_h)):
                chosen_fourcc, chosen_ext, chosen_mime, direct_playable = fcc, ext, mime, True
                break

    raw_path = os.path.join(tmp_dir, f"raw.{chosen_ext}")
    final_path = os.path.join(tmp_dir, "hasil.mp4")
    writer = cv2.VideoWriter(raw_path, cv2.VideoWriter_fourcc(*chosen_fourcc), fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Gagal membuat file video keluaran.")

    timeline: list[dict] = []
    log_rows: list[dict] = []
    peak_per_class: Counter = Counter()
    top_frames: list[tuple] = []
    last_rows: list[dict] = []
    last_counts: Counter = Counter()
    frame_idx = 0
    analyzed = 0
    started = time.time()

    try:
        while frame_idx < limit:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != out_w or frame.shape[0] != out_h:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
            t_sec = frame_idx / fps

            if frame_idx % stride == 0:
                result = model.predict(
                    source=frame, conf=conf, iou=iou, imgsz=IMGSZ, classes=ids, verbose=False
                )[0]
                rows = boxes_to_rows(result.boxes)
                counts = Counter(r["kelas"] for r in rows)
                last_rows, last_counts = rows, counts
                analyzed += 1
                n_risk = risk_count(counts)

                timeline.append(
                    {
                        "frame": frame_idx,
                        "waktu_detik": round(t_sec, 2),
                        "objek": len(rows),
                        "orang": counts.get("Person", 0),
                        "indikator_no": n_risk,
                    }
                )
                for r in rows:
                    log_rows.append({"frame": frame_idx, "waktu_detik": round(t_sec, 2), **r})
                for k, v in counts.items():
                    peak_per_class[k] = max(peak_per_class[k], v)

                annotated = draw_detections(frame.copy(), rows, label_scale)
                draw_hud(annotated, t_sec, len(rows), n_risk, label_scale)

                if n_risk > 0 and (
                    len(top_frames) < TOP_RISK_FRAMES or n_risk > min(f[0] for f in top_frames)
                ):
                    okj, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    if okj:
                        top_frames.append((n_risk, frame_idx, t_sec, buf.tobytes()))
                        top_frames.sort(key=lambda f: -f[0])
                        top_frames = top_frames[:TOP_RISK_FRAMES]

                if analyzed % 8 == 1:
                    on_preview(annotated[..., ::-1])
            else:
                if analyzed > 0:
                    annotated = draw_detections(frame.copy(), last_rows, label_scale)
                    draw_hud(annotated, t_sec, sum(last_counts.values()), risk_count(last_counts), label_scale)
                else:
                    annotated = frame

            writer.write(annotated)
            frame_idx += 1
            if target > 0 and frame_idx % 3 == 0:
                on_progress(min(frame_idx / target, 1.0), f"Memproses frame {frame_idx}/{target}")
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        raise ValueError("Tidak ada frame yang dapat dibaca dari video.")

    if ffmpeg_exe and reencode_h264(raw_path, final_path, ffmpeg_exe):
        out_file, playable, out_mime, out_ext = final_path, True, "video/mp4", "mp4"
    else:
        out_file, playable, out_mime, out_ext = raw_path, direct_playable, chosen_mime, chosen_ext

    with open(out_file, "rb") as f:
        video_bytes = f.read()
    for p in (raw_path, final_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
    try:
        os.rmdir(tmp_dir)
    except OSError:
        pass

    return {
        "video_bytes": video_bytes,
        "playable": playable,
        "mime": out_mime,
        "ext": out_ext,
        "timeline": pd.DataFrame(
            timeline, columns=["frame", "waktu_detik", "objek", "orang", "indikator_no"]
        ),
        "log": pd.DataFrame(log_rows),
        "peak": peak_per_class,
        "top_frames": top_frames,
        "stats": {
            "fps": fps,
            "frames_read": frame_idx,
            "frames_analyzed": analyzed,
            "duration": frame_idx / fps,
            "resolution": f"{out_w}×{out_h}",
            "process_seconds": time.time() - started,
        },
        "params": {"conf": conf, "iou": iou, "stride": stride},
    }


def render_video_result(res: dict) -> None:
    stats, tl, log = res["stats"], res["timeline"], res["log"]
    risk_frames = int((tl["indikator_no"] > 0).sum()) if not tl.empty else 0
    pct = risk_frames / max(1, stats["frames_analyzed"]) * 100
    v_mime = res.get("mime", "video/mp4")
    v_ext = res.get("ext", "mp4")

    st.caption(
        f"Selesai dalam {stats['process_seconds']:.1f} dtk · conf={res['params']['conf']:.2f} · "
        f"IoU={res['params']['iou']:.2f} · analisis tiap {res['params']['stride']} frame · {stats['resolution']}"
    )
    render_kpis(
        [
            kpi("Durasi diproses", f"{stats['duration']:.1f} dtk", f"{stats['fps']:.0f} fps", "info"),
            kpi("Frame dianalisis", stats["frames_analyzed"], f"dari {stats['frames_read']} frame"),
            kpi(
                "Frame dengan NO-*", risk_frames, f"{pct:.0f}% dari frame dianalisis",
                "danger" if risk_frames else "good",
            ),
            kpi("Maks. orang serentak", int(res["peak"].get("Person", 0)), "dalam satu frame", "info"),
        ]
    )

    with st.container(key="card_video_out"):
        html('<div class="card-head"><div class="card-title">🎞️ Hasil Video Beranotasi</div></div>')
        col_stat, col_vid = st.columns([1, 1.55], gap="large")
        with col_stat:
            counts_total = Counter(log["kelas"].tolist()) if not log.empty else Counter()
            html('<div class="sec" style="margin-top:0">Kepatuhan APD Keseluruhan</div>')
            html(compliance_html(counts_total))
            st.caption("Dihitung dari total deteksi seluruh frame. Perkiraan visual, bukan penilaian per pekerja.")
            html('<div class="sec">Puncak per kelas (1 frame)</div>')
            if res["peak"]:
                html(chips_html(res["peak"]))
            else:
                st.info("Tidak ada objek yang melewati batas keyakinan.")
        with col_vid:
            st.video(res["video_bytes"], format=v_mime)
            if not res["playable"]:
                st.warning(
                    "Video tersimpan dengan codec `mp4v` yang tidak didukung browser. "
                    "Jalankan `pip install imageio-ffmpeg` lalu restart Streamlit agar video otomatis terkonversi ke H.264, "
                    "atau unduh video untuk diputar di VLC/pemutar lokal."
                )
            d1, d2, d3 = st.columns(3)
            d1.download_button(
                f"⬇️ Video {v_ext.upper()}", res["video_bytes"], f"safevision_hasil.{v_ext}", v_mime,
                key="dl_video", **STRETCH,
            )
            d2.download_button(
                "⬇️ Log CSV",
                log.to_csv(index=False).encode("utf-8") if not log.empty else b"",
                "safevision_log_deteksi.csv", "text/csv", key="dl_log", disabled=log.empty, **STRETCH,
            )
            d3.download_button(
                "⬇️ Timeline",
                tl.to_csv(index=False).encode("utf-8"),
                "safevision_timeline.csv", "text/csv", key="dl_tl", **STRETCH,
            )

    with st.container(key="card_video_chart"):
        html('<div class="card-head"><div class="card-title">📈 Tren Deteksi Sepanjang Waktu</div></div>')
        render_timeline_svg(tl)

    with st.container(key="card_video_top"):
        html('<div class="card-head"><div class="card-title">⚠️ Cuplikan Frame Indikator Terbanyak</div></div>')
        if res["top_frames"]:
            cols = st.columns(3)
            for i, (n, fidx, t, jpg) in enumerate(res["top_frames"]):
                with cols[i % 3]:
                    st.image(jpg, caption=f"t={t:.1f} dtk · frame {fidx} · {n} indikator NO-*", **STRETCH)
        else:
            st.info("Tidak ada frame dengan label `NO-*` pada threshold saat ini.")


# --------------------------------------------------------------------------- #
# Sidebar Pengaturan
# --------------------------------------------------------------------------- #
DEFAULT_CONF = float(info.get("recommended_conf", 0.35))
DEFAULT_CONF = min(0.90, max(0.10, round(DEFAULT_CONF / 0.05) * 0.05))

PRESET_APD = [c for c in ("Hardhat", "Mask", "Safety Vest", "Person") if c in CLASS_NAMES]
PRESET_RISK = [c for c in ("NO-Hardhat", "NO-Mask", "NO-Safety Vest", "Person") if c in CLASS_NAMES]

st.session_state.setdefault("conf_slider", DEFAULT_CONF)
st.session_state.setdefault("iou_slider", 0.50)
st.session_state.setdefault("label_slider", 1.0)
st.session_state.setdefault("kelas_pilih", list(CLASS_NAMES))


def _set_classes(vals) -> None:
    st.session_state["kelas_pilih"] = list(vals)


def _reset_settings() -> None:
    st.session_state["conf_slider"] = DEFAULT_CONF
    st.session_state["iou_slider"] = 0.50
    st.session_state["label_slider"] = 1.0
    st.session_state["kelas_pilih"] = list(CLASS_NAMES)


with st.sidebar:
    html(
        """
        <div class="sb-brand">
          <div class="sb-icon">⛑️</div>
          <div>
            <div class="sb-name">SafeVision</div>
            <div class="sb-tag">Burgundy · K3 Konstruksi</div>
          </div>
        </div>
        """
    )

    html('<div class="sb-sec">Mode Tampilan</div>')
    with st.container(key="sb_box_theme"):
        st.segmented_control(
            "Tema", ["☀️ Terang", "🌙 Gelap", "Auto"], default="☀️ Terang",
            key="tema", label_visibility="collapsed",
        )

    html('<div class="sb-sec">Parameter Deteksi</div>')
    with st.container(key="sb_box_sliders"):
        conf = st.slider(
            "Batas keyakinan (Conf)", 0.10, 0.90, step=0.05, key="conf_slider",
            help="Makin tinggi = makin ketat, deteksi lebih sedikit tapi lebih yakin.",
        )
        iou = st.slider(
            "IoU NMS", 0.20, 0.90, step=0.05, key="iou_slider",
            help="Penyaringan kotak yang saling tumpang tindih.",
        )
        label_scale = st.slider(
            "Skala kotak & label", 0.5, 2.0, step=0.1, key="label_slider",
            help="Atur besar-kecil teks dan garis bounding box.",
        )

    html('<div class="sb-sec">Filter Kelas Objek</div>')
    with st.container(key="sb_box_classes"):
        p1, p2, p3 = st.columns([1.15, 0.85, 1.05], gap="small")
        p1.button("Semua", on_click=_set_classes, args=(CLASS_NAMES,), key="pre_all", **STRETCH)
        p2.button("APD", on_click=_set_classes, args=(PRESET_APD,), key="pre_apd", **STRETCH)
        p3.button("Risiko", on_click=_set_classes, args=(PRESET_RISK,), key="pre_risk", **STRETCH)
        with st.expander("Pilih manual", expanded=False):
            selected_names = st.pills(
                "Kelas", options=CLASS_NAMES, selection_mode="multi",
                format_func=lambda x: f"{meta(x)['emoji']} {SHORT_LABEL.get(x, x)}",
                label_visibility="collapsed", key="kelas_pilih",
            )
        st.caption(f"{len(selected_names or [])} dari {len(CLASS_NAMES)} kelas aktif")

    st.button("↺ Atur ulang pengaturan", on_click=_reset_settings, key="reset_set", **STRETCH)
    st.caption(f"Model: {info.get('model_name', MODEL_PATH.stem)} · {IMGSZ}px · {len(CLASS_NAMES)} kelas")

selected_names = list(selected_names or [])
selected_ids = [NAME_TO_CLASS_ID[name] for name in selected_names]

# --------------------------------------------------------------------------- #
# Banner Utama (Gradasi Burgundy #800020)
# --------------------------------------------------------------------------- #
html(
    f"""
    <div class="banner">
      <div class="banner-top">
        <div class="ribbon"><span class="ribbon-dot"></span> PEMANTAUAN K3 KONSTRUKSI · YOLOv8</div>
        <div class="banner-pills">
          <span class="bpill">Foto &amp; Kamera</span>
          <span class="bpill">Analisis Video</span>
          <span class="bpill">Rasio APD</span>
          <span class="bpill">Ekspor CSV</span>
        </div>
      </div>
      <h1>SafeVision👷‍♂️</h1>
      <p>Identifikasi otomatis helm keselamatan, masker, rompi, pekerja, dan alat berat dari dokumentasi foto maupun rekaman video lapangan secara cepat dan terukur.</p>
      <div class="banner-metrics">
        <div class="bm"><span class="v">{fmt(info.get('val_map50_95'))}</span><span class="l">Val mAP50-95</span></div>
        <div class="bm"><span class="v">{fmt(info.get('test_map50_95'))}</span><span class="l">Test mAP50-95</span></div>
        <div class="bm"><span class="v">{len(CLASS_NAMES)}</span><span class="l">Kelas Objek</span></div>
        <div class="bm"><span class="v">{IMGSZ} px</span><span class="l">Resolusi Input</span></div>
      </div>
    </div>
    """
)
st.caption(
    "Catatan: alat bantu deteksi visual. Tidak munculnya label pelanggaran tidak menjamin kondisi lapangan sepenuhnya aman."
)

if not selected_ids:
    st.warning("Pilih minimal satu kelas pada panel kiri (Sidebar) agar deteksi dapat dijalankan.")

tab_photo, tab_video, tab_classes, tab_model = st.tabs(
    ["📷 Analisis Foto", "🎬 Analisis Video", "🏷️ Daftar Kelas", "📊 Ringkasan Model"]
)

EMPTY_HTML = """
<div class="empty">
  <h4>Langkah Cepat Memulai</h4>
  <div class="steps">
    <div class="step"><b>1</b><span>Unggah foto, ambil dari kamera, atau pilih rekaman video area kerja.</span></div>
    <div class="step"><b>2</b><span>Sesuaikan batas keyakinan dan filter kelas di sidebar kiri bila diperlukan.</span></div>
    <div class="step"><b>3</b><span>Periksa rasio kepatuhan APD lalu unduh gambar, video, atau log CSV.</span></div>
  </div>
</div>
"""

# --------------------------------------------------------------------------- #
# Tab Foto
# --------------------------------------------------------------------------- #
with tab_photo:
    source = st.segmented_control(
        "Sumber gambar", ["📁 Unggah File", "📷 Ambil Kamera"], default="📁 Unggah File",
        label_visibility="collapsed", key="sumber_foto",
    ) or "📁 Unggah File"
    items: list[tuple[str, bytes]] = []
    if source.startswith("📁"):
        uploaded = st.file_uploader(
            f"Seret atau pilih foto (JPG/PNG/WEBP, maks. {MAX_UPLOAD_MB} MB per file). Mendukung banyak file sekaligus.",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        for file in uploaded or []:
            data = file.getvalue()
            if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
                st.warning(f"File `{file.name}` lebih besar dari {MAX_UPLOAD_MB} MB dan dilewati.")
                continue
            items.append((file.name, data))
    else:
        shot = st.camera_input("Ambil foto area kerja")
        if shot:
            items.append(("foto_kamera.jpg", shot.getvalue()))

    if not items:
        html(EMPTY_HTML)
    elif not selected_ids:
        st.info("Pilih minimal satu kelas pada sidebar.")
    else:
        all_rows: list[pd.DataFrame] = []
        total_counts: Counter = Counter()
        processed_count = 0
        cards = []

        for idx, (name, data) in enumerate(items, start=1):
            try:
                with st.spinner(f"Menganalisis {name}..."):
                    png_bytes, df = analyze_cached(
                        data, float(conf), float(iou), tuple(selected_ids), float(label_scale), MODEL_MTIME
                    )
            except Exception as exc:
                st.warning(f"File `{name}` gagal diproses dan dilewati: {exc}")
                continue

            processed_count += 1
            counts: Counter = Counter(df["kelas"].tolist()) if not df.empty else Counter()
            total_counts.update(counts)
            if not df.empty:
                all_rows.append(df.assign(file=name)[["file", *DETECTION_COLUMNS]])
            cards.append((idx, name, png_bytes, df, counts))

        if len(items) > 1 and processed_count:
            render_kpis(
                [
                    kpi("Gambar dianalisis", processed_count, "berhasil diproses", "info"),
                    kpi("Total objek", sum(total_counts.values()), "semua gambar"),
                    kpi(
                        "Indikator NO-*", risk_count(total_counts), "total pada semua gambar",
                        "danger" if risk_count(total_counts) else "good",
                    ),
                    kpi("Orang terdeteksi", total_counts.get("Person", 0), "semua gambar", "info"),
                ]
            )
            with st.container(key="card_summary"):
                html('<div class="card-head"><div class="card-title">Ringkasan Kepatuhan Seluruh Gambar</div></div>')
                html(compliance_html(total_counts))
                if all_rows:
                    combined = pd.concat(all_rows, ignore_index=True)
                    st.download_button(
                        "⬇️ Unduh seluruh hasil (CSV)",
                        data=combined.to_csv(index=False).encode("utf-8"),
                        file_name="hasil_deteksi_ppe.csv",
                        mime="text/csv",
                        key="dl_all_csv",
                    )

        for idx, name, png_bytes, df, counts in cards:
            n_risk = risk_count(counts)
            with st.container(key=f"card_img_{idx}"):
                html(
                    f'<div class="card-head"><div class="card-title"><small>#{idx}</small>{escape(name)}</div>'
                    f"{badge(n_risk)}</div>"
                )
                col_info, col_img = st.columns([1, 1.45], gap="large")
                with col_info:
                    html(f'<div class="sec" style="margin-top:0">Objek Terdeteksi · {sum(counts.values())}</div>')
                    if counts:
                        html(chips_html(counts))
                        render_compliance(counts)
                    else:
                        st.info("Tidak ada objek yang melewati batas keyakinan saat ini.")
                    if n_risk == 0 and counts:
                        st.caption("Tidak ada label NO-* pada threshold ini. Itu bukan bukti kondisi pasti aman.")
                    if not df.empty:
                        with st.expander("Lihat tabel detail deteksi"):
                            render_detail_table(df)
                with col_img:
                    st.image(png_bytes, **STRETCH)
                    st.download_button(
                        "⬇️ Unduh gambar beranotasi (PNG)",
                        data=png_bytes,
                        file_name=f"deteksi_{Path(name).stem}.png",
                        mime="image/png",
                        key=f"img_{idx}_{name}",
                        **STRETCH,
                    )

# --------------------------------------------------------------------------- #
# Tab Video
# --------------------------------------------------------------------------- #
with tab_video:
    with st.container(key="card_video_in"):
        html('<div class="card-head"><div class="card-title">🎬 Unggah &amp; Pengaturan Video</div></div>')
        st.caption(
            "Analisis frame demi frame menghasilkan video beranotasi, grafik tren per waktu, dan log deteksi CSV."
        )
        vfile = st.file_uploader(
            f"Pilih file video ({', '.join(t.upper() for t in VIDEO_TYPES)}, maks. {MAX_VIDEO_MB} MB)",
            type=VIDEO_TYPES,
            key="video_upload",
        )
        c1, c2, c3 = st.columns(3)
        stride = c1.slider(
            "Analisis setiap N frame", 1, 10, 2,
            help="Lebih besar = lebih cepat tapi kurang rapat. Frame yang dilewati memakai kotak deteksi terakhir.",
        )
        max_seconds = c2.slider(
            "Durasi maksimum (detik)", 5, 180, 30, step=5,
            help="Video yang lebih panjang dipotong dari awal sesuai batas ini.",
        )
        max_width = c3.select_slider(
            "Lebar keluaran (px)", options=[480, 640, 960, 1280, 1920], value=960,
            help="Video besar diperkecil agar proses lebih cepat.",
        )

    if not selected_ids:
        st.info("Pilih minimal satu kelas pada sidebar.")
    elif vfile is None:
        st.session_state.pop("video_result", None)
        html(EMPTY_HTML)
    elif vfile.size > MAX_VIDEO_MB * 1024 * 1024:
        st.error(f"Ukuran video melebihi {MAX_VIDEO_MB} MB.")
    else:
        file_sig = (vfile.name, vfile.size)
        with st.expander("Pratinjau video asli"):
            st.video(vfile)

        run = st.button("▶️ Mulai analisis video", type="primary", **STRETCH)

        if run:
            tmp_in = None
            progress = st.progress(0.0, text="Menyiapkan video...")
            preview = st.empty()
            try:
                suffix = Path(vfile.name).suffix or ".mp4"
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tf:
                    tf.write(vfile.getvalue())
                    tmp_in = tf.name

                def _progress(p: float, text: str) -> None:
                    progress.progress(p, text=text)

                def _preview(rgb) -> None:
                    preview.image(rgb, caption="Pratinjau langsung", **STRETCH)

                result = process_video(
                    tmp_in, float(conf), float(iou), selected_ids,
                    int(stride), int(max_seconds), int(max_width), _progress, _preview,
                    label_scale=float(label_scale),
                )
                result["sig"] = file_sig
                st.session_state["video_result"] = result
            except Exception as exc:
                st.session_state.pop("video_result", None)
                st.error(f"Analisis video gagal: {exc}")
            finally:
                progress.empty()
                preview.empty()
                if tmp_in and os.path.exists(tmp_in):
                    try:
                        os.remove(tmp_in)
                    except OSError:
                        pass

        saved = st.session_state.get("video_result")
        if saved and saved.get("sig") == file_sig:
            render_video_result(saved)

# --------------------------------------------------------------------------- #
# Tab Kelas
# --------------------------------------------------------------------------- #
with tab_classes:
    cards_html = []
    for name in CLASS_NAMES:
        m = meta(name)
        risk = name in RISK_CLASSES
        cards_html.append(
            f'<div class="cc {"risk" if risk else ""}">'
            f'<div class="cc-ic">{m["emoji"]}</div>'
            f'<div><div class="n">{escape(m["label"])}</div>'
            f'<div class="d">{escape(name)}</div>'
            f'<span class="t">{"INDIKATOR RISIKO" if risk else "OBJEK STANDAR"}</span></div></div>'
        )
    html('<div class="card-head"><div class="card-title">Daftar Kelas yang Dikenali Model</div></div>')
    st.caption(
        f"Model dilatih pada {len(CLASS_NAMES)} kelas asli dataset. Label bahasa Indonesia membantu pembacaan antarmuka."
    )
    html(f'<div class="cgrid">{"".join(cards_html)}</div>')

# --------------------------------------------------------------------------- #
# Tab Model
# --------------------------------------------------------------------------- #
with tab_model:
    with st.container(key="card_model"):
        html('<div class="card-head"><div class="card-title">Ringkasan Eksperimen Model</div></div>')
        st.write(
            "Model dipilih dari perbandingan YOLOv8n dan YOLOv8s dengan protokol yang sama. "
            "Model terbaik dikunci berdasarkan **validation mAP50-95**, lalu dievaluasi pada test set."
        )
        render_kpis(
            [
                kpi("Val Precision", fmt(info.get("val_precision")), "validation set"),
                kpi("Val Recall", fmt(info.get("val_recall")), "validation set", "info"),
                kpi("Val mAP50", fmt(info.get("val_map50")), "IoU 0.50", "good"),
                kpi("Val mAP50-95", fmt(info.get("val_map50_95")), "IoU 0.50–0.95"),
            ]
        )
        st.markdown(
            "**Batasan:** hasil bergantung pada data, sudut pengambilan gambar, kualitas anotasi, dan threshold inferensi. "
            "Pada video, frame yang dilewati memakai kotak deteksi terakhir sehingga objek bergerak cepat bisa kurang presisi. "
            "Aplikasi tidak menggantikan inspeksi keselamatan manusia."
        )
        st.caption("Dataset: Construction Site Safety Image Dataset Roboflow, lisensi CC BY 4.0.")
        with st.expander("Lihat metadata eksperimen (JSON)"):
            st.markdown(
                f'<pre class="json-box">{escape(json.dumps(info, indent=2, ensure_ascii=False))}</pre>',
                unsafe_allow_html=True,
            )

html('<div class="foot">SafeVision · Edisi Burgundy #800020 · YOLOv8 + Streamlit</div>')