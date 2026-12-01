"""MeterWatch AI - Streamlit entry point.

    streamlit run streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:  # run without `pip install -e .`
    sys.path.insert(0, str(ROOT / "src"))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="MeterWatch AI", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

from app.layout import init_state, sidebar  # noqa: E402
from app.theme import apply_theme  # noqa: E402
from app.views import about, assistant, dashboard, explorer, home, knowledge  # noqa: E402

ROUTES = {
    "home": home.render,
    "running": dashboard.render_running,
    "dashboard": dashboard.render_dashboard,
    "assistant": assistant.render,
    "knowledge": knowledge.render,
    "explorer": explorer.render,
    "about": about.render,
}

apply_theme()
init_state()
sidebar()
ROUTES.get(st.session_state.view, home.render)()
