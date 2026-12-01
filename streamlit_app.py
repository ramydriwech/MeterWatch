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

st.set_page_config(page_title="MeterWatch AI", page_icon="⚡", layout="wide")

from app.theme import apply_theme  # noqa: E402
from app.views import about, analyze, assistant, explorer, overview  # noqa: E402

apply_theme()

pages = st.navigation([
    st.Page(overview.render, title="Overview", icon="🏠", url_path="overview", default=True),
    st.Page(explorer.render, title="Data explorer", icon="🔎", url_path="explorer"),
    st.Page(analyze.render, title="Analyse a meter", icon="⚡", url_path="analyse"),
    st.Page(assistant.render, title="Knowledge assistant", icon="💬", url_path="assistant"),
    st.Page(about.render, title="How it works", icon="🧩", url_path="how-it-works"),
])

with st.sidebar:
    st.caption("All data is synthetic · fictional VOLTA product line")

pages.run()
