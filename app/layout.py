"""Application shell: session state, view routing, sidebar and view headers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from .data import demo_runs, load_demo_run, sample_meters
from .services import GROQ_MODELS, LLMSettings, resolve_llm
from .theme import DIVIDER, brand_mark, esc

VIEWS = ("home", "running", "dashboard", "assistant", "knowledge", "explorer", "about")
NAV = (
    ("dashboard", "Analysis dashboard", ":material/space_dashboard:"),
    ("assistant", "Knowledge assistant", ":material/forum:"),
    ("knowledge", "Knowledge base", ":material/menu_book:"),
    ("explorer", "Data explorer", ":material/travel_explore:"),
    ("about", "How it works", ":material/account_tree:"),
)
GITHUB_URL = "https://github.com/ramydriwech/MeterWatch"

_HEADER_CSS = f"""
<style>
.st-key-hdr {{ border-bottom:1px solid {DIVIDER}; margin: 0 -28px 22px -28px; padding: 9px 28px; min-height:58px; }}
.st-key-hdr [data-testid="stHorizontalBlock"] {{ align-items:center; }}
.st-key-hdr .mw-header {{ border:none; margin:0; padding:0; height:auto; min-height:38px; }}
</style>
"""


# ------------------------------------------------------------------ state & routing

def init_state() -> None:
    state = st.session_state
    if "view" not in state:
        requested = st.query_params.get("view")
        state.view = requested if requested in VIEWS and requested not in ("running", "dashboard") else "home"
    state.setdefault("result", None)        # dashboard currently shown
    state.setdefault("history", [])         # live analyses of this session
    state.setdefault("live_runs", 0)
    shared = st.query_params.get("analysis")  # shareable link to a recorded analysis
    if shared and state.result is None and shared in demo_runs():
        open_recorded(shared)


def go(view: str) -> None:
    st.session_state.view = view
    st.query_params.clear()
    result = st.session_state.get("result") or {}
    if view in ("home", "assistant", "knowledge", "explorer", "about"):
        st.query_params["view"] = view
    elif view == "dashboard" and str(result.get("key", "")).startswith("rec:"):
        st.query_params["analysis"] = result["key"][4:]


def current_llm() -> tuple[LLMSettings, bool]:
    """LLM settings from the sidebar, and whether the app owner's shared key is the one in use."""
    user_key = st.session_state.get("llm_key") or ""
    llm = resolve_llm(user_key, st.session_state.get("llm_model"))
    return llm, llm.backend == "groq" and not user_key.strip()


def open_recorded(meter_id: str) -> None:
    runs = demo_runs()
    meters = {meter.meter_id: meter for meter in sample_meters()}
    if meter_id not in runs:
        return
    view = load_demo_run(str(runs[meter_id]))
    meter = meters.get(meter_id)
    st.session_state.result = {
        "key": f"rec:{meter_id}",
        "title": meter.path.stem if meter else meter_id,
        "view": view,
        "truth": list(meter.anomalies) if meter else None,
        "recorded": True,
    }
    go("dashboard")


def open_history(index: int) -> None:
    st.session_state.result = st.session_state.history[index]
    go("dashboard")


# ------------------------------------------------------------------ sidebar

def _nav_button(view: str, label: str, icon: str, active: bool) -> None:
    key = f'{"navon" if active else "navoff"}_{view}'
    if st.button(label, icon=icon, key=key, width="stretch"):
        go(view)
        st.rerun()


def sidebar() -> None:
    state = st.session_state
    with st.sidebar:
        st.markdown(
            f'<div class="mw-lockup">{brand_mark(34)}<div><div class="n">MeterWatch AI</div>'
            '<div class="s">Anomalies Detector</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("New analysis", icon=":material/add:", key="cta_new", width="stretch"):
            state.result = None
            go("home")
            st.rerun()
        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)

        for view, label, icon in NAV:
            if view == "dashboard" and state.result is None:
                continue
            active = state.view == view or (view == "dashboard" and state.view == "running")
            _nav_button(view, label, icon, active)

        current = (state.result or {}).get("key") if state.view == "dashboard" else None
        if state.history:
            st.markdown('<div class="mw-group">This session</div>', unsafe_allow_html=True)
            for index, item in reversed(list(enumerate(state.history))):
                key = f'{"histon" if current == item["key"] else "histoff"}_s{index}'
                if st.button(item["title"], icon=":material/show_chart:", key=key, width="stretch"):
                    open_history(index)
                    st.rerun()
        recorded = demo_runs()
        if recorded:
            st.markdown('<div class="mw-group">Recorded analyses</div>', unsafe_allow_html=True)
            stems = {meter.meter_id: meter.path.stem for meter in sample_meters()}
            for meter_id in recorded:
                key = f'{"histon" if current == f"rec:{meter_id}" else "histoff"}_{meter_id}'
                if st.button(stems.get(meter_id, meter_id), icon=":material/show_chart:", key=key, width="stretch"):
                    open_recorded(meter_id)
                    st.rerun()

        st.markdown('<div class="mw-sidefoot"></div>', unsafe_allow_html=True)
        with st.popover("Settings", icon=":material/settings:", width="stretch"):
            st.markdown("**LLM for live analyses and the assistant**")
            st.text_input("Groq API key", type="password", key="llm_key",
                          help="Free at console.groq.com. Used only for your session, never stored.")
            st.selectbox("Groq model", GROQ_MODELS, key="llm_model")
            llm, shared = current_llm()
            st.caption(f"In use: **{llm.label}**" + (" (demo key, limited)" if shared else ""))
        st.markdown(
            '<div class="mw-profile"><div class="mw-avatar">RD</div><div style="min-width:0">'
            '<div class="n">Rami Driouech</div><div class="r">SUP\'COM · internship project · '
            f'<a href="{GITHUB_URL}" target="_blank">GitHub</a></div></div></div>',
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------------ view header

def header(title: str, subtitle: str = "", pill: str = "",
           actions: Callable[[list[Any]], None] | None = None, action_widths: tuple[float, ...] = ()) -> None:
    st.markdown(_HEADER_CSS, unsafe_allow_html=True)
    with st.container(key="hdr"):
        cols = st.columns([1.0, *action_widths] if actions else [1.0], vertical_alignment="center")
        cols[0].markdown(
            f'<div class="mw-header"><span class="t">{esc(title)}</span>{pill}'
            f'<span class="sub">{esc(subtitle)}</span></div>',
            unsafe_allow_html=True,
        )
        if actions:
            actions(cols[1:])
