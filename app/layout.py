"""Application shell: session state (meters under analysis), routing, sidebar and view headers.

The session holds the meters the engineer imported. Each meter carries its file, the DL scan of every
event sequence, the AI analysis once run, and the engineer's decision on every finding.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import streamlit as st

from .data import demo_runs, example_meter, example_meters, load_demo_run
from .services import GROQ_MODELS, LLMSettings, resolve_llm
from .theme import DIVIDER, brand_mark, esc

VIEWS = ("import", "running", "overview", "report", "events", "knowledge", "assistant", "about")
METER_VIEWS = ("overview", "report", "events")
METER_NAV = (
    ("overview", "Meter overview", ":material/speed:"),
    ("report", "Analysis report", ":material/fact_check:"),
    ("events", "Events & profiles", ":material/timeline:"),
)
REFERENCE_NAV = (
    ("knowledge", "Knowledge base", ":material/menu_book:"),
    ("assistant", "Ask the knowledge base", ":material/forum:"),
    ("about", "Method & limits", ":material/account_tree:"),
)
GITHUB_URL = "https://github.com/ramydriwech/MeterWatch"

_HEADER_CSS = f"""
<style>
.st-key-hdr {{ border-bottom:1px solid {DIVIDER}; margin: 0 -28px 22px -28px; padding: 9px 28px; min-height:58px; }}
.st-key-hdr [data-testid="stHorizontalBlock"] {{ align-items:center; }}
.st-key-hdr .mw-header {{ border:none; margin:0; padding:0; height:auto; min-height:38px; }}
</style>
"""


# ------------------------------------------------------------------ meters in the session

def meter_label(meter: dict[str, Any]) -> str:
    return " · ".join(part for part in (meter.get("meter_id"), meter.get("meter_type")) if part)


def current_meter() -> dict[str, Any] | None:
    state = st.session_state
    return state.meters.get(state.current) if state.get("current") else None


def add_meter(meter: dict[str, Any]) -> None:
    meter.setdefault("decisions", {})
    st.session_state.meters[meter["key"]] = meter
    st.session_state.current = meter["key"]


def open_example(meter_id: str) -> None:
    """Open a recorded analysis of a synthetic example meter (no LLM call)."""
    runs = demo_runs()
    if meter_id not in runs:
        return
    key = f"ex:{meter_id}"
    if key not in st.session_state.meters:
        example = example_meter(meter_id)
        view = load_demo_run(str(runs[meter_id]))
        add_meter({
            "key": key, "meter_id": meter_id, "meter_type": view.get("meter_type") or (example.meter_type if example else ""),
            "product": view.get("product") or "VOLTA", "file": str(example.path) if example else None,
            "title": example.title if example else "", "truth": list(example.anomalies) if example else None,
            "example": True, "scan": view, "analysis": view, "llm": view.get("llm") or "",
        })
    st.session_state.current = key
    go("report")


# ------------------------------------------------------------------ state & routing

def init_state() -> None:
    state = st.session_state
    state.setdefault("meters", {})
    state.setdefault("current", None)
    state.setdefault("live_runs", 0)
    if "view" not in state:
        requested = st.query_params.get("view")
        state.view = requested if requested in ("import", "knowledge", "assistant", "about") else "import"
        example = st.query_params.get("example") or st.query_params.get("analysis")  # shareable example link
        if example and example in demo_runs():
            open_example(example)
    if state.view in METER_VIEWS and current_meter() is None:
        state.view = "import"


def go(view: str) -> None:
    st.session_state.view = view
    st.query_params.clear()
    meter = current_meter()
    if view in METER_VIEWS and meter and meter.get("example"):
        st.query_params["example"] = meter["meter_id"]
    elif view not in METER_VIEWS and view != "running":
        st.query_params["view"] = view


def current_llm() -> tuple[LLMSettings, bool]:
    """LLM settings from the sidebar, and whether the app owner's shared key is the one in use."""
    user_key = st.session_state.get("llm_key") or ""
    llm = resolve_llm(user_key, st.session_state.get("llm_model"))
    return llm, llm.backend == "groq" and not user_key.strip()


# ------------------------------------------------------------------ sidebar

def _nav_button(view: str, label: str, icon: str, active: bool, disabled: bool = False) -> None:
    key = f'{"navon" if active else "navoff"}_{view}'
    if st.button(label, icon=icon, key=key, width="stretch", disabled=disabled):
        go(view)
        st.rerun()


SHORT_TITLES = {"Firmware and clock faults": "Firmware & clock", "Tampering and intrusion": "Tampering & intrusion",
                "Healthy reference meter": "Healthy reference"}


def _group(key: str, title: str, sub: str = ""):
    """A sidebar group: its label is drawn by CSS (::before) so that it can never overlap the buttons."""
    label = title.upper() + ("\\A" + sub if sub else "")  # "\A" is a line break in CSS content
    css_label = label.replace('"', "")
    st.markdown(f'<style>.st-key-grp_{key}::before {{ content: "{css_label}"; }}</style>', unsafe_allow_html=True)
    return st.container(key=f"grp_{key}")


def sidebar() -> None:
    state = st.session_state
    meter = current_meter()
    with st.sidebar:
        st.markdown(
            f'<div class="mw-lockup">{brand_mark(34)}<div><div class="n">MeterWatch AI</div>'
            '<div class="s">Smart-meter analysis</div></div></div>',
            unsafe_allow_html=True,
        )
        if st.button("Import meter data", icon=":material/upload_file:", key="cta_new", width="stretch"):
            go("import")
            st.rerun()

        if meter:
            with _group("meter", "Current meter", meter_label(meter)):
                for view, label, icon in METER_NAV:
                    active = state.view == view or (view == "overview" and state.view == "running")
                    _nav_button(view, label, icon, active, disabled=view == "report" and not meter.get("analysis"))

        with _group("ref", "Reference"):
            for view, label, icon in REFERENCE_NAV:
                _nav_button(view, label, icon, state.view == view)

        others = [m for m in state.meters.values() if not m.get("example")]
        if len(others) > 1 or (others and meter and meter.get("example")):
            with _group("session", "Imported this session"):
                for index, item in enumerate(others):
                    key = f'{"histon" if meter and item["key"] == meter["key"] else "histoff"}_s{index}'
                    if st.button(meter_label(item), icon=":material/electric_meter:", key=key, width="stretch"):
                        state.current = item["key"]
                        go("report" if item.get("analysis") else "overview")
                        st.rerun()

        recorded = demo_runs()
        if recorded:
            titles = {example.meter_id: example.title for example in example_meters()}
            with _group("examples", "Example analyses", "synthetic meters"):
                for meter_id in recorded:
                    active = meter is not None and meter["key"] == f"ex:{meter_id}"
                    title = titles.get(meter_id, "")
                    label = f"{meter_id[-3:]} · {SHORT_TITLES.get(title, title)}"
                    if st.button(label, icon=":material/science:", key=f'{"navon" if active else "navoff"}_ex{meter_id}',
                                 width="stretch"):
                        open_example(meter_id)
                        st.rerun()

        st.markdown('<div class="mw-sidefoot"></div>', unsafe_allow_html=True)
        with st.popover("Settings", icon=":material/settings:", width="stretch"):
            st.markdown("**LLM for the AI analysis and the assistant**")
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
