"""Visual identity of the MeterWatch app: colours, fonts and small HTML helpers."""

from __future__ import annotations

import html

import streamlit as st

BRAND = "#0A6BEE"
BRAND_GRADIENT = "linear-gradient(96deg, #0A6BEE 0%, #0FB6DE 55%, #12D3C4 100%)"
INK = "#0F2438"
TEXT = "#22374C"
MUTED = "#6B7C90"
GRID = "#E3E9F0"
SURFACE = "#FFFFFF"
SUBTLE = "#F4F7FA"

# Status palette: reserved for verdicts, always paired with a label/icon.
STATUS = {
    "anomaly": {"color": "#DC3C3D", "bg": "#FDECEC", "label": "Anomaly", "icon": "▲"},
    "needs_review": {"color": "#C98A00", "bg": "#FEF6E7", "label": "Needs review", "icon": "◆"},
    "non_anomaly": {"color": "#0A8F23", "bg": "#EAF7F3", "label": "Normal", "icon": "●"},
    # DL-only outcome for sequences the triage did not send to the LLM branch.
    "dl_below": {"color": "#8CC7A1", "bg": "#F1F9F4", "label": "Below DL threshold", "icon": "◦"},
    "not_analyzed": {"color": "#9FB1C2", "bg": "#F4F7FA", "label": "Not analysed", "icon": "○"},
}
SERIES = "#257DE0"  # single-series colour (categorical slot 1)

_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Manrope', system-ui, sans-serif;
}}
code, pre, .mono {{ font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }}
.block-container {{ padding-top: 2.2rem; max-width: 1240px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.4px; }}
.mw-hero {{
  border-radius: 18px; padding: 28px 32px; color: white; background: {BRAND_GRADIENT};
  margin-bottom: 1.2rem;
}}
.mw-hero h1 {{ color: white; margin: 0 0 6px 0; font-size: 2.1rem; font-weight: 800; }}
.mw-hero p {{ margin: 0; font-size: 1.05rem; opacity: .95; max-width: 760px; }}
.mw-card {{
  border: 1px solid {GRID}; border-radius: 14px; padding: 16px 18px; background: {SURFACE};
  height: 100%;
}}
.mw-card h4 {{ margin: 0 0 6px 0; font-size: .95rem; color: {INK}; }}
.mw-card p {{ margin: 0; color: {MUTED}; font-size: .88rem; line-height: 1.5; }}
.mw-kpi {{ border: 1px solid {GRID}; border-radius: 14px; padding: 14px 18px; background: {SURFACE}; }}
.mw-kpi .v {{ font-size: 1.75rem; font-weight: 800; color: {INK}; line-height: 1.1; }}
.mw-kpi .l {{ font-size: .78rem; font-weight: 700; color: {MUTED}; text-transform: uppercase; letter-spacing: .06em; }}
.mw-kpi .s {{ font-size: .8rem; color: {MUTED}; margin-top: 2px; }}
.mw-pill {{
  display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700;
  border: 1px solid transparent; white-space: nowrap;
}}
.mw-muted {{ color: {MUTED}; font-size: .88rem; }}
.mw-evidence {{
  border-left: 3px solid {GRID}; padding: 6px 12px; margin: 6px 0; background: {SUBTLE};
  border-radius: 0 8px 8px 0; font-size: .86rem; color: {TEXT};
}}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="mw-hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str = "") -> str:
    return (
        f'<div class="mw-kpi"><div class="l">{html.escape(label)}</div>'
        f'<div class="v">{html.escape(value)}</div><div class="s">{html.escape(sub)}</div></div>'
    )


def card(title: str, body: str) -> str:
    return f'<div class="mw-card"><h4>{html.escape(title)}</h4><p>{html.escape(body)}</p></div>'


def status_pill(label: str | None) -> str:
    key = label if label in STATUS else "not_analyzed"
    spec = STATUS[key]
    return (
        f'<span class="mw-pill" style="color:{spec["color"]};background:{spec["bg"]};'
        f'border-color:{spec["color"]}33">{spec["icon"]} {spec["label"]}</span>'
    )
