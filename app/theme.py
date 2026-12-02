"""Visual identity of the MeterWatch app.

Dark navy theme after the original internship application: night-blue surfaces, a blue→turquoise
brand gradient, and semantic verdict colours (salmon / mint / amber) that always ship with a label.
The CSS turns Streamlit's default layout into an application shell: fixed sidebar with the analyses
history, view header, KPI cards, result tables and a detail panel.
"""

from __future__ import annotations

import html

import streamlit as st

# ----------------------------------------------------------------------------- tokens
BRAND = "#3675E6"
ACCENT = "#4FA3F0"
ACCENT_TINT = "#16294A"
ACCENT_BORDER = "#25416B"
BRAND_GRADIENT = "linear-gradient(96deg, #3675E6 0%, #409FE1 52%, #45CBC6 100%)"
BAR_COLOR = "#85A3C3"
BAR_GRADIENT = f"linear-gradient(180deg, {BAR_COLOR}, #6F8DAE)"

HEADING = "#F2F6FB"
INK = "#DCE4EE"
STRONG = "#E7EDF4"
PROSE = "#C3CDD9"
SECONDARY = "#9AA6B6"
MUTED = "#7E8A9C"
COLUMN = "#7E8A9C"
FAINT = "#5E6B7E"

PAGE = "#101927"         # main background
SIDEBAR = "#0C1420"
SURFACE = "#151E2C"      # cards
SUBTLE = "#18222F"       # nested panels, table headers
RAISED = "#1B2636"       # inputs, chips
ROW_HOVER = "#1A2534"
USER_BUBBLE = "#1C2838"
NAV_HOVER = "#141F2E"
NAV_ACTIVE = "#1C2E48"
ROW_DIVIDER = "#1D2837"
DIVIDER = "#1C2635"
BORDER = "#232F40"
INPUT_BORDER = "#2B384B"
DISABLED = "#2C3747"
GRID = "#223044"

# Verdict colours: reserved for verdicts, always shipped with a label (and icon/count).
STATUS = {
    "anomaly": {"color": "#E8847C", "text": "#F39A92", "bg": "#3A2026", "border": "#5B2E33",
                "label": "Anomaly", "plural": "Anomalies", "icon": "▲"},
    "needs_review": {"color": "#E2B860", "text": "#EEC678", "bg": "#3A3122", "border": "#5A4A2C",
                     "label": "Needs review", "plural": "To review", "icon": "◆"},
    "non_anomaly": {"color": "#60CFA1", "text": "#72DBAF", "bg": "#163329", "border": "#225041",
                    "label": "Normal", "plural": "Non-anomalies", "icon": "●"},
    # DL-only outcomes for sequences the triage did not send to the LLM branch.
    "dl_flagged": {"color": "#8F9CE6", "text": "#ABB5EF", "bg": "#1F2549", "border": "#353F72",
                   "label": "Flagged by DL", "plural": "Flagged by DL, not reviewed", "icon": "◇"},
    "dl_below": {"color": "#4C8C72", "text": "#7FC0A5", "bg": "#132922", "border": "#1F3D32",
                 "label": "Below DL threshold", "plural": "Below DL threshold", "icon": "◦"},
    "not_analyzed": {"color": "#5E6B7E", "text": SECONDARY, "bg": RAISED, "border": BORDER,
                     "label": "Not analysed", "plural": "Not analysed", "icon": "○"},
}
SERIES = "#5AA7F2"  # single-series colour for line/strip charts

# ----------------------------------------------------------------------------- icons
_ICON_PATHS = {
    "analysis": '<path d="M3 3v16.5A1.5 1.5 0 0 0 4.5 21H21"/><path d="M7 15.5l3.6-4.4 2.7 2.2L17.5 7"/>'
                '<path d="M14.6 7h2.9v2.9"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
    "warn": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
            '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "spinner": '<path d="M21 12a9 9 0 1 1-6.2-8.6"/>',
    "github": '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-.9-2.6c3.1-.3 6.4-1.5 6.4-7A5.4 5.4 0 0 0 20 4.8'
              'a5 5 0 0 0-.1-3.8s-1.2-.3-3.9 1.5a13.4 13.4 0 0 0-7 0C6.3.7 5.1 1 5.1 1a5 5 0 0 0-.1 3.8A5.4 5.4 0 0 0 3.5'
              ' 8.5c0 5.4 3.3 6.6 6.4 7a3.4 3.4 0 0 0-.9 2.6V22"/>',
}


def icon(name: str, size: int = 15, color: str = "currentColor", stroke: float = 2.1, cls: str = "") -> str:
    return (f'<svg class="{cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
            f'style="flex:0 0 auto;vertical-align:middle">{_ICON_PATHS[name]}</svg>')


def brand_mark(size: int = 34) -> str:
    """MeterWatch mark: a gradient ring with a monitoring pulse (no third-party logo)."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 34 34" style="flex:0 0 auto">'
        '<defs><linearGradient id="mwg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#3675E6"/><stop offset=".55" stop-color="#409FE1"/>'
        '<stop offset="1" stop-color="#45CBC6"/></linearGradient></defs>'
        '<circle cx="17" cy="17" r="14" fill="none" stroke="url(#mwg)" stroke-width="4.2"/>'
        '<path d="M8.5 18h4l2.1-5.2 3.4 8.8 2.3-5.8 1.3 2.2h3.9" fill="none" stroke="#DCEBFA" '
        'stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


# ----------------------------------------------------------------------------- CSS
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select, label {{
  font-family: 'Manrope', system-ui, sans-serif !important;
}}
.mono, code, pre {{ font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }}
.stApp {{ background: {PAGE}; color: {INK}; }}
code {{ background:{RAISED} !important; color:{STRONG} !important; border-radius:5px; padding:1px 5px; }}
a {{ color:{ACCENT} !important; }}

/* ---------- Streamlit chrome: keep only the button that re-opens a collapsed sidebar */
[data-testid="stDecoration"], [data-testid="stStatusWidget"], [data-testid="stToolbarActions"],
[data-testid="stMainMenu"], [data-testid="stAppDeployButton"], #MainMenu, footer {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; pointer-events: none; }}
[data-testid="stExpandSidebarButton"] {{ pointer-events: auto; position: fixed; top: 14px; left: 12px; z-index: 1001;
  background: {SURFACE} !important; border: 1px solid {BORDER} !important; border-radius: 9px; }}
.block-container {{ padding: 0 32px 56px 32px !important; max-width: 1240px; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 0 !important; }}
h1, h2, h3, h4 {{ color: {HEADING}; }}
p, li {{ color: {PROSE}; }}
[data-testid="stCaptionContainer"], .stCaption {{ color: {MUTED} !important; }}
label, [data-testid="stWidgetLabel"] p {{ color: {SECONDARY} !important; font-weight: 700 !important; font-size: 12.4px !important; }}

/* ---------- inputs, selects, uploader, tabs, expanders (dark) */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-testid="stNumberInputContainer"] {{
  background: {RAISED} !important; border-color: {INPUT_BORDER} !important; border-radius: 10px !important; }}
[data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{ color: {INK} !important; }}
[data-testid="stFileUploaderDropzone"] {{ background: {RAISED}; border: 1.5px dashed {INPUT_BORDER}; border-radius: 12px; }}
[data-testid="stFileUploaderDropzone"]:hover {{ border-color: {ACCENT}; }}
[data-testid="stFileUploaderDropzone"] button {{ background: {SURFACE}; border-color: {INPUT_BORDER}; color: {INK}; }}
[data-testid="stFileUploaderFile"] {{ background: {ACCENT_TINT}; border: 1px solid {ACCENT_BORDER}; border-radius: 11px; padding: 8px 12px; }}
[data-testid="stTabs"] button p {{ font-size: 12.8px; font-weight: 700; color: {SECONDARY}; }}
[data-testid="stTabs"] button[aria-selected="true"] p {{ color: {HEADING}; }}
[data-testid="stExpander"] details {{ border-radius: 12px; border-color: {BORDER}; background: {SURFACE}; }}
[data-testid="stExpander"] summary p {{ font-size: 13px; font-weight: 700; color: {HEADING}; }}
[data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 10px; overflow: hidden; }}
[data-testid="stPopoverBody"] {{ background: {SURFACE}; border: 1px solid {BORDER}; }}

/* ---------- sidebar shell */
section[data-testid="stSidebar"] {{
  width: 276px !important; min-width: 276px !important; max-width: 276px !important;
  background: {SIDEBAR}; border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] > div {{ padding-top: 0; }}
[data-testid="stSidebarUserContent"] {{ padding: 20px 12px 14px 12px; }}
[data-testid="stSidebarHeader"] {{ height: 30px; padding: 6px 8px 0 0; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 2px; }}
.mw-lockup {{ display:flex; align-items:center; gap:11px; padding: 0 6px 16px 6px; margin-top:-18px; }}
.mw-lockup .n {{ font-size:15px; font-weight:800; letter-spacing:-.2px; color:{HEADING}; line-height:1.2; }}
.mw-lockup .s {{ font-size:11px; font-weight:600; color:{MUTED}; }}
section[data-testid="stSidebar"] [class*="st-key-grp_"] {{ gap:2px; }}
section[data-testid="stSidebar"] [class*="st-key-grp_"]::before {{ display:block; white-space:pre; font-size:10.4px;
  font-weight:800; letter-spacing:.1em; color:{MUTED}; padding: 14px 10px 6px 10px; line-height:1.55; }}
.mw-profile {{ display:flex; align-items:center; gap:10px; padding:4px 2px; }}
.mw-profile a {{ color:{ACCENT} !important; text-decoration:none; }}
.mw-avatar {{ width:32px; height:32px; border-radius:50%; background:{BRAND_GRADIENT}; color:white;
  font-size:11.5px; font-weight:800; display:flex; align-items:center; justify-content:center; flex:0 0 auto; }}
.mw-profile .n {{ font-size:12.8px; font-weight:800; color:{HEADING}; }}
.mw-profile .r {{ font-size:10.8px; font-weight:600; color:{MUTED}; }}
.st-key-sidefoot {{ border-top:1px solid {BORDER}; margin-top: 16px; padding-top: 12px; }}
.st-key-sidefoot [data-testid="stHorizontalBlock"] {{ align-items:center; }}
.st-key-sidefoot [data-testid="stPopover"] button {{ background:transparent; border:1px solid {BORDER}; border-radius:9px;
  min-height:0; padding:6px 8px; color:{SECONDARY}; }}

/* sidebar buttons: nav items and history rows look like links */
section[data-testid="stSidebar"] .stButton button {{
  width:100%; justify-content:flex-start; border:none; background:transparent; color:#AEB9C7;
  padding: 8px 10px; min-height: 0; border-radius:9px; font-size:12.9px; font-weight:700; box-shadow:none;
  position: relative;
}}
section[data-testid="stSidebar"] .stButton button:hover {{ background:{NAV_HOVER}; color:{HEADING}; }}
section[data-testid="stSidebar"] .stButton button > div {{ justify-content:flex-start !important; width:100%; min-width:0; overflow:hidden; }}
section[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"] {{ min-width:0; overflow:hidden; }}
section[data-testid="stSidebar"] .stButton button p {{ font-size:12.9px; font-weight:700; text-align:left;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:inherit; }}
section[data-testid="stSidebar"] [class*="st-key-cta_"] button > div {{ justify-content:center !important; }}
section[data-testid="stSidebar"] [class*="st-key-navon_"] button,
section[data-testid="stSidebar"] [class*="st-key-histon_"] button {{ background:{NAV_ACTIVE}; color:{HEADING}; }}
section[data-testid="stSidebar"] [class*="st-key-hist"] button {{ padding:8px 38px 8px 10px; align-items:flex-start; }}
section[data-testid="stSidebar"] [class*="st-key-hist"] button p {{ font-size:12.6px; font-weight:800; color:{STRONG}; }}
section[data-testid="stSidebar"] [class*="st-key-hist"] button p::after {{ display:block; font-size:10.6px;
  font-weight:600; color:{MUTED}; margin-top:2px; overflow:hidden; text-overflow:ellipsis; }}
section[data-testid="stSidebar"] [class*="st-key-hist"] button::after {{ position:absolute; right:10px; top:50%;
  transform:translateY(-50%); font-size:10.4px; font-weight:800; border-radius:7px; padding:1px 7px; }}
.mw-sideempty {{ font-size:11.6px; font-weight:600; color:{FAINT}; padding:2px 10px 6px 10px; }}

/* ---------- gradient primary buttons (keys start with "cta_") */
[class*="st-key-cta_"] button {{
  background:{BRAND_GRADIENT} !important; color:white !important; border:none !important;
  border-radius:10px !important; font-weight:700 !important; justify-content:center !important;
  box-shadow: 0 2px 10px rgba(54,117,230,.28); padding: 10px 16px !important;
}}
[class*="st-key-cta_"] button p {{ color:white !important; font-weight:800 !important; font-size:13.5px !important; }}
[class*="st-key-cta_"] button:hover {{ filter: brightness(1.08); }}
[class*="st-key-cta_"] button:disabled {{ background:{DISABLED} !important; box-shadow:none; filter:none; }}
[class*="st-key-cta_"] button:disabled p {{ color:{SECONDARY} !important; }}
[class*="st-key-ghost_"] button, [data-testid="stDownloadButton"] button {{
  border:1px solid {INPUT_BORDER}; border-radius:9px; background:{SURFACE}; color:{INK};
  padding: 6px 12px; min-height:0;
}}
[class*="st-key-ghost_"] button:hover, [data-testid="stDownloadButton"] button:hover {{ border-color:{ACCENT}; color:{HEADING}; }}
[class*="st-key-ghost_"] button p, [data-testid="stDownloadButton"] button p {{ font-size:12.4px; font-weight:700; color:inherit; }}

/* ---------- view header */
.mw-header {{ display:flex; align-items:center; gap:12px; min-height:58px; }}
.mw-header .t {{ font-size:15px; font-weight:800; color:{HEADING}; }}
.mw-header .sub {{ font-size:11.8px; color:{MUTED}; font-family:'IBM Plex Mono', monospace; overflow:hidden;
  text-overflow:ellipsis; white-space:nowrap; }}
.mw-title {{ margin: 26px 0 18px 0; }}
.mw-title h1 {{ font-size:25px; font-weight:800; letter-spacing:-.5px; margin:0; padding:0; color:{HEADING}; }}
.mw-title .sub {{ font-size:12px; color:{MUTED}; font-family:'IBM Plex Mono', monospace; margin-top:5px; }}
.mw-title .lead {{ font-size:14px; color:{SECONDARY}; margin-top:6px; line-height:1.55; }}
.mw-okpill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:20px;
  font-size:10.8px; font-weight:800; background:#14342A; border:1px solid #23533F; color:#72DBAF; }}
.mw-okpill i {{ width:6px; height:6px; border-radius:50%; background:#60CFA1; display:inline-block; }}
.mw-warnpill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:20px;
  font-size:10.8px; font-weight:800; background:#3A3122; border:1px solid #5A4A2C; color:#EEC678; }}

/* ---------- import (new analysis) */
.mw-stepper {{ display:flex; gap:8px; flex-wrap:wrap; margin-top:12px; }}
.mw-stepper span {{ font-size:11.4px; font-weight:700; color:{SECONDARY}; background:{SURFACE}; border:1px solid {BORDER};
  border-radius:20px; padding:4px 11px; }}
.mw-stepper span b {{ color:{ACCENT}; margin-right:4px; }}
.st-key-launcher, div[class*="st-key-panel_"] {{ border:1px solid {BORDER}; border-radius:14px; background:{SURFACE};
  padding: 14px 18px 16px 18px; gap: 12px; }}
.mw-optlabel {{ margin-bottom:4px; font-size:10.6px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:{MUTED}; }}
.mw-or {{ text-align:center; font-size:11px; font-weight:800; letter-spacing:.12em; color:{FAINT}; margin:6px 0; }}
.mw-chipfile {{ display:flex; align-items:center; gap:12px; background:{ACCENT_TINT}; border:1px solid {ACCENT_BORDER};
  border-radius:11px; padding:11px 14px; }}
.mw-chipfile .n {{ font-size:13.4px; font-weight:800; color:{HEADING}; }}
.mw-chipfile .m {{ font-size:11.4px; font-weight:600; color:{SECONDARY}; }}
.mw-divider {{ border-top:1px solid {DIVIDER}; margin: 2px 0; }}
.mw-hint {{ font-size:11.6px; font-weight:600; color:{MUTED}; line-height:1.5; }}
.mw-notice {{ display:inline-flex; align-items:center; gap:8px; font-size:11.8px; font-weight:600; color:{MUTED};
  background:{SURFACE}; border:1px solid {BORDER}; border-radius:10px; padding:9px 14px; }}

/* ---------- progress (scan and AI review) */
.mw-progress {{ margin-top:4px; }}
.mw-progress .line {{ display:flex; align-items:center; gap:8px; font-size:12px; font-weight:600; color:{SECONDARY}; }}
.mw-progress .line .p {{ margin-left:auto; font-weight:800; color:{HEADING}; }}
.mw-progress .bar {{ height:4px; border-radius:4px; background:{RAISED}; margin-top:8px; overflow:hidden; }}
.mw-progress .bar i {{ display:block; height:100%; border-radius:4px; background:{BRAND_GRADIENT}; }}
.mw-spin {{ animation: mwspin 1s linear infinite; }}
@keyframes mwspin {{ to {{ transform: rotate(360deg); }} }}
.mw-running {{ max-width:620px; margin: 10px auto; padding:24px; border:1px solid {BORDER}; border-radius:16px;
  background:{SURFACE}; }}
.mw-running .t {{ font-size:16px; font-weight:800; color:{HEADING}; }}
.mw-running .s {{ font-size:11.8px; color:{MUTED}; margin:4px 0 18px 0; font-family:'IBM Plex Mono', monospace; }}
.mw-step {{ display:flex; align-items:center; gap:10px; margin-bottom:11px; font-size:13px; }}
.mw-step i {{ width:8px; height:8px; border-radius:50%; display:inline-block; flex:0 0 auto; }}
.mw-step.done {{ color:{MUTED}; font-weight:600; }} .mw-step.done i {{ background:#60CFA1; }}
.mw-step.cur {{ color:{HEADING}; font-weight:700; }} .mw-step.cur i {{ background:{ACCENT}; animation: mwdot 1.1s infinite; }}
.mw-step.todo {{ color:{FAINT}; font-weight:600; }} .mw-step.todo i {{ background:{DISABLED}; }}
@keyframes mwdot {{ 0%,100% {{ transform:translateY(0); opacity:.35; }} 30% {{ transform:translateY(-4px); opacity:1; }} }}

/* ---------- KPI cards */
.mw-kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 150px), 1fr)); gap:14px; margin-bottom:16px; }}
.mw-kpi {{ border:1px solid {BORDER}; border-radius:12px; padding:14px 16px; background:{SURFACE}; }}
.mw-kpi .l {{ font-size:10.4px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:{MUTED}; }}
.mw-kpi .v {{ font-size:25px; font-weight:800; letter-spacing:-.5px; color:{HEADING}; margin-top:4px; }}
.mw-kpi .s {{ font-size:11.2px; font-weight:600; color:{MUTED}; }}

/* ---------- cards, sections, tables */
.mw-meta {{ font-size:11.6px; font-weight:600; color:{MUTED}; margin-bottom:14px; }}
.mw-meta b {{ color:{STRONG}; }}
.mw-card {{ border:1px solid {BORDER}; border-radius:14px; background:{SURFACE}; padding:18px; height:100%; min-height:262px; }}
.mw-card h4, div[class*="st-key-card_"] h4 {{ font-size:10.6px; font-weight:800; letter-spacing:.1em; text-transform:uppercase;
  color:{MUTED}; margin:0 0 10px 0; padding:0; }}
div[class*="st-key-card_"] {{ border:1px solid {BORDER}; border-radius:14px; padding:16px 18px 10px 18px; background:{SURFACE}; }}
.mw-empty {{ font-size:12.6px; font-weight:600; color:{MUTED}; padding: 60px 10px; text-align:center; }}
.mw-sect {{ display:flex; align-items:center; gap:10px; margin: 26px 0 12px 0; }}
.mw-sect .sw {{ width:9px; height:9px; border-radius:3px; }}
.mw-sect .t {{ font-size:17px; font-weight:800; color:{HEADING}; letter-spacing:-.2px; }}
.mw-sect .n {{ font-size:11px; font-weight:800; border-radius:8px; padding:2px 8px; }}
.mw-sect .c {{ font-size:11.6px; font-weight:600; color:{MUTED}; }}
.mw-table {{ border:1px solid {BORDER}; border-radius:12px; background:{SURFACE}; overflow-x:auto; }}
.mw-table .in {{ min-width:1040px; }}
.mw-tr {{ display:grid; gap:14px; align-items:center; padding:13px 16px; border-bottom:1px solid {ROW_DIVIDER}; }}
.mw-tr:last-child {{ border-bottom:none; }}
.mw-tr:not(.h):hover {{ background:{ROW_HOVER}; }}
.mw-tr.h {{ padding:11px 16px; background:{SUBTLE}; border-bottom:1px solid {DIVIDER}; font-size:10.2px; font-weight:800;
  letter-spacing:.08em; text-transform:uppercase; color:{COLUMN}; }}
.mw-tr .mono {{ font-size:12.2px; font-weight:500; color:{SECONDARY}; }}
.mw-tr .id {{ color:{STRONG}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.mw-tr .ex {{ font-size:12.6px; font-weight:500; line-height:1.55; color:{PROSE}; text-wrap:pretty; }}
.mw-tr .cand {{ font-family:'IBM Plex Mono', monospace; font-size:11.4px; color:{SECONDARY}; word-break:break-word; }}
.mw-tr .cnt {{ font-size:12.2px; font-weight:800; color:{HEADING}; }}
.mw-tr .rng {{ font-family:'IBM Plex Mono', monospace; font-size:11.6px; color:{SECONDARY}; white-space:nowrap; }}
.mw-type {{ font-family:'IBM Plex Mono', monospace; font-size:10.6px; font-weight:600; border-radius:6px; padding:3px 8px;
  border:1px solid; display:inline-block; }}
.mw-type.log {{ background:{ACCENT_TINT}; border-color:{ACCENT_BORDER}; color:{ACCENT}; }}
.mw-type.nonlog {{ background:{RAISED}; border-color:{BORDER}; color:{SECONDARY}; }}
.mw-conf {{ display:flex; align-items:center; gap:8px; font-size:12.4px; font-weight:800; }}
.mw-conf .tr {{ width:52px; height:5px; border-radius:4px; background:{RAISED}; overflow:hidden; flex:0 0 auto; }}
.mw-conf .tr i {{ display:block; height:100%; border-radius:4px; }}
.mw-pill {{ display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:20px; font-size:10.4px;
  font-weight:800; text-transform:uppercase; letter-spacing:.02em; border:1px solid; white-space:nowrap; }}
.mw-tag {{ display:inline-block; font-size:11px; font-weight:700; border-radius:20px; padding:3px 10px;
  background:{ACCENT_TINT}; color:{ACCENT}; border:1px solid {ACCENT_BORDER}; white-space:nowrap; }}
.mw-note {{ display:flex; gap:8px; align-items:flex-start; font-size:11.8px; font-weight:600; color:{MUTED}; margin-top:10px; line-height:1.5; }}

/* ---------- result rows (one clickable row per finding) */
.mw-rhead {{ display:grid; gap:14px; padding:11px 16px; background:{SUBTLE}; border:1px solid {BORDER};
  border-radius:12px 12px 0 0; font-size:10.2px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:{COLUMN}; }}
div[class*="st-key-rows_"] {{ border:1px solid {BORDER}; border-top:none; border-radius:0 0 12px 12px; background:{SURFACE};
  gap:0; overflow:hidden; }}
div[class*="st-key-frow"] {{ position:relative; border-bottom:1px solid {ROW_DIVIDER}; padding:12px 16px; gap:0; }}
div[class*="st-key-frow"]:last-child {{ border-bottom:none; }}
div[class*="st-key-frow"]:hover {{ background:{ROW_HOVER}; }}
div[class*="st-key-frowsel_"] {{ background:{NAV_ACTIVE} !important; box-shadow: inset 3px 0 0 {ACCENT}; }}
div[class*="st-key-frow"] [class*="st-key-open_"] {{ position:absolute; inset:0; z-index:3; margin:0;
  width:100% !important; height:100% !important; }}
div[class*="st-key-frow"] [class*="st-key-open_"] * {{ width:100% !important; height:100% !important; }}
div[class*="st-key-frow"] [class*="st-key-open_"] button {{ width:100% !important; height:100% !important; opacity:0;
  cursor:pointer; }}
.mw-row {{ display:grid; gap:14px; align-items:start; }}
.mw-row .c1 {{ font-size:10.8px; font-weight:600; color:{MUTED}; margin-top:4px; }}
.mw-row .seq {{ font-family:'IBM Plex Mono', monospace; font-size:12.2px; font-weight:600; color:{STRONG}; }}
.mw-row .ev {{ font-size:12.4px; font-weight:600; color:{STRONG}; line-height:1.4; overflow:hidden; display:-webkit-box;
  -webkit-line-clamp:2; -webkit-box-orient:vertical; }}
.mw-row .ts {{ font-family:'IBM Plex Mono', monospace; font-size:10.8px; color:{MUTED}; margin-top:3px; }}
.mw-row .loc {{ font-size:12px; color:{SECONDARY}; line-height:1.45; }}
.mw-row .xt {{ font-size:12.6px; font-weight:800; color:{HEADING}; margin-bottom:3px; }}
.mw-row .xp {{ font-size:12.2px; color:{PROSE}; line-height:1.5; overflow:hidden; display:-webkit-box;
  -webkit-line-clamp:3; -webkit-box-orient:vertical; }}
.mw-row .cf {{ font-size:13px; font-weight:800; color:{HEADING}; }}
.mw-row .cs {{ font-size:10.6px; font-weight:600; color:{MUTED}; }}

/* ---------- detail panel */
div.st-key-drawer {{ position: sticky; top: 14px; max-height: calc(100vh - 28px); overflow-y: auto; border:1px solid {BORDER};
  border-radius:14px; background:{SURFACE}; padding: 16px 18px 14px 18px; gap: 8px; }}
[data-testid="stHorizontalBlock"]:has(div.st-key-drawer) {{ align-items: stretch; }}
.mw-dh .u {{ font-family:'IBM Plex Mono', monospace; font-size:15px; font-weight:600; color:{HEADING}; }}
.mw-dh .l {{ font-size:11.4px; color:{MUTED}; margin-top:2px; }}
.mw-dk {{ font-size:10.2px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:{MUTED}; margin:12px 0 4px 0; }}
.mw-dv {{ font-size:13px; line-height:1.6; color:{PROSE}; }}
.mw-dv b {{ color:{HEADING}; }}
.mw-quote {{ border:1px solid {BORDER}; background:{SUBTLE}; border-radius:10px; padding:9px 12px; margin:6px 0;
  font-size:12.2px; line-height:1.55; color:{PROSE}; }}
.mw-quote .k {{ font-size:10.6px; font-weight:700; color:{MUTED}; margin-bottom:3px; }}
.mw-verdict {{ display:inline-block; font-size:11px; font-weight:800; border-radius:6px; padding:2px 8px; margin-right:8px; }}

/* ---------- references, decisions */
.mw-rule {{ border:1px solid {ACCENT_BORDER}; background:{ACCENT_TINT}; border-radius:11px; padding:11px 13px; margin:6px 0 10px 0; }}
.mw-rule .id {{ font-family:'IBM Plex Mono', monospace; font-size:11.6px; font-weight:600; color:{ACCENT}; }}
.mw-rule .x {{ font-size:13px; line-height:1.55; color:{INK}; margin-top:3px; }}
.mw-rule .s {{ font-size:11px; font-weight:600; color:{MUTED}; margin-top:4px; }}
.mw-evt {{ border-top:1px solid {DIVIDER}; padding:9px 2px; font-size:12.6px; line-height:1.55; color:{PROSE}; }}
.mw-evt .h {{ font-weight:800; color:{HEADING}; }}
.mw-evt .l {{ font-size:10.4px; font-weight:800; letter-spacing:.06em; text-transform:uppercase; color:{MUTED}; margin-right:6px; }}
.mw-inc {{ border:1px solid {BORDER}; border-radius:11px; padding:10px 13px; margin:0 0 8px 0; background:{SUBTLE}; }}
.mw-inc .h {{ font-size:12.8px; font-weight:800; color:{HEADING}; }}
.mw-inc .m {{ font-size:11px; font-weight:600; color:{MUTED}; font-family:'IBM Plex Mono', monospace; margin:2px 0 4px 0; }}
.mw-inc .r {{ font-size:12.6px; line-height:1.55; color:{PROSE}; }}
.mw-inc .r b {{ color:{HEADING}; }}
.mw-decided {{ font-size:10.8px; font-weight:800; border-radius:20px; padding:2px 9px; border:1px solid; white-space:nowrap; }}
.mw-decided.confirmed {{ color:#F39A92; background:#3A2026; border-color:#5B2E33; }}
.mw-decided.dismissed {{ color:#72DBAF; background:#163329; border-color:#225041; }}
.mw-decided.escalated {{ color:#ABB5EF; background:#1F2549; border-color:#353F72; }}
.mw-decided.open {{ color:{MUTED}; background:{RAISED}; border-color:{BORDER}; }}
.mw-banner {{ display:flex; gap:14px; align-items:flex-start; border:1px solid {BORDER}; border-radius:14px;
  padding:15px 18px; margin-bottom:16px; background:{SURFACE}; }}
.mw-banner .ic {{ width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  flex:0 0 auto; font-size:15px; font-weight:800; }}
.mw-banner .h {{ font-size:15.5px; font-weight:800; color:{HEADING}; letter-spacing:-.2px; }}
.mw-banner p {{ font-size:13px; font-weight:500; line-height:1.55; color:{PROSE}; margin:4px 0 0 0; }}
.mw-banner.anomaly {{ border-color:#5B2E33; }} .mw-banner.anomaly .ic {{ background:#3A2026; color:#F39A92; }}
.mw-banner.review {{ border-color:#5A4A2C; }} .mw-banner.review .ic {{ background:#3A3122; color:#EEC678; }}
.mw-banner.ok {{ border-color:#225041; }} .mw-banner.ok .ic {{ background:#163329; color:#72DBAF; }}
.mw-banner.info {{ border-color:{ACCENT_BORDER}; }} .mw-banner.info .ic {{ background:{ACCENT_TINT}; color:{ACCENT}; }}
.mw-kv {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 140px), 1fr)); gap:10px 18px; margin:4px 0 6px 0; }}
.mw-kv .k {{ font-size:10.2px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:{MUTED}; }}
.mw-kv .v {{ font-size:13px; font-weight:600; color:{HEADING}; font-family:'IBM Plex Mono', monospace; }}
.mw-msg {{ display:flex; gap:8px; align-items:flex-start; font-size:12.4px; font-weight:600; line-height:1.5;
  padding:8px 12px; border-radius:10px; margin:6px 0; }}
.mw-msg.error {{ background:#3A2026; color:#F39A92; }} .mw-msg.warn {{ background:#3A3122; color:#EEC678; }}
.mw-msg.info {{ background:{RAISED}; color:{SECONDARY}; }}
.mw-callout {{ display:flex; gap:9px; align-items:flex-start; padding:11px 14px; border-radius:12px; background:#2E2819;
  border:1px solid #5A4A2C; color:#EEC678; font-size:12.8px; font-weight:600; line-height:1.5; }}

/* ---------- legacy finding cards and donut (kept for the technical view) */
.mw-donutwrap {{ display:flex; align-items:center; gap:26px; flex-wrap:wrap; }}
.mw-donut {{ width:168px; height:168px; border-radius:50%; position:relative; flex:0 0 auto;
  -webkit-mask: radial-gradient(circle, transparent 56px, #000 57px); mask: radial-gradient(circle, transparent 56px, #000 57px); }}
.mw-donutc {{ position:absolute; width:168px; height:168px; display:flex; flex-direction:column; align-items:center;
  justify-content:center; top:0; left:0; }}
.mw-donutc .v {{ font-size:22px; font-weight:800; color:{HEADING}; }}
.mw-donutc .l {{ font-size:10.4px; font-weight:700; letter-spacing:.06em; text-transform:uppercase; color:{MUTED}; }}
.mw-legend {{ display:flex; flex-direction:column; gap:11px; }}
.mw-legend .it {{ display:flex; gap:9px; align-items:flex-start; }}
.mw-legend .sw {{ width:10px; height:10px; border-radius:3px; margin-top:4px; flex:0 0 auto; }}
.mw-legend .n {{ font-size:12.6px; font-weight:700; color:{HEADING}; }}
.mw-legend .c {{ font-size:11.2px; font-weight:600; color:{MUTED}; }}
.mw-bars {{ display:grid; grid-template-columns:repeat(6, minmax(0,1fr)); align-items:end; height:196px; gap:12px; }}
.mw-bar {{ display:flex; flex-direction:column; align-items:center; justify-content:flex-end; height:100%; gap:6px; min-width:0; }}
.mw-bar .v {{ font-size:12px; font-weight:800; color:{HEADING}; }}
.mw-bar .b {{ width:100%; border-radius:6px 6px 2px 2px; background:{BAR_GRADIENT}; }}
.mw-bar .l {{ font-size:9.8px; font-weight:700; color:{SECONDARY}; text-align:center; line-height:1.25; min-height:25px; }}

/* ---------- chat */
.mw-chat {{ max-width:820px; margin: 0 auto; }}
.mw-user {{ display:flex; justify-content:flex-end; margin: 18px 0; }}
.mw-user div {{ max-width:78%; padding:13px 16px; border-radius:14px 14px 4px 14px; background:{USER_BUBBLE};
  border:1px solid {BORDER}; font-size:14.5px; font-weight:500; line-height:1.6; white-space:pre-wrap; color:{INK}; }}
.mw-asshead {{ display:flex; align-items:center; gap:10px; margin-top:8px; }}
.mw-asshead .n {{ font-size:13px; font-weight:800; color:{HEADING}; }}
.mw-badge {{ border-radius:20px; padding:3px 8px; font-size:10.2px; font-weight:800; text-transform:uppercase; border:1px solid; }}
.mw-badge.doc {{ background:{ACCENT_TINT}; border-color:{ACCENT_BORDER}; color:{ACCENT}; }}
.mw-badge.ret {{ background:{RAISED}; border-color:{BORDER}; color:{SECONDARY}; }}
div[class*="st-key-amsg_"] {{ max-width:820px; margin: 0 auto; padding-left:39px; gap:10px; }}
div[class*="st-key-amsg_"] p, div[class*="st-key-amsg_"] li {{ font-size:14.6px; line-height:1.62; color:{PROSE}; }}
.mw-sources {{ border:1px solid {BORDER}; border-radius:13px; background:{SURFACE}; overflow:hidden; margin: 4px 0 6px 0; }}
.mw-sources summary {{ list-style:none; cursor:pointer; display:flex; align-items:center; gap:8px; padding:11px 14px;
  font-size:12.4px; font-weight:700; color:{PROSE}; }}
.mw-sources summary::-webkit-details-marker {{ display:none; }}
.mw-sources summary .x {{ margin-left:auto; font-size:11.5px; font-weight:700; color:{MUTED}; }}
.mw-sources details[open] summary .x::after {{ content:"Hide"; }}
.mw-sources details:not([open]) summary .x::after {{ content:"Show"; }}
.mw-src {{ display:flex; align-items:center; gap:12px; padding:12px 14px; border-top:1px solid {DIVIDER}; }}
.mw-src:hover {{ background:{ROW_HOVER}; }}
.mw-ext {{ width:30px; height:36px; border-radius:5px; background:{ACCENT_TINT}; border:1px solid {ACCENT_BORDER}; color:{ACCENT};
  font-size:8.5px; font-weight:800; display:flex; align-items:center; justify-content:center; flex:0 0 auto; }}
.mw-src .n {{ font-size:13.2px; font-weight:700; color:{HEADING}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.mw-src .m {{ font-size:11.4px; font-weight:600; color:{MUTED}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.mw-rel {{ display:flex; align-items:center; gap:8px; margin-left:auto; flex:0 0 auto; }}
.mw-rel .tr {{ width:64px; height:5px; border-radius:4px; background:{RAISED}; overflow:hidden; }}
.mw-rel .tr i {{ display:block; height:100%; border-radius:4px; }}
.mw-rel .p {{ font-size:11.2px; font-weight:800; color:{SECONDARY}; width:32px; text-align:right; }}
div[class*="st-key-sugg_"] button {{ width:100%; min-height:86px; justify-content:flex-start; align-items:flex-start;
  border:1px solid {BORDER}; border-radius:13px; background:{SURFACE}; padding:16px 17px; text-align:left; }}
div[class*="st-key-sugg_"] button:hover {{ border-color:{ACCENT}; }}
div[class*="st-key-sugg_"] button > div {{ justify-content:flex-start !important; width:100%; }}
div[class*="st-key-sugg_"] button p {{ font-size:13.6px; font-weight:600; line-height:1.45; color:{PROSE}; text-align:left;
  white-space:normal !important; overflow:visible !important; }}
[data-testid="stChatInput"] {{ border-radius:16px !important; border:1px solid {BORDER} !important; background:{SURFACE} !important; }}
[data-testid="stChatInput"] textarea {{ font-size:15px !important; color:{INK} !important; }}
[data-testid="stChatInputSubmitButton"] {{ background:{BRAND_GRADIENT} !important; border-radius:11px !important; color:white !important; }}
.mw-chatnote {{ text-align:center; font-size:10.8px; font-weight:600; color:{FAINT}; margin-top:8px; }}
.mw-welcome {{ max-width:820px; margin: 34px auto 0 auto; text-align:center; }}
.mw-welcome h1 {{ font-size:27px; font-weight:800; letter-spacing:-.6px; margin:0; padding:0; color:{HEADING}; }}
.mw-intro {{ font-size:14.5px; font-weight:500; line-height:1.55; color:{SECONDARY}; max-width:560px; margin:14px auto 24px auto; }}

/* ---------- prose pages (method, knowledge base) */
.mw-lead {{ font-size:14.4px; line-height:1.62; color:{PROSE}; max-width:820px; margin-bottom:14px; }}
.mw-tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 230px), 1fr)); gap:14px; margin:6px 0 4px 0; }}
.mw-tile {{ border:1px solid {BORDER}; border-radius:14px; padding:16px 17px; background:{SURFACE}; }}
.mw-tile .k {{ font-size:10.4px; font-weight:800; letter-spacing:.1em; text-transform:uppercase; color:{ACCENT}; }}
.mw-tile .h {{ font-size:14px; font-weight:800; color:{HEADING}; margin:6px 0 4px 0; }}
.mw-tile p {{ font-size:12.8px; font-weight:500; line-height:1.55; color:{SECONDARY}; margin:0; }}
</style>
"""


def apply_theme() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def status_pill(label: str | None) -> str:
    spec = STATUS.get(label or "not_analyzed", STATUS["not_analyzed"])
    return (f'<span class="mw-pill" style="color:{spec["text"]};background:{spec["bg"]};'
            f'border-color:{spec["border"]}">{spec["icon"]} {esc(spec["label"])}</span>')


def count_badge(count: int, key: str) -> str:
    """A small count next to a section title, in the verdict's colour."""
    spec = STATUS[key]
    return f'<span class="n" style="color:{spec["text"]};background:{spec["bg"]}">{count}</span>'


def kpi(label: str, value: str, sub: str = "", color: str | None = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return (f'<div class="mw-kpi"><div class="l">{esc(label)}</div><div class="v"{style}>{esc(value)}</div>'
            f'<div class="s">{esc(sub)}</div></div>')


def title_block(title: str, sub: str = "", lead: str = "") -> str:
    """The large page title of the original application (h1 + mono subtitle or lead sentence)."""
    return (f'<div class="mw-title"><h1>{esc(title)}</h1>'
            + (f'<div class="sub">{esc(sub)}</div>' if sub else "")
            + (f'<div class="lead">{esc(lead)}</div>' if lead else "") + "</div>")
