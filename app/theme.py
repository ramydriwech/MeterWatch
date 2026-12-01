"""Visual identity of the MeterWatch app.

Design tokens follow the internship design handoff (light theme): Manrope / IBM Plex Mono,
blue→teal brand gradient, semantic verdict colours. The CSS turns Streamlit's default
layout into an application shell: fixed 284 px sidebar, 58 px view header, cards.
"""

from __future__ import annotations

import html

import streamlit as st

# ----------------------------------------------------------------------------- tokens
BRAND = "#0A6BEE"
ACCENT = "#0A7BE4"
ACCENT_TINT = "#EAF2FC"
ACCENT_BORDER = "#D3E4F7"
BRAND_GRADIENT = "linear-gradient(96deg, #0A6BEE 0%, #0FB6DE 55%, #12D3C4 100%)"
BAR_GRADIENT = "linear-gradient(180deg, #0A6BEE, #12D3C4)"

HEADING = "#0F2438"
INK = "#12283D"
STRONG = "#1B3550"
PROSE = "#22374C"
SECONDARY = "#5A6C80"
MUTED = "#7B8CA0"
COLUMN = "#93A3B6"
FAINT = "#A3B1C0"

SURFACE = "#FFFFFF"
SIDEBAR = "#F7F9FC"
SUBTLE = "#FBFCFE"
PAGE = "#F4F7FA"
ROW_HOVER = "#F5F8FC"
USER_BUBBLE = "#F1F5FA"
NAV_HOVER = "#EDF2F8"
NAV_ACTIVE = "#E9F1FB"
ROW_DIVIDER = "#F0F4F8"
DIVIDER = "#EBF0F5"
BORDER = "#E3E9F0"
INPUT_BORDER = "#DDE5EE"
DISABLED = "#C7D3E0"
GRID = BORDER

# Verdict colours: reserved for verdicts, always shipped with a label (and icon/count).
STATUS = {
    "anomaly": {"color": "#E0574F", "text": "#C43D3D", "bg": "#FDECEC", "border": "#F6D3D3",
                "label": "Anomaly", "plural": "Anomalies", "icon": "▲"},
    "needs_review": {"color": "#E8A33D", "text": "#B7791F", "bg": "#FEF6E7", "border": "#F2DFB8",
                     "label": "Needs review", "plural": "Needs review", "icon": "◆"},
    "non_anomaly": {"color": "#1BAF83", "text": "#127A5E", "bg": "#EAF7F3", "border": "#CBEBE1",
                    "label": "Normal", "plural": "Non-anomalies", "icon": "●"},
    # DL-only outcomes for sequences the triage did not send to the LLM branch.
    "dl_flagged": {"color": "#7A86C2", "text": "#4B5794", "bg": "#EFF1FA", "border": "#D8DCF0",
                   "label": "Flagged by DL", "plural": "Flagged by DL, not reviewed", "icon": "◇"},
    "dl_below": {"color": "#8CC7A1", "text": "#3F7D57", "bg": "#F1F9F4", "border": "#D6EEDD",
                 "label": "Below DL threshold", "plural": "Below DL threshold", "icon": "◦"},
    "not_analyzed": {"color": "#9FB1C2", "text": SECONDARY, "bg": PAGE, "border": BORDER,
                     "label": "Not analysed", "plural": "Not analysed", "icon": "○"},
}
SERIES = "#257DE0"  # single-series colour for line/strip charts

# ----------------------------------------------------------------------------- icons
_ICON_PATHS = {
    "analysis": '<path d="M3 3v16.5A1.5 1.5 0 0 0 4.5 21H21"/><path d="M7 15.5l3.6-4.4 2.7 2.2L17.5 7"/>'
                '<path d="M14.6 7h2.9v2.9"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v5"/><path d="M12 8h.01"/>',
    "warn": '<path d="M10.3 3.9 1.8 18a2 2 0 0 0 1.7 3h17a2 2 0 0 0 1.7-3L13.7 3.9a2 2 0 0 0-3.4 0z"/>'
            '<path d="M12 9v4"/><path d="M12 17h.01"/>',
    "github": '<path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.9a3.4 3.4 0 0 0-.9-2.6c3.1-.3 6.4-1.5 6.4-7A5.4 5.4 0 0 0 20 4.8'
              'a5 5 0 0 0-.1-3.8s-1.2-.3-3.9 1.5a13.4 13.4 0 0 0-7 0C6.3.7 5.1 1 5.1 1a5 5 0 0 0-.1 3.8A5.4 5.4 0 0 0 3.5'
              ' 8.5c0 5.4 3.3 6.6 6.4 7a3.4 3.4 0 0 0-.9 2.6V22"/>',
}


def icon(name: str, size: int = 15, color: str = "currentColor", stroke: float = 2.1) -> str:
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round" '
            f'style="flex:0 0 auto;vertical-align:middle">{_ICON_PATHS[name]}</svg>')


def brand_mark(size: int = 34) -> str:
    """MeterWatch mark: gradient tile with a monitoring pulse (no third-party logo)."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 34 34" style="flex:0 0 auto">'
        '<defs><linearGradient id="mwg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0A6BEE"/><stop offset=".55" stop-color="#0FB6DE"/>'
        '<stop offset="1" stop-color="#12D3C4"/></linearGradient></defs>'
        '<rect width="34" height="34" rx="10" fill="url(#mwg)"/>'
        '<path d="M6.5 18.5h5l2.6-6.5 4.2 11 2.8-7.2 1.6 2.7h4.8" fill="none" stroke="#fff" '
        'stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )


# ----------------------------------------------------------------------------- CSS
_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select, label {{
  font-family: 'Manrope', system-ui, sans-serif !important;
}}
.mono, code, pre {{ font-family: 'IBM Plex Mono', ui-monospace, monospace !important; }}
.stApp {{ background: {SURFACE}; color: {INK}; }}

/* ---------- Streamlit chrome */
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"],
#MainMenu, footer {{ display: none !important; }}
header[data-testid="stHeader"] {{ background: transparent; height: 0; }}
.block-container {{ padding: 0 28px 48px 28px !important; max-width: 1120px; }}
[data-testid="stMainBlockContainer"] {{ padding-top: 0 !important; }}
h1, h2, h3, h4 {{ color: {HEADING}; }}

/* ---------- sidebar shell */
section[data-testid="stSidebar"] {{
  width: 284px !important; min-width: 284px !important; max-width: 284px !important;
  background: {SIDEBAR}; border-right: 1px solid {BORDER};
}}
section[data-testid="stSidebar"] > div {{ padding-top: 0; }}
[data-testid="stSidebarUserContent"] {{ padding: 20px 14px 14px 14px; }}
[data-testid="stSidebarHeader"] {{ height: 0; padding: 0; }}
section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{ gap: 2px; }}
.mw-lockup {{ display:flex; align-items:center; gap:11px; padding: 2px 6px 16px 6px; }}
.mw-lockup .n {{ font-size:14.5px; font-weight:800; letter-spacing:-.2px; color:{HEADING}; line-height:1.2; }}
.mw-lockup .s {{ font-size:11px; font-weight:600; color:{MUTED}; }}
.mw-group {{ font-size:10.5px; font-weight:700; letter-spacing:.09em; text-transform:uppercase;
  color:{MUTED}; padding: 14px 10px 4px 10px; }}
.mw-sidefoot {{ border-top:1px solid {BORDER}; margin-top: 14px; padding: 12px 6px 0 6px; }}
.mw-profile {{ display:flex; align-items:center; gap:10px; padding:6px 4px; margin-top:6px; }}
.mw-profile a {{ color:{ACCENT} !important; text-decoration:none; }}
.mw-avatar {{ width:30px; height:30px; border-radius:50%; background:{BRAND_GRADIENT}; color:white;
  font-size:11.5px; font-weight:800; display:flex; align-items:center; justify-content:center; flex:0 0 auto; }}
.mw-profile .n {{ font-size:12.8px; font-weight:700; color:{HEADING}; }}
.mw-profile .r {{ font-size:10.8px; font-weight:600; color:{MUTED}; }}

/* sidebar buttons: nav items and history rows look like links */
section[data-testid="stSidebar"] .stButton button {{
  width:100%; justify-content:flex-start; border:none; background:transparent; color:#4A5D72;
  padding: 8px 10px; min-height: 0; border-radius:9px; font-size:12.9px; font-weight:700; box-shadow:none;
}}
section[data-testid="stSidebar"] .stButton button:hover {{ background:{NAV_HOVER}; color:{HEADING}; }}
section[data-testid="stSidebar"] .stButton button > div {{ justify-content:flex-start !important; width:100%; min-width:0; overflow:hidden; }}
section[data-testid="stSidebar"] [class*="st-key-grp_"] {{ gap:2px; }}
section[data-testid="stSidebar"] [class*="st-key-grp_"]::before {{ display:block; white-space:pre; font-size:10.5px;
  font-weight:700; letter-spacing:.09em; color:{MUTED}; padding: 12px 10px 4px 10px; line-height:1.55; }}
section[data-testid="stSidebar"] .st-key-grp_meter::before {{ color:{MUTED}; }}
.mw-curmeter {{ font-family:'IBM Plex Mono', monospace; font-size:11.4px; font-weight:600; color:{STRONG};
  padding: 0 10px 6px 10px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
section[data-testid="stSidebar"] [class*="st-key-cta_"] button > div {{ justify-content:center !important; }}
section[data-testid="stSidebar"] .stButton button p {{ font-size:12.9px; font-weight:700; text-align:left;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
section[data-testid="stSidebar"] .stButton button [data-testid="stMarkdownContainer"] {{ min-width:0; overflow:hidden; }}
section[data-testid="stSidebar"] [class*="st-key-navon_"] button,
section[data-testid="stSidebar"] [class*="st-key-histon_"] button {{ background:{NAV_ACTIVE}; color:{HEADING}; }}
section[data-testid="stSidebar"] [class*="st-key-hist"] button p {{
  font-family:'IBM Plex Mono', monospace !important; font-size:11.6px; font-weight:500;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap;
}}
section[data-testid="stSidebar"] [class*="st-key-hist"] button {{ color:{PROSE}; padding:7px 10px; }}

/* ---------- gradient primary buttons (keys start with "cta_") */
[class*="st-key-cta_"] button {{
  background:{BRAND_GRADIENT} !important; color:white !important; border:none !important;
  border-radius:10px !important; font-weight:700 !important; justify-content:center !important;
  box-shadow: 0 1px 2px rgba(10,107,238,.28); padding: 10px 16px !important;
}}
[class*="st-key-cta_"] button p {{ color:white !important; font-weight:700 !important; font-size:13.5px !important; }}
[class*="st-key-cta_"] button:hover {{ filter: brightness(1.06); }}
[class*="st-key-cta_"] button:disabled {{ background:{DISABLED} !important; box-shadow:none; filter:none; }}
[class*="st-key-ghost_"] button, [data-testid="stDownloadButton"] button {{
  border:1px solid {BORDER}; border-radius:9px; background:{SURFACE}; color:{SECONDARY};
  padding: 6px 12px; min-height:0;
}}
[class*="st-key-ghost_"] button p, [data-testid="stDownloadButton"] button p {{ font-size:12.4px; font-weight:700; }}

/* ---------- view header (58 px) */
.mw-header {{ display:flex; align-items:center; gap:12px; height:58px; border-bottom:1px solid {DIVIDER};
  margin: 0 -28px 22px -28px; padding: 0 28px; }}
.mw-header .t {{ font-size:14px; font-weight:700; color:{HEADING}; }}
.mw-header .sub {{ font-size:11.8px; color:{MUTED}; font-family:'IBM Plex Mono', monospace; overflow:hidden;
  text-overflow:ellipsis; white-space:nowrap; }}
.mw-okpill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px; border-radius:20px;
  font-size:10.5px; font-weight:700; background:#EAF7F3; border:1px solid #CBEBE1; color:#127A5E; }}
.mw-okpill i {{ width:6px; height:6px; border-radius:50%; background:#1BAF83; display:inline-block; }}
.mw-warnpill {{ display:inline-flex; align-items:center; gap:6px; padding:3px 9px; border-radius:20px;
  font-size:10.5px; font-weight:700; background:#FEF6E7; border:1px solid #F2DFB8; color:#B7791F; }}

/* ---------- welcome + launcher */
.mw-welcome {{ max-width:820px; margin: 34px auto 0 auto; text-align:center; }}
.mw-wordmark {{ font-size:40px; font-weight:800; letter-spacing:-1.2px; background:{BRAND_GRADIENT};
  -webkit-background-clip:text; background-clip:text; color:transparent; line-height:1.1; }}
.mw-welcome h1 {{ font-size:29px; font-weight:800; letter-spacing:-.7px; margin:22px 0 0 0; padding:0; color:{HEADING}; }}
.mw-intro {{ font-size:15px; font-weight:500; line-height:1.55; color:{SECONDARY}; max-width:540px; margin:18px auto 26px auto; }}
.mw-intro b {{ color:{HEADING}; }}
.mw-intro .q {{ font-size:17px; font-weight:700; color:{PROSE}; display:block; margin-bottom:12px; }}
.st-key-launcher {{ border:1px solid {BORDER}; border-radius:16px;
  background:{SURFACE}; box-shadow: 0 4px 18px rgba(15,36,56,.06); padding: 0 16px 14px 16px; gap: 12px; }}
.st-key-launcher [data-testid="stSegmentedControl"] {{ margin: 0 -16px; padding: 10px 12px;
  background:{SUBTLE}; border-bottom:1px solid {DIVIDER}; border-radius:16px 16px 0 0; }}
.st-key-launcher [data-testid="stSegmentedControl"] button {{ border:1px solid transparent !important;
  border-radius:9px !important; background:transparent; color:{SECONDARY}; font-weight:700; }}
.st-key-launcher [data-testid="stSegmentedControl"] button[aria-checked="true"],
.st-key-launcher [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {{
  background:{ACCENT_TINT} !important; color:{ACCENT} !important; border-color:{ACCENT_BORDER} !important; }}
.st-key-launcher label p {{ font-size:10.8px !important; font-weight:800 !important; letter-spacing:.08em;
  text-transform:uppercase; color:#26394E !important; }}
.st-key-launcher [data-baseweb="input"], .st-key-launcher [data-baseweb="select"] > div {{
  border-radius:10px !important; border-color:{INPUT_BORDER} !important; background:{SURFACE} !important; }}
.st-key-launcher input {{ font-family:'IBM Plex Mono', monospace !important; font-size:13px !important; }}
.st-key-launcher [data-testid="stFileUploaderDropzone"] {{ border:1.5px dashed {INPUT_BORDER}; border-radius:12px; background:{SUBTLE}; }}
.st-key-launcher [data-testid="stFileUploaderDropzone"]:hover {{ border-color:{ACCENT}; }}
.mw-divider {{ border-top:1px solid {DIVIDER}; margin: 2px -16px 0 -16px; }}
.mw-hint {{ font-size:11.4px; font-weight:600; color:{MUTED}; padding-top:10px; }}
.mw-meterinfo {{ font-size:12.4px; font-weight:600; color:{SECONDARY}; text-align:left; }}
.mw-meterinfo b {{ color:{STRONG}; }}
.mw-notice {{ display:inline-flex; align-items:center; gap:8px; font-size:11.8px; font-weight:600; color:{MUTED};
  background:{PAGE}; border-radius:10px; padding:9px 14px; }}

/* ---------- running card */
.mw-running {{ max-width:460px; margin: 60px auto; padding:26px; border:1px solid {BORDER}; border-radius:16px;
  background:{SURFACE}; box-shadow: 0 6px 24px rgba(15,36,56,.06); }}
.mw-running .t {{ font-size:16px; font-weight:800; color:{HEADING}; }}
.mw-running .s {{ font-size:11.8px; color:{MUTED}; margin:4px 0 18px 0; font-family:'IBM Plex Mono', monospace;
  overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.mw-step {{ display:flex; align-items:center; gap:10px; margin-bottom:11px; font-size:13px; }}
.mw-step i {{ width:8px; height:8px; border-radius:50%; display:inline-block; flex:0 0 auto; }}
.mw-step.done {{ color:{MUTED}; font-weight:600; }} .mw-step.done i {{ background:#1BAF83; }}
.mw-step.cur {{ color:{HEADING}; font-weight:700; }} .mw-step.cur i {{ background:{ACCENT}; animation: mwdot 1.1s infinite; }}
.mw-step.todo {{ color:{FAINT}; font-weight:600; }} .mw-step.todo i {{ background:{DISABLED}; }}
.mw-step .d {{ margin-left:auto; font-size:11px; color:{FAINT}; font-weight:600; }}
@keyframes mwdot {{ 0%,100% {{ transform:translateY(0); opacity:.35; }} 30% {{ transform:translateY(-4px); opacity:1; }} }}

/* ---------- dashboard */
.mw-meta {{ font-size:11.6px; font-weight:600; color:{MUTED}; margin-bottom:14px; }}
.mw-meta b {{ color:{STRONG}; }}
.mw-card {{ border:1px solid {BORDER}; border-radius:14px; background:{SURFACE}; padding:18px; height:100%; min-height:262px; }}
.mw-card h4 {{ font-size:13.4px; font-weight:800; color:{HEADING}; margin:0 0 14px 0; padding:0; }}
.mw-donutwrap {{ display:flex; align-items:center; gap:26px; flex-wrap:wrap; }}
.mw-donut {{ width:168px; height:168px; border-radius:50%; position:relative; flex:0 0 auto;
  -webkit-mask: radial-gradient(circle, transparent 56px, #000 57px); mask: radial-gradient(circle, transparent 56px, #000 57px); }}
.mw-donutc {{ position:absolute; width:168px; height:168px; display:flex; flex-direction:column; align-items:center;
  justify-content:center; top:0; left:0; }}
.mw-donutc .v {{ font-size:22px; font-weight:800; letter-spacing:-.6px; color:{HEADING}; }}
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
.mw-bar .l {{ font-size:9.8px; font-weight:700; color:{SECONDARY}; text-align:center; line-height:1.25;
  overflow-wrap:normal; word-break:normal; hyphens:none; min-height:25px; }}
.mw-empty {{ font-size:12.6px; font-weight:600; color:{MUTED}; padding: 60px 10px; text-align:center; }}
.mw-sect {{ display:flex; align-items:center; gap:9px; margin: 22px 0 10px 0; }}
.mw-sect .sw {{ width:9px; height:9px; border-radius:3px; }}
.mw-sect .t {{ font-size:13.4px; font-weight:800; color:{HEADING}; }}
.mw-sect .c {{ font-size:11.6px; font-weight:600; color:{MUTED}; }}
.mw-table {{ border:1px solid {BORDER}; border-radius:14px; background:{SURFACE}; overflow-x:auto; }}
.mw-table .in {{ min-width:1040px; }}
.mw-tr {{ display:grid; gap:12px; align-items:center; padding:12px 16px; border-bottom:1px solid {ROW_DIVIDER}; }}
.mw-tr:last-child {{ border-bottom:none; }}
.mw-tr:not(.h):hover {{ background:{ROW_HOVER}; }}
.mw-tr.h {{ padding:11px 16px; background:{SUBTLE}; border-bottom:1px solid {DIVIDER}; font-size:10px; font-weight:800;
  letter-spacing:.06em; text-transform:uppercase; color:{COLUMN}; }}
.mw-tr .mono {{ font-size:12.2px; font-weight:500; color:{SECONDARY}; }}
.mw-tr .id {{ color:{STRONG}; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
.mw-tr .ex {{ font-size:12.4px; font-weight:500; line-height:1.5; color:{PROSE}; text-wrap:pretty; }}
.mw-tr .cand {{ font-family:'IBM Plex Mono', monospace; font-size:11.4px; color:{SECONDARY}; word-break:break-word; }}
.mw-tr .cnt {{ font-size:12.2px; font-weight:800; color:{HEADING}; }}
.mw-tr .rng {{ font-family:'IBM Plex Mono', monospace; font-size:11.6px; color:{SECONDARY}; white-space:nowrap; }}
.mw-type {{ font-family:'IBM Plex Mono', monospace; font-size:10.6px; font-weight:600; border-radius:6px; padding:3px 8px;
  border:1px solid; display:inline-block; }}
.mw-type.log {{ background:{ACCENT_TINT}; border-color:{ACCENT_BORDER}; color:{ACCENT}; }}
.mw-type.nonlog {{ background:{PAGE}; border-color:{BORDER}; color:{SECONDARY}; }}
.mw-conf {{ display:flex; align-items:center; gap:8px; font-size:12.4px; font-weight:800; }}
.mw-conf .tr {{ width:52px; height:5px; border-radius:4px; background:{PAGE}; overflow:hidden; flex:0 0 auto; }}
.mw-conf .tr i {{ display:block; height:100%; border-radius:4px; }}
.mw-pill {{ display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:20px; font-size:10.4px;
  font-weight:800; text-transform:uppercase; letter-spacing:.02em; border:1px solid; white-space:nowrap; }}
.mw-note {{ display:flex; gap:8px; align-items:flex-start; font-size:11.8px; font-weight:600; color:{MUTED}; margin-top:10px; line-height:1.5; }}
div[class*="st-key-card_"] {{ border:1px solid {BORDER}; border-radius:14px; padding:16px 18px 8px 18px; background:{SURFACE}; }}
div[class*="st-key-card_"] h4 {{ font-size:13.4px; font-weight:800; color:{HEADING}; margin:0; padding:0; }}

/* ---------- chat */
.mw-chat {{ max-width:820px; margin: 0 auto; }}
.mw-user {{ display:flex; justify-content:flex-end; margin: 18px 0; }}
.mw-user div {{ max-width:78%; padding:13px 16px; border-radius:14px 14px 4px 14px; background:{USER_BUBBLE};
  border:1px solid {BORDER}; font-size:14.5px; font-weight:500; line-height:1.6; white-space:pre-wrap; color:{INK}; }}
.mw-asshead {{ display:flex; align-items:center; gap:10px; margin-top:8px; }}
.mw-asshead .n {{ font-size:13px; font-weight:800; color:{HEADING}; }}
.mw-badge {{ border-radius:20px; padding:3px 8px; font-size:10.2px; font-weight:800; text-transform:uppercase; border:1px solid; }}
.mw-badge.doc {{ background:{ACCENT_TINT}; border-color:{ACCENT_BORDER}; color:{ACCENT}; }}
.mw-badge.ret {{ background:{PAGE}; border-color:{BORDER}; color:{SECONDARY}; }}
div[class*="st-key-amsg_"] {{ max-width:820px; margin: 0 auto; padding-left:39px; gap:10px; }}
div[class*="st-key-amsg_"] p, div[class*="st-key-amsg_"] li {{ font-size:14.6px; line-height:1.62; color:{PROSE}; }}
.mw-sources {{ border:1px solid {BORDER}; border-radius:13px; background:{SUBTLE}; overflow:hidden; margin: 4px 0 6px 0; }}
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
.mw-rel .tr {{ width:64px; height:5px; border-radius:4px; background:{PAGE}; overflow:hidden; }}
.mw-rel .tr i {{ display:block; height:100%; border-radius:4px; }}
.mw-rel .p {{ font-size:11.2px; font-weight:800; color:{SECONDARY}; width:32px; text-align:right; }}
.mw-callout {{ display:flex; gap:9px; align-items:flex-start; padding:11px 14px; border-radius:12px; background:#FEFAF0;
  border:1px solid #F2DFB8; color:#7A5A16; font-size:12.8px; font-weight:600; line-height:1.5; }}
.mw-suggest button {{ text-align:left; }}
div[class*="st-key-sugg_"] button {{ width:100%; min-height:86px; justify-content:flex-start; align-items:flex-start;
  border:1px solid {BORDER}; border-radius:13px; background:{SUBTLE}; padding:16px 17px; text-align:left; }}
div[class*="st-key-sugg_"] button:hover {{ border-color:{ACCENT}; box-shadow:0 4px 14px rgba(10,107,238,.07); }}
div[class*="st-key-sugg_"] button > div {{ justify-content:flex-start !important; width:100%; }}
div[class*="st-key-sugg_"] button p {{ font-size:13.6px; font-weight:600; line-height:1.45; color:{PROSE}; text-align:left;
  white-space:normal !important; overflow:visible !important; }}
[data-testid="stChatInput"] {{ border-radius:16px !important; border:1px solid {BORDER} !important;
  box-shadow:0 4px 18px rgba(15,36,56,.06); background:{SURFACE} !important; }}
[data-testid="stChatInput"] textarea {{ font-size:15px !important; }}
[data-testid="stChatInputSubmitButton"] {{ background:{BRAND_GRADIENT} !important; border-radius:11px !important; color:white !important; }}
.mw-chatnote {{ text-align:center; font-size:10.8px; font-weight:600; color:{FAINT}; margin-top:8px; }}

/* ---------- prose pages (explorer, how it works, knowledge base) */
.mw-page {{ max-width:1040px; }}
.mw-lead {{ font-size:14.6px; line-height:1.62; color:{PROSE}; max-width:760px; margin-bottom:14px; }}
.mw-tiles {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 230px), 1fr)); gap:14px; margin:6px 0 4px 0; }}
.mw-tile {{ border:1px solid {BORDER}; border-radius:14px; padding:16px 17px; background:{SUBTLE}; }}
.mw-tile .k {{ font-size:10.5px; font-weight:800; letter-spacing:.09em; text-transform:uppercase; color:{ACCENT}; }}
.mw-tile .h {{ font-size:14px; font-weight:800; color:{HEADING}; margin:6px 0 4px 0; }}
.mw-tile p {{ font-size:12.8px; font-weight:500; line-height:1.55; color:{SECONDARY}; margin:0; }}
.mw-kpis {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 160px), 1fr)); gap:14px; margin-bottom:16px; }}
.mw-kpi {{ border:1px solid {BORDER}; border-radius:14px; padding:14px 16px; background:{SURFACE}; }}
.mw-kpi .l {{ font-size:10.5px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:{MUTED}; }}
.mw-kpi .v {{ font-size:24px; font-weight:800; letter-spacing:-.5px; color:{HEADING}; margin-top:2px; }}
.mw-kpi .s {{ font-size:11.4px; font-weight:600; color:{MUTED}; }}

/* ---------- refonte: banners, steps, findings, references */
.mw-banner {{ display:flex; gap:14px; align-items:flex-start; border:1px solid {BORDER}; border-radius:14px;
  padding:16px 18px; margin-bottom:16px; background:{SUBTLE}; }}
.mw-banner .ic {{ width:34px; height:34px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  flex:0 0 auto; font-size:16px; font-weight:800; }}
.mw-banner .h {{ font-size:16px; font-weight:800; color:{HEADING}; letter-spacing:-.2px; }}
.mw-banner p {{ font-size:13px; font-weight:500; line-height:1.55; color:{PROSE}; margin:4px 0 0 0; }}
.mw-banner.anomaly {{ background:#FFF8F7; border-color:#F6D3D3; }} .mw-banner.anomaly .ic {{ background:#FDECEC; color:#C43D3D; }}
.mw-banner.review {{ background:#FFFBF2; border-color:#F2DFB8; }} .mw-banner.review .ic {{ background:#FEF6E7; color:#B7791F; }}
.mw-banner.ok {{ background:#F6FBF9; border-color:#CBEBE1; }} .mw-banner.ok .ic {{ background:#EAF7F3; color:#127A5E; }}
.mw-banner.info {{ background:{SUBTLE}; border-color:{ACCENT_BORDER}; }} .mw-banner.info .ic {{ background:{ACCENT_TINT}; color:{ACCENT}; }}
.mw-steps {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 210px), 1fr)); gap:12px; margin:8px 0 18px 0; }}
.mw-stepc {{ border:1px solid {BORDER}; border-radius:14px; padding:14px 16px; background:{SURFACE}; }}
.mw-stepc .n {{ width:24px; height:24px; border-radius:50%; background:{BRAND_GRADIENT}; color:white; font-size:12px;
  font-weight:800; display:inline-flex; align-items:center; justify-content:center; margin-right:8px; }}
.mw-stepc .h {{ font-size:13.6px; font-weight:800; color:{HEADING}; display:flex; align-items:center; }}
.mw-stepc p {{ font-size:12.4px; line-height:1.55; color:{SECONDARY}; margin:8px 0 0 0; }}
.mw-kv {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(min(100%, 150px), 1fr)); gap:10px 18px; margin:4px 0 12px 0; }}
.mw-kv .k {{ font-size:10.4px; font-weight:800; letter-spacing:.08em; text-transform:uppercase; color:{MUTED}; }}
.mw-kv .v {{ font-size:13.4px; font-weight:700; color:{HEADING}; font-family:'IBM Plex Mono', monospace; }}
.mw-msg {{ display:flex; gap:8px; align-items:flex-start; font-size:12.6px; font-weight:600; line-height:1.5;
  padding:8px 12px; border-radius:10px; margin:6px 0; }}
.mw-msg.error {{ background:#FDECEC; color:#A33232; }} .mw-msg.warn {{ background:#FEF6E7; color:#8A5B14; }}
.mw-msg.info {{ background:{PAGE}; color:{SECONDARY}; }}
div[class*="st-key-find_"] {{ border:1px solid {BORDER}; border-radius:14px; padding:16px 18px 10px 18px;
  background:{SURFACE}; border-left-width:4px; }}
div[class*="st-key-find_a_"] {{ border-left-color:{STATUS["anomaly"]["color"]}; }}
div[class*="st-key-find_r_"] {{ border-left-color:{STATUS["needs_review"]["color"]}; }}
.mw-ftitle {{ display:flex; align-items:center; gap:10px; flex-wrap:wrap; }}
.mw-ftitle .t {{ font-size:15px; font-weight:800; color:{HEADING}; letter-spacing:-.2px; }}
.mw-chips {{ display:flex; gap:6px; flex-wrap:wrap; margin:8px 0 2px 0; }}
.mw-chip {{ background:{PAGE}; border-radius:8px; padding:3px 9px; font-size:11.4px; font-weight:700; color:{SECONDARY}; }}
.mw-chip b {{ color:{STRONG}; }}
.mw-why {{ font-size:13.2px; line-height:1.6; color:{PROSE}; margin:8px 0 4px 0; }}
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
.mw-decided {{ font-size:11px; font-weight:800; border-radius:20px; padding:3px 10px; margin-left:auto; border:1px solid; }}
.mw-decided.confirmed {{ color:#C43D3D; background:#FDECEC; border-color:#F6D3D3; }}
.mw-decided.dismissed {{ color:#127A5E; background:#EAF7F3; border-color:#CBEBE1; }}
.mw-decided.escalated {{ color:#4B5794; background:#EFF1FA; border-color:#D8DCF0; }}
.mw-decided.open {{ color:{MUTED}; background:{PAGE}; border-color:{BORDER}; }}
[data-testid="stTabs"] button p {{ font-size:12.6px; font-weight:700; }}
[data-testid="stExpander"] details {{ border-radius:12px; border-color:{BORDER}; }}
[data-testid="stExpander"] summary p {{ font-size:13px; font-weight:700; color:{HEADING}; }}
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


def view_header(title: str, subtitle: str = "", pill: str = "") -> None:
    """The 58 px header that starts every view (title left; actions go in Streamlit columns)."""
    st.markdown(
        f'<div class="mw-header"><span class="t">{esc(title)}</span>{pill}'
        f'<span class="sub">{esc(subtitle)}</span></div>',
        unsafe_allow_html=True,
    )


def kpi(label: str, value: str, sub: str = "") -> str:
    return (f'<div class="mw-kpi"><div class="l">{esc(label)}</div><div class="v">{esc(value)}</div>'
            f'<div class="s">{esc(sub)}</div></div>')
