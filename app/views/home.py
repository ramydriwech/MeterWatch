"""Welcome screen with the analysis launcher (sample meter or uploaded JSON + unit limits)."""

from __future__ import annotations

import uuid

import streamlit as st

from app.data import demo_runs, parse_export, sample_meters
from app.layout import current_llm, go, header, open_recorded
from app.services import WORK_ROOT
from app.theme import esc, icon

MAX_LIVE_RUNS_PER_SESSION = 3
SCENARIO_NAMES = {
    "MTR1000000000101": "Unstable supply",
    "MTR1000000000102": "Firmware and clock faults",
    "MTR1000000000103": "Tampering and intrusion",
    "MTR1000000000104": "Healthy reference",
}


def _pill(llm, shared: bool) -> str:
    if not llm.available:
        return '<span class="mw-warnpill">Replay only · no LLM configured</span>'
    suffix = " · demo key" if shared else ""
    return f'<span class="mw-okpill"><i></i>{esc(llm.label)}{esc(suffix)}</span>'


def render() -> None:
    state = st.session_state
    llm, shared = current_llm()
    header("New analysis", pill=_pill(llm, shared))

    st.markdown(
        '<div class="mw-welcome"><div class="mw-wordmark">MeterWatch AI</div>'
        "<h1>Welcome — let's check a meter</h1>"
        '<div class="mw-intro"><span class="q">✨ Want to check a smart meter?</span>'
        "Pick one of the <b>synthetic sample meters</b> and its period of logs,<br>"
        "or <b>upload your JSON export directly</b> for a quick analysis.</div></div>",
        unsafe_allow_html=True,
    )

    meters = sample_meters()
    recorded = demo_runs()
    with st.container(key="launcher"):
        mode = st.segmented_control(
            "Input", [":material/speed: Sample meter", ":material/upload: Upload JSON file"],
            default=":material/speed: Sample meter", key="launch_mode", label_visibility="collapsed",
        ) or ":material/speed: Sample meter"
        file_mode = "Upload" in mode

        meter = None
        upload_path = None
        replay = False
        if not file_mode:
            c1, c2, c3 = st.columns([1.5, 1, 1])
            meter = c1.selectbox("Meter ID", meters, format_func=lambda m: m.meter_id, key="launch_meter")
            c2.text_input("Meter type", value=f"{meter.meter_type} · VOLTA", disabled=True, key=f"type_{meter.meter_id}")
            c3.text_input("Scenario", value=SCENARIO_NAMES.get(meter.meter_id, meter.title), disabled=True,
                          key=f"scen_{meter.meter_id}")
            if meter.meter_id in recorded:
                replay = st.toggle("Open the recorded analysis (instant, no LLM call)",
                                   value=not llm.available, key=f"replay_{meter.meter_id}")
        else:
            upload = st.file_uploader("Meter export (.json)", type=["json"], key="launch_file",
                                      help="Head-end export with event logs as [timestamp, \"code:name\"] pairs.")
            if upload is not None:
                try:
                    record = parse_export(upload.getvalue())
                    meter_id = str(record.get("COSEM Logical Device Name") or f"TMP{uuid.uuid4().hex[:6]}")
                    target = WORK_ROOT / "uploads" / f"{meter_id}_{record.get('MeterType') or 'MX100'}_{record.get('Product') or 'VOLTA'}.json"
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(upload.getvalue())
                    upload_path = target
                except ValueError as exc:
                    st.error(f"Invalid export: {exc}")

        st.markdown('<div class="mw-divider"></div>', unsafe_allow_html=True)
        l1, l2 = st.columns(2)
        capped = shared and not replay
        max_logs = l1.number_input("Max log units", min_value=0, max_value=1 if capped else 6,
                                   value=1 if capped else 2, step=1, disabled=replay or capped, key=f"maxlog_{capped}",
                                   help="The DL model scores every sequence; the K most anomalous go to the LLM agents.")
        max_non_logs = l2.number_input("Max non log units", min_value=0, max_value=1 if capped else 4, value=1, step=1,
                                       disabled=replay or capped, key=f"maxnon_{capped}",
                                       help="Load-profile / register blocks analysed by the RAG branch.")

        runs_left = (1 if shared else MAX_LIVE_RUNS_PER_SESSION) - state.live_runs
        label = meter.path.stem if meter else (upload_path.stem if upload_path else "")
        if replay:
            hint, ready = f"Ready — recorded analysis of {meter.meter_id}, opens instantly.", True
        elif not file_mode and not llm.available and meter.meter_id not in recorded:
            hint, ready = "Add a Groq API key in Settings (sidebar) to run the live pipeline.", False
        elif file_mode and upload_path is None:
            hint, ready = "Attach a JSON file to run an analysis.", False
        elif not llm.available:
            hint, ready = "Add a Groq API key in Settings (sidebar) to run the live pipeline.", False
        elif max_logs == 0 and max_non_logs == 0:
            hint, ready = "Set at least one unit limit to run an analysis.", False
        elif runs_left <= 0:
            hint, ready = "Live-run limit reached for this session — open a recorded analysis instead.", False
        else:
            cap = " · demo key: 1 unit, 1 run per session" if shared else ""
            hint, ready = f"Ready — {label} · live pipeline on {llm.label}{cap}.", True

        a1, a2 = st.columns([3.2, 1], vertical_alignment="center")
        a1.markdown(f'<div class="mw-hint">{esc(hint)}</div>', unsafe_allow_html=True)
        if a2.button("Run analysis", icon=":material/monitoring:", key="cta_run", disabled=not ready, width="stretch"):
            if replay:
                open_recorded(meter.meter_id)
            else:
                state.live_runs += 1
                state.pending_run = {
                    "input": str(meter.path if meter else upload_path), "label": label,
                    "truth": list(meter.anomalies) if meter else None,
                    "max_logs": int(max_logs), "max_non_logs": int(max_non_logs),
                }
                go("running")
            st.rerun()

    st.markdown(
        f'<div style="text-align:center;margin-top:30px"><span class="mw-notice">{icon("lock", 14)} '
        "All data in this demo is synthetic — fictional VOLTA product line. Uploads stay in your session.</span></div>",
        unsafe_allow_html=True,
    )
