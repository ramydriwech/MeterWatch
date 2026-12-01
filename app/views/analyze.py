"""Analyse a meter: replay a pre-computed run or execute the live pipeline."""

from __future__ import annotations

import time
import uuid
from pathlib import Path

import streamlit as st

from app.data import demo_runs, load_demo_run, parse_export, sample_meters
from app.results import build_view_model, render_results
from app.services import GROQ_MODELS, WORK_ROOT, resolve_llm, start_live_run

STEP_LABELS = {
    "Canonical_Event_Builder": "Canonical events",
    "Sequence_Builder": "Sequences",
    "RAG_Preprocessing": "Profile blocks",
    "DL_Preprocessing": "DL features",
    "DL_Detection": "DL scoring",
    "Sequence_Query_Builder": "Query builder",
    "Knowledge_Agent": "Knowledge Agent",
    "Hybrid_Detector": "Hybrid detector",
    "LLM_as_a_Judge": "LLM judge",
    "Fusion_Agent": "Fusion",
}
MAX_LIVE_RUNS_PER_SESSION = 3


def _replay() -> None:
    runs = demo_runs()
    meters = {meter.meter_id: meter for meter in sample_meters()}
    if not runs:
        st.info("No pre-computed run is shipped yet. Use the live mode.")
        return
    labels = {meters[name].label if name in meters else name: name for name in runs}
    choice = st.selectbox("Pre-computed analysis", list(labels))
    name = labels[choice]
    view = load_demo_run(str(runs[name]))
    meter = meters.get(name)
    st.caption(
        f'Recorded run · {view.get("llm") or "LLM"} · DL triage of all sequences, '
        f'{view.get("scope", {}).get("selected_logs", "?")} sent to the LLM branch.'
    )
    render_results(view, list(meter.anomalies) if meter else None)


def _live() -> None:
    with st.sidebar:
        st.markdown("### Live LLM")
        user_key = st.text_input("Groq API key (optional)", type="password",
                                 help="Free at console.groq.com. Used only for your session, never stored.")
        model = st.selectbox("Groq model", GROQ_MODELS, index=0)
    llm = resolve_llm(user_key, model)
    if not llm.available:
        st.warning("No LLM is configured. Paste a free Groq API key in the sidebar, or run the app locally with Ollama.")
        return
    st.caption(f"LLM: **{llm.label}**")

    meters = sample_meters()
    source = st.radio("Input", ["Sample meter", "Upload JSON"], horizontal=True)
    input_path: Path | None = None
    ground_truth = None
    if source == "Sample meter":
        meter = st.selectbox("Meter", meters, format_func=lambda m: m.label)
        input_path, ground_truth = meter.path, list(meter.anomalies)
    else:
        upload = st.file_uploader("Meter export (.json)", type=["json"])
        if upload is not None:
            try:
                record = parse_export(upload.getvalue())
            except ValueError as exc:
                st.error(f"Invalid export: {exc}")
                return
            meter_id = str(record.get("COSEM Logical Device Name") or f"TMP{uuid.uuid4().hex[:6]}")
            meter_type = str(record.get("MeterType") or "MX100")
            product = str(record.get("Product") or "VOLTA")
            target = WORK_ROOT / "uploads" / f"{meter_id}_{meter_type}_{product}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(upload.getvalue())
            input_path = target

    # The app owner's key is shared by every visitor and Groq's free tier has a daily
    # token quota (a full unit costs ~20-50k tokens): keep shared-key runs minimal.
    shared_key = llm.backend == "groq" and not (user_key or "").strip()
    max_runs = 1 if shared_key else MAX_LIVE_RUNS_PER_SESSION
    c1, c2 = st.columns(2)
    help_logs = "The DL model scores every sequence; the most anomalous ones are analysed by the LLM agents."
    if shared_key:
        max_logs, max_non_logs = 1, 1
        c1.metric("Log sequences sent to the LLM branch", max_logs, help=help_logs)
        c2.metric("Profile blocks analysed", max_non_logs)
        st.caption("Running on the demo's shared Groq key: one sequence, one run per session. "
                   "Paste your own free key in the sidebar to analyse more.")
    else:
        max_logs = c1.slider("Log sequences sent to the LLM branch", 1, 6, 2, help=help_logs)
        max_non_logs = c2.slider("Profile blocks analysed", 0, 4, 1)
        st.caption("Each analysed unit costs ~5 LLM calls; free Groq tiers are rate-limited, so keep limits small.")

    used = st.session_state.get("live_runs", 0)
    run_clicked = st.button("Run the pipeline", type="primary", disabled=input_path is None or used >= max_runs)
    if used >= max_runs:
        st.caption("Live-run limit reached for this session.")

    if run_clicked and input_path is not None:
        st.session_state["live_runs"] = used + 1
        run = start_live_run(input_path, llm, max_log_units=max_logs, max_non_log_units=max_non_logs)
        with st.status("Running the pipeline…", expanded=True) as status:
            seen: set[str] = set()
            started = time.time()
            while not run.finished():
                for row in run.progress():
                    tool = row.get("tool_name")
                    if row.get("status") == "success" and tool in STEP_LABELS:
                        key = f'{tool}:{row.get("unit_id") or ""}:{row.get("iteration") or ""}:{row.get("started_at")}'
                        if key not in seen:
                            seen.add(key)
                            st.write(f"✓ {STEP_LABELS[tool]}" + (f' · {row["unit_id"]}' if row.get("unit_id") else ""))
                status.update(label=f"Running the pipeline… {int(time.time() - started)} s")
                time.sleep(2)
            result = run.result() or {}
            ok = result.get("status") in {"completed", "partial"}
            status.update(label=f"Pipeline {result.get('status', 'failed')} in {int(time.time() - started)} s",
                          state="complete" if ok else "error", expanded=not ok)
            if not ok:
                st.code((result.get("error") or "")[-2500:] or run.log_path.read_text(encoding="utf-8", errors="replace")[-2500:])
        if ok:
            st.session_state["last_view"] = (build_view_model(run.run_dir, llm_label=llm.label), ground_truth)

    if st.session_state.get("last_view"):
        view, truth = st.session_state["last_view"]
        render_results(view, truth)


def render() -> None:
    st.title("Analyse a meter")
    mode = st.segmented_control("Mode", ["Replay a recorded run", "Live pipeline"], default="Replay a recorded run")
    if mode == "Live pipeline":
        _live()
    else:
        _replay()
