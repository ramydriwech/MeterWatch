"""New analysis: upload a meter export, check what it contains, then run the DL scan of every event sequence
(layout of the original application: centred source card, collapsible details, full-width action, progress bar)."""

from __future__ import annotations

import hashlib
import time

import pandas as pd
import streamlit as st

from app.components import progress_card
from app.data import example_meter, example_meters, inspect_export, parse_export
from app.layout import add_meter, go
from app.results import build_view_model
from app.services import WORK_ROOT, start_live_run
from app.theme import esc, icon, title_block

STEPS = ("Import the export", "DL scan of every sequence", "AI review of the unusual ones", "Your decision")
SCAN_TOOLS = ("Canonical_Event_Builder", "Sequence_Builder", "RAG_Preprocessing", "DL_Preprocessing", "DL_Detection",
              "Display_Results")

FORMAT_EXAMPLE = """{
  "COSEM Logical Device Name": "MTR1000000000103",
  "MeterType": "MX300",
  "Product": "VOLTA",
  "Date and Time": "26/01/2026 00:00:00",
  "App Fw Version": "02.14",
  "Standard Event Log": [["07/01/2026 08:08:14", "1:Power Down"], ...],
  "Fraud Event Log":    [["07/01/2026 12:06:20", "40:Terminal cover removed"], ...],
  "Load Profile With Period 3": [
    {"Clock": "2026-01-05T00:00:00", "Min voltage L1 (V)": 225.47, "Max voltage L1 (V)": 235.68}, ...
  ]
}"""


def _messages(warnings: list[tuple[str, str]]) -> None:
    for level, text in warnings:
        st.markdown(f'<div class="mw-msg {level}">{icon("warn" if level != "info" else "info", 14)}'
                    f"<span>{esc(text)}</span></div>", unsafe_allow_html=True)


def _blocks_table(blocks: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(blocks)
    for column in ("first", "last"):
        frame[column] = pd.to_datetime(frame[column], errors="coerce").dt.strftime("%d %b %Y %H:%M").fillna("—")
    return frame.rename(columns={"block": "Block", "kind": "Type", "records": "Records", "first": "First record",
                                 "last": "Last record"})


def _scan(upload_bytes: bytes, info: dict, slot) -> None:
    digest = hashlib.sha1(upload_bytes).hexdigest()[:8]
    meter_id = info["meter_id"] or f"UNKNOWN{digest}"
    # the orchestrator reads meter, type and product from the file name: <meter>_<type>_<product>.json
    target = WORK_ROOT / "uploads" / digest / f"{meter_id}_{info['meter_type'] or 'MX100'}_{info['product'] or 'VOLTA'}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(upload_bytes)
    run = start_live_run(target, None, max_log_units=0, max_non_log_units=0)  # DL only: no LLM, no key
    started = time.time()
    while not run.finished() and time.time() - started < 300:
        done = {row.get("tool_name") for row in run.progress() if row.get("record_type") == "completed"}
        current = next((tool for tool in SCAN_TOOLS if tool not in done), "Display_Results")
        share = sum(tool in done for tool in SCAN_TOOLS) / len(SCAN_TOOLS)
        slot.markdown(progress_card("Scanning", meter_id, share,
                                    f"Preparation · {current.replace('_', ' ')} · {time.time() - started:.0f} s",
                                    done), unsafe_allow_html=True)
        time.sleep(0.8)
    if not run.finished():
        run.process.kill()
    result = run.result() or {}
    if result.get("status") not in {"completed", "partial"}:
        slot.empty()
        st.error("The scan failed.")
        st.code((result.get("error") or run.log_path.read_text(encoding="utf-8", errors="replace"))[-2000:])
        return
    example = example_meter(meter_id)
    add_meter({
        "key": f"upl:{meter_id}:{digest}", "meter_id": meter_id, "meter_type": info["meter_type"],
        "product": info["product"], "file": str(target), "title": example.title if example else "",
        "truth": list(example.anomalies) if example else None, "example": False,
        "scan": build_view_model(run.run_dir), "analysis": None, "llm": "",
    })
    go("overview")
    st.rerun()


def render() -> None:
    _, center, _ = st.columns([0.55, 2.2, 0.55])
    with center:
        st.markdown(
            title_block("New analysis", lead="Upload the JSON export of one meter. A deep-learning model scans every "
                                             "event sequence in seconds; AI agents then review what looks unusual "
                                             "against the specification and the incident history.")
            + '<div class="mw-stepper" style="margin:-6px 0 18px 0">'
            + "".join(f"<span><b>{i}</b>{esc(step)}</span>" for i, step in enumerate(STEPS, start=1)) + "</div>",
            unsafe_allow_html=True,
        )
        with st.container(key="launcher"):
            st.markdown('<div class="mw-optlabel">Source · JSON export of the head-end system</div>',
                        unsafe_allow_html=True)
            upload = st.file_uploader("Meter export (.json)", type=["json"], key="import_file",
                                      label_visibility="collapsed")
            info = None
            if upload is not None:
                raw = upload.getvalue()
                try:
                    info = inspect_export(parse_export(raw))
                except ValueError as exc:
                    st.markdown(f'<div class="mw-msg error">{icon("warn", 14)}<span>Not a valid export: {esc(exc)}</span>'
                                "</div>", unsafe_allow_html=True)
                if info:
                    valid = "valid JSON" if info["ok"] else "cannot be analysed"
                    st.markdown(
                        f'<div class="mw-chipfile">{icon("file", 18, "#4FA3F0")}<div><div class="n">{esc(upload.name)}</div>'
                        f'<div class="m">{len(raw) / 2**20:.2f} MB · {valid} · {esc(info["meter_id"] or "no meter id")}'
                        f' · {esc(info["meter_type"])} · {info["events"]:,} events</div></div></div>',
                        unsafe_allow_html=True,
                    )
                    _messages([w for w in info["warnings"] if w[0] != "info"])
        if info:
            with st.expander("Content of the export", icon=":material/data_object:"):
                st.markdown(
                    '<div class="mw-kv">'
                    + "".join(f'<div><div class="k">{label}</div><div class="v">{esc(value or "—")}</div></div>'
                              for label, value in (("Meter", info["meter_id"]), ("Type", info["meter_type"]),
                                                   ("Product", info["product"]), ("Firmware", info["firmware"]),
                                                   ("Snapshot", info["snapshot"])))
                    + "</div>", unsafe_allow_html=True)
                st.dataframe(_blocks_table(info["blocks"]), hide_index=True, width="stretch")
                _messages([w for w in info["warnings"] if w[0] == "info"])

        st.markdown('<div style="height:8px"></div>', unsafe_allow_html=True)
        clicked = st.button("Scan this meter", icon=":material/radar:", key="cta_scan", width="stretch",
                            disabled=not (info and info["ok"]))
        st.markdown('<div class="mw-hint" style="margin-top:6px">The scan needs no API key and sends nothing to an '
                    "LLM. You choose what the AI reviews on the next screen.</div>", unsafe_allow_html=True)
        slot = st.empty()
        if clicked and info and info["ok"]:
            _scan(raw, info, slot)

        st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
        with st.expander("Expected file format and example files", icon=":material/description:"):
            st.markdown(
                "One JSON object per meter (or a list whose first element is the meter). Identification fields at the "
                "top level; **event logs** as lists of `[\"dd/mm/YYYY HH:MM:SS\", \"code:name\"]` pairs under keys "
                "ending with `Log`; **load profiles** as lists of records with a `Clock` column."
            )
            st.code(FORMAT_EXAMPLE, language="json")
            st.markdown("**Synthetic example exports** (fictional VOLTA product line), to try the workflow:")
            cols = st.columns(2)
            for index, meter in enumerate(example_meters()):
                if meter.path.is_file():
                    cols[index % 2].download_button(
                        f"{meter.meter_id} · {meter.title}", meter.path.read_bytes(), file_name=meter.path.name,
                        mime="application/json", icon=":material/download:", key=f"dl_example_{meter.meter_id}",
                        width="stretch",
                    )
            st.caption("The example meters carry anomalies injected on purpose; the results then show which ones the "
                       "analysis found. Ready-made analyses of them are in the sidebar.")

        st.markdown(
            f'<div style="text-align:center;margin-top:22px"><span class="mw-notice">{icon("lock", 14)} '
            "Public demo on synthetic data. Uploaded files stay in your session and are not stored.</span></div>",
            unsafe_allow_html=True,
        )
