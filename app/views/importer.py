"""Import: upload a meter export, check what it contains, then run the DL scan of every event sequence."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from app.data import example_meter, example_meters, inspect_export, parse_export
from app.layout import add_meter, go, header
from app.results import build_view_model
from app.services import WORK_ROOT, run_dl_scan
from app.theme import esc, icon

STEPS = (
    ("Import", "Upload the JSON export of one meter from your head-end system: event logs and load profiles."),
    ("Scan", "A deep-learning model scores every 20-event sequence in seconds and flags the unusual ones. "
             "No API key needed."),
    ("Review with AI", "LLM agents check the most unusual sequences against the specification and past incidents, "
                       "and explain every verdict."),
    ("Decide", "For each finding: confirm, dismiss or escalate, with your note. Export the decision report."),
)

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


def _steps() -> str:
    return '<div class="mw-steps">' + "".join(
        f'<div class="mw-stepc"><div class="h"><span class="n">{index}</span>{esc(title)}</div><p>{esc(text)}</p></div>'
        for index, (title, text) in enumerate(STEPS, start=1)
    ) + "</div>"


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


def _scan(upload_bytes: bytes, info: dict) -> None:
    digest = hashlib.sha1(upload_bytes).hexdigest()[:8]
    meter_id = info["meter_id"] or f"UNKNOWN{digest}"
    # the orchestrator reads meter, type and product from the file name: <meter>_<type>_<product>.json
    target = WORK_ROOT / "uploads" / digest / f"{meter_id}_{info['meter_type'] or 'MX100'}_{info['product'] or 'VOLTA'}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(upload_bytes)
    with st.status("Scanning every event sequence with the deep-learning model…", expanded=True) as status:
        st.write("Building canonical events and 20-event sequences, then scoring them.")
        run = run_dl_scan(target)
        result = run.result() or {}
        if result.get("status") not in {"completed", "partial"}:
            status.update(label="The scan failed", state="error")
            st.code((result.get("error") or run.log_path.read_text(encoding="utf-8", errors="replace"))[-2000:])
            return
        status.update(label="Scan complete", state="complete")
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
    header("Import meter data", subtitle="one meter export per analysis · JSON")
    st.markdown(
        '<div class="mw-lead" style="max-width:820px">MeterWatch helps you analyse the event logs and load profiles '
        "of a smart meter: it finds the unusual periods, checks them against the product specification and the "
        "incident history, and lets you record a decision for each finding.</div>" + _steps(),
        unsafe_allow_html=True,
    )

    with st.container(key="launcher"):
        upload = st.file_uploader("Meter export (.json)", type=["json"], key="import_file",
                                  help="Head-end export of one meter. See the expected format below.")
        if upload is None:
            st.markdown('<div class="mw-hint" style="padding-bottom:4px">Drop a JSON export to check its content. '
                        "Nothing is sent to an LLM at this stage.</div>", unsafe_allow_html=True)
        else:
            raw = upload.getvalue()
            try:
                record = parse_export(raw)
            except ValueError as exc:
                st.markdown(f'<div class="mw-msg error">{icon("warn", 14)}<span>Not a valid export: {esc(exc)}</span></div>',
                            unsafe_allow_html=True)
                return
            info = inspect_export(record)
            st.markdown(
                '<div class="mw-kv">'
                + "".join(f'<div><div class="k">{label}</div><div class="v">{esc(value or "—")}</div></div>'
                          for label, value in (("Meter", info["meter_id"]), ("Type", info["meter_type"]),
                                               ("Product", info["product"]), ("Firmware", info["firmware"]),
                                               ("Snapshot", info["snapshot"]), ("Events", f'{info["events"]:,}')))
                + "</div>",
                unsafe_allow_html=True,
            )
            st.dataframe(_blocks_table(info["blocks"]), hide_index=True, width="stretch")
            _messages(info["warnings"])
            left, right = st.columns([3, 1.2], vertical_alignment="center")
            left.markdown('<div class="mw-hint">Next: the DL model scores every sequence (a few seconds). You then '
                          "choose which ones the AI reviews.</div>", unsafe_allow_html=True)
            if right.button("Scan this meter", icon=":material/radar:", key="cta_scan", width="stretch",
                            disabled=not info["ok"]):
                _scan(raw, info)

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
        st.caption("The example meters carry anomalies injected on purpose; the report then shows which ones the "
                   "analysis found. Ready-made analyses of them are listed in the sidebar.")

    st.markdown(
        f'<div style="text-align:center;margin-top:22px"><span class="mw-notice">{icon("lock", 14)} '
        "Public demo on synthetic data. Uploaded files stay in your session and are not stored.</span></div>",
        unsafe_allow_html=True,
    )
