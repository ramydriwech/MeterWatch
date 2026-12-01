"""Turn a pipeline run directory into a compact, path-free view model, and render it."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from app import charts
from app.theme import STATUS, kpi, status_pill

LABELS = ("anomaly", "needs_review", "non_anomaly")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("title", "summary", "description", "reason", "rule", "content", "text"):
            if value.get(key):
                return str(value[key])
        return json.dumps(value, ensure_ascii=False)[:300]
    if isinstance(value, list):
        return "; ".join(_text(item) for item in value if item)
    return str(value)


def build_view_model(run_dir: str | Path, *, llm_label: str = "") -> dict[str, Any]:
    run = Path(run_dir)
    report = _read_json(run / "reports" / "detection_report.json")
    trace = _read_json(run / "orchestrator" / "orchestrator_run.json")
    dl_rows = {row.get("analysis_unit_id"): row for row in _read_jsonl(run / "dl" / "detection" / "dl_detection_results.jsonl")}
    events = {row["event_index"]: row for row in _read_jsonl(run / "shared" / "canonical_events.jsonl")}
    windows = {row["analysis_unit_id"]: row for row in _read_jsonl(run / "shared" / "analysis_units.jsonl")}

    threshold = None
    units = []
    for unit in report.get("all_units", []):
        unit_id = str(unit.get("unit_id"))
        unit_type = "log" if str(unit.get("unit_type", "")).upper() == "LOG" else "non_log"
        dl = dl_rows.get(unit_id) or {}
        score = (dl.get("score") or {}).get("reconstruction_error")
        decision = dl.get("decision") or {}
        threshold = threshold or decision.get("threshold")
        row = {
            "unit_id": unit_id,
            "unit_type": unit_type,
            "source": str(unit.get("source") or "").split("__", 1)[-1].replace("_", " "),
            "final_label": unit.get("final_label"),
            "confidence": unit.get("confidence"),
            "reason": _text(unit.get("reason_summary")),
            "candidates": [_text(c) for c in unit.get("anomaly_candidates") or [] if c],
            "evidence": _text(unit.get("evidence")),
            "evidence_refs": [_text(e) for e in unit.get("evidence_refs") or []][:8],
            "time": _text(unit.get("time")),
            "dl_score": score,
            "dl_is_anomaly": decision.get("is_anomaly"),
            "iterations": unit.get("iteration_count"),
        }
        if unit_type == "log" and unit.get("final_label") and unit_id in windows:
            row["events"] = [
                {
                    "timestamp": events[i].get("event_timestamp"),
                    "log": events[i].get("log_type"),
                    "event": f'{events[i].get("event_id")}: {events[i].get("event_name")}',
                }
                for i in windows[unit_id].get("event_indices", []) if i in events
            ]
        units.append(row)

    request = report.get("request") or {}
    result = trace.get("result") or {}
    return {
        "analysis_id": report.get("analysis_id"),
        "meter_id": request.get("meter") or result.get("meter_id"),
        "meter_type": request.get("meter_type"),
        "product": request.get("product"),
        "status": result.get("status"),
        "scope": result.get("scope") or {},
        "llm": llm_label,
        "dl_threshold": threshold,
        "summary": report.get("summary") or {},
        "units": units,
    }


# ------------------------------------------------------------------- rendering

def _display_labels(units: pd.DataFrame, threshold: float | None) -> pd.Series:
    """Final verdict, or for sequences left out by the DL triage: below the DL threshold / not analysed."""
    labels = units["final_label"].astype(object).where(units["final_label"].notna(), "not_analyzed")
    if threshold:
        below = labels.eq("not_analyzed") & units["dl_score"].notna() & (units["dl_score"] < threshold)
        labels = labels.mask(below, "dl_below")
    return labels


def _counts(labels: pd.Series) -> dict[str, int]:
    return {key: int((labels == key).sum()) for key in (*LABELS, "dl_below", "not_analyzed")}


def _unit_card(row: pd.Series) -> None:
    title = f'{row["unit_id"]} · {row["source"] or row["unit_type"]}'
    with st.expander(f'{STATUS.get(row["final_label"] or "not_analyzed", STATUS["not_analyzed"])["icon"]}  {title}',
                     expanded=row["final_label"] == "anomaly"):
        meta = [status_pill(row["final_label"])]
        if pd.notna(row.get("confidence")) and row.get("confidence") is not None:
            meta.append(f'<span class="mw-muted">confidence {float(row["confidence"]):.2f}</span>')
        if pd.notna(row.get("dl_score")) and row.get("dl_score") is not None:
            meta.append(f'<span class="mw-muted mono">DL error {float(row["dl_score"]):.3g}</span>')
        if row.get("iterations"):
            meta.append(f'<span class="mw-muted">{int(row["iterations"])} iteration(s)</span>')
        st.markdown(" &nbsp; ".join(meta), unsafe_allow_html=True)
        if row.get("reason"):
            st.markdown(f"**Why** — {row['reason']}")
        if row.get("candidates"):
            st.markdown("**Anomaly candidates**")
            for candidate in row["candidates"][:6]:
                st.markdown(f"- {candidate}")
        if row.get("evidence"):
            st.markdown(f'<div class="mw-evidence">{html.escape(row["evidence"][:1200])}</div>', unsafe_allow_html=True)
        if row.get("evidence_refs"):
            st.caption("Evidence: " + ", ".join(row["evidence_refs"]))
        events = row.get("events")
        if isinstance(events, list) and events:
            st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch", height=260)


def render_results(view: dict[str, Any], ground_truth: list[dict[str, Any]] | None = None) -> None:
    units = pd.DataFrame(view.get("units") or [])
    if units.empty:
        st.warning("This run produced no analysis unit.")
        return
    units["display_label"] = _display_labels(units, view.get("dl_threshold"))
    counts = _counts(units["display_label"])
    analysed = counts["anomaly"] + counts["needs_review"] + counts["non_anomaly"]
    logs = units[units["unit_type"] == "log"]

    cols = st.columns(4)
    cols[0].markdown(kpi("Anomalies", str(counts["anomaly"]), f"out of {analysed} analysed units"), unsafe_allow_html=True)
    cols[1].markdown(kpi("Needs review", str(counts["needs_review"]), "evidence insufficient or branches disagree"), unsafe_allow_html=True)
    cols[2].markdown(kpi("Sequences scored by DL", str(int(logs["dl_score"].notna().sum())),
                         f'{len(logs)} log sequences in the export'), unsafe_allow_html=True)
    cols[3].markdown(kpi("Run", (view.get("status") or "—").capitalize(), view.get("llm") or ""), unsafe_allow_html=True)

    st.markdown("#### Final verdicts")
    st.plotly_chart(charts.verdict_bar(counts), width="stretch", config={"displayModeBar": False})
    if counts["dl_below"]:
        st.caption(f'{counts["dl_below"]} sequence(s) were not sent to the LLM branch: their DL score is below '
                   "the threshold calibrated on healthy meters. The RAG branch only reports violations, never "
                   "normality, so borderline sequences it clears go to human review rather than to a guessed label.")

    if logs["dl_score"].notna().any():
        st.markdown("#### Deep-learning triage")
        st.caption("Reconstruction error of every 20-event sequence. The most anomalous ones were sent to the "
                   "RAG/LLM branch; their final verdict is shown by marker shape and colour.")
        st.plotly_chart(charts.dl_scores(logs, view.get("dl_threshold")), width="stretch",
                        config={"displayModeBar": False})

    st.markdown("#### Analysed units")
    flagged = units[units["final_label"].notna()].copy()
    order = {"anomaly": 0, "needs_review": 1, "non_anomaly": 2}
    flagged["_order"] = flagged["final_label"].map(order)
    for _, row in flagged.sort_values(["_order", "unit_id"]).iterrows():
        _unit_card(row)

    if ground_truth:
        st.markdown("#### Ground truth (injected anomalies)")
        st.dataframe(pd.DataFrame(ground_truth)[["scenario", "block", "start", "end", "description"]],
                     hide_index=True, width="stretch")

    st.download_button("Download results (JSON)", json.dumps(view, indent=2, ensure_ascii=False),
                       file_name=f'{view.get("analysis_id", "meterwatch")}_results.json', mime="application/json")
