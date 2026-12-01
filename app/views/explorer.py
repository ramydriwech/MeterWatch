"""Browse a meter export: event logs, load profiles and the injected ground truth."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts
from app.data import (
    anomaly_windows,
    event_logs,
    events_frame,
    load_export,
    parse_export,
    profile_frame,
    sample_meters,
)
from app.layout import header
from app.theme import kpi


def render() -> None:
    header("Data explorer", subtitle="synthetic head-end exports · fictional VOLTA product line")

    meters = sample_meters()
    labels = [f"{meter.meter_id} · {meter.meter_type} — {meter.title}" for meter in meters] + ["Upload my own export…"]
    choice = st.selectbox("Meter export", labels, index=0, key="explore_meter")
    meter = next((m for m, label in zip(meters, labels) if label == choice), None)

    if meter is None:
        upload = st.file_uploader("Meter export (.json)", type=["json"], key="explore_file")
        if upload is None:
            st.info("Upload a JSON export with the same structure as the samples (event logs as `[timestamp, \"code:name\"]` pairs).")
            return
        try:
            record = parse_export(upload.getvalue())
        except ValueError as exc:
            st.error(f"Invalid export: {exc}")
            return
    else:
        record = load_export(str(meter.path))

    events = events_frame(record)
    windows = anomaly_windows(meter)
    logs = event_logs(record)
    span = events["timestamp"].dropna()
    st.markdown(
        '<div class="mw-kpis">'
        + kpi("Meter", str(record.get("COSEM Logical Device Name", "?")), str(record.get("MeterType", "")))
        + kpi("Events", f"{len(events):,}", f"{len(logs)} event logs")
        + kpi("Period", f"{(span.max() - span.min()).days if len(span) else 0} days",
              f"{span.min():%d %b} → {span.max():%d %b %Y}" if len(span) else "")
        + kpi("Injected anomalies", str(len(meter.anomalies)) if meter else "—",
              "ground truth" if meter else "unknown for uploads")
        + "</div>",
        unsafe_allow_html=True,
    )

    with st.container(key="card_timeline"):
        st.markdown("<h4>Event timeline</h4>", unsafe_allow_html=True)
        st.caption("One row per event log, one dot per event; shaded bands are the injected anomaly windows.")
        st.plotly_chart(charts.event_timeline(events, windows), width="stretch", config={"displayModeBar": False})
        if any(start.year < 2015 for start, _, _ in windows) or (events["timestamp"].dropna().dt.year < 2015).any():
            st.caption("Events stamped before 2015 carry an invalid clock (clock rollback) and fall outside the plotted range.")

    voltage = profile_frame(record, "Load Profile With Period 3")
    if not voltage.empty:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_voltage"):
            st.markdown("<h4>Voltage profile · Load Profile 3</h4>", unsafe_allow_html=True)
            st.plotly_chart(charts.voltage_profile(voltage, windows), width="stretch", config={"displayModeBar": False})

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.container(key="card_gt"):
        st.markdown("<h4>Ground truth</h4>", unsafe_allow_html=True)
        if meter and meter.anomalies:
            st.dataframe(pd.DataFrame(meter.anomalies)[["scenario", "block", "start", "end", "description", "rule_id"]],
                         hide_index=True, width="stretch")
        elif meter:
            st.caption("Healthy reference meter: no anomaly was injected.")
        else:
            st.caption("Unknown for uploaded exports.")
        with st.expander("Raw events"):
            log_filter = st.multiselect("Logs", sorted(logs), default=sorted(logs), key="explore_logs")
            st.dataframe(events[events["log"].isin(log_filter)], hide_index=True, width="stretch", height=320)
