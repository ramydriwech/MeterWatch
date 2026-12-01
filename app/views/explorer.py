"""Browse a meter export: event logs, load profiles and the injected ground truth."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts
from app.data import anomaly_windows, event_logs, events_frame, load_export, parse_export, profile_frame, sample_meters
from app.theme import kpi


def render() -> None:
    st.title("Data explorer")
    st.caption("Synthetic head-end exports of the fictional VOLTA product line, with labelled anomalies.")

    meters = sample_meters()
    labels = [meter.label for meter in meters] + ["Upload my own export…"]
    choice = st.selectbox("Meter export", labels, index=0)
    meter = next((m for m in meters if m.label == choice), None)

    if meter is None:
        upload = st.file_uploader("Meter export (.json)", type=["json"])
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

    cols = st.columns(4)
    cols[0].markdown(kpi("Meter", str(record.get("COSEM Logical Device Name", "?")), str(record.get("MeterType", ""))), unsafe_allow_html=True)
    cols[1].markdown(kpi("Events", f"{len(events):,}", f"{len(logs)} event logs"), unsafe_allow_html=True)
    span = events["timestamp"].dropna()
    cols[2].markdown(kpi("Period", f"{(span.max() - span.min()).days if len(span) else 0} days",
                         f"{span.min():%d %b} → {span.max():%d %b %Y}" if len(span) else ""), unsafe_allow_html=True)
    cols[3].markdown(kpi("Injected anomalies", str(len(meter.anomalies)) if meter else "—",
                         "ground truth" if meter else "unknown for uploads"), unsafe_allow_html=True)

    st.markdown("#### Event timeline")
    st.plotly_chart(charts.event_timeline(events, windows), width="stretch", config={"displayModeBar": False})
    if any(start.year < 2015 for start, _, _ in windows) or (events["timestamp"].dropna().dt.year < 2015).any():
        st.caption("Events stamped before 2015 carry an invalid clock (clock rollback) and fall outside the plotted range.")

    voltage = profile_frame(record, "Load Profile With Period 3")
    if not voltage.empty:
        st.markdown("#### Voltage profile (Load Profile 3)")
        st.plotly_chart(charts.voltage_profile(voltage, windows), width="stretch", config={"displayModeBar": False})

    if meter and meter.anomalies:
        st.markdown("#### Ground truth")
        st.dataframe(
            pd.DataFrame(meter.anomalies)[["scenario", "block", "start", "end", "description", "rule_id"]],
            hide_index=True, width="stretch",
        )
    elif meter:
        st.success("Healthy reference meter: no anomaly was injected.", icon="✅")

    with st.expander("Raw events"):
        log_filter = st.multiselect("Logs", sorted(logs), default=sorted(logs))
        st.dataframe(events[events["log"].isin(log_filter)], hide_index=True, width="stretch", height=320)
