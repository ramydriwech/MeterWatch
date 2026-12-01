"""Events & profiles of the current meter: event timeline, load-profile curves and the raw event table."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from app import charts
from app.data import events_frame, load_export, profile_blocks, profile_frame
from app.layout import current_meter, go, header, meter_label
from app.reference import catalogue
from app.results import units_frame


def _finding_windows(meter: dict) -> list[tuple[datetime, datetime, str]]:
    """Periods of the anomalies found by the analysis, to shade on the charts."""
    if not meter.get("analysis"):
        return []
    units = units_frame(meter["analysis"])
    windows = []
    for _, row in units[units["display_label"] == "anomaly"].iterrows():
        start = pd.to_datetime(row.get("start_time"), errors="coerce")
        end = pd.to_datetime(row.get("end_time"), errors="coerce")
        if pd.notna(start) and pd.notna(end):
            windows.append((start.to_pydatetime(), end.to_pydatetime(), "anomaly"))
    return windows


def _numeric_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c != "Clock" and not c.endswith("Status") and pd.api.types.is_numeric_dtype(frame[c])]


def render() -> None:
    meter = current_meter()
    if meter is None or not meter.get("file"):
        go("import")
        st.rerun()
    record = load_export(meter["file"])
    events = events_frame(record)
    windows = _finding_windows(meter)
    header("Events & profiles", subtitle=meter_label(meter))

    with st.container(key="card_timeline"):
        st.markdown("<h4>Event timeline</h4>", unsafe_allow_html=True)
        st.caption("One row per event log, one dot per event (hover for details)."
                   + (" Shaded bands: periods of the anomalies found by the analysis." if windows else ""))
        st.plotly_chart(charts.event_timeline(events, windows), width="stretch", config={"displayModeBar": False})
        if (events["timestamp"].dropna().dt.year < 2015).any():
            st.caption("Events stamped before 2015 carry an invalid meter clock and are left out of the chart; they are "
                       "listed in the table below.")

    blocks = profile_blocks(record)
    if blocks:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_profile"):
            st.markdown("<h4>Load profiles</h4>", unsafe_allow_html=True)
            names = list(blocks)
            default = next((i for i, name in enumerate(names) if "3" in name), 0)
            c1, c2 = st.columns([1, 1.6])
            block = c1.selectbox("Profile", names, index=default, key="profile_block")
            frame = profile_frame(record, block)
            numeric = _numeric_columns(frame)
            preferred = [c for c in numeric if "voltage" in c.lower()] or numeric[:1]
            columns = c2.multiselect("Values", numeric, default=preferred, key=f"profile_cols_{block}")
            if columns:
                st.plotly_chart(charts.profile_chart(frame, columns, windows), width="stretch",
                                config={"displayModeBar": False})
            st.caption(f"{len(frame)} records · from {frame['Clock'].min():%d %b %Y %H:%M} to "
                       f"{frame['Clock'].max():%d %b %Y %H:%M}. The AI checks load profiles in 20-record chunks "
                       "that you choose in the meter overview." if not frame.empty else "")

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.container(key="card_raw"):
        st.markdown("<h4>All events</h4>", unsafe_allow_html=True)
        c1, c2 = st.columns([1.4, 1])
        logs = sorted(events["log"].unique())
        chosen = c1.multiselect("Event logs", logs, default=logs, key="events_logs")
        query = c2.text_input("Search", placeholder="code or name, e.g. 46 or authentication", key="events_query")
        table = events[events["log"].isin(chosen)].copy()
        if query.strip():
            text = query.strip().lower()
            table = table[(table["code"] == text) | table["event"].str.lower().str.contains(text, regex=False)]
        names = catalogue()
        table["description"] = table["code"].map(lambda code: (names.get(code) or {}).get("description", ""))
        table["timestamp"] = table["timestamp"].dt.strftime("%d/%m/%Y %H:%M:%S")
        st.dataframe(table[["timestamp", "log", "code", "event", "description"]], hide_index=True, width="stretch",
                     height=360, column_config={"description": st.column_config.TextColumn(width="large")})
        st.caption(f"{len(table):,} of {len(events):,} events · descriptions from the event catalogue.")
