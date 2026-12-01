"""Meter overview: what the export contains, what the DL scan flagged, and the launcher of the AI review."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app import charts
from app.data import event_logs, events_frame, load_export, profile_blocks, profile_frame
from app.layout import current_llm, current_meter, go, header, meter_label
from app.results import dominant_events, units_frame, verdict_counts
from app.theme import STATUS, esc, kpi

MAX_LIVE_RUNS_PER_SESSION = 3


def _period(events: pd.DataFrame) -> tuple[str, str]:
    stamps = events["timestamp"].dropna()
    stamps = stamps[stamps.dt.year >= 2015]
    if stamps.empty:
        return "—", ""
    return f"{(stamps.max() - stamps.min()).days} days", f"{stamps.min():%d %b} → {stamps.max():%d %b %Y}"


def _banner(kind: str, mark: str, title: str, text: str) -> str:
    return f'<div class="mw-banner {kind}"><div class="ic">{mark}</div><div><div class="h">{title}</div><p>{text}</p></div></div>'


def _status(meter: dict, units: pd.DataFrame) -> None:
    logs = units[units["unit_type"] == "log"]
    if meter.get("analysis"):
        counts = verdict_counts(units)
        if counts["anomaly"]:
            kind, mark, title = "anomaly", "▲", f'{counts["anomaly"]} anomal{"y" if counts["anomaly"] == 1 else "ies"} to act on'
        elif counts["needs_review"]:
            kind, mark, title = "review", "◆", f'{counts["needs_review"]} finding(s) need your review'
        else:
            kind, mark, title = "ok", "●", "No anomaly in the reviewed scope"
        st.markdown(_banner(kind, mark, esc(title),
                            f'AI review done: {counts["anomaly"]} anomalies, {counts["needs_review"]} to review, '
                            f'{counts["non_anomaly"]} checked normal. Open the report to see the evidence and record '
                            "your decisions."), unsafe_allow_html=True)
        if st.button("Open the analysis report", icon=":material/fact_check:", key="cta_report"):
            go("report")
            st.rerun()
        return

    flagged = int((logs["display_label"] == "dl_flagged").sum())
    if flagged:
        st.markdown(_banner(
            "review", "◇", f"The DL model flagged {flagged} of {len(logs)} event sequences as unusual",
            "Unusual means the sequence does not look like the event patterns of healthy meters (reconstruction error "
            "above the threshold calibrated on 30 healthy meters). It does not say what is wrong: the AI review checks "
            "the most unusual ones against the specification and past incidents."), unsafe_allow_html=True)
    else:
        st.markdown(_banner(
            "ok", "●", f"All {len(logs)} event sequences look like healthy-meter patterns",
            "No sequence is above the DL threshold. Load profiles are not scored by the DL model: you can still ask the "
            "AI to check selected load-profile periods."), unsafe_allow_html=True)


def _launcher(meter: dict, units: pd.DataFrame) -> None:
    state = st.session_state
    llm, shared = current_llm()
    logs = units[units["unit_type"] == "log"]
    flagged = int((logs["display_label"] == "dl_flagged").sum())
    chunks = units[units["unit_type"] == "non_log"].sort_values(["source", "index"])
    with st.container(key="card_ai"):
        st.markdown("<h4>Review with AI</h4>", unsafe_allow_html=True)
        st.caption("LLM agents search the specification and the incident history for each selected unit, list the rule "
                   "violations they can prove, have them audited by a judge, and reconcile the result with the DL score. "
                   "About one minute per unit.")
        capped = shared
        c1, c2 = st.columns([1, 2])
        max_logs = c1.number_input(
            "Most unusual sequences to review", min_value=0, max_value=1 if capped else 6,
            value=min(max(flagged, 1), 1 if capped else 3), step=1, key=f"ai_logs_{capped}",
            help="Taken in decreasing order of DL score.")
        options = {f'{row["source"]} · rows {row["start"]}–{row["end"]}': f'{row["source"]}:{int(row["index"])}'
                   for _, row in chunks.iterrows() if pd.notna(row["index"])}
        picked = c2.multiselect(
            "Load-profile periods to check", list(options), max_selections=1 if capped else 4, key="ai_chunks",
            help="Each period is a 20-record chunk of a load profile. Look at the profiles in Events & profiles to "
                 "pick the suspicious ones.", placeholder="Optional: choose up to 4 periods")
        runs_left = (1 if shared else MAX_LIVE_RUNS_PER_SESSION) - state.live_runs
        if not llm.available:
            hint, ready = "Add a Groq API key in Settings (sidebar) to run the AI review. The DL scan above needs none.", False
        elif max_logs == 0 and not picked:
            hint, ready = "Choose at least one sequence or load-profile period.", False
        elif runs_left <= 0:
            hint, ready = "AI review limit reached for this session (shared demo key).", False
        else:
            units_count = int(max_logs) + len(picked)
            hint = f"{units_count} unit(s) · {llm.label}" + (" · demo key: 1 unit, 1 review per session" if shared else "")
            ready = True
        a1, a2 = st.columns([3, 1.1], vertical_alignment="center")
        a1.markdown(f'<div class="mw-hint">{esc(hint)}</div>', unsafe_allow_html=True)
        if a2.button("Run AI review", icon=":material/psychology:", key="cta_ai", disabled=not ready, width="stretch"):
            state.live_runs += 1
            state.pending_run = {"meter": meter["key"], "max_logs": int(max_logs),
                                 "chunks": [options[label] for label in picked]}
            go("running")
            st.rerun()


def _top_sequences(logs: pd.DataFrame, threshold: float | None) -> pd.DataFrame:
    top = logs.dropna(subset=["dl_score"]).sort_values("dl_score", ascending=False).head(8)
    rows = []
    for _, row in top.iterrows():
        start = pd.to_datetime(row.get("start_time"), errors="coerce")
        end = pd.to_datetime(row.get("end_time"), errors="coerce")
        rows.append({
            "Sequence": row["unit_id"],
            "Period": f"{start:%d %b %H:%M} → {end:%d %b %H:%M}" if pd.notna(start) and pd.notna(end) else "—",
            "Main events": dominant_events(row) or "—",
            "DL score": f'{float(row["dl_score"]):.2g}',
            "× threshold": f'{float(row["dl_score"]) / threshold:,.0f}×' if threshold else "—",
            "Status": STATUS.get(row["display_label"], STATUS["not_analyzed"])["label"],
        })
    return pd.DataFrame(rows)


def _activity(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for log, part in events.groupby("log"):
        stamps = part["timestamp"].dropna()
        top = part["event"].value_counts().head(3)
        rows.append({"Event log": log, "Events": len(part), "Distinct events": part["code"].nunique(),
                     "First": f"{stamps.min():%d %b %Y}" if len(stamps) else "—",
                     "Last": f"{stamps.max():%d %b %Y}" if len(stamps) else "—",
                     "Most frequent": ", ".join(f"{name} ×{count}" for name, count in top.items())})
    return pd.DataFrame(rows).sort_values("Events", ascending=False)


def render() -> None:
    meter = current_meter()
    if meter is None:
        go("import")
        st.rerun()
    record = load_export(meter["file"]) if meter.get("file") else {}
    view = meter.get("analysis") or meter.get("scan") or {}
    units = units_frame(view)
    events = events_frame(record) if record else pd.DataFrame(columns=["timestamp", "log", "code", "event"])
    period, span = _period(events)
    header("Meter overview", subtitle=f'{meter_label(meter)} · {meter.get("product") or ""} · {span}')

    if units.empty:
        st.warning("The scan produced no analysis unit for this export.")
        return
    _status(meter, units)
    if not meter.get("analysis"):
        _launcher(meter, units)
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)

    logs = units[units["unit_type"] == "log"]
    power_downs = int((events["code"] == "1").sum()) if not events.empty else 0
    fraud = sum(len(v) for k, v in event_logs(record).items() if "fraud" in k.lower())
    voltage = profile_frame(record, "Load Profile With Period 3")
    volt_text, volt_sub = "—", "no voltage profile"
    if not voltage.empty and {"Min voltage L1 (V)", "Max voltage L1 (V)"} <= set(voltage):
        supplied = voltage[voltage["Min voltage L1 (V)"] > 50]  # 0 V records are outages, not low voltage
        low = supplied["Min voltage L1 (V)"].min() if not supplied.empty else float("nan")
        volt_text = f'{low:.0f}–{voltage["Max voltage L1 (V)"].max():.0f} V'
        volt_sub = "L1 min–max under supply · limits 207–253 V"
    st.markdown(
        '<div class="mw-kpis">'
        + kpi("Period", period, span)
        + kpi("Events", f"{len(events):,}", f"{events['log'].nunique() if not events.empty else 0} event logs")
        + kpi("Power downs", str(power_downs), "event 1 · Standard Event Log")
        + kpi("Fraud log", str(fraud), "events in the Fraud Event Log")
        + kpi("Voltage", volt_text, volt_sub)
        + "</div>",
        unsafe_allow_html=True,
    )

    threshold = view.get("dl_threshold")
    with st.container(key="card_dl"):
        st.markdown("<h4>Deep-learning triage of every event sequence</h4>", unsafe_allow_html=True)
        st.caption("Each marker is a sequence of 20 consecutive events. Above the dotted line, the sequence does not look "
                   "like healthy-meter behaviour.")
        st.plotly_chart(charts.dl_scores(logs, threshold), width="stretch", config={"displayModeBar": False})
        table = _top_sequences(logs, threshold)
        if not table.empty:
            st.markdown("**Most unusual sequences**")
            st.dataframe(table, hide_index=True, width="stretch", column_config={
                "DL score": st.column_config.TextColumn(help="Reconstruction error of the sequence"),
                "× threshold": st.column_config.TextColumn(help="How far above the calibrated threshold it is"),
                "Main events": st.column_config.TextColumn(width="large"),
            })

    if not events.empty:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_activity"):
            st.markdown("<h4>Event activity by log</h4>", unsafe_allow_html=True)
            st.dataframe(_activity(events), hide_index=True, width="stretch",
                         column_config={"Most frequent": st.column_config.TextColumn(width="large")})
            blocks = profile_blocks(record)
            if blocks:
                st.caption("Load profiles: " + " · ".join(f"{name} ({len(rows)} records)" for name, rows in blocks.items())
                           + ". Explore them in Events & profiles.")
