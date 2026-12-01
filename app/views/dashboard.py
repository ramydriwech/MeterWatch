"""Running state (live pipeline progress) and the analysis result dashboard."""

from __future__ import annotations

import json
import time

import pandas as pd
import streamlit as st

from app import charts
from app.components import anomaly_bars, running_card, section_label, unit_table, verdict_donut
from app.layout import current_llm, go, header
from app.results import anomalies_by_rule, build_view_model, units_frame, verdict_counts
from app.services import start_live_run
from app.theme import STATUS, esc, status_pill

# ------------------------------------------------------------------ running


def render_running() -> None:
    state = st.session_state
    pending = state.get("pending_run")
    if not pending and "active_run" not in state:
        go("home")
        st.rerun()
    header("Analysis running", subtitle=(pending or state.active_run["meta"])["label"])

    if "active_run" not in state:
        llm, _ = current_llm()
        run = start_live_run(pending["input"], llm, max_log_units=pending["max_logs"],
                             max_non_log_units=pending["max_non_logs"])
        state.active_run = {"run": run, "meta": pending, "llm": llm.label, "started": time.time()}
        state.pending_run = None

    active = state.active_run
    run, meta = active["run"], active["meta"]
    card = st.empty()
    while not run.finished():
        tools = {row.get("tool_name") for row in run.progress()}
        card.markdown(running_card(meta["label"], tools, time.time() - active["started"]), unsafe_allow_html=True)
        time.sleep(1.5)
    card.markdown(running_card(meta["label"], set(), time.time() - active["started"], finished=True),
                  unsafe_allow_html=True)

    result = run.result() or {}
    del state.active_run
    if result.get("status") not in {"completed", "partial"}:
        st.error(f'The pipeline ended with status "{result.get("status", "failed")}".')
        st.code((result.get("error") or "")[-2500:] or run.log_path.read_text(encoding="utf-8", errors="replace")[-2500:])
        if st.button("Back to the launcher", key="ghost_back"):
            go("home")
            st.rerun()
        return
    item = {
        "key": f"live:{run.analysis_id}",
        "title": meta["label"],
        "view": build_view_model(run.run_dir, llm_label=active["llm"]),
        "truth": meta.get("truth"),
        "recorded": False,
    }
    state.history.append(item)
    state.result = item
    go("dashboard")
    st.rerun()


# ------------------------------------------------------------------ dashboard


def _duration(seconds: float | None) -> str:
    if not seconds:
        return "—"
    return f"{seconds / 60:.1f} min" if seconds >= 90 else f"{seconds:.0f} s"


def _unit_details(units: pd.DataFrame) -> None:
    analysed = units[units["final_label"].notna()]
    if analysed.empty:
        return
    with st.container(key="card_details"):
        st.markdown("<h4>Unit details</h4>", unsafe_allow_html=True)
        unit_id = st.selectbox("Unit", analysed["unit_id"].tolist(), label_visibility="collapsed", key="detail_unit")
        row = analysed[analysed["unit_id"] == unit_id].iloc[0]
        meta = [status_pill(row["final_label"])]
        if pd.notna(row.get("confidence")):
            meta.append(f'<span class="mw-meta">confidence <b>{float(row["confidence"]):.2f}</b></span>')
        if pd.notna(row.get("dl_score")):
            meta.append(f'<span class="mw-meta">DL error <b class="mono">{float(row["dl_score"]):.3g}</b></span>')
        if row.get("iterations"):
            meta.append(f'<span class="mw-meta">{int(row["iterations"])} fusion iteration(s)</span>')
        st.markdown(" &nbsp; ".join(meta), unsafe_allow_html=True)
        if row.get("reason"):
            st.markdown(f"**Why** — {row['reason']}")
        details = row.get("candidate_details") if isinstance(row.get("candidate_details"), list) else []
        for detail in details:
            rule = f" · `{detail['rule']}`" if detail.get("rule") else ""
            st.markdown(f"- {detail.get('title')}{rule}")
        events = row.get("events")
        if isinstance(events, list) and events:
            st.dataframe(pd.DataFrame(events), hide_index=True, width="stretch", height=260)


def render_dashboard() -> None:
    state = st.session_state
    item = state.get("result")
    if not item:
        go("home")
        st.rerun()
    view = item["view"]

    def actions(cols) -> None:
        if cols[0].button("New analysis", icon=":material/add:", key="ghost_new", width="stretch"):
            state.result = None
            go("home")
            st.rerun()
        cols[1].download_button("Export report", json.dumps(view, indent=2, ensure_ascii=False), width="stretch",
                                file_name=f'{view.get("analysis_id") or "meterwatch"}_report.json',
                                mime="application/json", icon=":material/download:")

    header("Analysis result", subtitle=item["title"], actions=actions, action_widths=(0.19, 0.2))

    units = units_frame(view)
    if units.empty:
        st.warning("This run produced no analysis unit.")
        return
    counts = verdict_counts(units)
    analysed = counts["anomaly"] + counts["needs_review"] + counts["non_anomaly"]
    logs = units[units["unit_type"] == "log"]
    threshold = view.get("dl_threshold")
    source = "recorded run" if item.get("recorded") else "live run"
    meta = [f"<b>{analysed} units analysed</b>",
            f"{len(units)} units in the export ({len(logs)} log sequences, all scored by the DL model)"]
    if view.get("duration_s"):
        meta.append(f'completed in {_duration(view["duration_s"])}')
    meta += [esc(view.get("llm") or "LLM"), source]
    if threshold:
        meta.append(f'DL threshold <span class="mono">{threshold:.3g}</span>')
    st.markdown(f'<div class="mw-meta">{" · ".join(meta)}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.markdown(verdict_donut(counts), unsafe_allow_html=True)
    c2.markdown(anomaly_bars(anomalies_by_rule(units)), unsafe_allow_html=True)

    tables = (
        ("anomaly", "Detected anomalies", "{n} units"),
        ("needs_review", "Needs review", "{n} units · branches disagree or confidence below the decision threshold"),
        ("non_anomaly", "Non-anomalies", "{n} units · both branches agree the unit is normal"),
    )
    for key, title, caption in tables:
        rows = units[units["display_label"] == key].sort_values("unit_id")
        if rows.empty and key != "anomaly":
            continue
        st.markdown(section_label(title, STATUS[key]["color"], caption.format(n=len(rows))), unsafe_allow_html=True)
        if rows.empty:
            st.markdown('<div class="mw-table"><div class="mw-empty" style="padding:24px">No anomaly detected.</div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(unit_table(rows), unsafe_allow_html=True)

    if counts["dl_below"]:
        st.markdown(
            f'<div class="mw-note">{counts["dl_below"]} other sequence(s) stayed below the DL threshold calibrated on '
            "healthy meters and were not sent to the LLM branch. The RAG branch reports violations, never normality, "
            "so borderline sequences it clears go to human review rather than to a guessed label.</div>",
            unsafe_allow_html=True,
        )

    if logs["dl_score"].notna().any():
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_dl"):
            st.markdown("<h4>Deep-learning triage</h4>", unsafe_allow_html=True)
            st.caption("Reconstruction error of every 20-event sequence (log scale). The most anomalous ones were "
                       "sent to the RAG/LLM branch; marker shape and colour show their final verdict.")
            st.plotly_chart(charts.dl_scores(logs, threshold), width="stretch", config={"displayModeBar": False})

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    _unit_details(units)

    truth = item.get("truth")
    if truth is not None:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_truth"):
            st.markdown("<h4>Ground truth · injected anomalies</h4>", unsafe_allow_html=True)
            if truth:
                columns = [c for c in ("scenario", "block", "start", "end", "description", "rule_id") if c in pd.DataFrame(truth)]
                st.dataframe(pd.DataFrame(truth)[columns], hide_index=True, width="stretch")
            else:
                st.caption("Healthy reference meter: no anomaly was injected.")
