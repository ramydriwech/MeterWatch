"""AI review in progress, then the analysis report: one card per finding with its evidence, the requirement,
similar past incidents and the engineer's decision; exportable as a decision report."""

from __future__ import annotations

import time
from datetime import datetime

import pandas as pd
import streamlit as st

from app import charts
from app.components import anomaly_bars, running_card, unit_table, verdict_donut
from app.data import load_export
from app.layout import current_llm, current_meter, go, header, meter_label
from app.reference import reference_for
from app.results import (
    anomalies_by_rule,
    build_view_model,
    findings,
    unit_codes,
    unit_rules,
    units_frame,
    verdict_counts,
)
from app.services import start_live_run
from app.theme import STATUS, esc, status_pill

DECISIONS = {"confirmed": "Confirm anomaly", "dismissed": "False positive", "escalated": "Escalate"}
DECIDED_LABEL = {"confirmed": "Confirmed", "dismissed": "Dismissed", "escalated": "Escalated", "open": "Decision pending"}


# ------------------------------------------------------------------ running

def render_running() -> None:
    state = st.session_state
    pending = state.get("pending_run")
    meta = pending or (state.get("active_run") or {}).get("meta") or {}
    meter = state.meters.get(meta.get("meter"))
    if meter is None:
        go("import")
        st.rerun()
    header("AI review running", subtitle=meter_label(meter))

    if "active_run" not in state:
        llm, _ = current_llm()
        run = start_live_run(meter["file"], llm, max_log_units=pending["max_logs"], non_log_chunks=pending["chunks"])
        state.active_run = {"run": run, "meta": pending, "llm": llm.label, "started": time.time()}
        state.pending_run = None

    active = state.active_run
    run = active["run"]
    card = st.empty()
    while not run.finished():
        tools = {row.get("tool_name") for row in run.progress()}
        card.markdown(running_card(meter_label(meter), tools, time.time() - active["started"]), unsafe_allow_html=True)
        time.sleep(1.5)
    card.markdown(running_card(meter_label(meter), set(), time.time() - active["started"], finished=True),
                  unsafe_allow_html=True)

    result = run.result() or {}
    del state.active_run
    if result.get("status") not in {"completed", "partial"}:
        st.error(f'The AI review ended with status "{result.get("status", "failed")}".')
        st.code((result.get("error") or "")[-2500:] or run.log_path.read_text(encoding="utf-8", errors="replace")[-2500:])
        if st.button("Back to the meter overview", key="ghost_back"):
            go("overview")
            st.rerun()
        return
    meter["analysis"] = build_view_model(run.run_dir, llm_label=active["llm"])
    meter["llm"] = active["llm"]
    go("report")
    st.rerun()


# ------------------------------------------------------------------ helpers

def _fmt(value, pattern: str = "%d %b %Y %H:%M") -> str:
    stamp = pd.to_datetime(value, errors="coerce")
    return stamp.strftime(pattern) if pd.notna(stamp) else "—"


def _profile_rows(record: dict, row: pd.Series) -> pd.DataFrame:
    rows = record.get(str(row.get("source") or ""))
    if not isinstance(rows, list) or pd.isna(row.get("start")) or pd.isna(row.get("end")):
        return pd.DataFrame()
    return pd.DataFrame(rows[int(row["start"]): int(row["end"]) + 1])


def _window(record: dict, row: pd.Series) -> tuple[str, str]:
    if row["unit_type"] == "log":
        return _fmt(row.get("start_time")), _fmt(row.get("end_time"))
    rows = _profile_rows(record, row)
    if rows.empty or "Clock" not in rows:
        return "—", "—"
    return _fmt(rows["Clock"].iloc[0]), _fmt(rows["Clock"].iloc[-1])


def _title(row: pd.Series, rules_found: list[dict], inferred: bool = False) -> str:
    if rules_found and not inferred:
        return " + ".join(f'{rule["id"]} · {rule["category"]}' for rule in rules_found[:2])
    details = row.get("candidate_details") if isinstance(row.get("candidate_details"), list) else []
    if details and details[0].get("title"):
        return str(details[0]["title"])[:110]
    candidates = row.get("candidates") if isinstance(row.get("candidates"), list) else []
    if candidates:
        return str(candidates[0])[:110]
    return "Unusual event sequence (deep-learning branch only)"


def _store(meter_key: str, unit_id: str) -> None:
    """Keep a decision in the meter itself: widget state is dropped when the report is not displayed."""
    state = st.session_state
    choice = state.get(f"dec_{meter_key}_{unit_id}")
    state.meters[meter_key]["decisions"][unit_id] = {
        "decision": next((key for key, label in DECISIONS.items() if label == choice), None),
        "note": state.get(f"note_{meter_key}_{unit_id}", ""),
    }


def _summary(meter: dict, record: dict, row: pd.Series) -> dict:
    """Everything shown and exported for one finding (no widget)."""
    unit_id = row["unit_id"]
    rule_list = unit_rules(row)
    details = row.get("candidate_details") if isinstance(row.get("candidate_details"), list) else []
    titles = [str(d.get("title") or "") for d in details if d.get("title")] or [
        str(c) for c in (row.get("candidates") if isinstance(row.get("candidates"), list) else [])]
    ref = reference_for(rule_list, unit_codes(row), titles)
    start, end = _window(record, row)
    current = meter["decisions"].get(unit_id) or {"decision": None, "note": ""}
    events = row.get("events") if isinstance(row.get("events"), list) else []
    where = ", ".join(sorted({e.get("log") for e in events if e.get("log")})) or str(row.get("source") or "—")
    conf = pd.to_numeric(row.get("confidence"), errors="coerce")
    decided = current["decision"] or "open"
    return {"unit_id": unit_id, "verdict": STATUS[row["display_label"]]["label"], "title": _title(row, ref["rules"], ref.get("inferred", False)),
            "rules": ", ".join(rule["id"] + (" (matched)" if ref.get("inferred") else "") for rule in ref["rules"])
            or ", ".join(rule_list), "start": start,
            "end": end, "where": where, "confidence": None if pd.isna(conf) else round(float(conf), 2),
            "reason": row.get("reason") or "", "decision": DECIDED_LABEL[decided], "note": current["note"],
            "_ref": ref, "_decided": decided}


def _bars(found: pd.DataFrame, summaries: list[dict]) -> list[tuple[str, int]]:
    """Anomalies per requirement, including requirements matched on the wording; DL-only ones together."""
    counts: dict[str, int] = {}
    for (_, row), info in zip(found.iterrows(), summaries, strict=True):
        if row["display_label"] != "anomaly":
            continue
        keys = [rule["id"] for rule in info["_ref"]["rules"]] or ["DL only"]
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


# ------------------------------------------------------------------ finding card

def _finding(meter: dict, record: dict, row: pd.Series, info: dict) -> None:
    unit_id = row["unit_id"]
    ref = info["_ref"]
    label = row["display_label"]
    chips = [f"<b>{esc(info['start'])}</b> → <b>{esc(info['end'])}</b>", esc(info["where"])]
    if info["confidence"] is not None:
        chips.append(f"confidence <b>{info['confidence']:.2f}</b>")
    if pd.notna(row.get("dl_score")):
        chips.append(f'DL error <b>{float(row["dl_score"]):.3g}</b>')
    chips.append(f'<span class="mono">{esc(unit_id)}</span>')

    with st.container(key=f'find_{"a" if label == "anomaly" else "r"}_{unit_id}'):
        st.markdown(
            f'<div class="mw-ftitle">{status_pill(label)}<span class="t">{esc(info["title"])}</span>'
            f'<span class="mw-decided {info["_decided"]}">{DECIDED_LABEL[info["_decided"]]}</span></div>'
            f'<div class="mw-chips">{"".join(f"<span class=mw-chip>{chip}</span>" for chip in chips)}</div>'
            + (f'<div class="mw-why"><b>Why.</b> {esc(row["reason"])}</div>' if row.get("reason") else ""),
            unsafe_allow_html=True,
        )
        tabs = st.tabs(["Observed data", "Requirement & actions", "Similar past incidents"])
        with tabs[0]:
            details = row.get("candidate_details") if isinstance(row.get("candidate_details"), list) else []
            for detail in details:
                if len(details) > 1 or detail.get("title") != info["title"]:
                    st.markdown(f"- {detail.get('title')}" + (f" · `{detail['rule']}`" if detail.get("rule") else ""))
            events = row.get("events") if isinstance(row.get("events"), list) else []
            if row["unit_type"] == "log" and events:
                frame = pd.DataFrame(events)
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce").dt.strftime("%d/%m/%Y %H:%M:%S")
                st.dataframe(frame, hide_index=True, width="stretch", height=min(38 + 35 * len(frame), 300))
            else:
                rows = _profile_rows(record, row)
                if rows.empty:
                    st.caption("The records of this unit are not available.")
                else:
                    st.dataframe(rows, hide_index=True, width="stretch", height=min(38 + 35 * len(rows), 300))
        with tabs[1]:
            if not ref["rules"] and not ref["events"]:
                st.caption("No requirement is cited for this finding: the verdict comes from the deep-learning branch, "
                           "which detects unusual patterns without naming a rule.")
            elif not ref["rules"]:
                st.caption("No requirement is cited. Catalogue entries of the events involved:")
            if ref.get("inferred"):
                st.caption("The AI described the violation without citing a requirement id. Closest requirement, "
                           "matched by MeterWatch on the wording: check that it applies.")
            for rule in ref["rules"]:
                st.markdown(f'<div class="mw-rule"><div class="id">{esc(rule["id"])} · {esc(rule["category"])}</div>'
                            f'<div class="x">{esc(rule["text"])}</div><div class="s">{esc(rule["source"])}</div></div>',
                            unsafe_allow_html=True)
            for entry in ref["events"]:
                st.markdown(
                    f'<div class="mw-evt"><div class="h">Event {esc(entry["code"])} · {esc(entry["name"])} '
                    f'<span class="mw-meta">({esc(entry["log"])})</span></div>'
                    f'<div><span class="l">Possible causes</span>{esc(entry["causes"])}</div>'
                    f'<div><span class="l">Required actions</span>{esc(entry["actions"])}</div></div>',
                    unsafe_allow_html=True,
                )
        with tabs[2]:
            if not ref["incidents"]:
                st.caption("No similar incident found in the history.")
            for incident in ref["incidents"]:
                keys = incident["keys"]
                st.markdown(
                    f'<div class="mw-inc"><div class="h">{esc(incident["summary"])}</div>'
                    f'<div class="m">{esc(", ".join(keys[:4]))}{" …" if len(keys) > 4 else ""} · priority '
                    f'{esc(incident["priority"])} · {esc(incident["meter_type"])} · FW {esc(incident["version"])}</div>'
                    f'<div class="r"><b>Observed:</b> {esc(incident["result"])}</div>'
                    f'<div class="r"><b>Resolution:</b> {esc(incident["resolution"])}</div></div>',
                    unsafe_allow_html=True,
                )

        key = f'{meter["key"]}_{unit_id}'
        if f"dec_{key}" not in st.session_state:
            st.session_state[f"dec_{key}"] = DECISIONS.get(info["_decided"])
            st.session_state[f"note_{key}"] = info["note"]
        d1, d2 = st.columns([1.25, 1], vertical_alignment="bottom")
        d1.segmented_control("Your decision", list(DECISIONS.values()), key=f"dec_{key}",
                             on_change=_store, args=(meter["key"], unit_id))
        d2.text_input("Note", key=f"note_{key}", placeholder="e.g. site visit planned, ticket ref…",
                      on_change=_store, args=(meter["key"], unit_id))


# ------------------------------------------------------------------ ground truth (synthetic examples only)

def _truth_check(truth: list[dict], found: pd.DataFrame, units: pd.DataFrame) -> pd.DataFrame:
    logs = units[units["unit_type"] == "log"]
    starts = pd.to_datetime(logs["start_time"], errors="coerce")
    ends = pd.to_datetime(logs["end_time"], errors="coerce")
    rows = []
    for item in truth:
        try:
            t0 = datetime.strptime(item["start"], "%d/%m/%Y %H:%M:%S")
            t1 = datetime.strptime(item["end"], "%d/%m/%Y %H:%M:%S")
        except (KeyError, ValueError):
            t0 = t1 = None
        status = "Not in the reviewed scope"
        for _, row in found.iterrows():
            start = pd.to_datetime(row.get("start_time"), errors="coerce")
            end = pd.to_datetime(row.get("end_time"), errors="coerce")
            overlap = t0 is not None and pd.notna(start) and pd.notna(end) and start <= t1 and end >= t0
            if item.get("rule_id") in unit_rules(row) or overlap:
                status = "Found" if row["display_label"] == "anomaly" else "Sent to review"
                if status == "Found":
                    break
        if status == "Not in the reviewed scope" and t0 is not None:
            hits = logs[(starts <= t1) & (ends >= t0)]
            if (hits["display_label"] == "non_anomaly").any():
                status = "Missed (reviewed as normal)"
            elif (hits["display_label"] == "dl_flagged").any():
                status = "Flagged by DL, not reviewed"
        rows.append({"Injected anomaly": item.get("description", ""), "Requirement": item.get("rule_id", ""),
                     "Block": item.get("block", ""), "Window": f'{item.get("start", "")} → {item.get("end", "")}',
                     "Outcome": status})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ export

def _markdown_report(meter: dict, view: dict, counts: dict, rows: list[dict]) -> str:
    lines = [f"# MeterWatch decision report · {meter['meter_id']}", "",
             f"- Meter: {meter_label(meter)} · {meter.get('product') or ''}",
             f"- Analysis: {view.get('analysis_id') or '—'} · {view.get('llm') or meter.get('llm') or ''}",
             f"- Exported: {datetime.now():%d/%m/%Y %H:%M}",
             f"- Verdicts: {counts['anomaly']} anomalies, {counts['needs_review']} to review, "
             f"{counts['non_anomaly']} normal; {counts['dl_flagged']} sequence(s) flagged by the DL model and not "
             "reviewed", ""]
    for index, row in enumerate(rows, start=1):
        lines += [f"## {index}. {row['title']}", "",
                  f"- Verdict: **{row['verdict']}**" + (f" (confidence {row['confidence']})" if row["confidence"] else ""),
                  f"- Period: {row['start']} → {row['end']} · {row['where']}",
                  f"- Requirements: {row['rules'] or '—'}",
                  f"- Why: {row['reason'] or '—'}",
                  f"- Decision: **{row['decision']}**" + (f" · note: {row['note']}" if row["note"] else ""), ""]
    if not rows:
        lines.append("No finding in the reviewed scope.")
    return "\n".join(lines)


# ------------------------------------------------------------------ report

def _banner(counts: dict, reviewed_logs: int, total_logs: int, reviewed_profiles: int, by: str) -> str:
    if counts["anomaly"]:
        kind, mark = "anomaly", "▲"
        title = f'{counts["anomaly"]} anomal{"y" if counts["anomaly"] == 1 else "ies"} to act on'
        if counts["needs_review"]:
            title += f', {counts["needs_review"]} to review'
    elif counts["needs_review"]:
        kind, mark, title = "review", "◆", f'{counts["needs_review"]} finding(s) need your review'
    else:
        kind, mark, title = "ok", "●", "No anomaly in the reviewed scope"
    scope = (f"The AI reviewed {reviewed_logs} of {total_logs} event sequences (the most unusual for the DL model) "
             f"and {reviewed_profiles} load-profile period(s).")
    if counts["dl_flagged"]:
        scope += (f' {counts["dl_flagged"]} other sequence(s) are flagged by the DL model but were not reviewed '
                  "(see the triage chart below).")
    return (f'<div class="mw-banner {kind}"><div class="ic">{mark}</div><div><div class="h">{esc(title)}</div>'
            f"<p>{esc(scope)} Analysis by {esc(by)}.</p></div></div>")


def render_report() -> None:
    meter = current_meter()
    if meter is None or not meter.get("analysis"):
        go("overview" if meter else "import")
        st.rerun()
    view = meter["analysis"]
    record = load_export(meter["file"]) if meter.get("file") else {}
    units = units_frame(view)
    if units.empty:
        header("Analysis report", subtitle=meter_label(meter))
        st.warning("This analysis produced no unit.")
        return
    counts = verdict_counts(units)
    found = findings(units)
    logs = units[units["unit_type"] == "log"]
    summaries = [_summary(meter, record, row) for _, row in found.iterrows()]
    public = [{k: v for k, v in item.items() if not k.startswith("_")} for item in summaries]
    report_md = _markdown_report(meter, view, counts, public)
    report_csv = pd.DataFrame(public).to_csv(index=False) if public else "no finding\n"

    def actions(cols) -> None:
        cols[0].download_button("Decision report", report_md, width="stretch", key="ghost_dl_md",
                                file_name=f"meterwatch_{meter['meter_id']}_decisions.md", mime="text/markdown",
                                icon=":material/description:", on_click="ignore")
        cols[1].download_button("Findings (CSV)", report_csv, width="stretch", key="ghost_dl_csv",
                                file_name=f"meterwatch_{meter['meter_id']}_findings.csv", mime="text/csv",
                                icon=":material/table:", on_click="ignore")

    subtitle = " · ".join(part for part in (meter_label(meter), meter.get("title")) if part)
    header("Analysis report", subtitle=subtitle, actions=actions, action_widths=(0.24, 0.22))

    by = (view.get("llm") or meter.get("llm") or "the hybrid pipeline") + (" (recorded example)" if meter.get("example") else "")
    reviewed_profiles = int(units[units["unit_type"] == "non_log"]["final_label"].notna().sum())
    st.markdown(_banner(counts, int(logs["final_label"].notna().sum()), len(logs), reviewed_profiles, by),
                unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.markdown(verdict_donut(counts), unsafe_allow_html=True)
    c2.markdown(anomaly_bars(_bars(found, summaries) or anomalies_by_rule(units)), unsafe_allow_html=True)

    st.markdown(f'<div class="mw-sect"><span class="t">Findings to act on</span><span class="c">{len(found)} · '
                "evidence, requirement, past incidents and your decision</span></div>", unsafe_allow_html=True)
    if found.empty:
        st.markdown('<div class="mw-table"><div class="mw-empty" style="padding:24px">No anomaly and nothing to review '
                    "in the reviewed scope.</div></div>", unsafe_allow_html=True)
    for (_, row), info in zip(found.iterrows(), summaries, strict=True):
        _finding(meter, record, row, info)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    normal = units[units["display_label"] == "non_anomaly"]
    if not normal.empty:
        with st.expander(f"Checked and normal · {len(normal)} unit(s)", icon=":material/check_circle:"):
            st.dataframe(pd.DataFrame({
                "Unit": normal["unit_id"],
                "Period": [" → ".join(_window(record, row)) for _, row in normal.iterrows()],
                "Why": normal["reason"],
            }), hide_index=True, width="stretch")

    st.markdown('<div style="height:6px"></div>', unsafe_allow_html=True)
    with st.container(key="card_dl"):
        st.markdown("<h4>Deep-learning triage</h4>", unsafe_allow_html=True)
        st.caption("Every event sequence with its DL score. The reviewed ones carry their final verdict.")
        st.plotly_chart(charts.dl_scores(logs, view.get("dl_threshold")), width="stretch",
                        config={"displayModeBar": False})

    truth = meter.get("truth")
    if truth is not None:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_truth"):
            st.markdown("<h4>Check against the injected anomalies</h4>", unsafe_allow_html=True)
            st.caption("Synthetic example meter: these anomalies were injected on purpose, so we can tell what the "
                       "analysis found and what it left out.")
            if truth:
                st.dataframe(_truth_check(truth, found, units), hide_index=True, width="stretch",
                             column_config={"Injected anomaly": st.column_config.TextColumn(width="medium"),
                                            "Outcome": st.column_config.TextColumn(width="medium")})
            else:
                st.caption("Healthy reference meter: no anomaly was injected, so any anomaly reported is a false alarm.")

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.expander("Technical view · every unit the AI reviewed", icon=":material/data_table:"):
        reviewed = units[units["final_label"].notna()].sort_values("unit_id")
        if reviewed.empty:
            st.caption("No unit was reviewed by the AI.")
        else:
            st.markdown(unit_table(reviewed), unsafe_allow_html=True)
