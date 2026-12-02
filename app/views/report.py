"""AI review in progress, then the analysis results as in the original application: KPI cards, verdict and
requirement charts, tables of detected anomalies and units to review, and a detail panel for the selected unit
(judge verdict, evidence, requirement, past incidents, the engineer's decision). Exportable as a decision report."""

from __future__ import annotations

import time
from datetime import datetime

import pandas as pd
import streamlit as st

from app import charts
from app.components import progress_card, run_progress, unit_table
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
from app.theme import STATUS, count_badge, esc, kpi, status_pill

DECISIONS = {"confirmed": "Confirm anomaly", "dismissed": "False positive", "escalated": "Escalate"}
DECIDED_LABEL = {"confirmed": "Confirmed", "dismissed": "Dismissed", "escalated": "Escalated", "open": "Pending"}
JUDGE_VERDICTS = {"true_positive": ("anomaly", "true positive"), "false_positive": ("non_anomaly", "false positive"),
                  "needs_review": ("needs_review", "needs review")}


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
    run, meta = active["run"], active["meta"]
    n_logs, n_profiles = meta["max_logs"], len(meta["chunks"])
    card = st.empty()
    while not run.finished():
        rows = run.progress()
        elapsed = time.time() - active["started"]
        share, line = run_progress(rows, run.state(), n_logs, n_profiles, elapsed)
        card.markdown(progress_card("AI review running", meter_label(meter), share, line,
                                    {row.get("tool_name") for row in rows}), unsafe_allow_html=True)
        time.sleep(1.5)
    elapsed = time.time() - active["started"]
    card.markdown(progress_card("AI review finished", meter_label(meter), 1.0, f"Report written · {elapsed:.0f} s",
                                set(), finished=True), unsafe_allow_html=True)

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


def _list(value) -> list:
    return value if isinstance(value, list) else []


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


def _main_judgement(row: pd.Series) -> dict:
    judged = [j for j in _list(row.get("judged")) if j.get("verdict") != "false_positive"]
    return judged[0] if judged else {}


def _title(row: pd.Series, rules_found: list[dict], inferred: bool = False) -> str:
    judged = _main_judgement(row)
    if judged.get("title"):
        return str(judged["title"])[:120]
    details = _list(row.get("candidate_details"))
    if details and details[0].get("title"):
        return str(details[0]["title"])[:120]
    if rules_found and not inferred:
        return " + ".join(f'{rule["id"]} · {rule["category"]}' for rule in rules_found[:2])
    candidates = _list(row.get("candidates"))
    if candidates:
        return str(candidates[0])[:120]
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
    """Everything shown and exported for one unit (no widget)."""
    unit_id = row["unit_id"]
    rule_list = unit_rules(row)
    judged = _main_judgement(row)
    titles = [judged["title"]] if judged.get("title") else (
        [str(d.get("title") or "") for d in _list(row.get("candidate_details")) if d.get("title")]
        or [str(c) for c in _list(row.get("candidates"))])
    ref = reference_for(rule_list, unit_codes(row), titles)
    start, end = _window(record, row)
    current = meter["decisions"].get(unit_id) or {"decision": None, "note": ""}
    events = _list(row.get("events"))
    where = ", ".join(sorted({e.get("log") for e in events if e.get("log")})) or str(row.get("source") or "—")
    conf = pd.to_numeric(row.get("confidence"), errors="coerce")
    decided = current["decision"] or "open"
    return {"unit_id": unit_id, "verdict": STATUS[row["display_label"]]["label"],
            "title": _title(row, ref["rules"], ref.get("inferred", False)),
            "rules": ", ".join(rule["id"] + (" (matched)" if ref.get("inferred") else "") for rule in ref["rules"])
            or ", ".join(rule_list), "start": start, "end": end, "where": where,
            "confidence": None if pd.isna(conf) else round(float(conf), 2), "reason": row.get("reason") or "",
            "decision": DECIDED_LABEL[decided], "note": current["note"], "_ref": ref, "_decided": decided,
            "_judged": judged}


def _rule_keys(info: dict) -> list[str]:
    return [rule["id"] for rule in info["_ref"]["rules"]] or ["DL only"]


def _bars(found: pd.DataFrame, summaries: list[dict]) -> list[tuple[str, int]]:
    """Anomalies per requirement, including requirements matched on the wording; DL-only ones together."""
    counts: dict[str, int] = {}
    for (_, row), info in zip(found.iterrows(), summaries, strict=True):
        if row["display_label"] == "anomaly":
            for key in _rule_keys(info):
                counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


# ------------------------------------------------------------------ result rows

def _event_cell(row: pd.Series, record: dict, last: bool) -> str:
    if row["unit_type"] == "log":
        events = _list(row.get("events"))
        if not events:
            return "—"
        event = events[-1 if last else 0]
        index = row.get("end") if last else row.get("start")
        code, _, name = str(event.get("event", "")).partition(":")
        prefix = f"#{int(index)} · " if pd.notna(index) else ""
        return (f'<div class="ev" title="{esc(name.strip())}">{esc(prefix)}id {esc(code.strip())} · {esc(name.strip())}</div>'
                f'<div class="ts">{esc(_fmt(event.get("timestamp"), "%Y-%m-%dT%H:%M"))}</div>')
    rows = _profile_rows(record, row)
    if rows.empty:
        return "—"
    position = row.get("end") if last else row.get("start")
    clock = rows["Clock"].iloc[-1 if last else 0] if "Clock" in rows else ""
    return (f'<div class="ev">row {int(position)}</div><div class="ts">{esc(_fmt(clock, "%Y-%m-%dT%H:%M"))}</div>'
            if pd.notna(position) else "—")


def _location(row: pd.Series) -> str:
    if pd.isna(row.get("start")) or pd.isna(row.get("end")):
        return "—"
    if row["unit_type"] == "log":
        return f'events {int(row["start"])}–{int(row["end"])} (whole sequence)'
    return f'rows {int(row["start"])}–{int(row["end"])} · {esc(row.get("source") or "")}'


def _grid(compact: bool) -> tuple[str, list[str]]:
    if compact:
        return ("grid-template-columns: 128px 96px minmax(0,1fr) 70px",
                ["Type", "Unit", "Explanation", "Confidence"])
    return ("grid-template-columns: 138px 100px minmax(0,1fr) minmax(0,1fr) 120px minmax(0,1.7fr) 86px",
            ["Type", "Unit ↑", "First event", "Last event", "Location", "Explanation", "Confidence"])


def _row_html(row: pd.Series, info: dict, record: dict, grid: str, compact: bool) -> str:
    judged = info["_judged"]
    keys = _rule_keys(info)
    severity = judged.get("severity")
    type_cell = (f'<span class="mw-tag">{esc(keys[0])}</span>'
                 + (f'<div class="c1">severity {esc(severity)}</div>' if severity else "")
                 + (f'<div class="c1">{"matched on wording" if info["_ref"].get("inferred") else ""}</div>'
                    if info["_ref"].get("inferred") else ""))
    unit_cell = (f'<div class="seq">{esc(row["unit_id"])}</div>'
                 f'<div class="c1">{"LOG" if row["unit_type"] == "log" else "PROFILE"}</div>')
    text = judged.get("explanation") or row.get("reason") or ""
    explanation = f'<div class="xt">{esc(info["title"])}</div><div class="xp">{esc(text)}</div>'
    conf = info["confidence"]
    source = "fusion" if conf is not None else ""
    decided = info["_decided"]
    confidence = (f'<div class="cf">{conf * 100:.0f} %</div><div class="cs">{source}</div>' if conf is not None
                  else '<div class="cf">—</div>')
    if decided != "open":
        confidence += f'<div style="margin-top:6px"><span class="mw-decided {decided}">{DECIDED_LABEL[decided]}</span></div>'
    cells = [type_cell, unit_cell]
    if not compact:
        cells += [_event_cell(row, record, False), _event_cell(row, record, True), f'<div class="loc">{_location(row)}</div>']
    cells += [explanation, confidence]
    return f'<div class="mw-row" style="{grid}">' + "".join(f"<div>{cell}</div>" for cell in cells) + "</div>"


def _rows(name: str, meter: dict, record: dict, rows: list[tuple[pd.Series, dict]], selected: str | None,
          compact: bool) -> None:
    grid, head = _grid(compact)
    st.markdown(f'<div class="mw-rhead" style="{grid}">' + "".join(f"<div>{esc(h)}</div>" for h in head) + "</div>",
                unsafe_allow_html=True)
    with st.container(key=f"rows_{name}"):
        if not rows:
            st.markdown('<div class="mw-empty" style="padding:22px">Nothing here.</div>', unsafe_allow_html=True)
        for row, info in rows:
            uid = row["unit_id"]
            key = f'frowsel_{name}_{uid}' if uid == selected else f'frow_{name}_{uid}'
            with st.container(key=key):
                st.markdown(_row_html(row, info, record, grid, compact), unsafe_allow_html=True)
                if st.button("Open", key=f"open_{name}_{uid}", help=f"Details of {uid}"):
                    st.session_state.setdefault("selected", {})[meter["key"]] = None if uid == selected else uid
                    st.rerun()


# ------------------------------------------------------------------ detail panel

def _panel(meter: dict, record: dict, row: pd.Series, info: dict) -> None:
    unit_id = row["unit_id"]
    ref, judged = info["_ref"], info["_judged"]
    with st.container(key="drawer"):
        top, close = st.columns([5, 1], vertical_alignment="top")
        top.markdown(f'<div class="mw-dh"><div class="u">{esc(unit_id)}</div>'
                     f'<div class="l">{_location(row)} · {esc(info["start"])} → {esc(info["end"])}</div></div>',
                     unsafe_allow_html=True)
        if close.button("✕", key="ghost_close", help="Close"):
            st.session_state.setdefault("selected", {})[meter["key"]] = None
            st.rerun()

        blocks = [f'<div class="mw-dk">Title</div><div class="mw-dv"><b>{esc(info["title"])}</b></div>']
        kind = judged.get("issue_type") or ("event_sequence" if row["unit_type"] == "log" else "load_profile")
        blocks.append(f'<div class="mw-dk">Type</div><div class="mw-dv">{esc(kind)}'
                      + (f' · severity {esc(judged["severity"])}' if judged.get("severity") else "") + "</div>")
        if judged.get("explanation"):
            blocks.append(f'<div class="mw-dk">Explanation</div><div class="mw-dv">{esc(judged["explanation"])}</div>')
        if judged.get("verdict"):
            key, text = JUDGE_VERDICTS.get(judged["verdict"], ("not_analyzed", judged["verdict"]))
            spec = STATUS[key]
            conf = judged.get("judge_confidence")
            blocks.append(f'<div class="mw-dk">Judge verdict</div><div class="mw-dv"><span class="mw-verdict" '
                          f'style="color:{spec["text"]};background:{spec["bg"]}">{esc(text)}</span>'
                          + (f"<b>{float(conf) * 100:.0f} %</b>" if conf is not None else "")
                          + (f'<div style="margin-top:6px">{esc(judged["reason"])}</div>' if judged.get("reason") else "")
                          + "</div>")
        if judged.get("evidence"):
            quotes = "".join(f'<div class="mw-quote"><div class="k">quoted evidence</div>{esc(q)}</div>'
                             for q in judged["evidence"])
            blocks.append(f'<div class="mw-dk">Evidence</div>{quotes}')
        conf = info["confidence"]
        blocks.append(f'<div class="mw-dk">Final verdict</div><div class="mw-dv">{status_pill(row["display_label"])}'
                      + (f' &nbsp;<b>{conf * 100:.0f} %</b>' if conf is not None else "")
                      + (f' · {int(row["iterations"])} iteration(s)' if pd.notna(row.get("iterations")) else "")
                      + (f'<div style="margin-top:6px">{esc(row["reason"])}</div>' if row.get("reason") else "")
                      + "</div>")
        st.markdown("".join(blocks), unsafe_allow_html=True)

        tabs = st.tabs(["Requirement", "Past incidents", "Data"])
        with tabs[0]:
            if ref.get("inferred"):
                st.caption("No requirement id cited by the AI. Closest requirement, matched by MeterWatch on the "
                           "wording: check that it applies.")
            if not ref["rules"] and not ref["events"]:
                st.caption("No requirement is cited: the verdict comes from the deep-learning branch, which detects "
                           "unusual patterns without naming a rule.")
            for rule in ref["rules"]:
                st.markdown(f'<div class="mw-rule"><div class="id">{esc(rule["id"])} · {esc(rule["category"])}</div>'
                            f'<div class="x">{esc(rule["text"])}</div><div class="s">{esc(rule["source"])}</div></div>',
                            unsafe_allow_html=True)
            for entry in ref["events"]:
                st.markdown(
                    f'<div class="mw-evt"><div class="h">Event {esc(entry["code"])} · {esc(entry["name"])}</div>'
                    f'<div><span class="l">Possible causes</span>{esc(entry["causes"])}</div>'
                    f'<div><span class="l">Required actions</span>{esc(entry["actions"])}</div></div>',
                    unsafe_allow_html=True)
        with tabs[1]:
            if not ref["incidents"]:
                st.caption("No similar incident in the history.")
            for incident in ref["incidents"]:
                keys = incident["keys"]
                st.markdown(
                    f'<div class="mw-inc"><div class="h">{esc(incident["summary"])}</div>'
                    f'<div class="m">{esc(", ".join(keys[:3]))}{" …" if len(keys) > 3 else ""} · {esc(incident["priority"])}'
                    f' · FW {esc(incident["version"])}</div>'
                    f'<div class="r"><b>Observed:</b> {esc(incident["result"])}</div>'
                    f'<div class="r"><b>Resolution:</b> {esc(incident["resolution"])}</div></div>',
                    unsafe_allow_html=True)
        with tabs[2]:
            events = _list(row.get("events"))
            if row["unit_type"] == "log" and events:
                frame = pd.DataFrame(events)
                frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce").dt.strftime("%d/%m %H:%M:%S")
                st.dataframe(frame[["timestamp", "event"]], hide_index=True, width="stretch", height=300)
            else:
                rows = _profile_rows(record, row)
                if rows.empty:
                    st.caption("The records of this unit are not available.")
                else:
                    st.dataframe(rows, hide_index=True, width="stretch", height=300)

        key = f'{meter["key"]}_{unit_id}'
        if f"dec_{key}" not in st.session_state:
            st.session_state[f"dec_{key}"] = DECISIONS.get(info["_decided"])
            st.session_state[f"note_{key}"] = info["note"]
        st.markdown('<div class="mw-dk">Your decision</div>', unsafe_allow_html=True)
        st.segmented_control("Decision", list(DECISIONS.values()), key=f"dec_{key}", label_visibility="collapsed",
                             on_change=_store, args=(meter["key"], unit_id))
        st.text_input("Note", key=f"note_{key}", placeholder="e.g. site visit planned, ticket ref…",
                      label_visibility="collapsed", on_change=_store, args=(meter["key"], unit_id))


# ------------------------------------------------------------------ ground truth (synthetic examples only)

def _valid_span(row: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Time span of a log unit from its validly stamped events (a reset clock stamps events in 2000)."""
    stamps = pd.to_datetime(pd.Series([e.get("timestamp") for e in _list(row.get("events"))]), errors="coerce")
    stamps = stamps[stamps.dt.year >= 2015]
    return (stamps.min(), stamps.max()) if len(stamps) else None


def _truth_check(truth: list[dict], found: pd.DataFrame, units: pd.DataFrame, record: dict) -> pd.DataFrame:
    """Each injected anomaly against the analysis: Found (same requirement cited), Overlapping finding (same period,
    other requirement), Sent to review, Missed (reviewed as normal), Flagged by DL but not reviewed, or out of scope."""
    rows = []
    for item in truth:
        try:
            t0 = pd.Timestamp(datetime.strptime(item["start"], "%d/%m/%Y %H:%M:%S"))
            t1 = pd.Timestamp(datetime.strptime(item["end"], "%d/%m/%Y %H:%M:%S"))
        except (KeyError, ValueError):
            t0 = t1 = None
        is_log = str(item.get("block", "")).endswith("Log")
        rule = item.get("rule_id")

        def overlaps(row: pd.Series, t0=t0, t1=t1, is_log=is_log, item=item) -> bool:
            if not is_log:  # a load-profile anomaly is only seen by a chunk of that profile covering its period
                if row["unit_type"] == "log" or str(row.get("source")) != str(item.get("block")):
                    return False
                clock = pd.to_datetime(_profile_rows(record, row).get("Clock", pd.Series(dtype=str)), errors="coerce")
                return bool(t0 is not None and clock.notna().any() and clock.min() <= t1 and clock.max() >= t0)
            span = _valid_span(row) if row["unit_type"] == "log" else None
            return bool(span and t0 is not None and span[0] <= t1 and span[1] >= t0)

        same = [r for _, r in found.iterrows() if rule in unit_rules(r)]
        near = [r for _, r in found.iterrows() if overlaps(r)]
        if any(r["display_label"] == "anomaly" for r in same):
            status = "Found"
        elif same:
            status = "Sent to review"
        elif near:
            cited = sorted({x for r in near for x in unit_rules(r)})
            status = "Overlapping finding" + (f" (cites {', '.join(cited)})" if cited else " (DL only)")
        else:
            others = units[units["final_label"].isna() | (units["display_label"] == "non_anomaly")]
            hits = [r for _, r in others.iterrows() if overlaps(r)]
            if any(r["display_label"] == "non_anomaly" for r in hits):
                status = "Missed (reviewed as normal)"
            elif any(r["display_label"] == "dl_flagged" for r in hits):
                status = "Flagged by DL, not reviewed"
            else:
                status = "Not in the reviewed scope"
        rows.append({"Injected anomaly": item.get("description", ""), "Requirement": rule or "",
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

def _section(title: str, count: int, key: str, caption: str = "") -> None:
    st.markdown(f'<div class="mw-sect"><span class="t">{esc(title)}</span>{count_badge(count, key)}'
                + (f'<span class="c">{esc(caption)}</span>' if caption else "") + "</div>", unsafe_allow_html=True)


def render_report() -> None:
    meter = current_meter()
    if meter is None or not meter.get("analysis"):
        go("overview" if meter else "import")
        st.rerun()
    view = meter["analysis"]
    record = load_export(meter["file"]) if meter.get("file") else {}
    units = units_frame(view)
    if units.empty:
        header("Analysis results", subtitle=meter_label(meter))
        st.warning("This analysis produced no unit.")
        return
    counts = verdict_counts(units)
    found = findings(units)
    reviewed = units[units["final_label"].notna()]
    normal = units[units["display_label"] == "non_anomaly"]
    summaries = {row["unit_id"]: _summary(meter, record, row) for _, row in pd.concat([found, normal]).iterrows()}
    ordered = [summaries[uid] for uid in found["unit_id"]]
    public = [{k: v for k, v in item.items() if not k.startswith("_")} for item in ordered]
    report_md = _markdown_report(meter, view, counts, public)
    report_csv = pd.DataFrame(public).to_csv(index=False) if public else "no finding\n"

    def actions(cols) -> None:
        cols[0].download_button("Decision report", report_md, width="stretch", key="ghost_dl_md",
                                file_name=f"meterwatch_{meter['meter_id']}_decisions.md", mime="text/markdown",
                                icon=":material/description:", on_click="ignore")
        cols[1].download_button("CSV", report_csv, width="stretch", key="ghost_dl_csv",
                                file_name=f"meterwatch_{meter['meter_id']}_findings.csv", mime="text/csv",
                                icon=":material/table:", on_click="ignore")

    status = str(view.get("status") or "completed")
    pill = (f'<span class="mw-okpill"><i></i>{esc(status)}</span>' if status == "completed"
            else f'<span class="mw-warnpill">{esc(status)}</span>')
    subtitle = " · ".join(str(p) for p in (view.get("analysis_id"), meter.get("meter_id"), meter.get("meter_type"),
                                           meter.get("product")) if p)
    header("Analysis results", subtitle=subtitle, pill=pill, actions=actions, action_widths=(0.19, 0.11))

    st.markdown(
        '<div class="mw-kpis">'
        + kpi("Units", str(len(units)), f'{int((units["unit_type"] == "log").sum())} sequences · '
                                        f'{int((units["unit_type"] != "log").sum())} profile chunks')
        + kpi("Processed", str(len(reviewed)), "reviewed by the AI")
        + kpi("Anomalies", str(counts["anomaly"]), "to act on", STATUS["anomaly"]["text"])
        + kpi("Non-anomalies", str(counts["non_anomaly"]), "checked normal", STATUS["non_anomaly"]["text"])
        + kpi("To review", str(counts["needs_review"]), "your call", STATUS["needs_review"]["text"])
        + "</div>",
        unsafe_allow_html=True,
    )
    by = (view.get("llm") or meter.get("llm") or "the hybrid pipeline") + (" (recorded example)" if meter.get("example") else "")
    note = f"Analysis by {by}."
    if counts["dl_flagged"]:
        note += (f' {counts["dl_flagged"]} other sequence(s) are flagged by the DL model but were not reviewed by the AI '
                 "(see the triage chart below).")
    st.markdown(f'<div class="mw-meta">{esc(note)}</div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1, st.container(key="card_pie"):
        st.markdown("<h4>Verdict distribution</h4>", unsafe_allow_html=True)
        st.plotly_chart(charts.verdict_pie(counts), width="stretch", config={"displayModeBar": False})
        st.caption(f"{len(reviewed)} units with a final verdict")
    with c2, st.container(key="card_bar"):
        st.markdown("<h4>Anomalies by requirement</h4>", unsafe_allow_html=True)
        bars = _bars(found, ordered) or anomalies_by_rule(units)
        if bars:
            st.plotly_chart(charts.rules_bar(bars), width="stretch", config={"displayModeBar": False})
        else:
            st.markdown('<div class="mw-empty">No anomaly in this analysis.</div>', unsafe_allow_html=True)

    selected = (st.session_state.get("selected") or {}).get(meter["key"])
    if selected not in summaries:
        selected = None
    body, side = st.columns([1.9, 1]) if selected else (st.container(), None)
    with body:
        anomalies = [(row, summaries[row["unit_id"]]) for _, row in found.iterrows() if row["display_label"] == "anomaly"]
        reviews = [(row, summaries[row["unit_id"]]) for _, row in found.iterrows() if row["display_label"] == "needs_review"]
        rules = sorted({key for _, info in anomalies + reviews for key in _rule_keys(info)})
        head, pick = st.columns([3, 1.1], vertical_alignment="bottom")
        with head:
            _section("Detected anomalies", len(anomalies), "anomaly")
        choice = pick.selectbox("Filter", ["All requirements", *rules], key=f'flt_{meter["key"]}',
                                label_visibility="collapsed")

        def keep(item):
            return choice == "All requirements" or choice in _rule_keys(item[1])

        _rows("a", meter, record, [item for item in anomalies if keep(item)], selected, bool(selected))
        _section("To review", len(reviews), "needs_review", "branches disagree or confidence below the threshold")
        _rows("r", meter, record, [item for item in reviews if keep(item)], selected, bool(selected))
        if not normal.empty:
            with st.expander(f"Checked as normal · {len(normal)} unit(s)", icon=":material/check_circle:"):
                _rows("n", meter, record, [(row, summaries[row["unit_id"]]) for _, row in normal.iterrows()],
                      selected, True)
    if side is not None:
        with side:
            row = units[units["unit_id"] == selected].iloc[0]
            _panel(meter, record, row, summaries[selected])

    st.markdown('<div style="height:18px"></div>', unsafe_allow_html=True)
    with st.container(key="card_dl"):
        st.markdown("<h4>Deep-learning triage</h4>", unsafe_allow_html=True)
        st.caption("Every event sequence with its DL score; above the dotted line it does not look like healthy-meter "
                   "behaviour. The reviewed ones carry their final verdict.")
        st.plotly_chart(charts.dl_scores(units[units["unit_type"] == "log"], view.get("dl_threshold")),
                        width="stretch", config={"displayModeBar": False})

    truth = meter.get("truth")
    if truth is not None:
        st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
        with st.container(key="card_truth"):
            st.markdown("<h4>Check against the injected anomalies</h4>", unsafe_allow_html=True)
            st.caption("Synthetic example meter: these anomalies were injected on purpose, so we can tell what the "
                       "analysis found and what it left out.")
            if truth:
                st.dataframe(_truth_check(truth, found, units, record), hide_index=True, width="stretch",
                             column_config={"Injected anomaly": st.column_config.TextColumn(width="medium"),
                                            "Outcome": st.column_config.TextColumn(width="medium")})
            else:
                st.caption("Healthy reference meter: no anomaly was injected, so any anomaly reported is a false alarm.")

    st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
    with st.expander("Technical view · every unit the AI reviewed", icon=":material/data_table:"):
        if reviewed.empty:
            st.caption("No unit was reviewed by the AI.")
        else:
            st.markdown(unit_table(reviewed.sort_values("unit_id")), unsafe_allow_html=True)
