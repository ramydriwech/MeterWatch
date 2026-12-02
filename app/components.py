"""HTML building blocks of the app (donut, histogram, unit tables, run steps, sources).

Charts are plain HTML/CSS as in the design handoff: a ``conic-gradient`` donut and a
flex/grid histogram. Every mark carries a native tooltip (``title``) and every colour a label.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .theme import ACCENT, BRAND_GRADIENT, DISABLED, STATUS, SURFACE, esc, icon

# ------------------------------------------------------------------ verdict donut

DONUT_ORDER = (("anomaly", "Anomalies"), ("needs_review", "Needs review"), ("non_anomaly", "Non-anomalies"))


def verdict_donut(counts: dict[str, int]) -> str:
    total = sum(counts.get(key, 0) for key, _ in DONUT_ORDER)
    stops, start = [], 0.0
    for key, _ in DONUT_ORDER:
        share = counts.get(key, 0) / total * 100 if total else 0
        if share:
            # 0.6 % surface gap between segments
            stops.append(f'{STATUS[key]["color"]} {start:.2f}% {max(start, start + share - 0.6):.2f}%')
            stops.append(f'{SURFACE} {max(start, start + share - 0.6):.2f}% {start + share:.2f}%')
        start += share
    gradient = f"conic-gradient({', '.join(stops)})" if stops else f"conic-gradient({DISABLED} 0 100%)"
    pct = counts.get("anomaly", 0) / total * 100 if total else 0
    legend = []
    for key, name in DONUT_ORDER:
        n = counts.get(key, 0)
        share = n / total * 100 if total else 0
        legend.append(
            f'<div class="it" title="{esc(name)}: {n} unit(s)"><span class="sw" style="background:{STATUS[key]["color"]}"></span>'
            f'<div><div class="n">{STATUS[key]["icon"]} {esc(name)}</div><div class="c">{n} units · {share:.1f}%</div></div></div>'
        )
    failed = counts.get("failed", 0)
    legend.append(
        f'<div class="it"><span class="sw" style="background:{STATUS["not_analyzed"]["color"]}"></span>'
        f'<div><div class="n">Failed to treat</div><div class="c">{failed} units</div></div></div>'
    )
    return (
        '<div class="mw-card"><h4>Verdict distribution</h4><div class="mw-donutwrap">'
        f'<div style="position:relative;width:168px;height:168px" title="{total} units with a final verdict">'
        f'<div class="mw-donut" style="background:{gradient}"></div>'
        f'<div class="mw-donutc"><div class="v">{pct:.1f}%</div><div class="l">Anomalies</div></div></div>'
        f'<div class="mw-legend">{"".join(legend)}</div></div></div>'
    )


# ------------------------------------------------------------------ histogram

def anomaly_bars(items: list[tuple[str, int]], title: str = "Anomalies by violated rule") -> str:
    if not items:
        body = '<div class="mw-empty">No anomaly in this analysis.</div>'
    else:
        peak = max(count for _, count in items)
        bars = []
        for name, count in items[:6]:
            height = max(6, round(count / peak * 148))
            bars.append(
                f'<div class="mw-bar" title="{esc(name)}: {count} unit(s)"><div class="v">{count}</div>'
                f'<div class="b" style="height:{height}px"></div><div class="l">{esc(name.replace("_", " "))}</div></div>'
            )
        body = f'<div class="mw-bars">{"".join(bars)}</div>'
    return f'<div class="mw-card"><h4>{esc(title)}</h4>{body}</div>'


# ------------------------------------------------------------------ unit tables

_GRID = "grid-template-columns: 78px 54px 104px 118px minmax(150px,1fr) 52px minmax(230px,1.6fr) 104px"


def _confidence(value: Any) -> str:
    try:
        conf = float(value)
    except (TypeError, ValueError):
        conf = float("nan")
    if conf != conf:  # NaN: no confidence (e.g. profile units without candidate)
        return '<span class="mono">—</span>'
    if conf >= 0.75:
        bar, text = STATUS["anomaly"]["color"], STATUS["anomaly"]["text"]
    elif conf >= 0.55:
        bar, text = STATUS["needs_review"]["color"], STATUS["needs_review"]["text"]
    else:
        bar, text = STATUS["not_analyzed"]["color"], STATUS["not_analyzed"]["text"]
    return (f'<div class="mw-conf" style="color:{text}"><span class="tr"><i style="width:{conf * 100:.0f}%;'
            f'background:{bar}"></i></span>{conf:.2f}</div>')


def _num(value: Any) -> str:
    try:
        return str(int(value))
    except (TypeError, ValueError):
        return "—"


def _index(row: pd.Series) -> str:
    value = _num(row.get("index"))
    if value == "—":  # older recorded runs: seq_00012 / aux_xxx_0003
        digits = str(row["unit_id"]).rsplit("_", 1)[-1]
        value = str(int(digits)) if digits.isdigit() else "—"
    return value


def unit_table(rows: pd.DataFrame) -> str:
    head = ["unit_type", "index", "unit_id", "confidence", "anomaly_candidates", "count", "explanation", "event range"]
    out = [f'<div class="mw-tr h" style="{_GRID}">' + "".join(f"<div>{h}</div>" for h in head) + "</div>"]
    for _, row in rows.iterrows():
        is_log = row["unit_type"] == "log"
        candidates = row.get("candidates") if isinstance(row.get("candidates"), list) else []
        reason = row.get("reason") or ("Decided by the deep-learning branch." if not candidates else "")
        out.append(
            f'<div class="mw-tr" style="{_GRID}">'
            f'<div><span class="mw-type {"log" if is_log else "nonlog"}">{"LOG" if is_log else "NON_LOG"}</span></div>'
            f'<div class="mono">{_index(row)}</div>'
            f'<div class="mono id" title="{esc(row["unit_id"])}">{esc(row["unit_id"])}</div>'
            f'<div>{_confidence(row.get("confidence"))}</div>'
            f'<div class="cand">{esc(", ".join(candidates)) if candidates else "—"}</div>'
            f'<div class="cnt">{len(candidates)}</div>'
            f'<div class="ex">{esc(reason)}</div>'
            f'<div class="rng">{_num(row.get("start")) + " → " + _num(row.get("end")) if _num(row.get("start")) != "—" else "—"}</div></div>'
        )
    return f'<div class="mw-table"><div class="in">{"".join(out)}</div></div>'


def section_label(title: str, color: str, caption: str) -> str:
    return (f'<div class="mw-sect"><span class="sw" style="background:{color}"></span>'
            f'<span class="t">{esc(title)}</span><span class="c">{esc(caption)}</span></div>')


# ------------------------------------------------------------------ running card

RUN_STEPS = (
    ("Building canonical events and 20-event sequences", {"Canonical_Event_Builder", "Sequence_Builder", "RAG_Preprocessing"}),
    ("Scoring every sequence with the DL model", {"DL_Preprocessing", "DL_Detection"}),
    ("Retrieving knowledge and detecting with LLM agents",
     {"Sequence_Query_Builder", "Knowledge_Agent", "Search_FAISS", "Search_Jira", "Rerank_Evidence",
      "Expand_Evidence_Context", "Hybrid_Detector", "LLM_as_a_Judge", "Auxiliary_Detector_Adapter"}),
    ("Fusing both branches and building the report",
     {"Fusion_Agent", "Guided_DL_Reanalysis_Adapter", "Display_Results"}),
)


TOOL_LABEL = {
    "Canonical_Event_Builder": "Canonical events", "Sequence_Builder": "Sequence builder",
    "RAG_Preprocessing": "Profile blocks", "DL_Preprocessing": "DL features", "DL_Detection": "Deep-learning detection",
    "Sequence_Query_Builder": "Query builder", "Knowledge_Agent": "Knowledge agent", "Search_FAISS": "Specification search",
    "Search_Jira": "Incident search", "Rerank_Evidence": "Evidence rerank", "Expand_Evidence_Context": "Evidence context",
    "Hybrid_Detector": "Hybrid detector", "LLM_as_a_Judge": "LLM judge", "Auxiliary_Detector_Adapter": "Profile detector",
    "Fusion_Agent": "Fusion agent", "Guided_DL_Reanalysis_Adapter": "Guided re-analysis", "Display_Results": "Report",
}
UNIT_STAGES = ("Sequence_Query_Builder", "Knowledge_Agent", "Hybrid_Detector", "LLM_as_a_Judge", "Fusion_Agent")


def run_progress(rows: list[dict[str, Any]], state: dict[str, Any], n_logs: int, n_profiles: int,
                 elapsed_s: float) -> tuple[float, str]:
    """Share of the run done (0-1) and the status line, from the live tool journal and the analysis state."""
    tools_done = {row.get("tool_name") for row in rows if row.get("record_type") == "completed"}
    if "Display_Results" in tools_done:
        return 1.0, f"Report written · {elapsed_s:.0f} s"
    finished = {"completed", "failed"}
    logs_done = sum(unit.get("status") in finished for unit in (state.get("logs") or {}).values())
    profiles_done = sum(unit.get("status") in finished for unit in (state.get("non_logs") or {}).values())
    stage: dict[str, float] = {}
    for row in rows:
        unit, tool = row.get("analysis_unit_id"), row.get("tool_name")
        if unit and tool in UNIT_STAGES:
            done = row.get("record_type") == "completed"
            stage[unit] = max(stage.get(unit, 0.0), UNIT_STAGES.index(tool) + (1.0 if done else 0.5))
    total = max(n_logs + n_profiles, 1)
    in_progress = sum(min(value, len(UNIT_STAGES) - 1) / len(UNIT_STAGES) for value in stage.values())
    units_part = min(1.0, max(logs_done + profiles_done, in_progress) / total)
    prepared = 0.10 if "DL_Detection" in tools_done else (0.04 if rows else 0.0)
    share = min(0.99, prepared + 0.88 * units_part)
    last = rows[-1] if rows else {}
    unit = next((str(row["analysis_unit_id"]) for row in reversed(rows) if row.get("analysis_unit_id")), "")
    if "DL_Detection" not in tools_done:
        phase, unit = "Preparation", ""
    else:
        phase = "Log sequences" if unit.startswith("seq_") else "Load profiles" if unit.startswith("aux_") else "Review"
    parts = [phase, TOOL_LABEL.get(str(last.get("tool_name")), str(last.get("tool_name") or "starting"))]
    if unit:
        parts.append(unit)
    parts += [f"logs {min(logs_done, n_logs)}/{n_logs}", f"profiles {min(profiles_done, n_profiles)}/{n_profiles}",
              f"{elapsed_s:.0f} s"]
    return share, " · ".join(parts)


def progress_card(title: str, label: str, share: float, line: str, seen_tools: set[str], finished: bool = False) -> str:
    """Running analysis: status line with percentage and gradient bar (as in the original), then the steps."""
    reached = 0
    for index, (_, tools) in enumerate(RUN_STEPS):
        if seen_tools & tools:
            reached = index
    steps = []
    for index, (name, _) in enumerate(RUN_STEPS):
        state = "done" if finished or index < reached else ("cur" if index == reached else "todo")
        steps.append(f'<div class="mw-step {state}"><i></i>{esc(name)}</div>')
    mark = icon("check", 14, "#72DBAF") if finished else icon("spinner", 14, ACCENT, cls="mw-spin")
    return (f'<div class="mw-running"><div class="t">{esc(title)}</div><div class="s">{esc(label)}</div>'
            f'<div class="mw-progress" style="margin-bottom:18px"><div class="line">{mark}<span>{esc(line)}</span>'
            f'<span class="p">{share * 100:.0f} %</span></div><div class="bar"><i style="width:{share * 100:.1f}%"></i>'
            f'</div></div>{"".join(steps)}<div class="mw-note">{icon("info", 14)} Free LLM tiers are rate-limited: a unit '
            "takes about a minute.</div></div>")


# ------------------------------------------------------------------ chat sources

def _relevance_color(pct: float) -> str:
    if pct >= 85:
        return BRAND_GRADIENT
    return "#5AB8E8" if pct >= 70 else "#A9C8E2"


def source_rows(sources: list[dict[str, Any]]) -> str:
    rows = []
    for src in sources:
        pct = float(src.get("score", 0))
        rows.append(
            f'<div class="mw-src"><span class="mw-ext">{esc(src["ext"])}</span><div style="min-width:0">'
            f'<div class="n">{esc(src["name"])}</div><div class="m">{esc(src["meta"])}</div></div>'
            f'<div class="mw-rel" title="relative relevance {pct:.0f}%"><span class="tr"><i style="width:{pct:.0f}%;'
            f'background:{_relevance_color(pct)}"></i></span><span class="p">{pct:.0f}%</span></div></div>'
        )
    count = len(sources)
    return (f'<div class="mw-sources"><details open><summary>{icon("book", 15, ACCENT)} Sources: {count} '
            f'document{"s" if count != 1 else ""}<span class="x"></span></summary>{"".join(rows)}</details></div>')
