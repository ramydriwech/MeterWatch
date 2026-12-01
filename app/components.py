"""HTML building blocks of the app (donut, histogram, unit tables, run steps, sources).

Charts are plain HTML/CSS as in the design handoff: a ``conic-gradient`` donut and a
flex/grid histogram. Every mark carries a native tooltip (``title``) and every colour a label.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .theme import ACCENT, BRAND_GRADIENT, DISABLED, STATUS, esc, icon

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
            stops.append(f'#FFFFFF {max(start, start + share - 0.6):.2f}% {start + share:.2f}%')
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
        bar, text = STATUS["anomaly"]["color"], "#C24942"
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


def running_card(label: str, seen_tools: set[str], elapsed_s: float, finished: bool = False) -> str:
    reached = 0
    for index, (_, tools) in enumerate(RUN_STEPS):
        if seen_tools & tools:
            reached = index
    steps = []
    for index, (name, _) in enumerate(RUN_STEPS):
        state = "done" if finished or index < reached else ("cur" if index == reached else "todo")
        steps.append(f'<div class="mw-step {state}"><i></i>{esc(name)}</div>')
    return (f'<div class="mw-running"><div class="t">Running analysis</div><div class="s">{esc(label)}</div>'
            f'{"".join(steps)}<div class="mw-note">{icon("info", 14)} {elapsed_s:.0f}s elapsed · free LLM tiers are '
            'rate-limited, a unit takes about a minute.</div></div>')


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
