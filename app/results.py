"""Turn a pipeline run directory into a compact, path-free view model, and derive dashboard data."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

LABELS = ("anomaly", "needs_review", "non_anomaly")
_RULE = re.compile(r"[A-Z]+-REQ-[A-Z]+-\d+")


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


def _candidate(raw: Any) -> dict[str, Any]:
    """Title, issue type and violated rule of one anomaly candidate (non-breaking hyphens normalised)."""
    if not isinstance(raw, dict):
        return {"title": _text(raw), "issue_type": None, "rule": None}
    refs = " ".join(str(ref) for ref in raw.get("evidence_refs") or []).replace("‑", "-")
    rule = _RULE.search(str(raw.get("violated_rule") or "").replace("‑", "-")) or _RULE.search(refs)
    return {"title": _text(raw.get("title") or raw), "issue_type": raw.get("issue_type"),
            "rule": rule.group(0) if rule else None}


_QUOTE = re.compile(r"candidate\.evidence\[(\d+)\]\.quote")


def _judgements(run: Path, unit_id: str) -> list[dict[str, Any]]:
    """What the LLM judge said about each candidate of a unit, from its last iteration: the detector's title,
    explanation, rule, severity and evidence quotes, and the judge's verdict, reason and confidence."""
    folder = run / "rag" / "judge" / unit_id
    files = sorted(folder.glob("llm_judge_i*.json"), key=lambda path: int(re.sub(r"\D", "", path.stem) or 0))
    if not files:
        return []
    out = []
    for item in _read_json(files[-1]).get("judged_detections") or []:
        nested = item.get("candidate") if isinstance(item.get("candidate"), dict) else {}

        def field(name: str, item=item, nested=nested) -> Any:
            return item.get(f"candidate.{name}", nested.get(name))

        quotes = [str(e.get("quote")) for e in nested.get("evidence") or [] if isinstance(e, dict) and e.get("quote")]
        quotes += [str(item[key]) for key in sorted(item, key=lambda k: int(_QUOTE.fullmatch(k).group(1))
                                                     if _QUOTE.fullmatch(k) else -1) if _QUOTE.fullmatch(key)]
        rule = _RULE.search(str(field("violated_rule") or "").replace("‑", "-"))
        out.append({
            "title": _text(field("title")), "explanation": _text(field("explanation")),
            "issue_type": field("issue_type"), "severity": field("severity") or item.get("severity"),
            "rule": rule.group(0) if rule else None, "evidence": quotes[:4],
            "verdict": item.get("verdict"), "reason": _text(item.get("reason_of_verdict")),
            "judge_confidence": item.get("judge_confidence"),
        })
    return out[:5]


def _duration_s(tool_runs: list[dict[str, Any]]) -> float | None:
    stamps = []
    for row in tool_runs:
        for key in ("started_at", "completed_at"):
            try:
                stamps.append(datetime.fromisoformat(str(row[key])))
            except (KeyError, TypeError, ValueError):
                continue
    return (max(stamps) - min(stamps)).total_seconds() if len(stamps) >= 2 else None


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
        if unit_type == "log":
            index, start, end = unit.get("sequence_index"), unit.get("start_event_index"), unit.get("end_event_index")
        else:
            index, start = unit.get("chunk_index"), unit.get("start_row")
            end = unit.get("end_row_exclusive") - 1 if isinstance(unit.get("end_row_exclusive"), int) else None
        row = {
            "unit_id": unit_id,
            "unit_type": unit_type,
            "index": index,
            "start": start,
            "end": end,
            "source": str(unit.get("source") or "").split("__", 1)[-1].replace("_", " "),
            "final_label": unit.get("final_label"),
            "processing_status": unit.get("processing_status"),
            "confidence": unit.get("confidence"),
            "reason": _text(unit.get("reason_summary")),
            "candidates": [_text(c) for c in unit.get("anomaly_candidates") or [] if c],
            "candidate_details": [_candidate(c) for c in unit.get("anomaly_candidates") or [] if c],
            "evidence": _text(unit.get("evidence")),
            "evidence_refs": [_text(e) for e in unit.get("evidence_refs") or []][:8],
            "time": _text(unit.get("time")),
            "dl_score": score,
            "dl_is_anomaly": decision.get("is_anomaly"),
            "iterations": unit.get("iteration_count"),
            "judged": _judgements(run, unit_id) if unit.get("final_label") else [],
        }
        if unit_type == "log" and unit_id in windows:
            row["events"] = [
                {
                    "timestamp": events[i].get("event_timestamp"),
                    "log": events[i].get("log_type"),
                    "event": f'{events[i].get("event_id")}: {events[i].get("event_name")}',
                }
                for i in windows[unit_id].get("event_indices", []) if i in events
            ]
            stamps = sorted(str(e["timestamp"]) for e in row["events"] if e["timestamp"])
            row["start_time"], row["end_time"] = (stamps[0], stamps[-1]) if stamps else (None, None)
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
        "duration_s": _duration_s(_read_jsonl(run / "shared_memory" / "tool_runs.jsonl")),
        "summary": report.get("summary") or {},
        "units": units,
    }


# ------------------------------------------------------------------ dashboard data

def units_frame(view: dict[str, Any]) -> pd.DataFrame:
    """Units with a ``display_label``: the final verdict or, for log sequences the AI did not review,
    ``dl_flagged`` / ``dl_below`` (DL score above / under the calibrated threshold); else ``not_analyzed``."""
    units = pd.DataFrame(view.get("units") or [])
    if units.empty:
        return units
    for column in ("index", "start", "end", "candidate_details", "processing_status", "dl_score", "events", "judged",
                   "start_time", "end_time", "candidates", "reason", "evidence", "confidence", "iterations"):
        if column not in units:
            units[column] = None
    labels = units["final_label"].astype(object).where(units["final_label"].notna(), "not_analyzed")
    threshold = view.get("dl_threshold")
    if threshold:
        scores = pd.to_numeric(units["dl_score"], errors="coerce")
        pending = labels.eq("not_analyzed") & scores.notna()
        labels = labels.mask(pending & (scores < threshold), "dl_below").mask(pending & (scores >= threshold), "dl_flagged")
    units["display_label"] = labels
    units["failed"] = units["processing_status"].eq("failed")
    return units


def verdict_counts(units: pd.DataFrame) -> dict[str, int]:
    labels = units["display_label"] if not units.empty else pd.Series(dtype=object)
    counts = {key: int((labels == key).sum()) for key in (*LABELS, "dl_flagged", "dl_below", "not_analyzed")}
    counts["failed"] = int(units["failed"].sum()) if not units.empty else 0
    return counts


def anomalies_by_rule(units: pd.DataFrame) -> list[tuple[str, int]]:
    """Anomalous units per violated rule (or issue type); DL-only anomalies have their own bar."""
    counts: dict[str, int] = {}
    for _, row in units[units["display_label"] == "anomaly"].iterrows():
        details = row["candidate_details"] if isinstance(row["candidate_details"], list) else []
        keys = {d.get("rule") or (d.get("issue_type") or "other").replace("_", " ") for d in details}
        if not keys:  # older recorded runs carry only candidate titles
            keys = {"RAG finding"} if isinstance(row.get("candidates"), list) and row["candidates"] else {"DL only"}
        for key in keys:
            counts[key] = counts.get(key, 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


# ------------------------------------------------------------------ findings

def unit_rules(row: pd.Series | dict[str, Any]) -> list[str]:
    """Requirement ids behind one verdict: structured candidates first, then any id quoted in the text."""
    details = row.get("candidate_details") if isinstance(row.get("candidate_details"), list) else []
    judged = row.get("judged") if isinstance(row.get("judged"), list) else []
    ordered = [j["rule"] for j in judged if j.get("rule") and j.get("verdict") != "false_positive"]
    ordered += [d["rule"] for d in details if d.get("rule")]
    candidates = row.get("candidates") if isinstance(row.get("candidates"), list) else []
    for text in (*candidates, row.get("reason"), row.get("evidence")):
        for rule in _RULE.findall(str(text or "").replace("‑", "-")):
            ordered.append(rule)
    return list(dict.fromkeys(ordered))


def unit_codes(row: pd.Series | dict[str, Any]) -> list[str]:
    """Event codes of a log sequence, most frequent first."""
    events = row.get("events") if isinstance(row.get("events"), list) else []
    counts: dict[str, int] = {}
    for event in events:
        code = str(event.get("event", "")).split(":", 1)[0].strip()
        if code:
            counts[code] = counts.get(code, 0) + 1
    return sorted(counts, key=lambda code: -counts[code])


def dominant_events(row: pd.Series | dict[str, Any], top: int = 3) -> str:
    events = row.get("events") if isinstance(row.get("events"), list) else []
    counts: dict[str, int] = {}
    for event in events:
        name = str(event.get("event", "")).split(":", 1)[-1].strip()
        counts[name] = counts.get(name, 0) + 1
    ranked = sorted(counts.items(), key=lambda item: -item[1])[:top]
    return ", ".join(f"{name} ×{count}" if count > 1 else name for name, count in ranked)


def findings(units: pd.DataFrame) -> pd.DataFrame:
    """Units an engineer has to act on: anomalies first, then reviews, most confident first."""
    if units.empty:
        return units
    rows = units[units["display_label"].isin(["anomaly", "needs_review"])].copy()
    rows["_order"] = rows["display_label"].map({"anomaly": 0, "needs_review": 1})
    rows["_conf"] = pd.to_numeric(rows["confidence"], errors="coerce").fillna(0)
    return rows.sort_values(["_order", "_conf"], ascending=[True, False]).drop(columns=["_order", "_conf"])
