from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from meterwatch.memory.analysis_state.external_journal import ExternalToolJournal
from meterwatch.memory.analysis_state.store import (
    load_raw_state_payload,
    safe_analysis_id,
    state_path,
)

TOOL_NAME = "Display_Results"
TOOL_VERSION = "1.0.0"
DEFAULT_OUTPUT_ROOT = Path("data/processed")
REPORT_DIRNAME = "reports"
MARKDOWN_REPORT_FILENAME = "detection_report.md"
JSON_REPORT_FILENAME = "detection_report.json"

GLOBAL_TABLE_COLUMNS = (
    "Type",
    "Unit ID",
    "Source",
    "Status",
    "Result",
    "Confidence",
    "Iteration",
    "Summary",
)
ANOMALY_TABLE_COLUMNS = (
    "Type",
    "Unit ID",
    "Source",
    "Confidence",
    "Time",
    "Summary",
    "Candidates",
    "Evidence",
)

_LABEL_FIELDS = ("label", "final_label", "result", "verdict")
_CONFIDENCE_FIELDS = ("confidence", "final_confidence")
_SUMMARY_FIELDS = (
    "reason_summary",
    "summary",
    "reason",
    "reason_of_verdict",
    "message",
    "description",
)
_TIME_FIELDS = (
    "timestamp",
    "event_timestamp",
    "error_timestamp",
    "time",
    "time_range",
    "start_time",
    "end_time",
    "start",
    "end",
)


def generate_report(
    *,
    analysis_id: str,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    journal: bool = True,
) -> dict[str, Any]:
    """Generate deterministic Markdown and JSON reports from Shared Memory v3.

    This function only reads analysis_state.json from Shared Memory. It may
    append external journal records and writes report artifacts outside the
    shared_memory directory.
    """
    safe_id = safe_analysis_id(analysis_id)
    root = Path(output_root).expanduser().resolve()
    state_file = state_path(root, safe_id)
    reporter = (
        ExternalToolJournal(
            output_root=root,
            analysis_id=safe_id,
            tool_name=TOOL_NAME,
        )
        if journal
        else None
    )
    if reporter:
        reporter.start(inputs={"analysis_id": safe_id, "output_root": str(root)})

    try:
        state = load_raw_state_payload(state_file)
        stored_id = str(state.get("analysis_id") or "").strip()
        if stored_id and stored_id != safe_id:
            raise ValueError(
                f"analysis_state.json analysis_id={stored_id!r} does not match {safe_id!r}"
            )

        report = build_report_payload(state=state, state_file=state_file)
        report_dir = state_file.parent.parent / REPORT_DIRNAME
        report_dir.mkdir(parents=True, exist_ok=True)
        markdown_path = report_dir / MARKDOWN_REPORT_FILENAME
        json_path = report_dir / JSON_REPORT_FILENAME

        markdown_path.write_text(render_markdown(report), encoding="utf-8")
        json_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        if reporter:
            metadata = {
                "total_units": report["summary"]["total_units"],
                "anomaly_count": report["summary"]["anomalies"],
            }
            reporter.artifact(
                markdown_path,
                kind="detection_report_markdown",
                metadata=metadata,
            )
            reporter.artifact(
                json_path,
                kind="detection_report_json",
                metadata=metadata,
            )
            reporter.finish("success")

        return {
            "status": "success",
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "analysis_id": report["analysis_id"],
            "report_path": str(markdown_path.resolve()),
            "json_report_path": str(json_path.resolve()),
            "summary": report["summary"],
            "anomaly_count": report["summary"]["anomalies"],
            "all_units": report["all_units"],
            "anomalies": report["anomalies"],
        }
    except Exception as exc:
        if reporter:
            try:
                reporter.finish("failed", error=f"{type(exc).__name__}: {exc}")
            except Exception:
                pass
        raise


def build_report_payload(*, state: Mapping[str, Any], state_file: str | Path) -> dict[str, Any]:
    analysis_id = str(state.get("analysis_id") or "")
    request = _request_summary(_as_mapping(state.get("request")))
    errors_summary = _errors_summary(_as_mapping(state.get("errors")))

    all_units = [
        *[
            _normalize_log_unit(unit_id, _as_mapping(unit))
            for unit_id, unit in _sorted_log_items(_as_mapping(state.get("logs")))
        ],
        *[
            _normalize_non_log_unit(unit_id, _as_mapping(unit))
            for unit_id, unit in _sorted_non_log_items(_as_mapping(state.get("non_logs")))
        ],
    ]
    anomalies = [_anomaly_row(unit) for unit in all_units if unit["final_label"] == "anomaly"]
    warnings = [
        warning
        for unit in all_units
        for warning in unit.get("warnings", [])
    ]
    summary = _summary_counts(all_units)

    return {
        "analysis_id": analysis_id,
        "schema_version": state.get("schema_version"),
        "state_path": str(Path(state_file).expanduser().resolve()),
        "request": request,
        "summary": summary,
        "all_units": all_units,
        "anomalies": anomalies,
        "warnings": warnings,
        "errors_summary": errors_summary,
    }


def render_markdown(report: Mapping[str, Any]) -> str:
    request = _as_mapping(report.get("request"))
    summary = _as_mapping(report.get("summary"))
    all_units = list(report.get("all_units") or [])
    anomalies = list(report.get("anomalies") or [])
    errors = _as_mapping(report.get("errors_summary"))

    lines = [
        "# Detection Report",
        "",
        f"Analysis ID: {_display(report.get('analysis_id'))}",
        f"Product: {_display(request.get('product'))}",
        f"Meter: {_display(request.get('meter'))}",
        f"Meter Type: {_display(request.get('meter_type'))}",
        f"Time Range: {_display(request.get('time_range'))}",
        "",
        "## Summary",
        "",
        _markdown_table(
            ("Metric", "Value"),
            [
                ("Total units", summary.get("total_units")),
                ("Logs", summary.get("total_logs")),
                ("Non-Logs", summary.get("total_non_logs")),
                ("Completed", summary.get("completed")),
                ("Pending", summary.get("pending")),
                ("Processing", summary.get("processing")),
                ("Failed", summary.get("failed")),
                ("Anomalies", summary.get("anomalies")),
                ("Anomaly candidates", summary.get("anomaly_candidates")),
                ("Non-Anomalies", summary.get("non_anomalies")),
                ("Needs Review", summary.get("needs_review")),
                ("Units without final result", summary.get("without_final_result")),
            ],
        ),
        "",
        "## Global Detection Results",
        "",
        _markdown_table(
            GLOBAL_TABLE_COLUMNS,
            [
                (
                    unit.get("unit_type"),
                    unit.get("unit_id"),
                    unit.get("source"),
                    unit.get("processing_status"),
                    unit.get("final_label") or "-",
                    _format_confidence(unit.get("confidence")),
                    unit.get("current_iteration"),
                    unit.get("reason_summary") or "-",
                )
                for unit in all_units
            ],
        ),
        "",
        "## Detected Anomalies",
        "",
        _markdown_table(
            ANOMALY_TABLE_COLUMNS,
            [
                (
                    unit.get("unit_type"),
                    unit.get("unit_id"),
                    unit.get("source"),
                    _format_confidence(unit.get("confidence")),
                    unit.get("time") or "-",
                    unit.get("reason_summary") or "-",
                    unit.get("anomaly_candidate_summary") or "-",
                    unit.get("evidence") or "-",
                )
                for unit in anomalies
            ],
        ),
    ]
    if not anomalies:
        lines.extend(["", "No detected anomalies."])

    warnings = list(report.get("warnings") or [])
    if warnings:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {_display(item)}" for item in warnings)

    lines.extend([
        "",
        "## Errors Summary",
        "",
        _markdown_table(
            ("Metric", "Value"),
            [
                ("Errors", errors.get("count", 0)),
                ("Fatal errors", errors.get("fatal_count", 0)),
                ("Last error", _last_error_text(errors.get("last_error"))),
            ],
        ),
        "",
    ])
    return "\n".join(lines)


def _normalize_log_unit(unit_id: str, unit: Mapping[str, Any]) -> dict[str, Any]:
    sequence = _as_mapping(unit.get("sequence"))
    base = _normalize_unit(
        unit_type="LOG",
        unit_id=unit_id,
        source="logs",
        unit=unit,
    )
    base["sequence_index"] = _int_or_none(sequence.get("sequence_index"))
    base["start_event_index"] = _int_or_none(sequence.get("start_event_index"))
    base["end_event_index"] = _int_or_none(sequence.get("end_event_index"))
    return base


def _normalize_non_log_unit(unit_id: str, unit: Mapping[str, Any]) -> dict[str, Any]:
    source = _as_mapping(unit.get("source"))
    source_label = (
        _clean_string(source.get("block_name"))
        or _basename(_clean_string(source.get("source_file")))
        or "non_logs"
    )
    base = _normalize_unit(
        unit_type="NON_LOG",
        unit_id=unit_id,
        source=source_label,
        unit=unit,
    )
    base["source_file"] = source.get("source_file")
    base["chunk_index"] = _int_or_none(source.get("chunk_index"))
    base["start_row"] = _int_or_none(source.get("start_row"))
    base["end_row_exclusive"] = _int_or_none(source.get("end_row_exclusive"))
    return base


def _normalize_unit(
    *,
    unit_type: str,
    unit_id: str,
    source: str,
    unit: Mapping[str, Any],
) -> dict[str, Any]:
    final_result = _as_mapping(unit.get("final_result"))
    has_final_result = bool(final_result)
    final_label = _final_label(final_result) if has_final_result else None
    processing_status = _clean_string(unit.get("status")) or "-"
    evidence_refs = _evidence_refs(final_result) if has_final_result else []
    anomaly_candidates = _anomaly_candidates(final_result) if has_final_result else []
    warnings: list[str] = []
    if processing_status == "failed" and final_label == "anomaly":
        warnings.append(
            f"{unit_type} {unit_id} has status=failed but final_result label=anomaly."
        )

    return {
        "unit_type": unit_type,
        "unit_id": unit_id,
        "source": source,
        "processing_status": processing_status,
        "final_label": final_label,
        "confidence": _final_confidence(final_result) if has_final_result else None,
        "current_iteration": _int_or_none(unit.get("current_iteration")),
        "iteration_count": len(list(unit.get("iterations") or [])),
        "reason_summary": _reason_summary(final_result) if has_final_result else None,
        "evidence_refs": evidence_refs,
        "evidence": _compact_evidence(evidence_refs),
        "anomaly_candidates": anomaly_candidates,
        "anomaly_candidate_count": len(anomaly_candidates),
        "anomaly_candidate_titles": [
            candidate["title"] for candidate in anomaly_candidates if candidate.get("title")
        ],
        "anomaly_candidate_summary": _candidate_summary(anomaly_candidates),
        "time": _time_value(final_result) if has_final_result else None,
        "final_result_status": final_result.get("status") if has_final_result else None,
        "result_ref": final_result.get("result_ref") if has_final_result else None,
        "decided_at": final_result.get("decided_at") if has_final_result else None,
        "has_final_result": has_final_result,
        "warnings": warnings,
    }


def _anomaly_row(unit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "unit_type": unit.get("unit_type"),
        "unit_id": unit.get("unit_id"),
        "source": unit.get("source"),
        "confidence": unit.get("confidence"),
        "time": unit.get("time"),
        "reason_summary": unit.get("reason_summary"),
        "anomaly_candidates": list(unit.get("anomaly_candidates") or []),
        "anomaly_candidate_count": unit.get("anomaly_candidate_count"),
        "anomaly_candidate_summary": unit.get("anomaly_candidate_summary"),
        "evidence_refs": list(unit.get("evidence_refs") or []),
        "evidence": unit.get("evidence"),
        "processing_status": unit.get("processing_status"),
        "result_ref": unit.get("result_ref"),
    }


def _summary_counts(units: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    status_counts: dict[str, int] = {}
    label_counts: dict[str, int] = {}
    for unit in units:
        status = _clean_string(unit.get("processing_status")) or "-"
        status_counts[status] = status_counts.get(status, 0) + 1
        label = _clean_string(unit.get("final_label"))
        if label:
            label_counts[label] = label_counts.get(label, 0) + 1

    processing_statuses = {
        "phase1_running",
        "evaluating",
        "rag_reanalysis_required",
        "llm_reanalysis_required",
        "dl_reanalysis_required",
        "extended_context_required",
        "running",
        "processing",
    }
    needs_review = sum(
        1
        for unit in units
        if unit.get("final_label") == "needs_review"
        or unit.get("processing_status") == "needs_review"
    )
    return {
        "total_units": len(units),
        "total_logs": sum(1 for unit in units if unit.get("unit_type") == "LOG"),
        "total_non_logs": sum(1 for unit in units if unit.get("unit_type") == "NON_LOG"),
        "completed": status_counts.get("completed", 0),
        "pending": status_counts.get("pending", 0),
        "processing": sum(status_counts.get(status, 0) for status in processing_statuses),
        "failed": status_counts.get("failed", 0),
        "anomalies": label_counts.get("anomaly", 0),
        "anomaly_candidates": sum(
            int(unit.get("anomaly_candidate_count") or 0)
            for unit in units
            if unit.get("final_label") == "anomaly"
        ),
        "non_anomalies": label_counts.get("non_anomaly", 0),
        "needs_review": needs_review,
        "without_final_result": sum(1 for unit in units if not unit.get("has_final_result")),
        "status_counts": dict(sorted(status_counts.items())),
        "label_counts": dict(sorted(label_counts.items())),
    }


def _request_summary(request: Mapping[str, Any]) -> dict[str, Any]:
    time_range = _as_mapping(request.get("time_range"))
    start = _clean_string(time_range.get("start"))
    end = _clean_string(time_range.get("end"))
    timezone = _clean_string(time_range.get("timezone"))
    if start or end:
        rendered_range = f"{start or '-'} to {end or '-'}"
        if timezone:
            rendered_range = f"{rendered_range} ({timezone})"
    else:
        rendered_range = None
    meter_ids = [
        str(value)
        for value in list(request.get("meter_ids") or [])
        if str(value or "").strip()
    ]
    raw_input_files = request.get("raw_input_files")
    input_files = (
        list(raw_input_files)
        if isinstance(raw_input_files, Sequence)
        and not isinstance(raw_input_files, (str, bytes, bytearray))
        else []
    )
    return {
        "product": request.get("product"),
        "meter": request.get("meter_id") or ", ".join(meter_ids) or None,
        "meter_ids": meter_ids,
        "meter_type": request.get("meter_type"),
        "time_range": rendered_range,
        "raw_input_files": input_files,
        "goal": request.get("goal") or request.get("user_goal"),
    }


def _errors_summary(errors: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "count": int(errors.get("count") or 0),
        "fatal_count": int(errors.get("fatal_count") or 0),
        "last_error": errors.get("last_error") if isinstance(errors.get("last_error"), Mapping) else None,
    }


def _sorted_log_items(logs: Mapping[str, Any]) -> list[tuple[str, Any]]:
    def key(item: tuple[str, Any]) -> tuple[int, int, str]:
        unit_id, unit = item
        sequence = _as_mapping(_as_mapping(unit).get("sequence"))
        sequence_index = _int_or_none(sequence.get("sequence_index"))
        tail = _numeric_tail(unit_id)
        return (
            0 if sequence_index is not None else 1,
            sequence_index if sequence_index is not None else tail if tail is not None else 10**12,
            unit_id,
        )

    return sorted(logs.items(), key=key)


def _sorted_non_log_items(non_logs: Mapping[str, Any]) -> list[tuple[str, Any]]:
    def key(item: tuple[str, Any]) -> tuple[int, str, str, int, str]:
        unit_id, unit = item
        source = _as_mapping(_as_mapping(unit).get("source"))
        tail = _numeric_tail(unit_id)
        chunk = _int_or_none(source.get("chunk_index"))
        return (
            tail if tail is not None else chunk if chunk is not None else 10**12,
            str(source.get("source_file") or ""),
            str(source.get("block_name") or ""),
            chunk if chunk is not None else 10**12,
            unit_id,
        )

    return sorted(non_logs.items(), key=key)


def _final_label(final_result: Mapping[str, Any]) -> str | None:
    summary = _as_mapping(final_result.get("summary"))
    raw = _first_present(final_result, _LABEL_FIELDS)
    if raw is None:
        raw = _first_present(summary, _LABEL_FIELDS)
    if raw is None:
        return None
    text = _clean_string(raw)
    if not text:
        return None
    normalized = text.lower().strip().replace("-", "_").replace(" ", "_")
    anomaly_values = {"anomaly", "anomaly_detected", "true_positive", "tp"}
    non_anomaly_values = {"non_anomaly", "no_anomaly", "normal", "false_positive", "fp"}
    review_values = {"needs_review", "need_review", "manual_review", "review_required"}
    if normalized in anomaly_values:
        return "anomaly"
    if normalized in non_anomaly_values:
        return "non_anomaly"
    if normalized in review_values:
        return "needs_review"
    return normalized


def _final_confidence(final_result: Mapping[str, Any]) -> float | None:
    summary = _as_mapping(final_result.get("summary"))
    value = _first_present(final_result, _CONFIDENCE_FIELDS)
    if value is None:
        value = _first_present(summary, _CONFIDENCE_FIELDS)
    return _number_or_none(value)


def _reason_summary(final_result: Mapping[str, Any]) -> str | None:
    summary = _as_mapping(final_result.get("summary"))
    for source in (summary, final_result):
        value = _first_present(source, _SUMMARY_FIELDS)
        if isinstance(value, Mapping) or (
            isinstance(value, Sequence)
            and not isinstance(value, (str, bytes, bytearray))
        ):
            continue
        text = _clean_string(value)
        if text:
            return _single_line(text, limit=260)
    return None


def _anomaly_candidates(final_result: Mapping[str, Any]) -> list[dict[str, Any]]:
    summary = _as_mapping(final_result.get("summary"))
    raw = final_result.get("anomaly_candidates")
    if raw is None:
        raw = summary.get("anomaly_candidates")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        return []
    output: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        title = _clean_string(item.get("title"))
        if not title:
            continue
        compact = {
            "candidate_id": _clean_string(item.get("candidate_id")),
            "issue_type": _clean_string(item.get("issue_type")),
            "title": _single_line(title, limit=120),
            "event_id": item.get("event_id"),
            "span": dict(item.get("span")) if isinstance(item.get("span"), Mapping) else None,
            "candidate_confidence": _number_or_none(item.get("candidate_confidence")),
            "judge_confidence": _number_or_none(item.get("judge_confidence")),
            "evidence_refs": [
                ref for ref in (_compact_ref(value) for value in list(item.get("evidence_refs") or []))
                if ref
            ],
        }
        output.append({key: value for key, value in compact.items() if value not in (None, "", [])})
        if len(output) >= 20:
            break
    return output


def _candidate_summary(candidates: Sequence[Mapping[str, Any]]) -> str | None:
    titles = [
        _single_line(str(candidate.get("title")), limit=80)
        for candidate in candidates
        if _clean_string(candidate.get("title"))
    ]
    if not titles:
        return None
    rendered = "; ".join(titles[:5])
    if len(titles) > 5:
        rendered += f"; +{len(titles) - 5} more"
    return rendered


def _evidence_refs(final_result: Mapping[str, Any]) -> list[str]:
    summary = _as_mapping(final_result.get("summary"))
    raw = final_result.get("evidence_refs")
    if raw is None:
        raw = summary.get("evidence_refs")
    if raw is None:
        raw = summary.get("evidence")
    values = raw if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)) else [raw]
    output: list[str] = []
    for value in values:
        ref = _compact_ref(value)
        if ref and ref not in output:
            output.append(ref)
    return output


def _time_value(final_result: Mapping[str, Any]) -> str | None:
    summary = _as_mapping(final_result.get("summary"))
    for source in (summary, final_result):
        if any(key in source for key in ("start", "end", "from", "to")):
            rendered = _render_time(source)
            if rendered:
                return rendered
        value = _first_present(source, _TIME_FIELDS)
        rendered = _render_time(value)
        if rendered:
            return rendered
    return None


def _render_time(value: Any) -> str | None:
    if isinstance(value, Mapping):
        start = _clean_string(value.get("start") or value.get("from"))
        end = _clean_string(value.get("end") or value.get("to"))
        if start or end:
            return f"{start or '-'} to {end or '-'}"
        return _single_line(json.dumps(dict(value), ensure_ascii=False, sort_keys=True), limit=120)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        parts = [_clean_string(item) for item in value]
        compact = [item for item in parts if item]
        if compact:
            return _single_line(", ".join(compact), limit=120)
        return None
    text = _clean_string(value)
    return _single_line(text, limit=120) if text else None


def _compact_ref(value: Any) -> str | None:
    if isinstance(value, Mapping):
        for key in ("ref_id", "id", "jira_key", "key", "source", "path", "document_id"):
            if key in value:
                return _compact_ref(value.get(key))
        return _single_line(json.dumps(dict(value), ensure_ascii=False, sort_keys=True), limit=80)
    text = _clean_string(value)
    if not text:
        return None
    return _single_line(_basename(text), limit=80)


def _compact_evidence(evidence_refs: Sequence[str]) -> str | None:
    if not evidence_refs:
        return None
    selected = list(evidence_refs[:8])
    suffix = " ..." if len(evidence_refs) > len(selected) else ""
    return ", ".join(selected) + suffix


def _first_present(source: Mapping[str, Any], keys: Sequence[str]) -> Any:
    for key in keys:
        if key in source and source.get(key) is not None:
            return source.get(key)
    return None


def _as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _clean_string(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return _format_number(value)
    text = str(value).strip()
    return text or None


def _single_line(value: str, *, limit: int) -> str:
    text = re.sub(r"\s+", " ", value).strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _number_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    else:
        try:
            number = float(str(value).strip())
        except (TypeError, ValueError):
            return None
    return number if math.isfinite(number) else None


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _numeric_tail(value: str) -> int | None:
    matches = re.findall(r"(\d+)", str(value or ""))
    if not matches:
        return None
    return int(matches[-1])


def _basename(value: str | None) -> str | None:
    text = _clean_string(value)
    if not text:
        return None
    return re.split(r"[\\/]", text)[-1] or text


def _format_confidence(value: Any) -> str:
    number = _number_or_none(value)
    if number is None:
        return "-"
    return _format_number(number)


def _format_number(value: int | float) -> str:
    number = float(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:.4f}".rstrip("0").rstrip(".")


def _display(value: Any) -> str:
    text = _clean_string(value)
    return text if text is not None else "-"


def _last_error_text(value: Any) -> str:
    if not isinstance(value, Mapping):
        return "-"
    source = _clean_string(value.get("source")) or "unknown"
    message = _clean_string(value.get("message")) or "-"
    return _single_line(f"{source}: {message}", limit=180)


def _markdown_table(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    header = "| " + " | ".join(_escape_markdown_cell(column) for column in columns) + " |"
    separator = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_escape_markdown_cell(_display(cell)) for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _escape_markdown_cell(value: Any) -> str:
    text = _single_line(str(value if value is not None else "-"), limit=180)
    return text.replace("|", "\\|")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m meterwatch.reporting.report",
        description="Generate deterministic detection reports from Analysis_State_Shared_Memory v3.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="Read analysis_state.json and write detection report artifacts.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--no-journal", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        try:
            result = generate_report(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                journal=not args.no_journal,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(
                json.dumps(
                    {
                        "status": "error",
                        "tool": TOOL_NAME,
                        "tool_version": TOOL_VERSION,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 2
        print(json.dumps(_cli_result(result), ensure_ascii=False, indent=2))
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


def _cli_result(result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": result.get("status"),
        "tool": result.get("tool"),
        "tool_version": result.get("tool_version"),
        "analysis_id": result.get("analysis_id"),
        "report_path": result.get("report_path"),
        "json_report_path": result.get("json_report_path"),
        "summary": result.get("summary"),
        "anomaly_count": result.get("anomaly_count"),
    }


if __name__ == "__main__":
    raise SystemExit(main())
