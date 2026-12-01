from __future__ import annotations

import json
from pathlib import Path

from .io import iter_jsonl


FORBIDDEN_PHASE1_KEYS = {
    "dl",
    "dl_result",
    "dl_detection",
    "reconstruction_error",
    "is_dl_anomaly",
    "fusion",
    "fusion_result",
}


def _walk_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def validate_sequence_views(
    *,
    analysis_id: str,
    sequence_views_path: str | Path,
    units,
) -> dict:
    expected_by_id = {unit.analysis_unit_id: unit for unit in units}
    seen = set()
    count = 0

    for row in iter_jsonl(sequence_views_path):
        count += 1
        unit_id = row.get("analysis_unit_id")
        if unit_id not in expected_by_id:
            raise ValueError(
                f"Unexpected analysis_unit_id in sequence view: {unit_id!r}."
            )
        if unit_id in seen:
            raise ValueError(f"Duplicate sequence view for {unit_id}.")
        seen.add(unit_id)

        unit = expected_by_id[unit_id]
        if row.get("analysis_id") != analysis_id:
            raise ValueError(f"{unit_id}: analysis_id mismatch.")
        if row.get("sequence_index") != unit.sequence_index:
            raise ValueError(f"{unit_id}: sequence_index mismatch.")

        core = row.get("core") or {}
        context = row.get("context") or {}

        if core.get("event_indices") != list(unit.event_indices):
            raise ValueError(f"{unit_id}: core event_indices mismatch.")
        if context.get("before_event_indices") != list(
            unit.context.before_event_indices
        ):
            raise ValueError(f"{unit_id}: before context mismatch.")
        if context.get("after_event_indices") != list(
            unit.context.after_event_indices
        ):
            raise ValueError(f"{unit_id}: after context mismatch.")

        core_events = core.get("events") or []
        if [e.get("event_index") for e in core_events] != list(unit.event_indices):
            raise ValueError(f"{unit_id}: structured core event order mismatch.")

        keys = {key.casefold() for key in _walk_keys(row)}
        forbidden = sorted(FORBIDDEN_PHASE1_KEYS & keys)
        if forbidden:
            raise ValueError(
                f"{unit_id}: RAG Phase-1 view contains forbidden DL/Fusion "
                f"fields: {forbidden}"
            )

    if count != len(units):
        raise ValueError(
            f"Expected {len(units)} sequence views, found {count}."
        )

    return {
        "status": "valid",
        "analysis_id": analysis_id,
        "sequence_count": count,
    }


def validate_auxiliary_catalog(path: str | Path, analysis_id: str) -> dict:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    payload = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("analysis_id") != analysis_id:
        raise ValueError("Auxiliary catalog analysis_id mismatch.")

    for entry in payload.get("blocks", []):
        path_text = str(entry.get("path", "")).casefold()
        # Event-log ownership belongs to canonical_event_builder. This guard
        # catches the common explicit event-log names without rejecting
        # unrelated scalar fields such as Alert_Events.
        if "event log" in path_text or path_text.endswith(" log"):
            raise ValueError(
                f"Event log leaked into auxiliary catalog: {entry.get('path')}"
            )

    return {
        "status": "valid",
        "analysis_id": analysis_id,
        "block_count": int(payload.get("block_count", 0)),
        "snapshot_count": int(payload.get("snapshot_count", 0)),
    }
