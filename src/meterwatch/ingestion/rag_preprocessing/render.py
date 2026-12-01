from __future__ import annotations

from collections import Counter
from typing import Dict, Iterable, List

from meterwatch.contracts import AnalysisUnit, CanonicalEvent


VIEW_SCHEMA_VERSION = "1.0"


def event_to_structured(event: CanonicalEvent) -> dict:
    return {
        "event_index": event.event_index,
        "event_uid": event.event_uid,
        "log_type": event.log_type,
        "event_timestamp": event.event_timestamp,
        "event_id": event.event_id,
        "event_name": event.event_name,
        "source_position": event.source_position,
    }


def event_to_text(event: CanonicalEvent) -> str:
    timestamp = event.event_timestamp or "UNKNOWN_TIMESTAMP"
    event_id = "UNKNOWN" if event.event_id is None else str(event.event_id)
    return (
        f"[event_index={event.event_index}] "
        f"timestamp={timestamp} | "
        f"log_type={event.log_type} | "
        f"event_id={event_id} | "
        f"event_name={event.event_name}"
    )


def render_events(events: Iterable[CanonicalEvent]) -> str:
    return "\n".join(event_to_text(event) for event in events)


def _unique_in_order(values):
    seen = set()
    out = []
    for value in values:
        key = ("__NONE__" if value is None else str(value))
        if key in seen:
            continue
        seen.add(key)
        out.append(value)
    return out


def _observed_terms(core_events: List[CanonicalEvent]) -> dict:
    ids = [event.event_id for event in core_events if event.event_id is not None]
    names = [event.event_name for event in core_events]
    log_types = [event.log_type for event in core_events]

    id_counts = Counter(str(v) for v in ids)
    name_counts = Counter(names)

    return {
        "event_ids": _unique_in_order(ids),
        "event_names": _unique_in_order(names),
        "log_types": _unique_in_order(log_types),
        "repeated_event_ids": {
            key: count for key, count in id_counts.items() if count > 1
        },
        "repeated_event_names": {
            key: count for key, count in name_counts.items() if count > 1
        },
    }


def build_sequence_view(
    *,
    analysis_id: str,
    unit: AnalysisUnit,
    events_by_index: Dict[int, CanonicalEvent],
) -> dict:
    core_events = [events_by_index[idx] for idx in unit.event_indices]
    before_events = [
        events_by_index[idx] for idx in unit.context.before_event_indices
    ]
    after_events = [
        events_by_index[idx] for idx in unit.context.after_event_indices
    ]

    core_text = render_events(core_events)
    before_text = render_events(before_events)
    after_text = render_events(after_events)

    combined_parts = []
    if before_text:
        combined_parts.append("=== CONTEXT BEFORE ===\n" + before_text)
    combined_parts.append("=== CORE ANALYSIS UNIT ===\n" + core_text)
    if after_text:
        combined_parts.append("=== CONTEXT AFTER ===\n" + after_text)

    return {
        "schema_version": VIEW_SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "analysis_unit_id": unit.analysis_unit_id,
        "sequence_index": unit.sequence_index,
        "core": {
            "start_event_index": unit.start_event_index,
            "end_event_index": unit.end_event_index,
            "event_indices": list(unit.event_indices),
            "events": [event_to_structured(event) for event in core_events],
        },
        "context": {
            "before_event_indices": list(unit.context.before_event_indices),
            "before_events": [
                event_to_structured(event) for event in before_events
            ],
            "after_event_indices": list(unit.context.after_event_indices),
            "after_events": [
                event_to_structured(event) for event in after_events
            ],
        },
        "representations": {
            "core_text": core_text,
            "context_before_text": before_text,
            "context_after_text": after_text,
            "combined_text": "\n\n".join(combined_parts),
        },
        "observed_terms": _observed_terms(core_events),
    }
