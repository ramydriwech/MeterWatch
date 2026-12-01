from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any, List

from .models import (
    ObservedFacts,
    SameTimestampGroup,
    TimestampOrderDecrease,
)


def _parse_iso_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None

    # CanonicalEvent timestamps are expected to be ISO-like. Handle trailing Z.
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"

    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def derive_observed_facts(view: dict[str, Any]) -> ObservedFacts:
    core_events = list((view.get("core") or {}).get("events") or [])
    observed_terms = view.get("observed_terms") or {}

    decreases: List[TimestampOrderDecrease] = []
    for previous, current in zip(core_events, core_events[1:]):
        prev_dt = _parse_iso_datetime(previous.get("event_timestamp"))
        curr_dt = _parse_iso_datetime(current.get("event_timestamp"))
        if prev_dt is None or curr_dt is None:
            continue

        # Avoid comparing offset-aware to naive timestamps.
        if (prev_dt.tzinfo is None) != (curr_dt.tzinfo is None):
            continue

        delta = (curr_dt - prev_dt).total_seconds()
        if delta < 0:
            decreases.append(
                TimestampOrderDecrease(
                    previous_event_index=int(previous["event_index"]),
                    current_event_index=int(current["event_index"]),
                    previous_event_timestamp=str(previous["event_timestamp"]),
                    current_event_timestamp=str(current["event_timestamp"]),
                    delta_seconds=float(delta),
                )
            )

    groups = defaultdict(list)
    for event in core_events:
        timestamp = event.get("event_timestamp")
        if timestamp:
            groups[str(timestamp)].append(int(event["event_index"]))

    same_timestamp_groups = [
        SameTimestampGroup(
            event_timestamp=timestamp,
            event_indices=indices,
        )
        for timestamp, indices in groups.items()
        if len(indices) >= 2
    ]

    return ObservedFacts(
        repeated_event_ids={
            str(k): int(v)
            for k, v in (observed_terms.get("repeated_event_ids") or {}).items()
        },
        repeated_event_names={
            str(k): int(v)
            for k, v in (
                observed_terms.get("repeated_event_names") or {}
            ).items()
        },
        timestamp_order_decreases=decreases,
        same_timestamp_groups=same_timestamp_groups,
    )
