from __future__ import annotations

from typing import Iterable

from meterwatch.contracts import AnalysisUnit, CanonicalManifest
from .builder import (
    ANALYSIS_UNIT_SCHEMA_VERSION,
    STRIDE_V1,
    WINDOW_SIZE_V1,
    expected_sequence_count,
)


def validate_manifest_event_count(
    *,
    manifest: CanonicalManifest,
    event_indices: list[int],
) -> None:
    if manifest.canonicalization.event_count != len(event_indices):
        raise ValueError(
            "canonical_manifest.json event_count does not match "
            "canonical_events.jsonl."
        )

    expected = list(range(len(event_indices)))
    if event_indices != expected:
        raise ValueError(
            "Canonical event indices must be contiguous from 0 to N-1 "
            "before sequence construction."
        )


def validate_analysis_units(
    *,
    analysis_id: str,
    event_indices: list[int],
    units: Iterable[AnalysisUnit],
    context_before: int | None = None,
    context_after: int | None = None,
) -> dict:
    """
    Cross-file validation for AnalysisUnit v1.0.

    This validates not only each Pydantic object, but also the exact sequence
    schedule against canonical_events.jsonl.
    """
    expected_count = expected_sequence_count(len(event_indices))
    actual_count = 0
    previous_unit_id: str | None = None

    for sequence_index, unit in enumerate(units):
        actual_count += 1

        if unit.schema_version != ANALYSIS_UNIT_SCHEMA_VERSION:
            raise ValueError(
                f"{unit.analysis_unit_id}: schema_version must be "
                f"{ANALYSIS_UNIT_SCHEMA_VERSION}."
            )

        if unit.analysis_id != analysis_id:
            raise ValueError(
                f"{unit.analysis_unit_id}: analysis_id does not match "
                f"{analysis_id!r}."
            )

        expected_id = f"seq_{sequence_index:05d}"
        if unit.analysis_unit_id != expected_id:
            raise ValueError(
                f"Expected analysis_unit_id={expected_id}, "
                f"got {unit.analysis_unit_id}."
            )

        if unit.sequence_index != sequence_index:
            raise ValueError(
                f"{unit.analysis_unit_id}: sequence_index must be {sequence_index}."
            )

        if unit.window_size != WINDOW_SIZE_V1:
            raise ValueError(
                f"{unit.analysis_unit_id}: window_size must be {WINDOW_SIZE_V1}."
            )

        if unit.stride != STRIDE_V1:
            raise ValueError(
                f"{unit.analysis_unit_id}: stride must be {STRIDE_V1}."
            )

        start_pos = sequence_index * STRIDE_V1
        expected_core = event_indices[start_pos:start_pos + WINDOW_SIZE_V1]

        if unit.event_indices != expected_core:
            raise ValueError(
                f"{unit.analysis_unit_id}: core event_indices do not match "
                "the canonical v1 sliding-window schedule."
            )

        if expected_core:
            if unit.start_event_index != expected_core[0]:
                raise ValueError(
                    f"{unit.analysis_unit_id}: incorrect start_event_index."
                )
            if unit.end_event_index != expected_core[-1]:
                raise ValueError(
                    f"{unit.analysis_unit_id}: incorrect end_event_index."
                )

        before = unit.context.before_event_indices
        after = unit.context.after_event_indices

        if before and before[-1] != unit.start_event_index - 1:
            raise ValueError(
                f"{unit.analysis_unit_id}: before context must end immediately "
                "before the core."
            )
        if any(b != a + 1 for a, b in zip(before, before[1:])):
            raise ValueError(
                f"{unit.analysis_unit_id}: before context must preserve "
                "contiguous canonical order."
            )

        if after and after[0] != unit.end_event_index + 1:
            raise ValueError(
                f"{unit.analysis_unit_id}: after context must start immediately "
                "after the core."
            )
        if any(b != a + 1 for a, b in zip(after, after[1:])):
            raise ValueError(
                f"{unit.analysis_unit_id}: after context must preserve "
                "contiguous canonical order."
            )

        if context_before is not None:
            before_start = max(0, start_pos - context_before)
            expected_before = event_indices[before_start:start_pos]
            if before != expected_before:
                raise ValueError(
                    f"{unit.analysis_unit_id}: before context does not match "
                    f"context_before={context_before}."
                )

        if context_after is not None:
            end_pos = start_pos + WINDOW_SIZE_V1
            expected_after = event_indices[
                end_pos:min(len(event_indices), end_pos + context_after)
            ]
            if after != expected_after:
                raise ValueError(
                    f"{unit.analysis_unit_id}: after context does not match "
                    f"context_after={context_after}."
                )

        if previous_unit_id == unit.analysis_unit_id:
            raise ValueError("Duplicate analysis_unit_id.")
        previous_unit_id = unit.analysis_unit_id

    if actual_count != expected_count:
        raise ValueError(
            f"Expected {expected_count} analysis units, got {actual_count}."
        )

    return {
        "status": "valid",
        "analysis_id": analysis_id,
        "event_count": len(event_indices),
        "sequence_count": actual_count,
        "window_size": WINDOW_SIZE_V1,
        "stride": STRIDE_V1,
    }
