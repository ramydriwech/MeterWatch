from __future__ import annotations

from collections.abc import Iterator

from meterwatch.contracts import AnalysisContext, AnalysisUnit


ANALYSIS_UNIT_SCHEMA_VERSION = "1.0"
WINDOW_SIZE_V1 = 20
STRIDE_V1 = 5
DEFAULT_CONTEXT_BEFORE = 5
DEFAULT_CONTEXT_AFTER = 5


def expected_sequence_count(
    event_count: int,
    *,
    window_size: int = WINDOW_SIZE_V1,
    stride: int = STRIDE_V1,
) -> int:
    if event_count < 0:
        raise ValueError("event_count must be >= 0.")
    if window_size <= 0:
        raise ValueError("window_size must be > 0.")
    if stride <= 0:
        raise ValueError("stride must be > 0.")
    if event_count < window_size:
        return 0
    return ((event_count - window_size) // stride) + 1


def _analysis_unit_id(sequence_index: int) -> str:
    if sequence_index < 0:
        raise ValueError("sequence_index must be >= 0.")
    # Stable v1 format used across the project.
    return f"seq_{sequence_index:05d}"


def iter_analysis_units_from_indices(
    *,
    analysis_id: str,
    event_indices: list[int],
    context_before: int = DEFAULT_CONTEXT_BEFORE,
    context_after: int = DEFAULT_CONTEXT_AFTER,
) -> Iterator[AnalysisUnit]:
    """
    Build the frozen AnalysisUnit v1.0 windows.

    Important:
    - Core window is fixed to 20 events.
    - Stride is fixed to 5 events.
    - Canonical order comes from event_indices; timestamps are not consulted.
    - Only complete 20-event core windows are emitted.
    - Context is supplementary and never part of the core.
    """
    if not analysis_id.strip():
        raise ValueError("analysis_id cannot be empty.")
    if context_before < 0 or context_after < 0:
        raise ValueError("context sizes must be >= 0.")

    expected = list(range(len(event_indices)))
    if event_indices != expected:
        raise ValueError(
            "event_indices must already be canonical and contiguous from 0 to N-1."
        )

    n = len(event_indices)
    count = expected_sequence_count(n)

    for sequence_index in range(count):
        start_pos = sequence_index * STRIDE_V1
        end_pos_exclusive = start_pos + WINDOW_SIZE_V1

        core = event_indices[start_pos:end_pos_exclusive]
        if len(core) != WINDOW_SIZE_V1:
            # Defensive only: expected_sequence_count() prevents this.
            break

        before_start = max(0, start_pos - context_before)
        before = event_indices[before_start:start_pos]

        after_end = min(n, end_pos_exclusive + context_after)
        after = event_indices[end_pos_exclusive:after_end]

        yield AnalysisUnit(
            schema_version=ANALYSIS_UNIT_SCHEMA_VERSION,
            analysis_id=analysis_id,
            analysis_unit_id=_analysis_unit_id(sequence_index),
            sequence_index=sequence_index,
            start_event_index=core[0],
            end_event_index=core[-1],
            event_indices=core,
            window_size=WINDOW_SIZE_V1,
            stride=STRIDE_V1,
            context=AnalysisContext(
                before_event_indices=before,
                after_event_indices=after,
            ),
        )
