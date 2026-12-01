from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from meterwatch.contracts import AnalysisUnit, CanonicalEvent, CanonicalManifest


def load_manifest(path: str | Path) -> CanonicalManifest:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return CanonicalManifest.model_validate_json(source.read_text(encoding="utf-8"))


def load_canonical_events(path: str | Path) -> Dict[int, CanonicalEvent]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    events: Dict[int, CanonicalEvent] = {}
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                event = CanonicalEvent.model_validate_json(text)
            except Exception as exc:
                raise ValueError(
                    f"Invalid CanonicalEvent at {source}:{line_number}: {exc}"
                ) from exc

            if event.event_index in events:
                raise ValueError(
                    f"Duplicate CanonicalEvent.event_index={event.event_index}."
                )
            events[event.event_index] = event

    if sorted(events) != list(range(len(events))):
        raise ValueError(
            "canonical_events.jsonl must contain contiguous event_index values "
            "0..N-1 in the canonical order."
        )

    return events


def load_analysis_units(path: str | Path) -> List[AnalysisUnit]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    units: List[AnalysisUnit] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                units.append(AnalysisUnit.model_validate_json(text))
            except Exception as exc:
                raise ValueError(
                    f"Invalid AnalysisUnit at {source}:{line_number}: {exc}"
                ) from exc
    return units


def validate_canonical_inputs(
    *,
    analysis_id: str,
    manifest: CanonicalManifest,
    events: Dict[int, CanonicalEvent],
    units: List[AnalysisUnit],
) -> dict:
    if manifest.analysis_id != analysis_id:
        raise ValueError(
            f"Manifest analysis_id={manifest.analysis_id!r} does not match "
            f"{analysis_id!r}."
        )

    if manifest.canonicalization.event_count != len(events):
        raise ValueError(
            "canonical_manifest.canonicalization.event_count does not match "
            "canonical_events.jsonl."
        )

    seen_ids = set()
    for expected_sequence_index, unit in enumerate(units):
        if unit.analysis_id != analysis_id:
            raise ValueError(
                f"{unit.analysis_unit_id}: analysis_id mismatch."
            )
        if unit.analysis_unit_id in seen_ids:
            raise ValueError(
                f"Duplicate analysis_unit_id={unit.analysis_unit_id!r}."
            )
        seen_ids.add(unit.analysis_unit_id)

        if unit.sequence_index != expected_sequence_index:
            raise ValueError(
                f"{unit.analysis_unit_id}: expected sequence_index "
                f"{expected_sequence_index}, got {unit.sequence_index}."
            )

        referenced = (
            list(unit.event_indices)
            + list(unit.context.before_event_indices)
            + list(unit.context.after_event_indices)
        )
        missing = [idx for idx in referenced if idx not in events]
        if missing:
            raise ValueError(
                f"{unit.analysis_unit_id}: references missing CanonicalEvent "
                f"indices: {missing[:10]}"
            )

        # Frozen v1 core contract.
        if unit.window_size != 20 or unit.stride != 5:
            raise ValueError(
                f"{unit.analysis_unit_id}: expected window_size=20 and stride=5."
            )

    return {
        "status": "valid",
        "analysis_id": analysis_id,
        "event_count": len(events),
        "sequence_count": len(units),
        "window_size": 20,
        "stride": 5,
    }


def load_and_validate(
    *,
    analysis_id: str,
    manifest_path: str | Path,
    events_path: str | Path,
    analysis_units_path: str | Path,
) -> Tuple[CanonicalManifest, Dict[int, CanonicalEvent], List[AnalysisUnit], dict]:
    manifest = load_manifest(manifest_path)
    events = load_canonical_events(events_path)
    units = load_analysis_units(analysis_units_path)
    validation = validate_canonical_inputs(
        analysis_id=analysis_id,
        manifest=manifest,
        events=events,
        units=units,
    )
    return manifest, events, units, validation
