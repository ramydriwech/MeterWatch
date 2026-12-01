from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd

from meterwatch.contracts import AnalysisUnit, CanonicalEvent, CanonicalManifest


def canonical_paths(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    manifest_path: str | Path | None = None,
    events_path: str | Path | None = None,
    analysis_units_path: str | Path | None = None,
) -> dict[str, Path]:
    shared = Path(output_root).expanduser().resolve() / analysis_id / "shared"
    return {
        "manifest": Path(manifest_path).expanduser().resolve() if manifest_path else shared / "canonical_manifest.json",
        "events": Path(events_path).expanduser().resolve() if events_path else shared / "canonical_events.jsonl",
        "analysis_units": Path(analysis_units_path).expanduser().resolve() if analysis_units_path else shared / "analysis_units.jsonl",
    }


def load_manifest(path: str | Path) -> CanonicalManifest:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return CanonicalManifest.model_validate_json(source.read_text(encoding="utf-8"))


def load_events(path: str | Path) -> list[CanonicalEvent]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    events: list[CanonicalEvent] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                events.append(CanonicalEvent.model_validate_json(text))
            except Exception as exc:
                raise ValueError(f"Invalid CanonicalEvent at {source}:{line_number}: {exc}") from exc
    return events


def load_analysis_units(path: str | Path) -> list[AnalysisUnit]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    units: list[AnalysisUnit] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                units.append(AnalysisUnit.model_validate_json(text))
            except Exception as exc:
                raise ValueError(f"Invalid AnalysisUnit at {source}:{line_number}: {exc}") from exc
    return units


def validate_canonical_inputs(
    *,
    analysis_id: str,
    manifest: CanonicalManifest,
    events: list[CanonicalEvent],
    units: list[AnalysisUnit],
) -> dict[str, Any]:
    errors: list[str] = []
    if manifest.analysis_id != analysis_id:
        errors.append(
            f"manifest.analysis_id={manifest.analysis_id!r} does not match {analysis_id!r}."
        )

    if manifest.canonicalization.event_count != len(events):
        errors.append(
            "canonical_manifest.event_count does not match canonical_events.jsonl."
        )

    event_indices = [event.event_index for event in events]
    expected_indices = list(range(len(events)))
    if event_indices != expected_indices:
        errors.append("CanonicalEvent.event_index must be contiguous and stored in 0..N-1 order.")

    event_uids = [event.event_uid for event in events]
    if len(event_uids) != len(set(event_uids)):
        errors.append("CanonicalEvent.event_uid values must be unique.")

    for sequence_index, unit in enumerate(units):
        if unit.analysis_id != analysis_id:
            errors.append(f"{unit.analysis_unit_id}: analysis_id mismatch.")
        if unit.sequence_index != sequence_index:
            errors.append(
                f"{unit.analysis_unit_id}: expected sequence_index={sequence_index}, got {unit.sequence_index}."
            )
        if unit.analysis_unit_id != f"seq_{sequence_index:05d}":
            errors.append(
                f"Sequence {sequence_index}: expected ID seq_{sequence_index:05d}, got {unit.analysis_unit_id}."
            )
        if unit.window_size != 20 or unit.stride != 5:
            errors.append(
                f"{unit.analysis_unit_id}: v1 requires window_size=20 and stride=5."
            )
        if any(index < 0 or index >= len(events) for index in unit.event_indices):
            errors.append(f"{unit.analysis_unit_id}: references an unknown canonical event_index.")

    return {
        "status": "success" if not errors else "error",
        "analysis_id": analysis_id,
        "event_count": len(events),
        "sequence_count": len(units),
        "window_size": 20,
        "stride": 5,
        "errors": errors,
    }


def _safe_log_stem(log_type: str) -> str:
    text = re.sub(r"[^A-Za-z0-9]+", "_", str(log_type).strip())
    return re.sub(r"_+", "_", text).strip("_")


def _normalise_log_identity(value: str) -> str:
    text = str(value)
    text = re.sub(r"\.xlsx(?:\.xlsx)?$", "", text, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", "", text.casefold())


def resolve_trained_log_label(
    *,
    meter_id: str,
    canonical_log_type: str,
    trained_classes: list[str] | tuple[str, ...] | set[str],
) -> tuple[str, bool]:
    stem = _safe_log_stem(canonical_log_type)
    classes = [str(value) for value in trained_classes]

    exact_candidates = [
        f"{meter_id}_{stem}.xlsx.xlsx",
        f"{meter_id}_{stem}.xlsx",
        f"{meter_id}_{stem}",
        stem,
        canonical_log_type,
    ]
    class_set = set(classes)
    for candidate in exact_candidates:
        if candidate in class_set:
            return candidate, True

    target_suffix = _normalise_log_identity(stem)
    meter_prefix = _normalise_log_identity(meter_id)
    for candidate in classes:
        normalised = _normalise_log_identity(candidate)
        if normalised.startswith(meter_prefix) and normalised.endswith(target_suffix):
            return candidate, True

    # Deliberately remain OOV instead of borrowing another meter's class.
    return exact_candidates[0], False


def canonical_events_to_dl_rows(
    *,
    manifest: CanonicalManifest,
    events: list[CanonicalEvent],
    log_encoder: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    meter_id = manifest.meter.meter_id
    meter_type = manifest.meter.meter_type
    product = manifest.meter.product
    trained_log_classes = list(getattr(log_encoder, "classes_", []))

    mapping: dict[str, str] = {}
    unresolved: set[str] = set()
    rows = []

    for event in events:
        if event.log_type not in mapping:
            resolved, matched = resolve_trained_log_label(
                meter_id=meter_id,
                canonical_log_type=event.log_type,
                trained_classes=trained_log_classes,
            )
            mapping[event.log_type] = resolved
            if not matched:
                unresolved.add(event.log_type)

        event_text = (
            f"{event.event_id}:{event.event_name}"
            if event.event_id is not None
            else event.event_name
        )
        rows.append(
            {
                "event_index": event.event_index,
                "event_uid": event.event_uid,
                "timestamp": event.event_timestamp,
                "event_name": event_text,
                "cosemlogical_name": meter_id,
                "meter_type": meter_type,
                "product": product,
                "log_type": mapping[event.log_type],
                "canonical_log_type": event.log_type,
            }
        )

    frame = pd.DataFrame(rows)
    diagnostics = {
        "canonical_rows": len(frame),
        "log_type_mapping": mapping,
        "unresolved_log_types": sorted(unresolved),
        "raw_schema": list(frame.columns),
    }
    return frame, diagnostics


def validate_input_files(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    manifest_path: str | Path | None = None,
    events_path: str | Path | None = None,
    analysis_units_path: str | Path | None = None,
) -> dict[str, Any]:
    paths = canonical_paths(
        analysis_id=analysis_id,
        output_root=output_root,
        manifest_path=manifest_path,
        events_path=events_path,
        analysis_units_path=analysis_units_path,
    )
    try:
        manifest = load_manifest(paths["manifest"])
        events = load_events(paths["events"])
        units = load_analysis_units(paths["analysis_units"])
        result = validate_canonical_inputs(
            analysis_id=analysis_id,
            manifest=manifest,
            events=events,
            units=units,
        )
        result["paths"] = {key: str(value) for key, value in paths.items()}
        return result
    except Exception as exc:
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "analysis_id": analysis_id,
            "paths": {key: str(value) for key, value in paths.items()},
        }
