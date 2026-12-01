from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Tuple

from meterwatch.contracts import AnalysisUnit, CanonicalManifest

from .io import iter_jsonl


REQUIRED_VIEW_KEYS = {
    "schema_version",
    "analysis_id",
    "analysis_unit_id",
    "sequence_index",
    "core",
    "context",
    "representations",
    "observed_terms",
}


def load_manifest(path: str | Path) -> CanonicalManifest:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return CanonicalManifest.model_validate_json(source.read_text(encoding="utf-8"))


def load_analysis_units(path: str | Path) -> List[AnalysisUnit]:
    units: List[AnalysisUnit] = []
    for row in iter_jsonl(path):
        units.append(AnalysisUnit.model_validate(row))
    return units


def load_sequence_views(path: str | Path) -> List[dict[str, Any]]:
    views: List[dict[str, Any]] = []
    for row in iter_jsonl(path):
        missing = sorted(REQUIRED_VIEW_KEYS - set(row))
        if missing:
            raise ValueError(
                f"Sequence view is missing required keys: {missing}"
            )
        views.append(row)
    return views


def load_auxiliary_catalog(path: str | Path) -> dict[str, Any] | None:
    source = Path(path)
    if not source.is_file():
        return None
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("auxiliary/catalog.json must contain a JSON object.")
    return payload


def validate_inputs(
    *,
    analysis_id: str,
    manifest: CanonicalManifest,
    units: List[AnalysisUnit],
    views: List[dict[str, Any]],
    auxiliary_catalog: dict[str, Any] | None,
) -> dict:
    if manifest.analysis_id != analysis_id:
        raise ValueError(
            f"Manifest analysis_id={manifest.analysis_id!r} does not match "
            f"{analysis_id!r}."
        )

    if len(units) != len(views):
        raise ValueError(
            f"AnalysisUnit count ({len(units)}) does not match sequence view "
            f"count ({len(views)})."
        )

    for i, (unit, view) in enumerate(zip(units, views)):
        if unit.sequence_index != i:
            raise ValueError(
                f"{unit.analysis_unit_id}: non-contiguous sequence_index."
            )
        if view.get("analysis_id") != analysis_id:
            raise ValueError(
                f"{unit.analysis_unit_id}: sequence view analysis_id mismatch."
            )
        if view.get("analysis_unit_id") != unit.analysis_unit_id:
            raise ValueError(
                f"Expected view for {unit.analysis_unit_id}, got "
                f"{view.get('analysis_unit_id')!r}."
            )
        if view.get("sequence_index") != unit.sequence_index:
            raise ValueError(
                f"{unit.analysis_unit_id}: sequence_index mismatch."
            )

        core = view.get("core") or {}
        context = view.get("context") or {}
        if core.get("event_indices") != list(unit.event_indices):
            raise ValueError(
                f"{unit.analysis_unit_id}: core event_indices mismatch."
            )
        if context.get("before_event_indices") != list(
            unit.context.before_event_indices
        ):
            raise ValueError(
                f"{unit.analysis_unit_id}: before context mismatch."
            )
        if context.get("after_event_indices") != list(
            unit.context.after_event_indices
        ):
            raise ValueError(
                f"{unit.analysis_unit_id}: after context mismatch."
            )

    if auxiliary_catalog is not None:
        if auxiliary_catalog.get("analysis_id") != analysis_id:
            raise ValueError("Auxiliary catalog analysis_id mismatch.")

    return {
        "status": "valid",
        "analysis_id": analysis_id,
        "sequence_count": len(units),
        "meter_id": manifest.meter.meter_id,
        "meter_type": manifest.meter.meter_type,
        "product": manifest.meter.product,
        "auxiliary_catalog_available": auxiliary_catalog is not None,
    }


def load_and_validate(
    *,
    analysis_id: str,
    manifest_path: str | Path,
    analysis_units_path: str | Path,
    sequence_views_path: str | Path,
    auxiliary_catalog_path: str | Path,
) -> Tuple[
    CanonicalManifest,
    List[AnalysisUnit],
    List[dict[str, Any]],
    dict[str, Any] | None,
    dict,
]:
    manifest = load_manifest(manifest_path)
    units = load_analysis_units(analysis_units_path)
    views = load_sequence_views(sequence_views_path)
    auxiliary = load_auxiliary_catalog(auxiliary_catalog_path)

    validation = validate_inputs(
        analysis_id=analysis_id,
        manifest=manifest,
        units=units,
        views=views,
        auxiliary_catalog=auxiliary,
    )
    return manifest, units, views, auxiliary, validation
