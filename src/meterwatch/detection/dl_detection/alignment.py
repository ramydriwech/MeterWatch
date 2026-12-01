from __future__ import annotations

import numpy as np
from meterwatch.contracts import AnalysisUnit, CanonicalManifest
from .config import MODEL_CONFIG


def validate_canonical_alignment(
    *,
    analysis_id: str,
    manifest: CanonicalManifest,
    units: list[AnalysisUnit],
    unit_ids: list[str],
    sequences: np.ndarray,
    feature_row_windows: np.ndarray,
    event_index_windows: np.ndarray,
    feature_rows: int,
) -> dict:
    errors: list[str] = []
    n = len(units)

    if manifest.analysis_id != analysis_id:
        errors.append(f"manifest.analysis_id={manifest.analysis_id!r} != {analysis_id!r}")

    expected_shape = (MODEL_CONFIG["window_size"], MODEL_CONFIG["input_dim"])
    if sequences.ndim != 3 or tuple(sequences.shape[1:]) != expected_shape:
        errors.append(
            f"sequences shape={tuple(sequences.shape)}, expected=(N,{expected_shape[0]},{expected_shape[1]})"
        )

    for label, value in [
        ("sequences", len(sequences)),
        ("analysis_unit_ids", len(unit_ids)),
        ("feature_row_windows", len(feature_row_windows)),
        ("event_index_windows", len(event_index_windows)),
    ]:
        if value != n:
            errors.append(f"{label} count={value}, analysis_units={n}")

    if feature_row_windows.ndim != 2 or (
        feature_row_windows.ndim == 2 and feature_row_windows.shape[1] != MODEL_CONFIG["window_size"]
    ):
        errors.append(f"feature_row_windows shape={tuple(feature_row_windows.shape)}")

    if event_index_windows.ndim != 2 or (
        event_index_windows.ndim == 2 and event_index_windows.shape[1] != MODEL_CONFIG["window_size"]
    ):
        errors.append(f"event_index_windows shape={tuple(event_index_windows.shape)}")

    limit = min(n, len(unit_ids), len(event_index_windows))
    for i in range(limit):
        unit = units[i]
        if unit.analysis_id != analysis_id:
            errors.append(f"{unit.analysis_unit_id}: wrong analysis_id")
        if unit.sequence_index != i:
            errors.append(f"{unit.analysis_unit_id}: sequence_index={unit.sequence_index}, expected={i}")
        if unit_ids[i] != unit.analysis_unit_id:
            errors.append(
                f"sequence {i}: analysis_unit_ids.json={unit_ids[i]!r}, AnalysisUnit={unit.analysis_unit_id!r}"
            )
        if event_index_windows.ndim == 2:
            row = [int(x) for x in event_index_windows[i].tolist()]
            if row != unit.event_indices:
                errors.append(f"{unit.analysis_unit_id}: window_event_indices do not equal AnalysisUnit.event_indices")
        if len(errors) >= 20:
            break

    if feature_rows and feature_row_windows.size:
        if int(feature_row_windows.min()) < 0 or int(feature_row_windows.max()) >= feature_rows:
            errors.append(
                f"feature-row window indices outside [0,{feature_rows}): "
                f"min={int(feature_row_windows.min())}, max={int(feature_row_windows.max())}"
            )

    return {
        "status": "success" if not errors else "error",
        "analysis_id": analysis_id,
        "analysis_unit_count": n,
        "sequence_count": int(len(sequences)),
        "window_size": MODEL_CONFIG["window_size"],
        "input_dim": MODEL_CONFIG["input_dim"],
        "errors": errors,
    }
