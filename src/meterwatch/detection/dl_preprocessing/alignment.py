from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from meterwatch.contracts import AnalysisUnit
from .config import STRIDE, WINDOW_SIZE


def build_sequences_from_analysis_units(
    *,
    features: pd.DataFrame,
    scaled: np.ndarray,
    analysis_units: list[AnalysisUnit],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[dict[str, Any]]]:
    """
    Build model tensors by dereferencing AnalysisUnit.event_indices.

    No sliding window is created here. Sequence Builder owns window creation.
    `window_feature_row_indices` is emitted only as a compatibility bridge for
    the existing DL_Detection event-score aggregator.
    """
    if len(features) != len(scaled):
        raise ValueError(
            f"Feature rows ({len(features)}) and scaled rows ({len(scaled)}) differ."
        )
    if "event_index" not in features.columns:
        raise ValueError("features must contain event_index for canonical alignment.")
    if features["event_index"].duplicated().any():
        raise ValueError("features.event_index must be unique.")

    event_to_row = {
        int(event_index): int(row_index)
        for row_index, event_index in enumerate(features["event_index"].tolist())
    }

    sequences = []
    feature_rows = []
    event_indices_matrix = []
    unit_ids: list[str] = []
    alignment_records: list[dict[str, Any]] = []

    for expected_sequence_index, unit in enumerate(analysis_units):
        if unit.sequence_index != expected_sequence_index:
            raise ValueError(
                f"{unit.analysis_unit_id}: non-contiguous sequence_index order."
            )
        if unit.window_size != WINDOW_SIZE or unit.stride != STRIDE:
            raise ValueError(
                f"{unit.analysis_unit_id}: expected window_size={WINDOW_SIZE}, stride={STRIDE}."
            )
        if len(unit.event_indices) != WINDOW_SIZE:
            raise ValueError(f"{unit.analysis_unit_id}: core must contain {WINDOW_SIZE} events.")

        missing = [index for index in unit.event_indices if index not in event_to_row]
        if missing:
            raise ValueError(
                f"{unit.analysis_unit_id}: feature rows missing for canonical event_indices {missing}."
            )

        row_ids = np.asarray([event_to_row[index] for index in unit.event_indices], dtype=np.int64)
        tensor = scaled[row_ids]
        if tensor.shape != (WINDOW_SIZE, scaled.shape[1]):
            raise ValueError(
                f"{unit.analysis_unit_id}: tensor shape {tensor.shape} is invalid."
            )

        sequences.append(tensor.astype(np.float32, copy=False))
        feature_rows.append(row_ids)
        event_indices_matrix.append(np.asarray(unit.event_indices, dtype=np.int64))
        unit_ids.append(unit.analysis_unit_id)
        alignment_records.append(
            {
                "analysis_unit_id": unit.analysis_unit_id,
                "sequence_index": unit.sequence_index,
                "start_event_index": unit.start_event_index,
                "end_event_index": unit.end_event_index,
                "event_indices": list(unit.event_indices),
                "feature_row_indices": row_ids.tolist(),
            }
        )

    if sequences:
        sequence_matrix = np.stack(sequences).astype(np.float32)
        feature_row_matrix = np.stack(feature_rows).astype(np.int64)
        event_index_matrix = np.stack(event_indices_matrix).astype(np.int64)
    else:
        sequence_matrix = np.empty((0, WINDOW_SIZE, scaled.shape[1]), dtype=np.float32)
        feature_row_matrix = np.empty((0, WINDOW_SIZE), dtype=np.int64)
        event_index_matrix = np.empty((0, WINDOW_SIZE), dtype=np.int64)

    return (
        sequence_matrix,
        feature_row_matrix,
        event_index_matrix,
        unit_ids,
        alignment_records,
    )


def validate_alignment(
    *,
    analysis_units: list[AnalysisUnit],
    feature_rows: np.ndarray,
    event_indices: np.ndarray,
    unit_ids: list[str],
) -> dict[str, Any]:
    errors: list[str] = []
    count = len(analysis_units)
    if len(feature_rows) != count:
        errors.append(f"feature-row windows={len(feature_rows)}, units={count}")
    if len(event_indices) != count:
        errors.append(f"event-index windows={len(event_indices)}, units={count}")
    if len(unit_ids) != count:
        errors.append(f"unit IDs={len(unit_ids)}, units={count}")

    for i, unit in enumerate(analysis_units):
        if i >= len(event_indices) or i >= len(unit_ids):
            break
        if unit_ids[i] != unit.analysis_unit_id:
            errors.append(
                f"sequence {i}: unit ID {unit_ids[i]} != {unit.analysis_unit_id}"
            )
        if event_indices[i].tolist() != unit.event_indices:
            errors.append(f"{unit.analysis_unit_id}: event-index alignment mismatch")

    return {
        "status": "success" if not errors else "error",
        "sequence_count": count,
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "errors": errors,
    }
