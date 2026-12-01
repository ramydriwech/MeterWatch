from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from meterwatch.contracts import AnalysisUnit, CanonicalManifest
from .contracts import DLDetectionResultV1
from .config import MODEL_CONFIG


def input_paths(analysis_dir: Path) -> dict[str, Path]:
    dl_dir = analysis_dir / "dl"
    arrays = dl_dir / "arrays"
    shared = analysis_dir / "shared"
    analysis_units = shared / "analysis_units.jsonl"
    preprocessing_report = dl_dir / "dl_preprocessing_report.json"
    if preprocessing_report.is_file():
        report = json.loads(preprocessing_report.read_text(encoding="utf-8"))
        canonical_inputs = report.get("canonical_inputs") if isinstance(report, dict) else None
        selected_units = (
            canonical_inputs.get("analysis_units")
            if isinstance(canonical_inputs, dict)
            else None
        )
        if selected_units:
            analysis_units = Path(str(selected_units)).expanduser().resolve()
    return {
        "analysis_dir": analysis_dir,
        "dl_dir": dl_dir,
        "shared_dir": shared,
        "sequences": arrays / "X_inference_seq.npy",
        "feature_row_windows": arrays / "window_indices.npy",
        "feature_row_windows_pickle": arrays / "window_idx_inference.pkl",
        "event_index_windows": arrays / "window_event_indices.npy",
        "analysis_unit_ids": arrays / "analysis_unit_ids.json",
        "sequence_alignment": arrays / "sequence_alignment.jsonl",
        "analysis_units": analysis_units,
        "manifest": shared / "canonical_manifest.json",
    }


def load_manifest(path: Path) -> CanonicalManifest:
    return CanonicalManifest.model_validate_json(path.read_text(encoding="utf-8"))


def load_analysis_units(path: Path) -> list[AnalysisUnit]:
    units: list[AnalysisUnit] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                units.append(AnalysisUnit.model_validate_json(text))
            except Exception as exc:
                raise ValueError(f"Invalid AnalysisUnit at line {line_number}: {exc}") from exc
    return units


def load_analysis_unit_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, list) or not all(isinstance(x, str) and x for x in payload):
        raise ValueError("analysis_unit_ids.json must contain a JSON array of non-empty strings.")
    return payload


def load_feature_row_windows(paths: dict[str, Path]) -> np.ndarray:
    if paths["feature_row_windows"].is_file():
        return np.load(paths["feature_row_windows"], allow_pickle=False).astype(np.int64)
    if paths["feature_row_windows_pickle"].is_file():
        import pickle
        with paths["feature_row_windows_pickle"].open("rb") as handle:
            values = pickle.load(handle)
        return np.stack(values).astype(np.int64) if values else np.empty(
            (0, MODEL_CONFIG["window_size"]), dtype=np.int64
        )
    raise FileNotFoundError("No feature-row window index file found in dl/arrays.")


def read_features(dl_dir: Path) -> tuple[pd.DataFrame, Path]:
    candidates = [
        dl_dir / "features" / "features_inference.parquet",
        dl_dir / "features" / "features_inference.csv",
        dl_dir / "features" / "features_inference.pkl",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        if path.suffix == ".parquet":
            return pd.read_parquet(path), path
        if path.suffix == ".csv":
            return pd.read_csv(path), path
        return pd.read_pickle(path), path
    raise FileNotFoundError("No features_inference.parquet/.csv/.pkl file was found.")


def write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_detection_results(path: Path, results: list[DLDetectionResultV1]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for result in results:
                handle.write(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":")) + "\n")
            handle.flush(); os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def iter_detection_results(path: Path) -> Iterator[DLDetectionResultV1]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                yield DLDetectionResultV1.model_validate_json(text)
            except Exception as exc:
                raise ValueError(f"Invalid DLDetectionResultV1 at line {line_number}: {exc}") from exc
