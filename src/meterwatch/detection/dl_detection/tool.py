from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from meterwatch.memory.analysis_state.external_journal import (
    JournalArtifact,
    journaled_cli,
)
from meterwatch.detection.dl_detection import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SCORE_AGGREGATION,
    DEFAULT_THRESHOLD_PERCENTILE,
    DLDecision,
    DLDetectionResultV1,
    DLModelRef,
    DLScore,
    MODEL_CONFIG,
    SUPPORTED_AGGREGATIONS,
    TOOL_VERSION,
    build_model,
    input_paths,
    iter_detection_results,
    load_analysis_unit_ids,
    load_analysis_units,
    load_feature_row_windows,
    load_manifest,
    read_features,
    validate_canonical_alignment,
    write_detection_results,
    write_json_atomic,
)
from meterwatch.detection.guided_dl_reanalysis import GuidedDLInput

TOOL_NAME = "DL_Detection"
DL_CONFIDENCE_METHOD = "normalized_threshold_margin_v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_torch_load(path: Path, map_location: str | torch.device = "cpu") -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _extract_state_dict(checkpoint: Any) -> Mapping[str, torch.Tensor]:
    if isinstance(checkpoint, Mapping):
        if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
            checkpoint = checkpoint["state_dict"]
        elif "model_state_dict" in checkpoint and isinstance(checkpoint["model_state_dict"], Mapping):
            checkpoint = checkpoint["model_state_dict"]
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint does not contain a PyTorch state_dict.")
    state = {}
    for key, value in checkpoint.items():
        if not torch.is_tensor(value):
            continue
        clean_key = str(key)
        if clean_key.startswith("module."):
            clean_key = clean_key[len("module."):]
        state[clean_key] = value
    if not state:
        raise ValueError("Checkpoint state_dict is empty.")
    return state


def infer_checkpoint_signature(state: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    required = [
        "enc_lstm1.weight_ih_l0", "enc_lstm1.weight_hh_l0", "pos_enc.pe",
        "enc_lstm2.weight_ih_l0", "latent.weight",
        "transformer.layers.0.linear1.weight", "out_proj.weight",
    ]
    missing = [name for name in required if name not in state]
    if missing:
        raise ValueError("Checkpoint is missing required tensors: " + ", ".join(missing))

    input_dim = int(state["enc_lstm1.weight_ih_l0"].shape[1])
    u0 = int(state["enc_lstm1.weight_hh_l0"].shape[1])
    u1 = int(state["enc_lstm2.weight_hh_l0"].shape[1])
    latent_dim = int(state["latent.weight"].shape[0])
    window_size = int(state["pos_enc.pe"].shape[1])
    ff_dim = int(state["transformer.layers.0.linear1.weight"].shape[0])
    layer_ids = {
        int(key.split(".")[2])
        for key in state
        if key.startswith("transformer.layers.") and len(key.split(".")) > 2 and key.split(".")[2].isdigit()
    }
    return {
        "input_dim": input_dim, "window_size": window_size, "latent_dim": latent_dim,
        "lstm_units": [u0, u1], "ff_dim": ff_dim,
        "n_transformer_layers": len(layer_ids), "state_dict_tensors": len(state),
    }


def _signature_errors(signature: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("input_dim", "window_size", "latent_dim", "ff_dim", "n_transformer_layers"):
        if int(signature[key]) != int(MODEL_CONFIG[key]):
            errors.append(f"{key}: checkpoint={signature[key]}, expected={MODEL_CONFIG[key]}")
    if list(signature["lstm_units"]) != list(MODEL_CONFIG["lstm_units"]):
        errors.append(
            f"lstm_units: checkpoint={signature['lstm_units']}, expected={list(MODEL_CONFIG['lstm_units'])}"
        )
    return errors


def validate_model(model_path: str | Path) -> dict[str, Any]:
    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        return {"status": "error", "error_type": "model_not_found", "message": f"Model file not found: {path}"}
    try:
        state = _extract_state_dict(_safe_torch_load(path))
        signature = infer_checkpoint_signature(state)
        errors = _signature_errors(signature)
        model = build_model(MODEL_CONFIG)
        model.load_state_dict(state, strict=True)
        with torch.inference_mode():
            dummy = torch.zeros(1, MODEL_CONFIG["window_size"], MODEL_CONFIG["input_dim"])
            output = model.eval()(dummy)
        if tuple(output.shape) != tuple(dummy.shape):
            errors.append(f"forward shape {tuple(output.shape)} != {tuple(dummy.shape)}")
        return {
            "status": "success" if not errors else "error",
            "model_path": str(path), "sha256": _sha256(path), "size_bytes": path.stat().st_size,
            "signature": signature, "expected_config": MODEL_CONFIG,
            "strict_load": not errors, "forward_shape": list(output.shape), "errors": errors,
        }
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__, "message": str(exc), "model_path": str(path)}


def resolve_device(requested: str) -> torch.device:
    requested = requested.lower().strip()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    if requested not in {"cpu", "cuda"}:
        raise ValueError("device must be one of: auto, cpu, cuda")
    return torch.device(requested)


def load_model(model_path: str | Path, device: torch.device) -> torch.nn.Module:
    path = Path(model_path).expanduser().resolve()
    state = _extract_state_dict(_safe_torch_load(path, map_location=device))
    signature = infer_checkpoint_signature(state)
    errors = _signature_errors(signature)
    if errors:
        raise ValueError("Incompatible checkpoint: " + "; ".join(errors))
    model = build_model(MODEL_CONFIG)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_reconstruction_errors(
    model: torch.nn.Module,
    sequences: np.ndarray,
    *,
    batch_size: int,
    device: torch.device,
    save_reconstructions: bool = False,
) -> tuple[Optional[np.ndarray], np.ndarray]:
    if sequences.ndim != 3:
        raise ValueError(f"Expected a 3D sequence array, got shape {sequences.shape}.")
    expected = (MODEL_CONFIG["window_size"], MODEL_CONFIG["input_dim"])
    if tuple(sequences.shape[1:]) != expected:
        raise ValueError(f"Sequence shape mismatch: got {tuple(sequences.shape[1:])}, expected {expected}.")
    if len(sequences) == 0:
        raise ValueError("No sequences are available for inference.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    dataset = TensorDataset(torch.from_numpy(sequences.astype(np.float32, copy=False)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    errors = []
    reconstructions = [] if save_reconstructions else None
    with torch.inference_mode():
        for (batch,) in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            output = model(batch)
            mse = torch.mean((output - batch) ** 2, dim=(1, 2))
            errors.append(mse.detach().cpu().numpy().astype(np.float32))
            if save_reconstructions:
                reconstructions.append(output.detach().cpu().numpy().astype(np.float32))
    return (
        np.concatenate(reconstructions, axis=0) if save_reconstructions and reconstructions else None,
        np.concatenate(errors, axis=0),
    )


def decision_confidence(
    score: float,
    threshold: float,
    *,
    calibration_scores: Optional[np.ndarray] = None,
) -> float:
    """Return scale-free distance from the existing DL decision boundary.

    This is a decision-margin confidence, not an anomaly probability. It does
    not alter the historical score, threshold, or verdict.

    When ``calibration_scores`` is given the distance is measured against the
    score population instead of against the threshold value, using a different
    scale on each side of the boundary. Dividing by the threshold makes
    anomalies structurally unconfident: the threshold is a high percentile, so a
    score above it is never far from it relative to its own magnitude, and the
    value can never reach the Fusion decision floor. Anomalies are therefore
    scaled by the robust deviation of the population, normal sequences by the
    span between the threshold and the population median, which keeps the normal
    side spread out instead of saturating at 1.0.
    """
    normalized_score = float(score)
    normalized_threshold = float(threshold)
    if not np.isfinite(normalized_score) or not np.isfinite(normalized_threshold):
        raise ValueError("score and threshold must be finite")
    scale = max(abs(normalized_threshold), float(np.finfo(np.float64).eps))
    if calibration_scores is not None:
        population = np.asarray(calibration_scores, dtype=np.float64)
        population = population[np.isfinite(population)]
        if population.size:
            median = float(np.median(population))
            candidate = (
                1.4826 * float(np.median(np.abs(population - median)))
                if normalized_score >= normalized_threshold
                else normalized_threshold - median
            )
            if np.isfinite(candidate) and candidate > 0.0:
                scale = candidate
    return float(np.clip(abs(normalized_score - normalized_threshold) / scale, 0.0, 1.0))


def aggregate_window_scores(
    window_indices: np.ndarray,
    window_scores: np.ndarray,
    n_rows: int,
    aggregation: str = "max",
) -> tuple[np.ndarray, np.ndarray]:
    if aggregation not in SUPPORTED_AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {sorted(SUPPORTED_AGGREGATIONS)}")
    if window_indices.ndim != 2:
        raise ValueError("window_indices must be a 2D array.")
    if len(window_indices) != len(window_scores):
        raise ValueError("Window-index count differs from score count.")

    scores_by_row: list[list[float]] = [[] for _ in range(n_rows)]
    counts = np.zeros(n_rows, dtype=np.int32)
    for score, row_ids in zip(window_scores, window_indices):
        for row_id in row_ids:
            idx = int(row_id)
            if idx < 0 or idx >= n_rows:
                raise IndexError(f"Window row index {idx} is outside [0,{n_rows}).")
            scores_by_row[idx].append(float(score)); counts[idx] += 1
    reducer = {"max": np.max, "mean": np.mean, "median": np.median}[aggregation]
    event_scores = np.full(n_rows, np.nan, dtype=np.float32)
    for idx, values in enumerate(scores_by_row):
        if values:
            event_scores[idx] = float(reducer(values))
    return event_scores, counts


def validate_analysis_input(analysis_id: str, *, output_root: str | Path = "data/processed") -> dict[str, Any]:
    analysis_dir = Path(output_root).expanduser().resolve() / analysis_id
    paths = input_paths(analysis_dir)
    try:
        required = ["sequences", "event_index_windows", "analysis_unit_ids", "analysis_units", "manifest"]
        for key in required:
            if not paths[key].is_file():
                raise FileNotFoundError(f"Required canonical-aligned DL input not found: {paths[key]}")

        sequences = np.load(paths["sequences"], mmap_mode="r", allow_pickle=False)
        feature_rows = load_feature_row_windows(paths)
        event_windows = np.load(paths["event_index_windows"], allow_pickle=False).astype(np.int64)
        unit_ids = load_analysis_unit_ids(paths["analysis_unit_ids"])
        units = load_analysis_units(paths["analysis_units"])
        manifest = load_manifest(paths["manifest"])
        features, feature_path = read_features(paths["dl_dir"])

        validation = validate_canonical_alignment(
            analysis_id=analysis_id, manifest=manifest, units=units, unit_ids=unit_ids,
            sequences=sequences, feature_row_windows=feature_rows,
            event_index_windows=event_windows, feature_rows=len(features),
        )
        validation.update({
            "analysis_directory": str(analysis_dir),
            "paths": {k: str(v) for k, v in paths.items() if k not in {"analysis_dir", "dl_dir", "shared_dir"}},
            "features_path": str(feature_path),
            "features_rows": len(features),
            "event_index_windows_shape": list(event_windows.shape),
            "feature_row_windows_shape": list(feature_rows.shape),
            "sequences_shape": list(sequences.shape),
        })
        return validation
    except Exception as exc:
        return {
            "status": "error", "error_type": type(exc).__name__, "message": str(exc),
            "analysis_id": analysis_id, "analysis_directory": str(analysis_dir),
        }


def _normalise_timestamp_values(series: pd.Series) -> pd.Series:
    return series.astype(str) if pd.api.types.is_datetime64_any_dtype(series) else series


def _build_primary_results(
    *, analysis_id: str, units, window_scores: np.ndarray, threshold: float,
    threshold_mode: str, threshold_percentile: Optional[float],
    checkpoint_sha256: str, iteration: int,
    calibration_scores: Optional[np.ndarray] = None,
) -> list[DLDetectionResultV1]:
    results: list[DLDetectionResultV1] = []
    for unit, score in zip(units, window_scores):
        results.append(DLDetectionResultV1(
            schema_version="1.0",
            analysis_id=analysis_id,
            analysis_unit_id=unit.analysis_unit_id,
            sequence_index=unit.sequence_index,
            start_event_index=unit.start_event_index,
            end_event_index=unit.end_event_index,
            event_indices=unit.event_indices,
            iteration=iteration,
            status="success",
            score=DLScore(reconstruction_error=float(score)),
            decision=DLDecision(
                is_anomaly=bool(score >= threshold), threshold=float(threshold),
                threshold_mode=threshold_mode, threshold_percentile=threshold_percentile,
                confidence=decision_confidence(float(score), float(threshold), calibration_scores=calibration_scores),
                confidence_method=DL_CONFIDENCE_METHOD,
            ),
            model=DLModelRef(checkpoint_sha256=checkpoint_sha256),
        ))
    return results


def _normalise_analysis_unit_filter(values: Sequence[str] | None) -> list[str]:
    selected: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        text = str(value).strip()
        if not text:
            continue
        if text in seen:
            raise ValueError(f"Duplicate analysis_unit_id filter: {text}")
        seen.add(text)
        selected.append(text)
    return selected


def _select_analysis_units_for_detection(
    *,
    requested_ids: Sequence[str] | None,
    sequences: np.ndarray,
    feature_row_windows: np.ndarray,
    event_index_windows: np.ndarray,
    unit_ids: list[str],
    units: list[Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[Any], dict[str, Any]]:
    selected_ids = _normalise_analysis_unit_filter(requested_ids)
    scope = {
        "mode": "all_analysis_units",
        "source_sequence_count": len(unit_ids),
        "selected_sequence_count": len(unit_ids),
        "requested_analysis_unit_ids": [],
    }
    if not selected_ids:
        return sequences, feature_row_windows, event_index_windows, unit_ids, units, scope

    positions_by_id = {unit_id: index for index, unit_id in enumerate(unit_ids)}
    missing = [unit_id for unit_id in selected_ids if unit_id not in positions_by_id]
    if missing:
        raise KeyError(f"DL detection selection is missing analysis units: {missing}")
    positions = [positions_by_id[unit_id] for unit_id in selected_ids]
    scope.update(
        {
            "mode": "selected_analysis_units",
            "selected_sequence_count": len(positions),
            "requested_analysis_unit_ids": list(selected_ids),
        }
    )
    return (
        sequences[positions],
        feature_row_windows[positions],
        event_index_windows[positions],
        [unit_ids[position] for position in positions],
        [units[position] for position in positions],
        scope,
    )


def run_dl_detection(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    model_path: str | Path = "models/demo/dl_detection/best_lstm_transformer.pt",
    batch_size: int = DEFAULT_BATCH_SIZE,
    device: str = "auto",
    threshold_percentile: float = DEFAULT_THRESHOLD_PERCENTILE,
    threshold_value: Optional[float] = None,
    aggregation: str = DEFAULT_SCORE_AGGREGATION,
    save_reconstructions: bool = False,
    iteration: int = 1,
    analysis_unit_ids: Sequence[str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    if aggregation not in SUPPORTED_AGGREGATIONS:
        return {"status": "error", "error_type": "invalid_aggregation", "message": f"aggregation must be one of {sorted(SUPPORTED_AGGREGATIONS)}"}
    if not 0 <= threshold_percentile <= 100:
        return {"status": "error", "error_type": "invalid_percentile", "message": "threshold_percentile must be between 0 and 100."}
    if iteration < 1:
        return {"status": "error", "error_type": "invalid_iteration", "message": "iteration must be >= 1."}

    analysis_dir = Path(output_root).expanduser().resolve() / analysis_id
    paths = input_paths(analysis_dir)
    final_dir = paths["dl_dir"] / "detection"
    temp_dir = paths["dl_dir"] / f".detection.tmp-{uuid.uuid4().hex[:8]}"
    backup_dir = paths["dl_dir"] / f".detection.backup-{uuid.uuid4().hex[:8]}"
    if final_dir.exists() and not overwrite:
        return {
            "status": "error", "error_type": "detection_output_already_exists",
            "message": f"Detection output already exists: {final_dir}",
            "analysis_id": analysis_id, "output_directory": str(final_dir),
        }

    moved_previous = False
    try:
        input_validation = validate_analysis_input(analysis_id, output_root=output_root)
        if input_validation["status"] != "success":
            raise ValueError("Invalid canonical-aligned DL preprocessing output: " + "; ".join(input_validation.get("errors") or [input_validation.get("message", "unknown error")]))
        model_validation = validate_model(model_path)
        if model_validation["status"] != "success":
            raise ValueError("Invalid model checkpoint: " + "; ".join(model_validation.get("errors") or [model_validation.get("message", "unknown error")]))

        if final_dir.exists(): final_dir.rename(backup_dir); moved_previous = True
        temp_dir.mkdir(parents=True, exist_ok=False)

        sequences = np.load(paths["sequences"], allow_pickle=False).astype(np.float32)
        feature_row_windows = load_feature_row_windows(paths)
        event_index_windows = np.load(paths["event_index_windows"], allow_pickle=False).astype(np.int64)
        unit_ids = load_analysis_unit_ids(paths["analysis_unit_ids"])
        units = load_analysis_units(paths["analysis_units"])
        manifest = load_manifest(paths["manifest"])
        features, feature_path = read_features(paths["dl_dir"])
        features = features.reset_index(drop=True)
        calibration_sequences = sequences
        (
            sequences,
            feature_row_windows,
            event_index_windows,
            unit_ids,
            units,
            detection_scope,
        ) = _select_analysis_units_for_detection(
            requested_ids=analysis_unit_ids,
            sequences=sequences,
            feature_row_windows=feature_row_windows,
            event_index_windows=event_index_windows,
            unit_ids=unit_ids,
            units=units,
        )

        torch_device = resolve_device(device)
        model = load_model(model_path, torch_device)
        reconstructions, window_scores = predict_reconstruction_errors(
            model, sequences, batch_size=batch_size, device=torch_device,
            save_reconstructions=save_reconstructions,
        )
        if not np.isfinite(window_scores).all():
            raise ValueError("Non-finite reconstruction errors were produced.")

        threshold_mode = "fixed" if threshold_value is not None else "percentile"
        threshold_pct = None if threshold_value is not None else float(threshold_percentile)
        # The threshold and the confidence scale must not depend on which analysis
        # units were requested, otherwise the same sequence gets a different verdict
        # and a different confidence from one run to the next.
        if len(calibration_sequences) == len(sequences):
            calibration_scores = window_scores
        else:
            _, calibration_scores = predict_reconstruction_errors(
                model, calibration_sequences, batch_size=batch_size,
                device=torch_device, save_reconstructions=False,
            )
        calibration_count = int(len(calibration_scores))
        threshold = (
            float(threshold_value) if threshold_value is not None
            else float(np.percentile(calibration_scores, threshold_percentile))
        )
        primary = _build_primary_results(
            analysis_id=analysis_id, units=units, window_scores=window_scores,
            threshold=threshold, threshold_mode=threshold_mode,
            threshold_percentile=threshold_pct, checkpoint_sha256=model_validation["sha256"],
            iteration=iteration, calibration_scores=calibration_scores,
        )
        if [r.analysis_unit_id for r in primary] != unit_ids:
            raise RuntimeError("Primary DL result order does not match analysis_unit_ids.json.")

        # Primary sequence-level canonical outputs for Fusion.
        write_detection_results(temp_dir / "dl_detection_results.jsonl", primary)
        anomalous_primary = [r for r in primary if r.decision.is_anomaly]
        write_detection_results(temp_dir / "dl_anomalies.jsonl", anomalous_primary)

        np.save(temp_dir / "recon_errors.npy", window_scores)
        if reconstructions is not None:
            np.save(temp_dir / "reconstructions.npy", reconstructions)

        window_table = pd.DataFrame({
            "analysis_unit_id": unit_ids,
            "sequence_index": [u.sequence_index for u in units],
            "start_event_index": [u.start_event_index for u in units],
            "end_event_index": [u.end_event_index for u in units],
            "recon_score": window_scores,
            "is_anomaly": [int(r.decision.is_anomaly) for r in primary],
            "threshold": threshold,
            "threshold_mode": threshold_mode,
            "threshold_percentile": threshold_pct,
            "iteration": iteration,
        })
        window_table.to_csv(temp_dir / "window_scores.csv", index=False)

        # Compatibility / diagnostics at feature-event row level.
        event_scores, window_counts = aggregate_window_scores(
            feature_row_windows, window_scores, n_rows=len(features), aggregation=aggregation,
        )
        np.save(temp_dir / "event_scores.npy", event_scores)
        np.save(temp_dir / "event_window_counts.npy", window_counts)
        covered = ~np.isnan(event_scores)
        event_is_anomaly = covered & (event_scores >= threshold)
        event_table = features.copy()
        event_table.insert(0, "row_idx", np.arange(len(features), dtype=np.int64))
        event_table["dl_recon_score"] = event_scores
        event_table["dl_window_count"] = window_counts
        event_table["dl_is_covered"] = covered.astype(np.int8)
        event_table["dl_is_anomaly"] = event_is_anomaly.astype(np.int8)
        event_table["dl_threshold"] = threshold
        event_table["dl_score_aggregation"] = aggregation
        if "timestamp" in event_table:
            event_table["timestamp"] = _normalise_timestamp_values(event_table["timestamp"])
        event_table.to_csv(temp_dir / "event_scores.csv", index=False)

        anomaly_columns = [
            "row_idx", "event_index", "timestamp", "cosemlogical_name", "meter_type", "product",
            "log_type", "event_name", "event_code", "dl_recon_score", "dl_window_count",
            "dl_threshold", "dl_score_aggregation", "dl_is_anomaly",
        ]
        existing = [c for c in anomaly_columns if c in event_table.columns]
        anomalies = event_table.loc[event_is_anomaly, existing].copy()
        if "cosemlogical_name" in anomalies: anomalies = anomalies.rename(columns={"cosemlogical_name": "meter_id"})
        if "event_name" in anomalies: anomalies = anomalies.rename(columns={"event_name": "event"})
        anomalies.to_csv(temp_dir / "anomalies.csv", index=False)

        finite = window_scores[np.isfinite(window_scores)]
        stats = {
            "num_sequences": int(len(window_scores)),
            "num_anomalous_sequences": int(len(anomalous_primary)),
            "sequence_anomaly_rate_percent": float(len(anomalous_primary) / len(primary) * 100 if primary else 0.0),
            "num_events": int(len(features)), "num_covered_events": int(covered.sum()),
            "num_anomalous_events": int(event_is_anomaly.sum()),
            "threshold": threshold, "threshold_mode": threshold_mode,
            "threshold_percentile": threshold_pct, "aggregation": aggregation,
            "window_error_stats": {
                "min": float(np.min(finite)), "max": float(np.max(finite)),
                "mean": float(np.mean(finite)), "median": float(np.median(finite)),
                "std": float(np.std(finite)), "p95": float(np.percentile(finite,95)),
                "p99": float(np.percentile(finite,99)),
            },
        }
        write_json_atomic(temp_dir / "dl_detection_summary.json", stats)
        write_json_atomic(temp_dir / "anomaly_summary.json", stats)  # compatibility alias

        detection_run_id = f"dl_{uuid.uuid4().hex[:12]}"
        report = {
            "status": "success", "tool": "dl_detection", "tool_version": TOOL_VERSION,
            "analysis_id": analysis_id, "detection_run_id": detection_run_id, "iteration": iteration,
            "meter": {
                "meter_id": manifest.meter.meter_id, "meter_type": manifest.meter.meter_type,
                "product": manifest.meter.product,
            },
            "model": {"path": str(Path(model_path).expanduser().resolve()), "sha256": model_validation["sha256"], "config": MODEL_CONFIG},
            "runtime": {"device": str(torch_device), "batch_size": batch_size, "save_reconstructions": save_reconstructions, "threshold_calibration_sequence_count": calibration_count},
            "inputs": {
                "sequences": str(paths["sequences"]), "analysis_units": str(paths["analysis_units"]),
                "analysis_unit_ids": str(paths["analysis_unit_ids"]), "window_event_indices": str(paths["event_index_windows"]),
                "window_feature_row_indices": str(paths["feature_row_windows"] if paths["feature_row_windows"].is_file() else paths["feature_row_windows_pickle"]),
                "features": str(feature_path), "sequences_shape": list(sequences.shape),
            },
            "detection_scope": detection_scope,
            "alignment": {
                "source": "AnalysisUnit v1.0", "primary_result_granularity": "analysis_unit",
                "result_count": len(primary), "analysis_unit_count": len(units),
                "event_index_windows_match_analysis_units": True,
            },
            "threshold": {"value": threshold, "mode": threshold_mode, "percentile": threshold_pct},
            "results": stats,
            "artifacts": {
                "primary_results": str(final_dir / "dl_detection_results.jsonl"),
                "anomalous_sequences": str(final_dir / "dl_anomalies.jsonl"),
                "recon_errors": str(final_dir / "recon_errors.npy"),
                "window_scores_csv": str(final_dir / "window_scores.csv"),
                "event_scores_csv": str(final_dir / "event_scores.csv"),
                "event_anomalies_csv": str(final_dir / "anomalies.csv"),
                "summary": str(final_dir / "dl_detection_summary.json"),
            },
            "notes": [
                "DL_Detection does not create or reorder sequences.",
                "Each primary output is attached to exactly one AnalysisUnit.",
                "The reconstruction score is not a probability.",
                "event_scores.csv is a compatibility/diagnostic projection; Fusion should use dl_detection_results.jsonl.",
            ],
            "generated_at": _utc_now(),
        }
        write_json_atomic(temp_dir / "dl_detection_report.json", report)

        temp_dir.rename(final_dir)
        if moved_previous: shutil.rmtree(backup_dir, ignore_errors=True)
        return report
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if moved_previous and backup_dir.exists():
            if final_dir.exists(): shutil.rmtree(final_dir, ignore_errors=True)
            backup_dir.rename(final_dir)
        return {
            "status": "error", "error_type": type(exc).__name__, "message": str(exc),
            "analysis_id": analysis_id, "output_directory": str(final_dir),
        }


def run_guided_dl_detection(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    iteration: int,
    guided_input: str | Path,
    output_root: str | Path = "data/processed",
    model_path: str | Path = "models/demo/dl_detection/best_lstm_transformer.pt",
    device: str = "auto",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run unchanged DL inference on one adapter-built fixed-size tensor."""
    analysis_dir = Path(output_root).expanduser().resolve() / analysis_id
    final_dir = analysis_dir / "dl" / "guided_reanalysis" / analysis_unit_id / f"iteration_{iteration}" / "detection"
    temp_dir = final_dir.with_name(f".detection.tmp-{uuid.uuid4().hex[:8]}")
    backup_dir = final_dir.with_name(f".detection.backup-{uuid.uuid4().hex[:8]}")
    if final_dir.exists() and not overwrite:
        return {
            "status": "error",
            "error_type": "detection_output_already_exists",
            "message": f"Guided detection output already exists: {final_dir}",
            "analysis_id": analysis_id,
            "analysis_unit_id": analysis_unit_id,
            "iteration": iteration,
        }

    moved_previous = False
    try:
        source = Path(guided_input).expanduser().resolve()
        payload = GuidedDLInput.model_validate_json(source.read_text(encoding="utf-8-sig"))
        if payload.analysis_id != analysis_id:
            raise ValueError("guided input analysis_id mismatch")
        if payload.analysis_unit_id != analysis_unit_id:
            raise ValueError("guided input analysis_unit_id mismatch")
        if payload.analysis_iteration != iteration:
            raise ValueError("guided input analysis_iteration mismatch")

        tensor_ref = Path(payload.model_input.tensor_ref).expanduser().resolve()
        sequences = np.load(tensor_ref, allow_pickle=False)
        expected_shape = (1, MODEL_CONFIG["window_size"], MODEL_CONFIG["input_dim"])
        if tuple(sequences.shape) != expected_shape:
            raise ValueError(f"Guided sequence shape {tuple(sequences.shape)} != {expected_shape}")
        if sequences.dtype != np.float32:
            raise ValueError(f"Guided sequence dtype {sequences.dtype} != float32")

        model_validation = validate_model(model_path)
        if model_validation["status"] != "success":
            raise ValueError(
                "Invalid model checkpoint: "
                + "; ".join(model_validation.get("errors") or [model_validation.get("message", "unknown error")])
            )
        torch_device = resolve_device(device)
        model = load_model(model_path, torch_device)
        _, window_scores = predict_reconstruction_errors(
            model,
            sequences,
            batch_size=1,
            device=torch_device,
            save_reconstructions=False,
        )
        # Reuse the Phase 1 score population so the guided confidence stays on the
        # same scale as the verdict Fusion already saw.
        phase1_scores_path = analysis_dir / "dl" / "detection" / "recon_errors.npy"
        phase1_scores = (
            np.load(phase1_scores_path, allow_pickle=False)
            if phase1_scores_path.is_file() else None
        )
        score = float(window_scores[0])
        if not np.isfinite(score):
            raise ValueError("Non-finite reconstruction error was produced")

        threshold = payload.threshold
        result = DLDetectionResultV1(
            analysis_id=analysis_id,
            analysis_unit_id=analysis_unit_id,
            sequence_index=payload.source_sequence_index,
            start_event_index=payload.window.start_event_index,
            end_event_index=payload.window.end_event_index,
            event_indices=payload.window.event_indices,
            iteration=iteration,
            score=DLScore(reconstruction_error=score),
            decision=DLDecision(
                is_anomaly=score >= threshold.value,
                threshold=threshold.value,
                threshold_mode=threshold.mode,
                threshold_percentile=threshold.percentile,
                confidence=decision_confidence(score, threshold.value, calibration_scores=phase1_scores),
                confidence_method=DL_CONFIDENCE_METHOD,
            ),
            model=DLModelRef(checkpoint_sha256=model_validation["sha256"]),
        )

        if final_dir.exists():
            final_dir.rename(backup_dir)
            moved_previous = True
        temp_dir.mkdir(parents=True, exist_ok=False)
        write_detection_results(temp_dir / "dl_detection_results.jsonl", [result])
        np.save(temp_dir / "recon_errors.npy", window_scores.astype(np.float32, copy=False))
        summary = {
            "analysis_unit_id": analysis_unit_id,
            "iteration": iteration,
            "reconstruction_error": score,
            "is_anomaly": result.decision.is_anomaly,
            "confidence": result.decision.confidence,
            "confidence_method": result.decision.confidence_method,
            "threshold": threshold.model_dump(mode="json"),
            "window": payload.window.model_dump(mode="json"),
        }
        write_json_atomic(temp_dir / "dl_detection_summary.json", summary)
        report = {
            "status": "success",
            "tool": "dl_detection",
            "tool_version": TOOL_VERSION,
            "analysis_id": analysis_id,
            "analysis_unit_id": analysis_unit_id,
            "iteration": iteration,
            "mode": "guided_dl_reanalysis",
            "model": {
                "path": str(Path(model_path).expanduser().resolve()),
                "sha256": model_validation["sha256"],
                "config": MODEL_CONFIG,
            },
            "threshold": {
                **threshold.model_dump(mode="json"),
                "preserved_from_iteration": payload.source_dl_iteration,
            },
            "input": {
                "guided_input_ref": str(source),
                "tensor_ref": str(tensor_ref),
                "shape": list(sequences.shape),
                "dtype": str(sequences.dtype),
                "window_event_indices": payload.window.event_indices,
            },
            "artifacts": {
                "primary_results": str(final_dir / "dl_detection_results.jsonl"),
                "recon_errors": str(final_dir / "recon_errors.npy"),
                "summary": str(final_dir / "dl_detection_summary.json"),
            },
            "notes": [
                "The historical model, checkpoint, feature scaling and threshold are unchanged.",
                "Only the fixed-size 20-event window was translated from Fusion context guidance.",
            ],
            "generated_at": _utc_now(),
        }
        write_json_atomic(temp_dir / "dl_detection_report.json", report)
        temp_dir.rename(final_dir)
        if moved_previous:
            shutil.rmtree(backup_dir, ignore_errors=True)
        return report
    except Exception as exc:
        shutil.rmtree(temp_dir, ignore_errors=True)
        if moved_previous and backup_dir.exists():
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            backup_dir.rename(final_dir)
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "analysis_id": analysis_id,
            "analysis_unit_id": analysis_unit_id,
            "iteration": iteration,
            "output_directory": str(final_dir),
        }


def validate_output(analysis_id: str, *, output_root: str | Path = "data/processed") -> dict[str, Any]:
    analysis_dir = Path(output_root).expanduser().resolve() / analysis_id
    paths = input_paths(analysis_dir)
    result_path = paths["dl_dir"] / "detection" / "dl_detection_results.jsonl"
    try:
        units = load_analysis_units(paths["analysis_units"])
        report_path = paths["dl_dir"] / "detection" / "dl_detection_report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8-sig"))
            scope = report.get("detection_scope") if isinstance(report, Mapping) else None
            requested = (
                scope.get("requested_analysis_unit_ids")
                if isinstance(scope, Mapping)
                else None
            )
            if isinstance(requested, list) and requested:
                units_by_id = {unit.analysis_unit_id: unit for unit in units}
                units = [units_by_id[str(unit_id)] for unit_id in requested if str(unit_id) in units_by_id]
        results = list(iter_detection_results(result_path))
        errors: list[str] = []
        if len(results) != len(units): errors.append(f"results={len(results)}, analysis_units={len(units)}")
        for i, (result, unit) in enumerate(zip(results, units)):
            if result.analysis_id != analysis_id: errors.append(f"result {i}: wrong analysis_id")
            if result.analysis_unit_id != unit.analysis_unit_id: errors.append(f"result {i}: analysis_unit_id mismatch")
            if result.sequence_index != unit.sequence_index: errors.append(f"result {i}: sequence_index mismatch")
            if result.event_indices != unit.event_indices: errors.append(f"result {i}: event_indices mismatch")
            if len(errors) >= 20: break
        return {
            "status": "success" if not errors else "error", "analysis_id": analysis_id,
            "result_count": len(results), "analysis_unit_count": len(units),
            "primary_results": str(result_path), "errors": errors,
        }
    except Exception as exc:
        return {"status": "error", "error_type": type(exc).__name__, "message": str(exc), "analysis_id": analysis_id}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Canonical-aligned LSTM+Transformer DL anomaly detection.")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate-model"); p.add_argument("--model", default="models/demo/dl_detection/best_lstm_transformer.pt")
    p = sub.add_parser("validate-input"); p.add_argument("--analysis-id", required=True); p.add_argument("--output-root", default="data/processed")
    p = sub.add_parser("validate-output"); p.add_argument("--analysis-id", required=True); p.add_argument("--output-root", default="data/processed")
    p = sub.add_parser("run")
    p.add_argument("--analysis-id", required=True); p.add_argument("--output-root", default="data/processed")
    p.add_argument("--model", default="models/demo/dl_detection/best_lstm_transformer.pt")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    p.add_argument("--threshold-percentile", type=float, default=DEFAULT_THRESHOLD_PERCENTILE)
    p.add_argument("--threshold-value", type=float)
    p.add_argument("--aggregation", choices=sorted(SUPPORTED_AGGREGATIONS), default=DEFAULT_SCORE_AGGREGATION)
    p.add_argument("--save-reconstructions", action="store_true")
    p.add_argument("--iteration", type=int, default=1)
    p.add_argument(
        "--analysis-unit-id",
        action="append",
        default=[],
        help="Restrict primary DL detection to this AnalysisUnit ID. Repeat for multiple IDs.",
    )
    p.add_argument("--overwrite", action="store_true")
    p = sub.add_parser("run-guided")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--analysis-unit-id", required=True)
    p.add_argument("--iteration", required=True, type=int)
    p.add_argument("--guided-input", required=True)
    p.add_argument("--output-root", default="data/processed")
    p.add_argument("--model", default="models/demo/dl_detection/best_lstm_transformer.pt")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--overwrite", action="store_true")
    return parser


def _journal_artifacts(
    options: Mapping[str, Any],
    result: Any,
) -> list[JournalArtifact]:
    if options.get("_command") not in {"run", "run-guided"} or result != 0:
        return []

    analysis_dir = Path(options.get("output_root", "data/processed")).expanduser().resolve() / str(options["analysis_id"])
    if options.get("_command") == "run-guided":
        report_path = analysis_dir / "dl" / "guided_reanalysis" / str(options["analysis_unit_id"]) / f"iteration_{int(options['iteration'])}" / "detection" / "dl_detection_report.json"
    else:
        report_path = analysis_dir / "dl" / "detection" / "dl_detection_report.json"
    if not report_path.is_file():
        return []

    iteration = int(options.get("iteration", 1))
    artifacts = [
        JournalArtifact(
            path=report_path,
            kind="dl_detection_report",
            iteration=iteration,
        )
    ]
    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return artifacts

    kinds = {
        "primary_results": "dl_detection_results",
        "anomalous_sequences": "dl_anomalous_sequences",
        "recon_errors": "dl_reconstruction_errors",
        "window_scores_csv": "dl_window_scores",
        "event_scores_csv": "dl_event_scores",
        "event_anomalies_csv": "dl_event_anomalies",
        "summary": "dl_detection_summary",
    }
    report_artifacts = report.get("artifacts")
    if isinstance(report_artifacts, Mapping):
        for name, kind in kinds.items():
            path = report_artifacts.get(name)
            if path and Path(path).expanduser().is_file():
                artifacts.append(
                    JournalArtifact(
                        path=path,
                        kind=kind,
                        metadata={"role": name},
                        iteration=iteration,
                    )
                )
    return artifacts


@journaled_cli(
    TOOL_NAME,
    artifact_resolver=_journal_artifacts,
    input_fields=(
        "analysis_id",
        "model",
        "batch_size",
        "device",
        "threshold_percentile",
        "threshold_value",
        "aggregation",
        "iteration",
        "analysis_unit_id",
        "analysis_unit_ids",
        "guided_input",
    ),
)
def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "validate-model": result = validate_model(args.model)
    elif args.command == "validate-input": result = validate_analysis_input(args.analysis_id, output_root=args.output_root)
    elif args.command == "validate-output": result = validate_output(args.analysis_id, output_root=args.output_root)
    elif args.command == "run":
        result = run_dl_detection(
            analysis_id=args.analysis_id, output_root=args.output_root, model_path=args.model,
            batch_size=args.batch_size, device=args.device,
            threshold_percentile=args.threshold_percentile, threshold_value=args.threshold_value,
            aggregation=args.aggregation, save_reconstructions=args.save_reconstructions,
            iteration=args.iteration, analysis_unit_ids=args.analysis_unit_id,
            overwrite=args.overwrite,
        )
    else:
        result = run_guided_dl_detection(
            analysis_id=args.analysis_id,
            analysis_unit_id=args.analysis_unit_id,
            iteration=args.iteration,
            guided_input=args.guided_input,
            output_root=args.output_root,
            model_path=args.model,
            device=args.device,
            overwrite=args.overwrite,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
