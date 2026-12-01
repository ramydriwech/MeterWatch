from __future__ import annotations

import argparse
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from meterwatch.memory.analysis_state.external_journal import (
    JournalArtifact,
    journaled_cli,
)
from meterwatch.memory.analysis_state.store import load_state_for_analysis
from meterwatch.detection.dl_detection.config import MODEL_CONFIG


TOOL_NAME = "Guided_DL_Reanalysis_Adapter"
TOOL_VERSION = "1.0.0"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GuidedDLRecommendation(StrictModel):
    reason: str = Field(min_length=1, max_length=1000)
    focus_event_indices: list[int] = Field(default_factory=list, max_length=20)
    need_context_before: bool
    need_context_after: bool
    context_before_events: int = Field(default=0, ge=0, le=100)
    context_after_events: int = Field(default=0, ge=0, le=100)
    context_reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_context(self) -> "GuidedDLRecommendation":
        if not self.need_context_before and not self.need_context_after:
            raise ValueError("guided DL reanalysis must request context before and/or after")
        if self.need_context_before != (self.context_before_events > 0):
            raise ValueError("context_before_events must be positive exactly when context before is requested")
        if self.need_context_after != (self.context_after_events > 0):
            raise ValueError("context_after_events must be positive exactly when context after is requested")
        if len(self.focus_event_indices) != len(set(self.focus_event_indices)):
            raise ValueError("focus_event_indices must be unique")
        return self


class GuidedDLThreshold(StrictModel):
    value: float = Field(ge=0.0)
    mode: Literal["fixed", "percentile"]
    percentile: float | None = Field(default=None, ge=0.0, le=100.0)

    @model_validator(mode="after")
    def validate_mode(self) -> "GuidedDLThreshold":
        if self.mode == "fixed" and self.percentile is not None:
            raise ValueError("percentile must be null for a fixed threshold")
        if self.mode == "percentile" and self.percentile is None:
            raise ValueError("percentile is required for a percentile threshold")
        return self


class GuidedDLWindow(StrictModel):
    source_start_event_index: int = Field(ge=0)
    source_end_event_index: int = Field(ge=0)
    start_event_index: int = Field(ge=0)
    end_event_index: int = Field(ge=0)
    event_indices: list[int] = Field(min_length=20, max_length=20)
    feature_row_indices: list[int] = Field(min_length=20, max_length=20)
    focus_event_indices_used: list[int] = Field(min_length=1, max_length=20)
    shift_events: int
    requested_context_before: int = Field(ge=0)
    requested_context_after: int = Field(ge=0)
    available_context_before_focus: int = Field(ge=0)
    available_context_after_focus: int = Field(ge=0)
    boundary_clamped: bool

    @model_validator(mode="after")
    def validate_window(self) -> "GuidedDLWindow":
        expected = list(range(self.start_event_index, self.end_event_index + 1))
        if self.event_indices != expected or len(expected) != MODEL_CONFIG["window_size"]:
            raise ValueError("guided DL event_indices must be one contiguous 20-event window")
        return self


class GuidedDLModelInput(StrictModel):
    tensor_ref: str
    event_indices_ref: str
    feature_row_indices_ref: str
    shape: tuple[Literal[1], Literal[20], Literal[386]] = (1, 20, 386)
    dtype: Literal["float32"] = "float32"


class GuidedDLInput(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["success"] = "success"
    tool: Literal["Guided_DL_Reanalysis_Adapter"] = TOOL_NAME
    tool_version: str = TOOL_VERSION
    analysis_id: str
    analysis_unit_id: str
    analysis_iteration: int = Field(ge=2, le=4)
    source_dl_iteration: int = Field(ge=1, le=3)
    source_sequence_index: int = Field(ge=0)
    recommendation: GuidedDLRecommendation
    window: GuidedDLWindow
    model_input: GuidedDLModelInput
    threshold: GuidedDLThreshold
    source_refs: dict[str, str]


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object: {source}")
    return payload


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_recommendation(path: str | Path) -> GuidedDLRecommendation:
    payload: Any = _read_json(path)
    if isinstance(payload.get("phase2"), Mapping):
        phase2 = payload["phase2"]
        if phase2.get("required_action") != "guided_dl_reanalysis":
            raise ValueError("Fusion output does not request guided_dl_reanalysis")
        payload = phase2.get("recommendation")
    if not isinstance(payload, Mapping):
        raise ValueError("recommendation file must contain a recommendation or Fusion output")
    return GuidedDLRecommendation.model_validate(payload)


def _read_jsonl_result(path: Path, analysis_unit_id: str, iteration: int) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not raw.strip():
            continue
        row = json.loads(raw)
        if not isinstance(row, dict):
            raise ValueError(f"Invalid DL JSONL object at {path}:{line_number}")
        if str(row.get("analysis_unit_id") or "") != analysis_unit_id:
            continue
        if int(row.get("iteration") or 1) <= iteration:
            candidates.append(row)
    if not candidates:
        raise KeyError(f"No DL result for {analysis_unit_id} at or before iteration {iteration}")
    return max(candidates, key=lambda row: int(row.get("iteration") or 1))


def _latest_dl_result(state: Any, analysis_unit_id: str, before_iteration: int) -> tuple[dict[str, Any], Path, int]:
    unit = state.logs[analysis_unit_id]
    rows = sorted(
        (row for row in unit.iterations if int(row.iteration) < before_iteration),
        key=lambda row: int(row.iteration),
        reverse=True,
    )
    for row in rows:
        stage = row.dl
        if stage.status != "completed" or not stage.output_ref:
            continue
        source = Path(stage.output_ref).expanduser().resolve()
        if not source.is_file():
            continue
        payload = (
            _read_jsonl_result(source, analysis_unit_id, int(row.iteration))
            if source.suffix.lower() == ".jsonl"
            else _read_json(source)
        )
        if str(payload.get("status") or "success").lower() == "success":
            return payload, source, int(row.iteration)
    raise ValueError("No completed valid DL result exists before the requested reanalysis iteration")


def _preprocessing_artifacts(state: Any, analysis_dir: Path) -> tuple[Path, Path, Path]:
    report_ref = state.preprocessing.dl.output_ref
    report = Path(report_ref).expanduser().resolve() if report_ref else analysis_dir / "dl" / "dl_preprocessing_report.json"
    if not report.is_file():
        raise FileNotFoundError(f"DL preprocessing report not found: {report}")
    payload = _read_json(report)
    artifacts = payload.get("artifacts") if isinstance(payload.get("artifacts"), Mapping) else {}
    scaled = Path(str(artifacts.get("scaled") or analysis_dir / "dl" / "arrays" / "X_inference_scaled.npy")).expanduser().resolve()
    features = Path(str(artifacts.get("features") or analysis_dir / "dl" / "features" / "features_inference.parquet")).expanduser().resolve()
    if not scaled.is_file():
        raise FileNotFoundError(f"Scaled DL features not found: {scaled}")
    if not features.is_file():
        fallbacks = [features.with_suffix(".pkl"), features.with_suffix(".csv")]
        features = next((candidate for candidate in fallbacks if candidate.is_file()), features)
    if not features.is_file():
        raise FileNotFoundError(f"DL feature table not found: {features}")
    return report, scaled, features


def _load_features(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".pkl", ".pickle"}:
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported DL feature table format: {path}")


def select_reanalysis_window(
    *,
    original_start: int,
    original_end: int,
    event_count: int,
    recommendation: GuidedDLRecommendation,
) -> tuple[list[int], dict[str, int | bool | list[int]]]:
    window_size = int(MODEL_CONFIG["window_size"])
    if event_count < window_size:
        raise ValueError(f"At least {window_size} canonical events are required")
    focus = sorted(recommendation.focus_event_indices)
    if not focus:
        if recommendation.need_context_before and recommendation.need_context_after:
            focus = [original_start, original_end]
        elif recommendation.need_context_before:
            focus = [original_start]
        else:
            focus = [original_end]
    if focus[0] < original_start or focus[-1] > original_end:
        raise ValueError("focus_event_indices must belong to the source sequence core")

    before_requested = recommendation.context_before_events
    after_requested = recommendation.context_after_events
    max_start = event_count - window_size
    focus_min, focus_max = focus[0], focus[-1]
    candidates = [
        start
        for start in range(max_start + 1)
        if start <= focus_min and start + window_size - 1 >= focus_max
    ]
    if not candidates:
        raise ValueError("No fixed-size DL window can preserve all focus_event_indices")

    def score(start: int) -> tuple[int, int, int]:
        before_available = focus_min - start
        after_available = start + window_size - 1 - focus_max
        deficit = max(0, before_requested - before_available) + max(0, after_requested - after_available)
        return deficit, abs(start - original_start), start

    selected_start = min(candidates, key=score)
    selected_end = selected_start + window_size - 1
    before_available = focus_min - selected_start
    after_available = selected_end - focus_max
    boundary_clamped = (
        before_available < before_requested or after_available < after_requested
    )
    return list(range(selected_start, selected_end + 1)), {
        "focus_event_indices_used": focus,
        "available_context_before_focus": before_available,
        "available_context_after_focus": after_available,
        "boundary_clamped": boundary_clamped,
    }


def build_guided_dl_input(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    analysis_iteration: int,
    recommendation_path: str | Path,
    output_root: str | Path = "data/processed",
    overwrite: bool = False,
) -> tuple[GuidedDLInput, Path]:
    if analysis_iteration < 2 or analysis_iteration > 4:
        raise ValueError("guided DL reanalysis analysis_iteration must be between 2 and 4")
    state = load_state_for_analysis(output_root, analysis_id)
    if analysis_unit_id not in state.logs:
        if analysis_unit_id in state.non_logs:
            raise ValueError("guided DL reanalysis only supports log seq_* units")
        raise KeyError(f"Unknown log unit: {analysis_unit_id}")
    recommendation = _load_recommendation(recommendation_path)
    unit = state.logs[analysis_unit_id]
    original_start = int(unit.sequence.start_event_index)
    original_end = int(unit.sequence.end_event_index)
    event_count = int(state.canonical_data.event_count)
    event_indices, context = select_reanalysis_window(
        original_start=original_start,
        original_end=original_end,
        event_count=event_count,
        recommendation=recommendation,
    )

    dl_payload, dl_ref, source_iteration = _latest_dl_result(
        state, analysis_unit_id, analysis_iteration
    )
    decision = dl_payload.get("decision") if isinstance(dl_payload.get("decision"), Mapping) else {}
    threshold = GuidedDLThreshold(
        value=float(decision["threshold"]),
        mode=str(decision["threshold_mode"]),
        percentile=decision.get("threshold_percentile"),
    )

    analysis_dir = Path(output_root).expanduser().resolve() / analysis_id
    preprocessing_report, scaled_ref, features_ref = _preprocessing_artifacts(state, analysis_dir)
    scaled = np.load(scaled_ref, allow_pickle=False)
    features = _load_features(features_ref).reset_index(drop=True)
    if scaled.ndim != 2 or scaled.shape[1] != MODEL_CONFIG["input_dim"]:
        raise ValueError(
            f"Scaled features shape {tuple(scaled.shape)} is incompatible with input_dim={MODEL_CONFIG['input_dim']}"
        )
    if len(scaled) != len(features) or "event_index" not in features.columns:
        raise ValueError("DL scaled features and event_index feature rows are not aligned")
    event_to_row = {
        int(event_index): row_index
        for row_index, event_index in enumerate(features["event_index"].tolist())
    }
    missing = [event_index for event_index in event_indices if event_index not in event_to_row]
    if missing:
        raise ValueError(f"DL feature table is missing canonical events: {missing}")
    feature_rows = [event_to_row[event_index] for event_index in event_indices]
    tensor = scaled[np.asarray(feature_rows, dtype=np.int64)].astype(np.float32, copy=False)[None, :, :]
    expected_shape = (1, MODEL_CONFIG["window_size"], MODEL_CONFIG["input_dim"])
    if tuple(tensor.shape) != expected_shape:
        raise ValueError(f"Guided tensor shape {tuple(tensor.shape)} != {expected_shape}")

    directory = analysis_dir / "dl" / "guided_reanalysis" / analysis_unit_id / f"iteration_{analysis_iteration}" / "input"
    output_ref = directory / "guided_dl_input.json"
    if output_ref.exists() and not overwrite:
        raise FileExistsError(f"Guided DL input already exists: {output_ref}; pass overwrite=True")
    directory.mkdir(parents=True, exist_ok=True)
    tensor_ref = directory / "X_guided_seq.npy"
    event_indices_ref = directory / "window_event_indices.npy"
    feature_rows_ref = directory / "window_feature_row_indices.npy"
    np.save(tensor_ref, tensor)
    np.save(event_indices_ref, np.asarray([event_indices], dtype=np.int64))
    np.save(feature_rows_ref, np.asarray([feature_rows], dtype=np.int64))

    payload = GuidedDLInput(
        analysis_id=analysis_id,
        analysis_unit_id=analysis_unit_id,
        analysis_iteration=analysis_iteration,
        source_dl_iteration=source_iteration,
        source_sequence_index=int(unit.sequence.sequence_index),
        recommendation=recommendation,
        window=GuidedDLWindow(
            source_start_event_index=original_start,
            source_end_event_index=original_end,
            start_event_index=event_indices[0],
            end_event_index=event_indices[-1],
            event_indices=event_indices,
            feature_row_indices=feature_rows,
            shift_events=event_indices[0] - original_start,
            requested_context_before=recommendation.context_before_events,
            requested_context_after=recommendation.context_after_events,
            **context,
        ),
        model_input=GuidedDLModelInput(
            tensor_ref=str(tensor_ref.resolve()),
            event_indices_ref=str(event_indices_ref.resolve()),
            feature_row_indices_ref=str(feature_rows_ref.resolve()),
        ),
        threshold=threshold,
        source_refs={
            "fusion_recommendation": str(Path(recommendation_path).expanduser().resolve()),
            "source_dl_result": str(dl_ref),
            "dl_preprocessing_report": str(preprocessing_report),
            "scaled_features": str(scaled_ref),
            "feature_table": str(features_ref),
        },
    )
    _write_json_atomic(output_ref, payload.model_dump(mode="json"))
    return payload, output_ref.resolve()


def _journal_artifacts(options: Mapping[str, Any], result: Any) -> list[JournalArtifact]:
    if result != 0:
        return []
    path = (
        Path(options.get("output_root", "data/processed")).expanduser().resolve()
        / str(options["analysis_id"])
        / "dl"
        / "guided_reanalysis"
        / str(options["analysis_unit_id"])
        / f"iteration_{int(options['analysis_iteration'])}"
        / "input"
        / "guided_dl_input.json"
    )
    return [JournalArtifact(path=path, kind="guided_dl_reanalysis_input", iteration=int(options["analysis_iteration"]))]


@journaled_cli(
    TOOL_NAME,
    artifact_resolver=_journal_artifacts,
    unit_type="log",
    input_fields=("analysis_id", "analysis_unit_id", "analysis_iteration", "recommendation_path"),
)
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Translate Fusion DL context guidance into a fixed-size DL input.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("build-one")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--analysis-unit-id", required=True)
    run.add_argument("--analysis-iteration", required=True, type=int)
    run.add_argument("--recommendation-path", required=True)
    run.add_argument("--output-root", default="data/processed")
    run.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    _, output_ref = build_guided_dl_input(
        analysis_id=args.analysis_id,
        analysis_unit_id=args.analysis_unit_id,
        analysis_iteration=args.analysis_iteration,
        recommendation_path=args.recommendation_path,
        output_root=args.output_root,
        overwrite=args.overwrite,
    )
    print(str(output_ref))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
