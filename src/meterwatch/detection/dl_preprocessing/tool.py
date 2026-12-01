from __future__ import annotations

import argparse
import json
import pickle
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from meterwatch.memory.analysis_state.external_journal import (
    JournalArtifact,
    journaled_cli,
)
from meterwatch.detection.dl_preprocessing import (
    build_features,
    build_sequences_from_analysis_units,
    canonical_events_to_dl_rows,
    canonical_paths,
    load_analysis_units,
    load_artifacts,
    load_events,
    load_manifest,
    save_dataframe,
    scale_features,
    validate_alignment,
    validate_artifacts,
    validate_canonical_inputs,
    validate_input_files,
    write_json,
    write_jsonl,
)

TOOL_VERSION = "4.0.0-canonical-aligned"
TOOL_NAME = "DL_Preprocessing"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_analysis_id(value: str) -> str:
    import re
    text = str(value).strip()
    if not text or re.fullmatch(r"[A-Za-z0-9._-]+", text) is None:
        raise ValueError("analysis_id may contain only letters, digits, '.', '_' and '-'.")
    return text


def dl_preprocess(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    artifacts_dir: str | Path = "models/demo/dl_preprocessing",
    embeddings_file: Optional[str | Path] = None,
    training_metadata: Optional[str | Path] = None,
    manifest_path: str | Path | None = None,
    events_path: str | Path | None = None,
    analysis_units_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    safe_analysis_id = _safe_analysis_id(analysis_id)
    analysis_dir = Path(output_root).expanduser().resolve() / safe_analysis_id
    final_dl = analysis_dir / "dl"
    temp_dl = analysis_dir / f".dl.tmp-{uuid.uuid4().hex[:8]}"
    backup_dl = analysis_dir / f".dl.backup-{uuid.uuid4().hex[:8]}"

    if final_dl.exists() and not overwrite:
        return {
            "status": "error",
            "error_type": "dl_output_already_exists",
            "message": f"DL output already exists: {final_dl}",
            "analysis_id": safe_analysis_id,
            "output_directory": str(final_dl),
        }

    paths = canonical_paths(
        analysis_id=safe_analysis_id,
        output_root=output_root,
        manifest_path=manifest_path,
        events_path=events_path,
        analysis_units_path=analysis_units_path,
    )

    moved_previous = False
    try:
        manifest = load_manifest(paths["manifest"])
        events = load_events(paths["events"])
        units = load_analysis_units(paths["analysis_units"])
        input_validation = validate_canonical_inputs(
            analysis_id=safe_analysis_id,
            manifest=manifest,
            events=events,
            units=units,
        )
        if input_validation["status"] != "success":
            raise ValueError("Invalid canonical inputs: " + "; ".join(input_validation["errors"]))

        artifacts = load_artifacts(artifacts_dir)

        analysis_dir.mkdir(parents=True, exist_ok=True)
        if final_dl.exists():
            final_dl.rename(backup_dl)
            moved_previous = True
        temp_dl.mkdir(parents=True, exist_ok=False)

        tabular_dir = temp_dl / "tabular"
        features_dir = temp_dl / "features"
        arrays_dir = temp_dl / "arrays"
        diagnostics_dir = temp_dl / "diagnostics"
        for directory in (tabular_dir, features_dir, arrays_dir, diagnostics_dir):
            directory.mkdir(parents=True, exist_ok=True)

        raw_events, canonical_bridge = canonical_events_to_dl_rows(
            manifest=manifest,
            events=events,
            log_encoder=artifacts.le_log,
        )
        if len(raw_events) != len(events):
            raise RuntimeError("Canonical-to-DL bridge changed the number of logical events.")

        raw_path, raw_storage = save_dataframe(
            raw_events,
            tabular_dir / "raw_events_inference.parquet",
        )

        features, diagnostics = build_features(
            raw_events,
            artifacts,
            embeddings_file=embeddings_file,
        )
        if len(features) != len(events):
            raise RuntimeError("DL feature engineering changed the number of canonical events.")
        if features["event_index"].duplicated().any():
            raise RuntimeError("DL feature engineering duplicated canonical event_index values.")

        feature_path, feature_storage = save_dataframe(
            features,
            features_dir / "features_inference.parquet",
        )
        features.dtypes.astype(str).rename("dtype").to_csv(
            features_dir / "features_schema_inference.csv"
        )

        scaled, feature_metadata = scale_features(
            features,
            artifacts,
            training_metadata=training_metadata,
        )
        (
            sequences,
            feature_row_windows,
            event_index_windows,
            analysis_unit_ids,
            alignment_records,
        ) = build_sequences_from_analysis_units(
            features=features,
            scaled=scaled,
            analysis_units=units,
        )
        alignment_validation = validate_alignment(
            analysis_units=units,
            feature_rows=feature_row_windows,
            event_indices=event_index_windows,
            unit_ids=analysis_unit_ids,
        )
        if alignment_validation["status"] != "success":
            raise RuntimeError("AnalysisUnit alignment failed: " + "; ".join(alignment_validation["errors"]))

        np.save(arrays_dir / "X_inference_scaled.npy", scaled)
        np.save(arrays_dir / "X_inference_seq.npy", sequences)
        # Compatibility bridge for current DL_Detection: these are feature-row indices.
        np.save(arrays_dir / "window_indices.npy", feature_row_windows)
        # Canonical alignment for the new architecture.
        np.save(arrays_dir / "window_event_indices.npy", event_index_windows)
        with (arrays_dir / "window_idx_inference.pkl").open("wb") as handle:
            pickle.dump(
                [row.copy() for row in feature_row_windows],
                handle,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        write_json(arrays_dir / "analysis_unit_ids.json", analysis_unit_ids)
        write_jsonl(arrays_dir / "sequence_alignment.jsonl", alignment_records)

        feature_metadata.update(
            {
                "window_size": 20,
                "stride": 5,
                "sequence_source": "AnalysisUnit v1.0",
                "sequence_count": len(units),
                "event_identity_column": "event_index",
                "feature_row_order": "timestamp_order",
                "tensor_event_order": "AnalysisUnit.event_indices",
            }
        )
        write_json(features_dir / "feature_meta_inference.json", feature_metadata)

        diagnostics["canonical_bridge"] = canonical_bridge
        diagnostics["alignment_validation"] = alignment_validation
        diagnostics["canonical_input_validation"] = input_validation
        write_json(
            diagnostics_dir / "canonical_alignment_and_feature_diagnostics.json",
            diagnostics,
        )

        report = {
            "status": "success",
            "tool": "dl_preprocessing",
            "tool_version": TOOL_VERSION,
            "analysis_id": safe_analysis_id,
            "meter_id": manifest.meter.meter_id,
            "meter_type": manifest.meter.meter_type,
            "product": manifest.meter.product,
            "canonical_inputs": {key: str(value) for key, value in paths.items()},
            "rows": {
                "canonical_events": len(events),
                "raw_events": len(raw_events),
                "features": len(features),
            },
            "shapes": {
                "scaled": list(scaled.shape),
                "sequences": list(sequences.shape),
                "window_feature_row_indices": list(feature_row_windows.shape),
                "window_event_indices": list(event_index_windows.shape),
            },
            "sequence_alignment": {
                "source": "analysis_units.jsonl",
                "sequence_count": len(units),
                "window_size": 20,
                "stride": 5,
                "analysis_unit_ids_first": analysis_unit_ids[:3],
                "analysis_unit_ids_last": analysis_unit_ids[-3:] if analysis_unit_ids else [],
                "dl_created_its_own_windows": False,
            },
            "compatibility": {
                "current_dl_detection_window_indices": "feature-row indices preserved in window_indices.npy",
                "canonical_window_indices": "window_event_indices.npy",
            },
            "storage_formats": {
                "raw_events": raw_storage,
                "features": feature_storage,
            },
            "diagnostics_summary": {
                "unknown_counts": diagnostics["unknown_counts"],
                "unresolved_log_types": canonical_bridge["unresolved_log_types"],
                "embedding_reference_used": embeddings_file is not None,
            },
            "artifacts": {
                "raw_events": str(final_dl / "tabular" / raw_path.name),
                "features": str(final_dl / "features" / feature_path.name),
                "scaled": str(final_dl / "arrays" / "X_inference_scaled.npy"),
                "sequences": str(final_dl / "arrays" / "X_inference_seq.npy"),
                "window_indices": str(final_dl / "arrays" / "window_indices.npy"),
                "window_event_indices": str(final_dl / "arrays" / "window_event_indices.npy"),
                "analysis_unit_ids": str(final_dl / "arrays" / "analysis_unit_ids.json"),
                "sequence_alignment": str(final_dl / "arrays" / "sequence_alignment.jsonl"),
                "feature_metadata": str(final_dl / "features" / "feature_meta_inference.json"),
                "diagnostics": str(final_dl / "diagnostics" / "canonical_alignment_and_feature_diagnostics.json"),
            },
            "generated_at": _utc_now(),
        }
        write_json(temp_dl / "dl_preprocessing_report.json", report)

        temp_dl.rename(final_dl)
        if moved_previous:
            shutil.rmtree(backup_dl, ignore_errors=True)
        return report

    except Exception as exc:
        shutil.rmtree(temp_dl, ignore_errors=True)
        if moved_previous and backup_dl.exists():
            if final_dl.exists():
                shutil.rmtree(final_dl, ignore_errors=True)
            backup_dl.rename(final_dl)
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "analysis_id": safe_analysis_id,
            "canonical_inputs": {key: str(value) for key, value in paths.items()},
            "output_directory": str(final_dl),
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare canonical smart-meter events for the trained DL detector, "
            "using AnalysisUnit v1.0 as the only sequence definition."
        )
    )
    commands = parser.add_subparsers(dest="command", required=True)

    validate_artifacts_parser = commands.add_parser("validate-artifacts")
    validate_artifacts_parser.add_argument("--artifacts-dir", default="models/demo/dl_preprocessing")

    validate_input_parser = commands.add_parser("validate-input")
    validate_input_parser.add_argument("--analysis-id", required=True)
    validate_input_parser.add_argument("--output-root", default="data/processed")
    validate_input_parser.add_argument("--manifest-path")
    validate_input_parser.add_argument("--events-path")
    validate_input_parser.add_argument("--analysis-units-path")

    run_parser = commands.add_parser("run")
    run_parser.add_argument("--analysis-id", required=True)
    run_parser.add_argument("--output-root", default="data/processed")
    run_parser.add_argument("--artifacts-dir", default="models/demo/dl_preprocessing")
    run_parser.add_argument("--embeddings-file")
    run_parser.add_argument("--training-metadata")
    run_parser.add_argument("--manifest-path")
    run_parser.add_argument("--events-path")
    run_parser.add_argument("--analysis-units-path")
    run_parser.add_argument("--overwrite", action="store_true")
    return parser


def _journal_artifacts(
    options: Mapping[str, Any],
    result: Any,
) -> list[JournalArtifact]:
    if options.get("_command") != "run" or result != 0:
        return []

    report_path = (
        Path(options.get("output_root", "data/processed")).expanduser().resolve()
        / str(options["analysis_id"])
        / "dl"
        / "dl_preprocessing_report.json"
    )
    if not report_path.is_file():
        return []

    artifacts = [
        JournalArtifact(path=report_path, kind="dl_preprocessing_report")
    ]
    try:
        report = json.loads(report_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return artifacts

    kinds = {
        "raw_events": "dl_raw_events",
        "features": "dl_features",
        "scaled": "dl_scaled_features",
        "sequences": "dl_sequences",
        "window_indices": "dl_window_indices",
        "window_event_indices": "dl_window_event_indices",
        "analysis_unit_ids": "dl_analysis_unit_ids",
        "sequence_alignment": "dl_sequence_alignment",
        "feature_metadata": "dl_feature_metadata",
        "diagnostics": "dl_preprocessing_diagnostics",
    }
    report_artifacts = report.get("artifacts")
    if isinstance(report_artifacts, Mapping):
        for name, kind in kinds.items():
            path = report_artifacts.get(name)
            if path and Path(path).expanduser().is_file():
                artifacts.append(
                    JournalArtifact(path=path, kind=kind, metadata={"role": name})
                )
    return artifacts


@journaled_cli(
    TOOL_NAME,
    artifact_resolver=_journal_artifacts,
    input_fields=(
        "analysis_id",
        "artifacts_dir",
        "embeddings_file",
        "training_metadata",
        "manifest_path",
        "events_path",
        "analysis_units_path",
    ),
)
def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-artifacts":
        result = validate_artifacts(args.artifacts_dir)
    elif args.command == "validate-input":
        result = validate_input_files(
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            manifest_path=args.manifest_path,
            events_path=args.events_path,
            analysis_units_path=args.analysis_units_path,
        )
    else:
        result = dl_preprocess(
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            artifacts_dir=args.artifacts_dir,
            embeddings_file=args.embeddings_file,
            training_metadata=args.training_metadata,
            manifest_path=args.manifest_path,
            events_path=args.events_path,
            analysis_units_path=args.analysis_units_path,
            overwrite=args.overwrite,
        )

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
