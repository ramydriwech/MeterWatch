from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from meterwatch.ingestion.sequences import (
    ANALYSIS_UNIT_SCHEMA_VERSION,
    DEFAULT_CONTEXT_AFTER,
    DEFAULT_CONTEXT_BEFORE,
    STRIDE_V1,
    WINDOW_SIZE_V1,
    expected_sequence_count,
    iter_analysis_units,
    iter_analysis_units_from_indices,
    load_manifest,
    read_event_indices,
    validate_analysis_units,
    validate_manifest_event_count,
    write_analysis_units_atomic,
    write_json_atomic,
)


TOOL_VERSION = "1.0.0"


def _shared_dir(output_root: str | Path, analysis_id: str) -> Path:
    return Path(output_root) / analysis_id / "shared"


def _paths(output_root: str | Path, analysis_id: str) -> dict[str, Path]:
    shared = _shared_dir(output_root, analysis_id)
    return {
        "manifest": shared / "canonical_manifest.json",
        "events": shared / "canonical_events.jsonl",
        "analysis_units": shared / "analysis_units.jsonl",
        "report": shared / "sequence_build_report.json",
    }


def build_sequences(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    context_before: int = DEFAULT_CONTEXT_BEFORE,
    context_after: int = DEFAULT_CONTEXT_AFTER,
    overwrite: bool = False,
    manifest_path: str | Path | None = None,
    events_path: str | Path | None = None,
) -> dict[str, Any]:
    """
    Build AnalysisUnit v1.0 from canonical events.

    v1 alignment contract:
      window_size = 20
      stride      = 5

    Those two values are intentionally not user-configurable in this v1 tool.
    """
    if not analysis_id.strip():
        raise ValueError("analysis_id cannot be empty.")
    if context_before < 0 or context_after < 0:
        raise ValueError("context sizes must be >= 0.")

    paths = _paths(output_root, analysis_id)
    manifest_source = Path(manifest_path) if manifest_path else paths["manifest"]
    events_source = Path(events_path) if events_path else paths["events"]

    existing_outputs = [
        str(path)
        for path in (paths["analysis_units"], paths["report"])
        if path.exists()
    ]
    if existing_outputs and not overwrite:
        raise FileExistsError(
            "Sequence Builder outputs already exist. Use --overwrite to replace "
            "them: " + ", ".join(existing_outputs)
        )

    manifest = load_manifest(manifest_source)
    if manifest.analysis_id != analysis_id:
        raise ValueError(
            f"Manifest analysis_id={manifest.analysis_id!r} does not match "
            f"requested analysis_id={analysis_id!r}."
        )

    event_indices = read_event_indices(events_source)
    validate_manifest_event_count(
        manifest=manifest,
        event_indices=event_indices,
    )

    units = list(
        iter_analysis_units_from_indices(
            analysis_id=analysis_id,
            event_indices=event_indices,
            context_before=context_before,
            context_after=context_after,
        )
    )

    validation = validate_analysis_units(
        analysis_id=analysis_id,
        event_indices=event_indices,
        units=units,
        context_before=context_before,
        context_after=context_after,
    )

    written = write_analysis_units_atomic(paths["analysis_units"], units)
    if written != len(units):
        raise RuntimeError(
            f"Expected to write {len(units)} AnalysisUnit rows, wrote {written}."
        )

    if units:
        first_core = {
            "analysis_unit_id": units[0].analysis_unit_id,
            "start_event_index": units[0].start_event_index,
            "end_event_index": units[0].end_event_index,
        }
        last_core = {
            "analysis_unit_id": units[-1].analysis_unit_id,
            "start_event_index": units[-1].start_event_index,
            "end_event_index": units[-1].end_event_index,
        }
        last_covered_event_index = units[-1].end_event_index
        trailing_events_not_in_core = max(
            0, len(event_indices) - (last_covered_event_index + 1)
        )
    else:
        first_core = None
        last_core = None
        trailing_events_not_in_core = len(event_indices)

    report = {
        "tool": "sequence_builder",
        "tool_version": TOOL_VERSION,
        "status": "success",
        "analysis_unit_schema_version": ANALYSIS_UNIT_SCHEMA_VERSION,
        "analysis_id": analysis_id,
        "inputs": {
            "manifest_path": str(manifest_source),
            "events_path": str(events_source),
        },
        "event_count": len(event_indices),
        "sequence_count": len(units),
        "expected_sequence_count": expected_sequence_count(len(event_indices)),
        "window_size": WINDOW_SIZE_V1,
        "stride": STRIDE_V1,
        "context_before": context_before,
        "context_after": context_after,
        "first_core": first_core,
        "last_core": last_core,
        "trailing_events_not_in_any_core_window": trailing_events_not_in_core,
        "validation": validation,
        "outputs": {
            "analysis_units": str(paths["analysis_units"]),
            "report": str(paths["report"]),
        },
        "notes": [
            "Core sequence order follows CanonicalEvent.event_index only.",
            "event_timestamp is never used to sort or rebuild sequence order.",
            "Only complete 20-event core windows are emitted.",
            "before/after context is supplementary and is not part of the 20-event core.",
        ],
    }

    write_json_atomic(paths["report"], report)
    return report


def validate_generated_output(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
) -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)

    manifest = load_manifest(paths["manifest"])
    if manifest.analysis_id != analysis_id:
        raise ValueError(
            f"Manifest analysis_id={manifest.analysis_id!r} does not match "
            f"{analysis_id!r}."
        )

    event_indices = read_event_indices(paths["events"])
    validate_manifest_event_count(
        manifest=manifest,
        event_indices=event_indices,
    )

    report = None
    context_before = None
    context_after = None
    if paths["report"].is_file():
        report = json.loads(paths["report"].read_text(encoding="utf-8"))
        context_before = int(report.get("context_before", 0))
        context_after = int(report.get("context_after", 0))

    units = list(iter_analysis_units(paths["analysis_units"]))
    result = validate_analysis_units(
        analysis_id=analysis_id,
        event_indices=event_indices,
        units=units,
        context_before=context_before,
        context_after=context_after,
    )

    result["analysis_units_path"] = str(paths["analysis_units"])
    result["report_path"] = (
        str(paths["report"]) if paths["report"].is_file() else None
    )
    return result


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m meterwatch.ingestion.sequences.tool",
        description=(
            "Build frozen AnalysisUnit v1.0 windows from canonical_events.jsonl. "
            "Core contract: window_size=20, stride=5."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser(
        "run",
        help="Build data/processed/<analysis_id>/shared/analysis_units.jsonl.",
    )
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--output-root", default="data/processed")
    run.add_argument(
        "--context-before",
        type=int,
        default=DEFAULT_CONTEXT_BEFORE,
    )
    run.add_argument(
        "--context-after",
        type=int,
        default=DEFAULT_CONTEXT_AFTER,
    )
    run.add_argument("--manifest-path")
    run.add_argument("--events-path")
    run.add_argument("--overwrite", action="store_true")

    validate = sub.add_parser(
        "validate-output",
        help="Validate analysis_units.jsonl against canonical events.",
    )
    validate.add_argument("--analysis-id", required=True)
    validate.add_argument("--output-root", default="data/processed")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "run":
            result = build_sequences(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                context_before=args.context_before,
                context_after=args.context_after,
                overwrite=args.overwrite,
                manifest_path=args.manifest_path,
                events_path=args.events_path,
            )
        elif args.command == "validate-output":
            result = validate_generated_output(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
            )
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2

        _print_json(result)
        return 0

    except Exception as exc:
        _print_json(
            {
                "status": "error",
                "tool": "sequence_builder",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
