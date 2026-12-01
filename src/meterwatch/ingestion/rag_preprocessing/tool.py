from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from meterwatch.ingestion.rag_preprocessing import (
    build_sequence_view,
    extract_auxiliary_context,
    load_and_validate,
    validate_auxiliary_catalog,
    validate_sequence_views,
    write_json_atomic,
    write_jsonl_atomic,
)


TOOL_VERSION = "4.0.0"


def _paths(output_root: str | Path, analysis_id: str) -> dict[str, Path]:
    base = Path(output_root) / analysis_id
    shared = base / "shared"
    rag = base / "rag"
    return {
        "base": base,
        "shared": shared,
        "manifest": shared / "canonical_manifest.json",
        "events": shared / "canonical_events.jsonl",
        "analysis_units": shared / "analysis_units.jsonl",
        "rag": rag,
        "sequence_views": rag / "sequence_views.jsonl",
        "auxiliary": rag / "auxiliary",
        "report": rag / "rag_preprocessing_report.json",
    }


def _resolve_raw_json(
    *,
    explicit_raw_json: str | Path | None,
    manifest,
) -> Path | None:
    if explicit_raw_json:
        source = Path(explicit_raw_json)
        if not source.is_file():
            raise FileNotFoundError(source)
        return source

    raw_file = str(manifest.source.raw_file)
    candidates = [
        Path(raw_file),
        Path("data/raw") / Path(raw_file).name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def _remove_tree_best_effort(path: Path) -> None:
    if not path.exists():
        return
    shutil.rmtree(path, ignore_errors=True)


def validate_input(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    raw_json: str | Path | None = None,
) -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)
    manifest, events, units, canonical_validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        events_path=paths["events"],
        analysis_units_path=paths["analysis_units"],
    )

    resolved_raw = _resolve_raw_json(
        explicit_raw_json=raw_json,
        manifest=manifest,
    )

    return {
        "status": "valid",
        "tool": "rag_preprocessing",
        "analysis_id": analysis_id,
        "canonical": canonical_validation,
        "raw_json": str(resolved_raw) if resolved_raw else None,
        "auxiliary_available": resolved_raw is not None,
    }


def run_preprocessing(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
    raw_json: str | Path | None = None,
    skip_auxiliary: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    if not analysis_id.strip():
        raise ValueError("analysis_id cannot be empty.")

    paths = _paths(output_root, analysis_id)
    manifest, events, units, canonical_validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        events_path=paths["events"],
        analysis_units_path=paths["analysis_units"],
    )

    existing = [
        path
        for path in (paths["sequence_views"], paths["report"], paths["auxiliary"])
        if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "RAG preprocessing outputs already exist. Use --overwrite to "
            "replace them: " + ", ".join(str(p) for p in existing)
        )

    paths["rag"].mkdir(parents=True, exist_ok=True)

    if overwrite:
        paths["sequence_views"].unlink(missing_ok=True)
        paths["report"].unlink(missing_ok=True)
        if paths["auxiliary"].exists():
            _remove_tree_best_effort(paths["auxiliary"])

    sequence_views = (
        build_sequence_view(
            analysis_id=analysis_id,
            unit=unit,
            events_by_index=events,
        )
        for unit in units
    )
    sequence_view_count = write_jsonl_atomic(
        paths["sequence_views"],
        sequence_views,
    )

    views_validation = validate_sequence_views(
        analysis_id=analysis_id,
        sequence_views_path=paths["sequence_views"],
        units=units,
    )

    auxiliary_result: dict[str, Any]
    resolved_raw = None

    if skip_auxiliary:
        auxiliary_result = {
            "status": "skipped",
            "reason": "--skip-auxiliary",
        }
    else:
        resolved_raw = _resolve_raw_json(
            explicit_raw_json=raw_json,
            manifest=manifest,
        )
        if resolved_raw is None:
            auxiliary_result = {
                "status": "skipped",
                "reason": (
                    "Raw JSON not found automatically. Pass --raw-json to "
                    "extract non-event auxiliary context."
                ),
            }
        else:
            auxiliary_result = extract_auxiliary_context(
                analysis_id=analysis_id,
                raw_json=resolved_raw,
                manifest=manifest,
                output_dir=paths["auxiliary"],
            )
            auxiliary_result["validation"] = validate_auxiliary_catalog(
                auxiliary_result["catalog_path"],
                analysis_id,
            )

    report = {
        "status": "success",
        "tool": "rag_preprocessing",
        "tool_version": TOOL_VERSION,
        "analysis_id": analysis_id,
        "canonical_input": canonical_validation,
        "sequence_views": {
            "schema_version": "1.0",
            "path": str(paths["sequence_views"]),
            "count": sequence_view_count,
            "validation": views_validation,
        },
        "auxiliary_context": auxiliary_result,
        "invariants": [
            "CanonicalEvent is the only event source of truth.",
            "AnalysisUnit defines the core and context event boundaries.",
            "RAG preprocessing never rebuilds sliding windows.",
            "RAG preprocessing never sorts events by event_timestamp.",
            "Event logs are excluded from auxiliary extraction.",
            "No DL result or Fusion result is read by this Phase-1 preprocessing.",
        ],
        "next_consumer": "sequence_query_builder",
    }
    write_json_atomic(paths["report"], report)
    return report


def validate_output(
    *,
    analysis_id: str,
    output_root: str | Path = "data/processed",
) -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)
    manifest, events, units, canonical_validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        events_path=paths["events"],
        analysis_units_path=paths["analysis_units"],
    )

    views = validate_sequence_views(
        analysis_id=analysis_id,
        sequence_views_path=paths["sequence_views"],
        units=units,
    )

    auxiliary = None
    catalog_path = paths["auxiliary"] / "catalog.json"
    if catalog_path.is_file():
        auxiliary = validate_auxiliary_catalog(catalog_path, analysis_id)

    return {
        "status": "valid",
        "tool": "rag_preprocessing",
        "analysis_id": analysis_id,
        "canonical": canonical_validation,
        "sequence_views": views,
        "auxiliary": auxiliary,
    }


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m meterwatch.ingestion.rag_preprocessing.tool",
        description=(
            "Build RAG sequence views from CanonicalEvent + AnalysisUnit and "
            "optionally extract non-event auxiliary raw-JSON context."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser(
        "validate-input",
        help="Validate canonical inputs and optional raw JSON availability.",
    )
    validate.add_argument("--analysis-id", required=True)
    validate.add_argument("--output-root", default="data/processed")
    validate.add_argument("--raw-json")

    run = sub.add_parser(
        "run",
        help="Generate sequence_views.jsonl and optional auxiliary context.",
    )
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--output-root", default="data/processed")
    run.add_argument("--raw-json")
    run.add_argument("--skip-auxiliary", action="store_true")
    run.add_argument("--overwrite", action="store_true")

    validate_out = sub.add_parser(
        "validate-output",
        help="Validate generated RAG preprocessing artifacts.",
    )
    validate_out.add_argument("--analysis-id", required=True)
    validate_out.add_argument("--output-root", default="data/processed")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "validate-input":
            result = validate_input(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                raw_json=args.raw_json,
            )
        elif args.command == "run":
            result = run_preprocessing(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                raw_json=args.raw_json,
                skip_auxiliary=args.skip_auxiliary,
                overwrite=args.overwrite,
            )
        elif args.command == "validate-output":
            result = validate_output(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
            )
        else:
            parser.error(f"Unsupported command: {args.command}")
            return 2

        _print_json(result)
        return 0

    except Exception as exc:
        _print_json({
            "status": "error",
            "tool": "rag_preprocessing",
            "error_type": type(exc).__name__,
            "message": str(exc),
        })
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
