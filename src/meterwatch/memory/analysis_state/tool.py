from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from meterwatch.memory.analysis_state.integration import (
    add_event,
    complete_tool_run,
    migrate_v2_state_file,
    record_error,
    register_log_units,
    register_non_log_units,
    register_tool_output,
    set_unit_final_result,
    set_unit_status,
    stable_id,
    start_tool_run,
)
from meterwatch.memory.analysis_state.langgraph_types import AnalysisStateDict
from meterwatch.memory.analysis_state.models import (
    AnalysisRequest,
    AnalysisState,
    EventRecord,
    TimeRange,
)
from meterwatch.memory.analysis_state.store import (
    JOURNAL_FILENAMES,
    RevisionConflictError,
    create_state,
    journal_path_for_state,
    load_state,
    load_state_for_analysis,
    patch_state,
    read_jsonl,
    safe_analysis_id,
    state_path,
)

TOOL_NAME = "Analysis_State_Shared_Memory"
TOOL_VERSION = "3.0.0"
DEFAULT_OUTPUT_ROOT = Path("data/processed")


def create_analysis_state(
    *, analysis_id: str, output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    product: str | None = None, meter_ids: list[str] | None = None,
    meter_id: str | None = None, meter_type: str | None = None,
    start_date: str | None = None, end_date: str | None = None,
    timezone_name: str | None = None, raw_input_files: list[str] | None = None,
    user_goal: str | None = None, options: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> tuple[AnalysisState, Path]:
    safe_id = safe_analysis_id(analysis_id)
    destination = state_path(output_root, safe_id)
    all_meter_ids = list(meter_ids or [])
    if meter_id and meter_id not in all_meter_ids:
        all_meter_ids.insert(0, meter_id)
    request = AnalysisRequest(
        product=product,
        meter_id=meter_id,
        meter_ids=all_meter_ids,
        meter_type=meter_type,
        time_range=TimeRange(start=start_date, end=end_date, timezone=timezone_name),
        raw_input_files=raw_input_files or [],
        goal=user_goal,
        user_goal=user_goal,
        options=dict(options or {}),
    )
    state = AnalysisState(analysis_id=safe_id, request=request)
    created = create_state(state, destination, overwrite=overwrite)
    init_event = EventRecord(
        event_id=stable_id(safe_id, "initialized", created.created_at, prefix="event"),
        event_type="analysis_initialized",
        source=TOOL_NAME,
        payload={"product": request.product, "meter_ids": request.meter_ids},
    )
    # Initialization event is audit-only; it does not mutate analysis_state.json.
    from meterwatch.memory.analysis_state.store import append_journal_records
    append_journal_records(destination, "events", [init_event.model_dump(mode="json")])
    return load_state(destination), destination


def get_analysis_state(*, analysis_id: str, output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> AnalysisState:
    return load_state_for_analysis(output_root, analysis_id)


def get_langgraph_state(*, analysis_id: str, output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> AnalysisStateDict:
    return get_analysis_state(analysis_id=analysis_id, output_root=output_root).to_langgraph_state()


def update_analysis_state(
    *, analysis_id: str, patch: Mapping[str, Any], output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    expected_revision: int | None = None,
) -> AnalysisState:
    return patch_state(state_path(output_root, analysis_id), patch, expected_revision=expected_revision)


def add_state_event(
    *, analysis_id: str, event_type: str, source: str, payload: Mapping[str, Any] | None = None,
    analysis_unit_id: str | None = None, unit_type: str | None = None,
    iteration: int | None = None, output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    expected_revision: int | None = None,
) -> AnalysisState:
    return add_event(
        state_path=state_path(output_root, analysis_id),
        event_type=event_type,
        source=source,
        payload=payload,
        analysis_unit_id=analysis_unit_id,
        unit_type=unit_type,
        iteration=iteration,
        expected_revision=expected_revision,
    )


def _json_object(value: str, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label} JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _read_json_object_file(path: str | Path, label: str) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"{label} file not found: {source}")
    return _json_object(source.read_text(encoding="utf-8-sig"), label)


def _section(payload: Any, dotted_path: str | None) -> Any:
    current = payload
    if not dotted_path:
        return current
    for part in dotted_path.split("."):
        if not isinstance(current, Mapping) or part not in current:
            raise KeyError(f"Unknown state section: {dotted_path}")
        current = current[part]
    return current


def _print(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


def _state_location(args: argparse.Namespace) -> Path:
    if getattr(args, "state_file", None):
        return Path(args.state_file).expanduser().resolve()
    return state_path(args.output_root, args.analysis_id)


def _add_unit_type_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--unit-type", choices=("log", "non_log"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analysis_State_Shared_Memory v3.0: lightweight operational state + external JSONL journals."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="Create a new AnalysisState v3 and its four JSONL journals.")
    init.add_argument("--analysis-id", required=True)
    init.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    init.add_argument("--product")
    init.add_argument("--meter-id", action="append", default=[])
    init.add_argument("--meter-type")
    init.add_argument("--start-date")
    init.add_argument("--end-date")
    init.add_argument("--timezone")
    init.add_argument("--input-file", action="append", default=[])
    init.add_argument("--goal")
    init.add_argument("--options-json")
    init.add_argument("--overwrite", action="store_true")

    for name, help_text in (("validate", "Validate an existing v3 state."), ("show", "Display a state or section.")):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("--analysis-id")
        cmd.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
        cmd.add_argument("--state-file")
        if name == "show":
            cmd.add_argument("--section")

    migrate = sub.add_parser("migrate-v2", help="Explicitly migrate an existing v2 analysis_state.json to v3 with backup and journal externalization.")
    migrate.add_argument("--analysis-id")
    migrate.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    migrate.add_argument("--state-file")
    migrate.add_argument("--no-backup", action="store_true")

    patch = sub.add_parser("patch", help="Deep-merge a validated JSON patch into v3 state.")
    patch.add_argument("--analysis-id", required=True)
    patch.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    patch_source = patch.add_mutually_exclusive_group(required=True)
    patch_source.add_argument("--patch-json")
    patch_source.add_argument("--patch-file")
    patch.add_argument("--expected-revision", type=int)

    log_units = sub.add_parser("register-log-units", help="Register canonical event-sequence units under logs.")
    log_units.add_argument("--analysis-id", required=True)
    log_units.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    log_units.add_argument("--log-units-jsonl", required=True)
    log_units.add_argument("--manifest-path")
    log_units.add_argument("--events-path")
    log_units.add_argument("--occurrences-path")
    log_units.add_argument("--event-count", type=int)
    log_units.add_argument("--replace", action="store_true")
    log_units.add_argument("--expected-revision", type=int)

    # CLI compatibility alias: same behavior, but routes into logs in v3.
    legacy_units = sub.add_parser("register-analysis-units", help="Compatibility alias of register-log-units; writes into logs.")
    legacy_units.add_argument("--analysis-id", required=True)
    legacy_units.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    legacy_units.add_argument("--analysis-units-jsonl", required=True)
    legacy_units.add_argument("--manifest-path")
    legacy_units.add_argument("--events-path")
    legacy_units.add_argument("--occurrences-path")
    legacy_units.add_argument("--event-count", type=int)
    legacy_units.add_argument("--replace", action="store_true")
    legacy_units.add_argument("--expected-revision", type=int)

    nonlog_units = sub.add_parser("register-non-log-units", help="Register Auxiliary_Detector_Adapter JSONL units under non_logs.")
    nonlog_units.add_argument("--analysis-id", required=True)
    nonlog_units.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    nonlog_units.add_argument("--non-log-units-jsonl", required=True)
    nonlog_units.add_argument("--replace", action="store_true")
    nonlog_units.add_argument("--expected-revision", type=int)

    list_units = sub.add_parser("list-units", help="List registered log/non-log units.")
    list_units.add_argument("--analysis-id", required=True)
    list_units.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    _add_unit_type_arg(list_units)
    list_units.add_argument("--status")

    show_unit = sub.add_parser("show-unit", help="Show one log or non-log unit state.")
    show_unit.add_argument("--analysis-id", required=True)
    show_unit.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    show_unit.add_argument("--analysis-unit-id", required=True)
    _add_unit_type_arg(show_unit)

    unit_status = sub.add_parser("set-unit-status", help="Set one unit workflow status.")
    unit_status.add_argument("--analysis-id", required=True)
    unit_status.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    unit_status.add_argument("--analysis-unit-id", required=True)
    _add_unit_type_arg(unit_status)
    unit_status.add_argument("--status", required=True)
    unit_status.add_argument("--expected-revision", type=int)

    unit_final = sub.add_parser("set-unit-final-result", help="Persist the final result reference for one unit.")
    unit_final.add_argument("--analysis-id", required=True)
    unit_final.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    unit_final.add_argument("--analysis-unit-id", required=True)
    _add_unit_type_arg(unit_final)
    unit_final.add_argument("--status", required=True)
    unit_final.add_argument("--result-ref")
    unit_final.add_argument("--summary-json")
    unit_final.add_argument("--expected-revision", type=int)

    register = sub.add_parser("register-tool-output", help="Register a tool output and route only compact operational state.")
    register.add_argument("--analysis-id", required=True)
    register.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    register.add_argument("--tool-name", required=True)
    register.add_argument("--output-json", required=True)
    register.add_argument("--analysis-unit-id")
    _add_unit_type_arg(register)
    register.add_argument("--iteration", type=int)
    register.add_argument("--phase", choices=("phase1", "guided_reanalysis"))
    register.add_argument("--metadata-json")
    register.add_argument("--expected-revision", type=int)

    event = sub.add_parser("add-event", help="Append an audit event to events.jsonl without bloating analysis_state.json.")
    event.add_argument("--analysis-id", required=True)
    event.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    event.add_argument("--event-type", required=True)
    event.add_argument("--source", required=True)
    event.add_argument("--analysis-unit-id")
    _add_unit_type_arg(event)
    event.add_argument("--iteration", type=int)
    event.add_argument("--payload-json")
    event.add_argument("--expected-revision", type=int)

    start = sub.add_parser("start-tool-run", help="Append tool-run start record to tool_runs.jsonl.")
    start.add_argument("--analysis-id", required=True)
    start.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    start.add_argument("--tool-name", required=True)
    start.add_argument("--analysis-unit-id")
    _add_unit_type_arg(start)
    start.add_argument("--iteration", type=int)
    start.add_argument("--inputs-json")
    start.add_argument("--metadata-json")
    start.add_argument("--expected-revision", type=int)

    complete = sub.add_parser("complete-tool-run", help="Append tool-run completion record to tool_runs.jsonl.")
    complete.add_argument("--analysis-id", required=True)
    complete.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    complete.add_argument("--run-id", required=True)
    complete.add_argument("--status", required=True, choices=("success", "failed", "skipped"))
    complete.add_argument("--artifact-id", action="append", default=[])
    complete.add_argument("--error")
    complete.add_argument("--expected-revision", type=int)

    err = sub.add_parser("record-error", help="Append full error to errors.jsonl and update compact error summary in state.")
    err.add_argument("--analysis-id", required=True)
    err.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    err.add_argument("--source", required=True)
    err.add_argument("--message", required=True)
    err.add_argument("--fatal", action="store_true")
    err.add_argument("--analysis-unit-id")
    _add_unit_type_arg(err)
    err.add_argument("--iteration", type=int)
    err.add_argument("--details-json")
    err.add_argument("--expected-revision", type=int)

    journal = sub.add_parser("show-journal", help="Display one external shared-memory JSONL journal.")
    journal.add_argument("--analysis-id", required=True)
    journal.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    journal.add_argument("--journal", required=True, choices=tuple(JOURNAL_FILENAMES))
    journal.add_argument("--tail", type=int, default=20)
    return parser


def _resolve_unit(state: AnalysisState, unit_id: str, unit_type: str | None):
    if unit_type == "log" or (unit_type is None and unit_id in state.logs):
        if unit_id not in state.logs:
            raise KeyError(f"Unknown log unit: {unit_id}")
        return "log", state.logs[unit_id]
    if unit_type == "non_log" or (unit_type is None and unit_id in state.non_logs):
        if unit_id not in state.non_logs:
            raise KeyError(f"Unknown non-log unit: {unit_id}")
        return "non_log", state.non_logs[unit_id]
    raise KeyError(f"Unknown analysis_unit_id: {unit_id}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            options = _json_object(args.options_json, "options") if args.options_json else {}
            meter_id = args.meter_id[0] if len(args.meter_id) == 1 else None
            state, destination = create_analysis_state(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                product=args.product,
                meter_ids=args.meter_id,
                meter_id=meter_id,
                meter_type=args.meter_type,
                start_date=args.start_date,
                end_date=args.end_date,
                timezone_name=args.timezone,
                raw_input_files=args.input_file,
                user_goal=args.goal,
                options=options,
                overwrite=args.overwrite,
            )
            _print({
                "status": "success",
                "tool_version": TOOL_VERSION,
                "state_path": str(destination),
                "journals": {name: str(journal_path_for_state(destination, name)) for name in JOURNAL_FILENAMES},
                "state": state.model_dump(mode="json"),
            })

        elif args.command in {"validate", "show"}:
            if not args.state_file and not args.analysis_id:
                parser.error(f"{args.command} requires --analysis-id or --state-file")
            state = load_state(_state_location(args))
            payload = state.model_dump(mode="json")
            if args.command == "validate":
                _print({
                    "status": "success",
                    "valid": True,
                    "schema_version": state.schema_version,
                    "analysis_id": state.analysis_id,
                    "revision": state.revision,
                    "log_sequence_count": len(state.logs),
                    "non_log_unit_count": len(state.non_logs),
                })
            else:
                _print(_section(payload, args.section))

        elif args.command == "migrate-v2":
            if not args.state_file and not args.analysis_id:
                parser.error("migrate-v2 requires --analysis-id or --state-file")
            migrated, backup = migrate_v2_state_file(state_path=_state_location(args), backup=not args.no_backup)
            _print({
                "status": "success",
                "schema_version": migrated.schema_version,
                "analysis_id": migrated.analysis_id,
                "revision": migrated.revision,
                "log_sequence_count": len(migrated.logs),
                "non_log_unit_count": len(migrated.non_logs),
                "backup_path": str(backup) if backup else None,
            })

        elif args.command == "patch":
            patch = _json_object(args.patch_json, "patch") if args.patch_json else _read_json_object_file(args.patch_file, "patch")
            state = update_analysis_state(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                patch=patch,
                expected_revision=args.expected_revision,
            )
            _print({"status": "success", "revision": state.revision, "state": state.model_dump(mode="json")})

        elif args.command in {"register-log-units", "register-analysis-units"}:
            source = args.log_units_jsonl if args.command == "register-log-units" else args.analysis_units_jsonl
            state = register_log_units(
                state_path=state_path(args.output_root, args.analysis_id),
                log_units_jsonl=source,
                replace=args.replace,
                manifest_path=args.manifest_path,
                events_path=args.events_path,
                occurrences_path=args.occurrences_path,
                event_count=args.event_count,
                expected_revision=args.expected_revision,
            )
            _print({
                "status": "success",
                "revision": state.revision,
                "log_sequence_count": len(state.logs),
                "canonical_data": state.canonical_data.model_dump(mode="json"),
            })

        elif args.command == "register-non-log-units":
            state = register_non_log_units(
                state_path=state_path(args.output_root, args.analysis_id),
                non_log_units_jsonl=args.non_log_units_jsonl,
                replace=args.replace,
                expected_revision=args.expected_revision,
            )
            _print({
                "status": "success",
                "revision": state.revision,
                "non_log_unit_count": len(state.non_logs),
                "canonical_data": state.canonical_data.model_dump(mode="json"),
            })

        elif args.command == "list-units":
            state = get_analysis_state(analysis_id=args.analysis_id, output_root=args.output_root)
            rows: list[dict[str, Any]] = []
            if args.unit_type in {None, "log"}:
                for key, unit in sorted(state.logs.items(), key=lambda kv: kv[1].sequence.sequence_index):
                    if args.status and unit.status != args.status:
                        continue
                    rows.append({
                        "unit_type": "log",
                        "analysis_unit_id": key,
                        "sequence_index": unit.sequence.sequence_index,
                        "start_event_index": unit.sequence.start_event_index,
                        "end_event_index": unit.sequence.end_event_index,
                        "status": unit.status,
                        "current_iteration": unit.current_iteration,
                    })
            if args.unit_type in {None, "non_log"}:
                for key, unit in sorted(state.non_logs.items(), key=lambda kv: ((kv[1].source.block_name or ""), kv[1].source.chunk_index or 0, kv[0])):
                    if args.status and unit.status != args.status:
                        continue
                    rows.append({
                        "unit_type": "non_log",
                        "analysis_unit_id": key,
                        "block_name": unit.source.block_name,
                        "chunk_index": unit.source.chunk_index,
                        "start_row": unit.source.start_row,
                        "end_row_exclusive": unit.source.end_row_exclusive,
                        "status": unit.status,
                        "current_iteration": unit.current_iteration,
                    })
            _print({"analysis_id": state.analysis_id, "count": len(rows), "units": rows})

        elif args.command == "show-unit":
            state = get_analysis_state(analysis_id=args.analysis_id, output_root=args.output_root)
            effective, unit = _resolve_unit(state, args.analysis_unit_id, args.unit_type)
            _print({"unit_type": effective, "unit": unit.model_dump(mode="json")})

        elif args.command == "set-unit-status":
            state = set_unit_status(
                state_path=state_path(args.output_root, args.analysis_id),
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                status=args.status,
                expected_revision=args.expected_revision,
            )
            effective, unit = _resolve_unit(state, args.analysis_unit_id, args.unit_type)
            _print({"status": "success", "revision": state.revision, "unit_type": effective, "unit_status": unit.status})

        elif args.command == "set-unit-final-result":
            summary = _json_object(args.summary_json, "summary") if args.summary_json else {}
            state = set_unit_final_result(
                state_path=state_path(args.output_root, args.analysis_id),
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                status=args.status,
                result_ref=args.result_ref,
                summary=summary,
                expected_revision=args.expected_revision,
            )
            effective, unit = _resolve_unit(state, args.analysis_unit_id, args.unit_type)
            _print({
                "status": "success",
                "revision": state.revision,
                "unit_type": effective,
                "final_result": unit.final_result.model_dump(mode="json") if unit.final_result else None,
            })

        elif args.command == "register-tool-output":
            metadata = _json_object(args.metadata_json, "metadata") if args.metadata_json else {}
            state = register_tool_output(
                state_path=state_path(args.output_root, args.analysis_id),
                tool_name=args.tool_name,
                output_json=args.output_json,
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                iteration=args.iteration,
                phase=args.phase,
                expected_revision=args.expected_revision,
                metadata=metadata,
            )
            _print({
                "status": "success",
                "revision": state.revision,
                "analysis_unit_id": args.analysis_unit_id,
                "unit_type": args.unit_type,
                "iteration": args.iteration,
                "artifacts_index": str(journal_path_for_state(state_path(args.output_root, args.analysis_id), "artifacts")),
            })

        elif args.command == "add-event":
            payload = _json_object(args.payload_json, "payload") if args.payload_json else {}
            state = add_state_event(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
                event_type=args.event_type,
                source=args.source,
                payload=payload,
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                iteration=args.iteration,
                expected_revision=args.expected_revision,
            )
            _print({"status": "success", "revision": state.revision, "events_path": str(journal_path_for_state(state_path(args.output_root, args.analysis_id), "events"))})

        elif args.command == "start-tool-run":
            inputs = _json_object(args.inputs_json, "inputs") if args.inputs_json else {}
            metadata = _json_object(args.metadata_json, "metadata") if args.metadata_json else {}
            state, run_id = start_tool_run(
                state_path=state_path(args.output_root, args.analysis_id),
                tool_name=args.tool_name,
                inputs=inputs,
                metadata=metadata,
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                iteration=args.iteration,
                expected_revision=args.expected_revision,
            )
            _print({"status": "success", "run_id": run_id, "revision": state.revision})

        elif args.command == "complete-tool-run":
            state = complete_tool_run(
                state_path=state_path(args.output_root, args.analysis_id),
                run_id=args.run_id,
                status=args.status,
                output_artifact_ids=args.artifact_id,
                error=args.error,
                expected_revision=args.expected_revision,
            )
            _print({"status": "success", "revision": state.revision})

        elif args.command == "record-error":
            details = _json_object(args.details_json, "details") if args.details_json else {}
            state = record_error(
                state_path=state_path(args.output_root, args.analysis_id),
                source=args.source,
                message=args.message,
                recoverable=not args.fatal,
                details=details,
                analysis_unit_id=args.analysis_unit_id,
                unit_type=args.unit_type,
                iteration=args.iteration,
                expected_revision=args.expected_revision,
            )
            _print({"status": "success", "revision": state.revision, "errors": state.errors.model_dump(mode="json")})

        elif args.command == "show-journal":
            state_file = state_path(args.output_root, args.analysis_id)
            rows = read_jsonl(journal_path_for_state(state_file, args.journal))
            tail = max(0, args.tail)
            selected = rows[-tail:] if tail else rows
            _print({"journal": args.journal, "count": len(rows), "rows": selected})

        return 0
    except (FileNotFoundError, FileExistsError, ValueError, KeyError, RevisionConflictError) as exc:
        _print({"status": "error", "error_type": type(exc).__name__, "message": str(exc)})
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
