from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from meterwatch.knowledge.query_builder import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_MODEL,
    GuidedReanalysisGuidance,
    build_query_request,
    create_llm_client,
    iter_jsonl,
    load_and_validate,
    validate_independent_output,
    validate_request_object,
    write_json_atomic,
    write_jsonl_atomic,
)
from meterwatch.knowledge.query_builder.shared_memory_v3 import resolve_canonical_input_paths
from meterwatch.memory.analysis_state.external_journal import JournalArtifact, journaled_tool

TOOL_VERSION = "2.4.1"


def _paths(output_root: str | Path, analysis_id: str) -> dict[str, Path]:
    base = Path(output_root) / analysis_id
    shared = base / "shared"
    rag = base / "rag"
    manifest, log_units = resolve_canonical_input_paths(
        output_root=output_root,
        analysis_id=analysis_id,
        manifest_fallback=shared / "canonical_manifest.json",
        log_units_fallback=shared / "analysis_units.jsonl",
    )
    return {
        "manifest": manifest,
        "analysis_units": log_units,
        "sequence_views": rag / "sequence_views.jsonl",
        "auxiliary_catalog": rag / "auxiliary" / "catalog.json",
        "requests": rag / "query_requests.jsonl",
        "report": rag / "sequence_query_builder_report.json",
        "reanalysis_dir": rag / "reanalysis",
    }


def validate_input(*, analysis_id: str, output_root: str | Path = "data/processed") -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)
    _, _, _, _, validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        analysis_units_path=paths["analysis_units"],
        sequence_views_path=paths["sequence_views"],
        auxiliary_catalog_path=paths["auxiliary_catalog"],
    )
    return {"status": "valid", "tool": "sequence_query_builder", **validation}


def _independent_artifacts(result: Any) -> list[JournalArtifact]:
    if not isinstance(result, dict):
        return []
    outputs = result.get("outputs")
    if not isinstance(outputs, dict):
        return []
    return [
        JournalArtifact(path=path, kind=kind, status=str(result.get("status") or "success"))
        for key, kind in (
            ("query_requests", "sequence_query_requests"),
            ("report", "sequence_query_builder_report"),
        )
        if (path := outputs.get(key))
    ]


@journaled_tool(
    "Sequence_Query_Builder",
    artifact_resolver=_independent_artifacts,
    input_fields=("analysis_id", "limit", "max_attempts"),
)
def run_independent(
    *, analysis_id: str, client, output_root: str | Path = "data/processed",
    overwrite: bool = False, max_attempts: int = 2,
    allow_deterministic_fallback: bool = True, limit: int | None = None,
) -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)
    if (paths["requests"].exists() or paths["report"].exists()) and not overwrite:
        raise FileExistsError("Sequence Query Builder outputs already exist. Use --overwrite to replace them.")

    manifest, units, views, auxiliary, input_validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        analysis_units_path=paths["analysis_units"],
        sequence_views_path=paths["sequence_views"],
        auxiliary_catalog_path=paths["auxiliary_catalog"],
    )
    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be > 0.")
        views = views[:limit]
        units = units[:limit]

    requests = []
    total_attempts = 0
    fallback_count = 0
    fallback_analysis_unit_ids = []
    retried_analysis_unit_ids = []
    retry_reasons_by_analysis_unit: dict[str, list[dict[str, Any]]] = {}
    for view in views:
        diagnostics: dict[str, Any] = {}
        request = build_query_request(
            manifest=manifest,
            view=view,
            client=client,
            auxiliary_catalog=auxiliary,
            mode="independent",
            iteration=1,
            max_attempts=max_attempts,
            allow_deterministic_fallback=allow_deterministic_fallback,
            generation_diagnostics=diagnostics,
        )
        validate_request_object(request)
        requests.append(request)
        total_attempts += request.query_generation.attempts
        fallback_count += int(request.query_generation.fallback_used)
        if request.query_generation.fallback_used:
            fallback_analysis_unit_ids.append(request.analysis_unit_id)
        if request.query_generation.attempts > 1:
            retried_analysis_unit_ids.append(request.analysis_unit_id)
            retry_reasons_by_analysis_unit[request.analysis_unit_id] = list(diagnostics.get("retry_reasons", []))

    count = write_jsonl_atomic(paths["requests"], requests)
    output_validation = validate_independent_output(
        analysis_id=analysis_id, path=paths["requests"], units=units
    )
    report = {
        "status": "success",
        "tool": "sequence_query_builder",
        "tool_version": TOOL_VERSION,
        "schema_version": "2.0",
        "analysis_id": analysis_id,
        "mode": "independent",
        "llm_backend": client.backend,
        "llm_model": client.model,
        "request_count": count,
        "total_llm_attempts": total_attempts,
        "fallback_count": fallback_count,
        "fallback_analysis_unit_ids": fallback_analysis_unit_ids,
        "llm_generated_count": count - fallback_count,
        "retry_count": max(0, total_attempts - count),
        "retried_sequence_count": len(retried_analysis_unit_ids),
        "retried_analysis_unit_ids": retried_analysis_unit_ids,
        "retry_reasons_by_analysis_unit": retry_reasons_by_analysis_unit,
        "limited_run": limit is not None,
        "input_validation": input_validation,
        "output_validation": output_validation,
        "outputs": {
            "query_requests": str(paths["requests"]),
            "report": str(paths["report"]),
        },
        "next_consumer": "knowledge_agent",
    }
    write_json_atomic(paths["report"], report)
    return report


def _load_guidance(path: str | Path) -> GuidedReanalysisGuidance:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return GuidedReanalysisGuidance.model_validate_json(source.read_text(encoding="utf-8"))


def _build_one_artifacts(result: Any) -> list[JournalArtifact]:
    if not isinstance(result, tuple) or len(result) != 2 or result[1] is None:
        return []
    payload, path = result
    status = payload.get("status", "success") if isinstance(payload, dict) else "success"
    return [JournalArtifact(path=path, kind="sequence_query_request", status=str(status))]


@journaled_tool(
    "Sequence_Query_Builder",
    artifact_resolver=_build_one_artifacts,
    input_fields=("analysis_id", "analysis_unit_id", "mode", "iteration"),
)
def build_one(
    *, analysis_id: str, analysis_unit_id: str, client,
    output_root: str | Path = "data/processed", mode: str = "independent",
    iteration: int = 1, guidance_json: str | Path | None = None,
    write_output: bool = False, overwrite: bool = False,
    max_attempts: int = 2, allow_deterministic_fallback: bool = True,
    register_shared_memory: bool = True,
) -> tuple[dict[str, Any], Path | None]:
    paths = _paths(output_root, analysis_id)
    manifest, _, views, auxiliary, _ = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        analysis_units_path=paths["analysis_units"],
        sequence_views_path=paths["sequence_views"],
        auxiliary_catalog_path=paths["auxiliary_catalog"],
    )
    by_id = {str(view["analysis_unit_id"]): view for view in views}
    if analysis_unit_id not in by_id:
        raise KeyError(f"Unknown analysis_unit_id={analysis_unit_id!r}.")

    guidance = None
    if mode == "guided_reanalysis":
        if guidance_json is None:
            raise ValueError("guided_reanalysis requires --guidance-json.")
        guidance = _load_guidance(guidance_json)
    elif guidance_json is not None:
        raise ValueError("--guidance-json is only valid with guided_reanalysis.")

    request = build_query_request(
        manifest=manifest,
        view=by_id[analysis_unit_id],
        client=client,
        auxiliary_catalog=auxiliary,
        mode=mode,
        iteration=iteration,
        guidance=guidance,
        max_attempts=max_attempts,
        allow_deterministic_fallback=allow_deterministic_fallback,
    )
    validate_request_object(request)

    output_path = None
    if write_output:
        output_path = paths["reanalysis_dir"] / (
            f"query_{analysis_unit_id}_independent.json"
            if mode == "independent"
            else f"query_{analysis_unit_id}_i{iteration}.json"
        )
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {output_path}. Use --overwrite.")
        write_json_atomic(output_path, request.model_dump(mode="json"))
    return request.model_dump(mode="json"), output_path


def validate_output(*, analysis_id: str, output_root: str | Path = "data/processed") -> dict[str, Any]:
    paths = _paths(output_root, analysis_id)
    _, units, _, _, input_validation = load_and_validate(
        analysis_id=analysis_id,
        manifest_path=paths["manifest"],
        analysis_units_path=paths["analysis_units"],
        sequence_views_path=paths["sequence_views"],
        auxiliary_catalog_path=paths["auxiliary_catalog"],
    )
    rows = list(iter_jsonl(paths["requests"]))
    output_validation = validate_independent_output(
        analysis_id=analysis_id,
        path=paths["requests"],
        units=units[:len(rows)],
    )
    return {
        "status": "valid",
        "tool": "sequence_query_builder",
        "analysis_id": analysis_id,
        "input": input_validation,
        "output": output_validation,
    }


def _add_llm_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--llm-backend", choices=["ollama", "groq"], default="ollama")
    parser.add_argument(
        "--llm-model", default=None,
        help=f"Chat model. ollama default: {DEFAULT_OLLAMA_MODEL}; groq default: MW_GROQ_MODEL.",
    )
    parser.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    parser.add_argument("--llm-timeout", type=int, default=300)
    parser.add_argument("--llm-temperature", type=float, default=0.1)
    parser.add_argument("--llm-num-predict", type=int, default=300)
    parser.add_argument("--max-generation-attempts", type=int, default=2)
    parser.set_defaults(allow_deterministic_fallback=True)
    parser.add_argument(
        "--no-deterministic-fallback",
        action="store_false",
        dest="allow_deterministic_fallback",
        help="Disable the deterministic fallback after all LLM generation attempts fail (debugging only).",
    )
    # Backward-compatible no-op: fallback is already enabled by default in v2.1.
    parser.add_argument(
        "--allow-deterministic-fallback",
        action="store_true",
        dest="allow_deterministic_fallback",
        help=argparse.SUPPRESS,
    )


def _make_client(args):
    return create_llm_client(
        llm_backend=args.llm_backend,
        llm_model=args.llm_model,
        ollama_host=args.ollama_host,
        llm_timeout=args.llm_timeout,
        temperature=args.llm_temperature,
        num_predict=args.llm_num_predict,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m meterwatch.knowledge.query_builder.tool")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("validate-input")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--output-root", default="data/processed")

    p = sub.add_parser("run")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--output-root", default="data/processed")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    _add_llm_args(p)

    p = sub.add_parser("build-one")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--analysis-unit-id", required=True)
    p.add_argument("--output-root", default="data/processed")
    p.add_argument("--mode", choices=["independent", "guided_reanalysis"], default="independent")
    p.add_argument("--iteration", type=int, default=1)
    p.add_argument("--guidance-json")
    p.add_argument("--write-output", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument(
        "--no-shared-memory-register",
        action="store_false",
        dest="register_shared_memory",
        help="Backward-compatible no-op; Query Builder never writes to Shared Memory.",
    )
    p.set_defaults(register_shared_memory=True)
    _add_llm_args(p)

    p = sub.add_parser("validate-output")
    p.add_argument("--analysis-id", required=True)
    p.add_argument("--output-root", default="data/processed")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate-input":
            result = validate_input(analysis_id=args.analysis_id, output_root=args.output_root)
        elif args.command == "run":
            client = _make_client(args)
            result = run_independent(
                analysis_id=args.analysis_id,
                client=client,
                output_root=args.output_root,
                overwrite=args.overwrite,
                max_attempts=args.max_generation_attempts,
                allow_deterministic_fallback=args.allow_deterministic_fallback,
                limit=args.limit,
            )
        elif args.command == "build-one":
            client = _make_client(args)
            result, output_path = build_one(
                analysis_id=args.analysis_id,
                analysis_unit_id=args.analysis_unit_id,
                client=client,
                output_root=args.output_root,
                mode=args.mode,
                iteration=args.iteration,
                guidance_json=args.guidance_json,
                write_output=args.write_output,
                overwrite=args.overwrite,
                max_attempts=args.max_generation_attempts,
                allow_deterministic_fallback=args.allow_deterministic_fallback,
                register_shared_memory=args.register_shared_memory,
            )
            if output_path is not None:
                result = {**result, "_output_path": str(output_path)}
        else:
            result = validate_output(analysis_id=args.analysis_id, output_root=args.output_root)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({
            "status": "error", "tool": "sequence_query_builder",
            "error_type": type(exc).__name__, "message": str(exc),
        }, ensure_ascii=False, indent=2))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
