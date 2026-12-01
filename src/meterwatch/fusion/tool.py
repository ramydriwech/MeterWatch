from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from meterwatch.fusion.memory import FusionLocalStore
from meterwatch.fusion.models import (
    FusionAgentOutput,
    FusionConfig,
    FusionRunResult,
)
from meterwatch.fusion.runtime import (
    ConfiguredFusionLLMClient,
    FusionLLMClient,
    decide_with_llm,
    resolve_fusion_inputs,
)


TOOL_NAME = "Fusion_Agent"
TOOL_VERSION = "1.1.0"
DEFAULT_MODEL = "qwen3:8b"
BASELINE_MODEL = "qwen3:4b-instruct"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
from meterwatch.paths import PACKAGE_ROOT
SYSTEM_PROMPT = (
    PACKAGE_ROOT / "prompts" / "fusion_agent" / "system_prompt.md"
).read_text(encoding="utf-8").strip()


def run_fusion(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    analysis_iteration: int,
    output_root: str | Path = "data/processed",
    fusion_memory_root: str | Path | None = None,
    backend: str = "ollama",
    model: str = DEFAULT_MODEL,
    fallback_models: list[str] | None = None,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = 450.0,
    num_predict: int = 1000,
    temperature: float = 0.0,
    config: FusionConfig | None = None,
    llm_client: FusionLLMClient | None = None,
    dl_output: str | Path | None = None,
    query_builder_output: str | Path | None = None,
    knowledge_output: str | Path | None = None,
    detector_output: str | Path | None = None,
    judge_output: str | Path | None = None,
    overwrite: bool = False,
) -> FusionRunResult:
    """Fuse one log unit and return an orchestration-facing structured result.

    This function reads global Shared Memory and referenced tool artifacts, but
    writes only to its per-sequence Fusion memory. The caller must explicitly
    pass ``output_ref`` to SharedMemoryAdapter afterward.
    """
    if backend not in {"ollama", "groq"}:
        raise ValueError("backend must be 'ollama' or 'groq'")
    if analysis_iteration < 1 or analysis_iteration > 4:
        raise ValueError("analysis_iteration must be between 1 and 4")
    effective_config = config or FusionConfig()
    effective_memory_root = (
        Path(fusion_memory_root)
        if fusion_memory_root is not None
        else Path(output_root) / "fusion_memory"
    )
    store = FusionLocalStore(
        fusion_memory_root=effective_memory_root,
        analysis_id=analysis_id,
        analysis_unit_id=analysis_unit_id,
    )
    effective_fallback_models = (
        [BASELINE_MODEL] if fallback_models is None else list(fallback_models)
    )
    client = llm_client or ConfiguredFusionLLMClient(
        backend=backend,
        model=model,
        host=ollama_host,
        fallback_models=effective_fallback_models,
        timeout=timeout,
        num_predict=num_predict,
        temperature=temperature,
    )

    with store.run_guard():
        memory, phase2_iteration, run_id, started_at = store.prepare_call(
            analysis_iteration=analysis_iteration,
            backend=backend,
            model=model,
        )
        try:
            resolved = resolve_fusion_inputs(
                analysis_id=analysis_id,
                analysis_unit_id=analysis_unit_id,
                analysis_iteration=analysis_iteration,
                output_root=output_root,
                config=effective_config,
                explicit_refs={
                    "dl": dl_output,
                    "query_builder": query_builder_output,
                    "knowledge_agent": knowledge_output,
                    "detector": detector_output,
                    "llm_as_judge": judge_output,
                },
            )
            decision, runtime, recoverable_errors = decide_with_llm(
                system_prompt=SYSTEM_PROMPT,
                client=client,
                backend=backend,
                model=model,
                compact_inputs=resolved.compact,
                allowed_evidence_refs=resolved.allowed_evidence_refs,
                memory=memory,
                phase2_iteration=phase2_iteration,
                config=effective_config,
            )
            final_label = decision.final_result.label if decision.final_result else None
            output = FusionAgentOutput(
                tool_version=TOOL_VERSION,
                analysis_id=analysis_id,
                analysis_unit_id=analysis_unit_id,
                iteration=analysis_iteration,
                phase="phase1_fusion" if phase2_iteration == 0 else "phase2_fusion",
                phase2_iteration=phase2_iteration,
                assessment=decision.assessment,
                phase2=decision.phase2,
                final_result=decision.final_result,
                reason_summary=decision.reason_summary,
                evidence_refs=decision.evidence_refs,
                fusion_status="phase2_required" if decision.phase2.required else "final",
                requested_action=decision.phase2.required_action,
                summary={
                    "phase2_required": decision.phase2.required,
                    "required_action": decision.phase2.required_action,
                    "fusion_confidence": decision.assessment.fusion_confidence,
                    "final_label": final_label,
                    "final_anomaly_candidate_count": (
                        len(decision.final_result.anomaly_candidates)
                        if decision.final_result
                        else 0
                    ),
                    "trigger_count": len(decision.phase2.trigger_reasons),
                },
                refs=resolved.refs,
                effective_inputs=resolved.effective_inputs,
                runtime=runtime,
            )
            output_ref = store.write_output(output, overwrite=overwrite)
            store.finish_success(
                output=output,
                output_ref=output_ref,
                refs=resolved.refs,
                run_id=run_id,
                started_at=started_at,
                recoverable_errors=recoverable_errors,
            )
            return FusionRunResult(
                output_ref=str(output_ref.resolve()),
                phase2_required=decision.phase2.required,
                required_action=decision.phase2.required_action,
                recommendation=decision.phase2.recommendation,
                final_result=decision.final_result,
                phase2_iteration=phase2_iteration,
                runtime=runtime,
            )
        except BaseException as exc:
            try:
                store.finish_failure(
                    analysis_iteration=analysis_iteration,
                    phase2_iteration=phase2_iteration,
                    run_id=run_id,
                    started_at=started_at,
                    error=exc,
                )
            except Exception:
                pass
            raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evidence-based DL/RAG Fusion Agent for one seq_* log unit."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--analysis-unit-id", required=True)
    run.add_argument("--analysis-iteration", type=int, default=1)
    run.add_argument("--output-root", default="data/processed")
    run.add_argument("--fusion-memory-root")
    run.add_argument("--backend", choices=("ollama", "groq"), default="ollama")
    run.add_argument("--model", default=DEFAULT_MODEL)
    run.add_argument("--fallback-model", action="append", default=None)
    run.add_argument("--ollama-host", default=DEFAULT_OLLAMA_HOST)
    run.add_argument("--timeout", type=float, default=450.0)
    run.add_argument("--num-predict", type=int, default=1000)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--max-llm-attempts", type=int, default=3)
    run.add_argument("--minimum-final-confidence", type=float, default=0.65)
    run.add_argument("--low-branch-confidence-threshold", type=float, default=0.60)
    run.add_argument("--dl-output")
    run.add_argument("--query-builder-output")
    run.add_argument("--knowledge-output")
    run.add_argument("--detector-output")
    run.add_argument("--judge-output")
    run.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command != "run":
        raise AssertionError(f"Unhandled command: {args.command}")
    try:
        result = run_fusion(
            analysis_id=args.analysis_id,
            analysis_unit_id=args.analysis_unit_id,
            analysis_iteration=args.analysis_iteration,
            output_root=args.output_root,
            fusion_memory_root=args.fusion_memory_root,
            backend=args.backend,
            model=args.model,
            fallback_models=args.fallback_model,
            ollama_host=args.ollama_host,
            timeout=args.timeout,
            num_predict=args.num_predict,
            temperature=args.temperature,
            config=FusionConfig(
                max_llm_attempts=args.max_llm_attempts,
                minimum_final_confidence=args.minimum_final_confidence,
                low_branch_confidence_threshold=args.low_branch_confidence_threshold,
            ),
            dl_output=args.dl_output,
            query_builder_output=args.query_builder_output,
            knowledge_output=args.knowledge_output,
            detector_output=args.detector_output,
            judge_output=args.judge_output,
            overwrite=args.overwrite,
        )
        print(json.dumps(result.model_dump(mode="json"), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "status": "error",
                    "tool": TOOL_NAME,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
