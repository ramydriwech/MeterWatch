from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from meterwatch.knowledge.agent.graph import build_knowledge_agent_graph
from meterwatch.knowledge.agent.models import KnowledgeAgentConfig
from meterwatch.knowledge.agent.runtime import KnowledgeAgentRuntime
from meterwatch.memory.analysis_state.external_journal import journaled_tool

TOOL_NAME = "Knowledge_Agent"


@journaled_tool(
    TOOL_NAME,
    input_fields=(
        "analysis_id", "analysis_unit_id", "analysis_iteration", "analysis_phase",
        "question", "goal", "planner_backend", "engine", "max_iterations",
    ),
)
def run_knowledge_agent(
    *,
    analysis_id: str,
    question: str | None = None,
    goal: str | None = None,
    analysis_unit_id: str | None = None,
    analysis_iteration: int | None = None,
    analysis_phase: str | None = None,
    output_root: str | Path = "data/processed",
    knowledge_base_root: str | Path = "knowledge_base",
    jira_data_dir: str | Path = "data/jira_data",
    jira_semantic_model_path: str | Path = "sentence-transformers/all-MiniLM-L6-v2",
    jira_semantic_cache_root: str | Path = "data/cache/search_jira",
    jira_semantic_fallback_to_text: bool = True,
    planner_backend: str = "rules",
    planner_model: str | None = None,
    ollama_host: str = "http://localhost:11434",
    planner_timeout: float = 120.0,
    planner_fallback_to_rules: bool = True,
    enable_plan_guardrails: bool = True,
    zero_result_rescue_to_rules: bool = True,
    missing_source_rescue_to_rules: bool = True,
    unfiltered_retry_on_zero: bool = True,
    enable_semantic_memory: bool = True,
    accumulate_evidence_across_iterations: bool = True,
    strict_identifier_completion: bool = True,
    strict_subgoal_completion: bool = True,
    similar_incident_min_similarity: float = 0.22,
    similar_incident_min_core_dimensions: int = 2,
    faiss_allowed_metadata_filters: Sequence[str] | None = None,
    jira_allowed_metadata_filters: Sequence[str] | None = None,
    engine: str = "auto",
    max_iterations: int = 3,
    faiss_top_k: int = 8,
    jira_top_k: int = 8,
    expand_top_n: int = 6,
    rerank_top_k: int = 8,
    rerank_mode: str = "lexical",
    cross_encoder_model: str | None = None,
    min_evidence: int = 3,
    min_source_types: int = 1,
    min_best_score: float = 0.15,
    min_query_coverage: float = 0.35,
    min_grade_score: float = 0.48,
    max_per_source: int | None = 4,
    before: int = 1,
    after: int = 1,
    force_sources: Sequence[str] | None = None,
    overwrite_agent_output: bool = False,
    adapters: Any | None = None,
    planner: Any | None = None,
) -> dict[str, Any]:
    normalized_engine = str(engine or "auto").strip().lower()
    if normalized_engine not in {"auto", "langgraph", "loop"}:
        raise ValueError("engine must be auto, langgraph or loop")
    config = KnowledgeAgentConfig(
        output_root=str(output_root),
        knowledge_base_root=str(knowledge_base_root),
        jira_data_dir=str(jira_data_dir),
        jira_semantic_model_path=str(jira_semantic_model_path),
        jira_semantic_cache_root=str(jira_semantic_cache_root),
        jira_semantic_fallback_to_text=jira_semantic_fallback_to_text,
        planner_backend=planner_backend,
        planner_model=planner_model,
        ollama_host=ollama_host,
        planner_timeout=planner_timeout,
        planner_fallback_to_rules=planner_fallback_to_rules,
        enable_plan_guardrails=enable_plan_guardrails,
        zero_result_rescue_to_rules=zero_result_rescue_to_rules,
        missing_source_rescue_to_rules=missing_source_rescue_to_rules,
        unfiltered_retry_on_zero=unfiltered_retry_on_zero,
        enable_semantic_memory=enable_semantic_memory,
        accumulate_evidence_across_iterations=accumulate_evidence_across_iterations,
        strict_identifier_completion=strict_identifier_completion,
        strict_subgoal_completion=strict_subgoal_completion,
        similar_incident_min_similarity=similar_incident_min_similarity,
        similar_incident_min_core_dimensions=similar_incident_min_core_dimensions,
        faiss_allowed_metadata_filters=list(faiss_allowed_metadata_filters) if faiss_allowed_metadata_filters else KnowledgeAgentConfig().faiss_allowed_metadata_filters,
        jira_allowed_metadata_filters=list(jira_allowed_metadata_filters) if jira_allowed_metadata_filters else KnowledgeAgentConfig().jira_allowed_metadata_filters,
        max_iterations=max_iterations,
        faiss_top_k=faiss_top_k,
        jira_top_k=jira_top_k,
        expand_top_n=expand_top_n,
        rerank_top_k=rerank_top_k,
        rerank_mode=rerank_mode,
        cross_encoder_model=cross_encoder_model,
        min_evidence=min_evidence,
        min_source_types=min_source_types,
        min_best_score=min_best_score,
        min_query_coverage=min_query_coverage,
        min_grade_score=min_grade_score,
        max_per_source=max_per_source,
        before=before,
        after=after,
        overwrite_agent_output=overwrite_agent_output,
    )
    runtime = KnowledgeAgentRuntime(config=config, adapters=adapters, planner=planner)
    if normalized_engine == "loop":
        return runtime.run_loop(
            analysis_id=analysis_id,
            question=question,
            goal=goal,
            force_sources=force_sources,
            analysis_unit_id=analysis_unit_id,
            analysis_iteration=analysis_iteration,
            analysis_phase=analysis_phase,
        )
    try:
        graph = build_knowledge_agent_graph(runtime)
    except RuntimeError:
        if normalized_engine == "langgraph":
            raise
        return runtime.run_loop(
            analysis_id=analysis_id,
            question=question,
            goal=goal,
            force_sources=force_sources,
            analysis_unit_id=analysis_unit_id,
            analysis_iteration=analysis_iteration,
            analysis_phase=analysis_phase,
        )
    initial = runtime.initialize_graph_state(
        analysis_id=analysis_id,
        question=question,
        goal=goal,
        force_sources=force_sources,
        analysis_unit_id=analysis_unit_id,
        analysis_iteration=analysis_iteration,
        analysis_phase=analysis_phase,
    )
    try:
        final_state = graph.invoke(initial)
        return dict(final_state["agent_result"])
    except Exception as exc:
        failure_state = runtime.fail(initial, exc)
        if failure_state.get("output_file"):
            setattr(exc, "tool_output_file", failure_state["output_file"])
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plan and execute agentic retrieval over FAISS and Jira.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run the Knowledge Agent.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--analysis-unit-id", help="AnalysisState v3 unit id from logs or non_logs (for example seq_00000 or aux_xxx_0000). Omit for standalone/global mode.")
    run.add_argument("--analysis-iteration", type=int, help="Shared Memory v3 analysis iteration. Defaults to the unit current iteration, then 1.")
    run.add_argument("--analysis-phase", choices=["phase1", "guided_reanalysis"], help="Shared-memory phase for this unit iteration.")
    run.add_argument("--question")
    run.add_argument("--goal")
    run.add_argument("--output-root", default="data/processed")
    run.add_argument("--knowledge-base-root", default="knowledge_base")
    run.add_argument("--jira-data-dir", default="data/jira_data")
    run.add_argument("--jira-semantic-model-path", default="sentence-transformers/all-MiniLM-L6-v2")
    run.add_argument("--jira-semantic-cache-root", default="data/cache/search_jira")
    run.add_argument("--no-jira-semantic-fallback", action="store_true")
    run.add_argument("--planner-backend", choices=["rules", "ollama", "groq"], default="rules")
    run.add_argument(
        "--planner-model",
        help="Planner model. Defaults to qwen3:4b-instruct for local Ollama; required for SC-Ollama.",
    )
    run.add_argument("--ollama-host", default="http://localhost:11434")
    run.add_argument("--planner-timeout", type=float, default=120.0)
    run.add_argument("--no-planner-fallback", action="store_true")
    run.add_argument("--no-plan-guardrails", action="store_true")
    run.add_argument("--no-zero-result-rescue", action="store_true")
    run.add_argument("--no-missing-source-rescue", action="store_true")
    run.add_argument(
        "--no-unfiltered-retry",
        action="store_true",
        help="Disable the same-query retry without metadata filters after a filtered zero-result call.",
    )
    run.add_argument("--no-semantic-memory", action="store_true", help="Disable compact semantic working memory.")
    run.add_argument("--no-evidence-accumulation", action="store_true", help="Use only evidence from the current iteration.")
    run.add_argument("--relaxed-identifier-completion", action="store_true", help="Do not make exact-identifier completion a hard success condition.")
    run.add_argument("--relaxed-subgoal-completion", action="store_true", help="Do not require every mandatory subgoal to be completed.")
    run.add_argument("--similar-incident-min-similarity", type=float, default=0.22)
    run.add_argument("--similar-incident-min-core-dimensions", type=int, default=2)
    run.add_argument(
        "--allow-faiss-filter",
        action="append",
        default=None,
        help="Add a custom Search_FAISS metadata field to the default allowlist. Repeat as needed.",
    )
    run.add_argument(
        "--allow-jira-filter",
        action="append",
        default=None,
        help="Add a custom Search_Jira metadata field to the default allowlist. Repeat as needed.",
    )
    run.add_argument("--engine", choices=["auto", "langgraph", "loop"], default="auto")
    run.add_argument("--max-iterations", type=int, default=3)
    run.add_argument("--faiss-top-k", type=int, default=8)
    run.add_argument("--jira-top-k", type=int, default=8)
    run.add_argument("--expand-top-n", type=int, default=6)
    run.add_argument("--rerank-top-k", type=int, default=8)
    run.add_argument("--rerank-mode", choices=["lexical", "cross_encoder", "hybrid", "auto"], default="lexical")
    run.add_argument("--cross-encoder-model")
    run.add_argument("--min-evidence", type=int, default=3)
    run.add_argument("--min-source-types", type=int, default=1)
    run.add_argument("--min-best-score", type=float, default=0.15)
    run.add_argument("--min-query-coverage", type=float, default=0.35)
    run.add_argument("--min-grade-score", type=float, default=0.48)
    run.add_argument("--max-per-source", type=int, default=4)
    run.add_argument("--before", type=int, default=1)
    run.add_argument("--after", type=int, default=1)
    run.add_argument("--force-source", action="append", default=[])
    run.add_argument("--overwrite-agent-output", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        result = run_knowledge_agent(
            analysis_id=args.analysis_id,
            question=args.question,
            goal=args.goal,
            analysis_unit_id=args.analysis_unit_id,
            analysis_iteration=args.analysis_iteration,
            analysis_phase=args.analysis_phase,
            output_root=args.output_root,
            knowledge_base_root=args.knowledge_base_root,
            jira_data_dir=args.jira_data_dir,
            jira_semantic_model_path=args.jira_semantic_model_path,
            jira_semantic_cache_root=args.jira_semantic_cache_root,
            jira_semantic_fallback_to_text=not args.no_jira_semantic_fallback,
            planner_backend=args.planner_backend,
            planner_model=args.planner_model,
            ollama_host=args.ollama_host,
            planner_timeout=args.planner_timeout,
            planner_fallback_to_rules=not args.no_planner_fallback,
            enable_plan_guardrails=not args.no_plan_guardrails,
            zero_result_rescue_to_rules=not args.no_zero_result_rescue,
            missing_source_rescue_to_rules=not args.no_missing_source_rescue,
            unfiltered_retry_on_zero=not args.no_unfiltered_retry,
            enable_semantic_memory=not args.no_semantic_memory,
            accumulate_evidence_across_iterations=not args.no_evidence_accumulation,
            strict_identifier_completion=not args.relaxed_identifier_completion,
            strict_subgoal_completion=not args.relaxed_subgoal_completion,
            similar_incident_min_similarity=args.similar_incident_min_similarity,
            similar_incident_min_core_dimensions=args.similar_incident_min_core_dimensions,
            faiss_allowed_metadata_filters=args.allow_faiss_filter,
            jira_allowed_metadata_filters=args.allow_jira_filter,
            engine=args.engine,
            max_iterations=args.max_iterations,
            faiss_top_k=args.faiss_top_k,
            jira_top_k=args.jira_top_k,
            expand_top_n=args.expand_top_n,
            rerank_top_k=args.rerank_top_k,
            rerank_mode=args.rerank_mode,
            cross_encoder_model=args.cross_encoder_model,
            min_evidence=args.min_evidence,
            min_source_types=args.min_source_types,
            min_best_score=args.min_best_score,
            min_query_coverage=args.min_query_coverage,
            min_grade_score=args.min_grade_score,
            max_per_source=args.max_per_source,
            before=args.before,
            after=args.after,
            force_sources=args.force_source,
            overwrite_agent_output=args.overwrite_agent_output,
        )
        print(json.dumps(result, ensure_ascii=True, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "tool": TOOL_NAME, "error": str(exc)}, ensure_ascii=True, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
