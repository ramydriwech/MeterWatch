from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class FlexibleModel(BaseModel):
    model_config = ConfigDict(extra="allow")


ToolName = Literal["Search_FAISS", "Search_Jira"]


class RetrievalStep(FlexibleModel):
    step_id: str
    tool: ToolName
    query: str
    mode: str
    top_k: int = 8
    metadata_filters: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, value: str) -> str:
        text = str(value or "").strip()
        if not text:
            raise ValueError("Retrieval step query must not be empty")
        return text

    @field_validator("top_k")
    @classmethod
    def top_k_positive(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("top_k must be greater than zero")
        return int(value)


class RetrievalPlan(FlexibleModel):
    plan_id: str
    iteration: int
    goal: str
    question: str
    strategy: str
    planner_backend: str
    steps: list[RetrievalStep]
    expand_top_n: int = 6
    rerank_top_k: int = 8
    notes: list[str] = Field(default_factory=list)
    required_sources: list[str] = Field(default_factory=list)
    guardrail_actions: list[str] = Field(default_factory=list)
    rescue_of_plan_id: str | None = None
    rescue_reason: str | None = None


class EvidenceGrade(FlexibleModel):
    sufficient: bool
    score: float
    result_count: int
    source_types: list[str]
    best_score: float
    mean_top_score: float
    query_coverage: float
    expanded_ratio: float
    reasons: list[str] = Field(default_factory=list)
    gaps: list[str] = Field(default_factory=list)
    next_action: str = "stop"
    required_sources: list[str] = Field(default_factory=list)
    present_sources: list[str] = Field(default_factory=list)
    missing_required_sources: list[str] = Field(default_factory=list)
    subgoal_status: list[dict[str, Any]] = Field(default_factory=list)
    critical_gaps: list[str] = Field(default_factory=list)
    clarification_required: bool = False


class AgentRunResult(FlexibleModel):
    status: Literal["success", "partial", "failed"]
    tool: str = "Knowledge_Agent"
    analysis_id: str
    run_id: str
    planner_backend: str
    iterations: int
    evidence_sufficient: bool
    final_grade: EvidenceGrade | None = None
    plans: list[RetrievalPlan] = Field(default_factory=list)
    tool_outputs: list[dict[str, Any]] = Field(default_factory=list)
    selected_evidence: list[dict[str, Any]] = Field(default_factory=list)
    output_file: str | None = None
    planner_model: str | None = None
    effective_planner_backends: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    rescue_count: int = 0
    unfiltered_retry_count: int = 0
    semantic_memory: dict[str, Any] = Field(default_factory=dict)
    evidence_history_count: int = 0
    clarification_required: bool = False
    error: str | None = None


class KnowledgeAgentConfig(FlexibleModel):
    output_root: str = "data/processed"
    knowledge_base_root: str = "knowledge_base"
    jira_data_dir: str = "data/jira_data"
    jira_semantic_model_path: str = "sentence-transformers/all-MiniLM-L6-v2"
    jira_semantic_cache_root: str = "data/cache/search_jira"
    jira_semantic_fallback_to_text: bool = True
    planner_backend: Literal["rules", "ollama", "groq"] = "rules"
    planner_model: str | None = None
    ollama_host: str = "http://localhost:11434"
    planner_timeout: float = 120.0
    planner_fallback_to_rules: bool = True
    enable_plan_guardrails: bool = True
    zero_result_rescue_to_rules: bool = True
    missing_source_rescue_to_rules: bool = True
    unfiltered_retry_on_zero: bool = True
    enable_semantic_memory: bool = True
    accumulate_evidence_across_iterations: bool = True
    semantic_memory_max_facts: int = 24
    semantic_memory_max_symptoms: int = 12
    strict_identifier_completion: bool = True
    strict_subgoal_completion: bool = True
    similar_incident_min_similarity: float = 0.22
    similar_incident_min_core_dimensions: int = 2
    faiss_allowed_metadata_filters: list[str] = Field(default_factory=lambda: [
        "meter_type", "source", "event_id", "event_code", "event_name",
        "group", "spec_file", "chunk_id", "issue_key",
    ])
    jira_allowed_metadata_filters: list[str] = Field(default_factory=lambda: [
        "issue_key", "issue_id", "summary", "priority", "reporter",
        "labels", "product", "meter_type", "source_files",
    ])
    max_iterations: int = 3
    faiss_top_k: int = 8
    jira_top_k: int = 8
    expand_top_n: int = 6
    rerank_top_k: int = 8
    rerank_mode: str = "lexical"
    cross_encoder_model: str | None = None
    min_evidence: int = 3
    min_source_types: int = 1
    min_best_score: float = 0.15
    min_query_coverage: float = 0.35
    min_grade_score: float = 0.48
    max_per_source: int | None = 4
    before: int = 1
    after: int = 1
    overwrite_agent_output: bool = False

    @field_validator(
        "max_iterations", "faiss_top_k", "jira_top_k", "expand_top_n", "rerank_top_k",
        "similar_incident_min_core_dimensions",
    )
    @classmethod
    def positive_ints(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("Value must be greater than zero")
        return int(value)

    @field_validator("min_best_score", "min_query_coverage", "min_grade_score", "similar_incident_min_similarity")
    @classmethod
    def bounded_scores(cls, value: float) -> float:
        number = float(value)
        if not 0.0 <= number <= 1.0:
            raise ValueError("Score thresholds must be between 0 and 1")
        return number
