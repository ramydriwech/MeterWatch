from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA_VERSION = "3.0"
SUPPORTED_MIGRATION_SCHEMA_VERSIONS = {"2.0", 2, "2", "1.0", 1, "1"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


RunStatus = Literal[
    "initialized",
    "running",
    "awaiting_input",
    "needs_review",
    "completed",
    "failed",
    "cancelled",
]

ComponentStatus = Literal[
    "pending",
    "running",
    "success",
    "completed",
    "failed",
    "skipped",
    "unavailable",
]

UnitStatus = Literal[
    "pending",
    "phase1_running",
    "evaluating",
    "rag_reanalysis_required",
    "llm_reanalysis_required",
    "dl_reanalysis_required",
    "extended_context_required",
    "needs_review",
    "completed",
    "failed",
]

IterationPhase = Literal["phase1", "guided_reanalysis"]
UnitType = Literal["log", "non_log"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimeRange(StrictModel):
    start: str | None = None
    end: str | None = None
    timezone: str | None = None


class AnalysisRequest(StrictModel):
    product: str | None = None
    meter_id: str | None = None
    meter_ids: list[str] = Field(default_factory=list)
    meter_type: str | None = None
    time_range: TimeRange = Field(default_factory=TimeRange)
    raw_input_files: list[str] = Field(default_factory=list)
    goal: str | None = None
    user_goal: str | None = None
    options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("product")
    @classmethod
    def normalize_product(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = value.strip().lower()
        return text or None

    @field_validator("meter_ids")
    @classmethod
    def normalize_meter_ids(cls, values: list[str]) -> list[str]:
        output: list[str] = []
        for value in values:
            text = str(value).strip()
            if text and text not in output:
                output.append(text)
        return output

    @model_validator(mode="after")
    def sync_aliases(self) -> "AnalysisRequest":
        if self.meter_id:
            self.meter_id = self.meter_id.strip() or None
        if self.meter_id and self.meter_id not in self.meter_ids:
            self.meter_ids.insert(0, self.meter_id)
        if not self.meter_id and len(self.meter_ids) == 1:
            self.meter_id = self.meter_ids[0]
        if self.goal is None and self.user_goal is not None:
            self.goal = self.user_goal
        if self.user_goal is None and self.goal is not None:
            self.user_goal = self.goal
        return self


class CanonicalDataState(StrictModel):
    manifest_path: str | None = None
    events_path: str | None = None
    occurrences_path: str | None = None
    logs_units_path: str | None = None
    non_logs_units_path: str | None = None
    event_count: int = Field(default=0, ge=0)
    log_sequence_count: int = Field(default=0, ge=0)
    non_log_unit_count: int = Field(default=0, ge=0)
    window_size: int | None = Field(default=None, gt=0)
    stride: int | None = Field(default=None, gt=0)


class WorkflowState(StrictModel):
    status: RunStatus = "initialized"
    active_unit_type: UnitType | None = None
    active_unit_id: str | None = None
    current_phase: str = "initialization"
    current_iteration: int = Field(default=0, ge=0)
    requested_action: str | None = None


class PreprocessingComponentState(StrictModel):
    status: ComponentStatus = "pending"
    output_ref: str | None = None
    last_error: str | None = None
    updated_at: str | None = None


class PreprocessingState(StrictModel):
    logs: PreprocessingComponentState = Field(default_factory=PreprocessingComponentState)
    non_logs: PreprocessingComponentState = Field(default_factory=PreprocessingComponentState)
    dl: PreprocessingComponentState = Field(default_factory=PreprocessingComponentState)


class StageState(StrictModel):
    status: ComponentStatus = "pending"
    output_ref: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    last_error: str | None = None
    updated_at: str | None = None


class KnowledgeStageState(StageState):
    evidence_sufficient: bool | None = None


class LLMAsJudgeStageState(StageState):
    verdict: str | None = None
    confidence: float | None = None


class RAGIterationState(StrictModel):
    query_builder: StageState = Field(default_factory=StageState)
    knowledge_agent: KnowledgeStageState = Field(default_factory=KnowledgeStageState)
    detector: StageState = Field(default_factory=StageState)
    llm_as_judge: LLMAsJudgeStageState = Field(default_factory=LLMAsJudgeStageState)


class FusionStageState(StageState):
    fusion_status: str | None = None
    requested_action: str | None = None


class LogIteration(StrictModel):
    iteration: int = Field(ge=1)
    phase: IterationPhase = "phase1"
    status: str = "running"
    dl: StageState = Field(default_factory=StageState)
    rag: RAGIterationState = Field(default_factory=RAGIterationState)
    fusion: FusionStageState = Field(default_factory=FusionStageState)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class NonLogIteration(StrictModel):
    iteration: int = Field(ge=1)
    phase: IterationPhase = "phase1"
    status: str = "running"
    rag: RAGIterationState = Field(default_factory=RAGIterationState)
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)


class UnitFinalResult(StrictModel):
    status: str | None = None
    result_ref: str | None = None
    summary: dict[str, Any] = Field(default_factory=dict)
    decided_at: str | None = None


class LogSequenceRef(StrictModel):
    analysis_unit_id: str
    sequence_index: int = Field(ge=0)
    start_event_index: int = Field(ge=0)
    end_event_index: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_bounds(self) -> "LogSequenceRef":
        if self.end_event_index < self.start_event_index:
            raise ValueError("end_event_index must be >= start_event_index")
        return self


class NonLogSourceRef(StrictModel):
    analysis_unit_id: str
    block_name: str | None = None
    source_file: str | None = None
    chunk_index: int | None = Field(default=None, ge=0)
    start_row: int | None = Field(default=None, ge=0)
    end_row_exclusive: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_rows(self) -> "NonLogSourceRef":
        if self.start_row is not None and self.end_row_exclusive is not None:
            if self.end_row_exclusive < self.start_row:
                raise ValueError("end_row_exclusive must be >= start_row")
        return self


class LogUnitState(StrictModel):
    sequence: LogSequenceRef
    status: UnitStatus = "pending"
    current_iteration: int = Field(default=0, ge=0)
    iterations: list[LogIteration] = Field(default_factory=list)
    final_result: UnitFinalResult | None = None

    @model_validator(mode="after")
    def validate_iterations(self) -> "LogUnitState":
        numbers = [row.iteration for row in self.iterations]
        if len(numbers) != len(set(numbers)):
            raise ValueError("log unit iterations must have unique iteration numbers")
        if numbers and self.current_iteration not in {0, *numbers}:
            raise ValueError("current_iteration must reference an existing iteration")
        return self


class NonLogUnitState(StrictModel):
    source: NonLogSourceRef
    status: UnitStatus = "pending"
    current_iteration: int = Field(default=0, ge=0)
    iterations: list[NonLogIteration] = Field(default_factory=list)
    final_result: UnitFinalResult | None = None

    @model_validator(mode="after")
    def validate_iterations(self) -> "NonLogUnitState":
        numbers = [row.iteration for row in self.iterations]
        if len(numbers) != len(set(numbers)):
            raise ValueError("non-log unit iterations must have unique iteration numbers")
        if numbers and self.current_iteration not in {0, *numbers}:
            raise ValueError("current_iteration must reference an existing iteration")
        return self


class ConflictResolutionState(StrictModel):
    status: Literal["not_started", "running", "resolved", "unresolved", "failed"] = "not_started"
    iteration: int = Field(default=0, ge=0)
    max_iterations: int = Field(default=3, ge=1)
    conflict_count: int = Field(default=0, ge=0)
    resolved_count: int = Field(default=0, ge=0)
    unresolved_count: int = Field(default=0, ge=0)


class GlobalEvaluationState(StrictModel):
    status: ComponentStatus = "pending"
    logs_processed: int = Field(default=0, ge=0)
    non_logs_processed: int = Field(default=0, ge=0)
    log_anomalies: int = Field(default=0, ge=0)
    non_log_anomalies: int = Field(default=0, ge=0)
    total_anomalies: int = Field(default=0, ge=0)
    conflicts_detected: int = Field(default=0, ge=0)
    conflicts_resolved: int = Field(default=0, ge=0)
    needs_review_count: int = Field(default=0, ge=0)
    updated_at: str | None = None


class CompactError(StrictModel):
    source: str
    message: str
    created_at: str = Field(default_factory=utc_now)
    recoverable: bool = True
    unit_type: UnitType | None = None
    unit_id: str | None = None
    iteration: int | None = Field(default=None, ge=1)


class ErrorSummaryState(StrictModel):
    count: int = Field(default=0, ge=0)
    fatal_count: int = Field(default=0, ge=0)
    last_error: CompactError | None = None


# External JSONL record models -------------------------------------------------

class ArtifactRecord(StrictModel):
    artifact_id: str
    tool_name: str
    kind: str
    path: str
    created_at: str = Field(default_factory=utc_now)
    unit_type: UnitType | None = None
    analysis_unit_id: str | None = None
    iteration: int | None = Field(default=None, ge=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolRunRecord(StrictModel):
    record_type: Literal["started", "completed"]
    run_id: str
    tool_name: str
    status: Literal["running", "success", "failed", "skipped"]
    created_at: str = Field(default_factory=utc_now)
    started_at: str | None = None
    completed_at: str | None = None
    unit_type: UnitType | None = None
    analysis_unit_id: str | None = None
    iteration: int | None = Field(default=None, ge=1)
    inputs: dict[str, Any] = Field(default_factory=dict)
    output_artifact_ids: list[str] = Field(default_factory=list)
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ErrorRecord(StrictModel):
    error_id: str
    source: str
    message: str
    created_at: str = Field(default_factory=utc_now)
    recoverable: bool = True
    unit_type: UnitType | None = None
    analysis_unit_id: str | None = None
    iteration: int | None = Field(default=None, ge=1)
    details: dict[str, Any] = Field(default_factory=dict)


class EventRecord(StrictModel):
    event_id: str
    event_type: str
    source: str
    created_at: str = Field(default_factory=utc_now)
    unit_type: UnitType | None = None
    analysis_unit_id: str | None = None
    iteration: int | None = Field(default=None, ge=1)
    payload: dict[str, Any] = Field(default_factory=dict)


class AnalysisState(StrictModel):
    schema_version: Literal["3.0"] = SCHEMA_VERSION
    analysis_id: str
    revision: int = Field(default=0, ge=0)
    status: RunStatus = "initialized"
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)

    request: AnalysisRequest = Field(default_factory=AnalysisRequest)
    canonical_data: CanonicalDataState = Field(default_factory=CanonicalDataState)
    workflow: WorkflowState = Field(default_factory=WorkflowState)
    preprocessing: PreprocessingState = Field(default_factory=PreprocessingState)

    logs: dict[str, LogUnitState] = Field(default_factory=dict)
    non_logs: dict[str, NonLogUnitState] = Field(default_factory=dict)

    conflict_resolution: ConflictResolutionState = Field(default_factory=ConflictResolutionState)
    global_evaluation: GlobalEvaluationState = Field(default_factory=GlobalEvaluationState)
    final_incidents: list[dict[str, Any]] = Field(default_factory=list)
    errors: ErrorSummaryState = Field(default_factory=ErrorSummaryState)

    @model_validator(mode="after")
    def validate_unit_keys_and_workflow(self) -> "AnalysisState":
        overlap = set(self.logs).intersection(self.non_logs)
        if overlap:
            raise ValueError(f"unit ids must be unique across logs/non_logs: {sorted(overlap)!r}")
        for key, unit in self.logs.items():
            if key != unit.sequence.analysis_unit_id:
                raise ValueError(
                    f"logs key {key!r} does not match sequence.analysis_unit_id "
                    f"{unit.sequence.analysis_unit_id!r}"
                )
        for key, unit in self.non_logs.items():
            if key != unit.source.analysis_unit_id:
                raise ValueError(
                    f"non_logs key {key!r} does not match source.analysis_unit_id "
                    f"{unit.source.analysis_unit_id!r}"
                )
        if self.workflow.active_unit_id is not None:
            if self.workflow.active_unit_type == "log":
                if self.workflow.active_unit_id not in self.logs:
                    raise ValueError("workflow.active_unit_id must reference an existing log unit")
            elif self.workflow.active_unit_type == "non_log":
                if self.workflow.active_unit_id not in self.non_logs:
                    raise ValueError("workflow.active_unit_id must reference an existing non-log unit")
            else:
                raise ValueError("workflow.active_unit_type is required when active_unit_id is set")
        elif self.workflow.active_unit_type is not None:
            raise ValueError("workflow.active_unit_type requires active_unit_id")
        return self

    def to_langgraph_state(self) -> dict[str, Any]:
        return self.model_dump(mode="json")
