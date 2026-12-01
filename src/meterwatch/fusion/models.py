from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from meterwatch.memory.analysis_state.models import utc_now


TriggerReason = Literal[
    "critical_dl_rag_disagreement",
    "low_fusion_confidence",
    "insufficient_knowledge",
    "rag_internal_conflict",
    "dl_uncertainty",
    "conflicting_evidence",
]
RequiredAction = Literal[
    "guided_knowledge_retrieval",
    "guided_hybrid_detection",
    "guided_dl_reanalysis",
]
FinalLabel = Literal["anomaly", "non_anomaly", "needs_review"]
FinalResultSource = Literal["dl", "rag", "fusion_agent"]
BranchVerdict = Literal["anomaly", "non_anomaly", "indeterminate"]
Agreement = Literal["agreement", "disagreement", "indeterminate"]

ALLOWED_TRIGGER_REASONS = frozenset(TriggerReason.__args__)
ALLOWED_REQUIRED_ACTIONS = frozenset(RequiredAction.__args__)
ALLOWED_FINAL_LABELS = frozenset(FinalLabel.__args__)


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FusionConfig(StrictModel):
    minimum_final_confidence: float = Field(default=0.65, ge=0.0, le=1.0)
    low_branch_confidence_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    max_phase2_iterations: Literal[3] = 3
    max_actions_per_iteration: Literal[1] = 1
    max_llm_attempts: int = Field(default=3, ge=1, le=5)
    max_evidence_refs: int = Field(default=16, ge=1, le=32)
    max_history_entries_in_prompt: int = Field(default=4, ge=1, le=8)


class FusionAssessment(StrictModel):
    dl_verdict: BranchVerdict
    rag_verdict: BranchVerdict
    agreement: Agreement
    knowledge_sufficient: bool | None = None
    dl_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    rag_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    fusion_confidence: float = Field(ge=0.0, le=1.0)


class GuidedKnowledgeRecommendation(StrictModel):
    goal: str = Field(min_length=1, max_length=1000)
    question: str = Field(min_length=1, max_length=1500)
    knowledge_gaps: list[str] = Field(min_length=1, max_length=12)
    focus_evidence: list[str] = Field(default_factory=list, max_length=16)
    reason: str = Field(min_length=1, max_length=1000)


class GuidedHybridRecommendation(StrictModel):
    conflict: str = Field(min_length=1, max_length=1000)
    facts_to_reconsider: list[str] = Field(min_length=1, max_length=12)
    evidence_refs: list[str] = Field(default_factory=list, max_length=16)
    detector_guidance: str = Field(min_length=1, max_length=1500)
    reason: str = Field(min_length=1, max_length=1000)


class GuidedDLRecommendation(StrictModel):
    reason: str = Field(min_length=1, max_length=1000)
    focus_event_indices: list[int] = Field(default_factory=list, max_length=20)
    need_context_before: bool
    need_context_after: bool
    context_before_events: int = Field(default=0, ge=0, le=100)
    context_after_events: int = Field(default=0, ge=0, le=100)
    context_reason: str = Field(min_length=1, max_length=1000)

    @model_validator(mode="after")
    def validate_context_request(self) -> "GuidedDLRecommendation":
        if self.need_context_before and self.context_before_events < 1:
            raise ValueError("context_before_events must be positive when context before is requested")
        if self.need_context_after and self.context_after_events < 1:
            raise ValueError("context_after_events must be positive when context after is requested")
        if not self.need_context_before and self.context_before_events != 0:
            raise ValueError("context_before_events must be 0 when context before is not requested")
        if not self.need_context_after and self.context_after_events != 0:
            raise ValueError("context_after_events must be 0 when context after is not requested")
        return self


class Phase2Decision(StrictModel):
    required: bool
    trigger_reasons: list[TriggerReason] = Field(default_factory=list, max_length=6)
    required_action: RequiredAction | None = None
    recommendation: dict[str, Any] | None = None

    @field_validator("trigger_reasons")
    @classmethod
    def unique_trigger_reasons(cls, values: list[TriggerReason]) -> list[TriggerReason]:
        return list(dict.fromkeys(values))

    @model_validator(mode="after")
    def validate_action_and_recommendation(self) -> "Phase2Decision":
        if self.required:
            if not self.trigger_reasons:
                raise ValueError("Phase 2 requires at least one normalized trigger reason")
            if self.required_action is None or self.recommendation is None:
                raise ValueError("Phase 2 requires exactly one action and one recommendation")
            model_by_action = {
                "guided_knowledge_retrieval": GuidedKnowledgeRecommendation,
                "guided_hybrid_detection": GuidedHybridRecommendation,
                "guided_dl_reanalysis": GuidedDLRecommendation,
            }
            validated = model_by_action[self.required_action].model_validate(self.recommendation)
            self.recommendation = validated.model_dump(mode="json")
        else:
            if self.trigger_reasons:
                raise ValueError("Final decisions must have no Phase 2 trigger reasons")
            if self.required_action is not None or self.recommendation is not None:
                raise ValueError("Final decisions cannot request a Phase 2 action")
        return self


class FusionAnomalyCandidate(StrictModel):
    candidate_id: str | None = Field(default=None, max_length=200)
    issue_type: str | None = Field(default=None, max_length=200)
    title: str = Field(min_length=1, max_length=300)
    explanation: str | None = Field(default=None, max_length=700)
    span: dict[str, Any] | None = None
    event_id: int | str | None = None
    candidate_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    judge_verdict: str | None = Field(default=None, max_length=80)
    judge_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)

    @field_validator("candidate_id", "issue_type", "explanation", "judge_verdict")
    @classmethod
    def strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("evidence_refs")
    @classmethod
    def unique_candidate_evidence_refs(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


class FusionFinalResult(StrictModel):
    label: FinalLabel
    confidence: float = Field(ge=0.0, le=1.0)
    final_result_source: FinalResultSource
    reason_summary: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=20)
    anomaly_candidates: list[FusionAnomalyCandidate] = Field(default_factory=list, max_length=20)

    @field_validator("evidence_refs")
    @classmethod
    def unique_evidence_refs(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))

    @model_validator(mode="after")
    def validate_candidate_consistency(self) -> "FusionFinalResult":
        if self.label != "anomaly" and self.anomaly_candidates:
            raise ValueError("Only final anomaly results can include anomaly_candidates")
        return self


class FusionLLMDecision(StrictModel):
    assessment: FusionAssessment
    phase2: Phase2Decision
    final_result: FusionFinalResult | None = None
    reason_summary: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(min_length=1, max_length=20)

    @field_validator("evidence_refs")
    @classmethod
    def unique_evidence_refs(cls, values: list[str]) -> list[str]:
        return list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))

    @model_validator(mode="after")
    def validate_finality(self) -> "FusionLLMDecision":
        if self.phase2.required and self.final_result is not None:
            raise ValueError("An intermediate Fusion decision cannot contain final_result")
        if not self.phase2.required and self.final_result is None:
            raise ValueError("A final Fusion decision requires final_result")
        return self


class FusionInputRefs(StrictModel):
    dl: str
    query_builder: str
    knowledge_agent: str
    detector: str
    llm_as_judge: str


class FusionStageInputRef(StrictModel):
    iteration: int = Field(ge=1, le=4)
    output_ref: str = Field(min_length=1)


class FusionEffectiveRAGInputs(StrictModel):
    query_builder: FusionStageInputRef
    knowledge_agent: FusionStageInputRef
    detector: FusionStageInputRef
    llm_as_judge: FusionStageInputRef


class FusionEffectiveInputs(StrictModel):
    dl: FusionStageInputRef
    rag: FusionEffectiveRAGInputs


class FusionRuntime(StrictModel):
    backend: str
    model_requested: str
    model_used: str | None = None
    latency_seconds: float = Field(default=0.0, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    attempt_count: int = Field(default=0, ge=0)
    fallback_used: bool = False
    backend_failures: list[dict[str, str]] = Field(default_factory=list)


class FusionAgentOutput(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    status: Literal["success"] = "success"
    tool: Literal["Fusion_Agent"] = "Fusion_Agent"
    tool_version: str
    analysis_id: str
    analysis_unit_id: str
    iteration: int = Field(ge=1)
    phase: Literal["phase1_fusion", "phase2_fusion"]
    phase2_iteration: int = Field(ge=0, le=3)
    assessment: FusionAssessment
    phase2: Phase2Decision
    final_result: FusionFinalResult | None = None
    reason_summary: str = Field(min_length=1, max_length=1000)
    evidence_refs: list[str] = Field(default_factory=list, max_length=20)
    fusion_status: Literal["phase2_required", "final"]
    requested_action: RequiredAction | None = None
    summary: dict[str, Any]
    refs: FusionInputRefs
    effective_inputs: FusionEffectiveInputs
    runtime: FusionRuntime
    generated_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_compatibility_fields(self) -> "FusionAgentOutput":
        expected_status = "phase2_required" if self.phase2.required else "final"
        if self.fusion_status != expected_status:
            raise ValueError("fusion_status does not match phase2.required")
        if self.requested_action != self.phase2.required_action:
            raise ValueError("requested_action does not match phase2.required_action")
        if self.phase2.required and self.final_result is not None:
            raise ValueError("phase2-required output cannot contain final_result")
        if not self.phase2.required and self.final_result is None:
            raise ValueError("final Fusion output requires final_result")
        return self


class FusionRunResult(StrictModel):
    status: Literal["success"] = "success"
    output_ref: str
    phase2_required: bool
    required_action: RequiredAction | None = None
    recommendation: dict[str, Any] | None = None
    final_result: FusionFinalResult | None = None
    phase2_iteration: int = Field(ge=0, le=3)
    runtime: FusionRuntime


class FusionMemoryIteration(StrictModel):
    phase2_iteration: int = Field(ge=0, le=3)
    analysis_iteration: int = Field(ge=1)
    trigger_reasons: list[TriggerReason] = Field(default_factory=list)
    required_action: RequiredAction | None = None
    recommendation: dict[str, Any] | None = None
    input_refs: FusionInputRefs
    effective_inputs: FusionEffectiveInputs | None = None
    output_ref: str
    status: Literal["completed"] = "completed"
    reason_summary: str
    created_at: str = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def validate_iteration_mapping(self) -> "FusionMemoryIteration":
        if self.analysis_iteration != self.phase2_iteration + 1:
            raise ValueError(
                "analysis_iteration must equal phase2_iteration + 1 "
                "(global iteration 1 is Phase 1)"
            )
        return self


class FusionPhase1Memory(StrictModel):
    input_refs: FusionInputRefs | None = None
    effective_inputs: FusionEffectiveInputs | None = None


class FusionPhase2Memory(StrictModel):
    current_iteration: int | None = Field(default=None, ge=0, le=3)
    max_iterations: Literal[3] = 3
    iterations: list[FusionMemoryIteration] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_iterations(self) -> "FusionPhase2Memory":
        numbers = [row.phase2_iteration for row in self.iterations]
        if len(numbers) != len(set(numbers)):
            raise ValueError("Fusion memory phase2 iterations must be unique")
        if numbers and numbers != list(range(0, max(numbers) + 1)):
            raise ValueError("Fusion memory phase2 iterations must be contiguous from 0")
        if numbers and self.current_iteration != max(numbers):
            raise ValueError("current_iteration must reference the latest Fusion decision")
        if not numbers and self.current_iteration is not None:
            raise ValueError("current_iteration requires at least one Fusion decision")
        return self


class FusionMemoryState(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    analysis_id: str
    analysis_unit_id: str
    status: Literal["initialized", "running", "awaiting_action", "completed", "failed"] = "initialized"
    phase1: FusionPhase1Memory = Field(default_factory=FusionPhase1Memory)
    phase2: FusionPhase2Memory = Field(default_factory=FusionPhase2Memory)
    final_result: FusionFinalResult | None = None
    created_at: str = Field(default_factory=utc_now)
    updated_at: str = Field(default_factory=utc_now)
