from __future__ import annotations

from typing import Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "2.0"
LLMBackend = Literal["ollama", "groq"]
QueryMode = Literal["independent", "guided_reanalysis"]
ScalarValue = Union[str, int, float, bool, None]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TimestampOrderDecrease(StrictModel):
    previous_event_index: int = Field(ge=0)
    current_event_index: int = Field(ge=0)
    previous_event_timestamp: str
    current_event_timestamp: str
    delta_seconds: float = Field(lt=0)


class SameTimestampGroup(StrictModel):
    event_timestamp: str
    event_indices: List[int] = Field(min_length=2)


class ObservedFacts(StrictModel):
    repeated_event_ids: Dict[str, int] = Field(default_factory=dict)
    repeated_event_names: Dict[str, int] = Field(default_factory=dict)
    timestamp_order_decreases: List[TimestampOrderDecrease] = Field(default_factory=list)
    same_timestamp_groups: List[SameTimestampGroup] = Field(default_factory=list)


class SequenceContextFacts(StrictModel):
    product: str = Field(min_length=1)
    meter_type: str = Field(min_length=1)
    event_ids: List[int] = Field(default_factory=list)
    event_names: List[str] = Field(default_factory=list)
    log_types: List[str] = Field(default_factory=list)
    observations: ObservedFacts
    core_text: str = Field(min_length=1)
    context_before_text: str = ""
    context_after_text: str = ""
    device_context: Dict[str, ScalarValue] = Field(default_factory=dict)
    auxiliary_context_refs: List[str] = Field(default_factory=list)


class GuidedReanalysisGuidance(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    analysis_unit_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    information_needed: List[str] = Field(min_length=1)
    focus_terms: List[str] = Field(default_factory=list)


class QueryGenerationMetadata(StrictModel):
    llm_backend: LLMBackend
    llm_model: str = Field(min_length=1)
    attempts: int = Field(ge=1)
    fallback_used: bool = False


class GeneratedQuestionGoal(StrictModel):
    question: str = Field(min_length=1, max_length=900)
    goal: str = Field(min_length=1, max_length=500)


class SequenceQueryRequest(StrictModel):
    schema_version: Literal["2.0"] = SCHEMA_VERSION
    request_id: str = Field(min_length=1)
    analysis_id: str = Field(min_length=1)
    analysis_unit_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    mode: QueryMode
    iteration: int = Field(ge=1)
    question: str = Field(min_length=1, max_length=900)
    goal: str = Field(min_length=1, max_length=500)
    context_facts: SequenceContextFacts
    query_generation: QueryGenerationMetadata
    guidance: Optional[GuidedReanalysisGuidance] = None

    @model_validator(mode="after")
    def validate_mode(self) -> "SequenceQueryRequest":
        if self.mode == "independent":
            if self.iteration != 1:
                raise ValueError("Independent mode must use iteration=1.")
            if self.guidance is not None:
                raise ValueError("Independent mode cannot contain guidance.")
        else:
            if self.iteration < 2:
                raise ValueError("guided_reanalysis must use iteration>=2.")
            if self.guidance is None:
                raise ValueError("guided_reanalysis requires guidance.")
            if self.guidance.analysis_unit_id != self.analysis_unit_id:
                raise ValueError("guidance.analysis_unit_id must match analysis_unit_id.")
        return self
