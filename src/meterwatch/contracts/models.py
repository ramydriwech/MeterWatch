from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1.0"


class StrictModel(BaseModel):
    """Base model for the frozen canonical contracts v1.0."""

    model_config = ConfigDict(extra="forbid")


# ============================================================
# CanonicalManifest v1.0
# ============================================================

class SourceInfo(StrictModel):
    raw_file: str = Field(min_length=1)


class MeterInfo(StrictModel):
    meter_id: str = Field(min_length=1)
    meter_type: str = Field(min_length=1)
    product: str = Field(min_length=1)


class CanonicalizationInfo(StrictModel):
    event_count: int = Field(ge=0)


class CanonicalManifest(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    analysis_id: str = Field(min_length=1)
    source: SourceInfo
    meter: MeterInfo
    canonicalization: CanonicalizationInfo


# ============================================================
# CanonicalEvent v1.0
# ============================================================

class CanonicalEvent(StrictModel):
    event_index: int = Field(ge=0)
    event_uid: str = Field(min_length=1)
    log_type: str = Field(min_length=1)
    event_timestamp: Optional[str] = None
    event_id: Optional[int] = None
    event_name: str = Field(min_length=1)
    source_position: int = Field(ge=0)


# ============================================================
# EventOccurrence v1.0
# ============================================================

class SourceOccurrence(StrictModel):
    snapshot_document_index: int = Field(ge=0)
    snapshot_timestamp: Optional[str] = None
    source_block: str = Field(min_length=1)
    source_position: int = Field(ge=0)


class EventOccurrence(StrictModel):
    event_uid: str = Field(min_length=1)
    occurrences: List[SourceOccurrence] = Field(min_length=1)


# ============================================================
# AnalysisUnit v1.0
# ============================================================

class AnalysisContext(StrictModel):
    before_event_indices: List[int] = Field(default_factory=list)
    after_event_indices: List[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_context_indices(self) -> "AnalysisContext":
        all_indices = self.before_event_indices + self.after_event_indices
        if any(index < 0 for index in all_indices):
            raise ValueError("Context event indices must be >= 0.")
        if len(all_indices) != len(set(all_indices)):
            raise ValueError("Context event indices must not contain duplicates.")
        return self


class AnalysisUnit(StrictModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    analysis_id: str = Field(min_length=1)
    analysis_unit_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    start_event_index: int = Field(ge=0)
    end_event_index: int = Field(ge=0)
    event_indices: List[int] = Field(min_length=1)
    window_size: int = Field(gt=0)
    stride: int = Field(gt=0)
    context: AnalysisContext = Field(default_factory=AnalysisContext)

    @model_validator(mode="after")
    def validate_analysis_unit(self) -> "AnalysisUnit":
        if self.end_event_index < self.start_event_index:
            raise ValueError("end_event_index must be >= start_event_index.")
        if len(self.event_indices) != self.window_size:
            raise ValueError("event_indices length must equal window_size.")
        if self.event_indices[0] != self.start_event_index:
            raise ValueError("start_event_index must equal event_indices[0].")
        if self.event_indices[-1] != self.end_event_index:
            raise ValueError("end_event_index must equal event_indices[-1].")
        if len(self.event_indices) != len(set(self.event_indices)):
            raise ValueError("event_indices must not contain duplicates.")
        for previous, current in zip(self.event_indices, self.event_indices[1:]):
            if current != previous + 1:
                raise ValueError("event_indices must form a contiguous canonical sequence.")

        core = set(self.event_indices)
        before = set(self.context.before_event_indices)
        after = set(self.context.after_event_indices)
        if core & before:
            raise ValueError("before_event_indices must not overlap the core sequence.")
        if core & after:
            raise ValueError("after_event_indices must not overlap the core sequence.")
        return self
