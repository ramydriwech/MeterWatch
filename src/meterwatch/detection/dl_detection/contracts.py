from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .config import DL_RESULT_SCHEMA_VERSION


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DLScore(StrictModel):
    reconstruction_error: float = Field(ge=0.0)
    score_kind: Literal["reconstruction_mse"] = "reconstruction_mse"
    higher_is_more_anomalous: Literal[True] = True


class DLDecision(StrictModel):
    is_anomaly: bool
    threshold: float = Field(ge=0.0)
    threshold_mode: Literal["fixed", "percentile"]
    threshold_percentile: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_method: Literal["normalized_threshold_margin_v1"] = (
        "normalized_threshold_margin_v1"
    )

    @model_validator(mode="after")
    def validate_threshold_mode(self) -> "DLDecision":
        if self.threshold_mode == "fixed" and self.threshold_percentile is not None:
            raise ValueError("threshold_percentile must be null when threshold_mode='fixed'.")
        if self.threshold_mode == "percentile" and self.threshold_percentile is None:
            raise ValueError("threshold_percentile is required when threshold_mode='percentile'.")
        return self


class DLModelRef(StrictModel):
    architecture: Literal["lstm_transformer"] = "lstm_transformer"
    checkpoint_sha256: str = Field(min_length=64, max_length=64)


class DLDetectionResultV1(StrictModel):
    """Primary per-AnalysisUnit DL output consumed later by alignment/fusion."""

    schema_version: Literal["1.0"] = DL_RESULT_SCHEMA_VERSION
    analysis_id: str = Field(min_length=1)
    analysis_unit_id: str = Field(min_length=1)
    sequence_index: int = Field(ge=0)
    start_event_index: int = Field(ge=0)
    end_event_index: int = Field(ge=0)
    event_indices: list[int] = Field(min_length=20, max_length=20)
    iteration: int = Field(default=1, ge=1)
    status: Literal["success"] = "success"
    score: DLScore
    decision: DLDecision
    model: DLModelRef

    @model_validator(mode="after")
    def validate_alignment(self) -> "DLDetectionResultV1":
        if self.event_indices[0] != self.start_event_index:
            raise ValueError("start_event_index must equal event_indices[0].")
        if self.event_indices[-1] != self.end_event_index:
            raise ValueError("end_event_index must equal event_indices[-1].")
        for previous, current in zip(self.event_indices, self.event_indices[1:]):
            if current != previous + 1:
                raise ValueError("event_indices must preserve the contiguous canonical core order.")
        return self
