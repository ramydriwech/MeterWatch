from __future__ import annotations
import hashlib
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

EvidenceSource = Literal["spec", "jira", "rule", "meter", "event"]
Severity = Literal["low", "medium", "high", "critical"]

_EVIDENCE_SOURCES = frozenset(("spec", "jira", "rule", "meter", "event"))
_EVIDENCE_SOURCE_ALIASES = {
    "specification": "spec",
    "specs": "spec",
    "rules": "rule",
    "jira_issue": "jira",
    "jira_key": "jira",
    "meter_data": "meter",
}


class EvidenceRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: EvidenceSource
    ref_id: str
    quote: str | None = None

    @field_validator("source", mode="before")
    @classmethod
    def normalise_source(cls, value):
        """Map near-miss vocabulary onto the contract.

        One invented token such as 'event_evidence' otherwise fails the whole
        detector run and the analysis unit is lost, so recover when the intent is
        unambiguous and let anything else fail as before.
        """
        if not isinstance(value, str):
            return value
        text = value.strip().lower().replace("-", "_").replace(" ", "_")
        if text in _EVIDENCE_SOURCES:
            return text
        if text in _EVIDENCE_SOURCE_ALIASES:
            return _EVIDENCE_SOURCE_ALIASES[text]
        matches = {token for token in text.split("_") if token in _EVIDENCE_SOURCES}
        if len(matches) == 1:
            return matches.pop()
        return value

class RowSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_row: int = Field(..., ge=0)
    end_row: int = Field(..., ge=0)
    @model_validator(mode="after")
    def ensure_order(self):
        if self.end_row < self.start_row:
            a, b = self.end_row, self.start_row
            object.__setattr__(self, "start_row", a)
            object.__setattr__(self, "end_row", b)
        return self

class CandidateViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    meter_id: str
    span: RowSpan
    issue_type: str
    title: str
    explanation: str
    violated_rule: str | None = None
    matched_jira_keys: list[str] = Field(default_factory=list)
    severity: Severity = "medium"
    confidence: float = Field(..., ge=0.0, le=1.0)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    candidate_id: str | None = None
    event_id: int | None = None
    event_name: str | None = None
    event_description: str | None = None
    trigger_possible_causes: str | None = None
    impact_required_actions: str | None = None

class CandidateList(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidates: list[CandidateViolation] = Field(default_factory=list)


class DetectorGuidance(BaseModel):
    """Strict, non-prescriptive Fusion focus for one detector reanalysis."""

    model_config = ConfigDict(extra="forbid")
    conflict: str = Field(min_length=1, max_length=1000)
    facts_to_reconsider: list[str] = Field(min_length=1, max_length=12)
    evidence_refs: list[str] = Field(default_factory=list, max_length=16)
    detector_guidance: str = Field(min_length=1, max_length=1500)
    reason: str = Field(min_length=1, max_length=1000)

    @field_validator("conflict", "detector_guidance", "reason")
    @classmethod
    def strip_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("facts_to_reconsider", "evidence_refs")
    @classmethod
    def strip_list(cls, values: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))
        if values and not cleaned:
            raise ValueError("guidance list cannot contain only empty values")
        return cleaned

    @field_validator("detector_guidance")
    @classmethod
    def reject_imposed_verdict(cls, value: str) -> str:
        normalized = " ".join(value.casefold().split())
        forbidden = (
            "return anomaly",
            "return non_anomaly",
            "return non-anomaly",
            "output anomaly",
            "output non_anomaly",
            "classify as anomaly",
            "classify as non-anomaly",
            "classify as non_anomaly",
        )
        if any(phrase in normalized for phrase in forbidden):
            raise ValueError("detector_guidance must focus reanalysis and cannot impose a verdict")
        return value


def stable_hash(text: str, length: int = 24) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
