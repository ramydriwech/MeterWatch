from __future__ import annotations
from typing import Any, TypedDict


class AnalysisStateDict(TypedDict, total=False):
    schema_version: str
    analysis_id: str
    revision: int
    status: str
    created_at: str
    updated_at: str
    request: dict[str, Any]
    canonical_data: dict[str, Any]
    workflow: dict[str, Any]
    preprocessing: dict[str, Any]
    logs: dict[str, dict[str, Any]]
    non_logs: dict[str, dict[str, Any]]
    conflict_resolution: dict[str, Any]
    global_evaluation: dict[str, Any]
    final_incidents: list[dict[str, Any]]
    errors: dict[str, Any]
