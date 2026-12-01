from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .semantic_memory import compact_semantic_memory

_TECHNICAL_RE = re.compile(
    r"(?:\b[A-Z]{2,}[A-Z0-9_-]*-\d+\b|\b[A-Z]{2,}\d{2,}\b|"
    r"\b\d+(?:[-_:./]\d+){1,}\b|\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b|"
    r"\bevent\s+(?:code\s+)?\d+\b)",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_:.\/][A-Za-z0-9]+)*")


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return list(value)
    return []




def _unit_iteration(state: Mapping[str, Any], analysis_unit_id: str | None, analysis_iteration: int | None) -> dict[str, Any]:
    if not analysis_unit_id:
        return {}
    units = _dict(state.get("analysis_units"))
    unit = _dict(units.get(analysis_unit_id))
    iterations = _list(unit.get("iterations"))
    target = int(analysis_iteration or unit.get("current_iteration") or 1)
    for row in iterations:
        if isinstance(row, Mapping) and int(row.get("iteration") or 0) == target:
            return dict(row)
    return {}


def _unit_query_builder_summary(state: Mapping[str, Any], analysis_unit_id: str | None, analysis_iteration: int | None) -> dict[str, Any]:
    row = _unit_iteration(state, analysis_unit_id, analysis_iteration)
    rag = _dict(row.get("rag"))
    query_builder = _dict(rag.get("query_builder"))
    return _dict(query_builder.get("summary"))


def derive_question(
    state: Mapping[str, Any],
    explicit_question: str | None,
    analysis_unit_id: str | None = None,
    analysis_iteration: int | None = None,
) -> str:
    if explicit_question and explicit_question.strip():
        return explicit_question.strip()
    unit_summary = _unit_query_builder_summary(state, analysis_unit_id, analysis_iteration)
    if str(unit_summary.get("question") or "").strip():
        return str(unit_summary["question"]).strip()
    retrieval = _dict(state.get("retrieval"))
    if str(retrieval.get("active_question") or "").strip():
        return str(retrieval["active_question"]).strip()
    orchestrator = _dict(state.get("orchestrator"))
    for key in ("requested_action", "current_goal"):
        if str(orchestrator.get(key) or "").strip():
            return str(orchestrator[key]).strip()
    request = _dict(state.get("request"))
    if str(request.get("user_goal") or "").strip():
        return str(request["user_goal"]).strip()
    raise ValueError(
        "No retrieval question is available. Provide question=... or set retrieval.active_question."
    )


def derive_goal(
    state: Mapping[str, Any],
    explicit_goal: str | None,
    question: str,
    analysis_unit_id: str | None = None,
    analysis_iteration: int | None = None,
) -> str:
    if explicit_goal and explicit_goal.strip():
        return explicit_goal.strip()
    unit_summary = _unit_query_builder_summary(state, analysis_unit_id, analysis_iteration)
    if str(unit_summary.get("goal") or "").strip():
        return str(unit_summary["goal"]).strip()
    knowledge = _dict(state.get("knowledge_agent"))
    if str(knowledge.get("current_goal") or "").strip():
        return str(knowledge["current_goal"]).strip()
    request = _dict(state.get("request"))
    if str(request.get("user_goal") or "").strip():
        return str(request["user_goal"]).strip()
    return f"Retrieve reliable evidence for: {question}"


def technical_terms(text: str) -> list[str]:
    output: list[str] = []
    for match in _TECHNICAL_RE.findall(str(text or "")):
        value = re.sub(r"\s+", " ", match.strip())
        if value and value.lower() not in {item.lower() for item in output}:
            output.append(value)
    return output


def query_tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(str(text or "")) if len(token) > 1]


def _candidate_texts(state: Mapping[str, Any], limit: int = 8) -> list[str]:
    detections = _dict(state.get("detections"))
    output: list[str] = []
    for branch_name in ("dl", "rag"):
        branch = _dict(detections.get(branch_name))
        for candidate in _list(branch.get("candidates"))[:limit]:
            if not isinstance(candidate, Mapping):
                continue
            pieces = []
            for key in (
                "title", "issue_type", "event_name", "event", "explanation",
                "reason", "violated_rule", "timestamp", "log_type",
            ):
                value = candidate.get(key)
                if value is not None and str(value).strip():
                    pieces.append(str(value).strip())
            if pieces:
                output.append(" | ".join(pieces))
        summary = _dict(branch.get("summary"))
        for key in ("top_event", "dominant_anomaly", "description", "reason"):
            value = summary.get(key)
            if value is not None and str(value).strip():
                output.append(str(value).strip())
    return output[:limit]


def build_agent_context(
    state: Mapping[str, Any],
    *,
    question: str,
    goal: str,
    iteration: int,
    previous_grade: Mapping[str, Any] | None = None,
    previous_attempts: Sequence[Mapping[str, Any]] | None = None,
    semantic_memory: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    request = _dict(state.get("request"))
    product = str(request.get("product") or "").strip().lower() or None
    meter_type = str(request.get("meter_type") or "").strip() or None
    meter_ids = [str(value).strip() for value in _list(request.get("meter_ids")) if str(value).strip()]
    detection_context = _candidate_texts(state)
    combined = "\n".join([question, goal, *detection_context])
    return {
        "analysis_id": state.get("analysis_id"),
        "product": product,
        "meter_type": meter_type,
        "meter_ids": meter_ids,
        "question": question,
        "goal": goal,
        "iteration": int(iteration),
        "technical_terms": technical_terms(combined),
        "detection_context": detection_context,
        "previous_grade": dict(previous_grade or {}),
        "semantic_memory": compact_semantic_memory(semantic_memory),
        "previous_attempts": [
            {
                "tool": str(attempt.get("tool") or ""),
                "query": str(attempt.get("query") or ""),
                "mode": str(attempt.get("mode") or ""),
                "result_count": int(attempt.get("result_count") or 0),
                "metadata_filters": dict(attempt.get("metadata_filters") or {})
                if isinstance(attempt.get("metadata_filters"), Mapping) else {},
                "retry_type": str(attempt.get("retry_type") or ""),
                "original_metadata_filters": dict(attempt.get("original_metadata_filters") or {})
                if isinstance(attempt.get("original_metadata_filters"), Mapping) else {},
            }
            for attempt in list(previous_attempts or [])[-12:]
            if isinstance(attempt, Mapping)
            and str(attempt.get("tool") or "").startswith("Search_")
        ],
    }
