from __future__ import annotations

from pathlib import Path
from .guardrails import validate_generated_semantics, validate_guidance_semantics
from .io import iter_jsonl
from .models import GeneratedQuestionGoal, SequenceQueryRequest

FORBIDDEN_KEYS = {
    "retrieval_hints", "preferred_sources", "exact_terms", "topics",
    "dl_result", "dl_detection", "reconstruction_error", "dl_score",
    "fusion_result", "llm_reasoning_result",
}


def _walk_keys(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key).casefold()
            yield from _walk_keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_keys(child)


def validate_request_object(request: SequenceQueryRequest) -> None:
    payload = request.model_dump(mode="json")
    keys = set(_walk_keys(payload))
    forbidden = sorted(key for key in FORBIDDEN_KEYS if key.casefold() in keys)
    if forbidden:
        raise ValueError(f"Sequence query request contains forbidden architecture fields: {forbidden}")
    generated = GeneratedQuestionGoal(question=request.question, goal=request.goal)
    errors = validate_generated_semantics(generated, context=request.context_facts)
    if errors:
        raise ValueError("; ".join(errors))
    if request.guidance is not None:
        guidance_errors = validate_guidance_semantics(request.guidance)
        if guidance_errors:
            raise ValueError("; ".join(guidance_errors))


def validate_independent_output(*, analysis_id: str, path: str | Path, units) -> dict:
    count, seen = 0, set()
    for expected_index, row in enumerate(iter_jsonl(path)):
        request = SequenceQueryRequest.model_validate(row)
        validate_request_object(request)
        if request.analysis_id != analysis_id:
            raise ValueError(f"{request.analysis_unit_id}: analysis_id mismatch.")
        if request.mode != "independent" or request.iteration != 1:
            raise ValueError(f"{request.analysis_unit_id}: invalid independent phase metadata.")
        if expected_index >= len(units):
            raise ValueError("Output contains more requests than AnalysisUnit.")
        unit = units[expected_index]
        if request.analysis_unit_id != unit.analysis_unit_id:
            raise ValueError(f"Expected {unit.analysis_unit_id}, got {request.analysis_unit_id}.")
        if request.sequence_index != unit.sequence_index:
            raise ValueError(f"{request.analysis_unit_id}: sequence_index mismatch.")
        if request.analysis_unit_id in seen:
            raise ValueError(f"Duplicate request for {request.analysis_unit_id}.")
        seen.add(request.analysis_unit_id)
        count += 1
    if count != len(units):
        raise ValueError(f"Expected {len(units)} requests, found {count}.")
    return {
        "status": "valid", "analysis_id": analysis_id,
        "request_count": count, "mode": "independent", "schema_version": "2.0",
    }
