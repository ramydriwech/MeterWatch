from __future__ import annotations

import hashlib
import json
from typing import Any
from meterwatch.contracts import CanonicalManifest
from .context_builder import build_context_facts
from .generator import generate_question_goal
from .guardrails import validate_guidance_semantics
from .models import GuidedReanalysisGuidance, QueryGenerationMetadata, SequenceQueryRequest


def _request_id(*, analysis_id: str, analysis_unit_id: str, mode: str, iteration: int, question: str, goal: str) -> str:
    payload = {
        "analysis_id": analysis_id, "analysis_unit_id": analysis_unit_id,
        "mode": mode, "iteration": iteration, "question": question, "goal": goal,
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return f"sqr_{analysis_unit_id}_i{iteration}_{digest}"


def build_query_request(*, manifest: CanonicalManifest, view: dict[str, Any], client, auxiliary_catalog: dict[str, Any] | None = None, mode: str = "independent", iteration: int = 1, guidance: GuidedReanalysisGuidance | None = None, max_attempts: int = 2, allow_deterministic_fallback: bool = True, generation_diagnostics: dict[str, Any] | None = None) -> SequenceQueryRequest:
    analysis_id = str(view["analysis_id"])
    analysis_unit_id = str(view["analysis_unit_id"])
    sequence_index = int(view["sequence_index"])

    if mode == "independent":
        if iteration != 1:
            raise ValueError("Independent mode must use iteration=1.")
        if guidance is not None:
            raise ValueError("Independent mode cannot receive guidance.")
    elif mode == "guided_reanalysis":
        if iteration < 2:
            raise ValueError("guided_reanalysis requires iteration>=2.")
        if guidance is None:
            raise ValueError("guided_reanalysis requires guidance.")
        if guidance.analysis_unit_id != analysis_unit_id:
            raise ValueError("Guidance analysis_unit_id does not match sequence view.")
        guidance_errors = validate_guidance_semantics(guidance)
        if guidance_errors:
            raise ValueError("; ".join(guidance_errors))
    else:
        raise ValueError(f"Unsupported mode: {mode!r}.")

    context = build_context_facts(manifest=manifest, view=view, auxiliary_catalog=auxiliary_catalog)
    generation = generate_question_goal(
        client=client, context=context, mode=mode, guidance=guidance,
        max_attempts=max_attempts,
        allow_deterministic_fallback=allow_deterministic_fallback,
    )
    if generation_diagnostics is not None:
        generation_diagnostics.update({
            "analysis_unit_id": analysis_unit_id,
            "attempts": generation.attempts,
            "fallback_used": generation.fallback_used,
            "retry_reasons": generation.retry_reasons,
        })
    return SequenceQueryRequest(
        schema_version="2.0",
        request_id=_request_id(
            analysis_id=analysis_id, analysis_unit_id=analysis_unit_id,
            mode=mode, iteration=iteration,
            question=generation.generated.question, goal=generation.generated.goal,
        ),
        analysis_id=analysis_id,
        analysis_unit_id=analysis_unit_id,
        sequence_index=sequence_index,
        mode=mode,
        iteration=iteration,
        question=generation.generated.question,
        goal=generation.generated.goal,
        context_facts=context,
        query_generation=QueryGenerationMetadata(
            llm_backend=client.backend,
            llm_model=client.model,
            attempts=generation.attempts,
            fallback_used=generation.fallback_used,
        ),
        guidance=guidance,
    )
