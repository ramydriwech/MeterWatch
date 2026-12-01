from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .adapters import KnowledgeAgentAdapters, load_default_adapters
from .context import build_agent_context, derive_goal, derive_question
from .grader import grade_evidence
from .models import AgentRunResult, EvidenceGrade, KnowledgeAgentConfig, RetrievalPlan, RetrievalStep
from .planner import (
    DEFAULT_OLLAMA_PLANNER_MODEL,
    OllamaPlanner,
    Planner,
    RuleBasedPlanner,
    GroqPlanner,
)
from .planner_guardrails import apply_plan_guardrails, source_group_for_evidence
from .semantic_memory import (
    initial_semantic_memory,
    symptom_match_details,
    update_semantic_memory,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_id(*parts: Any, prefix: str, length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]}"


def _atomic_json(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False, dir=destination.parent,
        prefix=f".{destination.name}.", suffix=".tmp",
    ) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, default=str)
        stream.flush()
        os.fsync(stream.fileno())
        temp_name = stream.name
    os.replace(temp_name, destination)


def _state_dict(value: Any) -> dict[str, Any]:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError("Unsupported AnalysisState value.")


def _output_path(payload: Mapping[str, Any]) -> str:
    for key in ("output_file", "output_path"):
        value = payload.get(key)
        if value:
            return str(value)
    raise ValueError(f"Tool payload {payload.get('tool')} has no output path.")


def _results(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    for key in ("results", "items", "evidence", "evidences"):
        value = payload.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            return [dict(row) for row in value if isinstance(row, Mapping)]
    return []




def _analysis_unit_from_state(
    state: Mapping[str, Any], analysis_unit_id: str
) -> tuple[str, Mapping[str, Any]]:
    """Resolve a unit from AnalysisState v3 (logs/non_logs).

    A v2 ``analysis_units`` fallback is retained only so the Knowledge Agent's
    historical unit tests and standalone fixtures remain usable; v3 runtime
    never writes to that legacy root.
    """
    logs = state.get("logs") if isinstance(state.get("logs"), Mapping) else {}
    non_logs = state.get("non_logs") if isinstance(state.get("non_logs"), Mapping) else {}
    in_logs = analysis_unit_id in logs
    in_non_logs = analysis_unit_id in non_logs
    if in_logs and in_non_logs:
        raise ValueError(f"Ambiguous analysis_unit_id present in logs and non_logs: {analysis_unit_id}")
    if in_logs:
        unit = logs.get(analysis_unit_id)
        if isinstance(unit, Mapping):
            return "log", unit
    if in_non_logs:
        unit = non_logs.get(analysis_unit_id)
        if isinstance(unit, Mapping):
            return "non_log", unit

    legacy = state.get("analysis_units") if isinstance(state.get("analysis_units"), Mapping) else {}
    unit = legacy.get(analysis_unit_id) if isinstance(legacy, Mapping) else None
    if isinstance(unit, Mapping):
        return "log", unit
    raise KeyError(
        f"Unknown analysis_unit_id: {analysis_unit_id}. "
        "Register it under logs or non_logs before running Knowledge_Agent."
    )


def _resolve_analysis_unit_context(
    state: Mapping[str, Any],
    *,
    analysis_unit_id: str | None,
    analysis_iteration: int | None,
    analysis_phase: str | None,
) -> tuple[str | None, int | None, str | None]:
    """Validate and resolve AnalysisState v3 per-unit routing context.

    ``seq_*`` units are resolved from ``logs`` and auxiliary units from
    ``non_logs``. The iteration defaults to the unit's current iteration, or
    to 1 when the unit has not started yet.
    """
    unit_id = str(analysis_unit_id or "").strip() or None
    if unit_id is None:
        if analysis_iteration is not None or analysis_phase is not None:
            raise ValueError("analysis_iteration/analysis_phase require analysis_unit_id")
        return None, None, None

    _, unit = _analysis_unit_from_state(state, unit_id)

    if analysis_iteration is None:
        try:
            current = int(unit.get("current_iteration") or 0)
        except (TypeError, ValueError):
            current = 0
        shared_iteration = current if current >= 1 else 1
    else:
        shared_iteration = int(analysis_iteration)
        if shared_iteration < 1:
            raise ValueError("analysis_iteration must be >= 1")

    existing_phase = None
    rows = unit.get("iterations")
    if isinstance(rows, Sequence) and not isinstance(rows, (str, bytes, bytearray)):
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            try:
                row_iteration = int(row.get("iteration") or 0)
            except (TypeError, ValueError):
                continue
            if row_iteration == shared_iteration:
                existing_phase = str(row.get("phase") or "").strip() or None
                break

    phase = str(analysis_phase or "").strip() or existing_phase
    if phase is None:
        phase = "phase1" if shared_iteration == 1 else "guided_reanalysis"
    if phase not in {"phase1", "guided_reanalysis"}:
        raise ValueError("analysis_phase must be phase1 or guided_reanalysis")
    if existing_phase and phase != existing_phase:
        raise ValueError(
            f"Analysis unit {unit_id} iteration {shared_iteration} already has phase={existing_phase!r}"
        )
    return unit_id, shared_iteration, phase


def _unit_query_builder_summary(
    state: Mapping[str, Any], analysis_unit_id: str | None, analysis_iteration: int | None
) -> dict[str, Any]:
    if not analysis_unit_id or not analysis_iteration:
        return {}
    try:
        _, unit = _analysis_unit_from_state(state, analysis_unit_id)
    except KeyError:
        return {}
    rows = unit.get("iterations")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        try:
            row_iteration = int(row.get("iteration") or 0)
        except (TypeError, ValueError):
            continue
        if row_iteration != analysis_iteration:
            continue
        rag = row.get("rag") if isinstance(row.get("rag"), Mapping) else {}
        qb = rag.get("query_builder") if isinstance(rag.get("query_builder"), Mapping) else {}
        summary = qb.get("summary") if isinstance(qb.get("summary"), Mapping) else {}
        result = dict(summary)
        # Shared Memory v3 intentionally keeps stage summaries compact. The
        # Sequence_Query_Builder question/goal live in the referenced artifact,
        # so resolve them lazily from output_ref when they are not in summary.
        if not str(result.get("question") or "").strip() or not str(result.get("goal") or "").strip():
            output_ref = str(qb.get("output_ref") or "").strip()
            if output_ref:
                try:
                    payload = json.loads(Path(output_ref).expanduser().resolve().read_text(encoding="utf-8-sig"))
                except (OSError, json.JSONDecodeError):
                    payload = {}
                if isinstance(payload, Mapping):
                    if not str(result.get("question") or "").strip() and str(payload.get("question") or "").strip():
                        result["question"] = str(payload["question"]).strip()
                    if not str(result.get("goal") or "").strip() and str(payload.get("goal") or "").strip():
                        result["goal"] = str(payload["goal"]).strip()
        return result
    return {}

def _is_primary_llm_plan(plan: RetrievalPlan) -> bool:
    return plan.planner_backend in {"ollama", "groq"}


def _evidence_key(row: Mapping[str, Any]) -> tuple[str, str]:
    return (
        str(row.get("source_type") or row.get("retrieval_tool") or "unknown").lower(),
        str(row.get("ref_id") or row.get("issue_key") or row.get("chunk_id") or hashlib.sha256(str(row).encode()).hexdigest()[:16]),
    )


def _dedupe_evidence(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    best: dict[tuple[str, str], dict[str, Any]] = {}
    for raw in rows:
        if not isinstance(raw, Mapping):
            continue
        row = dict(raw)
        key = _evidence_key(row)
        score = float(row.get("semantic_relevance", row.get("rerank_score", row.get("score", 0))) or 0)
        current = best.get(key)
        current_score = float(current.get("semantic_relevance", current.get("rerank_score", current.get("score", 0))) or 0) if current else -1
        if current is None:
            best[key] = row
        elif str(row.get("content_kind")) == "expanded_content":
            merged = {**current, **row}
            if current.get("metadata") and not row.get("metadata"):
                merged["metadata"] = current.get("metadata")
            if current.get("content") and not row.get("content"):
                merged["content"] = current.get("content")
            if current.get("retrieval_tool") and not row.get("retrieval_tool"):
                merged["retrieval_tool"] = current.get("retrieval_tool")
            merged["score"] = max(float(current.get("score", 0) or 0), float(row.get("score", 0) or 0))
            best[key] = merged
        elif score > current_score:
            best[key] = row
    return list(best.values())


def _row_issue_key(row: Mapping[str, Any]) -> str | None:
    import re
    pattern = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.IGNORECASE)
    for value in (row.get("issue_key"), row.get("ref_id"), row.get("content"), row.get("expanded_content")):
        match = pattern.search(str(value or ""))
        if match:
            return match.group(0).upper()
    return None


def _postprocess_evidence(
    rows: Sequence[Mapping[str, Any]],
    semantic_memory: Mapping[str, Any],
    *,
    top_k: int,
) -> list[dict[str, Any]]:
    request = semantic_memory.get("request_analysis") if isinstance(semantic_memory.get("request_analysis"), Mapping) else {}
    source_key = str(request.get("source_issue_key") or "").upper()
    subgoals = [row for row in semantic_memory.get("subgoals", []) if isinstance(row, Mapping)]
    exact_issue_required = any(row.get("id") == "exact_issue" and row.get("required") for row in subgoals)
    asks_similar = bool(request.get("asks_similar_incidents"))
    symptoms = list(semantic_memory.get("symptoms") or [])
    similarity_threshold = float(semantic_memory.get("similar_incident_min_similarity") or 0.22)
    min_core = int(semantic_memory.get("similar_incident_min_core_dimensions") or 2)
    identifiers = [
        *list(request.get("technical_identifiers") or []),
        *list(semantic_memory.get("confirmed_identifiers") or []),
    ]
    question_text = str(request.get("question") or "").casefold()
    negative_intent = any(
        phrase in question_text
        for phrase in ("missing", "not logged", "not generated", "not recorded", "no record", "no entry", "failed", "failure")
    )
    product_context = semantic_memory.get("product_context") if isinstance(semantic_memory.get("product_context"), Mapping) else {}
    requested_product = str(product_context.get("effective_product") or product_context.get("requested_product") or "").upper()
    requested_meter = str(request.get("effective_meter_type") or request.get("meter_type") or "").upper()
    processed: list[dict[str, Any]] = []
    for raw in _dedupe_evidence(rows):
        row = dict(raw)
        key = _row_issue_key(row)
        source_type = str(row.get("source_type") or "").lower()
        if asks_similar and source_key and key == source_key and not exact_issue_required:
            continue
        content = str(row.get("expanded_content") or row.get("content") or "")
        base = float(row.get("rerank_score", row.get("score", 0)) or 0)
        relevance = base
        matched_identifiers = []
        normalized_content = content.casefold().replace("_", " ").replace("-", " ")
        for identifier in identifiers:
            normalized = str(identifier).casefold().replace("_", " ").replace("-", " ")
            if normalized and normalized in normalized_content:
                matched_identifiers.append(str(identifier))
        if matched_identifiers:
            relevance += 0.22
            row["matched_identifiers"] = list(dict.fromkeys(matched_identifiers))
        if negative_intent:
            negative_hit = any(
                phrase in normalized_content
                for phrase in ("missing", "not logged", "not generated", "not recorded", "no record", "no entries", "failed", "failure", " nok", " ko")
            )
            if negative_hit:
                relevance += 0.08
                row["negative_intent_match"] = True
            elif any(phrase in normalized_content for phrase in ("is generated", "is logged", "successful operation")):
                relevance -= 0.03
        metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        raw_products = row.get("products", metadata.get("products", metadata.get("product", [])))
        products = raw_products if isinstance(raw_products, Sequence) and not isinstance(raw_products, (str, bytes, bytearray)) else [raw_products]
        products = {str(value).upper() for value in products if str(value or "").strip()}
        if requested_product and products:
            relevance += 0.04 if requested_product in products else -0.08
            row["product_consistent"] = requested_product in products
        raw_meters = row.get("meter_types", metadata.get("meter_types", metadata.get("meter_type", [])))
        meters = raw_meters if isinstance(raw_meters, Sequence) and not isinstance(raw_meters, (str, bytes, bytearray)) else [raw_meters]
        meters = {str(value).upper() for value in meters if str(value or "").strip()}
        if requested_meter and meters:
            relevance += 0.03 if requested_meter in meters else -0.05
            row["meter_type_consistent"] = requested_meter in meters
        if source_key and key == source_key:
            if exact_issue_required:
                relevance += 0.28
                row["evidence_role"] = "exact_source_ticket"
                row["evidence_accepted"] = True
            else:
                # Source ticket is used to derive symptoms, not returned as a similar incident.
                continue
        if asks_similar and source_type == "jira" and key != source_key:
            details = symptom_match_details(
                symptoms,
                row,
                min_similarity=similarity_threshold,
                min_core_dimensions=min_core,
            )
            similarity = float(details["score"])
            row["symptom_similarity"] = round(similarity, 6)
            row["symptom_core_dimensions"] = list(details["core_dimensions"])
            row["symptom_signature"] = details["candidate_signature"]
            row["validated_symptom_match"] = bool(details["validated"])
            row["source_issue_excluded"] = bool(not source_key or key != source_key)
            if details["validated"]:
                row["evidence_role"] = "similar_incident"
                row["evidence_accepted"] = True
                relevance += 0.55 * similarity
            else:
                row["evidence_rejected"] = True
                relevance -= 0.15
        row["semantic_relevance"] = max(0.0, min(1.0, relevance))
        processed.append(row)
    if asks_similar and any(
        row.get("validated_symptom_match")
        for row in processed
        if str(row.get("source_type") or "").lower() == "jira"
    ):
        processed = [
            row for row in processed
            if str(row.get("source_type") or "").lower() != "jira"
            or row.get("validated_symptom_match")
            or str(row.get("evidence_role") or "") == "exact_source_ticket"
        ]
    processed.sort(
        key=lambda row: (
            bool(row.get("validated_symptom_match")),
            str(row.get("evidence_role") or "") == "exact_source_ticket",
            float(row.get("semantic_relevance", 0)),
        ),
        reverse=True,
    )
    for index, row in enumerate(processed[:top_k], start=1):
        row["rank"] = index
    return processed[:top_k]


def _similarity_supporting_candidates(
    candidates: Sequence[Mapping[str, Any]],
    semantic_memory: Mapping[str, Any],
) -> list[dict[str, Any]]:
    request = semantic_memory.get("request_analysis") if isinstance(semantic_memory.get("request_analysis"), Mapping) else {}
    asks_similar = bool(request.get("asks_similar_incidents"))
    source_key = str(request.get("source_issue_key") or "").upper()
    subgoals = [row for row in semantic_memory.get("subgoals", []) if isinstance(row, Mapping)]
    exact_issue_required = any(row.get("id") == "exact_issue" and row.get("required") for row in subgoals)
    symptoms = list(semantic_memory.get("symptoms") or [])
    threshold = float(semantic_memory.get("similar_incident_min_similarity") or 0.22)
    min_core = int(semantic_memory.get("similar_incident_min_core_dimensions") or 2)
    output: list[dict[str, Any]] = []
    for raw in candidates:
        if str(raw.get("source_type") or "").lower() != "jira":
            continue
        key = _row_issue_key(raw)
        if source_key and key == source_key:
            if exact_issue_required:
                output.append(dict(raw))
            continue
        if not asks_similar:
            continue
        details = symptom_match_details(
            symptoms, raw, min_similarity=threshold, min_core_dimensions=min_core
        )
        if details["validated"]:
            row = dict(raw)
            row["symptom_similarity"] = round(float(details["score"]), 6)
            row["validated_symptom_match"] = True
            output.append(row)
    return output


def _restore_expanded_context(
    rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Preserve expanded evidence fields after an external reranker returns a lean row."""
    context_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    context_by_ref: dict[str, dict[str, Any]] = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        row = dict(candidate)
        if row.get("expanded_content") or str(row.get("content_kind") or "").lower() == "expanded_content":
            context_by_key[_evidence_key(row)] = row
            ref = str(row.get("ref_id") or row.get("issue_key") or row.get("chunk_id") or "").strip()
            if ref:
                context_by_ref[ref] = row
    restored: list[dict[str, Any]] = []
    for raw in rows:
        row = dict(raw)
        context = context_by_key.get(_evidence_key(row))
        if context is None:
            ref = str(row.get("ref_id") or row.get("issue_key") or row.get("chunk_id") or "").strip()
            context = context_by_ref.get(ref) if ref else None
        if context:
            if context.get("expanded_content"):
                row["expanded_content"] = context.get("expanded_content")
                row["content_kind"] = "expanded_content"
            for key in ("context_document_count", "context_strategy", "anchor_found"):
                if context.get(key) is not None:
                    row[key] = context.get(key)
            if context.get("metadata") and not row.get("metadata"):
                row["metadata"] = context.get("metadata")
            if context.get("content") and not row.get("content"):
                row["content"] = context.get("content")
        restored.append(row)
    return restored


def _step_source(step: RetrievalStep) -> str:
    return "faiss" if step.tool == "Search_FAISS" else "jira"


def _attempt_key(
    tool: str,
    mode: str,
    query: str,
    metadata_filters: Mapping[str, Any] | None = None,
) -> tuple[str, str, str, str]:
    filters = json.dumps(dict(metadata_filters or {}), ensure_ascii=False, sort_keys=True, default=str)
    return (
        str(tool),
        str(mode).lower(),
        re.sub(r"\s+", " ", str(query).strip().casefold()),
        filters,
    )


def _similarity_query(semantic_memory: Mapping[str, Any]) -> str:
    symptoms = [str(value).strip() for value in semantic_memory.get("symptoms", []) if str(value).strip()]
    signature = semantic_memory.get("symptom_signature") if isinstance(semantic_memory.get("symptom_signature"), Mapping) else {}
    structured: list[str] = []
    labels = {
        "power_failure_event_log": "power failure event log",
        "power_failure_log_entry": "missing record in power failure event log",
        "power_failure_event": "power failure event missing",
        "missing_record": "record or entry missing",
        "counter_not_incremented": "long power failure counter not incremented",
        "after_power_cycle": "after power down and power up",
        "after_restart": "after restart",
        "standard_events_present": "standard events present but target log missing",
    }
    for field in ("targets", "logs", "outcomes", "contexts", "qualifiers"):
        for value in signature.get(field, []) if isinstance(signature.get(field), Sequence) else []:
            label = labels.get(str(value))
            if label and label not in structured:
                structured.append(label)
    values = [*structured, *symptoms]
    compact: list[str] = []
    for value in values:
        if value and value.casefold() not in {item.casefold() for item in compact}:
            compact.append(value)
    return " ; ".join(compact[:6])


def _prune_plan_with_semantic_memory(
    plan: RetrievalPlan,
    semantic_memory: Mapping[str, Any],
) -> RetrievalPlan:
    """Deterministically remove completed work and exact duplicate searches.

    The LLM may still propose a broad plan, but completed subgoals and successful
    identical attempts are not executed again. When pruning removes every step for
    a still-pending source, a compact symptom-driven replacement step is created.
    """
    if not isinstance(semantic_memory, Mapping) or not plan.steps:
        return plan
    guarded = plan.model_copy(deep=True)
    request = semantic_memory.get("request_analysis") if isinstance(semantic_memory.get("request_analysis"), Mapping) else {}
    source_key = str(request.get("source_issue_key") or "").upper()
    exact_only = bool(request.get("exact_issue_lookup_only"))
    source_ticket = semantic_memory.get("source_ticket") if isinstance(semantic_memory.get("source_ticket"), Mapping) else None
    exact_status = (semantic_memory.get("exact_lookup_status") or {}).get(source_key, {}).get("status") if source_key else None

    # Exact verification and source-ticket hydration are deterministic phases. The LLM
    # cannot run broad/similar searches until the exact ticket has been resolved.
    if source_key and (exact_only or (request.get("asks_similar_incidents") and not source_ticket and exact_status != "not_found")):
        exact_steps = [
            step for step in guarded.steps
            if step.tool == "Search_Jira" and step.mode == "exact" and step.query.strip().upper() == source_key
        ]
        if not exact_steps and exact_status != "not_found":
            exact_steps = [RetrievalStep(
                step_id=_stable_id(guarded.plan_id, guarded.iteration, "source-ticket", source_key, prefix="step", length=12),
                tool="Search_Jira", query=source_key, mode="exact", top_k=1, metadata_filters={},
                reason="Resolve the exact source Jira issue before any broad or similarity retrieval.",
            )]
        guarded.steps = exact_steps[:1]
        guarded.required_sources = ["jira"] if guarded.steps else []
        guarded.notes.append("v3.1.1 staged retrieval: exact source ticket is resolved before similarity search.")
        return guarded

    subgoals = [dict(row) for row in semantic_memory.get("subgoals", []) if isinstance(row, Mapping)]
    required_subgoals = [row for row in subgoals if row.get("required")]
    pending_sources = {
        str(row.get("source") or "").lower()
        for row in required_subgoals
        if str(row.get("status") or "pending") != "completed"
    }
    all_required_sources = {str(row.get("source") or "").lower() for row in required_subgoals}
    attempts = {
        _attempt_key(
            str(row.get("tool") or ""),
            str(row.get("mode") or ""),
            str(row.get("query") or ""),
            row.get("metadata_filters") if isinstance(row.get("metadata_filters"), Mapping) else {},
        )
        for row in semantic_memory.get("attempts_summary", [])
        if isinstance(row, Mapping) and int(row.get("result_count") or 0) > 0
    }
    kept: list[RetrievalStep] = []
    removed_completed: list[str] = []
    removed_duplicate: list[str] = []
    for step in guarded.steps:
        source = _step_source(step)
        if all_required_sources and source not in pending_sources:
            removed_completed.append(step.step_id)
            continue
        if guarded.iteration > 1 and _attempt_key(step.tool, step.mode, step.query, step.metadata_filters) in attempts:
            removed_duplicate.append(step.step_id)
            continue
        if request.get("asks_similar_incidents") and source_ticket and step.tool == "Search_Jira" and step.mode != "exact":
            query = _similarity_query(semantic_memory)
            if query:
                step = step.model_copy(deep=True)
                step.query = query
                step.mode = "text"
                step.metadata_filters.pop("issue_key", None)
                step.reason = "Find distinct Jira incidents using the structured symptoms extracted from the source ticket."
        kept.append(step)

    present_sources = {_step_source(step) for step in kept}
    symptoms = [str(value) for value in semantic_memory.get("symptoms", []) if str(value).strip()]
    effective_meter = str(request.get("effective_meter_type") or "").strip()
    for source in sorted(pending_sources - present_sources):
        if not symptoms:
            continue
        query = _similarity_query(semantic_memory) if source == "jira" and request.get("asks_similar_incidents") else "; ".join(symptoms[:3])
        if source == "jira":
            step = RetrievalStep(
                step_id=_stable_id(guarded.plan_id, guarded.iteration, source, query, prefix="step", length=12),
                tool="Search_Jira",
                query=query,
                mode="text",
                top_k=max((item.top_k for item in guarded.steps if item.tool == "Search_Jira"), default=8),
                metadata_filters={"meter_type": effective_meter} if effective_meter else {},
                reason="Semantic-memory refinement for the still-pending incident subgoal.",
            )
        else:
            step = RetrievalStep(
                step_id=_stable_id(guarded.plan_id, guarded.iteration, source, query, prefix="step", length=12),
                tool="Search_FAISS",
                query=query,
                mode="hybrid",
                top_k=max((item.top_k for item in guarded.steps if item.tool == "Search_FAISS"), default=8),
                metadata_filters={"meter_type": effective_meter} if effective_meter else {},
                reason="Semantic-memory refinement for the still-pending product-behavior subgoal.",
            )
        kept.append(step)
        guarded.notes.append(f"Semantic memory added a refined {source} step for a pending subgoal.")

    if removed_completed:
        guarded.notes.append(f"Semantic memory pruned {len(removed_completed)} step(s) for completed subgoals.")
    if removed_duplicate:
        guarded.notes.append(f"Semantic memory pruned {len(removed_duplicate)} successful duplicate search step(s).")
    guarded.steps = kept
    if required_subgoals:
        guarded.required_sources = sorted(pending_sources)
    return guarded


class KnowledgeAgentRuntime:
    def __init__(
        self,
        *,
        config: KnowledgeAgentConfig,
        adapters: KnowledgeAgentAdapters | None = None,
        planner: Planner | None = None,
    ) -> None:
        self.config = config
        self.adapters = adapters or load_default_adapters()
        if planner is not None:
            self.planner = planner
        elif config.planner_backend == "ollama":
            fallback = RuleBasedPlanner() if config.planner_fallback_to_rules else None
            self.planner = OllamaPlanner(
                model=str(config.planner_model or DEFAULT_OLLAMA_PLANNER_MODEL),
                base_url=config.ollama_host,
                timeout=config.planner_timeout,
                fallback=fallback,
            )
        elif config.planner_backend == "groq":
            fallback = RuleBasedPlanner() if config.planner_fallback_to_rules else None
            self.planner = GroqPlanner(
                model=config.planner_model,
                timeout=config.planner_timeout,
                fallback=fallback,
            )
        else:
            self.planner = RuleBasedPlanner()
        self.rule_planner = RuleBasedPlanner()

    def _load(self, analysis_id: str) -> dict[str, Any]:
        return _state_dict(self.adapters.get_state(
            analysis_id=analysis_id,
            output_root=self.config.output_root,
        ))

    def _build_context(
        self,
        graph_state: Mapping[str, Any],
        *,
        iteration: int,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        persistent = self._load(str(graph_state["analysis_id"]))
        context = build_agent_context(
            persistent,
            question=str(graph_state["question"]),
            goal=str(graph_state["goal"]),
            iteration=iteration,
            previous_grade=graph_state.get("previous_grade"),
            previous_attempts=graph_state.get("tool_outputs"),
            semantic_memory=graph_state.get("semantic_memory"),
        )
        return persistent, context

    def _guard_plan(
        self,
        plan: RetrievalPlan,
        context: Mapping[str, Any],
        force_sources: Sequence[str] | None,
    ) -> RetrievalPlan:
        if not self.config.enable_plan_guardrails:
            return plan
        return apply_plan_guardrails(
            plan,
            context,
            faiss_top_k=self.config.faiss_top_k,
            jira_top_k=self.config.jira_top_k,
            force_sources=force_sources,
            faiss_allowed_filters=self.config.faiss_allowed_metadata_filters,
            jira_allowed_filters=self.config.jira_allowed_metadata_filters,
        )

    def initialize_graph_state(
        self,
        *,
        analysis_id: str,
        question: str | None,
        goal: str | None,
        force_sources: Sequence[str] | None,
        analysis_unit_id: str | None = None,
        analysis_iteration: int | None = None,
        analysis_phase: str | None = None,
    ) -> dict[str, Any]:
        state = self._load(analysis_id)
        unit_id, shared_iteration, shared_phase = _resolve_analysis_unit_context(
            state,
            analysis_unit_id=analysis_unit_id,
            analysis_iteration=analysis_iteration,
            analysis_phase=analysis_phase,
        )
        qb_summary = _unit_query_builder_summary(state, unit_id, shared_iteration)
        inherited_question = str(qb_summary.get("question") or "").strip() or None
        inherited_goal = str(qb_summary.get("goal") or "").strip() or None
        resolved_question = derive_question(state, question or inherited_question)
        resolved_goal = derive_goal(state, goal or inherited_goal, resolved_question)
        max_iterations = int(
            (state.get("knowledge_agent") or {}).get("max_iterations")
            or self.config.max_iterations
        )
        max_iterations = max(1, min(max_iterations, self.config.max_iterations))
        run_id = _stable_id(analysis_id, unit_id, shared_iteration, resolved_question, _utc_now(), prefix="knowledge")
        semantic_memory = initial_semantic_memory(
            question=resolved_question,
            goal=resolved_goal,
            state=state,
            force_sources=force_sources,
            similar_incident_min_similarity=self.config.similar_incident_min_similarity,
            similar_incident_min_core_dimensions=self.config.similar_incident_min_core_dimensions,
            max_facts=self.config.semantic_memory_max_facts,
            max_symptoms=self.config.semantic_memory_max_symptoms,
        ) if self.config.enable_semantic_memory else {}
        return {
            "analysis_id": analysis_id,
            "analysis_unit_id": unit_id,
            "analysis_iteration": shared_iteration,
            "analysis_phase": shared_phase,
            "question": resolved_question,
            "goal": resolved_goal,
            "run_id": run_id,
            "iteration": 0,
            "max_iterations": max_iterations,
            "force_sources": list(force_sources or []),
            "plans": [],
            "tool_outputs": [],
            "warnings": [],
            "previous_grade": None,
            "evidence_sufficient": False,
            "rescue_count": 0,
            "semantic_memory": semantic_memory,
            "evidence_history": [],
            "accepted_evidence": [],
            "clarification_required": bool(semantic_memory.get("clarification_required")),
        }

    def plan_node(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        iteration = int(graph_state.get("iteration") or 0) + 1
        persistent, context = self._build_context(graph_state, iteration=iteration)
        semantic_memory = graph_state.get("semantic_memory") if isinstance(graph_state.get("semantic_memory"), Mapping) else {}
        if semantic_memory.get("clarification_required"):
            plan = RetrievalPlan(
                plan_id=_stable_id(graph_state.get("run_id"), iteration, "clarification", prefix="plan"),
                iteration=iteration,
                goal=str(graph_state["goal"]),
                question=str(graph_state["question"]),
                strategy="request_clarification_before_retrieval",
                planner_backend="preflight_guardrail",
                steps=[],
                expand_top_n=self.config.expand_top_n,
                rerank_top_k=self.config.rerank_top_k,
                notes=["Retrieval was deferred because the target event and execution context are ambiguous."],
                required_sources=[],
            )
        else:
            plan = self.planner.create_plan(
                context,
                faiss_top_k=self.config.faiss_top_k,
                jira_top_k=self.config.jira_top_k,
                expand_top_n=self.config.expand_top_n,
                rerank_top_k=self.config.rerank_top_k,
                force_sources=graph_state.get("force_sources"),
            )
            plan = self._guard_plan(plan, context, graph_state.get("force_sources"))
            plan = _prune_plan_with_semantic_memory(plan, semantic_memory)
        plans = [*graph_state.get("plans", []), plan.model_dump(mode="json")]
        warnings = list(graph_state.get("warnings", []))
        warnings.extend(f"Plan guardrail: {action}" for action in plan.guardrail_actions)
        return {
            **dict(graph_state),
            "iteration": iteration,
            "current_plan": plan.model_dump(mode="json"),
            "plans": plans,
            "warnings": list(dict.fromkeys(warnings)),
        }

    def _invoke_retrieval_step(
        self,
        *,
        analysis_id: str,
        product: str,
        step: Any,
        metadata_filters: Mapping[str, Any],
        output_file: Path,
    ) -> tuple[dict[str, Any], str, list[str]]:
        """Invoke one retrieval tool call and report its effective mode."""
        warnings: list[str] = []
        effective_mode = str(step.mode)
        if step.tool == "Search_FAISS":
            payload = self.adapters.search_faiss(
                analysis_id=analysis_id,
                product=product,
                query=step.query,
                search_mode=step.mode,
                knowledge_base_root=self.config.knowledge_base_root,
                output_root=self.config.output_root,
                top_k=step.top_k,
                metadata_filters=dict(metadata_filters),
                output_file=output_file,
                overwrite=False,
            )
            return payload, effective_mode, warnings

        jira_kwargs = {
            "analysis_id": analysis_id,
            "query": step.query,
            "search_mode": step.mode,
            "jira_data_dir": self.config.jira_data_dir,
            "output_root": self.config.output_root,
            "top_k": step.top_k,
            "metadata_filters": dict(metadata_filters),
            "semantic_model_path": self.config.jira_semantic_model_path,
            "semantic_cache_root": self.config.jira_semantic_cache_root,
            "output_file": output_file,
            "overwrite": False,
        }
        try:
            payload = self.adapters.search_jira(**jira_kwargs)
        except (ValueError, RuntimeError, OSError) as exc:
            if step.mode != "semantic" or not self.config.jira_semantic_fallback_to_text:
                raise
            fallback_output = output_file.with_name(f"{output_file.stem}_text_fallback.json")
            jira_kwargs.update({"search_mode": "text", "output_file": fallback_output})
            payload = self.adapters.search_jira(**jira_kwargs)
            effective_mode = "text"
            warnings.append(
                "Search_Jira semantic mode failed and text fallback was used: "
                f"{type(exc).__name__}: {exc}"
            )
        return payload, effective_mode, warnings

    def _execute_plan_steps(
        self,
        graph_state: Mapping[str, Any],
        plan: RetrievalPlan,
        *,
        tag: str,
        only_sources: set[str] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        analysis_id = str(graph_state["analysis_id"])
        persistent = self._load(analysis_id)
        product = str((persistent.get("request") or {}).get("product") or "").strip().lower()
        selected_steps = [
            step for step in plan.steps
            if not only_sources
            or ("faiss" if step.tool == "Search_FAISS" else "jira") in only_sources
        ]
        if any(step.tool == "Search_FAISS" for step in selected_steps) and not product:
            raise ValueError("AnalysisState.request.product is required for Search_FAISS.")
        output_dir = Path(self.config.output_root).resolve() / analysis_id / "rag" / "retrieval"
        raw_evidence: list[dict[str, Any]] = []
        outputs: list[dict[str, Any]] = []
        warnings: list[str] = []

        for index, step in enumerate(selected_steps, start=1):
            source_suffix = "faiss" if step.tool == "Search_FAISS" else "jira"
            unique = f"agent_{graph_state['run_id']}_i{plan.iteration}_{tag}_s{index}"
            output_file = output_dir / f"{unique}_{source_suffix}.json"
            filters = dict(step.metadata_filters or {})
            payload, effective_mode, call_warnings = self._invoke_retrieval_step(
                analysis_id=analysis_id,
                product=product,
                step=step,
                metadata_filters=filters,
                output_file=output_file,
            )
            warnings.extend(call_warnings)
            rows = _results(payload)
            for row in rows:
                row.setdefault("retrieval_tool", step.tool)
                row.setdefault("retrieval_mode", effective_mode)
                row.setdefault("retrieval_query", step.query)
                row.setdefault("retrieval_plan_id", plan.plan_id)
                row.setdefault("retrieval_planner_backend", plan.planner_backend)
                row.setdefault("retrieval_metadata_filters", filters)
            raw_evidence.extend(rows)

            primary_output = {
                "tool": step.tool,
                "step_id": step.step_id,
                "iteration": plan.iteration,
                "query": step.query,
                "mode": step.mode,
                "effective_mode": effective_mode,
                "metadata_filters": filters,
                "result_count": len(rows),
                "output_path": _output_path(payload),
                "plan_id": plan.plan_id,
                "planner_backend": plan.planner_backend,
                "rescue_reason": plan.rescue_reason,
                "retry_type": None,
            }

            if not rows and filters and self.config.unfiltered_retry_on_zero:
                retry_output_file = output_dir / f"{unique}_{source_suffix}_unfiltered_retry.json"
                retry_payload, retry_effective_mode, retry_warnings = self._invoke_retrieval_step(
                    analysis_id=analysis_id,
                    product=product,
                    step=step,
                    metadata_filters={},
                    output_file=retry_output_file,
                )
                warnings.extend(retry_warnings)
                retry_rows = _results(retry_payload)
                for row in retry_rows:
                    row.setdefault("retrieval_tool", step.tool)
                    row.setdefault("retrieval_mode", retry_effective_mode)
                    row.setdefault("retrieval_query", step.query)
                    row.setdefault("retrieval_plan_id", plan.plan_id)
                    row.setdefault("retrieval_planner_backend", plan.planner_backend)
                    row.setdefault("retrieval_metadata_filters", {})
                    row.setdefault("retrieval_retry_type", "filtered_zero_retry_unfiltered")
                raw_evidence.extend(retry_rows)
                primary_output["unfiltered_retry_triggered"] = True
                primary_output["unfiltered_retry_result_count"] = len(retry_rows)
                outputs.append(primary_output)
                outputs.append({
                    "tool": step.tool,
                    "step_id": step.step_id,
                    "iteration": plan.iteration,
                    "query": step.query,
                    "mode": step.mode,
                    "effective_mode": retry_effective_mode,
                    "metadata_filters": {},
                    "original_metadata_filters": filters,
                    "result_count": len(retry_rows),
                    "output_path": _output_path(retry_payload),
                    "plan_id": plan.plan_id,
                    "planner_backend": plan.planner_backend,
                    "rescue_reason": plan.rescue_reason,
                    "retry_type": "filtered_zero_retry_unfiltered",
                    "retry_of_step_id": step.step_id,
                })
                warnings.append(
                    f"{step.tool} returned zero results with metadata filters; "
                    f"the same {step.mode} query was retried without filters and returned {len(retry_rows)} result(s)."
                )
            else:
                outputs.append(primary_output)

        return raw_evidence, outputs, warnings

    def _make_rule_rescue_plan(
        self,
        graph_state: Mapping[str, Any],
        original_plan: RetrievalPlan,
        *,
        reason: str,
        only_sources: set[str] | None = None,
    ) -> RetrievalPlan | None:
        _, context = self._build_context(graph_state, iteration=original_plan.iteration)
        rescue = self.rule_planner.create_plan(
            context,
            faiss_top_k=self.config.faiss_top_k,
            jira_top_k=self.config.jira_top_k,
            expand_top_n=self.config.expand_top_n,
            rerank_top_k=self.config.rerank_top_k,
            force_sources=graph_state.get("force_sources"),
        )
        rescue = self._guard_plan(rescue, context, graph_state.get("force_sources"))
        if only_sources:
            rescue.steps = [
                step for step in rescue.steps
                if ("faiss" if step.tool == "Search_FAISS" else "jira") in only_sources
            ]
        if not rescue.steps:
            return None
        backend = f"{original_plan.planner_backend}_{reason}_rules"
        rescue.planner_backend = backend
        rescue.strategy = f"{reason}_rescue"
        rescue.rescue_of_plan_id = original_plan.plan_id
        rescue.rescue_reason = reason
        rescue.required_sources = list(original_plan.required_sources)
        rescue.plan_id = _stable_id(
            original_plan.plan_id,
            reason,
            json.dumps([step.model_dump(mode="json") for step in rescue.steps], sort_keys=True),
            prefix="plan",
        )
        rescue.notes.append(f"Deterministic RuleBasedPlanner rescue executed because: {reason}.")
        return rescue

    def _record_rescue_plan(
        self,
        graph_state: Mapping[str, Any],
        rescue_plan: RetrievalPlan,
    ) -> tuple[list[dict[str, Any]], int]:
        plans = [*graph_state.get("plans", []), rescue_plan.model_dump(mode="json")]
        return plans, int(graph_state.get("rescue_count") or 0) + 1

    def retrieve_node(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        plan = RetrievalPlan.model_validate(graph_state["current_plan"])
        if graph_state.get("clarification_required") or not plan.steps:
            return {
                **dict(graph_state),
                "raw_evidence": [],
                "tool_outputs": list(graph_state.get("tool_outputs", [])),
                "evidence_history": list(graph_state.get("evidence_history", [])),
            }

        previous_outputs = list(graph_state.get("tool_outputs", []))
        rows, additions, warnings = self._execute_plan_steps(graph_state, plan, tag="main")
        tool_outputs = [*previous_outputs, *additions]
        plans = list(graph_state.get("plans", []))
        rescue_count = int(graph_state.get("rescue_count") or 0)

        request_analysis = (graph_state.get("semantic_memory") or {}).get("request_analysis", {}) if isinstance(graph_state.get("semantic_memory"), Mapping) else {}
        exact_only_not_found = bool(
            request_analysis.get("exact_issue_lookup_only")
            and any(
                row.get("tool") == "Search_Jira"
                and str(row.get("mode") or "").lower() == "exact"
                and int(row.get("result_count") or 0) == 0
                for row in additions
            )
        )

        if _is_primary_llm_plan(plan) and not rows and self.config.zero_result_rescue_to_rules and not exact_only_not_found:
            rescue = self._make_rule_rescue_plan(graph_state, plan, reason="zero_result_rescue")
            if rescue is not None:
                rescue_rows, rescue_outputs, rescue_warnings = self._execute_plan_steps(
                    graph_state, rescue, tag="zero_rescue"
                )
                rows.extend(rescue_rows)
                tool_outputs.extend(rescue_outputs)
                warnings.extend(rescue_warnings)
                plans, rescue_count = self._record_rescue_plan(
                    {**dict(graph_state), "plans": plans, "rescue_count": rescue_count}, rescue
                )
                warnings.append(
                    f"{plan.planner_backend} returned zero evidence; RuleBasedPlanner rescue was executed."
                )

        required = set(plan.required_sources)
        present = {source_group_for_evidence(row) for row in rows}
        missing = required - present
        if _is_primary_llm_plan(plan) and missing and self.config.missing_source_rescue_to_rules and not exact_only_not_found:
            rescue = self._make_rule_rescue_plan(
                graph_state,
                plan,
                reason="missing_source_rescue",
                only_sources=missing,
            )
            if rescue is not None:
                rescue_rows, rescue_outputs, rescue_warnings = self._execute_plan_steps(
                    graph_state,
                    rescue,
                    tag="source_rescue",
                    only_sources=missing,
                )
                rows.extend(rescue_rows)
                tool_outputs.extend(rescue_outputs)
                warnings.extend(rescue_warnings)
                plans, rescue_count = self._record_rescue_plan(
                    {**dict(graph_state), "plans": plans, "rescue_count": rescue_count}, rescue
                )
                warnings.append(
                    "Required source rescue was executed for: " + ", ".join(sorted(missing)) + "."
                )

        if self.config.accumulate_evidence_across_iterations:
            evidence_history = _dedupe_evidence([*graph_state.get("evidence_history", []), *rows])
        else:
            evidence_history = _dedupe_evidence(rows)
        new_outputs = tool_outputs[len(previous_outputs):]
        semantic_memory = update_semantic_memory(
            graph_state.get("semantic_memory", {}),
            tool_outputs=new_outputs,
            evidence=evidence_history,
            iteration=int(graph_state.get("iteration") or 0),
            classify_evidence=False,
            evaluate_subgoals=False,
        ) if self.config.enable_semantic_memory else {}
        return {
            **dict(graph_state),
            "raw_evidence": rows,
            "tool_outputs": tool_outputs,
            "plans": plans,
            "rescue_count": rescue_count,
            "warnings": list(dict.fromkeys([*graph_state.get("warnings", []), *warnings])),
            "semantic_memory": semantic_memory,
            "evidence_history": evidence_history,
        }

    def expand_node(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        plan = RetrievalPlan.model_validate(graph_state["current_plan"])
        analysis_id = str(graph_state["analysis_id"])
        persistent = self._load(analysis_id)
        product = str((persistent.get("request") or {}).get("product") or "").strip().lower()
        rows = list(graph_state.get("raw_evidence", []))
        selected = rows[: plan.expand_top_n]
        if not selected:
            return {**dict(graph_state), "expanded_evidence": [], "expansion_payload": None}
        output_file = (
            Path(self.config.output_root).resolve() / analysis_id / "rag" / "retrieval"
            / f"agent_{graph_state['run_id']}_i{plan.iteration}_context.json"
        )
        payload = self.adapters.expand_evidence_context(
            analysis_id=analysis_id,
            product=product,
            evidence=selected,
            knowledge_base_root=self.config.knowledge_base_root,
            jira_data_dir=self.config.jira_data_dir,
            output_root=self.config.output_root,
            output_path=output_file,
            before=self.config.before,
            after=self.config.after,
            overwrite=False,
        )
        tool_outputs = [*graph_state.get("tool_outputs", []), {
            "tool": "Expand_Evidence_Context",
            "result_count": len(_results(payload)),
            "output_path": _output_path(payload),
        }]
        return {
            **dict(graph_state),
            "expanded_evidence": _results(payload),
            "expansion_payload": payload,
            "tool_outputs": tool_outputs,
        }

    def rerank_node(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        plan = RetrievalPlan.model_validate(graph_state["current_plan"])
        if graph_state.get("clarification_required"):
            return {**dict(graph_state), "reranked_evidence": [], "rerank_payload": None}
        analysis_id = str(graph_state["analysis_id"])
        persistent = self._load(analysis_id)
        product = str((persistent.get("request") or {}).get("product") or "").strip().lower()
        base_candidates = graph_state.get("evidence_history", []) if self.config.accumulate_evidence_across_iterations else graph_state.get("raw_evidence", [])
        candidates = _dedupe_evidence([*base_candidates, *graph_state.get("expanded_evidence", [])])
        if not candidates:
            semantic_memory = update_semantic_memory(
                graph_state.get("semantic_memory", {}),
                evidence=[],
                iteration=int(graph_state.get("iteration") or 0),
            ) if self.config.enable_semantic_memory else {}
            return {
                **dict(graph_state),
                "reranked_evidence": [],
                "rerank_payload": None,
                "semantic_memory": semantic_memory,
            }
        output_file = (
            Path(self.config.output_root).resolve() / analysis_id / "rag" / "retrieval"
            / f"agent_{graph_state['run_id']}_i{plan.iteration}_rerank.json"
        )
        payload = self.adapters.rerank_evidence(
            analysis_id=analysis_id,
            product=product,
            query=str(graph_state["question"]),
            evidence=candidates,
            rerank_mode=self.config.rerank_mode,
            top_k=max(plan.rerank_top_k, min(30, len(candidates))),
            max_per_source=self.config.max_per_source,
            cross_encoder_model=self.config.cross_encoder_model,
            output_root=self.config.output_root,
            output_file=output_file,
            overwrite=False,
        )
        pre_memory = update_semantic_memory(
            graph_state.get("semantic_memory", {}),
            evidence=candidates,
            iteration=int(graph_state.get("iteration") or 0),
            classify_evidence=False,
            evaluate_subgoals=False,
        ) if self.config.enable_semantic_memory else {}
        raw_rows = _restore_expanded_context(_results(payload), candidates)
        supporting = _similarity_supporting_candidates(candidates, pre_memory)
        raw_rows = _dedupe_evidence([*raw_rows, *supporting])
        rows = _postprocess_evidence(raw_rows, pre_memory, top_k=plan.rerank_top_k)
        accepted = _dedupe_evidence([*graph_state.get("accepted_evidence", []), *rows])
        accepted = _postprocess_evidence(accepted, pre_memory, top_k=plan.rerank_top_k)
        semantic_memory = update_semantic_memory(
            pre_memory,
            evidence=accepted,
            iteration=int(graph_state.get("iteration") or 0),
            classify_evidence=True,
            evaluate_subgoals=True,
        ) if self.config.enable_semantic_memory else {}
        tool_outputs = [*graph_state.get("tool_outputs", []), {
            "tool": "Rerank_Evidence",
            "result_count": len(rows),
            "output_path": _output_path(payload),
        }]
        return {
            **dict(graph_state),
            "reranked_evidence": accepted,
            "rerank_payload": payload,
            "tool_outputs": tool_outputs,
            "semantic_memory": semantic_memory,
            "accepted_evidence": accepted,
        }

    def grade_node(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        plan = RetrievalPlan.model_validate(graph_state["current_plan"])
        semantic_memory = graph_state.get("semantic_memory") if isinstance(graph_state.get("semantic_memory"), Mapping) else {}
        request_analysis = semantic_memory.get("request_analysis") if isinstance(semantic_memory.get("request_analysis"), Mapping) else {}
        required_sources = list(dict.fromkeys([
            *plan.required_sources,
            *[str(value) for value in request_analysis.get("required_sources", []) if str(value).strip()],
        ]))
        grade = grade_evidence(
            query=str(graph_state["question"]),
            results=graph_state.get("reranked_evidence", []),
            config=self.config,
            required_sources=required_sources,
            semantic_memory=semantic_memory,
        )
        return {
            **dict(graph_state),
            "previous_grade": grade.model_dump(mode="json"),
            "final_grade": grade.model_dump(mode="json"),
            "evidence_sufficient": grade.sufficient,
            "clarification_required": grade.clarification_required,
        }

    @staticmethod
    def should_continue(graph_state: Mapping[str, Any]) -> bool:
        if bool(graph_state.get("evidence_sufficient")) or bool(graph_state.get("clarification_required")):
            return False
        memory = graph_state.get("semantic_memory") if isinstance(graph_state.get("semantic_memory"), Mapping) else {}
        product_context = memory.get("product_context") if isinstance(memory.get("product_context"), Mapping) else {}
        if product_context.get("conflict"):
            return False
        request = memory.get("request_analysis") if isinstance(memory.get("request_analysis"), Mapping) else {}
        confirmed_keys = {str(value).upper() for value in request.get("confirmed_issue_keys", [])}
        candidate_keys = {str(value).upper() for value in request.get("candidate_issue_keys", [])}
        statuses = memory.get("exact_lookup_status") if isinstance(memory.get("exact_lookup_status"), Mapping) else {}
        exact_confirmed_not_found = any(
            str(statuses.get(key, {}).get("status")) == "not_found" for key in confirmed_keys
        )
        has_other_pending = any(
            isinstance(row, Mapping)
            and row.get("required")
            and row.get("id") != "exact_issue"
            and str(row.get("status") or "pending") != "completed"
            for row in memory.get("subgoals", [])
        )
        if exact_confirmed_not_found and not candidate_keys and not has_other_pending:
            return False
        return int(graph_state.get("iteration") or 0) < int(graph_state.get("max_iterations") or 1)

    def finish(self, graph_state: Mapping[str, Any]) -> dict[str, Any]:
        analysis_id = str(graph_state["analysis_id"])
        sufficient = bool(graph_state.get("evidence_sufficient"))
        selected = [dict(row) for row in graph_state.get("accepted_evidence", graph_state.get("reranked_evidence", []))]
        semantic_memory = graph_state.get("semantic_memory") if isinstance(graph_state.get("semantic_memory"), Mapping) else {}
        final_grade = EvidenceGrade.model_validate(graph_state["final_grade"]) if graph_state.get("final_grade") else None
        status = "success" if sufficient else "partial"
        output = (
            Path(self.config.output_root).resolve() / analysis_id / "knowledge_agent"
            / f"knowledge_agent_{graph_state['run_id']}.json"
        )
        result = AgentRunResult(
            status=status,
            analysis_id=analysis_id,
            analysis_unit_id=str(graph_state.get("analysis_unit_id") or "").strip() or None,
            iteration=(int(graph_state["analysis_iteration"]) if graph_state.get("analysis_iteration") is not None else None),
            phase=str(graph_state.get("analysis_phase") or "").strip() or None,
            question=str(graph_state.get("question") or "").strip() or None,
            goal=str(graph_state.get("goal") or "").strip() or None,
            run_id=str(graph_state["run_id"]),
            planner_backend=self.config.planner_backend,
            planner_model=getattr(self.planner, "model", None),
            effective_planner_backends=list(dict.fromkeys(
                str(row.get("planner_backend") or "")
                for row in graph_state.get("plans", [])
                if isinstance(row, Mapping) and row.get("planner_backend")
            )),
            iterations=int(graph_state.get("iteration") or 0),
            evidence_sufficient=sufficient,
            final_grade=final_grade,
            plans=[RetrievalPlan.model_validate(row) for row in graph_state.get("plans", [])],
            tool_outputs=list(graph_state.get("tool_outputs", [])),
            selected_evidence=selected,
            output_file=str(output),
            warnings=list(graph_state.get("warnings", [])),
            rescue_count=int(graph_state.get("rescue_count") or 0),
            unfiltered_retry_count=sum(
                1 for row in graph_state.get("tool_outputs", [])
                if isinstance(row, Mapping)
                and row.get("retry_type") == "filtered_zero_retry_unfiltered"
            ),
            semantic_memory=semantic_memory,
            evidence_history_count=len(graph_state.get("evidence_history", [])),
            clarification_required=bool(graph_state.get("clarification_required")),
            retrieval_diagnostics={
                "knowledge_agent_iterations": int(graph_state.get("iteration") or 0),
                "tool_output_count": len(graph_state.get("tool_outputs", [])),
                "search_output_count": sum(
                    1 for row in graph_state.get("tool_outputs", [])
                    if isinstance(row, Mapping) and str(row.get("tool") or "").startswith("Search_")
                ),
                "selected_evidence_count": len(selected),
                "evidence_history_count": len(graph_state.get("evidence_history", [])),
                "rescue_count": int(graph_state.get("rescue_count") or 0),
                "unfiltered_retry_count": sum(
                    1 for row in graph_state.get("tool_outputs", [])
                    if isinstance(row, Mapping) and row.get("retry_type") == "filtered_zero_retry_unfiltered"
                ),
            },
        )
        _atomic_json(output, result.model_dump(mode="json"), self.config.overwrite_agent_output)
        return {**dict(graph_state), "agent_result": result.model_dump(mode="json"), "output_file": str(output)}

    def fail(self, graph_state: Mapping[str, Any], exc: Exception) -> dict[str, Any]:
        analysis_id = str(graph_state.get("analysis_id") or "")
        failure_output_ref: str | None = None
        if analysis_id:
            unit_id = str(graph_state.get("analysis_unit_id") or "").strip() or None
            shared_iteration = graph_state.get("analysis_iteration")
            shared_phase = str(graph_state.get("analysis_phase") or "").strip() or None
            if unit_id and graph_state.get("run_id"):
                failure_output = (
                    Path(self.config.output_root).resolve() / analysis_id / "knowledge_agent"
                    / f"knowledge_agent_{graph_state['run_id']}_failed.json"
                )
                failure_payload = {
                    "status": "failed",
                    "tool": "Knowledge_Agent",
                    "analysis_id": analysis_id,
                    "analysis_unit_id": unit_id,
                    "iteration": int(shared_iteration) if shared_iteration is not None else 1,
                    "phase": shared_phase,
                    "run_id": str(graph_state.get("run_id")),
                    "evidence_sufficient": False,
                    "error": str(exc),
                    "output_file": str(failure_output),
                }
                try:
                    _atomic_json(failure_output, failure_payload, self.config.overwrite_agent_output)
                    failure_output_ref = str(failure_output)
                except Exception:
                    pass
        return {
            **dict(graph_state),
            "error": str(exc),
            **({"output_file": failure_output_ref} if failure_output_ref else {}),
        }

    def run_loop(
        self,
        *,
        analysis_id: str,
        question: str | None = None,
        goal: str | None = None,
        force_sources: Sequence[str] | None = None,
        analysis_unit_id: str | None = None,
        analysis_iteration: int | None = None,
        analysis_phase: str | None = None,
    ) -> dict[str, Any]:
        state = self.initialize_graph_state(
            analysis_id=analysis_id,
            question=question,
            goal=goal,
            force_sources=force_sources,
            analysis_unit_id=analysis_unit_id,
            analysis_iteration=analysis_iteration,
            analysis_phase=analysis_phase,
        )
        try:
            while True:
                state = self.plan_node(state)
                state = self.retrieve_node(state)
                state = self.expand_node(state)
                state = self.rerank_node(state)
                state = self.grade_node(state)
                if not self.should_continue(state):
                    break
            return self.finish(state)["agent_result"]
        except Exception as exc:
            failure_state = self.fail(state, exc)
            if failure_state.get("output_file"):
                setattr(exc, "tool_output_file", failure_state["output_file"])
            raise
