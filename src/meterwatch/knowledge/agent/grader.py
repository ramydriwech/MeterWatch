from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .context import query_tokens
from .models import EvidenceGrade, KnowledgeAgentConfig
from .planner_guardrails import source_group_for_evidence


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(number, 1.0))


def _content(row: Mapping[str, Any]) -> str:
    return str(row.get("expanded_content") or row.get("content") or "")


def _coverage(query: str, rows: Sequence[Mapping[str, Any]], top_n: int = 5) -> float:
    tokens = list(dict.fromkeys(query_tokens(query)))
    if not tokens:
        return 0.0
    corpus = " ".join(_content(row).lower() for row in rows[:top_n])
    matched = 0
    for token in tokens:
        variants = {token, token.replace("_", " "), token.replace("-", " ")}
        if any(variant and variant in corpus for variant in variants):
            matched += 1
    return matched / len(tokens)


def _subgoal_rows(memory: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(memory, Mapping):
        return []
    rows = memory.get("subgoals")
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        return []
    return [dict(row) for row in rows if isinstance(row, Mapping)]



def _subgoal_completed(row: Mapping[str, Any]) -> bool:
    if str(row.get("status") or "pending") != "completed":
        return False
    if str(row.get("id") or "") == "similar_incidents":
        return bool(row.get("validated") and row.get("evidence_refs"))
    return True

def _critical_gaps(memory: Mapping[str, Any] | None, config: KnowledgeAgentConfig) -> tuple[list[str], bool]:
    if not isinstance(memory, Mapping):
        return [], False
    clarification = bool(memory.get("clarification_required"))
    gaps: list[str] = []
    if clarification:
        return ["The event identifier and execution context are missing."], True

    product = memory.get("product_context") if isinstance(memory.get("product_context"), Mapping) else {}
    if product.get("conflict"):
        requested = product.get("requested_product")
        products = ", ".join(product.get("ticket_products") or [])
        gaps.append(f"Requested product {requested} conflicts with the exact Jira issue product ({products}).")

    messages = {
        "exact_issue": "The exact Jira issue was not found.",
        "exact_definition": "The exact technical identifier definition was not found.",
        "product_behavior": "Relevant product documentation was not found.",
        "similar_incidents": "No distinct Jira incident with the same main symptoms was found.",
        "historical_incidents": "No relevant historical Jira incident was found.",
    }
    for row in _subgoal_rows(memory):
        if not row.get("required") or _subgoal_completed(row):
            continue
        subgoal_id = str(row.get("id") or "")
        is_identifier = subgoal_id in {"exact_issue", "exact_definition"}
        if is_identifier and not config.strict_identifier_completion:
            continue
        if not is_identifier and not config.strict_subgoal_completion:
            continue
        gaps.append(messages.get(subgoal_id, f"Required subgoal is incomplete: {subgoal_id}."))
    return list(dict.fromkeys(gaps)), clarification


def grade_evidence(
    *,
    query: str,
    results: Sequence[Mapping[str, Any]],
    config: KnowledgeAgentConfig,
    required_sources: Sequence[str] | None = None,
    semantic_memory: Mapping[str, Any] | None = None,
) -> EvidenceGrade:
    rows = [dict(row) for row in results if isinstance(row, Mapping)]
    result_count = len(rows)
    source_types = sorted({str(row.get("source_type") or "unknown").lower() for row in rows})
    present_sources = sorted({source_group_for_evidence(row) for row in rows})
    required = list(dict.fromkeys(str(value).lower() for value in (required_sources or []) if str(value).strip()))
    missing_required = sorted(set(required) - set(present_sources))

    scores = [_number(row.get("semantic_relevance", row.get("rerank_score", row.get("score")))) for row in rows]
    best_score = max(scores, default=0.0)
    mean_top_score = sum(scores[: min(3, len(scores))]) / max(1, min(3, len(scores)))
    coverage = _coverage(query, rows)
    expanded_count = sum(
        1 for row in rows
        if str(row.get("content_kind") or "").lower() == "expanded_content"
        or bool(row.get("expanded_content"))
        or row.get("context_document_count")
    )
    expanded_ratio = expanded_count / result_count if result_count else 0.0

    count_factor = min(1.0, result_count / max(1, config.min_evidence))
    if required:
        source_factor = (len(required) - len(missing_required)) / len(required)
    else:
        source_factor = min(1.0, len(source_types) / max(1, config.min_source_types))
    score = (
        0.25 * count_factor
        + 0.25 * best_score
        + 0.30 * coverage
        + 0.10 * source_factor
        + 0.10 * expanded_ratio
    )
    source_requirement_satisfied = (
        not missing_required
        if required
        else len(source_types) >= config.min_source_types
    )

    critical_gaps, clarification_required = _critical_gaps(semantic_memory, config)
    if clarification_required:
        required = []
        missing_required = []
    required_subgoals = [
        row for row in _subgoal_rows(semantic_memory)
        if row.get("required")
    ]
    subgoals_complete = all(_subgoal_completed(row) for row in required_subgoals)
    if not required_subgoals:
        subgoals_complete = True

    sufficient = (
        result_count >= config.min_evidence
        and source_requirement_satisfied
        and best_score >= config.min_best_score
        and coverage >= config.min_query_coverage
        and score >= config.min_grade_score
        and not clarification_required
        and not critical_gaps
        and (subgoals_complete or not config.strict_subgoal_completion)
    )

    reasons: list[str] = []
    gaps: list[str] = []
    if result_count >= config.min_evidence:
        reasons.append("Enough evidence candidates were returned.")
    else:
        gaps.append(f"Only {result_count} evidence candidates; minimum is {config.min_evidence}.")
    if coverage >= config.min_query_coverage:
        reasons.append("The top evidence covers the main query terms.")
    else:
        gaps.append("Low query-term coverage in the top evidence.")
    if best_score >= config.min_best_score:
        reasons.append("At least one evidence item has an acceptable relevance score.")
    else:
        gaps.append("No evidence item reaches the minimum relevance score.")

    if required:
        if not missing_required:
            reasons.append("All source paths required by the request objective are represented.")
        else:
            for source in missing_required:
                if source == "faiss":
                    gaps.append("Required product-knowledge evidence from FAISS is missing.")
                elif source == "jira":
                    gaps.append("Required historical-incident evidence from Jira is missing.")
                else:
                    gaps.append(f"Required evidence source is missing: {source}.")
    elif len(source_types) >= config.min_source_types:
        reasons.append("Source diversity requirement is satisfied.")
    else:
        gaps.append("Insufficient source diversity.")

    if expanded_ratio > 0:
        reasons.append("Expanded context is available for part of the evidence.")
    if required_subgoals and subgoals_complete:
        reasons.append("All required request subgoals are completed.")

    gaps.extend(critical_gaps)
    gaps = list(dict.fromkeys(gaps))
    if clarification_required:
        # Retrieval is intentionally deferred; do not bury the actionable clarification
        # behind generic count/source gaps.
        gaps = critical_gaps or ["The request is ambiguous and requires clarification before retrieval."]
        next_action = "request_clarification"
    elif sufficient:
        next_action = "stop"
    elif any("exact" in gap.lower() and "not found" in gap.lower() for gap in gaps):
        request = semantic_memory.get("request_analysis") if isinstance(semantic_memory, Mapping) and isinstance(semantic_memory.get("request_analysis"), Mapping) else {}
        next_action = "report_not_found" if request.get("exact_issue_lookup_only") else "report_not_found_or_broaden_carefully"
    elif any("conflict" in gap.lower() for gap in gaps):
        next_action = "resolve_product_conflict"
    else:
        next_action = "broaden_or_reformulate"

    return EvidenceGrade(
        sufficient=sufficient,
        score=round(score, 6),
        result_count=result_count,
        source_types=source_types,
        best_score=round(best_score, 6),
        mean_top_score=round(mean_top_score, 6),
        query_coverage=round(coverage, 6),
        expanded_ratio=round(expanded_ratio, 6),
        reasons=reasons,
        gaps=gaps,
        next_action=next_action,
        required_sources=required,
        present_sources=present_sources,
        missing_required_sources=missing_required,
        subgoal_status=_subgoal_rows(semantic_memory),
        critical_gaps=critical_gaps,
        clarification_required=clarification_required,
    )
