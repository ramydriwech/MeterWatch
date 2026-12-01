from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .context import technical_terms
from .models import RetrievalPlan, RetrievalStep

_FAISS_FORCE_ALIASES = {"faiss", "knowledge_base", "spec", "specification", "docs", "documents"}
_JIRA_FORCE_ALIASES = {"jira", "issues", "history", "historical"}

# Conservative defaults grounded in the current Search_FAISS and Search_Jira tools.
# They can be extended through KnowledgeAgentConfig / CLI without changing this file.
DEFAULT_FAISS_ALLOWED_FILTERS = frozenset({
    "meter_type",
    "source",
    "event_id",
    "event_code",
    "event_name",
    "group",
    "spec_file",
    "chunk_id",
    "issue_key",
})
DEFAULT_JIRA_ALLOWED_FILTERS = frozenset({
    "issue_key",
    "issue_id",
    "summary",
    "priority",
    "reporter",
    "labels",
    "product",
    "meter_type",
    "source_files",
})

_JIRA_FILTER_ALIASES = {
    "key": "issue_key",
    "issue": "issue_key",
    "issuekey": "issue_key",
    "issue_id": "issue_id",
    "issueid": "issue_id",
    "label": "labels",
    "variant": "meter_type",
    "source_file": "source_files",
}
_FAISS_FILTER_ALIASES = {
    "source_type": "source",
    "event": "event_name",
    "eventcode": "event_code",
    "eventid": "event_id",
    "specification_file": "spec_file",
}

# These are runtime/planner fields, not retrieval-document metadata.
_NEVER_METADATA_FILTERS = frozenset({
    "analysis_id",
    "run_id",
    "knowledge_agent_run_id",
    "plan_id",
    "step_id",
    "field",
    "value",
    "action",
    "context",
    "post_restart_behavior",
    "resolution",
    "resolution_type",
    "category",
    "query",
    "search_mode",
})

_FAISS_GOAL_RE = re.compile(
    r"\b(?:rule|rules|spec|specs|specification|specifications|requirement|requirements|"
    r"product\s+documentation|allowed\s+behavior|exception|exceptions|"
    r"règle|règles|specification|spécification|spécifications|exigence|exigences|"
    r"documentation\s+produit|comportement\s+autorisé|exception|exceptions)\b",
    re.IGNORECASE,
)
_JIRA_GOAL_RE = re.compile(
    r"\b(?:jira|historical\s+incident|historical\s+incidents|past\s+issue|past\s+issues|"
    r"known\s+issue|known\s+issues|similar\s+incident|similar\s+incidents|"
    r"resolution|resolutions|root\s+cause|root\s+causes|workaround|workarounds|"
    r"incident\s+historique|incidents\s+historiques|ticket|tickets|problème\s+connu|"
    r"problèmes\s+connus|résolution|résolutions|cause\s+racine|causes\s+racines|contournement)\b",
    re.IGNORECASE,
)

_ISSUE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.IGNORECASE)
_EVENT_CODE_RE = re.compile(r"\bevent\s+(?:code\s+)?\d+\b", re.IGNORECASE)
_TECH_TOKEN_RE = re.compile(
    r"(?:\b[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+\b|"
    r"\b[A-Z]{2,}\d{2,}\b|"
    r"\b\d+(?:[-_:./]\d+){1,}\b)",
    re.IGNORECASE,
)
_OPERATOR_VALUE_RE = re.compile(
    r"(?:^\s*[A-Za-z_][A-Za-z0-9_]*\s*\(|\$\w+|(?:^|\s)(?:AND|OR|NOT)\s)",
    re.IGNORECASE,
)


def _stable_id(*parts: Any, prefix: str = "plan", length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]}"


def _step_id(iteration: int, index: int, tool: str, query: str) -> str:
    return _stable_id(iteration, index, tool, query, prefix="step", length=12)


def _normalized_forced_sources(force_sources: Sequence[str] | None) -> set[str]:
    return {str(value).strip().lower() for value in (force_sources or []) if str(value).strip()}


def _source_allowed(source: str, force_sources: Sequence[str] | None) -> bool:
    forced = _normalized_forced_sources(force_sources)
    if not forced:
        return True
    if source == "faiss":
        return bool(forced & _FAISS_FORCE_ALIASES)
    return bool(forced & _JIRA_FORCE_ALIASES)


def required_sources_for_request(
    *,
    question: str,
    goal: str,
    force_sources: Sequence[str] | None = None,
    semantic_memory: Mapping[str, Any] | None = None,
) -> list[str]:
    """Infer mandatory retrieval source groups from the orchestrator request."""
    forced = _normalized_forced_sources(force_sources)
    if forced:
        required: list[str] = []
        if forced & _FAISS_FORCE_ALIASES:
            required.append("faiss")
        if forced & _JIRA_FORCE_ALIASES:
            required.append("jira")
        return required

    semantic = semantic_memory if isinstance(semantic_memory, Mapping) else {}
    semantic_required = []
    for row in semantic.get("subgoals", []) if isinstance(semantic.get("subgoals"), Sequence) else []:
        if isinstance(row, Mapping) and row.get("required") and str(row.get("status") or "pending") != "completed":
            source = str(row.get("source") or "").lower()
            if source in {"faiss", "jira"} and source not in semantic_required:
                semantic_required.append(source)
    if semantic_required:
        return semantic_required

    text = f"{goal}\n{question}".strip()
    required = []
    if _FAISS_GOAL_RE.search(text):
        required.append("faiss")
    if _JIRA_GOAL_RE.search(text):
        required.append("jira")
    return required


def precise_identifiers(text: str) -> list[str]:
    """Return strong identifiers suitable for an exact lookup."""
    raw = str(text or "")
    candidates: list[str] = []
    for regex in (_ISSUE_KEY_RE, _EVENT_CODE_RE, _TECH_TOKEN_RE):
        candidates.extend(match.group(0).strip() for match in regex.finditer(raw))
    for value in technical_terms(raw):
        if _ISSUE_KEY_RE.fullmatch(value) or _EVENT_CODE_RE.fullmatch(value) or _TECH_TOKEN_RE.fullmatch(value):
            candidates.append(value)
    output: list[str] = []
    seen: set[str] = set()
    for value in candidates:
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return output


def _issue_key(text: str) -> str | None:
    match = _ISSUE_KEY_RE.search(str(text or ""))
    return match.group(0).upper() if match else None


def _is_natural_question(text: str) -> bool:
    value = str(text or "").strip()
    if not value:
        return False
    if precise_identifiers(value) and len(value.split()) <= 3:
        return False
    words = re.findall(r"[A-Za-zÀ-ÿ]+", value)
    return value.endswith("?") or len(words) >= 4


def _context_query(context: Mapping[str, Any]) -> str:
    question = str(context.get("question") or "").strip()
    suffix: list[str] = []
    product = str(context.get("product") or "").strip()
    meter_type = str(context.get("meter_type") or "").strip()
    if product:
        suffix.append(product.upper())
    if meter_type:
        suffix.append(meter_type)
    return " ".join([question, *suffix]).strip()


def _context_filters(context: Mapping[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    meter_type = str(context.get("meter_type") or "").strip()
    if meter_type:
        filters["meter_type"] = meter_type
    return filters


def _unique_steps(steps: Sequence[RetrievalStep]) -> list[RetrievalStep]:
    output: list[RetrievalStep] = []
    seen: set[tuple[str, str, str]] = set()
    for step in steps:
        key = (step.tool, step.mode, step.query.casefold())
        if key in seen:
            continue
        seen.add(key)
        output.append(step)
    return output


def _normalize_filter_key(tool: str, key: Any) -> str:
    normalized = re.sub(r"[^a-z0-9_.]+", "_", str(key or "").strip().lower()).strip("_")
    if tool == "Search_Jira":
        return _JIRA_FILTER_ALIASES.get(normalized, normalized)
    return _FAISS_FILTER_ALIASES.get(normalized, normalized)


def _normalize_filter_value(value: Any) -> Any | None:
    if value is None or isinstance(value, Mapping):
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        cleaned = []
        for item in value:
            normalized = _normalize_filter_value(item)
            if normalized is not None and normalized not in cleaned:
                cleaned.append(normalized)
        return cleaned or None
    if isinstance(value, str):
        text = value.strip()
        if not text or _OPERATOR_VALUE_RE.search(text):
            return None
        return text
    if isinstance(value, (bool, int, float)):
        return value
    text = str(value).strip()
    return text or None


def _flatten_grounded_text(context: Mapping[str, Any]) -> str:
    parts = [str(context.get("question") or ""), str(context.get("goal") or ""), str(context.get("product") or ""), str(context.get("meter_type") or "")]
    semantic = context.get("semantic_memory") if isinstance(context.get("semantic_memory"), Mapping) else {}
    for key in ("confirmed_identifiers", "unresolved_identifiers", "rejected_identifiers", "source_ticket_symptoms", "exclusions"):
        value = semantic.get(key)
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
            parts.extend(str(item) for item in value)
    parts.extend(str(value) for value in context.get("technical_terms", []) if str(value).strip())
    return "\n".join(parts)


def _value_grounded(key: str, value: Any, context: Mapping[str, Any]) -> bool:
    text = _flatten_grounded_text(context).casefold()
    values = value if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) else [value]
    for item in values:
        raw = str(item or "").strip()
        if not raw:
            return False
        normalized = raw.casefold()
        variants = {normalized, normalized.replace("_", " "), normalized.replace("-", " ")}
        if key == "event_id" and raw.isdigit():
            variants.add(f"event {raw}")
        if key == "meter_type":
            expected = str(context.get("meter_type") or "").casefold()
            if expected and normalized == expected:
                continue
        if key == "product":
            expected = str(context.get("product") or "").casefold()
            if expected and normalized == expected:
                continue
        if not any(variant and variant in text for variant in variants):
            return False
    return True


def enforce_metadata_value_provenance(
    tool: str, filters: Mapping[str, Any], context: Mapping[str, Any]
) -> tuple[dict[str, Any], list[str]]:
    cleaned: dict[str, Any] = {}
    actions: list[str] = []
    for key, value in dict(filters or {}).items():
        if _value_grounded(key, value, context):
            cleaned[key] = value
        else:
            actions.append(f"Removed ungrounded {tool} metadata filter '{key}={value}'.")
    return cleaned, actions


def _request_issue_keys(context: Mapping[str, Any]) -> list[str]:
    text = f"{context.get('question', '')}\n{context.get('goal', '')}"
    semantic = context.get("semantic_memory") if isinstance(context.get("semantic_memory"), Mapping) else {}
    values = [match.group(0).upper() for match in _ISSUE_KEY_RE.finditer(text)]
    source = str(semantic.get("source_issue_key") or "").upper()
    if source:
        values.append(source)
    return list(dict.fromkeys(values))


def _looks_like_issue_fragment(query: str, issue_key: str) -> bool:
    left = re.sub(r"[^A-Z0-9]", "", str(query or "").upper())
    right = re.sub(r"[^A-Z0-9]", "", issue_key.upper())
    return bool(left and right.startswith(left) and len(left) >= max(4, len(right) - 2))


def sanitize_metadata_filters(
    tool: str,
    filters: Mapping[str, Any] | None,
    *,
    faiss_allowed_filters: Sequence[str] | None = None,
    jira_allowed_filters: Sequence[str] | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Canonicalize and remove unsupported or unsafe metadata filters."""
    if tool == "Search_FAISS":
        allowed = set(DEFAULT_FAISS_ALLOWED_FILTERS)
        allowed.update(_normalize_filter_key(tool, value) for value in (faiss_allowed_filters or []))
    else:
        allowed = set(DEFAULT_JIRA_ALLOWED_FILTERS)
        allowed.update(_normalize_filter_key(tool, value) for value in (jira_allowed_filters or []))

    cleaned: dict[str, Any] = {}
    actions: list[str] = []
    for original_key, original_value in dict(filters or {}).items():
        raw_key = re.sub(r"[^a-z0-9_.]+", "_", str(original_key or "").strip().lower()).strip("_")
        key = _normalize_filter_key(tool, original_key)
        if (
            tool == "Search_Jira"
            and raw_key in {"issue", "key", "issue_key", "issuekey"}
            and not _issue_key(str(original_value or ""))
        ):
            actions.append(
                f"Removed ambiguous Search_Jira issue-key filter '{original_key}': its value is not a Jira issue key."
            )
            continue
        if not key or key in _NEVER_METADATA_FILTERS:
            actions.append(f"Removed unsupported {tool} metadata filter '{original_key}'.")
            continue
        if key not in allowed:
            actions.append(f"Removed unsupported {tool} metadata filter '{original_key}'.")
            continue
        value = _normalize_filter_value(original_value)
        if value is None:
            actions.append(f"Removed invalid {tool} metadata filter value for '{original_key}'.")
            continue
        if key != str(original_key):
            actions.append(f"Canonicalized {tool} metadata filter '{original_key}' to '{key}'.")
        cleaned[key] = value
    return cleaned, actions


def _attempt_filters(attempt: Mapping[str, Any]) -> dict[str, Any]:
    value = attempt.get("metadata_filters")
    return dict(value) if isinstance(value, Mapping) else {}


def _failed_filter_evidence(
    step: RetrievalStep,
    previous_attempts: Sequence[Mapping[str, Any]] | None,
) -> tuple[set[str], bool]:
    """Return filter keys proven restrictive and whether the same failed request was repeated."""
    restrictive_keys: set[str] = set()
    repeated_failed_request = False
    for attempt in previous_attempts or []:
        if str(attempt.get("tool") or "") != step.tool:
            continue
        attempt_query = str(attempt.get("query") or "").strip().casefold()
        attempt_mode = str(attempt.get("mode") or "").strip().lower()
        result_count = int(attempt.get("result_count") or 0)
        # A successful unfiltered retry proves that the original filters were restrictive.
        if (
            str(attempt.get("retry_type") or "") == "filtered_zero_retry_unfiltered"
            and result_count > 0
        ):
            original = attempt.get("original_metadata_filters")
            if isinstance(original, Mapping):
                restrictive_keys.update(_normalize_filter_key(step.tool, key) for key in original)
        filters = _attempt_filters(attempt)
        if not filters:
            continue
        same_request = attempt_query == step.query.strip().casefold() and attempt_mode == step.mode
        if result_count == 0 and same_request:
            repeated_failed_request = True
    return restrictive_keys, repeated_failed_request


def _make_required_step(
    source: str,
    *,
    context: Mapping[str, Any],
    iteration: int,
    index: int,
    faiss_top_k: int,
    jira_top_k: int,
) -> RetrievalStep:
    query = _context_query(context)
    filters = _context_filters(context) if iteration == 1 else {}
    if source == "faiss":
        return RetrievalStep(
            step_id=_step_id(iteration, index, "Search_FAISS", query),
            tool="Search_FAISS",
            query=query,
            mode="hybrid",
            top_k=faiss_top_k,
            metadata_filters=filters,
            reason="Guardrail: product rules/specifications require a product-knowledge search.",
        )
    return RetrievalStep(
        step_id=_step_id(iteration, index, "Search_Jira", query),
        tool="Search_Jira",
        query=query,
        mode="text",
        top_k=jira_top_k,
        metadata_filters=filters,
        reason="Guardrail: historical incidents/Jira require a historical-issue search.",
    )


def apply_plan_guardrails(
    plan: RetrievalPlan,
    context: Mapping[str, Any],
    *,
    faiss_top_k: int,
    jira_top_k: int,
    force_sources: Sequence[str] | None = None,
    max_steps: int = 4,
    faiss_allowed_filters: Sequence[str] | None = None,
    jira_allowed_filters: Sequence[str] | None = None,
) -> RetrievalPlan:
    """Validate and repair a planner-produced retrieval plan.

    Enforced rules:
    - exact is allowed only for a strong technical identifier;
    - Search_Jira exact is reserved for issue keys/codes/precise technical terms;
    - a Jira issue-key exact lookup is executed without contextual filters;
    - natural-language Jira questions use text, semantic, or auto;
    - unsupported metadata keys and expression-like values are removed;
    - a previously failed filtered request is not repeated unchanged;
    - goals mentioning rules/specifications contain at least one FAISS step;
    - goals mentioning historical incidents/Jira contain at least one Jira step.
    """
    actions: list[str] = list(plan.guardrail_actions)
    repaired: list[RetrievalStep] = []
    iteration = int(plan.iteration)
    previous_attempts = [
        dict(value) for value in context.get("previous_attempts", [])
        if isinstance(value, Mapping)
    ]

    request_issue_keys = _request_issue_keys(context)
    semantic = context.get("semantic_memory") if isinstance(context.get("semantic_memory"), Mapping) else {}
    asks_similar = any(
        str(row.get("id")) == "similar_incidents"
        for row in semantic.get("subgoals", []) if isinstance(row, Mapping)
    )

    for step in plan.steps:
        current = step.model_copy(deep=True)
        query_issue = _issue_key(current.query)
        matching_request_key = next(
            (
                key for key in request_issue_keys
                if key.casefold() in current.query.casefold()
                or _looks_like_issue_fragment(current.query, key)
            ),
            None,
        )
        if (
            matching_request_key
            and current.query.strip().upper() != matching_request_key
            and (current.mode == "exact" or _looks_like_issue_fragment(current.query, matching_request_key))
        ):
            actions.append(
                f"Restored identifier integrity: '{current.query}' was replaced by '{matching_request_key}'."
            )
            current.query = matching_request_key
            query_issue = matching_request_key
        if query_issue and current.tool == "Search_FAISS" and current.mode == "exact":
            actions.append(f"Routed Jira issue key '{query_issue}' from Search_FAISS to Search_Jira exact.")
            current.tool = "Search_Jira"
            current.mode = "exact"
            current.query = query_issue
            current.metadata_filters = {}

        if current.mode == "exact":
            identifiers = precise_identifiers(current.query)
            if identifiers:
                strongest = identifiers[0]
                if current.query.strip().casefold() != strongest.casefold():
                    actions.append(
                        f"{current.tool} exact query was reduced to the precise identifier '{strongest}'."
                    )
                    current.query = strongest
            else:
                replacement = "hybrid" if current.tool == "Search_FAISS" else "text"
                actions.append(
                    f"{current.tool} exact was replaced by {replacement}: no precise technical identifier was detected."
                )
                current.mode = replacement

        if current.tool == "Search_Jira" and current.mode == "exact" and _is_natural_question(current.query):
            actions.append("Search_Jira exact was replaced by text for a natural-language question.")
            current.mode = "text"

        sanitized, filter_actions = sanitize_metadata_filters(
            current.tool,
            current.metadata_filters,
            faiss_allowed_filters=faiss_allowed_filters,
            jira_allowed_filters=jira_allowed_filters,
        )
        actions.extend(filter_actions)
        grounded, provenance_actions = enforce_metadata_value_provenance(current.tool, sanitized, context)
        actions.extend(provenance_actions)
        current.metadata_filters = grounded
        if current.tool == "Search_FAISS" and "event_code" in current.metadata_filters:
            raw_event_code = str(current.metadata_filters.get("event_code") or "").strip()
            if raw_event_code.isdigit() and re.search(rf"\bevent\s+(?:id\s+|code\s+|#\s*)?{re.escape(raw_event_code)}\b", _flatten_grounded_text(context), re.IGNORECASE):
                current.metadata_filters.pop("event_code", None)
                current.metadata_filters["event_id"] = int(raw_event_code)
                actions.append(f"Canonicalized numeric event_code '{raw_event_code}' to event_id.")

        # An issue key is globally unique in Jira; contextual pre-filters can only hide it.
        if current.tool == "Search_Jira" and current.mode == "exact" and _issue_key(current.query):
            if current.metadata_filters:
                actions.append(
                    "Cleared Search_Jira metadata filters for an exact issue-key lookup."
                )
                current.metadata_filters = {}

        if current.tool == "Search_Jira" and current.mode != "exact" and "issue_key" in current.metadata_filters:
            current.metadata_filters.pop("issue_key", None)
            actions.append("Removed issue_key from a non-exact Jira search so other incidents remain discoverable.")
        if current.tool == "Search_FAISS" and "issue_key" in current.metadata_filters and (asks_similar or current.mode != "exact"):
            current.metadata_filters.pop("issue_key", None)
            actions.append("Removed issue_key from FAISS contextual retrieval; Jira keys are not product event metadata.")

        restrictive_keys, repeated_failed_request = _failed_filter_evidence(current, previous_attempts)
        if restrictive_keys:
            removed = sorted(key for key in current.metadata_filters if key in restrictive_keys)
            for key in removed:
                current.metadata_filters.pop(key, None)
            actions.append(
                "Removed filters proven restrictive by a successful unfiltered retry: "
                + ", ".join(sorted(restrictive_keys)) + "."
            )
        if repeated_failed_request:
            current.metadata_filters = {}
            actions.append(
                f"Cleared {current.tool} metadata filters to avoid repeating the same zero-result request."
            )

        current.step_id = _step_id(iteration, len(repaired) + 1, current.tool, current.query)
        repaired.append(current)

    required = required_sources_for_request(
        question=str(context.get("question") or plan.question),
        goal=str(context.get("goal") or plan.goal),
        force_sources=force_sources,
        semantic_memory=context.get("semantic_memory") if isinstance(context.get("semantic_memory"), Mapping) else None,
    )
    present = {
        "faiss" if step.tool == "Search_FAISS" else "jira"
        for step in repaired
    }
    for source in required:
        if source in present or not _source_allowed(source, force_sources):
            continue
        injected = _make_required_step(
            source,
            context=context,
            iteration=iteration,
            index=len(repaired) + 1,
            faiss_top_k=faiss_top_k,
            jira_top_k=jira_top_k,
        )
        sanitized, filter_actions = sanitize_metadata_filters(
            injected.tool,
            injected.metadata_filters,
            faiss_allowed_filters=faiss_allowed_filters,
            jira_allowed_filters=jira_allowed_filters,
        )
        injected.metadata_filters = sanitized
        actions.extend(filter_actions)
        repaired.append(injected)
        present.add(source)
        actions.append(f"Injected mandatory {source.upper()} retrieval path from the request objective.")

    repaired = _unique_steps(repaired)
    if len(repaired) > max_steps:
        mandatory: list[RetrievalStep] = []
        optional: list[RetrievalStep] = []
        for step in repaired:
            group = "faiss" if step.tool == "Search_FAISS" else "jira"
            if group in required and not any(existing.tool == step.tool for existing in mandatory):
                mandatory.append(step)
            else:
                optional.append(step)
        repaired = (mandatory + optional)[:max_steps]
        actions.append(f"Plan was capped at {max_steps} steps while preserving mandatory source paths.")

    if not repaired:
        raise ValueError("Plan guardrails removed every retrieval step.")

    payload = [step.model_dump(mode="json") for step in repaired]
    unique_actions = list(dict.fromkeys(actions))
    return plan.model_copy(update={
        "plan_id": _stable_id(plan.plan_id, json.dumps(payload, sort_keys=True), prefix="plan"),
        "steps": repaired,
        "required_sources": required,
        "guardrail_actions": unique_actions,
        "notes": [*plan.notes, *[f"Guardrail: {action}" for action in unique_actions]],
    })


def source_group_for_evidence(row: Mapping[str, Any]) -> str:
    tool = str(row.get("retrieval_tool") or row.get("origin_tool") or "").strip()
    if tool == "Search_Jira":
        return "jira"
    if tool == "Search_FAISS":
        return "faiss"
    source_type = str(row.get("source_type") or "").strip().lower()
    return "jira" if source_type == "jira" else "faiss"
