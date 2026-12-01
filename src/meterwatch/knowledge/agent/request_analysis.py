from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

_ISSUE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.IGNORECASE)
_OBIS_RE = re.compile(r"\b\d+-\d+:\d+(?:\.\d+){1,3}\b")
_EVENT_ID_RE = re.compile(r"\bevent\s+(?:id\s+|code\s+|#\s*)?(\d+)\b", re.IGNORECASE)
_STRUCTURED_IDENTIFIER_RE = re.compile(
    r"\b(?:0x[0-9A-F]{6,}|[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+|"
    r"(?:APP|MTR|FW|FIRMWARE|CRC)\s*[:=]?\s*[A-Z0-9_.-]+|"
    r"\d{2,}(?:[-_:./]\d+){1,})\b",
    re.IGNORECASE,
)
_PRODUCT_RE = re.compile(r"\b(VOLTA|NORDA|SOLIS)\b", re.IGNORECASE)
_METER_TYPE_RE = re.compile(r"\b(?:MS|MT|XT|XS|T)\d{3}\b", re.IGNORECASE)
_UNCERTAINTY_RE = re.compile(
    r"\b(?:maybe|perhaps|possibly|something\s+like|like|around|approximately|"
    r"peut[- ]?être|probablement|du\s+genre|comme|environ)\b",
    re.IGNORECASE,
)
_SIMILAR_RE = re.compile(
    r"\b(?:similar|same\s+symptom|same\s+behavior|other\s+(?:jira\s+)?issues?|"
    r"another\s+known\s+incident|excluding|exclude|"
    r"similaire|même\s+symptôme|même\s+comportement|autres?\s+(?:tickets?|incidents?)|exclu)\b",
    re.IGNORECASE,
)
_HISTORY_RE = re.compile(
    r"\b(?:jira|historical|past\s+issues?|known\s+incidents?|root\s+causes?|workarounds?|"
    r"historique|anciens?\s+incidents?|tickets?|causes?\s+racines?|contournements?)\b",
    re.IGNORECASE,
)
_DOC_RE = re.compile(
    r"\b(?:documentation|specification|specifications|specs?|rules?|requirements?|"
    r"expected\s+behavior|normally|official|product\s+behavior|"
    r"règles?|spécifications?|exigences?|comportement\s+attendu|normalement|officiel)\b",
    re.IGNORECASE,
)
_EXACT_DEFINITION_RE = re.compile(
    r"\b(?:what\s+does|what\s+is|what\s+are|define|definition|meaning|mean|exact\s+definition|"
    r"qu.est[- ]ce\s+que|que\s+signifie|définition|sens\s+exact)\b",
    re.IGNORECASE,
)
_EXPLAIN_ISSUE_RE = re.compile(
    r"\b(?:explain|what\s+happened|complete\s+context|context|expliquer|"
    r"que\s+s.est[- ]il\s+passé|contexte)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_EVENT_RE = re.compile(
    r"^(?:why|pourquoi|how|comment)?\s*(?:was|is|did|est|a[- ]t[- ]il)?\s*"
    r"(?:the|this|cet|cette)?\s*event\s+(?:not\s+)?"
    r"(?:generated|logged|recorded|généré|journalisé|enregistré)\??$",
    re.IGNORECASE,
)
_QUESTION_PREFIX_RE = re.compile(r"^(?:(?:question|q|request|demande)\s*:\s*)+", re.IGNORECASE)

_EXACT_ONLY_RE = re.compile(
    r"\b(?:verify\s+whether\s+(?:this\s+)?exact\s+(?:jira\s+)?issue\s+exists|"
    r"exact\s+(?:jira\s+)?(?:issue|ticket)\s+(?:lookup|only)|"
    r"report\s+(?:it\s+)?as\s+not\s+found|"
    r"when\s+it\s+does\s+not\s+exist|"
    r"without\s+treating\s+unrelated\s+(?:incidents?|issues?|tickets?)|"
    r"do\s+not\s+(?:broaden|search\s+related|use\s+unrelated)|"
    r"ne\s+pas\s+(?:élargir|elargir)|"
    r"signaler\s+(?:comme|qu.il\s+est)\s+introuvable)\b",
    re.IGNORECASE,
)

_SPECIFIC_EVENT_CONTEXT_RE = re.compile(
    r"\b(?:power\s+failure|power\s+down|power\s+up|power\s+grid|missing\s+voltage|"
    r"voltage\s+normal|event\s+(?:id\s+|code\s+|#\s*)?\d+|firmware|crc|obis|"
    r"watchdog|alarm\s+register|event\s+log|journal\s+d.?événements?)\b",
    re.IGNORECASE,
)


def _unique(values: Sequence[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = str(raw or "").strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
    return output


def _normalize_question(value: str) -> str:
    text = str(value or "").strip()
    previous = None
    while previous != text:
        previous = text
        text = _QUESTION_PREFIX_RE.sub("", text).strip()
    return text


def _issue_candidates(text: str) -> tuple[list[str], list[str]]:
    confirmed: list[str] = []
    candidates: list[str] = []
    for match in _ISSUE_KEY_RE.finditer(text):
        key = match.group(0).upper()
        window = text[max(0, match.start() - 40): min(len(text), match.end() + 20)]
        if _UNCERTAINTY_RE.search(window):
            candidates.append(key)
        else:
            confirmed.append(key)
    return _unique(confirmed), _unique(candidates)


def _technical_identifiers(text: str, issue_keys: Sequence[str]) -> list[str]:
    values: list[str] = []
    values.extend(match.group(0) for match in _OBIS_RE.finditer(text))
    values.extend(f"event {match.group(1)}" for match in _EVENT_ID_RE.finditer(text))
    values.extend(match.group(0).strip() for match in _STRUCTURED_IDENTIFIER_RE.finditer(text))
    issue_set = {key.casefold() for key in issue_keys}
    return [value for value in _unique(values) if value.casefold() not in issue_set]


def analyze_request(
    *,
    question: str,
    goal: str,
    state: Mapping[str, Any] | None = None,
    force_sources: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Create a deterministic, compact interpretation of the retrieval request.

    v3.1 keeps user-provided context separate from inherited analysis-state defaults.
    Ambiguity is evaluated from the explicit request only, so a stale state cannot turn
    an underspecified question into a confident retrieval plan.
    """
    state = state or {}
    normalized_question = _normalize_question(question)
    explicit_text = f"{normalized_question}\n{goal}".strip()

    confirmed_issues, candidate_issues = _issue_candidates(explicit_text)
    all_issue_keys = _unique([*confirmed_issues, *candidate_issues])
    technical = _technical_identifiers(explicit_text, all_issue_keys)
    explicit_products = _unique(match.group(1).upper() for match in _PRODUCT_RE.finditer(explicit_text))
    explicit_meter_types = _unique(match.group(0).upper() for match in _METER_TYPE_RE.finditer(explicit_text))

    request_state = state.get("request") if isinstance(state.get("request"), Mapping) else {}
    inherited_product = str(request_state.get("product") or "").strip().upper() or None
    inherited_meter_type = str(request_state.get("meter_type") or "").strip().upper() or None

    requested_product = explicit_products[0] if explicit_products else None
    explicit_meter_type = explicit_meter_types[0] if explicit_meter_types else None
    effective_product = requested_product or inherited_product
    effective_meter_type = explicit_meter_type or inherited_meter_type

    asks_similar = bool(_SIMILAR_RE.search(explicit_text))
    asks_docs = bool(_DOC_RE.search(explicit_text))
    asks_exact_definition = bool(_EXACT_DEFINITION_RE.search(explicit_text) and technical)
    asks_exact_issue = bool(confirmed_issues and (_EXPLAIN_ISSUE_RE.search(explicit_text) or not asks_similar))
    exact_issue_lookup_only = bool(
        confirmed_issues
        and not asks_similar
        and (
            _EXACT_ONLY_RE.search(explicit_text)
            or (asks_exact_issue and not asks_docs and not re.search(
                r"\b(?:related|similar|historical|past|root\s+cause|workaround|"
                r"liés?|similaires?|historiques?|causes?\s+racines?|contournements?)\b",
                explicit_text,
                flags=re.IGNORECASE,
            ))
        )
    )
    allow_semantic_broadening = not exact_issue_lookup_only
    asks_history = bool((_HISTORY_RE.search(explicit_text) or asks_similar) and allow_semantic_broadening)

    explicit_target_context = bool(
        all_issue_keys
        or technical
        or explicit_meter_types
        or _SPECIFIC_EVENT_CONTEXT_RE.search(explicit_text)
    )
    clarification_required = bool(
        _AMBIGUOUS_EVENT_RE.fullmatch(normalized_question)
        and not explicit_target_context
    )

    subgoals: list[dict[str, Any]] = []
    if not clarification_required:
        if asks_exact_issue:
            subgoals.append({"id": "exact_issue", "source": "jira", "required": True, "status": "pending"})
        if asks_exact_definition and allow_semantic_broadening:
            subgoals.append({"id": "exact_definition", "source": "faiss", "required": True, "status": "pending"})
        if asks_docs and allow_semantic_broadening:
            subgoals.append({"id": "product_behavior", "source": "faiss", "required": True, "status": "pending"})
        if asks_similar and allow_semantic_broadening:
            subgoals.append({"id": "similar_incidents", "source": "jira", "required": True, "status": "pending"})
        elif asks_history:
            subgoals.append({"id": "historical_incidents", "source": "jira", "required": True, "status": "pending"})

        if not subgoals and not force_sources:
            subgoals = [
                {"id": "product_evidence", "source": "faiss", "required": False, "status": "pending"},
                {"id": "incident_evidence", "source": "jira", "required": False, "status": "pending"},
            ]

    forced = {str(value).strip().lower() for value in (force_sources or []) if str(value).strip()}
    required_sources: list[str] = []
    if not clarification_required:
        if forced:
            if forced & {"faiss", "knowledge_base", "spec", "specification", "docs", "documents"}:
                required_sources.append("faiss")
            if forced & {"jira", "issues", "history", "historical"}:
                required_sources.append("jira")
        else:
            required_sources = _unique(
                str(subgoal["source"]) for subgoal in subgoals if subgoal.get("required")
            )

    source_issue_key = confirmed_issues[0] if confirmed_issues else (candidate_issues[0] if candidate_issues else None)
    exclude_issue_keys = [source_issue_key] if asks_similar and source_issue_key else []

    return {
        "question": normalized_question,
        "original_question": question,
        "goal": goal,
        "confirmed_issue_keys": confirmed_issues,
        "candidate_issue_keys": candidate_issues,
        "technical_identifiers": technical,
        "source_issue_key": source_issue_key,
        "exclude_issue_keys": exclude_issue_keys,
        "products_mentioned": explicit_products,
        "requested_product": requested_product,
        "effective_product": effective_product,
        "product_provenance": "user" if requested_product else ("state_context" if inherited_product else None),
        "meter_types_mentioned": explicit_meter_types,
        "meter_type": explicit_meter_type,
        "effective_meter_type": effective_meter_type,
        "meter_type_provenance": "user" if explicit_meter_type else ("state_context" if inherited_meter_type else None),
        "asks_similar_incidents": asks_similar,
        "asks_historical_incidents": asks_history,
        "asks_product_documentation": asks_docs,
        "asks_exact_definition": asks_exact_definition,
        "exact_issue_lookup_only": exact_issue_lookup_only,
        "allow_semantic_broadening": allow_semantic_broadening,
        "clarification_required": clarification_required,
        "clarification_fields": [
            "event_id_or_name",
            "meter_type",
            "test_conditions",
            "expected_and_obtained_result",
        ] if clarification_required else [],
        "subgoals": subgoals,
        "required_sources": required_sources,
    }
