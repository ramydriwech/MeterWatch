from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any

from .request_analysis import analyze_request

_ISSUE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.IGNORECASE)
_SIGNAL_RE = re.compile(
    r"\b(?:no\s+record|no\s+entr(?:y|ies)|not\s+(?:logged|generated|recorded|saved|incremented)|"
    r"missing|failed?|failure|KO|NOK|wrong|inconsistent|should\s+not|unexpected|"
    r"aucun(?:e)?|non\s+(?:généré|enregistré|journalisé)|manquant|échec)\b",
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "before", "should", "would",
    "could", "into", "under", "event", "events", "meter", "issue", "result", "expected",
    "what", "when", "where", "which", "why", "was", "were", "does", "did", "is", "are",
    "pour", "avec", "dans", "avant", "être", "etre", "est", "les", "des", "une", "un",
    "du", "de", "la", "le", "et", "sur", "pourquoi", "après", "apres",
}
_SYNONYMS = {
    "generated": "record", "generate": "record", "generation": "record",
    "logged": "record", "logging": "record", "recorded": "record", "records": "record",
    "entries": "entry", "entry": "entry",
    "missing": "missing", "absent": "missing", "none": "missing",
    "restart": "restart", "restarted": "restart", "reboot": "restart", "rebooted": "restart",
    "failure": "failure", "failures": "failure", "failed": "failure",
    "powered": "power", "powering": "power",
}


def _content(row: Mapping[str, Any]) -> str:
    return str(row.get("expanded_content") or row.get("content") or "")


def _base_content(row: Mapping[str, Any]) -> str:
    """Return the document itself, without neighbour/context expansion when available."""
    return str(row.get("content") or row.get("expanded_content") or "")


def _ref(row: Mapping[str, Any]) -> str:
    return str(row.get("ref_id") or row.get("issue_key") or row.get("chunk_id") or "").strip()


def _issue_key(row: Mapping[str, Any]) -> str | None:
    for value in (row.get("issue_key"), row.get("ref_id")):
        match = _ISSUE_KEY_RE.search(str(value or ""))
        if match:
            return match.group(0).upper()
    match = _ISSUE_KEY_RE.search(_content(row))
    return match.group(0).upper() if match else None


def _metadata_list(row: Mapping[str, Any], *keys: str) -> list[str]:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    values: list[str] = []
    for key in keys:
        raw = row.get(key, metadata.get(key))
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
            values.extend(str(item).strip() for item in raw if str(item).strip())
        elif raw is not None and str(raw).strip():
            values.append(str(raw).strip())
    return _unique_strings(values)


def _compact_line(value: str, limit: int = 240) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip(" -|\t\n")
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _unique_strings(values: Sequence[Any], limit: int = 24) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in values:
        value = _compact_line(str(raw or ""))
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            output.append(value)
        if len(output) >= limit:
            break
    return output


def _extract_symptoms(content: str, limit: int = 8) -> list[str]:
    lines = [line.strip(" -*#>|\t") for line in str(content or "").splitlines()]
    output: list[str] = []
    for line in lines:
        compact = _compact_line(line)
        compact = re.sub(
            r"^(?:Expanded context:\s*|---\s*ANCHOR[^-]*---\s*)",
            "",
            compact,
            flags=re.IGNORECASE,
        )
        if len(compact) < 12 or not _SIGNAL_RE.search(compact):
            continue
        normalized = compact.casefold()
        if not any(
            normalized == item.casefold()
            or normalized in item.casefold()
            or item.casefold() in normalized
            for item in output
        ):
            output.append(compact)
        if len(output) >= limit:
            break
    if not output:
        for line in lines[:8]:
            compact = _compact_line(line)
            if len(compact) >= 20 and _SIGNAL_RE.search(compact):
                output.append(compact)
                break
    return output


def _extract_query_symptoms(question: str, *, clarification_required: bool) -> list[str]:
    if clarification_required:
        return []
    text = re.sub(r"\s+", " ", str(question or "")).strip(" ?.:")
    lower = text.casefold()
    output: list[str] = []
    if _SIGNAL_RE.search(text):
        output.append(text)
    if "power failure" in lower and any(term in lower for term in ("missing", "not generated", "not logged", "not recorded", "no record", "no entry")):
        phrase = "power failure event missing"
        if any(term in lower for term in ("restart", "reboot", "power up", "power on", "turn on")):
            phrase += " after restart"
        output.append(phrase)
    if "power failure event log" in lower and any(term in lower for term in ("missing", "no record", "no entry", "not recorded")):
        output.append("no entry in power failure event log")
    if "not generated" in lower:
        output.append("event not generated")
    if "not logged" in lower or "not recorded" in lower:
        output.append("event not recorded")
    return _unique_strings(output, limit=8)


def _canonical_token(value: str) -> str:
    token = value.lower()
    return _SYNONYMS.get(token, token)


def _tokens(text: str) -> set[str]:
    values = re.findall(r"[A-Za-z0-9]+", str(text or "").lower())
    output: set[str] = set()
    for value in values:
        canonical = _canonical_token(value)
        if len(canonical) > 2 and canonical not in _STOPWORDS:
            output.add(canonical)
    combined = str(text or "").lower()
    if any(phrase in combined for phrase in ("power on", "turn on", "powered on", "power up", "reboot")):
        output.add("restart")
    if any(phrase in combined for phrase in ("no record", "no entry", "no entries", "not generated", "not logged", "not recorded")):
        output.add("missing")
        output.add("record")
    if "power failure" in combined:
        output.update({"power", "failure"})
    if "event log" in combined:
        output.add("log")
    return output


def _has_any(text: str, patterns: Sequence[str]) -> bool:
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def symptom_signature(value: str | Sequence[str]) -> dict[str, list[str]]:
    """Extract a small, deterministic symptom signature from a query or Jira body.

    Product and meter-type tokens are intentionally excluded. Similarity must be
    driven by the failing object, log, observed outcome and execution context.
    """
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        text = "\n".join(str(item or "") for item in value)
    else:
        text = str(value or "")
    normalized = re.sub(r"\s+", " ", text).casefold()
    signature: dict[str, list[str]] = {
        "domains": [],
        "targets": [],
        "logs": [],
        "outcomes": [],
        "contexts": [],
        "qualifiers": [],
    }

    def add(field: str, token: str) -> None:
        if token not in signature[field]:
            signature[field].append(token)

    if _has_any(normalized, [r"power\s+failure", r"long\s+power\s+failure", r"power\s+down", r"power\s+off"]):
        add("domains", "power_failure")
    if _has_any(normalized, [r"firmware", r"\bfw\b", r"activation", r"upgrade", r"fu\s+differ"]):
        add("domains", "firmware_upgrade")
    if "watchdog" in normalized:
        add("domains", "watchdog")
    if _has_any(normalized, [r"neutral\s+current", r"missing\s+voltage", r"reverse\s+energy"]):
        add("domains", "electrical_event")

    if _has_any(normalized, [r"power\s*failure\s*event\s*log", r"power\s+failureevent\s+log"]):
        add("logs", "power_failure_event_log")
    if _has_any(normalized, [r"standard\s+event\s+log", r"standard\s+events?"]):
        add("logs", "standard_event_log")
    if _has_any(normalized, [r"power\s+quality\s+log", r"pq\s+log"]):
        add("logs", "power_quality_log")
    if _has_any(normalized, [r"load\s+profile", r"\blp[1-9]\b"]):
        add("logs", "load_profile")
    if "alarm register" in normalized or "alarm registre" in normalized:
        add("logs", "alarm_register")

    negative_record = _has_any(normalized, [
        r"no\s+records?", r"no\s+entr(?:y|ies)", r"not\s+(?:logged|recorded|saved|added)",
        r"missing\s+(?:record|entry|log)", r"aucun(?:e)?\s+(?:entrée|entree|trace)",
    ])
    event_missing = _has_any(normalized, [r"event\s+(?:is\s+)?missing", r"missing\s+(?:power\s+failure\s+)?event"])
    not_generated = event_missing or _has_any(normalized, [r"not\s+generated", r"isn.?t\s+generated", r"non\s+généré", r"non\s+genere"])
    not_incremented = _has_any(normalized, [r"not\s+increment(?:ed|ing)", r"isn.?t\s+increment", r"non\s+incrément", r"non\s+increment"])
    device_not_started = _has_any(normalized, [r"does\s+not\s+starts?", r"does\s+not\s+turn\s+on", r"meter\s+turns?\s+off", r"ne\s+démarre\s+pas"])
    duplicated = _has_any(normalized, [r"duplicat", r"repeated", r"multiple\s+occurrences?"])

    if negative_record:
        add("outcomes", "missing_record")
    if not_generated:
        add("outcomes", "event_not_generated")
    if not_incremented:
        add("outcomes", "counter_not_incremented")
    if device_not_started:
        add("outcomes", "device_not_started")
    if duplicated:
        add("outcomes", "duplicated_event")
    if _has_any(normalized, [r"failed", r"failure", r"\bnok\b", r"\bko\b"]):
        add("outcomes", "generic_failure")

    if "power_failure_event_log" in signature["logs"] and (negative_record or not_incremented):
        add("targets", "power_failure_log_entry")
    elif "power_failure" in signature["domains"] and (negative_record or not_generated):
        add("targets", "power_failure_event")
    if not_generated and "power_failure_event" not in signature["targets"]:
        add("targets", "event_generation")
    if not_incremented:
        add("targets", "failure_counter")
    if device_not_started:
        add("targets", "device_startup")
    if duplicated:
        add("targets", "event_deduplication")

    has_power_off = _has_any(normalized, [r"power\s+down", r"power\s+off", r"turn\s+off", r"turned\s+off"])
    has_power_on = _has_any(normalized, [r"power\s+up", r"power\s+on", r"turn\s+on", r"turned\s+on"])
    if has_power_off and has_power_on:
        add("contexts", "after_power_cycle")
    elif _has_any(normalized, [r"after\s+(?:restart|reboot)", r"when\s+the\s+meter\s+reboot"]):
        add("contexts", "after_restart")
    if _has_any(normalized, [r"modem.*reset", r"reset.*modem", r"p2p.*reset"]):
        add("contexts", "after_modem_reset")
    if _has_any(normalized, [r"firmware\s+(?:upgrade|activation)", r"fu\s+differ", r"activate\s+the\s+new\s+version"]):
        add("contexts", "during_firmware_upgrade")

    if _has_any(normalized, [r"event\s*1\s*(?:et|and|&)\s*2.*(?:displayed|generated)", r"standard\s+events?.*(?:displayed|generated)"]):
        add("qualifiers", "standard_events_present")
    if "power_failure_event_log" in signature["logs"] and negative_record:
        add("qualifiers", "target_log_empty")
    if re.search(r"\b4\s*(?:min|minute)", normalized):
        add("qualifiers", "duration_minutes")
    if re.search(r"\b40\s*(?:sec|second)", normalized):
        add("qualifiers", "duration_seconds")
    return signature


def _field_overlap(left: Sequence[str], right: Sequence[str]) -> bool:
    return bool(set(left) & set(right))


def symptom_match_details(
    symptoms: Sequence[str] | str,
    row: Mapping[str, Any],
    *,
    min_similarity: float = 0.22,
    min_core_dimensions: int = 2,
) -> dict[str, Any]:
    target = symptom_signature(symptoms)
    candidate = symptom_signature(_base_content(row))
    score = 0.0
    core_dimensions: list[str] = []

    target_targets = set(target["targets"])
    candidate_targets = set(candidate["targets"])
    if target_targets & candidate_targets:
        score += 0.35
        core_dimensions.append("target")
    elif (
        {"power_failure_log_entry", "power_failure_event"} & target_targets
        and {"power_failure_log_entry", "power_failure_event"} & candidate_targets
    ):
        score += 0.20
        core_dimensions.append("target_family")

    if _field_overlap(target["logs"], candidate["logs"]):
        score += 0.25
        core_dimensions.append("log")

    target_outcomes = set(target["outcomes"])
    candidate_outcomes = set(candidate["outcomes"])
    if target_outcomes & candidate_outcomes:
        score += 0.15
        core_dimensions.append("outcome")
    elif (
        target_outcomes & {"missing_record", "event_not_generated", "counter_not_incremented"}
        and candidate_outcomes & {"missing_record", "event_not_generated", "counter_not_incremented"}
    ):
        score += 0.08
        core_dimensions.append("outcome_family")

    if _field_overlap(target["domains"], candidate["domains"]):
        score += 0.10
    if _field_overlap(target["contexts"], candidate["contexts"]):
        score += 0.10
    elif "after_restart" in target["contexts"] and "after_power_cycle" in candidate["contexts"]:
        score += 0.06
    if _field_overlap(target["qualifiers"], candidate["qualifiers"]):
        score += 0.05

    # A generic ticket sharing only power/product vocabulary is not a similar incident.
    has_specific_target = bool(target["targets"] or target["logs"] or target["outcomes"])
    validated = bool(
        has_specific_target
        and score >= float(min_similarity)
        and len(core_dimensions) >= max(1, int(min_core_dimensions))
    )
    return {
        "score": max(0.0, min(1.0, score)),
        "validated": validated,
        "core_dimensions": core_dimensions,
        "target_signature": target,
        "candidate_signature": candidate,
    }


def symptom_similarity(symptoms: Sequence[str], row: Mapping[str, Any]) -> float:
    return float(symptom_match_details(symptoms, row, min_core_dimensions=1)["score"])


def initial_semantic_memory(
    *,
    question: str,
    goal: str,
    state: Mapping[str, Any],
    force_sources: Sequence[str] | None = None,
    similar_incident_min_similarity: float = 0.22,
    similar_incident_min_core_dimensions: int = 2,
    max_facts: int = 24,
    max_symptoms: int = 12,
) -> dict[str, Any]:
    request = analyze_request(
        question=question,
        goal=goal,
        state=state,
        force_sources=force_sources,
    )
    unresolved = [
        *request["confirmed_issue_keys"],
        *request["candidate_issue_keys"],
        *request["technical_identifiers"],
    ]
    query_symptoms = _extract_query_symptoms(
        str(request.get("question") or question),
        clarification_required=bool(request.get("clarification_required")),
    )
    memory = {
        "version": "1.1.1",
        "similar_incident_min_similarity": float(similar_incident_min_similarity),
        "similar_incident_min_core_dimensions": max(1, int(similar_incident_min_core_dimensions)),
        "max_facts": max(1, int(max_facts)),
        "max_symptoms": max(1, int(max_symptoms)),
        "request_analysis": request,
        "confirmed_facts": [],
        "query_symptoms": query_symptoms,
        "symptoms": list(query_symptoms),
        "symptom_signature": symptom_signature(query_symptoms),
        "confirmed_identifiers": [],
        "unresolved_identifiers": _unique_strings(unresolved),
        "rejected_identifiers": [],
        "exact_lookup_status": {},
        "source_ticket": None,
        "product_context": {
            "requested_product": request.get("requested_product"),
            "effective_product": request.get("effective_product"),
            "product_provenance": request.get("product_provenance"),
            "effective_meter_type": request.get("effective_meter_type"),
            "meter_type_provenance": request.get("meter_type_provenance"),
            "ticket_products": [],
            "conflict": False,
        },
        "subgoals": deepcopy(request.get("subgoals") or []),
        "exclusions": list(request.get("exclude_issue_keys") or []),
        "accepted_evidence_refs": [],
        "rejected_evidence_refs": [],
        "attempts_summary": [],
        "clarification_required": bool(request.get("clarification_required")),
        "clarification_fields": list(request.get("clarification_fields") or []),
        "remaining_gaps": [],
        "planner_summary": {},
    }
    return refresh_planner_summary(memory)


def _set_lookup_status(memory: dict[str, Any], identifier: str, source: str, found: bool) -> None:
    statuses = dict(memory.get("exact_lookup_status") or {})
    statuses[identifier] = {"source": source, "status": "found" if found else "not_found"}
    memory["exact_lookup_status"] = statuses
    confirmed = list(memory.get("confirmed_identifiers") or [])
    unresolved = list(memory.get("unresolved_identifiers") or [])
    rejected = list(memory.get("rejected_identifiers") or [])
    if found:
        confirmed.append(identifier)
        rejected = [value for value in rejected if value.casefold() != identifier.casefold()]
        unresolved = [value for value in unresolved if value.casefold() != identifier.casefold()]
    else:
        rejected.append(identifier)
        unresolved = [value for value in unresolved if value.casefold() != identifier.casefold()]
    memory["confirmed_identifiers"] = _unique_strings(confirmed)
    memory["unresolved_identifiers"] = _unique_strings(unresolved)
    memory["rejected_identifiers"] = _unique_strings(rejected)


def _update_exact_statuses(memory: dict[str, Any], tool_outputs: Sequence[Mapping[str, Any]]) -> None:
    for output in tool_outputs:
        if str(output.get("mode") or "").lower() != "exact":
            continue
        query = str(output.get("query") or "").strip()
        if not query:
            continue
        source = "jira" if str(output.get("tool")) == "Search_Jira" else "faiss"
        _set_lookup_status(memory, query, source, int(output.get("result_count") or 0) > 0)


def _find_source_ticket(memory: dict[str, Any], evidence: Sequence[Mapping[str, Any]]) -> None:
    request = memory.get("request_analysis") if isinstance(memory.get("request_analysis"), Mapping) else {}
    source_key = str(request.get("source_issue_key") or "").upper()
    if not source_key:
        return
    for row in evidence:
        if _issue_key(row) != source_key:
            continue
        content = _base_content(row)
        products = _metadata_list(row, "products", "product")
        meter_types = _metadata_list(row, "meter_types", "meter_type")
        symptoms = _extract_symptoms(content)
        memory["source_ticket"] = {
            "issue_key": source_key,
            "products": products,
            "meter_types": meter_types,
            "symptoms": symptoms,
            "symptom_signature": symptom_signature(symptoms or content),
            "summary": _compact_line(content.splitlines()[0] if content.splitlines() else content),
        }
        memory["symptoms"] = _unique_strings(
            [*memory.get("query_symptoms", []), *symptoms],
            limit=int(memory.get("max_symptoms") or 12),
        )
        memory["symptom_signature"] = symptom_signature(memory["symptoms"])
        memory["confirmed_facts"] = _unique_strings(
            [
                *memory.get("confirmed_facts", []),
                f"Exact Jira issue {source_key} was retrieved.",
                *symptoms,
            ],
            limit=int(memory.get("max_facts") or 24),
        )
        context = dict(memory.get("product_context") or {})
        context["ticket_products"] = products
        requested = str(context.get("requested_product") or "").upper()
        normalized_products = {value.upper() for value in products}
        context["conflict"] = bool(requested and normalized_products and requested not in normalized_products)
        memory["product_context"] = context
        break


def _subgoal(memory: dict[str, Any], subgoal_id: str, status: str, evidence_refs: Sequence[str] | None = None) -> None:
    rows = [dict(row) for row in memory.get("subgoals", []) if isinstance(row, Mapping)]
    for row in rows:
        if row.get("id") == subgoal_id:
            row["status"] = status
            if evidence_refs:
                row["evidence_refs"] = list(dict.fromkeys(str(value) for value in evidence_refs if str(value)))
    memory["subgoals"] = rows


def _target_tokens(memory: Mapping[str, Any]) -> set[str]:
    request = memory.get("request_analysis") if isinstance(memory.get("request_analysis"), Mapping) else {}
    return _tokens(" ".join([
        str(request.get("question") or ""),
        str(request.get("goal") or ""),
        *list(memory.get("symptoms") or []),
    ]))


def _overlap(memory: Mapping[str, Any], row: Mapping[str, Any]) -> float:
    target = _target_tokens(memory)
    candidate = _tokens(_content(row))
    if not target or not candidate:
        return 0.0
    return len(target & candidate) / max(1, min(len(target), 20))


def _product_row_relevant(memory: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    request = memory.get("request_analysis") if isinstance(memory.get("request_analysis"), Mapping) else {}
    content = _content(row).casefold()
    score = float(row.get("semantic_relevance", row.get("rerank_score", row.get("score", 0))) or 0)
    overlap = _overlap(memory, row)
    exact_identifier_hit = any(
        str(identifier).casefold().replace("_", " ").replace("-", " ")
        in content.replace("_", " ").replace("-", " ")
        for identifier in request.get("technical_identifiers") or []
    )
    question = str(request.get("question") or "").casefold()
    if "power failure" in question:
        domain_hit = any(phrase in content for phrase in ("power failure", "power down", "power up", "power grid"))
        if not domain_hit:
            return False
    return bool(exact_identifier_hit or (score >= 0.08 and overlap >= 0.12))


def _update_subgoals(memory: dict[str, Any], evidence: Sequence[Mapping[str, Any]]) -> None:
    request = memory.get("request_analysis") if isinstance(memory.get("request_analysis"), Mapping) else {}
    source_key = str(request.get("source_issue_key") or "").upper()
    jira_rows = [row for row in evidence if str(row.get("source_type") or "").lower() == "jira"]
    faiss_rows = [row for row in evidence if str(row.get("source_type") or "").lower() != "jira"]

    if source_key:
        exact_refs = [_ref(row) for row in jira_rows if _issue_key(row) == source_key and _ref(row)]
        if exact_refs:
            _subgoal(memory, "exact_issue", "completed", exact_refs)
        elif memory.get("exact_lookup_status", {}).get(source_key, {}).get("status") == "not_found":
            _subgoal(memory, "exact_issue", "not_found")

    for identifier in request.get("technical_identifiers") or []:
        normalized = str(identifier).casefold().replace("_", " ").replace("-", " ")
        refs = []
        for row in faiss_rows:
            content = _base_content(row).casefold().replace("_", " ").replace("-", " ")
            if normalized and normalized in content:
                refs.append(_ref(row))
        refs = [value for value in refs if value]
        if refs:
            _subgoal(memory, "exact_definition", "completed", refs)
        elif memory.get("exact_lookup_status", {}).get(identifier, {}).get("status") == "not_found":
            _subgoal(memory, "exact_definition", "not_found")

    relevant_faiss = [row for row in faiss_rows if _product_row_relevant(memory, row)]
    if relevant_faiss:
        refs = [_ref(row) for row in relevant_faiss[:3] if _ref(row)]
        _subgoal(memory, "product_behavior", "completed", refs)
        _subgoal(memory, "product_evidence", "completed", refs)

    relevant_jira = [
        row for row in jira_rows
        if _overlap(memory, row) >= 0.12
        or symptom_match_details(memory.get("symptoms") or [], row, min_core_dimensions=1)["score"] >= 0.18
    ]
    if relevant_jira:
        refs = [_ref(row) for row in relevant_jira[:3] if _ref(row)]
        _subgoal(memory, "historical_incidents", "completed", refs)
        _subgoal(memory, "incident_evidence", "completed", refs)

    if request.get("asks_similar_incidents"):
        target_symptoms = list(memory.get("symptoms") or memory.get("query_symptoms") or [])
        threshold = float(memory.get("similar_incident_min_similarity") or 0.22)
        min_core = int(memory.get("similar_incident_min_core_dimensions") or 2)
        matches: list[tuple[float, str, list[str]]] = []
        for row in jira_rows:
            key = _issue_key(row)
            if key and source_key and key == source_key:
                continue
            details = symptom_match_details(
                target_symptoms, row, min_similarity=threshold, min_core_dimensions=min_core
            )
            if details["validated"]:
                ref = _ref(row) or key or ""
                if ref:
                    matches.append((float(details["score"]), ref, list(details["core_dimensions"])))
        if matches:
            matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
            refs = [ref for _, ref, _ in matches[:3]]
            _subgoal(memory, "similar_incidents", "completed", refs)
            for row in memory.get("subgoals", []):
                if isinstance(row, dict) and row.get("id") == "similar_incidents":
                    row["validated"] = True
                    row["validation_method"] = "structured_symptom_signature"
                    row["validated_matches"] = [
                        {"ref_id": ref, "score": round(score, 6), "core_dimensions": dims}
                        for score, ref, dims in matches[:3]
                    ]
        elif evidence:
            _subgoal(memory, "similar_incidents", "missing")
            for row in memory.get("subgoals", []):
                if isinstance(row, dict) and row.get("id") == "similar_incidents":
                    row["validated"] = False
                    row.pop("evidence_refs", None)


def _update_evidence_memory(memory: dict[str, Any], evidence: Sequence[Mapping[str, Any]]) -> None:
    accepted = {str(value) for value in memory.get("accepted_evidence_refs") or [] if str(value)}
    rejected = {str(value) for value in memory.get("rejected_evidence_refs") or [] if str(value)}
    facts = list(memory.get("confirmed_facts") or [])
    for row in evidence:
        ref = _ref(row)
        score = float(row.get("semantic_relevance", row.get("rerank_score", row.get("score", 0))) or 0)
        role = str(row.get("evidence_role") or "")
        explicit_accept = bool(row.get("evidence_accepted")) or role in {"exact_source_ticket", "similar_incident"}
        explicit_reject = bool(row.get("evidence_rejected"))
        accepted_now = explicit_accept or (not explicit_reject and score >= 0.15)
        rejected_now = explicit_reject or (not explicit_accept and score < 0.08)
        if ref and accepted_now:
            accepted.add(ref)
            rejected.discard(ref)
        elif ref and rejected_now:
            rejected.add(ref)
            accepted.discard(ref)
        if accepted_now:
            content = _base_content(row)
            first = next((line.strip() for line in content.splitlines() if line.strip()), "")
            if first:
                facts.append(_compact_line(first))
            facts.extend(_extract_symptoms(content, limit=2))
    # A ref can never be both accepted and rejected. Explicit rejection wins only when
    # it was processed after an earlier raw acceptance; explicit acceptance removes it.
    rejected -= accepted
    memory["accepted_evidence_refs"] = _unique_strings(sorted(accepted), limit=32)
    memory["rejected_evidence_refs"] = _unique_strings(sorted(rejected), limit=32)
    memory["confirmed_facts"] = _unique_strings(facts, limit=int(memory.get("max_facts") or 24))


def _remaining_gaps(memory: dict[str, Any]) -> list[str]:
    if memory.get("clarification_required"):
        return ["The event identifier and execution context are missing."]
    gaps: list[str] = []
    product = memory.get("product_context") if isinstance(memory.get("product_context"), Mapping) else {}
    if product.get("conflict"):
        requested = product.get("requested_product")
        ticket_products = ", ".join(product.get("ticket_products") or [])
        gaps.append(f"Requested product {requested} conflicts with the exact Jira issue product ({ticket_products}).")
    messages = {
        "exact_issue": "The exact Jira issue was not found.",
        "exact_definition": "The exact technical identifier definition was not found.",
        "product_behavior": "Relevant product documentation was not found.",
        "similar_incidents": "No distinct Jira incident with the same main symptoms was found.",
        "historical_incidents": "No relevant historical Jira incident was found.",
    }
    for row in memory.get("subgoals", []):
        if not isinstance(row, Mapping) or not row.get("required"):
            continue
        status = str(row.get("status") or "pending")
        if status == "completed":
            continue
        subgoal_id = str(row.get("id") or "")
        gaps.append(messages.get(subgoal_id, f"Required subgoal is incomplete: {subgoal_id}."))
    return _unique_strings(gaps, limit=12)


def refresh_planner_summary(memory: Mapping[str, Any]) -> dict[str, Any]:
    result = deepcopy(dict(memory))
    result["remaining_gaps"] = _remaining_gaps(result)
    ticket = result.get("source_ticket") if isinstance(result.get("source_ticket"), Mapping) else {}
    request = result.get("request_analysis") if isinstance(result.get("request_analysis"), Mapping) else {}
    result["planner_summary"] = {
        "confirmed_identifiers": list(result.get("confirmed_identifiers") or [])[:10],
        "unresolved_identifiers": list(result.get("unresolved_identifiers") or [])[:10],
        "rejected_identifiers": list(result.get("rejected_identifiers") or [])[:10],
        "source_issue_key": ticket.get("issue_key") or request.get("source_issue_key"),
        "confirmed_issue_keys": list(request.get("confirmed_issue_keys") or [])[:6],
        "candidate_issue_keys": list(request.get("candidate_issue_keys") or [])[:6],
        "exact_lookup_status": dict(result.get("exact_lookup_status") or {}),
        "query_symptoms": list(result.get("query_symptoms") or [])[:8],
        "source_ticket_symptoms": list(ticket.get("symptoms") or [])[:8],
        "symptoms": list(result.get("symptoms") or [])[:8],
        "symptom_signature": dict(result.get("symptom_signature") or {}),
        "confirmed_facts": list(result.get("confirmed_facts") or [])[:10],
        "accepted_evidence_refs": list(result.get("accepted_evidence_refs") or [])[:10],
        "rejected_evidence_refs": list(result.get("rejected_evidence_refs") or [])[:10],
        "product_conflict": bool((result.get("product_context") or {}).get("conflict")),
        "context_provenance": {
            "product": request.get("product_provenance"),
            "meter_type": request.get("meter_type_provenance"),
        },
        "subgoals": [
            {
                "id": row.get("id"),
                "source": row.get("source"),
                "required": row.get("required"),
                "status": row.get("status"),
            }
            for row in result.get("subgoals", []) if isinstance(row, Mapping)
        ],
        "exclusions": list(result.get("exclusions") or [])[:8],
        "remaining_gaps": list(result.get("remaining_gaps") or [])[:8],
        "clarification_required": bool(result.get("clarification_required")),
        "exact_issue_lookup_only": bool(request.get("exact_issue_lookup_only")),
        "allow_semantic_broadening": bool(request.get("allow_semantic_broadening", True)),
    }
    return result


def update_semantic_memory(
    memory: Mapping[str, Any],
    *,
    tool_outputs: Sequence[Mapping[str, Any]] | None = None,
    evidence: Sequence[Mapping[str, Any]] | None = None,
    iteration: int | None = None,
    classify_evidence: bool = True,
    evaluate_subgoals: bool = True,
) -> dict[str, Any]:
    result = deepcopy(dict(memory))
    outputs = [dict(row) for row in (tool_outputs or []) if isinstance(row, Mapping)]
    rows = [dict(row) for row in (evidence or []) if isinstance(row, Mapping)]
    _update_exact_statuses(result, outputs)
    _find_source_ticket(result, rows)
    if classify_evidence:
        _update_evidence_memory(result, rows)
    if evaluate_subgoals:
        _update_subgoals(result, rows)
    attempts = list(result.get("attempts_summary") or [])
    for row in outputs:
        if not str(row.get("tool") or "").startswith("Search_"):
            continue
        attempts.append({
            "iteration": iteration,
            "tool": row.get("tool"),
            "query": row.get("query"),
            "mode": row.get("mode"),
            "metadata_filters": dict(row.get("metadata_filters") or {}) if isinstance(row.get("metadata_filters"), Mapping) else {},
            "result_count": row.get("result_count", 0),
            "retry_type": row.get("retry_type"),
        })
    result["attempts_summary"] = attempts[-20:]
    return refresh_planner_summary(result)


def compact_semantic_memory(memory: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(memory, Mapping):
        return {}
    summary = memory.get("planner_summary")
    return dict(summary) if isinstance(summary, Mapping) else refresh_planner_summary(memory).get("planner_summary", {})
