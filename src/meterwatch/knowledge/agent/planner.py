from __future__ import annotations

import hashlib
import json
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

import httpx
from pydantic import ValidationError

from .models import RetrievalPlan, RetrievalStep

DEFAULT_OLLAMA_PLANNER_MODEL = "qwen3:4b-instruct"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

_ISSUE_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]+-\d+\b", re.IGNORECASE)

_ALLOWED_MODES: dict[str, set[str]] = {
    "Search_FAISS": {"semantic", "exact", "lexical", "hybrid"},
    "Search_Jira": {"exact", "text", "semantic", "auto"},
}

_PLAN_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "strategy": {"type": "string"},
        "steps": {
            "type": "array",
            "minItems": 1,
            "maxItems": 4,
            "items": {
                "type": "object",
                "properties": {
                    "tool": {"type": "string", "enum": ["Search_FAISS", "Search_Jira"]},
                    "query": {"type": "string", "minLength": 1},
                    "mode": {
                        "type": "string",
                        "enum": ["semantic", "exact", "lexical", "hybrid", "text", "auto"],
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 30},
                    "metadata_filters": {"type": "object"},
                    "reason": {"type": "string"},
                },
                "required": ["tool", "query", "mode", "top_k", "metadata_filters", "reason"],
                "additionalProperties": False,
            },
        },
        "notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["strategy", "steps", "notes"],
    "additionalProperties": False,
}

_SYSTEM_PROMPT = """You are the retrieval planner of a Knowledge Agent for smart-meter anomaly analysis.
Create a retrieval plan only; never answer the business question.
You may use only these tools and modes:
- Search_FAISS: semantic, exact, lexical, hybrid
- Search_Jira: exact, text, semantic, auto
Return one JSON object matching the supplied schema.
Use exact search only when the query contains a real technical identifier, issue key, event code, COSEM/OBIS reference, structured version, or precise constant.
Never use Search_Jira exact for a normal natural-language question; use text, semantic, or auto instead.
Use hybrid search for questions mixing technical terms and conceptual meaning.
When the objective asks for rules, specifications, requirements, exceptions, or allowed behavior, include Search_FAISS.
When the objective asks for historical incidents, Jira, known issues, resolutions, root causes, or workarounds, include Search_Jira.
Respect force_sources. Do not invent tools, modes, products, meter types, issue keys, facts, or metadata fields.
Metadata policy:
- Search_FAISS product is selected by the product index; do not add product or analysis_id as metadata filters.
- Search_FAISS safe metadata fields are: meter_type, source, event_id, event_code, event_name, group, spec_file, chunk_id, issue_key.
- Search_Jira safe metadata fields are: issue_key, issue_id, summary, priority, reporter, labels, product, meter_type, source_files.
- Never use analysis_id, run_id, field/value pairs, action, context, category, post_restart_behavior, or function expressions such as starts_with(...).
- For Search_Jira exact with an issue key, use metadata_filters={} because the key is already unique.
Review context.previous_attempts and context.semantic_memory. Use symptoms (query-derived or source-ticket-derived), unresolved identifiers, exclusions, product conflicts, and pending subgoals.
Never invent a symptom, identifier, label, event code, file name, product, or metadata value. Every metadata value must be copied from the request context or semantic_memory.
A Jira issue key must be routed to Search_Jira exact and preserved character-for-character. Never use a Jira key as a FAISS event_code.
For similar incidents with a source Jira key, retrieve that key alone first. Do not search for similar incidents until semantic_memory.source_ticket_symptoms is populated.
For similar incidents, never filter by the source issue_key; build the query from semantic_memory.symptoms and exclude the source issue from final evidence.
When semantic_memory.exact_issue_lookup_only is true, plan only the exact Jira lookup and never broaden after a miss.
Never repeat the same filtered request after it returned zero results; remove or relax its filters.
Prefer 2 or 3 focused steps; never return more than 4.
""".strip()


def _stable_id(*parts: Any, prefix: str = "plan", length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]}"


def _step_id(iteration: int, index: int, tool: str, query: str) -> str:
    return _stable_id(iteration, index, tool, query, prefix="step", length=12)


def _unique_steps(steps: Sequence[RetrievalStep]) -> list[RetrievalStep]:
    seen: set[tuple[str, str, str]] = set()
    output: list[RetrievalStep] = []
    for step in steps:
        key = (step.tool, step.mode, step.query.casefold())
        if key in seen:
            continue
        seen.add(key)
        output.append(step)
    return output


def _context_suffix(context: Mapping[str, Any], *, include_meter_ids: bool) -> str:
    parts: list[str] = []
    product = str(context.get("product") or "").strip()
    meter_type = str(context.get("meter_type") or "").strip()
    if product:
        parts.append(product.upper())
    if meter_type:
        parts.append(meter_type)
    if include_meter_ids:
        parts.extend(str(value) for value in context.get("meter_ids", [])[:1])
    return " ".join(parts)


def _metadata_filters(context: Mapping[str, Any], *, broad: bool = False) -> dict[str, Any]:
    if broad:
        return {}
    filters: dict[str, Any] = {}
    if context.get("meter_type"):
        filters["meter_type"] = context["meter_type"]
    return filters


def _normalize_local_ollama_url(value: str) -> str:
    text = str(value or DEFAULT_OLLAMA_BASE_URL).strip().rstrip("/")
    if not re.match(r"^https?://", text, flags=re.IGNORECASE):
        text = f"http://{text}"
    return text


def _extract_response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, Mapping):
        message = response.get("message")
        if isinstance(message, Mapping):
            return str(message.get("content") or "")
        return str(response.get("response") or response.get("content") or response.get("text") or "")
    return str(getattr(response, "text", None) or "")


class Planner(Protocol):
    backend_name: str

    def create_plan(
        self,
        context: Mapping[str, Any],
        *,
        faiss_top_k: int,
        jira_top_k: int,
        expand_top_n: int,
        rerank_top_k: int,
        force_sources: Sequence[str] | None = None,
    ) -> RetrievalPlan: ...


class RuleBasedPlanner:
    """Deterministic planner driven by request analysis and semantic working memory."""

    backend_name = "rules"

    def create_plan(
        self,
        context: Mapping[str, Any],
        *,
        faiss_top_k: int,
        jira_top_k: int,
        expand_top_n: int,
        rerank_top_k: int,
        force_sources: Sequence[str] | None = None,
    ) -> RetrievalPlan:
        iteration = int(context.get("iteration") or 1)
        question = str(context.get("question") or "").strip()
        goal = str(context.get("goal") or "").strip()
        semantic = context.get("semantic_memory") if isinstance(context.get("semantic_memory"), Mapping) else {}
        subgoals = [row for row in semantic.get("subgoals", []) if isinstance(row, Mapping)]
        pending = {str(row.get("id")) for row in subgoals if str(row.get("status") or "pending") != "completed"}
        required = {str(row.get("source")) for row in subgoals if row.get("required") and str(row.get("status") or "pending") != "completed"}
        forced = {str(value).strip().lower() for value in (force_sources or []) if str(value).strip()}
        allow_faiss = not forced or bool(forced & {"faiss", "knowledge_base", "spec", "specification", "docs", "documents"})
        allow_jira = not forced or bool(forced & {"jira", "issues", "history", "historical"})
        issue_keys = [match.group(0).upper() for match in _ISSUE_KEY_RE.finditer(question + " " + goal)]
        candidate_key = str(semantic.get("source_issue_key") or (issue_keys[0] if issue_keys else "")).strip().upper()
        unresolved = [str(value) for value in semantic.get("unresolved_identifiers", []) if str(value).strip()]
        rejected = {str(value).casefold() for value in semantic.get("rejected_identifiers", [])}
        technical = [str(value) for value in context.get("technical_terms", []) if str(value).strip()]
        technical = [value for value in technical if not _ISSUE_KEY_RE.fullmatch(value)]
        symptoms = [str(value) for value in (semantic.get("symptoms") or semantic.get("source_ticket_symptoms") or semantic.get("query_symptoms") or []) if str(value).strip()]
        exclusions = [str(value) for value in semantic.get("exclusions", []) if str(value).strip()]
        suffix = _context_suffix(context, include_meter_ids=iteration == 1)
        full_query = " ".join(part for part in (question, suffix) if part).strip()
        filters = _metadata_filters(context, broad=iteration > 1)
        steps: list[RetrievalStep] = []

        def add(tool: str, query: str, mode: str, top_k: int, reason: str, metadata: Mapping[str, Any] | None = None) -> None:
            if tool == "Search_FAISS" and not allow_faiss:
                return
            if tool == "Search_Jira" and not allow_jira:
                return
            steps.append(RetrievalStep(
                step_id=_step_id(iteration, len(steps) + 1, tool, query),
                tool=tool, query=query, mode=mode, top_k=top_k,
                metadata_filters=dict(metadata or {}), reason=reason,
            ))

        # Exact Jira identifiers are always resolved by Jira and never by FAISS.
        if candidate_key and candidate_key.casefold() not in rejected and allow_jira:
            exact_status = semantic.get("exact_lookup_status", {}).get(candidate_key, {}).get("status") if isinstance(semantic.get("exact_lookup_status"), Mapping) else None
            if exact_status != "found" and (iteration == 1 or exact_status != "not_found"):
                add("Search_Jira", candidate_key, "exact", 1 if iteration == 1 else jira_top_k, "Resolve the Jira issue key without contextual filters.", {})

        # Exact technical definition path.
        if allow_faiss and ("exact_definition" in pending or (iteration == 1 and technical)):
            exact_identifier = next((value for value in unresolved if not _ISSUE_KEY_RE.fullmatch(value)), None)
            exact_identifier = exact_identifier or (technical[0] if technical else None)
            if exact_identifier and exact_identifier.casefold() not in rejected:
                exact_filters = dict(filters if iteration == 1 else {})
                event_match = re.fullmatch(r"event\s+(?:id\s+|code\s+|#\s*)?(\d+)", exact_identifier, re.IGNORECASE)
                if event_match:
                    exact_filters["event_id"] = int(event_match.group(1))
                add("Search_FAISS", exact_identifier, "exact", max(3, min(faiss_top_k, 8)), "Resolve the exact technical identifier before semantic broadening.", exact_filters)

        # Product documentation / expected behavior.
        if allow_faiss and ("faiss" in required or pending & {"product_behavior", "product_evidence", "exact_definition"} or not subgoals):
            doc_query = full_query
            if symptoms:
                doc_query = "product rules expected behavior " + " ; ".join(symptoms[:4])
            mode = "hybrid" if iteration == 1 else "semantic"
            add("Search_FAISS", doc_query, mode, faiss_top_k, "Retrieve product rules and expected behavior using grounded request or ticket symptoms.", filters if iteration == 1 else {})

        # Similar incidents must be driven by extracted symptoms, not by the source key alone.
        if allow_jira and "similar_incidents" in pending:
            if symptoms:
                query = " ; ".join(symptoms[:5])
                add("Search_Jira", query, "text", jira_top_k, f"Find distinct Jira incidents sharing the extracted source-ticket symptoms; exclude {', '.join(exclusions) or 'the source ticket'}.", {})
            elif not candidate_key:
                add("Search_Jira", full_query, "text", jira_top_k, "Search for similar historical symptoms because no source ticket is available.", filters if iteration == 1 else {})

        if allow_jira and ("historical_incidents" in pending or "incident_evidence" in pending or (not subgoals and iteration == 1)):
            query = " ; ".join(symptoms[:5]) if symptoms else full_query
            add("Search_Jira", query, "auto" if technical and iteration == 1 else "text", jira_top_k, "Retrieve historical Jira incidents using grounded symptoms and context.", filters if iteration == 1 else {})

        # Candidate issue key not found: preserve it, then search symptoms independently.
        if allow_jira and candidate_key and candidate_key.casefold() in rejected and not symptoms:
            prefix, _, number = candidate_key.partition("-")
            fuzzy_query = f"{prefix} {number}".strip()
            add("Search_Jira", fuzzy_query, "text", jira_top_k, "The candidate key was not found exactly; search its preserved prefix and numeric part for close references.", {})
            query = re.sub(r"\b[A-Z][A-Z0-9]+-\d+\b", "", full_query).strip() or "known incident related to the described symptoms"
            add("Search_Jira", query, "text", jira_top_k, "Search the user-described symptoms independently from the unverified candidate key.", {})

        steps = _unique_steps(steps)[:4]
        if not steps:
            # Safe fallback for a well-formed, non-ambiguous request.
            if allow_faiss:
                add("Search_FAISS", full_query, "hybrid", faiss_top_k, "General product-knowledge fallback.", {})
            elif allow_jira:
                add("Search_Jira", full_query, "text", jira_top_k, "General Jira fallback.", {})
            steps = _unique_steps(steps)[:4]
        if not steps:
            raise ValueError("The retrieval plan contains no enabled source.")

        strategy = "semantic_memory_gap_focused" if iteration > 1 else "semantic_memory_precision_first"
        plan_id = _stable_id(iteration, goal, question, json.dumps([step.model_dump() for step in steps], sort_keys=True))
        return RetrievalPlan(
            plan_id=plan_id, iteration=iteration, goal=goal, question=question,
            strategy=strategy, planner_backend=self.backend_name, steps=steps,
            expand_top_n=expand_top_n, rerank_top_k=rerank_top_k,
            required_sources=sorted(required),
            notes=["Planner used compact semantic_memory and pending subgoals."],
        )


class BaseLlmPlanner(ABC):
    backend_name = "llm"
    fallback_backend_name = "llm_fallback_rules"

    def __init__(self, *, model: str, fallback: Planner | None = None) -> None:
        if not str(model or "").strip():
            raise ValueError(f"planner_model is required for planner_backend='{self.backend_name}'.")
        self.model = str(model).strip()
        self.fallback = fallback

    @abstractmethod
    def _invoke(self, prompt: str) -> str:
        raise NotImplementedError

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if not match:
                raise ValueError("Planner did not return a JSON object.")
            payload = json.loads(match.group(0))
        if not isinstance(payload, dict):
            raise ValueError("Planner JSON must be an object.")
        return payload

    def _build_prompt(
        self,
        context: Mapping[str, Any],
        *,
        faiss_top_k: int,
        jira_top_k: int,
        force_sources: Sequence[str] | None,
    ) -> str:
        return json.dumps(
            {
                "task": "Create a retrieval plan, not an answer.",
                "context": dict(context),
                "constraints": {
                    "force_sources": list(force_sources or []),
                    "max_steps": 4,
                    "faiss_top_k": faiss_top_k,
                    "jira_top_k": jira_top_k,
                    "allowed_tools_and_modes": {
                        "Search_FAISS": ["semantic", "exact", "lexical", "hybrid"],
                        "Search_Jira": ["exact", "text", "semantic", "auto"],
                    },
                    "metadata_filter_policy": {
                        "Search_FAISS": [
                            "meter_type", "source", "event_id", "event_code", "event_name",
                            "group", "spec_file", "chunk_id", "issue_key",
                        ],
                        "Search_Jira": [
                            "issue_key", "issue_id", "summary", "priority", "reporter",
                            "labels", "product", "meter_type", "source_files",
                        ],
                        "forbidden": [
                            "analysis_id", "run_id", "field", "value", "action", "context",
                            "category", "post_restart_behavior", "function expressions",
                        ],
                        "exact_jira_issue_key_requires_empty_filters": True,
                        "metadata_values_must_be_grounded": True,
                        "jira_issue_keys_must_be_preserved_and_routed_to_jira": True,
                        "similar_search_must_not_pin_source_issue_key": True,
                        "source_ticket_must_be_resolved_before_similarity_search": True,
                        "exact_issue_lookup_only_is_terminal_on_miss": True,
                    },
                    "output_schema": _PLAN_JSON_SCHEMA,
                },
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _forced_source_allowed(tool: str, force_sources: Sequence[str] | None) -> bool:
        forced = {str(value).strip().lower() for value in (force_sources or []) if str(value).strip()}
        if not forced:
            return True
        if tool == "Search_FAISS":
            return bool(forced & {"faiss", "knowledge_base", "spec", "docs"})
        return bool(forced & {"jira", "issues", "history"})

    def _payload_to_plan(
        self,
        payload: Mapping[str, Any],
        context: Mapping[str, Any],
        *,
        faiss_top_k: int,
        jira_top_k: int,
        expand_top_n: int,
        rerank_top_k: int,
        force_sources: Sequence[str] | None,
    ) -> RetrievalPlan:
        iteration = int(context.get("iteration") or 1)
        steps: list[RetrievalStep] = []
        for index, row in enumerate(payload.get("steps") or [], start=1):
            if not isinstance(row, Mapping):
                continue
            tool = str(row.get("tool") or "").strip()
            query = str(row.get("query") or "").strip()
            mode = str(row.get("mode") or "").strip().lower()
            if tool not in _ALLOWED_MODES or not query or mode not in _ALLOWED_MODES[tool]:
                continue
            if not self._forced_source_allowed(tool, force_sources):
                continue
            default_top = faiss_top_k if tool == "Search_FAISS" else jira_top_k
            try:
                top_k = max(1, min(int(row.get("top_k") or default_top), 30))
            except (TypeError, ValueError):
                top_k = default_top
            filters = row.get("metadata_filters")
            steps.append(RetrievalStep(
                step_id=_step_id(iteration, index, tool, query),
                tool=tool,
                query=query,
                mode=mode,
                top_k=top_k,
                metadata_filters=dict(filters) if isinstance(filters, Mapping) else {},
                reason=str(row.get("reason") or "LLM-selected retrieval path"),
            ))
        steps = _unique_steps(steps)[:4]
        if not steps:
            raise ValueError("LLM planner returned no valid retrieval steps.")
        return RetrievalPlan(
            plan_id=_stable_id(
                iteration,
                context.get("goal"),
                context.get("question"),
                self.backend_name,
                json.dumps(dict(payload), sort_keys=True, default=str),
            ),
            iteration=iteration,
            goal=str(context.get("goal") or ""),
            question=str(context.get("question") or ""),
            strategy=str(payload.get("strategy") or "llm_planned"),
            planner_backend=self.backend_name,
            steps=steps,
            expand_top_n=expand_top_n,
            rerank_top_k=rerank_top_k,
            notes=[str(value) for value in payload.get("notes") or []],
        )

    def create_plan(
        self,
        context: Mapping[str, Any],
        *,
        faiss_top_k: int,
        jira_top_k: int,
        expand_top_n: int,
        rerank_top_k: int,
        force_sources: Sequence[str] | None = None,
    ) -> RetrievalPlan:
        prompt = self._build_prompt(
            context,
            faiss_top_k=faiss_top_k,
            jira_top_k=jira_top_k,
            force_sources=force_sources,
        )
        try:
            payload = self._extract_json(self._invoke(prompt))
            return self._payload_to_plan(
                payload,
                context,
                faiss_top_k=faiss_top_k,
                jira_top_k=jira_top_k,
                expand_top_n=expand_top_n,
                rerank_top_k=rerank_top_k,
                force_sources=force_sources,
            )
        except (
            ValueError,
            TypeError,
            httpx.HTTPError,
            ValidationError,
            json.JSONDecodeError,
            ImportError,
            RuntimeError,
            OSError,
        ) as exc:
            if self.fallback is None:
                raise
            plan = self.fallback.create_plan(
                context,
                faiss_top_k=faiss_top_k,
                jira_top_k=jira_top_k,
                expand_top_n=expand_top_n,
                rerank_top_k=rerank_top_k,
                force_sources=force_sources,
            )
            plan.notes.append(
                f"{self.backend_name} planner failed ({type(exc).__name__}); deterministic rules fallback was used."
            )
            plan.planner_backend = self.fallback_backend_name
            return plan


class OllamaPlanner(BaseLlmPlanner):
    backend_name = "ollama"
    fallback_backend_name = "ollama_fallback_rules"

    def __init__(
        self,
        *,
        model: str = DEFAULT_OLLAMA_PLANNER_MODEL,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        timeout: float = 120.0,
        client: Any | None = None,
        fallback: Planner | None = None,
    ) -> None:
        super().__init__(model=model or DEFAULT_OLLAMA_PLANNER_MODEL, fallback=fallback)
        self.base_url = _normalize_local_ollama_url(base_url)
        self.timeout = float(timeout)
        self.client = client

    def _invoke(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "format": _PLAN_JSON_SCHEMA,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            # A reasoning model would otherwise return its thinking trace in a
            # separate field and leave content empty, failing the plan parse.
            "think": False,
            "options": {"temperature": 0},
        }
        if self.client is not None:
            text = _extract_response_text(self.client(payload))
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(f"{self.base_url}/api/chat", json=payload)
                response.raise_for_status()
                text = _extract_response_text(response.json())
        if not text.strip():
            raise RuntimeError("Empty response from local Ollama planner.")
        return text


class GroqPlanner(BaseLlmPlanner):
    """Planner backed by an OpenAI-compatible API (Groq by default)."""

    backend_name = "groq"
    fallback_backend_name = "groq_fallback_rules"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout: float = 120.0,
        client: Any | None = None,
        fallback: Planner | None = None,
    ) -> None:
        from meterwatch.llm import resolve_model

        super().__init__(model=resolve_model("groq", model), fallback=fallback)
        self.timeout = float(timeout)
        self.client = client

    def _invoke(self, prompt: str) -> str:
        if self.client is not None:
            text = _extract_response_text(
                self.client({"model": self.model, "system_prompt": _SYSTEM_PROMPT, "user_prompt": prompt})
            )
        else:
            from meterwatch.llm import chat

            text = chat(
                backend="groq",
                model=self.model,
                system_prompt=_SYSTEM_PROMPT + " Return only one JSON object.",
                user_prompt=prompt,
                timeout=self.timeout,
                temperature=0.0,
                max_tokens=800,
                json_mode=True,
            )
        if not text.strip():
            raise RuntimeError("Empty response from Groq planner.")
        return text
