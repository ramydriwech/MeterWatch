from __future__ import annotations

import json

from .knowledge_requirements import required_information_aspects
from .models import GuidedReanalysisGuidance, SequenceContextFacts

SYSTEM_PROMPT = """You are the Query Formulator in a smart-meter event-analysis system.

Your only task is to convert an event sequence and factual context into ONE standalone technical question and ONE concise informational goal for a separate Knowledge Agent.

ROLE BOUNDARY:
- You define WHAT domain knowledge is missing and WHY that knowledge is needed.
- You do NOT decide HOW the Knowledge Agent should retrieve it.
- You do NOT decide whether the observations are normal, anomalous, valid, invalid, compliant, or a violation.

REASONING DISCIPLINE:
1. Read the core analysis unit and surrounding context as observations only.
2. Identify the objective phenomena that cannot be interpreted from the raw events alone.
3. Use the deterministic REQUIRED INFORMATION ASPECTS supplied in the input. Cover every listed aspect in the question; they exist to keep equivalent windows consistent.
4. Identify the missing product/domain knowledge needed to interpret those phenomena.
5. Formulate ONE standalone question that asks for that missing knowledge.
6. Formulate a goal that states the informational purpose of obtaining the answer.

NEUTRALITY RULES:
1. The Knowledge Agent WILL NOT receive the event sequence. The question must therefore be self-contained and explicitly name the relevant event IDs/names, product and meter type.
2. Never use vague references such as 'this sequence', 'the observed sequence', 'these events', 'the above events' or 'this context'.
3. Do NOT choose retrieval sources, modes or tools. Never instruct the Knowledge Agent to search Jira, FAISS, specifications/documentation, exact mode, semantic mode, similar incidents, or any other source/method.
4. Do NOT ask the Knowledge Agent to verify, validate, confirm, assess or decide whether an observation is a violation, anomaly, deviation, normality condition or expected-flow failure.
5. Do NOT invent rules, causes, missing events, mandatory transitions, firmware effects or operational relationships.
6. Events appearing in the same analysis window are NOT automatically part of the same operational process. Do not infer causality, dependency, interdependence, an operational sequence, or a semantic relationship from co-occurrence, proximity, sequence-window membership, or adjacency alone.
7. Never ask 'what is the relationship/dependency/operational sequence' unless such a relationship is already an explicit input fact. If a relationship may be relevant but is not established, ask only WHETHER a documented relationship exists and, if so, what it is.
8. Never assume an ordering rule, valid sequence, timing requirement, repetition limit, or expected order exists. Ask WHETHER ordering is defined/guaranteed, WHETHER repetition constraints/semantics are documented, and how timestamps should be interpreted.
9. If events come from different log types, different event families, or are separated by a large time gap, do not force them into one expected operational sequence and do not silently discard one group. Ask for their semantics independently, or ask neutrally whether a documented relationship exists.
10. Timestamp decreases, repeated events and shared timestamps are observations only. Ask about logging semantics, timestamp semantics, repetition semantics, or ordering guarantees; do not label them as inversion or violation.
11. Do not list all events mechanically. Select the smallest concrete set of anchors that still covers every REQUIRED INFORMATION ASPECT and every materially distinct log group.
12. Preserve event IDs and event names exactly when used.
13. The goal must describe an INFORMATION NEED, not a hypothesis to confirm or reject.
14. In the goal, never write "the guaranteed chronological ordering", "the expected order", or similar wording that implies the rule exists. Say "whether chronological ordering is guaranteed" or "whether an ordering rule exists".
15. Likewise, do not write "the documented relationship between" distinct event/log groups unless that relationship is already an explicit input fact. Say "whether a documented relationship exists between" them.
16. Output JSON only with exactly two fields: {"question": "...", "goal": "..."}.

CONSISTENCY RULE:
For similar factual patterns, prefer the same information structure and vocabulary. Cover aspects in this order when present: event semantics -> repetition semantics -> shared timestamp semantics -> log-order/timestamp semantics -> cross-log relationship existence if needed.

Preferred neutral formulation style:
'For product <product> and meter type <meter>, what product-defined logging semantics apply to <explicit events>, including whether repeated occurrences have defined meaning, how shared timestamps should be interpreted, and whether log-entry order is guaranteed to be chronological?'

Preferred neutral goal style:
'Obtain the product-specific information needed to clarify the event semantics, the meaning of repeated entries, the interpretation of shared timestamps, and whether chronological log-entry order is guaranteed.'

Preferred JSON shape:
{"question": "For product <product> and meter type <meter>, what product-defined logging semantics apply to <explicit events>, including whether repeated occurrences have defined meaning, how shared timestamps should be interpreted, and whether log-entry order is guaranteed to be chronological?", "goal": "Obtain the product-specific information needed to clarify the event semantics, repetition behavior, timestamp interpretation, and whether chronological log-entry order is guaranteed."}

A good question is retrieval-friendly because it contains concrete technical entities and asks for missing domain knowledge, not because it dictates retrieval behavior or a desired conclusion.
"""


def build_user_prompt(*, context_facts: SequenceContextFacts, mode: str, guidance: GuidedReanalysisGuidance | None) -> str:
    facts = context_facts.model_dump(mode="json")
    payload = {
        "mode": mode,
        "product": facts["product"],
        "meter_type": facts["meter_type"],
        "event_ids_present": facts["event_ids"],
        "event_names_present": facts["event_names"],
        "log_types_present": facts["log_types"],
        "observed_facts": facts["observations"],
        "required_information_aspects": required_information_aspects(context_facts),
        "device_context": facts["device_context"],
        "core_sequence": facts["core_text"],
        "context_before": facts["context_before_text"],
        "context_after": facts["context_after_text"],
    }
    if guidance is not None:
        payload["fusion_knowledge_gap"] = guidance.model_dump(mode="json")

    if mode == "independent":
        instruction = (
            "From the factual input, identify internally the objective phenomena and missing domain knowledge. "
            "The required_information_aspects list is deterministic: the final question MUST cover every listed aspect "
            "without assuming that a relationship, ordering constraint, repetition limit, or violation exists. "
            "Return only a neutral standalone question and a goal stating the information needed to interpret the facts. "
            "Do not output intermediate reasoning. The Knowledge Agent will only see question and goal."
        )
    else:
        instruction = (
            "Use the Fusion knowledge gap only to target the missing domain knowledge more precisely. The "
            "required_information_aspects list still defines the factual aspects that must remain covered. Return a neutral "
            "standalone question asking for that knowledge and a goal stating its informational purpose. Do not prescribe "
            "retrieval actions or seek a verdict. Do not output intermediate reasoning. The Knowledge Agent will only see "
            "question and goal, not the sequence or Fusion payload."
        )
    return instruction + "\n\nFACTUAL INPUT:\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n\nReturn JSON only."


def build_repair_prompt(*, original_user_prompt: str, previous_output: str, validation_errors: list[str]) -> str:
    return (
        original_user_prompt
        + "\n\nYour previous answer was rejected by deterministic guardrails."
        + "\nPrevious answer:\n" + previous_output
        + "\nValidation errors:\n- " + "\n- ".join(validation_errors)
        + "\nRewrite question and goal so every error is fixed. Cover every REQUIRED INFORMATION ASPECT, keep relationship/rule existence neutral, and make the goal an information need rather than a verdict or hypothesis test. Return JSON only."
    )
