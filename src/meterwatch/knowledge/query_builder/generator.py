from __future__ import annotations

import re
from dataclasses import dataclass, field

from .guardrails import validate_generated_semantics
from .knowledge_requirements import event_anchors_by_log_type
from .models import GeneratedQuestionGoal, SequenceContextFacts
from .parser import parse_generated_question_goal
from .prompts import SYSTEM_PROMPT, build_repair_prompt, build_user_prompt


@dataclass
class GenerationResult:
    generated: GeneratedQuestionGoal
    attempts: int
    fallback_used: bool
    retry_reasons: list[dict[str, object]] = field(default_factory=list)


def _event_anchor_pairs(context: SequenceContextFacts) -> list[tuple[int | None, str | None]]:
    pairs: list[tuple[int | None, str | None]] = []
    max_len = max(len(context.event_ids), len(context.event_names))
    for idx in range(max_len):
        event_id = context.event_ids[idx] if idx < len(context.event_ids) else None
        name = context.event_names[idx] if idx < len(context.event_names) else None
        pairs.append((event_id, name))
    return pairs


def _format_anchor(pair: tuple[int | None, str | None]) -> str | None:
    event_id, name = pair
    if event_id is not None and name:
        return f"event {event_id} ({name})"
    if event_id is not None:
        return f"event {event_id}"
    if name:
        return name
    return None


def _select_fallback_anchors(context: SequenceContextFacts, max_items: int = 6) -> list[str]:
    pairs = _event_anchor_pairs(context)
    by_id = {event_id: (event_id, name) for event_id, name in pairs if event_id is not None}

    ranked_ids: list[int] = []
    for raw_id, _count in sorted(
        context.observations.repeated_event_ids.items(),
        key=lambda item: (-item[1], item[0]),
    ):
        try:
            event_id = int(raw_id)
        except (TypeError, ValueError):
            continue
        if event_id in by_id and event_id not in ranked_ids:
            ranked_ids.append(event_id)

    ordered_pairs: list[tuple[int | None, str | None]] = []
    for event_id in ranked_ids:
        pair = by_id[event_id]
        if pair not in ordered_pairs:
            ordered_pairs.append(pair)
    for pair in pairs:
        if pair not in ordered_pairs:
            ordered_pairs.append(pair)

    anchors: list[str] = []
    for pair in ordered_pairs:
        anchor = _format_anchor(pair)
        if anchor and anchor not in anchors:
            anchors.append(anchor)
        if len(anchors) >= max_items:
            break
    return anchors


def _grouped_fallback_subject(context: SequenceContextFacts) -> str | None:
    """Represent every observed event in heterogeneous windows without forcing a relationship.

    Full names are preferred when the resulting subject remains compact. If the list would
    become too long, every event is still preserved by ID and grouped under its log type.
    """
    groups = event_anchors_by_log_type(context)
    if len(groups) <= 1:
        return None

    full_parts: list[str] = []
    compact_parts: list[str] = []
    for log_type, pairs in groups.items():
        anchors = [anchor for pair in pairs if (anchor := _format_anchor(pair))]
        if anchors:
            full_parts.append(f"{log_type}: " + ", ".join(anchors))

        ids = [str(event_id) for event_id, _name in pairs if event_id is not None]
        names_without_ids = [name for event_id, name in pairs if event_id is None and name]
        compact_items: list[str] = []
        if ids:
            compact_items.append(", ".join(f"event ID {event_id}" for event_id in ids))
        if names_without_ids:
            compact_items.append("events " + ", ".join(names_without_ids))
        if compact_items:
            compact_parts.append(f"{log_type}: " + "; ".join(compact_items))

    full = "; ".join(full_parts)
    # Leave enough room for the required information-aspect clauses.
    if full and len(full) <= 430:
        return "events grouped by log type (" + full + ")"

    compact = "; ".join(compact_parts)
    if compact:
        return "events grouped by log type (" + compact + ")"
    return None


def _neutral_informational_goal(context: SequenceContextFacts) -> str:
    pieces = ["the documented event semantics and occurrence conditions"]
    observations = context.observations
    if observations.repeated_event_ids or observations.repeated_event_names:
        pieces.append("the meaning of repeated log entries")
    if observations.same_timestamp_groups:
        pieces.append("the interpretation of shared timestamps and timestamp granularity")
    if observations.timestamp_order_decreases:
        pieces.append("whether chronological log-entry order is guaranteed and how timestamp order should be interpreted")
    if len(context.log_types) > 1:
        pieces.append("whether any documented relationship exists between the distinct log groups")
    return "Obtain the product-specific information needed to clarify " + ", ".join(pieces) + "."


def _safe_deterministic_fallback(context: SequenceContextFacts) -> GeneratedQuestionGoal:
    grouped_subject = _grouped_fallback_subject(context)
    if grouped_subject:
        subject = grouped_subject
    else:
        anchors = _select_fallback_anchors(context)
        if anchors:
            subject = "the following logged events: " + ", ".join(anchors)
        elif context.log_types:
            subject = "records in the " + ", ".join(context.log_types[:2])
        else:
            subject = "the product's event logging records"

    aspects = ["their documented event semantics and occurrence conditions"]
    if context.observations.repeated_event_ids or context.observations.repeated_event_names:
        aspects.append("whether repeated occurrences are expected and what repeated entries represent")
    if context.observations.same_timestamp_groups:
        aspects.append("how shared timestamps and timestamp granularity should be interpreted")
    if context.observations.timestamp_order_decreases:
        aspects.append("whether log-entry order is guaranteed to be chronological and how event timestamps should be interpreted")
    if len(context.log_types) > 1:
        aspects.append("whether any documented relationship exists between the distinct log groups and, if so, what it is")

    detail = aspects[0] if len(aspects) == 1 else "; ".join(aspects)
    question = (
        f"For product {context.product} and meter type {context.meter_type}, what product-defined logging rules apply to "
        f"{subject}, including {detail}?"
    )

    # Pydantic caps question length at 900 chars. Heterogeneous windows can contain
    # many unique names, so retain every event ID and compact only names if necessary.
    if len(question) > 880 and len(context.log_types) > 1:
        groups = event_anchors_by_log_type(context)
        compact_parts = []
        for log_type, pairs in groups.items():
            ids = [str(event_id) for event_id, _name in pairs if event_id is not None]
            if ids:
                compact_parts.append(f"{log_type}: " + ", ".join(f"event ID {event_id}" for event_id in ids))
        compact_subject = "; ".join(compact_parts) or ", ".join(context.log_types)
        question = (
            f"For product {context.product} and meter type {context.meter_type}, what product-defined logging rules apply to "
            f"{compact_subject}, including {detail}?"
        )

    return GeneratedQuestionGoal(
        question=question,
        goal=_neutral_informational_goal(context),
    )


_FIXABLE_GOAL_ERROR_FRAGMENTS = (
    "Goal must state an information need",
    "Goal must explicitly express an informational purpose",
    "assume a semantic relationship",
    "assume an ordering rule",
    "chronological-order guarantee as an existing fact",
)


def _goal_needs_local_normalization(errors: list[str]) -> bool:
    return any(any(fragment in error for fragment in _FIXABLE_GOAL_ERROR_FRAGMENTS) for error in errors)


def _normalize_goal_if_safe(
    generated: GeneratedQuestionGoal,
    *,
    context: SequenceContextFacts,
    original_errors: list[str],
) -> GeneratedQuestionGoal:
    """Repair neutral goal wording locally before spending a second LLM call.

    This intentionally does not rewrite the question. It only replaces a goal when
    deterministic guardrails show that the goal is phrased as a decision, assumed
    relation/order, or non-informational task. The replacement is derived exclusively
    from objective context facts.
    """
    if not _goal_needs_local_normalization(original_errors):
        return generated

    candidate = GeneratedQuestionGoal(
        question=generated.question,
        goal=_neutral_informational_goal(context),
    )
    return candidate



_ASPECT_LOCAL_CLAUSES = {
    "event_semantics": "the documented meaning and occurrence conditions of the named events",
    "repetition_semantics": "whether repeated occurrences are defined or expected by the product and what repeated entries represent",
    "shared_timestamp_semantics": "how shared timestamps and timestamp granularity should be interpreted",
    "log_order_timestamp_semantics": "whether log-entry order is guaranteed to be chronological and how timestamp order should be interpreted",
}

def _missing_aspect_ids(errors: list[str]) -> list[str]:
    missing: list[str] = []
    for error in errors:
        match = re.search(r"required information aspect '([^']+)'", error)
        if match and match.group(1) not in missing:
            missing.append(match.group(1))
    return missing

def _append_question_clauses(question: str, clauses: list[str]) -> str:
    clauses = [clause for clause in clauses if clause]
    if not clauses:
        return question
    base = question.strip()
    if base.endswith("?"):
        base = base[:-1].rstrip()
    connector = ", including " if "including" not in base.casefold() else "; also clarify "
    addition = ", ".join(clauses)
    candidate = base + connector + addition + "?"
    return candidate

def _complete_missing_information_aspects(
    generated: GeneratedQuestionGoal,
    *,
    context: SequenceContextFacts,
    errors: list[str],
) -> GeneratedQuestionGoal:
    clauses = [
        _ASPECT_LOCAL_CLAUSES[aspect_id]
        for aspect_id in _missing_aspect_ids(errors)
        if aspect_id in _ASPECT_LOCAL_CLAUSES
    ]

    if any("distinct log group" in error for error in errors) and len(context.log_types) > 1:
        log_names = " and ".join(context.log_types[:3])
        clauses.append(
            f"whether a documented relationship exists between the {log_names} log groups and, if so, what it is"
        )

    if not clauses:
        return generated

    question = _append_question_clauses(generated.question, clauses)
    if len(question) > 900:
        return generated
    return GeneratedQuestionGoal(question=question, goal=generated.goal)

def generate_question_goal(
    *, client, context: SequenceContextFacts, mode: str, guidance,
    max_attempts: int = 2, allow_deterministic_fallback: bool = True,
) -> GenerationResult:
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1.")

    user_prompt = build_user_prompt(context_facts=context, mode=mode, guidance=guidance)
    previous_output, errors = "", []
    attempts_used = 0
    retry_reasons: list[dict[str, object]] = []

    for attempt in range(1, max_attempts + 1):
        attempts_used = attempt
        prompt = user_prompt if attempt == 1 else build_repair_prompt(
            original_user_prompt=user_prompt,
            previous_output=previous_output,
            validation_errors=errors,
        )
        try:
            previous_output = client.generate(system_prompt=SYSTEM_PROMPT, user_prompt=prompt)
            generated = parse_generated_question_goal(previous_output)
            errors = validate_generated_semantics(generated, context=context)
            if not errors:
                return GenerationResult(generated=generated, attempts=attempt, fallback_used=False, retry_reasons=retry_reasons)

            # Most first-pass failures observed in real runs were harmless goal wording
            # problems. Normalize those locally and preserve the LLM question. A second
            # LLM call is reserved for substantive question defects.
            normalized = _normalize_goal_if_safe(
                generated,
                context=context,
                original_errors=errors,
            )
            normalized_errors = validate_generated_semantics(normalized, context=context)

            # Deterministic information-aspect requirements should not cost another
            # LLM call when the first question merely omitted a clause. Append only
            # the objectively required neutral clauses; never add a verdict or a
            # retrieval strategy.
            completed = _complete_missing_information_aspects(
                normalized,
                context=context,
                errors=normalized_errors,
            )
            completed_errors = validate_generated_semantics(completed, context=context)
            if not completed_errors:
                return GenerationResult(generated=completed, attempts=attempt, fallback_used=False, retry_reasons=retry_reasons)
            errors = completed_errors
            if attempt < max_attempts:
                retry_reasons.append({"after_attempt": attempt, "errors": list(errors)})
        except Exception as exc:
            errors = [f"{type(exc).__name__}: {exc}"]
            previous_output = previous_output or ""
            if attempt < max_attempts:
                retry_reasons.append({"after_attempt": attempt, "errors": list(errors)})

    if allow_deterministic_fallback:
        fallback = _safe_deterministic_fallback(context)
        fallback_errors = validate_generated_semantics(fallback, context=context)
        if fallback_errors:
            raise RuntimeError(
                "LLM generation failed and deterministic fallback did not pass guardrails: "
                f"{fallback_errors}"
            )
        return GenerationResult(
            generated=fallback,
            attempts=attempts_used,
            fallback_used=True,
            retry_reasons=retry_reasons,
        )

    raise RuntimeError(
        f"LLM failed to produce a valid standalone question/goal after {max_attempts} attempt(s). "
        f"Last validation errors: {errors}"
    )
