from __future__ import annotations

import re
from typing import Iterable

from .knowledge_requirements import event_anchors_by_log_type, required_information_aspects
from .models import GeneratedQuestionGoal, GuidedReanalysisGuidance, SequenceContextFacts

DEICTIC_PATTERNS = [
    r"\bthis sequence\b", r"\bthe observed sequence\b", r"\bobserved sequence\b",
    r"\bthe above events?\b", r"\bthese events?\b", r"\bthe current sequence\b",
    r"\bthis context\b",
]
RETRIEVAL_STRATEGY_PATTERNS = [
    r"\bjira\b", r"\bfaiss\b", r"\bsearch[_ -]?jira\b", r"\bsearch[_ -]?faiss\b",
    r"\bsearch (?:the )?(?:specifications|specs|documentation)\b",
    r"\bretrieve (?:the )?(?:exact|jira|specification|specs|documentation)\b",
    r"\bexact mode\b", r"\bsemantic mode\b", r"\bsimilar incidents?\b",
    r"\bhistorical incidents?\b", r"\bknowledge base\b",
]
ANOMALY_JUDGEMENT_PATTERNS = [
    r"\banomal(?:y|ies|ous)\b", r"\babnormal\b", r"\bsuspicious\b",
    r"\bis (?:the )?(?:behavior|sequence) normal\b", r"\bvalid or invalid\b",
]
CONCLUSION_SEEKING_PATTERNS = [
    r"\b(?:verify|validate|confirm|assess|evaluate|check|decide)\s+(?:whether|if)\b",
    r"\bviolat(?:e|es|ed|ing|ion|ions)\b",
    r"\btemporally inverted\b", r"\binverted (?:sequence|ordering|order)\b",
    r"\badher(?:e|es|ed|ence)\s+to\b",
    r"\balign(?:s|ed)?\s+with\s+(?:the\s+)?expected\b",
    r"\bconform(?:s|ed)?\s+to\b",
]
GOAL_DECISION_PATTERNS = [
    r"\b(?:verify|validate|confirm|assess|evaluate|check|decide|classify|conclude)\b",
    r"\bdetermine\s+(?:whether|if)\b",
]
INFORMATIONAL_GOAL_PATTERNS = [
    r"\b(?:obtain|identify|clarify|understand|establish|determine|learn|capture|describe)\b",
]
FORBIDDEN_GUIDANCE_PATTERNS = [
    *RETRIEVAL_STRATEGY_PATTERNS,
    r"\breconstruction[_ -]?error\b", r"\bdl[_ -]?score\b", r"\bdl[_ -]?result\b",
    r"\bfusion score\b",
]

# Phrases that assert a relation/sequence/dependency exists rather than asking whether one exists.
ASSUMPTIVE_RELATION_PATTERNS = [
    r"\b(?:the\s+)?(?:documented\s+)?relationship between\b",
    r"\bdefined semantic relationship\b",
    r"\bintended semantic relationship\b",
    r"\bsemantic dependency\b",
    r"\bdependency between\b",
    r"\binterdependence\b",
    r"\boperational sequence between\b",
    r"\bintended operational sequence\b",
    r"\bintended sequence and (?:dependency|interdependence)\b",
]
NEUTRAL_RELATION_EXISTENCE_PATTERNS = [
    r"\bwhether\b.{0,140}\brelationship\b.{0,50}\b(?:exists?|is documented|is defined)\b",
    r"\bwhether\b.{0,140}\b(?:are|is)\b.{0,60}\brelated\b",
    r"\bif\s+(?:any|a\s+documented\s+relationship\s+exists?)\b",
    r"\brelationship\s*,?\s*if any\b",
]

# Phrases that presuppose a normative ordering/rule instead of asking whether such a rule exists.
ASSUMPTIVE_RULE_PATTERNS = [
    r"\bvalid (?:event )?sequence\b",
    r"\bexpected (?:timestamp |event |operational )?(?:order|ordering|sequence)\b",
    r"\bexpected behavior for (?:event )?ordering\b",
    r"\bdefined semantic order\b",
    r"\bintended (?:operational )?sequence\b",
    r"\btiming requirements?\b",
    r"\b(?:allowed|permitted) repetition (?:count|limit|rules?)\b",
    r"\bmandatory (?:order|sequence|transition)\b",
]


# Goal/question wording that states a chronological-order guarantee as an existing fact.
# Neutral formulations such as "whether log-entry order is guaranteed" remain allowed.
ASSUMPTIVE_GUARANTEE_PATTERNS = [
    r"\b(?:the\s+)?guaranteed chronological order(?:ing)?\b",
    r"\bchronological (?:order|ordering) guarantees?\b",
    r"\blog[- ](?:entry |sequence )?ordering guarantees?\b",
    r"\blog sequence guarantees?\b",
]
NEUTRAL_GUARANTEE_PATTERNS = [
    r"\bwhether\b.{0,180}\b(?:order|ordering|chronological)\b.{0,100}\bguaranteed\b",
    r"\bwhether\b.{0,180}\bguarantee(?:s|d)?\b",
    r"\bif\b.{0,180}\b(?:order|ordering)\b.{0,100}\bguaranteed\b",
]

ASPECT_COVERAGE_PATTERNS = {
    "event_semantics": [
        r"\bsemantics?\b", r"\bmeaning\b", r"\bdefinition\b", r"\boccurrence conditions?\b",
        r"\blogging rules?\b", r"\blogging behavior\b", r"\bevent behavior\b",
    ],
    "repetition_semantics": [
        r"\brepeat(?:ed|s|ing)?\b", r"\brepetitions?\b", r"\bmultiple occurrences?\b",
        r"\bduplicate(?:d|s)? entries\b",
    ],
    "shared_timestamp_semantics": [
        r"\b(?:same|shared|identical) timestamps?\b", r"\btimestamp grouping\b",
        r"\bgrouped events? at the same timestamp\b", r"\bsame time\b", r"\btimestamp granularity\b",
    ],
    "log_order_timestamp_semantics": [
        r"\bchronolog(?:ical|ically|y)\b", r"\blog[- ]entry order\b", r"\blogging order\b",
        r"\bordering guarantees?\b", r"\border is guaranteed\b", r"\btimestamp order\b",
        r"\btimestamp progression\b", r"\btimestamp semantics?\b", r"\bevent timestamps?.{0,40}\binterpreted\b",
    ],
}


def _matches_any(text: str, patterns: Iterable[str]) -> list[str]:
    return [p for p in patterns if re.search(p, text, flags=re.IGNORECASE | re.DOTALL)]


def _event_anchor_present(question: str, context: SequenceContextFacts) -> bool:
    q = question.casefold()
    for name in context.event_names:
        if len(name.strip()) >= 3 and name.casefold() in q:
            return True
    for event_id in context.event_ids:
        if re.search(rf"\bevent\s*(?:id\s*)?=?\s*{re.escape(str(event_id))}\b", question, flags=re.IGNORECASE):
            return True
    return False


def _represented_log_groups(question: str, context: SequenceContextFacts) -> set[str]:
    represented: set[str] = set()
    q = question.casefold()
    groups = event_anchors_by_log_type(context)
    for log_type, anchors in groups.items():
        if log_type.casefold() in q:
            represented.add(log_type)
            continue
        for event_id, event_name in anchors:
            if event_name and event_name.casefold() in q:
                represented.add(log_type)
                break
            if event_id is not None and re.search(
                rf"\bevent\s*(?:id\s*)?=?\s*{re.escape(str(event_id))}\b",
                question,
                flags=re.IGNORECASE,
            ):
                represented.add(log_type)
                break
    return represented


def _relationship_is_assumptive(text: str) -> bool:
    if not _matches_any(text, ASSUMPTIVE_RELATION_PATTERNS):
        return False
    return not bool(_matches_any(text, NEUTRAL_RELATION_EXISTENCE_PATTERNS))



def _guarantee_is_assumptive(text: str) -> bool:
    if not _matches_any(text, ASSUMPTIVE_GUARANTEE_PATTERNS):
        return False
    return not bool(_matches_any(text, NEUTRAL_GUARANTEE_PATTERNS))


def validate_generated_semantics(generated: GeneratedQuestionGoal, *, context: SequenceContextFacts) -> list[str]:
    errors: list[str] = []
    combined = f"{generated.question}\n{generated.goal}"
    if _matches_any(combined, DEICTIC_PATTERNS):
        errors.append("Question/goal use deictic references to a sequence the Knowledge Agent will not see.")
    if _matches_any(combined, RETRIEVAL_STRATEGY_PATTERNS):
        errors.append("Question/goal prescribe retrieval source/mode/tool; this belongs to the Knowledge Agent planner.")
    if _matches_any(combined, ANOMALY_JUDGEMENT_PATTERNS):
        errors.append("Question/goal ask for an anomaly/normality judgement; this is not the Query Builder's role.")
    if _matches_any(combined, CONCLUSION_SEEKING_PATTERNS):
        errors.append("Question/goal seek a validation, violation or expected-flow conclusion instead of neutral domain knowledge.")
    if _relationship_is_assumptive(generated.question) or _relationship_is_assumptive(generated.goal):
        errors.append("Question/goal assume a semantic relationship, dependency, interdependence or operational sequence exists; ask whether a documented relationship exists and, if so, what it is.")
    if _matches_any(combined, ASSUMPTIVE_RULE_PATTERNS):
        errors.append("Question/goal assume an ordering rule, valid sequence, timing requirement or repetition constraint exists; ask whether such a rule is defined/guaranteed instead.")
    if _guarantee_is_assumptive(generated.question) or _guarantee_is_assumptive(generated.goal):
        errors.append("Question/goal state a chronological-order guarantee as an existing fact; ask whether such a guarantee exists instead.")
    if _matches_any(generated.goal, GOAL_DECISION_PATTERNS):
        errors.append("Goal must state an information need, not a decision or hypothesis-validation task.")
    if not _matches_any(generated.goal, INFORMATIONAL_GOAL_PATTERNS):
        errors.append("Goal must explicitly express an informational purpose (for example obtain, clarify, understand, or identify needed knowledge).")

    q_lower = generated.question.casefold()
    product, meter_type = context.product.strip(), context.meter_type.strip()
    if product and product.upper() != "UNKNOWN" and product.casefold() not in q_lower:
        errors.append(f"Standalone question must explicitly include product {product!r}.")
    if meter_type and meter_type.upper() != "UNKNOWN" and meter_type.casefold() not in q_lower:
        errors.append(f"Standalone question must explicitly include meter type {meter_type!r}.")
    if (context.event_names or context.event_ids) and not _event_anchor_present(generated.question, context):
        errors.append("Standalone question must explicitly name at least one relevant event ID or event name from the sequence.")

    required_ids = [item["id"] for item in required_information_aspects(context)]
    for aspect_id in required_ids:
        if aspect_id in ASPECT_COVERAGE_PATTERNS and not _matches_any(generated.question, ASPECT_COVERAGE_PATTERNS[aspect_id]):
            errors.append(f"Question does not cover required information aspect {aspect_id!r} derived from the observations.")

    if "multi_log_group_separation" in required_ids:
        represented = _represented_log_groups(generated.question, context)
        if len(represented) < min(2, len(context.log_types)):
            errors.append("Question silently ignores a materially distinct log group; include concrete anchors from at least two observed log types without assuming they are causally related.")

    if len(generated.question.split()) < 6:
        errors.append("Question is too short to be retrieval-friendly.")
    if len(generated.goal.split()) < 3:
        errors.append("Goal is too short.")
    return errors


def validate_guidance_semantics(guidance: GuidedReanalysisGuidance) -> list[str]:
    text = " ".join([guidance.reason, *guidance.information_needed, *guidance.focus_terms])
    if _matches_any(text, FORBIDDEN_GUIDANCE_PATTERNS):
        return ["Fusion guidance must describe missing information only; it cannot contain retrieval strategy or raw DL/Fusion scores."]
    return []
