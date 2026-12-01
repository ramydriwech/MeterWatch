from __future__ import annotations

from collections import OrderedDict

from .models import SequenceContextFacts


def required_information_aspects(context: SequenceContextFacts) -> list[dict[str, str]]:
    """Return deterministic information aspects that a standalone question must cover.

    These are derived only from objective context facts. They are not anomaly hypotheses
    and they do not prescribe retrieval behavior.
    """
    aspects: list[dict[str, str]] = [
        {
            "id": "event_semantics",
            "description": (
                "Ask for the documented meaning/logging semantics and occurrence conditions "
                "of the relevant explicitly named event(s)."
            ),
        }
    ]

    observations = context.observations
    if observations.repeated_event_ids or observations.repeated_event_names:
        aspects.append(
            {
                "id": "repetition_semantics",
                "description": (
                    "Ask whether repeated occurrences are defined/expected by the product and "
                    "what repeated log entries represent; do not assume a repetition limit exists."
                ),
            }
        )
    if observations.same_timestamp_groups:
        aspects.append(
            {
                "id": "shared_timestamp_semantics",
                "description": (
                    "Ask how identical/shared timestamps and timestamp granularity should be interpreted."
                ),
            }
        )
    if observations.timestamp_order_decreases:
        aspects.append(
            {
                "id": "log_order_timestamp_semantics",
                "description": (
                    "Ask whether log-entry order is guaranteed to be chronological and how event "
                    "timestamps/order should be interpreted; do not assume a required event order exists."
                ),
            }
        )
    if len(context.log_types) > 1:
        aspects.append(
            {
                "id": "multi_log_group_separation",
                "description": (
                    "Do not silently ignore or merge distinct log groups. Name relevant anchors from "
                    "the different log types and ask for their semantics independently, or ask whether "
                    "a documented relationship exists between the groups and, if so, what it is."
                ),
            }
        )
    return aspects


def event_anchors_by_log_type(context: SequenceContextFacts) -> dict[str, list[tuple[int | None, str | None]]]:
    """Best-effort parse of core_text into log_type -> unique (event_id, event_name) anchors."""
    groups: "OrderedDict[str, list[tuple[int | None, str | None]]]" = OrderedDict()

    for raw_line in context.core_text.splitlines():
        parts = [part.strip() for part in raw_line.split(" | ")]
        fields: dict[str, str] = {}
        for part in parts:
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            fields[key.strip()] = value.strip()

        log_type = fields.get("log_type")
        if not log_type:
            continue

        event_id: int | None = None
        raw_id = fields.get("event_id")
        if raw_id not in (None, "", "None"):
            try:
                event_id = int(raw_id)
            except (TypeError, ValueError):
                event_id = None

        event_name = fields.get("event_name") or None
        pair = (event_id, event_name)
        groups.setdefault(log_type, [])
        if pair not in groups[log_type]:
            groups[log_type].append(pair)

    # Keep manifest/view-declared log types visible even if parsing was incomplete.
    for log_type in context.log_types:
        groups.setdefault(log_type, [])

    return dict(groups)
