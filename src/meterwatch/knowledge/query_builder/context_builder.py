from __future__ import annotations

from typing import Any
from meterwatch.contracts import CanonicalManifest
from .auxiliary_context import select_auxiliary_context
from .models import SequenceContextFacts
from .observations import derive_observed_facts


def _unique_strings(values) -> list[str]:
    out, seen = [], set()
    for value in values:
        text = str(value).strip()
        if text and text.casefold() not in seen:
            seen.add(text.casefold())
            out.append(text)
    return out


def _unique_ints(values) -> list[int]:
    out, seen = [], set()
    for value in values:
        if value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError):
            continue
        if number not in seen:
            seen.add(number)
            out.append(number)
    return out


def build_context_facts(*, manifest: CanonicalManifest, view: dict[str, Any], auxiliary_catalog: dict[str, Any] | None) -> SequenceContextFacts:
    observed_terms = view.get("observed_terms") or {}
    representations = view.get("representations") or {}
    device_context, auxiliary_refs = select_auxiliary_context(auxiliary_catalog)
    return SequenceContextFacts(
        product=manifest.meter.product,
        meter_type=manifest.meter.meter_type,
        event_ids=_unique_ints(observed_terms.get("event_ids") or []),
        event_names=_unique_strings(observed_terms.get("event_names") or []),
        log_types=_unique_strings(observed_terms.get("log_types") or []),
        observations=derive_observed_facts(view),
        core_text=str(representations.get("core_text") or "").strip(),
        context_before_text=str(representations.get("context_before_text") or "").strip(),
        context_after_text=str(representations.get("context_after_text") or "").strip(),
        device_context=device_context,
        auxiliary_context_refs=auxiliary_refs,
    )
