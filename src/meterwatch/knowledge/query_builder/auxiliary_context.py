from __future__ import annotations

from typing import Any, Dict, Tuple


# Priority is intentionally about technical context, not anomaly meaning.
_PRIORITY_KEYWORDS = (
    "firmware",
    "fw version",
    "fw_version",
    "app version",
    "software version",
    "crc",
    "breaker",
    "raised error",
    "error register",
    "error bit",
    "clock",
    "voltage",
    "current",
    "energy",
)


def _priority(path: str) -> int:
    normalized = path.casefold()
    for i, keyword in enumerate(_PRIORITY_KEYWORDS):
        if keyword in normalized:
            return i
    return len(_PRIORITY_KEYWORDS) + 1


def select_auxiliary_context(
    catalog: dict[str, Any] | None,
    *,
    max_scalar_facts: int = 12,
    max_refs: int = 12,
) -> Tuple[Dict[str, Any], list[str]]:
    if not catalog:
        return {}, []

    blocks = list(catalog.get("blocks") or [])

    scalar_candidates = []
    ref_candidates = []

    for block in blocks:
        path = str(block.get("path", "")).strip()
        if not path:
            continue

        kind = block.get("kind")
        if kind == "scalar" and "latest_value" in block:
            scalar_candidates.append(block)

        artifact_path = block.get("artifact_path")
        if artifact_path:
            ref_candidates.append(
                (
                    _priority(path),
                    path,
                    str(artifact_path),
                )
            )

    scalar_candidates.sort(
        key=lambda item: (
            _priority(str(item.get("path", ""))),
            str(item.get("path", "")),
        )
    )
    ref_candidates.sort(key=lambda x: (x[0], x[1]))

    selected_facts: Dict[str, Any] = {}
    for block in scalar_candidates:
        if len(selected_facts) >= max_scalar_facts:
            break

        path = str(block.get("path", ""))
        if _priority(path) > len(_PRIORITY_KEYWORDS):
            # Do not fill device_context with arbitrary unrelated scalars.
            continue

        selected_facts[path] = block.get("latest_value")

    refs = [artifact for _, _, artifact in ref_candidates[:max_refs]]
    return selected_facts, refs
