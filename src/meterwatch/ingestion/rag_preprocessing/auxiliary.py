from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Iterator, Tuple

from meterwatch.ingestion.canonical_events.block_extractor import iter_event_blocks
from meterwatch.ingestion.canonical_events.metadata import (
    MetadataAccumulator,
    extract_snapshot_timestamp,
)
from meterwatch.ingestion.canonical_events.parser import iter_json_documents

from .io import write_json_atomic, write_jsonl_atomic


AUX_SCHEMA_VERSION = "1.0"

_SKIP_LEAF_NAMES = {
    "cosem logical device name",
    "cosem_logical_device_name",
    "cosem logical name",
    "logical device name",
    "metertype",
    "meter type",
    "meter_type",
    "meter model",
    "metertype_volta",
    "product",
    "product name",
    "product_name",
    "@timestamp",
    "snapshot_timestamp",
    "ingestion_timestamp",
    "record_timestamp",
}


def _safe_name(value: str, maxlen: int = 100) -> str:
    text = re.sub(r"[^A-Za-z0-9._-]+", "_", value)
    text = re.sub(r"_+", "_", text).strip("._-")
    return (text or "aux")[:maxlen]


def _auxiliary_block_id(path: str) -> str:
    digest = hashlib.sha256(path.encode("utf-8")).hexdigest()[:12]
    return f"aux_{digest}"


def _kind(value: Any) -> str:
    if isinstance(value, list):
        if value and all(isinstance(item, dict) for item in value[:20]):
            return "table"
        return "list"
    return "scalar"


def _name_suggests_event_log(name: str) -> bool:
    normalized = str(name).strip().lower()
    return (
        "event log" in normalized
        or normalized.endswith(" log")
        or normalized.endswith(" logs")
    )


def _json_equal(a: Any, b: Any) -> bool:
    # Used only for scalar values in this module.
    return a == b


def _event_paths_for_document(doc: dict[str, Any]) -> set[str]:
    return {block.path for block in iter_event_blocks(doc)}


def _walk_auxiliary(
    node: Any,
    *,
    event_paths: set[str],
    base_path: str = "",
) -> Iterator[Tuple[str, Any]]:
    """
    Yield non-event leaves/list blocks.

    Event-log subtrees are excluded completely. Lists are treated as one
    auxiliary block instead of being exploded into thousands of paths.
    """
    if not isinstance(node, dict):
        return

    for key, value in node.items():
        path = f"{base_path} > {key}" if base_path else str(key)

        # canonical_event_builder owns event logs. Explicit log-like names are
        # excluded even when the raw list is empty, because iter_event_blocks()
        # intentionally ignores empty logs.
        if path in event_paths or _name_suggests_event_log(str(key)):
            continue

        leaf = str(key).strip().lower()
        if leaf in _SKIP_LEAF_NAMES:
            continue

        if isinstance(value, list):
            yield path, value
        elif isinstance(value, dict):
            yield from _walk_auxiliary(
                value,
                event_paths=event_paths,
                base_path=path,
            )
        else:
            yield path, value


def _validate_raw_metadata(
    *,
    manifest,
    observed_meter_id: str,
    observed_meter_type: str,
    observed_product: str,
) -> None:
    expected = manifest.meter

    pairs = [
        ("meter_id", expected.meter_id, observed_meter_id),
        ("meter_type", expected.meter_type, observed_meter_type),
        ("product", expected.product, observed_product),
    ]
    mismatches = []
    for name, exp, obs in pairs:
        if str(exp).strip().casefold() != str(obs).strip().casefold():
            mismatches.append(f"{name}: expected={exp!r}, observed={obs!r}")

    if mismatches:
        raise ValueError(
            "Raw JSON metadata does not match canonical_manifest.json: "
            + "; ".join(mismatches)
        )


def extract_auxiliary_context(
    *,
    analysis_id: str,
    raw_json: str | Path,
    manifest,
    output_dir: str | Path,
) -> dict:
    """
    Extract supplemental, non-event information from the raw snapshots.

    v1 policy:
    - Event logs are excluded because CanonicalEvent is their source of truth.
    - Scalars retain a compact history only when the value changes.
    - Lists/tables retain the latest observed snapshot as a separate artifact.
    - The raw JSON is streamed document-by-document.
    """
    source = Path(raw_json)
    if not source.is_file():
        raise FileNotFoundError(source)

    auxiliary_dir = Path(output_dir)
    blocks_dir = auxiliary_dir / "blocks"
    blocks_dir.mkdir(parents=True, exist_ok=True)

    states: Dict[str, dict] = {}
    scalar_changes = []
    metadata = MetadataAccumulator(raw_file=source.name)
    snapshot_count = 0

    for snapshot_document_index, doc in enumerate(iter_json_documents(source)):
        snapshot_count += 1
        metadata.observe(doc)
        snapshot_timestamp = extract_snapshot_timestamp(doc)
        event_paths = _event_paths_for_document(doc)

        for path, value in _walk_auxiliary(
            doc,
            event_paths=event_paths,
        ):
            kind = _kind(value)
            state = states.get(path)

            if state is None:
                state = {
                    "path": path,
                    "auxiliary_block_id": _auxiliary_block_id(path),
                    "kind": kind,
                    "seen_in_snapshots": 0,
                    "first_seen_snapshot_document_index": snapshot_document_index,
                    "first_seen_snapshot_timestamp": snapshot_timestamp,
                    "latest_snapshot_document_index": snapshot_document_index,
                    "latest_snapshot_timestamp": snapshot_timestamp,
                    "latest_value": value,
                    "scalar_change_count": 0,
                }
                states[path] = state

            state["seen_in_snapshots"] += 1
            state["latest_snapshot_document_index"] = snapshot_document_index
            state["latest_snapshot_timestamp"] = snapshot_timestamp

            if kind == "scalar":
                previous = state.get("latest_value")
                if state["seen_in_snapshots"] == 1 or not _json_equal(previous, value):
                    state["scalar_change_count"] += 1
                    scalar_changes.append({
                        "schema_version": AUX_SCHEMA_VERSION,
                        "analysis_id": analysis_id,
                        "auxiliary_block_id": state["auxiliary_block_id"],
                        "path": path,
                        "snapshot_document_index": snapshot_document_index,
                        "snapshot_timestamp": snapshot_timestamp,
                        "value": value,
                    })
                state["latest_value"] = value
            else:
                # Lists/tables can be large. Keep only the latest snapshot in
                # memory; prior snapshots remain available in the raw source.
                state["latest_value"] = value
                state["kind"] = kind

    observed_meter_id, observed_meter_type, observed_product = metadata.finalized()
    _validate_raw_metadata(
        manifest=manifest,
        observed_meter_id=observed_meter_id,
        observed_meter_type=observed_meter_type,
        observed_product=observed_product,
    )

    catalog_entries = []
    for path in sorted(states):
        state = states[path]
        value = state.pop("latest_value")
        entry = {
            "schema_version": AUX_SCHEMA_VERSION,
            "analysis_id": analysis_id,
            "auxiliary_block_id": state["auxiliary_block_id"],
            "path": path,
            "kind": state["kind"],
            "seen_in_snapshots": state["seen_in_snapshots"],
            "first_seen_snapshot_document_index": (
                state["first_seen_snapshot_document_index"]
            ),
            "first_seen_snapshot_timestamp": (
                state["first_seen_snapshot_timestamp"]
            ),
            "latest_snapshot_document_index": (
                state["latest_snapshot_document_index"]
            ),
            "latest_snapshot_timestamp": state["latest_snapshot_timestamp"],
        }

        if state["kind"] == "scalar":
            entry["latest_value"] = value
            entry["scalar_change_count"] = state["scalar_change_count"]
            entry["artifact_path"] = None
        else:
            item_count = len(value) if isinstance(value, list) else None
            block_id = state["auxiliary_block_id"]
            filename = (
                f"{block_id}__{_safe_name(path.rsplit(' > ', 1)[-1])}.json"
            )
            artifact_path = blocks_dir / filename
            write_json_atomic(
                artifact_path,
                {
                    "schema_version": AUX_SCHEMA_VERSION,
                    "analysis_id": analysis_id,
                    "auxiliary_block_id": block_id,
                    "path": path,
                    "kind": state["kind"],
                    "snapshot_document_index": (
                        state["latest_snapshot_document_index"]
                    ),
                    "snapshot_timestamp": state["latest_snapshot_timestamp"],
                    "item_count": item_count,
                    "data": value,
                },
            )
            entry["item_count"] = item_count
            entry["artifact_path"] = str(artifact_path)

        catalog_entries.append(entry)

    catalog_path = auxiliary_dir / "catalog.json"
    changes_path = auxiliary_dir / "scalar_changes.jsonl"

    write_json_atomic(
        catalog_path,
        {
            "schema_version": AUX_SCHEMA_VERSION,
            "analysis_id": analysis_id,
            "raw_json": str(source),
            "snapshot_count": snapshot_count,
            "metadata": {
                "meter_id": observed_meter_id,
                "meter_type": observed_meter_type,
                "product": observed_product,
            },
            "metadata_warnings": metadata.warnings,
            "block_count": len(catalog_entries),
            "blocks": catalog_entries,
        },
    )
    write_jsonl_atomic(changes_path, scalar_changes)

    return {
        "status": "success",
        "raw_json": str(source),
        "snapshot_count": snapshot_count,
        "block_count": len(catalog_entries),
        "scalar_change_count": len(scalar_changes),
        "catalog_path": str(catalog_path),
        "scalar_changes_path": str(changes_path),
        "blocks_dir": str(blocks_dir),
        "metadata_warnings": metadata.warnings,
    }
