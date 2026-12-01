from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable, Iterator

from meterwatch.contracts import AnalysisUnit, CanonicalEvent, CanonicalManifest


def load_manifest(path: str | Path) -> CanonicalManifest:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    return CanonicalManifest.model_validate_json(source.read_text(encoding="utf-8"))


def iter_canonical_events(path: str | Path) -> Iterator[CanonicalEvent]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                yield CanonicalEvent.model_validate_json(text)
            except Exception as exc:
                raise ValueError(
                    f"Invalid CanonicalEvent at {source}:{line_number}: {exc}"
                ) from exc


def read_event_indices(path: str | Path) -> list[int]:
    """
    Validate canonical_events.jsonl and keep only event_index values in memory.

    The Sequence Builder never sorts by timestamp. Canonical order is the
    already-established event_index order.
    """
    indices: list[int] = []

    for expected_index, event in enumerate(iter_canonical_events(path)):
        if event.event_index != expected_index:
            raise ValueError(
                "canonical_events.jsonl must already be in canonical event_index "
                f"order 0..N-1. Expected {expected_index}, got {event.event_index}."
            )
        indices.append(event.event_index)

    return indices


def iter_analysis_units(path: str | Path) -> Iterator[AnalysisUnit]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                yield AnalysisUnit.model_validate_json(text)
            except Exception as exc:
                raise ValueError(
                    f"Invalid AnalysisUnit at {source}:{line_number}: {exc}"
                ) from exc


def write_analysis_units_atomic(
    path: str | Path,
    units: Iterable[AnalysisUnit],
) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")

    count = 0
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for unit in units:
                handle.write(
                    json.dumps(
                        unit.model_dump(mode="json"),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )
                count += 1
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)

    return count


def write_json_atomic(path: str | Path, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")

    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(tmp, target)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
