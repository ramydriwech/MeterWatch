from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from .models import AnalysisState, SCHEMA_VERSION, utc_now

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
JOURNAL_FILENAMES = {
    "artifacts": "artifacts_index.jsonl",
    "tool_runs": "tool_runs.jsonl",
    "events": "events.jsonl",
    "errors": "errors.jsonl",
}


class RevisionConflictError(RuntimeError):
    pass


class StateLockTimeoutError(TimeoutError):
    pass


def safe_analysis_id(value: str) -> str:
    text = str(value or "").strip()
    if not _SAFE_ID_RE.fullmatch(text):
        raise ValueError(
            "analysis_id must contain only letters, digits, dots, underscores or hyphens "
            "and must not contain path traversal."
        )
    return text


def shared_memory_dir(output_root: str | Path, analysis_id: str) -> Path:
    safe_id = safe_analysis_id(analysis_id)
    root = Path(output_root).expanduser().resolve()
    destination = (root / safe_id / "shared_memory").resolve()
    if root not in destination.parents:
        raise ValueError("Resolved shared-memory path escapes output_root.")
    return destination


def state_path(output_root: str | Path, analysis_id: str) -> Path:
    return shared_memory_dir(output_root, analysis_id) / "analysis_state.json"


def journal_path(output_root: str | Path, analysis_id: str, journal: str) -> Path:
    if journal not in JOURNAL_FILENAMES:
        raise ValueError(f"Unknown journal: {journal!r}")
    return shared_memory_dir(output_root, analysis_id) / JOURNAL_FILENAMES[journal]


def journal_path_for_state(state_file: str | Path, journal: str) -> Path:
    if journal not in JOURNAL_FILENAMES:
        raise ValueError(f"Unknown journal: {journal!r}")
    state_file = Path(state_file).expanduser().resolve()
    return state_file.parent / JOURNAL_FILENAMES[journal]


def _json_load(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid state JSON {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"State JSON must contain an object: {path}")
    return payload


def load_raw_state_payload(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Analysis state not found: {source}")
    return _json_load(source)


def load_state(path: str | Path) -> AnalysisState:
    source = Path(path).expanduser().resolve()
    payload = load_raw_state_payload(source)
    version = str(payload.get("schema_version") or "")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"Analysis state schema_version={version!r} is not supported by v3 runtime. "
            "Run the explicit 'migrate-v2' command first."
        )
    try:
        return AnalysisState.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"Analysis state validation failed for {source}: {exc}") from exc


def load_state_for_analysis(output_root: str | Path, analysis_id: str) -> AnalysisState:
    return load_state(state_path(output_root, analysis_id))


def _atomic_write(path: Path, payload: Mapping[str, Any]) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_name: str | None = None
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False, dir=destination.parent,
        prefix=f".{destination.name}.", suffix=".tmp",
    ) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        temp_name = stream.name
    delays = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0]
    try:
        assert temp_name is not None
        for attempt, delay in enumerate([0.0, *delays], start=1):
            if delay:
                time.sleep(delay)
            try:
                os.replace(temp_name, destination)
                return
            except PermissionError:
                if attempt > len(delays):
                    raise
    finally:
        if temp_name is not None:
            try:
                Path(temp_name).unlink()
            except FileNotFoundError:
                pass
            except PermissionError:
                pass


def _append_jsonl_unlocked(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(dict(record), ensure_ascii=False, separators=(",", ":")))
            stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def ensure_journal_files(state_file: str | Path) -> dict[str, Path]:
    source = Path(state_file).expanduser().resolve()
    source.parent.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for key, filename in JOURNAL_FILENAMES.items():
        path = source.parent / filename
        path.touch(exist_ok=True)
        paths[key] = path
    return paths


@contextmanager
def state_lock(path: str | Path, timeout_seconds: float = 10.0) -> Iterator[None]:
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_suffix(target.suffix + ".lock")
    deadline = time.monotonic() + max(0.0, timeout_seconds)
    fd: int | None = None
    while fd is None:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
        except FileExistsError:
            if time.monotonic() >= deadline:
                raise StateLockTimeoutError(f"Timed out waiting for state lock: {lock_path}")
            time.sleep(0.05)
    try:
        yield
    finally:
        if fd is not None:
            os.close(fd)
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def create_state(
    state: AnalysisState, path: str | Path, *, overwrite: bool = False,
    lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    destination = Path(path).expanduser().resolve()
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"Analysis state already exists: {destination}. Use overwrite=True to replace it."
            )
        output = state.model_copy(deep=True)
        output.revision = 0
        output.updated_at = utc_now()
        _atomic_write(destination, output.model_dump(mode="json"))
        # v3 contract: all external journals exist from initialization.
        for filename in JOURNAL_FILENAMES.values():
            journal = destination.parent / filename
            if overwrite:
                journal.write_text("", encoding="utf-8")
            else:
                journal.touch(exist_ok=True)
        return output


def save_state(
    state: AnalysisState, path: str | Path, *, expected_revision: int | None = None,
    increment_revision: bool = True, lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    destination = Path(path).expanduser().resolve()
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        current_revision: int | None = None
        if destination.exists():
            current_revision = load_state(destination).revision
        if expected_revision is not None:
            if current_revision is None and expected_revision != -1:
                raise RevisionConflictError(
                    f"Expected revision {expected_revision}, but state does not exist."
                )
            if current_revision is not None and current_revision != expected_revision:
                raise RevisionConflictError(
                    f"Expected revision {expected_revision}, found {current_revision}."
                )
        output = state.model_copy(deep=True)
        if increment_revision:
            base_revision = current_revision if current_revision is not None else output.revision
            output.revision = int(base_revision) + 1
        output.updated_at = utc_now()
        validated = AnalysisState.model_validate(output.model_dump(mode="python"))
        _atomic_write(destination, validated.model_dump(mode="json"))
        ensure_journal_files(destination)
        return validated


def deep_merge(base: Any, patch: Any) -> Any:
    if isinstance(base, Mapping) and isinstance(patch, Mapping):
        output = dict(base)
        for key, value in patch.items():
            output[str(key)] = deep_merge(output.get(str(key)), value)
        return output
    return patch


def patch_state(
    path: str | Path, patch: Mapping[str, Any], *, expected_revision: int | None = None,
    lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    destination = Path(path).expanduser().resolve()
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        current = load_state(destination)
        if expected_revision is not None and current.revision != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current.revision}."
            )
        merged = deep_merge(current.model_dump(mode="python"), dict(patch))
        merged["analysis_id"] = current.analysis_id
        merged["schema_version"] = current.schema_version
        merged["created_at"] = current.created_at
        merged["revision"] = current.revision + 1
        merged["updated_at"] = utc_now()
        try:
            updated = AnalysisState.model_validate(merged)
        except ValidationError as exc:
            raise ValueError(f"State patch validation failed: {exc}") from exc
        _atomic_write(destination, updated.model_dump(mode="json"))
        ensure_journal_files(destination)
        return updated


def mutate_state(
    path: str | Path, mutator: Any, *, expected_revision: int | None = None,
    lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    return mutate_state_and_append(
        path, mutator, journal_records=None, expected_revision=expected_revision,
        lock_timeout_seconds=lock_timeout_seconds,
    )


def mutate_state_only(
    path: str | Path,
    mutator: Any,
    *,
    expected_revision: int | None = None,
    lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    """Atomically mutate only analysis_state.json, without touching JSONL journals."""
    destination = Path(path).expanduser().resolve()
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        current = load_state(destination)
        if expected_revision is not None and current.revision != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current.revision}."
            )
        candidate = current.model_copy(deep=True)
        result = mutator(candidate)
        if isinstance(result, AnalysisState):
            candidate = result
        candidate.analysis_id = current.analysis_id
        candidate.schema_version = current.schema_version
        candidate.created_at = current.created_at
        candidate.revision = current.revision + 1
        candidate.updated_at = utc_now()
        validated = AnalysisState.model_validate(candidate.model_dump(mode="python"))
        _atomic_write(destination, validated.model_dump(mode="json"))
        return validated


def mutate_state_and_append(
    path: str | Path,
    mutator: Any,
    *,
    journal_records: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    expected_revision: int | None = None,
    lock_timeout_seconds: float = 10.0,
) -> AnalysisState:
    destination = Path(path).expanduser().resolve()
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        current = load_state(destination)
        if expected_revision is not None and current.revision != expected_revision:
            raise RevisionConflictError(
                f"Expected revision {expected_revision}, found {current.revision}."
            )
        candidate = current.model_copy(deep=True)
        result = mutator(candidate)
        if isinstance(result, AnalysisState):
            candidate = result
        candidate.analysis_id = current.analysis_id
        candidate.schema_version = current.schema_version
        candidate.created_at = current.created_at
        candidate.revision = current.revision + 1
        candidate.updated_at = utc_now()
        validated = AnalysisState.model_validate(candidate.model_dump(mode="python"))
        _atomic_write(destination, validated.model_dump(mode="json"))
        ensure_journal_files(destination)
        for journal, records in (journal_records or {}).items():
            _append_jsonl_unlocked(journal_path_for_state(destination, journal), records)
        return validated


def append_journal_records(
    state_file: str | Path,
    journal: str,
    records: Sequence[Mapping[str, Any]],
    *,
    lock_timeout_seconds: float = 10.0,
) -> None:
    destination = Path(state_file).expanduser().resolve()
    # Journal-only operations share the state lock so concurrent writers serialize.
    with state_lock(destination, timeout_seconds=lock_timeout_seconds):
        if not destination.is_file():
            raise FileNotFoundError(f"Analysis state not found: {destination}")
        ensure_journal_files(destination)
        _append_jsonl_unlocked(journal_path_for_state(destination, journal), records)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    if not source.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL {source} line {line_no}: {exc}") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"JSONL {source} line {line_no} must contain an object")
        rows.append(obj)
    return rows
