from __future__ import annotations

from pathlib import Path
from typing import Any


SHARED_MEMORY_FILENAMES = (
    "analysis_state.json",
    "artifacts_index.jsonl",
    "tool_runs.jsonl",
    "events.jsonl",
    "errors.jsonl",
)


def seed_shared_memory(output_root: str | Path, analysis_id: str) -> dict[str, bytes]:
    shared_memory = Path(output_root).expanduser().resolve() / analysis_id / "shared_memory"
    shared_memory.mkdir(parents=True, exist_ok=True)
    for name in SHARED_MEMORY_FILENAMES:
        payload = b'{"sentinel":true}\n'
        (shared_memory / name).write_bytes(payload)
    return snapshot_shared_memory(output_root, analysis_id)


def snapshot_shared_memory(output_root: str | Path, analysis_id: str) -> dict[str, bytes]:
    shared_memory = Path(output_root).expanduser().resolve() / analysis_id / "shared_memory"
    if not shared_memory.is_dir():
        return {}
    return {
        path.relative_to(shared_memory).as_posix(): path.read_bytes()
        for path in sorted(shared_memory.rglob("*"))
        if path.is_file()
    }


def assert_external_journals_updated(
    test_case: Any,
    before: dict[str, bytes],
    after: dict[str, bytes],
    *,
    artifact: bool = True,
    error: bool = False,
) -> None:
    """Assert immutable state plus the expected append-only journal activity."""
    test_case.assertEqual(before.get("analysis_state.json"), after.get("analysis_state.json"))

    def line_count(snapshot: dict[str, bytes], name: str) -> int:
        return len((snapshot.get(name) or b"").splitlines())

    artifact_before = line_count(before, "artifacts_index.jsonl")
    artifact_after = line_count(after, "artifacts_index.jsonl")
    if artifact:
        test_case.assertGreater(artifact_after, artifact_before)
    else:
        test_case.assertEqual(artifact_after, artifact_before)

    test_case.assertGreater(
        line_count(after, "tool_runs.jsonl"),
        line_count(before, "tool_runs.jsonl"),
    )
    test_case.assertGreater(
        line_count(after, "events.jsonl"),
        line_count(before, "events.jsonl"),
    )
    if error:
        test_case.assertGreater(
            line_count(after, "errors.jsonl"),
            line_count(before, "errors.jsonl"),
        )
    else:
        test_case.assertEqual(
            line_count(after, "errors.jsonl"),
            line_count(before, "errors.jsonl"),
        )
