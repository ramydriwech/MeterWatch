from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Iterable


def _replace_with_retry(tmp: Path, target: Path) -> None:
    delays = [0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0]
    for attempt, delay in enumerate([0.0, *delays], start=1):
        if delay:
            time.sleep(delay)
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt > len(delays):
                raise


def write_json_atomic(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")

    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def write_jsonl_atomic(path: str | Path, rows: Iterable[dict[str, Any]]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    count = 0

    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(
                    json.dumps(row, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        _replace_with_retry(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)

    return count


def iter_jsonl(path: str | Path):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)

    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                yield json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {source}:{line_number}: {exc}"
                ) from exc
