from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def save_dataframe(frame: pd.DataFrame, preferred_path: Path) -> tuple[Path, str]:
    preferred_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(preferred_path, index=False)
        return preferred_path, "parquet"
    except ImportError:
        fallback = preferred_path.with_suffix(".pkl")
        frame.to_pickle(fallback)
        return fallback, "pickle"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
