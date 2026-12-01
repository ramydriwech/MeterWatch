from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterable

from pydantic import BaseModel


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text, encoding='utf-8')
    os.replace(tmp, path)


def write_json(path: Path, obj: BaseModel | dict[str, Any]) -> None:
    payload = obj.model_dump(mode='json') if isinstance(obj, BaseModel) else obj
    _atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + '\n')


def write_jsonl(path: Path, rows: Iterable[BaseModel | dict[str, Any]]) -> None:
    lines = []
    for row in rows:
        payload = row.model_dump(mode='json') if isinstance(row, BaseModel) else row
        lines.append(json.dumps(payload, ensure_ascii=False, separators=(',', ':')))
    _atomic_write_text(path, '\n'.join(lines) + ('\n' if lines else ''))
