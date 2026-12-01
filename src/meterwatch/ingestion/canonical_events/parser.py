from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterator


def _first_non_whitespace_char(path: Path) -> str:
    with path.open('r', encoding='utf-8-sig', errors='strict') as fh:
        while True:
            chunk = fh.read(4096)
            if not chunk:
                return ''
            for ch in chunk:
                if not ch.isspace():
                    return ch


def _unwrap_es(obj: Any) -> Any:
    if isinstance(obj, dict) and '_source' in obj and isinstance(obj['_source'], (dict, list)):
        return obj['_source']
    return obj


def _iter_top_level_array(path: Path, chunk_size: int = 1 << 20) -> Iterator[Any]:
    """Stream items from a top-level JSON array using only the stdlib."""
    decoder = json.JSONDecoder()
    with path.open('r', encoding='utf-8-sig', errors='strict') as fh:
        buffer = ''
        pos = 0
        eof = False
        opened = False

        def refill() -> None:
            nonlocal buffer, pos, eof
            if pos:
                buffer = buffer[pos:]
                pos = 0
            chunk = fh.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True

        while True:
            if pos >= len(buffer) and not eof:
                refill()
            while pos < len(buffer) and buffer[pos].isspace():
                pos += 1
            if pos < len(buffer):
                if buffer[pos] != '[':
                    raise ValueError('Expected a top-level JSON array.')
                pos += 1
                opened = True
                break
            if eof:
                raise ValueError('Unexpected EOF before JSON array opening bracket.')

        while opened:
            while True:
                if pos >= len(buffer) and not eof:
                    refill()
                while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ','):
                    pos += 1
                if pos < len(buffer) or eof:
                    break

            if pos < len(buffer) and buffer[pos] == ']':
                return
            if eof and pos >= len(buffer):
                raise ValueError('Unexpected EOF inside top-level JSON array.')

            while True:
                try:
                    item, end = decoder.raw_decode(buffer, pos)
                    pos = end
                    yield item
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise ValueError(f'Invalid JSON array: {exc}') from exc
                    # Preserve the incomplete item and append more text.
                    refill()


def iter_json_documents(path: str | Path) -> Iterator[Dict[str, Any]]:
    """
    Stream dictionaries from JSON, top-level JSON arrays, or NDJSON.

    Top-level arrays are parsed incrementally using the Python standard
    library, so multi-hundred-MB meter exports are not loaded fully in memory.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)

    first = _first_non_whitespace_char(p)
    if not first:
        return

    if first == '[':
        for item in _iter_top_level_array(p):
            item = _unwrap_es(item)
            if isinstance(item, dict):
                yield item
        return

    if first == '{':
        # Most single-document meter exports are modest in size. Keeping this
        # branch simple also allows Elasticsearch wrappers to be unwrapped.
        try:
            obj = json.loads(p.read_text(encoding='utf-8-sig'))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            obj = _unwrap_es(obj)
            if isinstance(obj, dict):
                yield obj
                return
        elif isinstance(obj, list):
            for item in obj:
                item = _unwrap_es(item)
                if isinstance(item, dict):
                    yield item
            return

    # NDJSON fallback.
    with p.open('r', encoding='utf-8-sig', errors='replace') as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f'Invalid NDJSON at line {line_no}: {exc}') from exc
            item = _unwrap_es(item)
            if isinstance(item, dict):
                yield item
