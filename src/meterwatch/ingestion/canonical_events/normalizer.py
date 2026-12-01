from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional

from .block_extractor import ID_KEYS, TEXT_KEYS, TS_KEYS


_EVENT_PREFIX_RE = re.compile(r'^\s*([+-]?\d+)\s*:\s*(.*)$', re.DOTALL)
_WS_RE = re.compile(r'\s+')


@dataclass(frozen=True)
class NormalizedOccurrence:
    snapshot_document_index: int
    snapshot_timestamp: Optional[str]
    source_block: str
    log_type: str
    source_position: int
    event_timestamp: Optional[str]
    event_timestamp_raw: Optional[str]
    event_id: Optional[int]
    event_name: str

    @property
    def signature(self) -> tuple[str, Optional[int], str]:
        # Equality across snapshots is intentionally based on the observed
        # event values, while occurrence identity is resolved by sequence/
        # position alignment, not by global tuple deduplication.
        return (
            (self.event_timestamp_raw or '').strip(),
            self.event_id,
            normalize_name(self.event_name),
        )


def normalize_name(value: Any) -> str:
    return _WS_RE.sub(' ', '' if value is None else str(value).strip()).casefold()


def split_event_text(value: Any) -> tuple[Optional[int], str]:
    text = '' if value is None else str(value).strip()
    match = _EVENT_PREFIX_RE.match(text)
    if not match:
        return None, text
    try:
        event_id = int(match.group(1))
    except ValueError:
        event_id = None
    return event_id, match.group(2).strip()


def _parse_event_timestamp(value: Any) -> tuple[Optional[str], Optional[str]]:
    if value in (None, ''):
        return None, None
    raw = str(value).strip()
    candidates = [
        '%d/%m/%Y %H:%M:%S',
        '%d/%m/%Y %H:%M:%S.%f',
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d %H:%M:%S.%f',
        '%Y-%m-%dT%H:%M:%S',
        '%Y-%m-%dT%H:%M:%S.%f',
    ]
    for fmt in candidates:
        try:
            dt = datetime.strptime(raw, fmt)
            return dt.isoformat(), raw
        except ValueError:
            pass
    try:
        dt = datetime.fromisoformat(raw.replace('Z', '+00:00'))
        return dt.isoformat(), raw
    except ValueError:
        return None, raw


def _first_present(mapping: dict[str, Any], keys: set[str]) -> Any:
    for key in keys:
        if key in mapping:
            return mapping.get(key)
    return None


def _iter_rows(value: Any) -> Iterable[Any]:
    if isinstance(value, list):
        yield from value
    elif isinstance(value, dict):
        for subvalue in value.values():
            if isinstance(subvalue, list):
                yield from subvalue
            elif isinstance(subvalue, dict):
                yield subvalue
            else:
                yield subvalue
    else:
        yield value


def normalize_event_block(
    *,
    value: Any,
    log_type: str,
    source_block: str,
    snapshot_document_index: int,
    snapshot_timestamp: Optional[str],
) -> list[NormalizedOccurrence]:
    out: list[NormalizedOccurrence] = []
    for position, item in enumerate(_iter_rows(value)):
        ts_raw: Any = None
        event_id: Optional[int] = None
        event_name = ''

        if isinstance(item, (list, tuple)) and len(item) >= 2:
            ts_raw = item[0]
            event_id, event_name = split_event_text(item[1])
        elif isinstance(item, dict):
            ts_raw = _first_present(item, TS_KEYS)
            raw_text = _first_present(item, TEXT_KEYS)
            raw_id = _first_present(item, ID_KEYS)
            parsed_id, parsed_name = split_event_text(raw_text)
            if isinstance(raw_id, int):
                event_id = raw_id
            elif isinstance(raw_id, str) and raw_id.strip().lstrip('+-').isdigit():
                event_id = int(raw_id.strip())
            else:
                event_id = parsed_id
            event_name = parsed_name
            if not event_name and raw_text not in (None, ''):
                event_name = str(raw_text).strip()
        else:
            event_id, event_name = split_event_text(item)

        if not event_name:
            event_name = '(unnamed event)'

        event_timestamp, event_timestamp_raw = _parse_event_timestamp(ts_raw)
        out.append(
            NormalizedOccurrence(
                snapshot_document_index=snapshot_document_index,
                snapshot_timestamp=snapshot_timestamp,
                source_block=source_block,
                log_type=log_type,
                source_position=position,
                event_timestamp=event_timestamp,
                event_timestamp_raw=event_timestamp_raw,
                event_id=event_id,
                event_name=event_name,
            )
        )
    return out
