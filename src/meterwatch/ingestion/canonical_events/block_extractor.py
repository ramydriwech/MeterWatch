from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable


TS_KEYS = {
    'Timestamp', 'Time', 'DateTime', 'Clock',
    'timestamp', 'time', 'datetime', 'clock', 'date', 'Date',
}
TEXT_KEYS = {
    'Event', 'Description', 'Text', 'Event Text', 'Status',
    'event', 'description', 'text', 'status', 'message', 'name',
}
ID_KEYS = {
    'Event ID', 'EventID', 'Code', 'Event Code', 'event_id',
    'Error Code', 'id', 'code',
}


@dataclass(frozen=True)
class EventBlock:
    path: str
    log_type: str
    value: Any
    discovery_order: int


def _is_event_like_list(value: list[Any]) -> bool:
    if not value:
        return False
    sample = value[: min(8, len(value))]
    hits = 0
    for item in sample:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            if isinstance(item[0], (str, int, float)):
                hits += 1
                continue
        if isinstance(item, dict):
            has_ts = any(k in item for k in TS_KEYS)
            has_event = any(k in item for k in TEXT_KEYS) or any(k in item for k in ID_KEYS)
            if has_ts and has_event:
                hits += 1
    return hits > 0


def _name_suggests_log(name: str) -> bool:
    n = name.strip().lower()
    return (
        'event log' in n
        or n.endswith(' log')
        or n.endswith(' logs')
        or n in {'communication log', 'fraud log', 'power quality log'}
    )


def _leaf(path: str) -> str:
    return path.rsplit(' > ', 1)[-1]


def iter_event_blocks(obj: Any, base_path: str = '') -> Iterable[EventBlock]:
    """
    Discover event-log-like blocks without treating general profile tables as
    events. Empty logs are ignored because they contain no event occurrences.
    """
    order = 0

    def walk(node: Any, path: str):
        nonlocal order
        if isinstance(node, dict):
            for key, value in node.items():
                child_path = f'{path} > {key}' if path else str(key)
                if isinstance(value, list):
                    if value and _name_suggests_log(str(key)) and _is_event_like_list(value):
                        yield EventBlock(
                            path=child_path,
                            log_type=str(key),
                            value=value,
                            discovery_order=order,
                        )
                        order += 1
                    elif value and _is_event_like_list(value) and 'event' in str(key).lower():
                        yield EventBlock(
                            path=child_path,
                            log_type=str(key),
                            value=value,
                            discovery_order=order,
                        )
                        order += 1
                    else:
                        for item in value:
                            if isinstance(item, (dict, list)):
                                yield from walk(item, child_path)
                elif isinstance(value, dict):
                    # Some exports wrap log rows under a nested dict.
                    if _name_suggests_log(str(key)):
                        sublists = [v for v in value.values() if isinstance(v, list) and v]
                        if sublists and any(_is_event_like_list(v) for v in sublists):
                            yield EventBlock(
                                path=child_path,
                                log_type=str(key),
                                value=value,
                                discovery_order=order,
                            )
                            order += 1
                    yield from walk(value, child_path)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)):
                    yield from walk(item, path)

    yield from walk(obj, base_path)
