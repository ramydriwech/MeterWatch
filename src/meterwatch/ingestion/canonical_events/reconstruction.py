from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from .normalizer import NormalizedOccurrence


@dataclass
class LogicalEvent:
    log_type: str
    source_block: str
    logical_index: int
    event_timestamp: Optional[str]
    event_id: Optional[int]
    event_name: str
    reference_source_position: int
    occurrences: list[NormalizedOccurrence] = field(default_factory=list)


@dataclass
class SnapshotStats:
    matched: int = 0
    created: int = 0
    strategy: str = 'initial'
    overlap_ratio: float = 0.0


@dataclass
class LogReconstructionStats:
    snapshot_count: int = 0
    raw_occurrence_count: int = 0
    logical_event_count: int = 0
    matched_occurrence_count: int = 0
    reset_or_low_overlap_count: int = 0
    strategy_counts: dict[str, int] = field(default_factory=dict)

    def record(self, result: SnapshotStats) -> None:
        self.snapshot_count += 1
        self.matched_occurrence_count += result.matched
        self.strategy_counts[result.strategy] = self.strategy_counts.get(result.strategy, 0) + 1
        if result.strategy == 'reset':
            self.reset_or_low_overlap_count += 1


class LogStreamReconstructor:
    """
    Reconstruct one logical event stream from cumulative/rolling snapshots.

    Matching is occurrence-aware:
    - identical/prefix snapshots are matched by position,
    - full circular buffers are matched by the best cyclic shift,
    - other changes use order-preserving sequence alignment,
    - low-overlap snapshots are treated conservatively as a reset.

    No global `(timestamp, id, name)` deduplication is performed.
    """

    def __init__(
        self,
        *,
        log_key: str,
        log_type: str,
        discovery_order: int,
        min_alignment_ratio: float = 0.60,
        min_alignment_matches: int = 2,
    ) -> None:
        self.log_key = log_key
        self.log_type = log_type
        self.discovery_order = discovery_order
        self.min_alignment_ratio = min_alignment_ratio
        self.min_alignment_matches = min_alignment_matches
        self.logical_events: list[LogicalEvent] = []
        self._previous: list[NormalizedOccurrence] = []
        self._previous_mapping: list[int] = []
        self.stats = LogReconstructionStats()

    def _new_event(self, occ: NormalizedOccurrence) -> int:
        idx = len(self.logical_events)
        self.logical_events.append(
            LogicalEvent(
                log_type=occ.log_type,
                source_block=occ.source_block,
                logical_index=idx,
                event_timestamp=occ.event_timestamp,
                event_id=occ.event_id,
                event_name=occ.event_name,
                reference_source_position=occ.source_position,
                occurrences=[occ],
            )
        )
        return idx

    @staticmethod
    def _signatures(rows: list[NormalizedOccurrence]):
        return [row.signature for row in rows]

    @staticmethod
    def _best_cyclic_mapping(prev, curr):
        n = len(prev)
        if n == 0 or n != len(curr):
            return {}, 0, 0
        prev_sig = [x.signature for x in prev]
        curr_sig = [x.signature for x in curr]
        best_matches = -1
        best_shift = 0
        for shift in range(n):
            matches = sum(
                prev_sig[i] == curr_sig[(i + shift) % n]
                for i in range(n)
            )
            if matches > best_matches:
                best_matches = matches
                best_shift = shift
        mapping = {}
        for i in range(n):
            j = (i + best_shift) % n
            if prev_sig[i] == curr_sig[j]:
                mapping[j] = i
        return mapping, best_matches, best_shift

    @staticmethod
    def _sequence_mapping(prev, curr):
        prev_sig = [x.signature for x in prev]
        curr_sig = [x.signature for x in curr]
        matcher = SequenceMatcher(a=prev_sig, b=curr_sig, autojunk=False)
        mapping = {}
        for block in matcher.get_matching_blocks():
            for offset in range(block.size):
                mapping[block.b + offset] = block.a + offset
        return mapping

    def process_snapshot(self, current: list[NormalizedOccurrence]) -> SnapshotStats:
        self.stats.raw_occurrence_count += len(current)
        if not self._previous:
            mapping = [self._new_event(occ) for occ in current]
            self._previous = current
            self._previous_mapping = mapping
            result = SnapshotStats(matched=0, created=len(current), strategy='initial', overlap_ratio=0.0)
            self.stats.logical_event_count = len(self.logical_events)
            self.stats.record(result)
            return result

        prev = self._previous
        prev_map = self._previous_mapping
        prev_sig = self._signatures(prev)
        curr_sig = self._signatures(current)

        position_map: dict[int, int] = {}
        strategy = 'sequence'

        if curr_sig == prev_sig:
            position_map = {i: i for i in range(len(current))}
            strategy = 'identical'
        elif len(current) >= len(prev) and curr_sig[: len(prev)] == prev_sig:
            position_map = {i: i for i in range(len(prev))}
            strategy = 'prefix_append'
        elif len(current) == len(prev) and len(current) >= 2:
            cyclic_map, cyclic_matches, _shift = self._best_cyclic_mapping(prev, current)
            cyclic_ratio = cyclic_matches / max(1, len(current))
            if cyclic_matches >= self.min_alignment_matches and cyclic_ratio >= self.min_alignment_ratio:
                position_map = cyclic_map
                strategy = 'cyclic'
            else:
                position_map = self._sequence_mapping(prev, current)
        else:
            position_map = self._sequence_mapping(prev, current)

        matched = len(position_map)
        denominator = max(1, min(len(prev), len(current)))
        ratio = matched / denominator
        if (
            matched < min(self.min_alignment_matches, denominator)
            or ratio < self.min_alignment_ratio
        ):
            position_map = {}
            matched = 0
            ratio = 0.0
            strategy = 'reset'

        current_mapping: list[int] = [-1] * len(current)
        for curr_pos, prev_pos in position_map.items():
            logical_idx = prev_map[prev_pos]
            self.logical_events[logical_idx].occurrences.append(current[curr_pos])
            current_mapping[curr_pos] = logical_idx

        created = 0
        for curr_pos, occ in enumerate(current):
            if current_mapping[curr_pos] != -1:
                continue
            current_mapping[curr_pos] = self._new_event(occ)
            created += 1

        self._previous = current
        self._previous_mapping = current_mapping
        result = SnapshotStats(
            matched=matched,
            created=created,
            strategy=strategy,
            overlap_ratio=ratio,
        )
        self.stats.logical_event_count = len(self.logical_events)
        self.stats.record(result)
        return result


def stable_event_uid(*, meter_id: str, log_key: str, logical_index: int, event: LogicalEvent) -> str:
    seed = '|'.join(
        [
            meter_id,
            log_key,
            str(logical_index),
            event.event_timestamp or '',
            str(event.event_id) if event.event_id is not None else '',
            event.event_name,
        ]
    )
    digest = hashlib.sha256(seed.encode('utf-8')).hexdigest()[:20]
    return f'evt_{digest}'


def merge_log_streams_preserving_internal_order(
    streams: list[tuple[str, int, list[LogicalEvent]]],
) -> list[tuple[str, LogicalEvent]]:
    """
    Deterministic order-preserving k-way merge.

    It never reorders events inside a reconstructed log stream. Parsed event
    timestamps are used only to choose among the *current heads* of different
    logs. This gives a useful cross-log chronology without erasing an observed
    rollback/order anomaly inside one logbook.
    """
    cursors = {key: 0 for key, _order, _events in streams}
    by_key = {key: (order, events) for key, order, events in streams}
    output: list[tuple[str, LogicalEvent]] = []

    def time_key(event: LogicalEvent):
        # ISO-8601 strings are lexicographically sortable when they use the same
        # normalized representation produced by the normalizer. Missing values
        # sort after valid timestamps.
        return (1, '') if event.event_timestamp is None else (0, event.event_timestamp)

    while True:
        candidates = []
        for key, (order, events) in by_key.items():
            idx = cursors[key]
            if idx >= len(events):
                continue
            event = events[idx]
            candidates.append((time_key(event), order, key, event))
        if not candidates:
            break
        _tk, _order, key, event = min(candidates, key=lambda row: (row[0], row[1], row[2]))
        output.append((key, event))
        cursors[key] += 1

    return output
