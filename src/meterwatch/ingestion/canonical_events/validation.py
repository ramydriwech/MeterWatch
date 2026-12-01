from __future__ import annotations


from meterwatch.contracts import CanonicalEvent, CanonicalManifest, EventOccurrence


def validate_collections(
    *,
    manifest: CanonicalManifest,
    events: list[CanonicalEvent],
    occurrences: list[EventOccurrence],
) -> None:
    if manifest.canonicalization.event_count != len(events):
        raise ValueError('Manifest event_count does not match canonical_events length.')

    event_indices = [event.event_index for event in events]
    if event_indices != list(range(len(events))):
        raise ValueError('event_index must be contiguous from 0 to N-1.')

    event_uids = [event.event_uid for event in events]
    if len(event_uids) != len(set(event_uids)):
        raise ValueError('event_uid values must be unique.')

    occurrence_uids = [record.event_uid for record in occurrences]
    if len(occurrence_uids) != len(set(occurrence_uids)):
        raise ValueError('Exactly one EventOccurrence record is expected per event_uid.')
    if set(occurrence_uids) != set(event_uids):
        raise ValueError('EventOccurrence event_uids must match CanonicalEvent event_uids exactly.')

    raw_occurrence_owner: dict[tuple[int, str, int], str] = {}
    canonical_by_uid = {event.event_uid: event for event in events}
    for record in occurrences:
        if not record.occurrences:
            raise ValueError(f'No source occurrences for {record.event_uid}.')
        canonical = canonical_by_uid[record.event_uid]
        if canonical.source_position != record.occurrences[0].source_position:
            raise ValueError(
                f'CanonicalEvent.source_position does not match first provenance occurrence for {record.event_uid}.'
            )
        for occ in record.occurrences:
            key = (occ.snapshot_document_index, occ.source_block, occ.source_position)
            previous = raw_occurrence_owner.get(key)
            if previous is not None and previous != record.event_uid:
                raise ValueError(
                    f'Raw occurrence {key} assigned to both {previous} and {record.event_uid}.'
                )
            raw_occurrence_owner[key] = record.event_uid
