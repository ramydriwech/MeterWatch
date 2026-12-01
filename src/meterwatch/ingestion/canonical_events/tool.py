from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from meterwatch.contracts import (
    CanonicalEvent,
    CanonicalManifest,
    CanonicalizationInfo,
    EventOccurrence,
    MeterInfo,
    SourceInfo,
    SourceOccurrence,
)
from meterwatch.ingestion.canonical_events import (
    LogStreamReconstructor,
    MetadataAccumulator,
    extract_snapshot_timestamp,
    iter_event_blocks,
    iter_json_documents,
    merge_log_streams_preserving_internal_order,
    normalize_event_block,
    stable_event_uid,
    validate_collections,
    write_json,
    write_jsonl,
)


TOOL_VERSION = '1.0.0'


def build_canonical_events(
    *,
    input_json: str | Path,
    analysis_id: str,
    output_root: str | Path = 'data/processed',
    overwrite: bool = False,
    min_alignment_ratio: float = 0.60,
) -> dict[str, Any]:
    input_path = Path(input_json).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not analysis_id.strip():
        raise ValueError('analysis_id cannot be empty.')
    if not (0.0 <= min_alignment_ratio <= 1.0):
        raise ValueError('min_alignment_ratio must be between 0 and 1.')

    shared_dir = Path(output_root) / analysis_id / 'shared'
    output_paths = {
        'manifest': shared_dir / 'canonical_manifest.json',
        'events': shared_dir / 'canonical_events.jsonl',
        'occurrences': shared_dir / 'event_occurrences.jsonl',
        'report': shared_dir / 'canonicalization_report.json',
    }
    existing = [str(path) for path in output_paths.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            'Canonical outputs already exist. Use --overwrite to replace them: '
            + ', '.join(existing)
        )

    metadata = MetadataAccumulator(raw_file=input_path.name)
    reconstructors: dict[str, LogStreamReconstructor] = {}
    snapshot_count = 0
    raw_occurrence_count = 0
    normalization_warnings: list[str] = []

    for snapshot_index, doc in enumerate(iter_json_documents(input_path)):
        snapshot_count += 1
        metadata.observe(doc)
        snapshot_timestamp = extract_snapshot_timestamp(doc)

        seen_paths_this_snapshot: set[str] = set()
        for block in iter_event_blocks(doc):
            log_key = block.path
            if log_key in seen_paths_this_snapshot:
                normalization_warnings.append(
                    f'Duplicate event block path in snapshot {snapshot_index}: {log_key!r}; later duplicate ignored.'
                )
                continue
            seen_paths_this_snapshot.add(log_key)

            occurrences = normalize_event_block(
                value=block.value,
                log_type=block.log_type,
                source_block=block.path,
                snapshot_document_index=snapshot_index,
                snapshot_timestamp=snapshot_timestamp,
            )
            if not occurrences:
                continue
            raw_occurrence_count += len(occurrences)

            reconstructor = reconstructors.get(log_key)
            if reconstructor is None:
                reconstructor = LogStreamReconstructor(
                    log_key=log_key,
                    log_type=block.log_type,
                    discovery_order=len(reconstructors),
                    min_alignment_ratio=min_alignment_ratio,
                )
                reconstructors[log_key] = reconstructor
            reconstructor.process_snapshot(occurrences)

    if snapshot_count == 0:
        raise ValueError('No JSON document/snapshot was found in the input.')
    if not reconstructors:
        raise ValueError('No event-log block containing events was detected.')

    meter_id, meter_type, product = metadata.finalized()

    streams = [
        (key, recon.discovery_order, recon.logical_events)
        for key, recon in reconstructors.items()
    ]
    merged = merge_log_streams_preserving_internal_order(streams)

    canonical_events: list[CanonicalEvent] = []
    event_occurrences: list[EventOccurrence] = []
    invalid_event_timestamp_count = 0

    for global_index, (log_key, logical_event) in enumerate(merged):
        uid = stable_event_uid(
            meter_id=meter_id,
            log_key=log_key,
            logical_index=logical_event.logical_index,
            event=logical_event,
        )
        if logical_event.event_timestamp is None:
            invalid_event_timestamp_count += 1

        canonical_events.append(
            CanonicalEvent(
                event_index=global_index,
                event_uid=uid,
                log_type=logical_event.log_type,
                event_timestamp=logical_event.event_timestamp,
                event_id=logical_event.event_id,
                event_name=logical_event.event_name,
                source_position=logical_event.reference_source_position,
            )
        )

        event_occurrences.append(
            EventOccurrence(
                event_uid=uid,
                occurrences=[
                    SourceOccurrence(
                        snapshot_document_index=occ.snapshot_document_index,
                        snapshot_timestamp=occ.snapshot_timestamp,
                        source_block=occ.source_block,
                        source_position=occ.source_position,
                    )
                    for occ in logical_event.occurrences
                ],
            )
        )

    manifest = CanonicalManifest(
        schema_version='1.0',
        analysis_id=analysis_id,
        source=SourceInfo(raw_file=input_path.name),
        meter=MeterInfo(
            meter_id=meter_id,
            meter_type=meter_type,
            product=product,
        ),
        canonicalization=CanonicalizationInfo(event_count=len(canonical_events)),
    )

    validate_collections(
        manifest=manifest,
        events=canonical_events,
        occurrences=event_occurrences,
    )

    per_log = {}
    for key, recon in reconstructors.items():
        stats = recon.stats
        per_log[key] = {
            'log_type': recon.log_type,
            'discovery_order': recon.discovery_order,
            'snapshot_count_with_data': stats.snapshot_count,
            'raw_occurrence_count': stats.raw_occurrence_count,
            'logical_event_count': stats.logical_event_count,
            'matched_occurrence_count': stats.matched_occurrence_count,
            'reset_or_low_overlap_count': stats.reset_or_low_overlap_count,
            'strategy_counts': stats.strategy_counts,
        }

    repeated_occurrences = raw_occurrence_count - len(canonical_events)
    report = {
        'tool': 'canonical_event_builder',
        'tool_version': TOOL_VERSION,
        'status': 'success',
        'analysis_id': analysis_id,
        'input_file': str(input_path),
        'snapshot_count': snapshot_count,
        'meter': {
            'meter_id': meter_id,
            'meter_type': meter_type,
            'product': product,
        },
        'detected_log_count': len(reconstructors),
        'raw_occurrence_count': raw_occurrence_count,
        'canonical_event_count': len(canonical_events),
        'repeated_snapshot_occurrence_count': max(0, repeated_occurrences),
        'invalid_event_timestamp_count': invalid_event_timestamp_count,
        'reconstruction': {
            'min_alignment_ratio': min_alignment_ratio,
            'per_log': per_log,
        },
        'warnings': metadata.warnings + normalization_warnings,
        'outputs': {name: str(path) for name, path in output_paths.items()},
    }

    shared_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_paths['manifest'], manifest)
    write_jsonl(output_paths['events'], canonical_events)
    write_jsonl(output_paths['occurrences'], event_occurrences)
    write_json(output_paths['report'], report)
    return report


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog='python -m meterwatch.ingestion.canonical_events.tool',
        description='Reconstruct canonical logical smart-meter events from raw JSON snapshots.',
    )
    sub = parser.add_subparsers(dest='command', required=True)

    run = sub.add_parser('run', help='Build canonical manifest/events/provenance files.')
    run.add_argument('--input-json', required=True)
    run.add_argument('--analysis-id', required=True)
    run.add_argument('--output-root', default='data/processed')
    run.add_argument('--overwrite', action='store_true')
    run.add_argument('--min-alignment-ratio', type=float, default=0.60)

    validate = sub.add_parser('validate-output', help='Validate already generated canonical files.')
    validate.add_argument('--analysis-id', required=True)
    validate.add_argument('--output-root', default='data/processed')
    return parser


def validate_generated_output(*, analysis_id: str, output_root: str | Path = 'data/processed') -> dict[str, Any]:
    root = Path(output_root) / analysis_id / 'shared'
    manifest_path = root / 'canonical_manifest.json'
    events_path = root / 'canonical_events.jsonl'
    occurrences_path = root / 'event_occurrences.jsonl'

    manifest = CanonicalManifest.model_validate_json(manifest_path.read_text(encoding='utf-8'))
    canonical_events = [
        CanonicalEvent.model_validate_json(line)
        for line in events_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    event_occurrences = [
        EventOccurrence.model_validate_json(line)
        for line in occurrences_path.read_text(encoding='utf-8').splitlines()
        if line.strip()
    ]
    validate_collections(
        manifest=manifest,
        events=canonical_events,
        occurrences=event_occurrences,
    )
    return {
        'status': 'valid',
        'analysis_id': analysis_id,
        'event_count': len(canonical_events),
        'occurrence_record_count': len(event_occurrences),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == 'run':
        report = build_canonical_events(
            input_json=args.input_json,
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            overwrite=args.overwrite,
            min_alignment_ratio=args.min_alignment_ratio,
        )
        _print_json(report)
        return 0
    if args.command == 'validate-output':
        _print_json(
            validate_generated_output(
                analysis_id=args.analysis_id,
                output_root=args.output_root,
            )
        )
        return 0
    raise AssertionError(args.command)


if __name__ == '__main__':
    raise SystemExit(main())
