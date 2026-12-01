from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.contracts import CanonicalEvent, CanonicalManifest, EventOccurrence
from meterwatch.ingestion.canonical_events.tool import build_canonical_events, validate_generated_output
from meterwatch.ingestion.canonical_events.parser import iter_json_documents


def meter_doc(*, ts='2026-01-01T00:00:00', standard=None, communication=None):
    doc = {
        'COSEM Logical Device Name': 'MTR_TEST',
        'MeterType': 'MX100',
        'Product': 'VOLTA',
        '@timestamp': ts,
    }
    if standard is not None:
        doc['Standard Event Log'] = standard
    if communication is not None:
        doc['Communication Log'] = communication
    return doc


def row(ts: str, text: str):
    return [ts, text]


class TestCanonicalEventBuilder(unittest.TestCase):
    def _build(self, docs, analysis_id='a1'):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        input_path = root / 'meter.json'
        input_path.write_text(json.dumps(docs), encoding='utf-8')
        report = build_canonical_events(
            input_json=input_path,
            analysis_id=analysis_id,
            output_root=root / 'processed',
        )
        shared = root / 'processed' / analysis_id / 'shared'
        manifest = CanonicalManifest.model_validate_json(
            (shared / 'canonical_manifest.json').read_text(encoding='utf-8')
        )
        events = [
            CanonicalEvent.model_validate_json(line)
            for line in (shared / 'canonical_events.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        occurrences = [
            EventOccurrence.model_validate_json(line)
            for line in (shared / 'event_occurrences.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip()
        ]
        return root, report, manifest, events, occurrences

    def test_parser_reads_json_array(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'x.json'
            path.write_text(json.dumps([{'a': 1}, {'a': 2}]), encoding='utf-8')
            self.assertEqual(list(iter_json_documents(path)), [{'a': 1}, {'a': 2}])

    def test_parser_reads_ndjson(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / 'x.ndjson'
            path.write_text('{"a":1}\n{"a":2}\n', encoding='utf-8')
            self.assertEqual(list(iter_json_documents(path)), [{'a': 1}, {'a': 2}])

    def test_single_snapshot_builds_contracts(self):
        docs = [meter_doc(standard=[
            row('01/01/2026 10:00:00', '1:Power Down'),
            row('01/01/2026 10:01:00', '2:Power Up'),
        ])]
        root, report, manifest, events, occurrences = self._build(docs)
        self.assertEqual(manifest.schema_version, '1.0')
        self.assertEqual(manifest.meter.meter_id, 'MTR_TEST')
        self.assertEqual(manifest.canonicalization.event_count, 2)
        self.assertEqual([e.event_index for e in events], [0, 1])
        self.assertEqual([e.event_name for e in events], ['Power Down', 'Power Up'])
        self.assertEqual(len(occurrences), 2)
        self.assertEqual(report['raw_occurrence_count'], 2)

    def test_same_events_in_repeated_snapshot_are_one_logical_event_each(self):
        standard = [
            row('01/01/2026 10:00:00', '1:Power Down'),
            row('01/01/2026 10:01:00', '2:Power Up'),
        ]
        docs = [
            meter_doc(ts='2026-01-01T11:00:00', standard=standard),
            meter_doc(ts='2026-01-01T12:00:00', standard=standard),
        ]
        _root, report, _manifest, events, occurrences = self._build(docs)
        self.assertEqual(len(events), 2)
        self.assertEqual([len(o.occurrences) for o in occurrences], [2, 2])
        self.assertEqual(report['repeated_snapshot_occurrence_count'], 2)

    def test_true_duplicate_inside_same_snapshot_is_preserved(self):
        repeated = row('01/01/2026 10:00:00', '47:One or more parameters changed')
        docs = [meter_doc(standard=[repeated, repeated])]
        _root, _report, _manifest, events, occurrences = self._build(docs)
        self.assertEqual(len(events), 2)
        self.assertNotEqual(events[0].event_uid, events[1].event_uid)
        self.assertEqual(len(occurrences[0].occurrences), 1)
        self.assertEqual(len(occurrences[1].occurrences), 1)

    def test_prefix_growth_creates_only_new_tail(self):
        first = [
            row('01/01/2026 10:00:00', '1:A'),
            row('01/01/2026 10:01:00', '2:B'),
        ]
        second = first + [row('01/01/2026 10:02:00', '3:C')]
        docs = [
            meter_doc(ts='2026-01-01T11:00:00', standard=first),
            meter_doc(ts='2026-01-01T12:00:00', standard=second),
        ]
        _root, report, _manifest, events, occurrences = self._build(docs)
        self.assertEqual(len(events), 3)
        self.assertEqual([len(o.occurrences) for o in occurrences], [2, 2, 1])
        stats = report['reconstruction']['per_log']['Standard Event Log']
        self.assertEqual(stats['strategy_counts']['prefix_append'], 1)

    def test_circular_buffer_rotation_does_not_duplicate_overlap(self):
        first = [
            row('01/01/2026 10:00:00', '1:A'),
            row('01/01/2026 10:01:00', '2:B'),
            row('01/01/2026 10:02:00', '3:C'),
            row('01/01/2026 10:03:00', '4:D'),
            row('01/01/2026 10:04:00', '5:E'),
        ]
        second = [
            row('01/01/2026 10:02:00', '3:C'),
            row('01/01/2026 10:03:00', '4:D'),
            row('01/01/2026 10:04:00', '5:E'),
            row('01/01/2026 10:05:00', '6:F'),
            row('01/01/2026 10:06:00', '7:G'),
        ]
        docs = [
            meter_doc(ts='2026-01-01T11:00:00', standard=first),
            meter_doc(ts='2026-01-01T12:00:00', standard=second),
        ]
        _root, report, _manifest, events, occurrences = self._build(docs)
        self.assertEqual(len(events), 7)
        self.assertEqual([e.event_name for e in events], ['A', 'B', 'C', 'D', 'E', 'F', 'G'])
        self.assertEqual([len(o.occurrences) for o in occurrences], [1, 1, 2, 2, 2, 1, 1])
        stats = report['reconstruction']['per_log']['Standard Event Log']
        self.assertEqual(stats['strategy_counts']['cyclic'], 1)

    def test_low_overlap_is_conservative_reset(self):
        first = [row('01/01/2026 10:00:00', '1:A'), row('01/01/2026 10:01:00', '2:B')]
        second = [row('02/01/2026 10:00:00', '9:X'), row('02/01/2026 10:01:00', '10:Y')]
        docs = [
            meter_doc(ts='2026-01-01T11:00:00', standard=first),
            meter_doc(ts='2026-01-02T11:00:00', standard=second),
        ]
        _root, report, _manifest, events, _occurrences = self._build(docs)
        self.assertEqual(len(events), 4)
        stats = report['reconstruction']['per_log']['Standard Event Log']
        self.assertEqual(stats['reset_or_low_overlap_count'], 1)

    def test_invalid_event_timestamp_is_preserved_as_event_with_null_timestamp(self):
        docs = [meter_doc(standard=[row('not-a-date', '5:Clock adjusted')])]
        _root, report, _manifest, events, occurrences = self._build(docs)
        self.assertEqual(len(events), 1)
        self.assertIsNone(events[0].event_timestamp)
        self.assertEqual(report['invalid_event_timestamp_count'], 1)
        self.assertEqual(occurrences[0].occurrences[0].source_position, 0)

    def test_cross_log_merge_preserves_internal_rollback_order(self):
        docs = [meter_doc(
            standard=[
                row('01/01/2026 10:00:00', '1:Standard first'),
                row('01/01/2026 09:00:00', '2:Standard rollback'),
            ],
            communication=[
                row('01/01/2026 09:30:00', '100:Communication event'),
            ],
        )]
        _root, _report, _manifest, events, _occurrences = self._build(docs)
        self.assertEqual(
            [e.event_name for e in events],
            ['Communication event', 'Standard first', 'Standard rollback'],
        )

    def test_dict_event_shape_is_supported(self):
        docs = [meter_doc(standard=[
            {'Timestamp': '01/01/2026 10:00:00', 'Event ID': '51', 'Description': 'Firmware verification failure'}
        ])]
        _root, _report, _manifest, events, _occurrences = self._build(docs)
        self.assertEqual(events[0].event_id, 51)
        self.assertEqual(events[0].event_name, 'Firmware verification failure')

    def test_overwrite_protection_and_validation_command_logic(self):
        docs = [meter_doc(standard=[row('01/01/2026 10:00:00', '1:A')])]
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        input_path = root / 'meter.json'
        input_path.write_text(json.dumps(docs), encoding='utf-8')
        build_canonical_events(input_json=input_path, analysis_id='a', output_root=root / 'p')
        with self.assertRaises(FileExistsError):
            build_canonical_events(input_json=input_path, analysis_id='a', output_root=root / 'p')
        result = validate_generated_output(analysis_id='a', output_root=root / 'p')
        self.assertEqual(result['status'], 'valid')
        build_canonical_events(
            input_json=input_path,
            analysis_id='a',
            output_root=root / 'p',
            overwrite=True,
        )


if __name__ == '__main__':
    unittest.main()
