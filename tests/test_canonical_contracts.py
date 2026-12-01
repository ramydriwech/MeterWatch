import unittest
from pydantic import ValidationError

from meterwatch.contracts import AnalysisUnit, CanonicalEvent, CanonicalManifest, EventOccurrence


class TestCanonicalContractsV1(unittest.TestCase):
    def test_manifest_valid(self):
        obj = CanonicalManifest.model_validate({
            "schema_version": "1.0",
            "analysis_id": "analysis_001",
            "source": {"raw_file": "MTR1030712345671_MX100_VOLTA.json"},
            "meter": {
                "meter_id": "MTR1030712345671",
                "meter_type": "MX100",
                "product": "VOLTA"
            },
            "canonicalization": {"event_count": 2840}
        })
        self.assertEqual(obj.canonicalization.event_count, 2840)

    def test_event_valid(self):
        obj = CanonicalEvent.model_validate({
            "event_index": 205,
            "event_uid": "evt_a13f",
            "log_type": "Standard Event Log",
            "event_timestamp": "2024-05-22T19:22:35",
            "event_id": 21,
            "event_name": "Power failure grid",
            "source_position": 247
        })
        self.assertEqual(obj.event_index, 205)

    def test_occurrence_valid(self):
        obj = EventOccurrence.model_validate({
            "event_uid": "evt_a13f",
            "occurrences": [{
                "snapshot_document_index": 3,
                "snapshot_timestamp": "2025-04-03T10:29:17.656000",
                "source_block": "Standard Event Log",
                "source_position": 120
            }]
        })
        self.assertEqual(len(obj.occurrences), 1)

    def test_analysis_unit_valid(self):
        obj = AnalysisUnit.model_validate({
            "schema_version": "1.0",
            "analysis_id": "analysis_001",
            "analysis_unit_id": "seq_00042",
            "sequence_index": 42,
            "start_event_index": 205,
            "end_event_index": 224,
            "event_indices": list(range(205, 225)),
            "window_size": 20,
            "stride": 5,
            "context": {
                "before_event_indices": [200, 201, 202, 203, 204],
                "after_event_indices": [225, 226, 227, 228, 229]
            }
        })
        self.assertEqual(len(obj.event_indices), 20)

    def test_extra_field_rejected(self):
        with self.assertRaises(ValidationError):
            CanonicalEvent.model_validate({
                "event_index": 0,
                "event_uid": "evt_0",
                "log_type": "Standard Event Log",
                "event_timestamp": None,
                "event_id": 1,
                "event_name": "Power Down",
                "source_position": 0,
                "confidence": 0.99
            })

    def test_wrong_version_rejected(self):
        with self.assertRaises(ValidationError):
            CanonicalManifest.model_validate({
                "schema_version": "2.0",
                "analysis_id": "analysis_001",
                "source": {"raw_file": "meter.json"},
                "meter": {"meter_id": "MTR1", "meter_type": "MX100", "product": "VOLTA"},
                "canonicalization": {"event_count": 1}
            })

    def test_non_contiguous_indices_rejected(self):
        with self.assertRaises(ValidationError):
            AnalysisUnit.model_validate({
                "schema_version": "1.0",
                "analysis_id": "analysis_001",
                "analysis_unit_id": "seq_00000",
                "sequence_index": 0,
                "start_event_index": 0,
                "end_event_index": 20,
                "event_indices": list(range(19)) + [20],
                "window_size": 20,
                "stride": 5,
                "context": {"before_event_indices": [], "after_event_indices": []}
            })

    def test_context_overlap_rejected(self):
        with self.assertRaises(ValidationError):
            AnalysisUnit.model_validate({
                "schema_version": "1.0",
                "analysis_id": "analysis_001",
                "analysis_unit_id": "seq_00000",
                "sequence_index": 0,
                "start_event_index": 0,
                "end_event_index": 19,
                "event_indices": list(range(20)),
                "window_size": 20,
                "stride": 5,
                "context": {"before_event_indices": [], "after_event_indices": [19, 20, 21]}
            })


if __name__ == "__main__":
    unittest.main()
