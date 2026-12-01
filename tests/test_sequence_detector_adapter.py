import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.detection.sequence_adapter import build_adapter_payload


class SequenceAdapterTests(unittest.TestCase):
    def test_maps_sequence_to_historical_contract(self):
        view = {
            "schema_version":"1.0", "analysis_id":"a", "analysis_unit_id":"seq_00000", "sequence_index":0,
            "core":{"start_event_index":0,"end_event_index":1,"events":[
                {"event_index":0,"event_timestamp":"2026-01-01T00:00:00","log_type":"Standard Event Log","event_id":1,"event_name":"Power down"},
                {"event_index":1,"event_timestamp":"2026-01-01T00:01:00","log_type":"Standard Event Log","event_id":2,"event_name":"Power up"},
            ]},
            "context":{"before_events":[{"event_index":-1,"event_timestamp":"2025-12-31T23:59:00","event_name":"Earlier"}],"after_events":[]},
            "representations":{},
        }
        q = {"context_facts":{"device_context":{"App Fw Version":"04.23"},"auxiliary_context_refs":["aux.json"]}}
        out = build_adapter_payload(analysis_id="a", analysis_unit_id="seq_00000", iteration=1, sequence_index=0, meter_id="M1", product="volta", meter_type="MX100", view=view, sequence_view_path="sequence_views.jsonl", query_payload=q)
        self.assertEqual(out["source_kind"], "event_sequence")
        self.assertEqual(out["chunk"]["start_row"], 0)
        self.assertEqual(out["chunk"]["end_row_exclusive"], 2)
        self.assertIn("event_id=1", out["chunk"]["chunk_text"])
        self.assertEqual(out["chunk"]["context_chunk"]["lookback_rows"], 1)
        self.assertEqual(out["chunk"]["context_chunk"]["device_context"]["App Fw Version"], "04.23")
        self.assertEqual(out["source_refs"]["auxiliary_context_refs"], ["aux.json"])

    def test_context_after_not_in_historical_context(self):
        view = {"core":{"events":[{"event_index":5,"event_timestamp":"x","event_name":"A"}],"start_event_index":5,"end_event_index":5},"context":{"before_events":[],"after_events":[{"event_index":6,"event_timestamp":"y","event_name":"B"}]},"representations":{"context_after_text":"FUTURE"}}
        out = build_adapter_payload(analysis_id="a", analysis_unit_id="s", iteration=1, sequence_index=0, meter_id="m", product=None, meter_type=None, view=view, sequence_view_path="v")
        self.assertNotIn("FUTURE", json.dumps(out["chunk"]["context_chunk"]))
        self.assertEqual(out["compatibility"]["context_after_preserved_as_metadata_only"], "FUTURE")

    def test_lp_status_backfill_from_auxiliary_ref(self):
        with tempfile.TemporaryDirectory() as td:
            aux = Path(td) / "Load_Profile.json"
            aux.write_text(json.dumps({"data":[{"Clock":"2025-12-31T23:50:00","LP1 Status":3}]}), encoding="utf-8")
            view = {"core":{"events":[{"event_index":0,"event_timestamp":"2026-01-01T00:00:00","event_name":"A"}],"start_event_index":0,"end_event_index":0},"context":{"before_events":[],"after_events":[]},"representations":{}}
            q={"context_facts":{"auxiliary_context_refs":[str(aux)]}}
            out=build_adapter_payload(analysis_id="a",analysis_unit_id="s",iteration=1,sequence_index=0,meter_id="m",product=None,meter_type=None,view=view,sequence_view_path="v",query_payload=q)
            self.assertEqual(out["chunk"]["context_chunk"]["lp_status_decode"][0]["field"], "LP1 Status")


if __name__ == "__main__": unittest.main()
