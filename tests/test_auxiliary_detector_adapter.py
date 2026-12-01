import json
import tempfile
import unittest
from pathlib import Path
from meterwatch.detection.auxiliary_adapter import adapt_file, decode_lp_status

class AuxiliaryAdapterTests(unittest.TestCase):
    def test_legacy_wrapped_json_and_chunking(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"Load_Profile.json"
            p.write_text(json.dumps({"block_name":"Load Profile","data":[{"Clock":"2026-01-01T00:00:00","LP3 Status":3,"Energy":10},{"Clock":"2026-01-01T00:15:00","LP3 Status":0,"Energy":11}]}), encoding="utf-8")
            rows = adapt_file(path=p, analysis_id="a", meter_id="m", product="volta", meter_type="MX100", chunk_rows=1, lookback_rows=1)
            self.assertEqual(len(rows), 2)
            self.assertIn("Clock=", rows[0]["chunk"]["chunk_text"])
            self.assertEqual(rows[1]["chunk"]["context_chunk"]["lookback_rows"], 1)
            self.assertFalse(rows[0]["shared_memory"]["register_as_sequence_unit"])
            self.assertIn("without deciding", rows[0]["goal"])
    def test_lp_status_decode(self):
        decoded = decode_lp_status(3)
        self.assertEqual({x["code"] for x in decoded["bits"]}, {"ERR","CIV"})

if __name__ == "__main__": unittest.main()
