import json
import tempfile
import unittest
from pathlib import Path
from meterwatch.detection.auxiliary_adapter import adapt_file, preload_profile_status_rows

class ProfileStatusBackfillTests(unittest.TestCase):
    def test_legacy_backfill_replaces_chunk_decode_when_history_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p2 = root / "aux_2__Load_Profile_With_Period_2.json"
            p1 = root / "aux_5__Load_Profile_With_Period_1.json"
            p2.write_text(json.dumps([
                {"Clock":"2026-01-10T00:00:00","LP2 Status":128},
                {"Clock":"2026-01-15T00:00:00","LP2 Status":5},
            ]), encoding="utf-8")
            p1.write_text(json.dumps([
                {"Clock":"2026-01-20T00:45:00","LP1 Status":0},
                {"Clock":"2026-01-20T01:15:00","LP1 Status":5},
            ]), encoding="utf-8")
            history = preload_profile_status_rows(root)
            req = adapt_file(path=p1, analysis_id="a", meter_id="m", product="volta", meter_type="MX100", chunk_rows=2, lookback_rows=5, profile_status_rows=history)[0]
            ctx = req["chunk"]["context_chunk"]
            self.assertEqual(len(ctx["status_rows"]), 2)
            self.assertEqual([x["field"] for x in ctx["lp_status_decode"]], ["LP2Status", "LP2Status"])
            self.assertEqual(ctx["lp_status_decode"][-1]["value"], 5)

if __name__ == "__main__":
    unittest.main()
