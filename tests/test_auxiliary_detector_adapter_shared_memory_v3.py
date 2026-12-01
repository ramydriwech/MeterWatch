import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.detection.auxiliary_adapter import main
from meterwatch.memory.analysis_state.models import AnalysisState
from meterwatch.memory.analysis_state.store import create_state
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class AuxiliaryAdapterSharedMemoryV3Tests(unittest.TestCase):
    def _make_state(self, root: Path, analysis_id: str) -> Path:
        state_path = root / analysis_id / "shared_memory" / "analysis_state.json"
        state = AnalysisState(analysis_id=analysis_id)
        state.request.product = "volta"
        state.request.meter_id = "M1"
        state.request.meter_type = "MX100"
        create_state(state, state_path, overwrite=True)
        return state_path

    def test_outputs_are_written_without_registering_non_logs(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "aux_v3"
            self._make_state(root, analysis_id)
            aux_dir = root / "auxiliary"
            aux_dir.mkdir()
            source = aux_dir / "aux_period1__Load_Profile_With_Period_1.json"
            source.write_text(json.dumps([
                {"Clock": "2026-01-20T00:45:00", "LP1 Status": 0},
                {"Clock": "2026-01-20T01:15:00", "LP1 Status": 5},
                {"Clock": "2026-01-20T01:30:00", "LP1 Status": 0},
            ]), encoding="utf-8")
            before = snapshot_shared_memory(root, analysis_id)

            rc = main([
                "--analysis-id", analysis_id,
                "--meter-id", "M1",
                "--product", "volta",
                "--meter-type", "MX100",
                "--input", str(source),
                "--profile-status-dir", str(aux_dir),
                "--output-root", str(root),
                "--chunk-rows", "2",
                "--lookback-rows", "1",
                "--overwrite",
            ])
            self.assertEqual(rc, 0)
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, analysis_id)
            )

            requests_path = root / analysis_id / "rag" / "auxiliary_detector" / "requests.jsonl"
            requests = [json.loads(line) for line in requests_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(requests), 2)
            for payload in requests:
                self.assertIn("question", payload)
                self.assertIn("goal", payload)
                self.assertNotIn("knowledge_request", payload)
                self.assertTrue(payload["shared_memory"]["register_as_non_log_unit"])
                self.assertEqual(payload["shared_memory"]["unit_type"], "non_log")
                chunk = requests_path.parent / "chunks" / f"{payload['analysis_unit_id']}.json"
                self.assertTrue(chunk.is_file())

    def test_no_shared_memory_keeps_standalone_behavior(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = root / "Load_Profile.json"
            source.write_text(json.dumps([{"Clock": "2026-01-01T00:00:00", "LP1 Status": 0}]), encoding="utf-8")
            rc = main([
                "--analysis-id", "standalone",
                "--meter-id", "M1",
                "--input", str(source),
                "--output-root", str(root),
                "--overwrite",
            ])
            self.assertEqual(rc, 0)
            self.assertTrue((root / "standalone" / "rag" / "auxiliary_detector" / "requests.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
