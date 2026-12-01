from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import (
    register_log_units,
    register_non_log_units,
    register_tool_output,
)
from meterwatch.detection.hybrid_detector_aux.tool import main
from meterwatch.detection.hybrid_detector_aux.shared_memory import (
    resolve_integrated_inputs,
)
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class HybridDetectorAuxSharedMemoryV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "processed"
        self.analysis_id = "hybrid_aux_v3_test"
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product="VOLTA",
            meter_id="M1",
            meter_type="MX100",
            user_goal="test",
        )

        non_log_units = Path(self.tmp.name) / "aux_units.jsonl"
        non_log_units.write_text(json.dumps({
            "schema_version": "1.0",
            "status": "success",
            "tool": "Auxiliary_Detector_Adapter",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "source_kind": "auxiliary_non_log",
            "block_name": "Load_Profile",
            "question": "Q",
            "goal": "G",
            "chunk": {
                "file_name": "aux.json",
                "chunk_index": 0,
                "start_row": 0,
                "end_row_exclusive": 20,
                "chunk_text": "Clock=x",
                "context_chunk": {},
                "is_toon": False,
            },
            "source_refs": {"input_path": "aux.json"},
        }) + "\n", encoding="utf-8")
        register_non_log_units(
            state_path=self.state_file,
            non_log_units_jsonl=non_log_units,
        )

        self.adapter_path = Path(self.tmp.name) / "aux_abc_0000.json"
        self.adapter_path.write_text(json.dumps({
            "schema_version": "1.0",
            "status": "success",
            "tool": "Auxiliary_Detector_Adapter",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "source_kind": "auxiliary_non_log",
            "meter_id": "M1",
            "question": "Q",
            "goal": "G",
            "chunk": {"chunk_text": "Clock=x"},
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="Auxiliary_Detector_Adapter",
            output_json=self.adapter_path,
            analysis_unit_id="aux_abc_0000",
            unit_type="non_log",
            iteration=1,
        )

        self.ka_path = Path(self.tmp.name) / "ka.json"
        self.ka_path.write_text(json.dumps({
            "status": "success",
            "tool": "Knowledge_Agent",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "selected_evidence": [],
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="Knowledge_Agent",
            output_json=self.ka_path,
            analysis_unit_id="aux_abc_0000",
            unit_type="non_log",
            iteration=1,
        )

        log_units = Path(self.tmp.name) / "log_units.jsonl"
        log_units.write_text(json.dumps({
            "schema_version": "1.0",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "sequence_index": 0,
            "start_event_index": 0,
            "end_event_index": 19,
            "event_indices": list(range(20)),
            "window_size": 20,
            "stride": 5,
        }) + "\n", encoding="utf-8")
        register_log_units(
            state_path=self.state_file,
            log_units_jsonl=log_units,
            event_count=20,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_inputs_reads_both_refs_from_non_logs(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        adapter, ka = resolve_integrated_inputs(
            analysis_id=self.analysis_id,
            analysis_unit_id="aux_abc_0000",
            iteration=1,
            output_root=self.root,
        )
        self.assertEqual(adapter, self.adapter_path.resolve())
        self.assertEqual(ka, self.ka_path.resolve())
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))

    def test_main_writes_detector_artifact_without_mutating_shared_memory(self) -> None:
        result = {
            "schema_version": "1.0",
            "status": "success",
            "tool": "Hybrid_Detector",
            "tool_version": "1.0.2",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "source_kind": "auxiliary_non_log",
            "detections": [],
            "summary": {"candidate_count": 0, "unknown_only": True},
        }
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with patch("meterwatch.detection.hybrid_detector_aux.tool.run_detector", return_value=result):
            rc = main([
                "run", "--analysis-id", self.analysis_id,
                "--analysis-unit-id", "aux_abc_0000",
                "--output-root", str(self.root),
            ])
        self.assertEqual(rc, 0)
        output = self.root / self.analysis_id / "rag" / "detector" / "aux_abc_0000" / "hybrid_detector_i1.json"
        self.assertTrue(output.is_file())
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "success")
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id)
        )

    def test_aux_detector_rejects_log_unit_for_integrated_resolution(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with self.assertRaises(KeyError):
            resolve_integrated_inputs(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                iteration=1,
                output_root=self.root,
            )
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))

    def test_explicit_paths_preserve_standalone_mode(self) -> None:
        adapter, ka = resolve_integrated_inputs(
            analysis_id="standalone",
            analysis_unit_id="aux_x",
            iteration=1,
            output_root=Path(self.tmp.name) / "no_state",
            detector_input=str(self.adapter_path),
            knowledge_output=str(self.ka_path),
        )
        self.assertEqual(adapter, self.adapter_path.resolve())
        self.assertEqual(ka, self.ka_path.resolve())


if __name__ == "__main__":
    unittest.main()
