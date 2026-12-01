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
from meterwatch.detection.hybrid_detector.tool import DetectorOutputValidationError, main
from meterwatch.detection.hybrid_detector.shared_memory import resolve_integrated_inputs
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class HybridDetectorSharedMemoryV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "processed"
        self.analysis_id = "hybrid_v3_test"
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product="VOLTA",
            meter_id="M1",
            meter_type="MX100",
            user_goal="test",
        )

        log_units = Path(self.tmp.name) / "analysis_units.jsonl"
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
        register_log_units(state_path=self.state_file, log_units_jsonl=log_units, event_count=20)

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
        register_non_log_units(state_path=self.state_file, non_log_units_jsonl=non_log_units)

        self.adapter_path = (
            self.root / self.analysis_id / "rag" / "detector_adapter" /
            "seq_00000" / "detector_input_i1.json"
        )
        self.adapter_path.parent.mkdir(parents=True, exist_ok=True)
        self.adapter_path.write_text(json.dumps({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 1,
            "meter_id": "M1",
            "chunk": {"chunk_text": "x"},
        }), encoding="utf-8")

        self.ka_path = Path(self.tmp.name) / "ka.json"
        self.ka_path.write_text(json.dumps({
            "status": "success",
            "tool": "Knowledge_Agent",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 1,
            "selected_evidence": [],
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="Knowledge_Agent",
            output_json=self.ka_path,
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=1,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_inputs_reads_knowledge_agent_from_logs(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        adapter, ka = resolve_integrated_inputs(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            iteration=1,
            output_root=self.root,
        )
        self.assertEqual(adapter, self.adapter_path.resolve())
        self.assertEqual(ka, self.ka_path.resolve())
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))

    def test_guided_iteration_falls_back_to_latest_completed_knowledge(self) -> None:
        detector_i2 = self.root / self.analysis_id / "rag" / "detector_adapter" / "seq_00000" / "detector_input_i2.json"
        detector_i2.write_text(json.dumps({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 2,
            "meter_id": "M1",
            "chunk": {"chunk_text": "x"},
        }), encoding="utf-8")
        marker = Path(self.tmp.name) / "detector_i2.json"
        marker.write_text(json.dumps({
            "status": "success", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 2,
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="Hybrid_Detector",
            output_json=marker,
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=2,
            phase="guided_reanalysis",
        )
        adapter, ka = resolve_integrated_inputs(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            iteration=2,
            output_root=self.root,
        )
        self.assertEqual(adapter, detector_i2.resolve())
        self.assertEqual(ka, self.ka_path.resolve())

    def test_main_writes_detector_artifact_without_mutating_shared_memory(self) -> None:
        result = {
            "schema_version": "1.0",
            "status": "success",
            "tool": "Hybrid_Detector",
            "tool_version": "1.0.2",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 1,
            "detections": [],
            "summary": {"candidate_count": 0, "unknown_only": True},
        }
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with patch("meterwatch.detection.hybrid_detector.tool.run_detector", return_value=result):
            rc = main([
                "run", "--analysis-id", self.analysis_id,
                "--analysis-unit-id", "seq_00000",
                "--output-root", str(self.root),
            ])
        self.assertEqual(rc, 0)
        output = self.root / self.analysis_id / "rag" / "detector" / "seq_00000" / "hybrid_detector_i1.json"
        self.assertTrue(output.is_file())
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["status"], "success")
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id)
        )

    def test_cli_guidance_path_is_validated_and_forwarded_without_state_write(self) -> None:
        guidance_path = Path(self.tmp.name) / "guidance.json"
        guidance_path.write_text(json.dumps({
            "conflict": "Detector and Judge disagree.",
            "facts_to_reconsider": ["Recheck the cited transition."],
            "evidence_refs": ["RULE-1"],
            "detector_guidance": "Re-evaluate how the rule applies to the observed order.",
            "reason": "The previous evidence interpretation may be incomplete.",
        }), encoding="utf-8")
        result = {
            "schema_version": "1.0", "status": "success", "tool": "Hybrid_Detector",
            "tool_version": "1.1.0", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1, "detections": [],
            "summary": {"candidate_count": 0, "unknown_only": True, "guidance_applied": True},
        }
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with patch("meterwatch.detection.hybrid_detector.tool.run_detector", return_value=result) as mocked:
            rc = main([
                "run", "--analysis-id", self.analysis_id,
                "--analysis-unit-id", "seq_00000",
                "--output-root", str(self.root),
                "--detector-guidance-path", str(guidance_path),
            ])
        self.assertEqual(rc, 0)
        self.assertEqual(mocked.call_args.kwargs["detector_guidance"].conflict, "Detector and Judge disagree.")
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id)
        )

    def test_failed_detector_output_does_not_mutate_shared_memory(self) -> None:
        failure = DetectorOutputValidationError(
            "synthetic invalid output",
            attempts=[{"attempt": 1, "status": "invalid"}],
            raw_outputs=["not json"],
        )
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with patch("meterwatch.detection.hybrid_detector.tool.run_detector", side_effect=failure):
            rc = main([
                "run", "--analysis-id", self.analysis_id,
                "--analysis-unit-id", "seq_00000",
                "--output-root", str(self.root),
            ])
        self.assertEqual(rc, 2)
        output = self.root / self.analysis_id / "rag" / "detector" / "seq_00000" / "hybrid_detector_i1.json"
        payload = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "failed")
        self.assertEqual(payload["summary"]["failure_reason"], "invalid_llm_output")
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id), error=True
        )

    def test_standard_hybrid_detector_still_reads_logs_only(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with self.assertRaises(KeyError):
            resolve_integrated_inputs(
                analysis_id=self.analysis_id,
                analysis_unit_id="aux_abc_0000",
                iteration=1,
                output_root=self.root,
            )
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))


if __name__ == "__main__":
    unittest.main()
