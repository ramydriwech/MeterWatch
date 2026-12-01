from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state, update_analysis_state
from meterwatch.memory.analysis_state.integration import (
    add_event,
    complete_tool_run,
    migrate_v2_state_file,
    record_error,
    register_log_units,
    register_non_log_units,
    register_tool_output,
    set_unit_final_result,
    start_tool_run,
)
from meterwatch.memory.analysis_state.store import (
    RevisionConflictError,
    journal_path_for_state,
    load_state,
    read_jsonl,
)


class AnalysisStateSharedMemoryV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "processed"
        self.analysis_id = "test_v3"
        self.state, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product="VOLTA",
            meter_id="METER001",
            meter_type="MX100",
            user_goal="unit test",
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_json(self, name: str, payload: dict) -> Path:
        path = Path(self.tmp.name) / name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    def _write_jsonl(self, name: str, rows: list[dict]) -> Path:
        path = Path(self.tmp.name) / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def _register_units(self) -> None:
        logs = self._write_jsonl("analysis_units.jsonl", [{
            "schema_version": "1.0",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "sequence_index": 0,
            "start_event_index": 0,
            "end_event_index": 19,
            "event_indices": list(range(20)),
            "window_size": 20,
            "stride": 5,
        }])
        register_log_units(
            state_path=self.state_file,
            log_units_jsonl=logs,
            event_count=100,
        )
        nonlogs = self._write_jsonl("aux_requests.jsonl", [{
            "schema_version": "1.0",
            "status": "success",
            "tool": "Auxiliary_Detector_Adapter",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "source_kind": "auxiliary_non_log",
            "block_name": "Load_Profile_With_Period_1",
            "chunk": {
                "file_name": "aux_lp1.json",
                "chunk_index": 0,
                "start_row": 0,
                "end_row_exclusive": 20,
                "chunk_text": "Clock=x | LP1 Status=0",
                "context_chunk": {},
                "is_toon": False,
            },
            "knowledge_request": {"question": "What rules apply?", "goal": "Context only"},
            "source_refs": {"input_path": "data/aux_lp1.json"},
        }])
        register_non_log_units(state_path=self.state_file, non_log_units_jsonl=nonlogs)

    def test_init_creates_lightweight_contract_and_journals(self) -> None:
        state = load_state(self.state_file)
        payload = state.model_dump(mode="json")
        self.assertEqual(payload["schema_version"], "3.0")
        for removed in (
            "analysis_units", "detections", "retrieval", "knowledge_agent", "artifacts",
            "tool_runs", "events", "extensions", "final_decision", "orchestrator",
        ):
            self.assertNotIn(removed, payload)
        self.assertIn("logs", payload)
        self.assertIn("non_logs", payload)
        self.assertIn("preprocessing", payload)
        for journal in ("artifacts", "tool_runs", "events", "errors"):
            self.assertTrue(journal_path_for_state(self.state_file, journal).is_file())
        # Init event is external and does not change revision.
        self.assertEqual(state.revision, 0)
        self.assertEqual(len(read_jsonl(journal_path_for_state(self.state_file, "events"))), 1)

    def test_register_log_and_non_log_units(self) -> None:
        self._register_units()
        state = load_state(self.state_file)
        self.assertEqual(set(state.logs), {"seq_00000"})
        self.assertEqual(set(state.non_logs), {"aux_abc_0000"})
        self.assertEqual(state.canonical_data.log_sequence_count, 1)
        self.assertEqual(state.canonical_data.non_log_unit_count, 1)
        self.assertEqual(state.canonical_data.event_count, 100)
        self.assertEqual(state.logs["seq_00000"].sequence.end_event_index, 19)
        self.assertEqual(state.non_logs["aux_abc_0000"].source.block_name, "Load_Profile_With_Period_1")
        self.assertEqual(state.non_logs["aux_abc_0000"].source.start_row, 0)
        self.assertEqual(state.non_logs["aux_abc_0000"].source.end_row_exclusive, 20)

    def test_log_routing_uses_llm_as_judge_only(self) -> None:
        self._register_units()
        qb = self._write_json("qb.json", {
            "status": "success", "tool": "Sequence_Query_Builder", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1,
            "question": "Q" * 4000, "goal": "G" * 4000,
        })
        ka = self._write_json("ka.json", {
            "status": "success", "tool": "Knowledge_Agent", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1, "evidence_sufficient": True,
            "final_grade": {"sufficient": True, "score": 0.8, "result_count": 8},
        })
        det = self._write_json("det.json", {
            "status": "success", "tool": "Hybrid_Detector", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1,
            "summary": {"candidate_count": 1, "unknown_only": True, "knowledge_evidence_count": 5},
        })
        judge = self._write_json("judge.json", {
            "status": "success", "tool": "LLM_as_a_Judge", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1,
            "verdict": "anomaly_detected", "confidence": 0.82,
            "summary": {"input_detection_count": 1, "tp_count": 1, "fp_count": 0},
        })
        for tool, path in (("Sequence_Query_Builder", qb), ("Knowledge_Agent", ka), ("Hybrid_Detector", det), ("LLM_as_a_Judge", judge)):
            register_tool_output(state_path=self.state_file, tool_name=tool, output_json=path)
        state = load_state(self.state_file)
        row = state.logs["seq_00000"].iterations[0]
        self.assertEqual(row.rag.query_builder.status, "completed")
        self.assertNotIn("question", row.rag.query_builder.summary)
        self.assertTrue(row.rag.knowledge_agent.evidence_sufficient)
        self.assertEqual(row.rag.detector.summary["summary"]["candidate_count"], 1)
        self.assertEqual(row.rag.llm_as_judge.verdict, "anomaly_detected")
        self.assertAlmostEqual(row.rag.llm_as_judge.confidence, 0.82)
        rag_payload = row.rag.model_dump(mode="json")
        self.assertNotIn("judge", rag_payload)
        self.assertNotIn("llm_reasoning", rag_payload)
        self.assertIn("llm_as_judge", rag_payload)

    def test_non_log_iteration_has_no_dl_or_fusion(self) -> None:
        self._register_units()
        adapter = self._write_json("aux_input.json", {
            "status": "success", "tool": "Auxiliary_Detector_Adapter", "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000", "iteration": 1,
            "knowledge_request": {"question": "rules?", "goal": "context"},
        })
        ka = self._write_json("aux_ka.json", {
            "status": "success", "tool": "Knowledge_Agent", "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000", "iteration": 1, "evidence_sufficient": True,
        })
        det = self._write_json("aux_det.json", {
            "status": "success", "tool": "Hybrid_Detector", "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000", "iteration": 1, "summary": {"candidate_count": 0},
        })
        judge = self._write_json("aux_judge.json", {
            "status": "success", "tool": "LLM_as_a_Judge", "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000", "iteration": 1, "verdict": "no_anomaly", "confidence": None,
        })
        for tool, path in (("Auxiliary_Detector_Adapter", adapter), ("Knowledge_Agent", ka), ("Hybrid_Detector", det), ("LLM_as_a_Judge", judge)):
            register_tool_output(state_path=self.state_file, tool_name=tool, output_json=path)
        state = load_state(self.state_file)
        row = state.non_logs["aux_abc_0000"].iterations[0]
        payload = row.model_dump(mode="json")
        self.assertNotIn("dl", payload)
        self.assertNotIn("fusion", payload)
        self.assertEqual(row.rag.detector.summary["summary"]["candidate_count"], 0)
        self.assertEqual(row.rag.llm_as_judge.verdict, "no_anomaly")

    def test_dl_and_fusion_are_rejected_for_non_logs(self) -> None:
        self._register_units()
        for tool in ("DL_Detection", "Fusion_Agent"):
            path = self._write_json(f"{tool}.json", {
                "status": "success", "tool": tool, "analysis_id": self.analysis_id,
                "analysis_unit_id": "aux_abc_0000", "iteration": 1,
            })
            with self.assertRaises(ValueError):
                register_tool_output(state_path=self.state_file, tool_name=tool, output_json=path)

    def test_llm_reasoning_is_explicitly_removed(self) -> None:
        self._register_units()
        path = self._write_json("llm_reasoning.json", {
            "status": "success", "tool": "LLM_Reasoning", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1,
        })
        with self.assertRaises(ValueError):
            register_tool_output(state_path=self.state_file, tool_name="LLM_Reasoning", output_json=path)

    def test_retrieval_artifacts_are_external_only(self) -> None:
        self._register_units()
        before = load_state(self.state_file).revision
        path = self._write_json("faiss.json", {
            "status": "success", "tool": "Search_FAISS", "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000", "iteration": 1, "results": [{"rank": 1, "content": "x" * 5000}],
        })
        register_tool_output(state_path=self.state_file, tool_name="Search_FAISS", output_json=path)
        after = load_state(self.state_file)
        self.assertEqual(after.revision, before)
        self.assertNotIn("retrieval", after.model_dump(mode="json"))
        artifacts = read_jsonl(journal_path_for_state(self.state_file, "artifacts"))
        self.assertTrue(any(row["tool_name"] == "Search_FAISS" for row in artifacts))

    def test_tool_runs_and_events_are_external_only(self) -> None:
        self._register_units()
        before = load_state(self.state_file).revision
        state, run_id = start_tool_run(
            state_path=self.state_file,
            tool_name="Knowledge_Agent",
            analysis_unit_id="seq_00000",
            iteration=1,
            inputs={"question": "large input" * 100},
        )
        self.assertEqual(state.revision, before)
        state = complete_tool_run(state_path=self.state_file, run_id=run_id, status="success")
        self.assertEqual(state.revision, before)
        state = add_event(state_path=self.state_file, event_type="custom", source="test", payload={"x": 1})
        self.assertEqual(state.revision, before)
        runs = read_jsonl(journal_path_for_state(self.state_file, "tool_runs"))
        self.assertEqual([row["record_type"] for row in runs[-2:]], ["started", "completed"])
        self.assertNotIn("tool_runs", state.model_dump(mode="json"))
        self.assertNotIn("events", state.model_dump(mode="json"))

    def test_error_keeps_compact_summary_and_full_journal(self) -> None:
        self._register_units()
        state = record_error(
            state_path=self.state_file,
            source="Hybrid_Detector",
            message="failure details",
            recoverable=False,
            analysis_unit_id="seq_00000",
            iteration=1,
            details={"raw_response": "X" * 10000},
        )
        self.assertEqual(state.errors.count, 1)
        self.assertEqual(state.errors.fatal_count, 1)
        self.assertEqual(state.errors.last_error.source, "Hybrid_Detector")
        self.assertNotIn("details", state.errors.last_error.model_dump(mode="json"))
        full = read_jsonl(journal_path_for_state(self.state_file, "errors"))[-1]
        self.assertEqual(len(full["details"]["raw_response"]), 10000)

    def test_strict_root_rejects_removed_global_blocks(self) -> None:
        with self.assertRaises(ValueError):
            update_analysis_state(
                analysis_id=self.analysis_id,
                output_root=self.root,
                patch={"detections": {"dl": {}}},
            )

    def test_revision_conflict(self) -> None:
        with self.assertRaises(RevisionConflictError):
            update_analysis_state(
                analysis_id=self.analysis_id,
                output_root=self.root,
                patch={"status": "running"},
                expected_revision=99,
            )

    def test_set_unit_final_result_supports_non_logs(self) -> None:
        self._register_units()
        state = set_unit_final_result(
            state_path=self.state_file,
            analysis_unit_id="aux_abc_0000",
            status="completed",
            result_ref=str(Path(self.tmp.name) / "final.json"),
            summary={"verdict": "no_anomaly", "large": [1, 2, 3]},
        )
        result = state.non_logs["aux_abc_0000"].final_result
        self.assertIsNotNone(result)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.summary.get("verdict"), "no_anomaly")
        self.assertNotIn("large", result.summary)

    def test_v2_migration_maps_judge_and_externalizes_histories(self) -> None:
        old = {
            "schema_version": "2.0",
            "analysis_id": "migration_case",
            "revision": 7,
            "status": "running",
            "created_at": "2026-08-13T00:00:00+00:00",
            "updated_at": "2026-08-13T01:00:00+00:00",
            "request": {"product": "volta", "meter_id": "M1", "meter_ids": ["M1"], "meter_type": "MX100", "time_range": {"start": None, "end": None, "timezone": None}, "raw_input_files": [], "goal": "x", "user_goal": "x", "options": {}},
            "canonical_data": {"analysis_units_path": "units.jsonl", "event_count": 20, "sequence_count": 1, "window_size": 20, "stride": 5},
            "workflow": {"status": "running", "active_analysis_unit_id": "seq_00000"},
            "analysis_units": {
                "seq_00000": {
                    "sequence": {"analysis_unit_id": "seq_00000", "sequence_index": 0, "start_event_index": 0, "end_event_index": 19},
                    "status": "phase1_running", "current_iteration": 1,
                    "iterations": [{
                        "iteration": 1, "phase": "phase1", "status": "running",
                        "dl": {"status": "pending", "output_ref": None, "artifact_ids": [], "summary": {}, "last_error": None, "updated_at": None},
                        "rag": {
                            "query_builder": {"status": "completed", "output_ref": "qb.json", "artifact_ids": ["a1"], "summary": {"question": "large"}, "last_error": None, "updated_at": None},
                            "knowledge_agent": {"status": "completed", "output_ref": "ka.json", "artifact_ids": ["a2"], "summary": {}, "last_error": None, "updated_at": None, "evidence_sufficient": True},
                            "detector": {"status": "completed", "output_ref": "det.json", "artifact_ids": ["a3"], "summary": {"candidate_count": 1}, "last_error": None, "updated_at": None},
                            "judge": {"status": "completed", "output_ref": "judge.json", "artifact_ids": ["a4"], "summary": {"verdict": "anomaly_detected", "confidence": 0.7}, "last_error": None, "updated_at": None},
                            "llm_reasoning": {"status": "completed", "output_ref": "judge.json", "artifact_ids": ["a4"], "summary": {"verdict": "anomaly_detected"}, "last_error": None, "updated_at": None},
                        },
                        "fusion": {"status": "pending", "output_ref": None, "artifact_ids": [], "summary": {}, "last_error": None, "updated_at": None, "fusion_status": None, "requested_action": None, "actions": []},
                        "created_at": "2026-08-13T00:30:00+00:00", "updated_at": "2026-08-13T01:00:00+00:00",
                    }],
                    "final_result": None,
                }
            },
            "global_evaluation": {}, "final_incidents": [],
            "orchestrator": {"current_phase": "phase1", "requested_action": None, "iteration": 1},
            "preprocessing": {"rag": {"status": "completed", "report_path": "ragprep.json", "artifact_ids": [], "summary": {}, "last_error": None, "updated_at": None}, "dl": {"status": "pending", "report_path": None, "artifact_ids": [], "summary": {}, "last_error": None, "updated_at": None}},
            "detections": {}, "retrieval": {"plans": [{"big": "x" * 1000}]}, "knowledge_agent": {},
            "conflict_resolution": {"status": "not_started", "conflict_detected": None, "iteration": 0, "max_iterations": 3, "targeted_dl_reanalysis": [], "history": [], "unresolved": False},
            "final_decision": {},
            "artifacts": [{"artifact_id": "a4", "tool_name": "LLM_as_a_Judge", "kind": "llm_judge_result", "path": "judge.json", "created_at": "2026-08-13T01:00:00+00:00", "analysis_unit_id": "seq_00000", "iteration": 1, "metadata": {}}],
            "tool_runs": [{"run_id": "r1", "tool_name": "Knowledge_Agent", "status": "success", "started_at": "2026-08-13T00:00:00+00:00", "completed_at": "2026-08-13T00:10:00+00:00", "analysis_unit_id": "seq_00000", "iteration": 1, "inputs": {}, "output_artifact_ids": [], "error": None, "metadata": {}}],
            "errors": [],
            "events": [{"event_id": "e1", "event_type": "analysis_initialized", "source": "old", "created_at": "2026-08-13T00:00:00+00:00", "analysis_unit_id": None, "iteration": None, "payload": {}}],
            "extensions": {},
        }
        root = Path(self.tmp.name) / "migration" / "shared_memory"
        root.mkdir(parents=True)
        state_file = root / "analysis_state.json"
        state_file.write_text(json.dumps(old), encoding="utf-8")
        migrated, backup = migrate_v2_state_file(state_path=state_file)
        self.assertEqual(migrated.schema_version, "3.0")
        self.assertIsNotNone(backup)
        self.assertTrue(backup.is_file())
        row = migrated.logs["seq_00000"].iterations[0]
        self.assertEqual(row.rag.llm_as_judge.output_ref, "judge.json")
        self.assertNotIn("llm_reasoning", row.rag.model_dump(mode="json"))
        root_payload = migrated.model_dump(mode="json")
        self.assertNotIn("retrieval", root_payload)
        self.assertNotIn("artifacts", root_payload)
        self.assertEqual(read_jsonl(journal_path_for_state(state_file, "artifacts"))[0]["artifact_id"], "a4")
        self.assertEqual(read_jsonl(journal_path_for_state(state_file, "tool_runs"))[0]["run_id"], "r1")
        self.assertGreaterEqual(len(read_jsonl(journal_path_for_state(state_file, "events"))), 2)


if __name__ == "__main__":
    unittest.main()
