from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.store import (
    JOURNAL_FILENAMES,
    RevisionConflictError,
    load_state,
    state_path,
)
from meterwatch.memory.adapter import SharedMemoryAdapter, main, register_tool_result


class SharedMemoryAdapterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.output_root = self.workspace / "processed"
        self.analysis_id = "adapter_v3"
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.output_root,
            product="volta",
            meter_id="M1",
            meter_type="MX100",
        )
        self.adapter = SharedMemoryAdapter(self.output_root)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _json(self, name: str, payload: dict) -> Path:
        destination = self.workspace / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return destination

    def _jsonl(self, name: str, rows: list[dict]) -> Path:
        destination = self.workspace / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return destination

    def _journal_snapshot(self) -> dict[str, tuple[bytes, int]]:
        shared_memory = self.state_file.parent
        return {
            filename: (
                (shared_memory / filename).read_bytes(),
                (shared_memory / filename).stat().st_mtime_ns,
            )
            for filename in JOURNAL_FILENAMES.values()
        }

    def _seed_log(self, count: int = 1) -> None:
        event_count = 20 + (count - 1) * 5
        manifest = self._json("shared/canonical_manifest.json", {"analysis_id": self.analysis_id})
        events = self._jsonl(
            "shared/canonical_events.jsonl",
            [{"event_index": index} for index in range(event_count)],
        )
        units = self._jsonl("shared/analysis_units.jsonl", [{
            "schema_version": "1.0",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": f"seq_{index:05d}",
            "sequence_index": index,
            "start_event_index": index * 5,
            "end_event_index": index * 5 + 19,
            "event_indices": list(range(index * 5, index * 5 + 20)),
            "window_size": 20,
            "stride": 5,
        } for index in range(count)])
        report = self._json("sequence_builder_report.json", {
            "tool": "sequence_builder",
            "status": "success",
            "analysis_id": self.analysis_id,
            "inputs": {"manifest_path": str(manifest), "events_path": str(events)},
            "event_count": event_count,
            "sequence_count": count,
            "window_size": 20,
            "stride": 5,
            "outputs": {"analysis_units": str(units)},
        })
        self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Sequence_Builder",
            output_ref=report,
            status="success",
        )

    def _seed_non_log(self) -> Path:
        requests = self._jsonl("auxiliary_detector/requests.jsonl", [{
            "schema_version": "1.0",
            "status": "success",
            "tool": "Auxiliary_Detector_Adapter",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_abc_0000",
            "iteration": 1,
            "source_kind": "auxiliary_non_log",
            "block_name": "Load_Profile_With_Period_1",
            "chunk": {
                "file_name": "Load_Profile.json",
                "chunk_index": 0,
                "start_row": 0,
                "end_row_exclusive": 20,
                "chunk_text": "Clock=x | LP1 Status=0",
                "context_chunk": {},
                "is_toon": False,
            },
            "question": "What rules apply?",
            "goal": "Retrieve context",
            "source_refs": {"input_path": "Load_Profile.json"},
        }])
        chunk = requests.parent / "chunks" / "aux_abc_0000.json"
        chunk.parent.mkdir(parents=True, exist_ok=True)
        chunk.write_text(requests.read_text(encoding="utf-8").splitlines()[0], encoding="utf-8")
        self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Auxiliary_Detector_Adapter",
            output_ref=requests,
            status="success",
        )
        return requests

    def _unit_output(self, name: str, tool: str, unit_id: str, **extra) -> Path:
        payload = {
            "status": "success",
            "tool": tool,
            "analysis_id": self.analysis_id,
            "analysis_unit_id": unit_id,
            "iteration": 1,
            **extra,
        }
        return self._json(name, payload)

    def test_sequence_query_builder_routes_to_log_query_builder(self) -> None:
        self._seed_log()
        output = self._unit_output("query.json", "Sequence_Query_Builder", "seq_00000")
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Sequence_Query_Builder",
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=1,
            output_ref=output,
            status="success",
            summary={"request_count": 1, "large": ["not", "stored"]},
        )
        stage = state.logs["seq_00000"].iterations[0].rag.query_builder
        self.assertEqual(stage.status, "completed")
        self.assertEqual(stage.output_ref, str(output.resolve()))
        self.assertEqual(stage.summary["summary"]["request_count"], 1)
        self.assertNotIn("large", stage.summary["summary"])

    def test_knowledge_agent_routes_to_log(self) -> None:
        self._seed_log()
        output = self._unit_output(
            "knowledge_log.json", "Knowledge_Agent", "seq_00000", evidence_sufficient=True
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Knowledge_Agent",
            output_ref=output,
            status="success",
        )
        stage = state.logs["seq_00000"].iterations[0].rag.knowledge_agent
        self.assertTrue(stage.evidence_sufficient)
        self.assertEqual(stage.output_ref, str(output.resolve()))

    def test_knowledge_agent_routes_to_non_log(self) -> None:
        self._seed_non_log()
        output = self._unit_output(
            "knowledge_aux.json", "Knowledge_Agent", "aux_abc_0000", evidence_sufficient=False
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Knowledge_Agent",
            output_ref=output,
            status="success",
        )
        stage = state.non_logs["aux_abc_0000"].iterations[0].rag.knowledge_agent
        self.assertFalse(stage.evidence_sufficient)

    def test_hybrid_detector_routes_to_log(self) -> None:
        self._seed_log()
        output = self._unit_output(
            "detector_log.json", "Hybrid_Detector", "seq_00000",
            summary={"candidate_count": 2},
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Hybrid_Detector",
            output_ref=output,
            status="success",
        )
        self.assertEqual(
            state.logs["seq_00000"].iterations[0].rag.detector.summary["summary"]["candidate_count"],
            2,
        )

    def test_hybrid_detector_aux_routes_to_non_log(self) -> None:
        self._seed_non_log()
        output = self._unit_output(
            "detector_aux.json", "Hybrid_Detector", "aux_abc_0000",
            summary={"candidate_count": 0},
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="hybrid_detector_aux",
            output_ref=output,
            status="success",
        )
        self.assertEqual(
            state.non_logs["aux_abc_0000"].iterations[0].rag.detector.output_ref,
            str(output.resolve()),
        )

    def test_llm_as_a_judge_routes_to_log(self) -> None:
        self._seed_log()
        output = self._unit_output(
            "judge_log.json", "LLM_as_a_Judge", "seq_00000",
            verdict="anomaly_detected", confidence=0.82,
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="LLM_as_a_Judge",
            output_ref=output,
            status="success",
        )
        stage = state.logs["seq_00000"].iterations[0].rag.llm_as_judge
        self.assertEqual(stage.verdict, "anomaly_detected")
        self.assertAlmostEqual(stage.confidence, 0.82)

    def test_llm_as_a_judge_aux_routes_to_non_log(self) -> None:
        self._seed_non_log()
        output = self._unit_output(
            "judge_aux.json", "LLM_as_a_Judge", "aux_abc_0000",
            verdict="no_anomaly", confidence=None,
        )
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="llm_as_a_judge_aux",
            output_ref=output,
            status="success",
        )
        self.assertEqual(
            state.non_logs["aux_abc_0000"].iterations[0].rag.llm_as_judge.verdict,
            "no_anomaly",
        )
        self.assertEqual(
            state.non_logs["aux_abc_0000"].final_result.summary["label"],
            "non_anomaly",
        )

    def test_auxiliary_adapter_creates_non_logs_and_initial_query_stage(self) -> None:
        source = self._seed_non_log()
        state = load_state(self.state_file)
        unit = state.non_logs["aux_abc_0000"]
        self.assertEqual(state.canonical_data.non_logs_units_path, str(source.resolve()))
        self.assertEqual(state.canonical_data.non_log_unit_count, 1)
        self.assertEqual(unit.source.block_name, "Load_Profile_With_Period_1")
        self.assertEqual(unit.current_iteration, 1)
        self.assertEqual(unit.iterations[0].rag.query_builder.status, "completed")
        self.assertTrue(unit.iterations[0].rag.query_builder.output_ref.endswith("aux_abc_0000.json"))

    def test_auxiliary_batch_creates_multiple_non_logs_atomically(self) -> None:
        rows = []
        for index in range(2):
            rows.append({
                "status": "success",
                "tool": "Auxiliary_Detector_Adapter",
                "analysis_id": self.analysis_id,
                "analysis_unit_id": f"aux_batch_{index:04d}",
                "iteration": 1,
                "block_name": "Load_Profile",
                "chunk": {
                    "file_name": "Load_Profile.json",
                    "chunk_index": index,
                    "start_row": index * 20,
                    "end_row_exclusive": (index + 1) * 20,
                },
            })
        source = self._jsonl("aux_batch/requests.jsonl", rows)
        revision = load_state(self.state_file).revision
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Auxiliary_Detector_Adapter",
            output_ref=source,
            status="success",
        )
        self.assertEqual(set(state.non_logs), {"aux_batch_0000", "aux_batch_0001"})
        self.assertEqual(state.canonical_data.non_log_unit_count, 2)
        self.assertEqual(state.revision, revision + 1)

    def test_rag_preprocessing_routes_to_logs_and_non_logs(self) -> None:
        report = self._json("rag_preprocessing_report.json", {
            "status": "success",
            "tool": "rag_preprocessing",
            "analysis_id": self.analysis_id,
            "sequence_views": {"path": "sequence_views.jsonl", "count": 1},
            "auxiliary_context": {"status": "success", "count": 1},
        })
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="RAG_Preprocessing",
            output_ref=report,
            status="success",
        )
        self.assertEqual(state.preprocessing.logs.status, "completed")
        self.assertEqual(state.preprocessing.non_logs.status, "completed")
        self.assertEqual(state.preprocessing.logs.output_ref, str(report.resolve()))
        self.assertEqual(state.preprocessing.non_logs.output_ref, str(report.resolve()))

    def test_dl_preprocessing_routes_to_preprocessing_dl_without_journaling(self) -> None:
        before_journals = self._journal_snapshot()
        report = self._json("dl/dl_preprocessing_report.json", {
            "status": "success",
            "tool": "dl_preprocessing",
            "analysis_id": self.analysis_id,
            "rows": {"canonical_events": 20},
            "artifacts": {"sequences": "X_inference_seq.npy"},
        })
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="dl_preprocessing",
            output_ref=report,
            status="success",
        )
        self.assertEqual(state.preprocessing.dl.status, "completed")
        self.assertEqual(state.preprocessing.dl.output_ref, str(report.resolve()))
        self.assertEqual(state.preprocessing.logs.status, "pending")
        self.assertEqual(state.preprocessing.non_logs.status, "pending")
        self.assertEqual(before_journals, self._journal_snapshot())

    def test_dl_detection_batch_routes_each_log_result_atomically(self) -> None:
        self._seed_log(count=2)
        results = self._jsonl("dl/detection/dl_detection_results.jsonl", [{
            "schema_version": "1.0",
            "status": "success",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": f"seq_{index:05d}",
            "sequence_index": index,
            "iteration": 1,
            "score": {
                "reconstruction_error": 0.1 + index,
                "score_kind": "reconstruction_mse",
            },
            "decision": {
                "is_anomaly": bool(index),
                "confidence": 0.25 + index * 0.5,
                "confidence_method": "normalized_threshold_margin_v1",
                "threshold": 0.5,
                "threshold_mode": "fixed",
            },
        } for index in range(2)])
        report = self._json("dl/detection/dl_detection_report.json", {
            "status": "success",
            "tool": "dl_detection",
            "analysis_id": self.analysis_id,
            "detection_run_id": "dl_batch_001",
            "iteration": 1,
            "artifacts": {"primary_results": str(results)},
        })
        before_revision = load_state(self.state_file).revision
        before_journals = self._journal_snapshot()
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="dl_detection",
            output_ref=report,
            status="success",
        )
        self.assertEqual(state.revision, before_revision + 1)
        for index in range(2):
            iteration = state.logs[f"seq_{index:05d}"].iterations[0]
            self.assertEqual(iteration.dl.status, "completed")
            self.assertEqual(iteration.dl.output_ref, str(results.resolve()))
            self.assertEqual(
                iteration.dl.summary["summary"]["is_anomaly"],
                bool(index),
            )
            self.assertAlmostEqual(
                iteration.dl.summary["summary"]["confidence"],
                0.25 + index * 0.5,
            )
            self.assertEqual(
                iteration.dl.summary["summary"]["confidence_method"],
                "normalized_threshold_margin_v1",
            )
        self.assertEqual(before_journals, self._journal_snapshot())

    def test_dl_detection_rejects_auxiliary_unit(self) -> None:
        self._seed_non_log()
        output = self._unit_output("dl_aux.json", "dl_detection", "aux_abc_0000")
        state_before = self.state_file.read_bytes()
        with self.assertRaisesRegex(ValueError, "requires unit_type"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="dl_detection",
                output_ref=output,
                status="success",
            )
        self.assertEqual(state_before, self.state_file.read_bytes())

    def test_dl_detection_rejects_non_log_unit_type(self) -> None:
        self._seed_log()
        output = self._unit_output("dl_wrong_type.json", "dl_detection", "seq_00000")
        state_before = self.state_file.read_bytes()
        with self.assertRaisesRegex(ValueError, "conflicts with Shared Memory"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="dl_detection",
                output_ref=output,
                status="success",
                unit_type="non_log",
            )
        self.assertEqual(state_before, self.state_file.read_bytes())

    def test_dl_detection_creates_conformant_missing_log_iteration(self) -> None:
        self._seed_log()
        output = self._unit_output("dl_i2.json", "dl_detection", "seq_00000")
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="dl_detection",
            output_ref=output,
            status="success",
            iteration=2,
            phase="guided_reanalysis",
        )
        iteration = state.logs["seq_00000"].iterations[0]
        payload = iteration.model_dump(mode="json")
        self.assertEqual(iteration.iteration, 2)
        self.assertEqual(iteration.dl.status, "completed")
        self.assertIn("rag", payload)
        self.assertIn("fusion", payload)

    def test_standard_detector_is_rejected_for_non_log(self) -> None:
        self._seed_non_log()
        output = self._unit_output("wrong_standard.json", "Hybrid_Detector", "aux_abc_0000")
        revision = load_state(self.state_file).revision
        with self.assertRaisesRegex(ValueError, "requires unit_type"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="Hybrid_Detector",
                output_ref=output,
                status="success",
            )
        self.assertEqual(load_state(self.state_file).revision, revision)

    def test_aux_detector_is_rejected_for_log(self) -> None:
        self._seed_log()
        output = self._unit_output("wrong_aux.json", "Hybrid_Detector", "seq_00000")
        with self.assertRaisesRegex(ValueError, "requires unit_type"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="hybrid_detector_aux",
                output_ref=output,
                status="success",
            )

    def test_log_iteration_two_has_dl_rag_and_fusion(self) -> None:
        self._seed_log()
        output = self._unit_output("query_i2.json", "Sequence_Query_Builder", "seq_00000")
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Sequence_Query_Builder",
            output_ref=output,
            status="success",
            iteration=2,
            phase="guided_reanalysis",
        )
        iteration = state.logs["seq_00000"].iterations[0]
        payload = iteration.model_dump(mode="json")
        self.assertEqual(iteration.iteration, 2)
        self.assertIn("dl", payload)
        self.assertIn("rag", payload)
        self.assertIn("fusion", payload)

    def test_non_log_iteration_two_has_no_dl_or_fusion(self) -> None:
        self._seed_non_log()
        output = self._unit_output("knowledge_i2.json", "Knowledge_Agent", "aux_abc_0000")
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Knowledge_Agent",
            output_ref=output,
            status="success",
            iteration=2,
            phase="guided_reanalysis",
        )
        iteration = next(
            row for row in state.non_logs["aux_abc_0000"].iterations if row.iteration == 2
        )
        payload = iteration.model_dump(mode="json")
        self.assertIn("rag", payload)
        self.assertNotIn("dl", payload)
        self.assertNotIn("fusion", payload)

    def test_each_state_registration_increments_revision_once(self) -> None:
        self._seed_log()
        before = load_state(self.state_file).revision
        output = self._unit_output("revision.json", "Knowledge_Agent", "seq_00000")
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Knowledge_Agent",
            output_ref=output,
            status="success",
        )
        self.assertEqual(state.revision, before + 1)

    def test_expected_revision_conflict_is_rejected_without_partial_write(self) -> None:
        self._seed_log()
        output = self._unit_output("revision_conflict.json", "Knowledge_Agent", "seq_00000")
        state_before = self.state_file.read_bytes()
        with self.assertRaisesRegex(RevisionConflictError, "Expected revision"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="Knowledge_Agent",
                output_ref=output,
                status="success",
                expected_revision=999,
            )
        self.assertEqual(state_before, self.state_file.read_bytes())

    def test_adapter_does_not_modify_any_external_journal(self) -> None:
        self._seed_log()
        before = self._journal_snapshot()
        output = self._unit_output("journal_guard.json", "Hybrid_Detector", "seq_00000")
        self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Hybrid_Detector",
            output_ref=output,
            status="success",
        )
        self.assertEqual(before, self._journal_snapshot())

    def test_canonical_event_builder_registers_canonical_references(self) -> None:
        manifest = self._json("canonical/manifest.json", {"analysis_id": self.analysis_id})
        events = self._jsonl("canonical/events.jsonl", [{"event_index": 0}, {"event_index": 1}])
        occurrences = self._jsonl("canonical/occurrences.jsonl", [{"event_index": 0}])
        report = self._json("canonical/report.json", {
            "status": "success",
            "tool": "canonical_event_builder",
            "analysis_id": self.analysis_id,
            "canonical_event_count": 2,
            "outputs": {
                "manifest": str(manifest),
                "events": str(events),
                "occurrences": str(occurrences),
            },
        })
        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Canonical_Event_Builder",
            output_ref=report,
            status="success",
        )
        self.assertEqual(state.canonical_data.manifest_path, str(manifest.resolve()))
        self.assertEqual(state.canonical_data.events_path, str(events.resolve()))
        self.assertEqual(state.canonical_data.occurrences_path, str(occurrences.resolve()))
        self.assertEqual(state.canonical_data.event_count, 2)
        self.assertEqual(state.preprocessing.logs.output_ref, str(report.resolve()))

    def test_sequence_builder_creates_logs_and_canonical_counts_without_journaling(self) -> None:
        before = self._journal_snapshot()
        revision = load_state(self.state_file).revision
        self._seed_log()
        state = load_state(self.state_file)
        self.assertIn("seq_00000", state.logs)
        self.assertEqual(state.canonical_data.log_sequence_count, 1)
        self.assertEqual(state.canonical_data.window_size, 20)
        self.assertEqual(state.canonical_data.stride, 5)
        self.assertEqual(state.revision, revision + 1)
        self.assertEqual(before, self._journal_snapshot())

    def test_retrieval_and_sequence_detector_adapter_are_state_noops(self) -> None:
        self._seed_log()
        output = self._unit_output("retrieval.json", "Search_FAISS", "seq_00000")
        state_before = self.state_file.read_bytes()
        revision = load_state(self.state_file).revision
        for tool_name in ("Search_FAISS", "Search_Jira", "Expand_Evidence_Context", "Rerank_Evidence", "Sequence_Detector_Adapter"):
            state = self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name=tool_name,
                output_ref=output,
                status="success",
                analysis_unit_id="seq_00000",
            )
            self.assertEqual(state.revision, revision)
        self.assertEqual(state_before, self.state_file.read_bytes())

    def test_module_function_and_cli_expose_same_registration(self) -> None:
        self._seed_log()
        output = self._unit_output("cli_query.json", "Sequence_Query_Builder", "seq_00000")
        state = register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Sequence_Query_Builder",
            output_ref=output,
            status="success",
            output_root=self.output_root,
        )
        self.assertEqual(state.logs["seq_00000"].iterations[0].rag.query_builder.status, "completed")

        output_two = self._unit_output("cli_knowledge.json", "Knowledge_Agent", "seq_00000")
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            return_code = main([
                "register-tool-result",
                "--analysis-id", self.analysis_id,
                "--output-root", str(self.output_root),
                "--tool-name", "Knowledge_Agent",
                "--analysis-unit-id", "seq_00000",
                "--unit-type", "log",
                "--iteration", "1",
                "--output-ref", str(output_two),
                "--status", "success",
            ])
        self.assertEqual(return_code, 0)
        response = json.loads(captured.getvalue())
        self.assertEqual(response["tool"], "Shared_Memory_Adapter")
        self.assertEqual(
            load_state(state_path(self.output_root, self.analysis_id))
            .logs["seq_00000"].iterations[0].rag.knowledge_agent.output_ref,
            str(output_two.resolve()),
        )


if __name__ == "__main__":
    unittest.main()
