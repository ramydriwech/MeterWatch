from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from typing import Any, Mapping
from unittest.mock import patch

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.orchestration.tool import Orchestrator
from meterwatch.orchestration.filename_normalization import normalize_json_input
from meterwatch.orchestration.models import OrchestratorOptions, ToolArtifact
from meterwatch.orchestration.runtime import DefaultToolRuntime, ToolStateMutationError


class FakeRuntime:
    def __init__(
        self,
        *,
        analysis_id: str,
        output_root: str | Path,
        options: OrchestratorOptions,
        log_ids: list[str] | None = None,
        non_log_ids: list[str] | None = None,
        non_log_sources: Mapping[str, Mapping[str, Any]] | None = None,
        kb_ready: bool = True,
        kb_ready_after_build: bool = True,
        phase2_actions: list[str] | None = None,
        failures: set[Any] | None = None,
        effective_inputs: Mapping[str, Any] | None = None,
    ) -> None:
        self.analysis_id = analysis_id
        self.output_root = Path(output_root)
        self.options = options
        self.analysis_dir = self.output_root / analysis_id
        self.log_ids = list(log_ids if log_ids is not None else ["seq_00000"])
        self.non_log_ids = list(non_log_ids or [])
        self.non_log_sources = {
            str(unit_id): dict(source)
            for unit_id, source in (non_log_sources or {}).items()
        }
        self.kb_ready = kb_ready
        self.kb_ready_after_build = kb_ready_after_build
        self.phase2_actions = list(phase2_actions or [])
        self.failures = set(failures or set())
        self.effective_inputs = dict(
            effective_inputs
            or {
                "dl": {"iteration": 1},
                "query_builder": {"iteration": 1},
                "knowledge_agent": {"iteration": 1},
                "detector": {"iteration": 1},
                "llm_as_judge": {"iteration": 1},
            }
        )
        self.calls: list[dict[str, Any]] = []
        self.register_calls: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []
        self.initialized: dict[str, Any] | None = None
        self.finalized_status: str | None = None
        self.kb_built = False
        self.display_state: dict[str, Any] | None = None
        self.fusion_calls: dict[str, int] = {}
        self.state: dict[str, Any] = {
            "schema_version": "3.0",
            "analysis_id": analysis_id,
            "request": {},
            "logs": {},
            "non_logs": {},
            "global_evaluation": {"status": "pending"},
            "final_incidents": [],
            "errors": {"count": 0, "fatal_count": 0, "last_error": None},
        }

    def initialize(self, **kwargs: Any) -> None:
        self.initialized = dict(kwargs)
        normalized = kwargs["normalized"]
        self.state["request"] = {
            "meter_id": normalized.meter_id,
            "options": {
                "technical_input_id": normalized.technical_input_id,
                "identifier_kind": normalized.identifier_kind,
            },
        }
        self.calls.append({"operation": "initialize"})

    def _write_json(self, name: str, payload: Mapping[str, Any]) -> Path:
        path = self.analysis_dir / "fake_artifacts" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(payload), ensure_ascii=False), encoding="utf-8")
        return path

    def _artifact(self, operation: str, payload: Mapping[str, Any]) -> ToolArtifact:
        output = self._write_json(f"{operation}_{len(self.calls):04d}.json", payload)
        return ToolArtifact(operation=operation, payload=dict(payload), output_ref=output)

    def _should_fail(self, operation: str, kwargs: Mapping[str, Any]) -> bool:
        unit_id = kwargs.get("unit_id")
        return operation in self.failures or (operation, unit_id) in self.failures

    def execute(self, operation: str, **kwargs: Any) -> ToolArtifact:
        self.calls.append({"operation": operation, **kwargs})
        if self._should_fail(operation, kwargs):
            raise RuntimeError(f"forced {operation} failure")
        if operation == "kb_check":
            ready = self.kb_ready or (self.kb_built and self.kb_ready_after_build)
            return ToolArtifact(operation, {"ready": ready, "required_actions": []})
        if operation == "kb_build":
            self.kb_built = True
            return ToolArtifact(operation, {"status": "success", "global_status": "success"})
        if operation == "canonical":
            return self._artifact(
                operation,
                {"status": "success", "canonical_event_count": 20, "outputs": {}},
            )
        if operation == "sequence_builder":
            return self._artifact(
                operation,
                {"status": "success", "sequence_count": len(self.log_ids), "outputs": {}},
            )
        if operation == "rag_preprocessing":
            if self.non_log_ids:
                blocks = self.analysis_dir / "fake_aux" / "blocks"
                blocks.mkdir(parents=True, exist_ok=True)
                (blocks / "Load_Profile.json").write_text(
                    json.dumps({"rows": [1]}), encoding="utf-8"
                )
                auxiliary = {"status": "success", "blocks_dir": str(blocks)}
            else:
                auxiliary = {"status": "skipped", "reason": "fixture has no AUX"}
            return self._artifact(
                operation,
                {"status": "success", "auxiliary_context": auxiliary},
            )
        if operation == "auxiliary_adapter":
            requests = self.analysis_dir / "fake_aux" / "requests.jsonl"
            requests.parent.mkdir(parents=True, exist_ok=True)
            rows = []
            for index, unit_id in enumerate(self.non_log_ids):
                source = self.non_log_sources.get(unit_id, {})
                rows.append(
                    {
                        "status": "success",
                        "analysis_id": self.analysis_id,
                        "analysis_unit_id": unit_id,
                        "iteration": 1,
                        "block_name": source.get("block_name", "Load_Profile"),
                        "chunk": {
                            "file_name": source.get("source_file", f"Load_Profile_{index}.json"),
                            "chunk_index": source.get("chunk_index", index),
                        },
                    }
                )
            requests.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )
            return ToolArtifact(operation, {"status": "success"}, requests)
        if operation in {"dl_preprocessing", "dl_detection"}:
            return self._artifact(operation, {"status": "success"})
        if operation == "query_builder":
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": 1,
                    "question": "Q",
                    "goal": "G",
                },
            )
        if operation == "knowledge_agent":
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": kwargs["iteration"],
                    "evidence_sufficient": True,
                },
            )
        if operation == "sequence_detector_adapter":
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": kwargs["iteration"],
                    "chunk": {"chunk_text": "fixture"},
                },
            )
        if operation in {"hybrid_detector", "hybrid_detector_aux"}:
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": kwargs["iteration"],
                    "summary": {"guidance_applied": kwargs.get("guidance_ref") is not None},
                },
            )
        if operation in {"judge", "judge_aux"}:
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": kwargs["iteration"],
                    "verdict": "no_anomaly",
                    "confidence": None if operation == "judge_aux" else 0.9,
                },
            )
        if operation == "fusion":
            unit_id = kwargs["unit_id"]
            call_index = self.fusion_calls.get(unit_id, 0)
            self.fusion_calls[unit_id] = call_index + 1
            if call_index < len(self.phase2_actions):
                action = self.phase2_actions[call_index]
                phase2 = {
                    "required": True,
                    "required_action": action,
                    "recommendation": {
                        "question": "guided question",
                        "goal": "guided goal",
                    },
                    "trigger_reasons": ["low_fusion_confidence"],
                }
                final = None
            else:
                phase2 = {
                    "required": False,
                    "required_action": None,
                    "recommendation": None,
                    "trigger_reasons": [],
                }
                final = {
                    "label": "non_anomaly",
                    "confidence": 0.91,
                    "final_result_source": "fusion",
                    "reason_summary": "Fixture final decision",
                    "evidence_refs": [],
                }
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": unit_id,
                    "iteration": kwargs["iteration"],
                    "phase2_iteration": kwargs["iteration"] - 1,
                    "phase2": phase2,
                    "requested_action": phase2["required_action"],
                    "final_result": final,
                    "effective_inputs": self.effective_inputs,
                },
            )
        if operation in {"guided_dl_input", "guided_dl_detection"}:
            return self._artifact(
                operation,
                {
                    "status": "success",
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": kwargs["unit_id"],
                    "iteration": kwargs["iteration"],
                },
            )
        if operation == "display_results":
            self.display_state = json.loads(json.dumps(self.state))
            report = self.analysis_dir / "reports" / "detection_report.md"
            report.parent.mkdir(parents=True, exist_ok=True)
            report.write_text("# Detection Report\n", encoding="utf-8")
            report_json = report.with_suffix(".json")
            report_json.write_text("{}", encoding="utf-8")
            anomalies = sum(
                1
                for branch in ("logs", "non_logs")
                for unit in self.state[branch].values()
                if ((unit.get("final_result") or {}).get("summary") or {}).get("label")
                == "anomaly"
            )
            return ToolArtifact(
                operation,
                {
                    "status": "success",
                    "report_path": str(report),
                    "json_report_path": str(report_json),
                    "summary": {
                        "total_units": len(self.state["logs"]) + len(self.state["non_logs"]),
                        "anomalies": anomalies,
                    },
                    "anomaly_count": anomalies,
                },
                report,
            )
        raise AssertionError(f"Unexpected operation: {operation}")

    def _ensure_iteration(self, unit_type: str, unit_id: str, iteration: int) -> dict[str, Any]:
        branch = "logs" if unit_type == "log" else "non_logs"
        unit = self.state[branch][unit_id]
        for row in unit["iterations"]:
            if row["iteration"] == iteration:
                return row
        row = {
            "iteration": iteration,
            "phase": "phase1" if iteration == 1 else "guided_reanalysis",
            "rag": {
                "query_builder": {},
                "knowledge_agent": {},
                "detector": {},
                "llm_as_judge": {},
            },
        }
        if unit_type == "log":
            row.update({"dl": {}, "fusion": {}})
        unit["iterations"].append(row)
        unit["current_iteration"] = iteration
        return row

    def register(self, artifact: ToolArtifact, **kwargs: Any) -> None:
        record = {"operation": artifact.operation, "artifact": artifact, **kwargs}
        self.register_calls.append(record)
        tool = kwargs["tool_name"]
        if tool == "Sequence_Builder":
            for index, unit_id in enumerate(self.log_ids):
                self.state["logs"][unit_id] = {
                    "sequence": {"analysis_unit_id": unit_id, "sequence_index": index},
                    "status": "pending",
                    "current_iteration": 0,
                    "iterations": [],
                    "final_result": None,
                }
            return
        if tool == "Auxiliary_Detector_Adapter":
            chunks = self.analysis_dir / "fake_aux" / "chunks"
            chunks.mkdir(parents=True, exist_ok=True)
            for index, unit_id in enumerate(self.non_log_ids):
                source = self.non_log_sources.get(unit_id, {})
                chunk = chunks / f"{unit_id}.json"
                chunk.write_text(json.dumps({"analysis_unit_id": unit_id}), encoding="utf-8")
                self.state["non_logs"][unit_id] = {
                    "source": {
                        "analysis_unit_id": unit_id,
                        "block_name": source.get("block_name", "Load_Profile"),
                        "source_file": source.get("source_file", f"Load_Profile_{index}.json"),
                        "chunk_index": source.get("chunk_index", index),
                    },
                    "status": "phase1_running",
                    "current_iteration": 1,
                    "iterations": [
                        {
                            "iteration": 1,
                            "phase": "phase1",
                            "rag": {
                                "query_builder": {
                                    "status": "completed",
                                    "output_ref": str(chunk),
                                },
                                "knowledge_agent": {},
                                "detector": {},
                                "llm_as_judge": {},
                            },
                        }
                    ],
                    "final_result": None,
                }
            return
        unit_id = kwargs.get("unit_id")
        unit_type = kwargs.get("unit_type")
        if not unit_id or not unit_type:
            return
        iteration = int(kwargs.get("iteration") or 1)
        row = self._ensure_iteration(unit_type, unit_id, iteration)
        unit = self.state["logs" if unit_type == "log" else "non_logs"][unit_id]
        unit["status"] = "phase1_running"
        route = {
            "DL_Detection": "dl",
            "Sequence_Query_Builder": "query_builder",
            "Knowledge_Agent": "knowledge_agent",
            "Hybrid_Detector": "detector",
            "hybrid_detector_aux": "detector",
            "LLM_as_a_Judge": "llm_as_judge",
            "llm_as_a_judge_aux": "llm_as_judge",
            "Fusion_Agent": "fusion",
        }.get(tool)
        if route in {"dl", "fusion"}:
            row[route] = {"status": "completed", "output_ref": str(artifact.output_ref)}
        elif route:
            row["rag"][route] = {"status": "completed", "output_ref": str(artifact.output_ref)}
        if tool == "Fusion_Agent" and isinstance(artifact.payload.get("final_result"), Mapping):
            unit["final_result"] = {
                "status": "completed",
                "result_ref": str(artifact.output_ref),
                "summary": dict(artifact.payload["final_result"]),
            }
            unit["status"] = "completed"
        if tool == "llm_as_a_judge_aux":
            label = {
                "anomaly_detected": "anomaly",
                "no_anomaly": "non_anomaly",
                "needs_review": "needs_review",
            }[artifact.payload["verdict"]]
            unit["final_result"] = {
                "status": "completed",
                "result_ref": str(artifact.output_ref),
                "summary": {"label": label, "confidence": artifact.payload.get("confidence")},
            }
            unit["status"] = "completed"

    def load_state(self) -> dict[str, Any]:
        return self.state

    def mark_unit_failed(self, *, unit_type: str, unit_id: str, iteration: int | None = None) -> None:
        branch = "logs" if unit_type == "log" else "non_logs"
        self.state[branch][unit_id]["status"] = "failed"

    def record_error(self, **kwargs: Any) -> None:
        self.errors.append(dict(kwargs))
        self.state["errors"]["count"] += 1
        if kwargs.get("fatal"):
            self.state["errors"]["fatal_count"] += 1
        self.state["errors"]["last_error"] = {
            "source": kwargs.get("source"),
            "message": kwargs.get("message"),
        }

    def finalize(self, status: str) -> None:
        self.finalized_status = status
        self.calls.append({"operation": "finalize", "status": status})


class RuntimeHarness:
    def __init__(self, **config: Any) -> None:
        self.config = config
        self.instance: FakeRuntime | None = None

    def __call__(self, **kwargs: Any) -> FakeRuntime:
        self.instance = FakeRuntime(**kwargs, **self.config)
        return self.instance


class OrchestratorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _raw(
        self,
        name: str,
        *,
        meter_type: bool = True,
        product: bool = True,
    ) -> Path:
        payload: dict[str, Any] = {"Event_log": [{"Event": "Power up"}]}
        if meter_type:
            payload["MeterType"] = "MX100"
        if product:
            payload["Product"] = "VOLTA"
        path = self.root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _run(
        self,
        *,
        raw: Path | None = None,
        harness: RuntimeHarness | None = None,
        options: OrchestratorOptions | None = None,
        analysis_id: str = "orchestrator_test",
        **inputs: Any,
    ) -> tuple[dict[str, Any], FakeRuntime]:
        selected = harness or RuntimeHarness()
        orchestrator = Orchestrator(
            output_root=self.root / "processed",
            options=options,
            runtime_factory=selected,
            technical_id_factory=lambda: "A8F31C2D",
        )
        result = orchestrator.run(
            raw_json_path=raw,
            analysis_id=analysis_id,
            **inputs,
        )
        assert selected.instance is not None
        return result, selected.instance

    def test_01_canonical_user_json_is_not_renamed(self) -> None:
        raw = self._raw("MTR1030712345671_MX100_VOLTA.json")
        with patch(
            "meterwatch.orchestration.filename_normalization.rename_file_with_meter_type"
        ) as renamer:
            result, runtime = self._run(raw=raw)
        renamer.assert_not_called()
        self.assertEqual(result["normalized_input_path"], str(raw.resolve()))
        self.assertFalse(runtime.initialized["normalized"].renamed)

    def test_02_meter_id_filename_uses_supplied_renamer(self) -> None:
        raw = self._raw("MTR1030712345671_MX100_VOLTA 1.json")
        from meterwatch.ingestion.rag_preprocessing.renaming_json_files import rename_file_with_meter_type
        with patch(
            "meterwatch.orchestration.filename_normalization.rename_file_with_meter_type",
            wraps=rename_file_with_meter_type,
        ) as renamer:
            result, _ = self._run(raw=raw)
        renamer.assert_called_once()
        self.assertTrue(result["normalized_input_path"].endswith("MTR1030712345671_MX100_VOLTA.json"))

    def test_03_generic_filename_gets_tmp_identifier(self) -> None:
        result, runtime = self._run(raw=self._raw("data.json"))
        self.assertTrue(Path(result["normalized_input_path"]).name.startswith("TMP_A8F31C2D_"))
        self.assertEqual(runtime.initialized["normalized"].technical_input_id, "TMP_A8F31C2D")

    def test_04_tmp_identifier_never_becomes_sag(self) -> None:
        result, runtime = self._run(raw=self._raw("input.json"))
        self.assertIsNone(result["meter_id"])
        self.assertEqual(result["identifier_kind"], "technical")
        self.assertIsNone(runtime.state["request"]["meter_id"])

    def test_06_missing_meter_type_is_clean_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "MeterType not found"):
            self._run(raw=self._raw("MTR1030712345671_dump.json", meter_type=False))

    def test_07_missing_product_is_clean_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "Product not found"):
            self._run(raw=self._raw("MTR1030712345671_dump.json", product=False))

    def test_08_ready_kb_is_not_rebuilt(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        self.assertNotIn("kb_build", [call["operation"] for call in runtime.calls])

    def test_09_unready_kb_is_built_then_rechecked(self) -> None:
        harness = RuntimeHarness(kb_ready=False, kb_ready_after_build=True)
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        self.assertEqual(result["status"], "completed")
        self.assertEqual([c["operation"] for c in runtime.calls].count("kb_check"), 2)
        self.assertIn("kb_build", [c["operation"] for c in runtime.calls])

    def test_10_phase1_log_runs_dl_rag_and_fusion(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        operations = [call["operation"] for call in runtime.calls]
        for expected in ("dl_detection", "query_builder", "knowledge_agent", "hybrid_detector", "judge", "fusion"):
            self.assertIn(expected, operations)

    def test_11_phase1_final_does_not_force_phase2(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        operations = [call["operation"] for call in runtime.calls]
        self.assertNotIn("guided_dl_input", operations)
        self.assertEqual(operations.count("fusion"), 1)

    def test_12_guided_knowledge_retrieval_subworkflow(self) -> None:
        harness = RuntimeHarness(phase2_actions=["guided_knowledge_retrieval"])
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        guided_knowledge = [
            call for call in runtime.calls
            if call["operation"] == "knowledge_agent" and call.get("iteration") == 2
        ]
        self.assertEqual(len(guided_knowledge), 1)
        self.assertIn("recommendation", guided_knowledge[0])

    def test_13_guided_hybrid_detection_passes_guidance(self) -> None:
        harness = RuntimeHarness(phase2_actions=["guided_hybrid_detection"])
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        guided = [
            call for call in runtime.calls
            if call["operation"] == "hybrid_detector" and call.get("iteration") == 2
        ]
        self.assertEqual(len(guided), 1)
        self.assertIsNotNone(guided[0].get("guidance_ref"))

    def test_14_guided_dl_reanalysis_subworkflow(self) -> None:
        harness = RuntimeHarness(phase2_actions=["guided_dl_reanalysis"])
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        operations = [call["operation"] for call in runtime.calls]
        self.assertIn("guided_dl_input", operations)
        self.assertIn("guided_dl_detection", operations)

    def test_15_no_fourth_phase2_action_is_executed(self) -> None:
        harness = RuntimeHarness(
            phase2_actions=[
                "guided_knowledge_retrieval",
                "guided_hybrid_detection",
                "guided_dl_reanalysis",
                "guided_hybrid_detection",
            ]
        )
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        phase2_operations = [
            call for call in runtime.calls
            if call["operation"] in {"guided_dl_input", "hybrid_detector", "knowledge_agent"}
            and int(call.get("iteration") or 1) > 1
        ]
        self.assertEqual(result["status"], "partial")
        self.assertEqual(max(call["iteration"] for call in phase2_operations), 4)
        self.assertEqual(runtime.fusion_calls["seq_00000"], 4)

    def test_16_fusion_effective_view_is_used_and_validated(self) -> None:
        effective = {"dl": {"iteration": 1}, "detector": {"iteration": 2}}
        harness = RuntimeHarness(
            phase2_actions=["guided_hybrid_detection"], effective_inputs=effective
        )
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        self.assertEqual(result["status"], "completed")
        fusion_artifacts = [
            call["artifact"] for call in runtime.register_calls
            if call["tool_name"] == "Fusion_Agent"
        ]
        self.assertTrue(all(item.payload["effective_inputs"] == effective for item in fusion_artifacts))

    def test_17_non_log_runs_no_dl_or_fusion(self) -> None:
        harness = RuntimeHarness(log_ids=[], non_log_ids=["aux_abc_0000"])
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        operations = [call["operation"] for call in runtime.calls]
        self.assertEqual(result["status"], "completed")
        self.assertNotIn("dl_detection", operations)
        self.assertNotIn("fusion", operations)
        self.assertTrue(
            any(
                call["operation"] == "judge" and call.get("unit_type") == "non_log"
                for call in runtime.calls
            )
        )

    def test_non_log_block_limit_keeps_all_chunks_from_selected_blocks(self) -> None:
        sources = {
            "aux_a_0000": {"source_file": "A.json", "chunk_index": 0},
            "aux_a_0001": {"source_file": "A.json", "chunk_index": 1},
            "aux_b_0000": {"source_file": "B.json", "chunk_index": 0},
            "aux_b_0001": {"source_file": "B.json", "chunk_index": 1},
            "aux_c_0000": {"source_file": "C.json", "chunk_index": 0},
        }
        harness = RuntimeHarness(
            log_ids=[],
            non_log_ids=list(sources),
            non_log_sources=sources,
        )
        result, runtime = self._run(
            raw=self._raw("MTR1030712345671_MX100_VOLTA.json"),
            harness=harness,
            options=OrchestratorOptions(max_log_units=0, max_non_log_blocks=2),
        )
        processed = [
            call["unit_id"]
            for call in runtime.calls
            if call["operation"] == "knowledge_agent" and call.get("unit_type") == "non_log"
        ]
        self.assertEqual(processed, ["aux_a_0000", "aux_a_0001", "aux_b_0000", "aux_b_0001"])
        self.assertEqual(result["scope"]["selected_non_logs"], 4)
        self.assertEqual(result["scope"]["selected_non_log_blocks"], 2)
        self.assertEqual(result["status"], "partial")

    def test_non_log_chunks_select_units_by_block_name_and_chunk_index(self) -> None:
        sources = {
            "aux_x1_0000": {"block_name": "aux_9f__Load_Profile_With_Period_3", "chunk_index": 0},
            "aux_x1_0005": {"block_name": "aux_9f__Load_Profile_With_Period_3", "chunk_index": 5},
            "aux_x2_0005": {"block_name": "aux_77__Load_Profile_With_Period_1", "chunk_index": 5},
        }
        harness = RuntimeHarness(log_ids=[], non_log_ids=list(sources), non_log_sources=sources)
        result, runtime = self._run(
            raw=self._raw("MTR1030712345671_MX100_VOLTA.json"),
            harness=harness,
            options=OrchestratorOptions(max_log_units=0, non_log_chunks=("Load Profile With Period 3:5",)),
        )
        processed = [
            call["unit_id"]
            for call in runtime.calls
            if call["operation"] == "knowledge_agent" and call.get("unit_type") == "non_log"
        ]
        self.assertEqual(processed, ["aux_x1_0005"])
        self.assertEqual(result["scope"]["selected_non_logs"], 1)

    def test_unknown_non_log_chunk_is_rejected(self) -> None:
        from meterwatch.orchestration.tool import _units_for_chunks

        state = {"non_logs": {"aux_a_0000": {"source": {"block_name": "aux_1__Load_Profile_With_Period_1",
                                                         "chunk_index": 0}}}}
        self.assertEqual(_units_for_chunks(state, ["load profile with period 1:0"]), ["aux_a_0000"])
        with self.assertRaises(ValueError):
            _units_for_chunks(state, ["Load Profile With Period 1:9"])
        with self.assertRaises(ValueError):
            _units_for_chunks(state, ["no index"])

    def test_runtime_overwrite_resets_stale_fusion_memory_for_first_iteration(self) -> None:
        analysis_id = "analysis_with_stale_fusion"
        output_root = self.root / "processed"
        stale_dir = (
            output_root
            / analysis_id
            / "fusion_local_memory"
            / analysis_id
            / "seq_00000"
        )
        stale_dir.mkdir(parents=True)
        (stale_dir / "analysis_state_seq.json").write_text(
            json.dumps({"status": "completed", "final_result": {"label": "needs_review"}}),
            encoding="utf-8",
        )
        output_path = self.root / "fusion_output.json"

        def runner(command: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
            self.assertFalse((stale_dir / "analysis_state_seq.json").exists())
            output_path.write_text(
                json.dumps(
                    {
                        "status": "success",
                        "phase2_iteration": 0,
                        "effective_inputs": {},
                    }
                ),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                args=command,
                returncode=0,
                stdout=json.dumps({"output_ref": str(output_path)}),
            )

        runtime = DefaultToolRuntime(
            analysis_id=analysis_id,
            output_root=output_root,
            options=OrchestratorOptions(
                overwrite_artifacts=True,
                verify_state_immutability=False,
            ),
            process_runner=runner,
        )
        artifact = runtime.execute("fusion", unit_id="seq_00000", iteration=1)

        self.assertEqual(artifact.payload["status"], "success")
        self.assertFalse((stale_dir / "analysis_state_seq.json").exists())

    def test_dl_preprocess_all_logs_then_detection_scope_is_limited(self) -> None:
        harness = RuntimeHarness(log_ids=["seq_00000", "seq_00001", "seq_00002"])
        result, runtime = self._run(
            raw=self._raw("MTR1030712345671_MX100_VOLTA.json"),
            harness=harness,
            options=OrchestratorOptions(max_log_units=1, dl_preprocess_all_logs=True),
        )
        dl_preprocessing = [call for call in runtime.calls if call["operation"] == "dl_preprocessing"]
        dl_detection = [call for call in runtime.calls if call["operation"] == "dl_detection"]
        self.assertEqual(dl_preprocessing[0].get("unit_ids"), None)
        self.assertEqual(dl_detection[0].get("unit_ids"), ["seq_00000"])
        self.assertEqual(result["scope"]["dl_preprocessed_logs"], 3)
        self.assertEqual(result["scope"]["selected_logs"], 1)
        self.assertEqual(result["status"], "partial")

    def test_dl_top_selection_scores_all_logs_and_keeps_most_anomalous(self) -> None:
        harness = RuntimeHarness(log_ids=["seq_00000", "seq_00001", "seq_00002", "seq_00003"])
        results = self.root / "processed" / "orchestrator_test" / "dl" / "detection" / "dl_detection_results.jsonl"
        results.parent.mkdir(parents=True)
        scores = {"seq_00000": 0.4, "seq_00001": 91.0, "seq_00002": 0.2, "seq_00003": 12.5}
        results.write_text(
            "\n".join(
                json.dumps({"analysis_unit_id": unit, "score": {"reconstruction_error": value}})
                for unit, value in scores.items()
            ),
            encoding="utf-8",
        )
        result, runtime = self._run(
            raw=self._raw("MTR1030712345671_MX100_VOLTA.json"),
            harness=harness,
            options=OrchestratorOptions(max_log_units=2, log_unit_selection="dl_top", dl_preprocess_all_logs=True),
        )
        dl_detection = [call for call in runtime.calls if call["operation"] == "dl_detection"]
        self.assertEqual(dl_detection[0].get("unit_ids"), list(scores))
        fused = [call["unit_id"] for call in runtime.calls if call["operation"] == "fusion"]
        self.assertEqual(sorted(set(fused)), ["seq_00001", "seq_00003"])
        self.assertEqual(result["scope"]["selected_logs"], 2)

    def test_dl_top_ignores_stale_scores_when_dl_fails(self) -> None:
        harness = RuntimeHarness(
            log_ids=["seq_00000", "seq_00001", "seq_00002"], failures={"dl_detection"}
        )
        stale = self.root / "processed" / "orchestrator_test" / "dl" / "detection" / "dl_detection_results.jsonl"
        stale.parent.mkdir(parents=True)
        stale.write_text(
            json.dumps({"analysis_unit_id": "seq_00002", "score": {"reconstruction_error": 99.0}}),
            encoding="utf-8",
        )
        result, runtime = self._run(
            raw=self._raw("MTR1030712345671_MX100_VOLTA.json"),
            harness=harness,
            options=OrchestratorOptions(max_log_units=1, log_unit_selection="dl_top"),
        )
        trace = json.loads(Path(result["orchestrator_report_path"]).read_text(encoding="utf-8"))
        triage = [step for step in trace["steps"] if step.get("step") == "dl_triage"]
        self.assertEqual(triage[0]["selected_log_units"], ["seq_00000"])
        self.assertNotIn("fusion", [call["operation"] for call in runtime.calls])
        self.assertEqual(result["scope"]["selected_logs"], 1)

    def test_invalid_log_unit_selection_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "log_unit_selection"):
            OrchestratorOptions(log_unit_selection="random")

    def test_18_nonfatal_unit_failure_continues_other_units(self) -> None:
        harness = RuntimeHarness(
            log_ids=["seq_00000", "seq_00001"],
            failures={("query_builder", "seq_00000")},
        )
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(runtime.state["logs"]["seq_00000"]["status"], "failed")
        self.assertIsNotNone(runtime.state["logs"]["seq_00001"]["final_result"])

    def test_19_fatal_error_stops_workflow_cleanly(self) -> None:
        harness = RuntimeHarness(kb_ready=False, kb_ready_after_build=False)
        result, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        self.assertEqual(result["status"], "failed")
        self.assertNotIn("canonical", [call["operation"] for call in runtime.calls])
        self.assertEqual(runtime.finalized_status, "failed")

    def test_20_runtime_enforces_business_tool_state_nonmutation(self) -> None:
        output_root = self.root / "runtime_processed"
        analysis_id = "hash_test"
        create_analysis_state(analysis_id=analysis_id, output_root=output_root)
        runtime = DefaultToolRuntime(
            analysis_id=analysis_id,
            output_root=output_root,
            options=OrchestratorOptions(),
            process_runner=lambda *args, **kwargs: subprocess.CompletedProcess(args[0], 0, stdout="ok"),
        )
        before = runtime.state_digest()
        runtime._run_module("fixture_tool", "tools.fixture", [])
        self.assertEqual(before, runtime.state_digest())

    def test_dl_threshold_comes_from_option_then_manifest_then_percentile(self) -> None:
        model_dir = self.root / "dl_model"
        model_dir.mkdir()
        model_path = model_dir / "best_lstm_transformer.pt"

        def threshold_args(**options: Any) -> list[str]:
            return DefaultToolRuntime(
                analysis_id="threshold_test", output_root=self.root / "threshold_processed",
                options=OrchestratorOptions(dl_model_path=model_path, **options),
            )._dl_threshold_args()

        self.assertEqual(threshold_args(), [])  # no manifest: per-meter percentile
        (model_dir / "manifest.json").write_text(json.dumps({"decision_threshold": {"value": 4.5}}), encoding="utf-8")
        self.assertEqual(threshold_args(), ["--threshold-value", "4.5"])
        self.assertEqual(threshold_args(dl_threshold=7.0), ["--threshold-value", "7.0"])

    def test_runtime_reports_state_mutation_even_when_tool_fails(self) -> None:
        output_root = self.root / "runtime_failed_processed"
        analysis_id = "failed_hash_test"
        create_analysis_state(analysis_id=analysis_id, output_root=output_root)

        def mutate_then_fail(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
            state_path = output_root / analysis_id / "shared_memory" / "analysis_state.json"
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            payload["revision"] = int(payload["revision"]) + 1
            state_path.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(args[0], 1, stdout="failed")

        runtime = DefaultToolRuntime(
            analysis_id=analysis_id,
            output_root=output_root,
            options=OrchestratorOptions(),
            process_runner=mutate_then_fail,
        )
        with self.assertRaises(ToolStateMutationError):
            runtime._run_module("fixture_tool", "tools.fixture", [])

    def test_21_display_results_is_called_last(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        self.assertEqual(runtime.calls[-1]["operation"], "display_results")

    def test_22_display_reads_log_and_non_log_final_results(self) -> None:
        harness = RuntimeHarness(log_ids=["seq_00000"], non_log_ids=["aux_abc_0000"])
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"), harness=harness)
        self.assertIsNotNone(runtime.display_state["logs"]["seq_00000"]["final_result"])
        self.assertIsNotNone(runtime.display_state["non_logs"]["aux_abc_0000"]["final_result"])

    def test_23_evaluator_is_never_called(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        self.assertFalse(any("evaluator" in call["operation"].lower() for call in runtime.calls))

    def test_24_global_evaluation_and_incidents_remain_untouched(self) -> None:
        _, runtime = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        self.assertEqual(runtime.state["global_evaluation"], {"status": "pending"})
        self.assertEqual(runtime.state["final_incidents"], [])

    def test_25_final_report_is_returned(self) -> None:
        result, _ = self._run(raw=self._raw("MTR1030712345671_MX100_VOLTA.json"))
        self.assertTrue(Path(result["report_path"]).is_file())
        self.assertTrue(Path(result["report_json_path"]).is_file())
        self.assertTrue(Path(result["orchestrator_report_path"]).is_file())

    def test_missing_input_json_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Provide raw_json_path"):
            self._run(raw=None)

    def test_invalid_json_is_rejected_before_runtime_initialization(self) -> None:
        raw = self.root / "broken.json"
        raw.write_text("{broken", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Invalid JSON/NDJSON"):
            normalize_json_input(
                raw_json_path=raw,
                staging_dir=self.root / "staging",
                technical_id_factory=lambda: "A8F31C2D",
            )


if __name__ == "__main__":
    unittest.main()
