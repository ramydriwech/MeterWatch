from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import (
    register_log_units,
    register_tool_output,
)
from meterwatch.detection.dl_detection.tool import run_guided_dl_detection
from meterwatch.detection.dl_detection.config import MODEL_CONFIG
from meterwatch.detection.guided_dl_reanalysis import (
    GuidedDLRecommendation,
    build_guided_dl_input,
    select_reanalysis_window,
)
from meterwatch.memory.adapter import SharedMemoryAdapter


def _recommendation(*, focus: list[int], before: int = 0, after: int = 0) -> GuidedDLRecommendation:
    return GuidedDLRecommendation(
        reason="More temporal context is needed.",
        focus_event_indices=focus,
        need_context_before=before > 0,
        need_context_after=after > 0,
        context_before_events=before,
        context_after_events=after,
        context_reason="Boundary events may change the interpretation.",
    )


class GuidedDLWindowTests(unittest.TestCase):
    def test_d2_context_before_keeps_fixed_size(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=5, original_end=24, event_count=40,
            recommendation=_recommendation(focus=[5, 6], before=5),
        )
        self.assertEqual(window, list(range(20)))
        self.assertEqual(len(window), 20)
        self.assertFalse(meta["boundary_clamped"])

    def test_d3_context_after_shifts_same_size_window(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=0, original_end=19, event_count=40,
            recommendation=_recommendation(focus=[18, 19], after=5),
        )
        self.assertEqual(window, list(range(5, 25)))
        self.assertEqual(meta["available_context_after_focus"], 5)

    def test_d4_before_and_after_are_satisfied_when_feasible(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=0, original_end=19, event_count=40,
            recommendation=_recommendation(focus=[18, 19], before=2, after=5),
        )
        self.assertEqual(window, list(range(5, 25)))
        self.assertGreaterEqual(meta["available_context_before_focus"], 2)
        self.assertGreaterEqual(meta["available_context_after_focus"], 5)

    def test_d5_beginning_boundary_is_clamped_without_padding(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=0, original_end=19, event_count=30,
            recommendation=_recommendation(focus=[0, 1], before=5),
        )
        self.assertEqual(window, list(range(20)))
        self.assertTrue(meta["boundary_clamped"])

    def test_d6_end_boundary_is_clamped_without_padding(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=10, original_end=29, event_count=30,
            recommendation=_recommendation(focus=[28, 29], after=5),
        )
        self.assertEqual(window, list(range(10, 30)))
        self.assertTrue(meta["boundary_clamped"])

    def test_empty_focus_uses_requested_source_boundary(self) -> None:
        window, meta = select_reanalysis_window(
            original_start=0, original_end=19, event_count=40,
            recommendation=_recommendation(focus=[], after=5),
        )
        self.assertEqual(window, list(range(5, 25)))
        self.assertEqual(meta["focus_event_indices_used"], [19])


class GuidedDLIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "processed"
        self.analysis_id = "guided_dl_test"
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product="volta",
            meter_id="M1",
            meter_type="MX100",
        )
        units = Path(self.temporary.name) / "analysis_units.jsonl"
        units.write_text(json.dumps({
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
            log_units_jsonl=units,
            event_count=40,
            journal_event=False,
        )

        dl_dir = self.root / self.analysis_id / "dl"
        arrays = dl_dir / "arrays"
        features_dir = dl_dir / "features"
        arrays.mkdir(parents=True)
        features_dir.mkdir(parents=True)
        self.scaled = np.arange(40 * 386, dtype=np.float32).reshape(40, 386)
        np.save(arrays / "X_inference_scaled.npy", self.scaled)
        features = pd.DataFrame({"event_index": list(range(40)), "feature": list(range(40))})
        self.features_ref = features_dir / "features_inference.pkl"
        features.to_pickle(self.features_ref)
        preprocessing = dl_dir / "dl_preprocessing_report.json"
        preprocessing.write_text(json.dumps({
            "status": "success", "tool": "dl_preprocessing",
            "analysis_id": self.analysis_id,
            "artifacts": {
                "scaled": str(arrays / "X_inference_scaled.npy"),
                "features": str(self.features_ref),
            },
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="DL_Preprocessing",
            output_json=preprocessing,
        )

        self.dl_result = Path(self.temporary.name) / "dl_i1.json"
        self.dl_result.write_text(json.dumps({
            "schema_version": "1.0", "status": "success", "tool": "DL_Detection",
            "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
            "sequence_index": 0, "start_event_index": 0, "end_event_index": 19,
            "event_indices": list(range(20)), "iteration": 1,
            "score": {"reconstruction_error": 0.4, "score_kind": "reconstruction_mse", "higher_is_more_anomalous": True},
            "decision": {"is_anomaly": False, "threshold": 0.5, "threshold_mode": "percentile", "threshold_percentile": 95.0, "confidence": 0.2, "confidence_method": "normalized_threshold_margin_v1"},
            "model": {"architecture": "lstm_transformer", "checkpoint_sha256": "a" * 64},
        }), encoding="utf-8")
        register_tool_output(
            state_path=self.state_file,
            tool_name="DL_Detection",
            output_json=self.dl_result,
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=1,
            phase="phase1",
        )
        self.recommendation = Path(self.temporary.name) / "recommendation.json"
        self.recommendation.write_text(json.dumps(
            _recommendation(focus=[18, 19], after=5).model_dump(mode="json")
        ), encoding="utf-8")

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def test_d1_d7_adapter_builds_exact_dl_input_without_state_write(self) -> None:
        before = self.state_file.read_bytes()
        payload, output_ref = build_guided_dl_input(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=2,
            recommendation_path=self.recommendation,
            output_root=self.root,
        )
        self.assertEqual(self.state_file.read_bytes(), before)
        tensor = np.load(payload.model_input.tensor_ref, allow_pickle=False)
        self.assertEqual(tensor.shape, (1, 20, 386))
        self.assertEqual(tensor.dtype, np.float32)
        np.testing.assert_array_equal(tensor[0], self.scaled[5:25])
        self.assertEqual(payload.window.event_indices, list(range(5, 25)))
        self.assertEqual(payload.threshold.value, 0.5)
        self.assertEqual(payload.threshold.mode, "percentile")
        self.assertTrue(output_ref.is_file())

    @patch("meterwatch.detection.dl_detection.tool.load_model", return_value=object())
    @patch("meterwatch.detection.dl_detection.tool.validate_model", return_value={"status": "success", "sha256": "b" * 64})
    @patch("meterwatch.detection.dl_detection.tool.predict_reconstruction_errors")
    def test_d8_guided_detection_preserves_model_threshold_and_routes_iteration(
        self, predict, _validate, _load
    ) -> None:
        predict.return_value = (None, np.asarray([0.7], dtype=np.float32))
        model_config_before = copy.deepcopy(MODEL_CONFIG)
        payload, output_ref = build_guided_dl_input(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=2,
            recommendation_path=self.recommendation,
            output_root=self.root,
        )
        state_before = self.state_file.read_bytes()
        report = run_guided_dl_detection(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            iteration=2,
            guided_input=output_ref,
            output_root=self.root,
            device="cpu",
        )
        self.assertEqual(report["status"], "success")
        self.assertEqual(self.state_file.read_bytes(), state_before)
        self.assertEqual(MODEL_CONFIG, model_config_before)
        self.assertEqual(report["threshold"]["value"], 0.5)
        self.assertEqual(report["threshold"]["mode"], "percentile")
        result = json.loads(Path(report["artifacts"]["primary_results"]).read_text().strip())
        self.assertEqual(result["iteration"], 2)
        self.assertEqual(result["analysis_unit_id"], "seq_00000")
        self.assertEqual(result["event_indices"], list(range(5, 25)))
        self.assertTrue(result["decision"]["is_anomaly"])
        self.assertAlmostEqual(result["decision"]["confidence"], 0.4)
        self.assertEqual(result["decision"]["confidence_method"], "normalized_threshold_margin_v1")

        adapter = SharedMemoryAdapter(self.root)
        state = adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="DL_Detection",
            output_ref=Path(report["artifacts"]["primary_results"]).parent / "dl_detection_report.json",
            status="success",
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=2,
            phase="guided_reanalysis",
        )
        row = next(item for item in state.logs["seq_00000"].iterations if item.iteration == 2)
        self.assertEqual(row.dl.status, "completed")
        self.assertEqual(row.rag.detector.status, "pending")


if __name__ == "__main__":
    unittest.main()
