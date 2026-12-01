import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.detection.sequence_adapter import build_one_from_shared_memory
from meterwatch.memory.analysis_state.models import (
    AnalysisState,
    AnalysisRequest,
    LogIteration,
    LogSequenceRef,
    LogUnitState,
    NonLogSourceRef,
    NonLogUnitState,
)
from meterwatch.memory.analysis_state.store import create_state, state_path


class SequenceDetectorAdapterSharedMemoryV3Tests(unittest.TestCase):
    def _make_sequence_view(self, path: Path, analysis_id: str = "a") -> None:
        row = {
            "schema_version": "1.0",
            "analysis_id": analysis_id,
            "analysis_unit_id": "seq_00000",
            "sequence_index": 0,
            "meter_id": "M1",
            "core": {
                "start_event_index": 0,
                "end_event_index": 1,
                "events": [
                    {"event_index": 0, "event_timestamp": "2026-01-01T00:00:00", "log_type": "Standard Event Log", "event_id": 1, "event_name": "Power down"},
                    {"event_index": 1, "event_timestamp": "2026-01-01T00:01:00", "log_type": "Standard Event Log", "event_id": 2, "event_name": "Power up"},
                ],
            },
            "context": {"before_events": [], "after_events": []},
            "representations": {},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    def _make_query(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "context_facts": {
                "device_context": {"App Fw Version": "04.23"},
                "auxiliary_context_refs": [],
            }
        }), encoding="utf-8")

    def _create_log_state(self, root: Path, *, preprocessing_ref: str | None = None) -> None:
        q = root / "a" / "rag" / "reanalysis" / "query_seq_00000_independent.json"
        self._make_query(q)
        state = AnalysisState(
            analysis_id="a",
            request=AnalysisRequest(product="volta", meter_id="M1", meter_type="MX100"),
            logs={
                "seq_00000": LogUnitState(
                    sequence=LogSequenceRef(
                        analysis_unit_id="seq_00000",
                        sequence_index=0,
                        start_event_index=0,
                        end_event_index=1,
                    ),
                    status="phase1_running",
                    current_iteration=1,
                    iterations=[LogIteration(iteration=1)],
                )
            },
        )
        state.logs["seq_00000"].iterations[0].rag.query_builder.status = "completed"
        state.logs["seq_00000"].iterations[0].rag.query_builder.output_ref = str(q)
        if preprocessing_ref:
            state.preprocessing.logs.status = "completed"
            state.preprocessing.logs.output_ref = preprocessing_ref
        create_state(state, state_path(root, "a"), overwrite=True)

    def test_reads_log_unit_from_v3_logs_root(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            views = root / "a" / "rag" / "sequence_views.jsonl"
            self._make_sequence_view(views)
            self._create_log_state(root)
            out = build_one_from_shared_memory(
                analysis_id="a",
                analysis_unit_id="seq_00000",
                analysis_iteration=1,
                output_root=root,
                sequence_views_path=views,
            )
            self.assertEqual(out["tool_version"], "1.1.0")
            self.assertEqual(out["analysis_unit_id"], "seq_00000")
            self.assertEqual(out["chunk"]["start_row"], 0)
            self.assertEqual(out["chunk"]["context_chunk"]["device_context"]["App Fw Version"], "04.23")

    def test_resolves_sequence_views_from_preprocessing_logs_output_ref(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            views = root / "custom" / "sequence_views.jsonl"
            self._make_sequence_view(views)
            self._create_log_state(root, preprocessing_ref=str(views))
            out = build_one_from_shared_memory(
                analysis_id="a",
                analysis_unit_id="seq_00000",
                analysis_iteration=1,
                output_root=root,
                sequence_views_path=None,
            )
            self.assertEqual(Path(out["source_refs"]["sequence_view_path"]), views.resolve())

    def test_guided_iteration_uses_latest_completed_query_without_precreating_iteration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            views = root / "a" / "rag" / "sequence_views.jsonl"
            self._make_sequence_view(views)
            self._create_log_state(root)
            out = build_one_from_shared_memory(
                analysis_id="a",
                analysis_unit_id="seq_00000",
                analysis_iteration=2,
                output_root=root,
                sequence_views_path=views,
            )
            self.assertEqual(out["iteration"], 2)
            self.assertEqual(
                out["chunk"]["context_chunk"]["device_context"]["App Fw Version"],
                "04.23",
            )
            self.assertTrue(out["source_refs"]["query_builder_output_ref"].endswith("query_seq_00000_independent.json"))

    def test_rejects_non_log_unit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            state = AnalysisState(
                analysis_id="a",
                request=AnalysisRequest(product="volta", meter_id="M1", meter_type="MX100"),
                non_logs={
                    "aux_x_0000": NonLogUnitState(
                        source=NonLogSourceRef(analysis_unit_id="aux_x_0000", block_name="Load_Profile"),
                    )
                },
            )
            create_state(state, state_path(root, "a"), overwrite=True)
            with self.assertRaisesRegex(ValueError, "non-log unit"):
                build_one_from_shared_memory(
                    analysis_id="a",
                    analysis_unit_id="aux_x_0000",
                    analysis_iteration=1,
                    output_root=root,
                    sequence_views_path=None,
                )


if __name__ == "__main__":
    unittest.main()
