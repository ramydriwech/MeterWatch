from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state, update_analysis_state
from meterwatch.memory.analysis_state.integration import (
    register_log_units,
    register_non_log_units,
)
from meterwatch.memory.analysis_state.store import state_path
from meterwatch.reporting.report import generate_report


class DisplayResultsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "processed"
        self.analysis_id = "display_results_test"
        create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product="volta",
            meter_id="METER001",
            meter_type="MX100",
            user_goal="display results tests",
        )
        self.state_file = state_path(self.root, self.analysis_id)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _write_jsonl(self, name: str, rows: list[dict]) -> Path:
        path = Path(self.tmp.name) / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def _register_logs(self, specs: list[tuple[str, int]]) -> None:
        rows = []
        for unit_id, index in specs:
            rows.append({
                "analysis_id": self.analysis_id,
                "analysis_unit_id": unit_id,
                "sequence_index": index,
                "start_event_index": index * 5,
                "end_event_index": index * 5 + 4,
                "event_indices": list(range(index * 5, index * 5 + 5)),
                "window_size": 5,
                "stride": 1,
            })
        register_log_units(
            state_path=self.state_file,
            log_units_jsonl=self._write_jsonl("log_units.jsonl", rows),
            event_count=100,
        )

    def _register_non_logs(self, specs: list[tuple[str, str, int]]) -> None:
        rows = []
        for unit_id, block_name, chunk_index in specs:
            rows.append({
                "analysis_id": self.analysis_id,
                "analysis_unit_id": unit_id,
                "block_name": block_name,
                "chunk": {
                    "file_name": f"{block_name}.json",
                    "chunk_index": chunk_index,
                    "start_row": chunk_index * 10,
                    "end_row_exclusive": chunk_index * 10 + 10,
                },
            })
        register_non_log_units(
            state_path=self.state_file,
            non_log_units_jsonl=self._write_jsonl("non_log_units.jsonl", rows),
        )

    def _final(
        self,
        label: str,
        *,
        confidence: float | None = None,
        reason: str = "Synthetic final result.",
        evidence_refs: list | None = None,
        extra: dict | None = None,
    ) -> dict:
        summary = {
            "label": label,
            "reason_summary": reason,
            **dict(extra or {}),
        }
        if confidence is not None:
            summary["confidence"] = confidence
        if evidence_refs is not None:
            summary["evidence_refs"] = evidence_refs
        return {
            "status": "completed",
            "result_ref": str(Path(self.tmp.name) / f"{label}_result.json"),
            "summary": summary,
            "decided_at": "2026-08-17T00:00:00+00:00",
        }

    def _patch_units(
        self,
        *,
        logs: dict[str, dict] | None = None,
        non_logs: dict[str, dict] | None = None,
    ) -> None:
        patch: dict[str, dict] = {}
        if logs is not None:
            patch["logs"] = logs
        if non_logs is not None:
            patch["non_logs"] = non_logs
        update_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            patch=patch,
        )

    def _run(self) -> dict:
        return generate_report(
            analysis_id=self.analysis_id,
            output_root=self.root,
        )

    def test_all_units_and_detected_anomalies_tables_use_final_results(self) -> None:
        self._register_logs([("seq_00000", 0), ("seq_00001", 1)])
        self._register_non_logs([("aux_00003", "LP_Status", 3)])
        self._patch_units(
            logs={
                "seq_00000": {
                    "status": "completed",
                    "current_iteration": 2,
                    "final_result": self._final("anomaly", confidence=0.91),
                },
                "seq_00001": {
                    "status": "completed",
                    "current_iteration": 1,
                    "final_result": self._final("non_anomaly", confidence=0.88),
                },
            },
            non_logs={
                "aux_00003": {
                    "status": "completed",
                    "current_iteration": 1,
                    "final_result": self._final("anomaly", confidence=0.84),
                },
            },
        )

        result = self._run()

        self.assertEqual(result["summary"]["total_units"], 3)
        self.assertEqual(len(result["all_units"]), 3)
        self.assertEqual(result["summary"]["anomalies"], 2)
        self.assertEqual(len(result["anomalies"]), 2)

    def test_needs_review_is_visible_but_not_an_anomaly(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "current_iteration": 4,
                "final_result": self._final("needs_review", confidence=0.0),
            }
        })

        result = self._run()

        self.assertEqual(result["all_units"][0]["final_label"], "needs_review")
        self.assertEqual(result["summary"]["needs_review"], 1)
        self.assertEqual(result["anomalies"], [])

    def test_absent_final_result_does_not_invent_a_verdict(self) -> None:
        self._register_logs([("seq_00005", 5)])
        self._patch_units(logs={
            "seq_00005": {
                "status": "phase1_running",
                "current_iteration": 0,
            }
        })

        result = self._run()

        unit = result["all_units"][0]
        self.assertFalse(unit["has_final_result"])
        self.assertIsNone(unit["final_label"])
        self.assertIsNone(unit["confidence"])
        self.assertEqual(result["summary"]["without_final_result"], 1)

    def test_absent_confidence_is_cleanly_rendered(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "current_iteration": 1,
                "final_result": self._final("anomaly"),
            }
        })

        result = self._run()
        markdown = Path(result["report_path"]).read_text(encoding="utf-8")

        self.assertIsNone(result["all_units"][0]["confidence"])
        self.assertIn("| LOG | seq_00000 | logs | completed | anomaly | - | 1 |", markdown)

    def test_logs_and_non_logs_are_normalized(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._register_non_logs([("aux_00002", "LP_Status", 2)])
        self._patch_units(
            logs={
                "seq_00000": {
                    "status": "completed",
                    "final_result": self._final("non_anomaly"),
                }
            },
            non_logs={
                "aux_00002": {
                    "status": "completed",
                    "final_result": self._final("anomaly"),
                }
            },
        )

        result = self._run()

        self.assertEqual([unit["unit_type"] for unit in result["all_units"]], ["LOG", "NON_LOG"])
        self.assertEqual(result["all_units"][0]["source"], "logs")
        self.assertEqual(result["all_units"][1]["source"], "LP_Status")

    def test_no_anomaly_report_is_valid(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "final_result": self._final("non_anomaly", confidence=0.77),
            }
        })

        result = self._run()
        markdown = Path(result["report_path"]).read_text(encoding="utf-8")

        self.assertEqual(result["summary"]["anomalies"], 0)
        self.assertEqual(result["anomalies"], [])
        self.assertIn("## Detected Anomalies", markdown)
        self.assertIn("No detected anomalies.", markdown)

    def test_no_units_report_has_zero_counters(self) -> None:
        result = self._run()

        self.assertEqual(result["summary"]["total_units"], 0)
        self.assertEqual(result["summary"]["total_logs"], 0)
        self.assertEqual(result["summary"]["total_non_logs"], 0)
        self.assertEqual(result["summary"]["anomalies"], 0)
        self.assertEqual(result["all_units"], [])

    def test_failed_units_remain_visible_in_global_table(self) -> None:
        self._register_logs([("seq_00007", 7)])
        self._patch_units(logs={
            "seq_00007": {
                "status": "failed",
                "current_iteration": 1,
            }
        })

        result = self._run()

        self.assertEqual(result["all_units"][0]["processing_status"], "failed")
        self.assertEqual(result["summary"]["failed"], 1)
        self.assertEqual(result["anomalies"], [])

    def test_evidence_refs_are_compacted_for_anomaly_table(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "current_iteration": 1,
                "final_result": self._final(
                    "anomaly",
                    confidence=0.91,
                    evidence_refs=[
                        "KB_17",
                        "C:\\tmp\\JIRA_204.json",
                        {"ref_id": "DOC_1"},
                    ],
                ),
            }
        })

        result = self._run()
        markdown = Path(result["report_path"]).read_text(encoding="utf-8")

        self.assertEqual(
            result["anomalies"][0]["evidence"],
            "KB_17, JIRA_204.json, DOC_1",
        )
        self.assertIn("KB_17, JIRA_204.json, DOC_1", markdown)

    def test_anomaly_candidates_are_rendered(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "current_iteration": 1,
                "final_result": self._final(
                    "anomaly",
                    confidence=0.91,
                    extra={
                        "anomaly_candidates": [
                            {
                                "candidate_id": "candidate-1",
                                "title": "Invalid transition",
                                "issue_type": "transition",
                                "evidence_refs": ["candidate-1"],
                            },
                            {
                                "candidate_id": "candidate-2",
                                "title": "Unexpected temporal gap",
                                "issue_type": "temporal_anomaly",
                            },
                        ]
                    },
                ),
            }
        })

        result = self._run()
        markdown = Path(result["report_path"]).read_text(encoding="utf-8")

        self.assertEqual(result["summary"]["anomaly_candidates"], 2)
        self.assertEqual(result["anomalies"][0]["anomaly_candidate_count"], 2)
        self.assertEqual(
            result["anomalies"][0]["anomaly_candidate_summary"],
            "Invalid transition; Unexpected temporal gap",
        )
        self.assertIn("Invalid transition; Unexpected temporal gap", markdown)

    def test_analysis_state_hash_is_identical_before_and_after(self) -> None:
        self._register_logs([("seq_00000", 0)])
        self._patch_units(logs={
            "seq_00000": {
                "status": "completed",
                "final_result": self._final("anomaly", confidence=0.9),
            }
        })
        before = hashlib.sha256(self.state_file.read_bytes()).hexdigest()

        self._run()

        after = hashlib.sha256(self.state_file.read_bytes()).hexdigest()
        self.assertEqual(before, after)

    def test_markdown_report_is_generated(self) -> None:
        result = self._run()
        report_path = Path(result["report_path"])

        self.assertTrue(report_path.is_file())
        markdown = report_path.read_text(encoding="utf-8")
        self.assertIn("# Detection Report", markdown)
        self.assertIn("## Global Detection Results", markdown)

    def test_json_report_is_structured_and_generated(self) -> None:
        result = self._run()
        json_path = Path(result["json_report_path"])

        self.assertTrue(json_path.is_file())
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        self.assertIn("summary", payload)
        self.assertIn("all_units", payload)
        self.assertIn("anomalies", payload)

    def test_unit_order_is_deterministic(self) -> None:
        self._register_logs([("seq_00010", 10), ("seq_00002", 2)])
        self._register_non_logs([
            ("aux_00011", "LP_Status", 11),
            ("aux_00003", "LP_Status", 3),
        ])

        result = self._run()

        self.assertEqual(
            [unit["unit_id"] for unit in result["all_units"]],
            ["seq_00002", "seq_00010", "aux_00003", "aux_00011"],
        )


if __name__ == "__main__":
    unittest.main()
