from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.detection.dl_detection.tool import main as dl_detection_main
from meterwatch.detection.dl_preprocessing.tool import main as dl_preprocessing_main


class DLExternalJournalTests(unittest.TestCase):
    @staticmethod
    def _prepare(root: Path, analysis_id: str) -> Path:
        _, state_file = create_analysis_state(
            analysis_id=analysis_id,
            output_root=root,
            product="volta",
            meter_id="MTR_TEST",
            meter_type="MX100",
        )
        return state_file

    @staticmethod
    def _rows(state_file: Path, filename: str) -> list[dict]:
        path = state_file.parent / filename
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def test_dl_preprocessing_cli_journals_outputs_without_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            analysis_id = "dl_pre_journal"
            state_file = self._prepare(root, analysis_id)
            state_before = state_file.read_bytes()

            def fake_preprocess(**_: object) -> dict:
                dl_dir = root / analysis_id / "dl"
                arrays = dl_dir / "arrays"
                arrays.mkdir(parents=True)
                sequences = arrays / "X_inference_seq.npy"
                sequences.write_bytes(b"synthetic-sequences")
                report = {
                    "status": "success",
                    "tool": "dl_preprocessing",
                    "analysis_id": analysis_id,
                    "artifacts": {"sequences": str(sequences.resolve())},
                }
                (dl_dir / "dl_preprocessing_report.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )
                return report

            with patch(
                "meterwatch.detection.dl_preprocessing.tool.dl_preprocess",
                side_effect=fake_preprocess,
            ):
                exit_code = dl_preprocessing_main(
                    [
                        "run",
                        "--analysis-id",
                        analysis_id,
                        "--output-root",
                        str(root),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(state_file.read_bytes(), state_before)

            runs = [
                row
                for row in self._rows(state_file, "tool_runs.jsonl")
                if row["tool_name"] == "DL_Preprocessing"
            ]
            artifacts = [
                row
                for row in self._rows(state_file, "artifacts_index.jsonl")
                if row["tool_name"] == "DL_Preprocessing"
            ]
            events = [
                row
                for row in self._rows(state_file, "events.jsonl")
                if row["source"] == "DL_Preprocessing"
            ]

            self.assertEqual([row["record_type"] for row in runs], ["started", "completed"])
            self.assertEqual(runs[-1]["status"], "success")
            self.assertEqual(
                {row["kind"] for row in artifacts},
                {"dl_preprocessing_report", "dl_sequences"},
            )
            self.assertEqual(
                [row["event_type"] for row in events],
                [
                    "tool_run_started",
                    "tool_output_registered",
                    "tool_output_registered",
                    "tool_run_completed",
                ],
            )
            self.assertEqual(self._rows(state_file, "errors.jsonl"), [])

    def test_dl_detection_cli_journals_batch_outputs_and_iteration(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            analysis_id = "dl_detection_journal"
            state_file = self._prepare(root, analysis_id)
            state_before = state_file.read_bytes()

            def fake_detection(**_: object) -> dict:
                detection_dir = root / analysis_id / "dl" / "detection"
                detection_dir.mkdir(parents=True)
                primary = detection_dir / "dl_detection_results.jsonl"
                primary.write_text(
                    json.dumps(
                        {
                            "analysis_id": analysis_id,
                            "analysis_unit_id": "seq_00000",
                            "iteration": 3,
                            "status": "success",
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )
                summary = detection_dir / "dl_detection_summary.json"
                summary.write_text('{"num_sequences":1}', encoding="utf-8")
                report = {
                    "status": "success",
                    "tool": "dl_detection",
                    "analysis_id": analysis_id,
                    "iteration": 3,
                    "artifacts": {
                        "primary_results": str(primary.resolve()),
                        "summary": str(summary.resolve()),
                    },
                }
                (detection_dir / "dl_detection_report.json").write_text(
                    json.dumps(report), encoding="utf-8"
                )
                return report

            with patch(
                "meterwatch.detection.dl_detection.tool.run_dl_detection",
                side_effect=fake_detection,
            ):
                exit_code = dl_detection_main(
                    [
                        "run",
                        "--analysis-id",
                        analysis_id,
                        "--output-root",
                        str(root),
                        "--iteration",
                        "3",
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(state_file.read_bytes(), state_before)

            runs = [
                row
                for row in self._rows(state_file, "tool_runs.jsonl")
                if row["tool_name"] == "DL_Detection"
            ]
            artifacts = [
                row
                for row in self._rows(state_file, "artifacts_index.jsonl")
                if row["tool_name"] == "DL_Detection"
            ]

            self.assertEqual([row["record_type"] for row in runs], ["started", "completed"])
            self.assertEqual(runs[-1]["status"], "success")
            self.assertTrue(all(row["iteration"] == 3 for row in runs))
            self.assertEqual(
                {row["kind"] for row in artifacts},
                {
                    "dl_detection_report",
                    "dl_detection_results",
                    "dl_detection_summary",
                },
            )
            self.assertTrue(all(row["iteration"] == 3 for row in artifacts))
            self.assertEqual(self._rows(state_file, "errors.jsonl"), [])

    def test_failed_dl_cli_run_is_recorded_without_state_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            analysis_id = "dl_failure_journal"
            state_file = self._prepare(root, analysis_id)
            state_before = state_file.read_bytes()

            with patch(
                "meterwatch.detection.dl_preprocessing.tool.dl_preprocess",
                return_value={"status": "error", "message": "synthetic failure"},
            ):
                exit_code = dl_preprocessing_main(
                    [
                        "run",
                        "--analysis-id",
                        analysis_id,
                        "--output-root",
                        str(root),
                    ]
                )

            self.assertEqual(exit_code, 1)
            self.assertEqual(state_file.read_bytes(), state_before)
            errors = [
                row
                for row in self._rows(state_file, "errors.jsonl")
                if row["source"] == "DL_Preprocessing"
            ]
            self.assertEqual(len(errors), 1)
            self.assertIn("status code 1", errors[0]["message"])


if __name__ == "__main__":
    unittest.main()
