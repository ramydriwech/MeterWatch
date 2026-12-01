from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.external_journal import ExternalToolJournal


class ExternalToolJournalTests(unittest.TestCase):
    def _prepare(self, root: Path, analysis_id: str) -> tuple[Path, bytes]:
        shared_memory = root / analysis_id / "shared_memory"
        shared_memory.mkdir(parents=True)
        state_file = shared_memory / "analysis_state.json"
        state_file.write_bytes(b'{"schema_version":"future","arbitrary":{"shape":true}}\n')
        return state_file, state_file.read_bytes()

    @staticmethod
    def _rows(state_file: Path, filename: str) -> list[dict]:
        path = state_file.parent / filename
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_success_appends_external_journals_without_parsing_or_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_file, state_before = self._prepare(root, "run_success")
            artifact = root / "run_success" / "rag" / "result.json"
            artifact.parent.mkdir(parents=True)
            artifact.write_text('{"status":"success"}', encoding="utf-8")

            journal = ExternalToolJournal(
                output_root=root,
                analysis_id="run_success",
                tool_name="Synthetic_Tool",
                analysis_unit_id="seq_00000",
                unit_type="log",
                iteration=1,
            )
            journal.start(inputs={"mode": "test"})
            journal.artifact(artifact, kind="synthetic_result")
            journal.finish("success")

            self.assertEqual(state_before, state_file.read_bytes())
            artifacts = self._rows(state_file, "artifacts_index.jsonl")
            runs = self._rows(state_file, "tool_runs.jsonl")
            events = self._rows(state_file, "events.jsonl")
            self.assertEqual(len(artifacts), 1)
            self.assertEqual([row["record_type"] for row in runs], ["started", "completed"])
            self.assertEqual(runs[-1]["status"], "success")
            self.assertEqual(
                [row["event_type"] for row in events],
                ["tool_run_started", "tool_output_registered", "tool_run_completed"],
            )
            self.assertEqual(self._rows(state_file, "errors.jsonl"), [])

    def test_failure_appends_error_and_events_without_mutating_state(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            state_file, state_before = self._prepare(root, "run_failure")
            journal = ExternalToolJournal(
                output_root=root,
                analysis_id="run_failure",
                tool_name="Synthetic_Tool",
            )
            journal.start()
            journal.finish("failed", error="synthetic failure")

            self.assertEqual(state_before, state_file.read_bytes())
            errors = self._rows(state_file, "errors.jsonl")
            events = self._rows(state_file, "events.jsonl")
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["message"], "synthetic failure")
            self.assertEqual(events[-1]["event_type"], "error_recorded")


if __name__ == "__main__":
    unittest.main()
