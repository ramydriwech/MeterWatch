from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import register_log_units
from meterwatch.memory.analysis_state.store import state_path
from meterwatch.knowledge.query_builder.tool import build_one

from tests.test_sequence_query_builder import FakeLLM, GOOD, _fixture
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class TestSequenceQueryBuilderSharedMemoryV3(unittest.TestCase):
    def _prepare_v3(self, root: Path, analysis_id: str = "analysis_001"):
        _fixture(root, analysis_id)
        create_analysis_state(
            analysis_id=analysis_id,
            output_root=root,
            product="volta",
            meter_id="MTR_TEST",
            meter_type="MX100",
            user_goal="Sequence Query Builder v3 routing test",
            overwrite=True,
        )
        shared = root / analysis_id / "shared"
        register_log_units(
            state_path=state_path(root, analysis_id),
            log_units_jsonl=shared / "analysis_units.jsonl",
            manifest_path=str(shared / "canonical_manifest.json"),
            replace=True,
        )
        return shared

    def test_build_one_writes_artifact_without_mutating_shared_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._prepare_v3(root)
            before = snapshot_shared_memory(root, "analysis_001")
            payload, output = build_one(
                analysis_id="analysis_001",
                analysis_unit_id="seq_00000",
                client=FakeLLM([GOOD]),
                output_root=root,
                iteration=1,
                write_output=True,
                overwrite=True,
            )
            self.assertIsNotNone(output)
            self.assertTrue(Path(output).is_file())
            self.assertEqual(payload["analysis_unit_id"], "seq_00000")
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, "analysis_001")
            )

    def test_guided_iteration_writes_artifact_without_mutating_shared_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._prepare_v3(root)
            guidance = root / "guidance.json"
            guidance.write_text(
                '{"schema_version":"1.0","analysis_unit_id":"seq_00001",'
                '"reason":"Expected relationship remains unclear.",'
                '"information_needed":["Clarify expected event semantics."],'
                '"focus_terms":["event 21"]}',
                encoding="utf-8",
            )
            before = snapshot_shared_memory(root, "analysis_001")
            payload, output = build_one(
                analysis_id="analysis_001",
                analysis_unit_id="seq_00001",
                client=FakeLLM([GOOD]),
                output_root=root,
                mode="guided_reanalysis",
                iteration=2,
                guidance_json=guidance,
                write_output=True,
                overwrite=True,
            )
            self.assertIsNotNone(output)
            self.assertEqual(payload["iteration"], 2)
            self.assertEqual(payload["mode"], "guided_reanalysis")
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, "analysis_001")
            )

    def test_v3_canonical_paths_are_used_even_if_legacy_fallback_is_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = self._prepare_v3(root)
            # The state already stores absolute canonical refs. Moving only the legacy
            # fallback would break v2.4.0, while v2.4.1 must resolve through v3.
            legacy_units = shared / "analysis_units.jsonl"
            moved_units = root / "registered_log_units.jsonl"
            moved_units.write_bytes(legacy_units.read_bytes())
            register_log_units(
                state_path=state_path(root, "analysis_001"),
                log_units_jsonl=moved_units,
                manifest_path=str(shared / "canonical_manifest.json"),
                replace=True,
            )
            legacy_units.unlink()
            before = snapshot_shared_memory(root, "analysis_001")
            payload, _ = build_one(
                analysis_id="analysis_001",
                analysis_unit_id="seq_00000",
                client=FakeLLM([GOOD]),
                output_root=root,
                write_output=False,
            )
            self.assertEqual(payload["analysis_unit_id"], "seq_00000")
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, "analysis_001"), artifact=False
            )


if __name__ == "__main__":
    unittest.main()
