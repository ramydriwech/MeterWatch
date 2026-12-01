from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meterwatch.contracts import (
    AnalysisContext,
    AnalysisUnit,
    CanonicalEvent,
    CanonicalManifest,
    CanonicalizationInfo,
    MeterInfo,
    SourceInfo,
)
from meterwatch.detection.dl_preprocessing.tool import dl_preprocess
from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.store import JOURNAL_FILENAMES, load_state
from meterwatch.memory.adapter import SharedMemoryAdapter
from meterwatch.detection.dl_preprocessing import (
    canonical_events_to_dl_rows,
    load_artifacts,
    validate_artifacts,
    validate_input_files,
)


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "models" / "demo" / "dl_preprocessing"


def _write_analysis(root: Path, analysis_id: str, event_count: int = 30) -> None:
    shared = root / analysis_id / "shared"
    shared.mkdir(parents=True, exist_ok=True)
    manifest = CanonicalManifest(
        schema_version="1.0",
        analysis_id=analysis_id,
        source=SourceInfo(raw_file="synthetic.json"),
        meter=MeterInfo(
            meter_id="MTR1030712345671",
            meter_type="MX100",
            product="VOLTA",
        ),
        canonicalization=CanonicalizationInfo(event_count=event_count),
    )
    (shared / "canonical_manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    known_events = [
        (1, "Power down"),
        (21, "Power failure grid"),
        (2, "Power up"),
        (200, "E-meter configuration locally modified"),
    ]
    with (shared / "canonical_events.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(event_count):
            code, name = known_events[i % len(known_events)]
            # Deliberately break timestamp order around event 8.
            minute = i
            if i == 8:
                minute = 1
            event = CanonicalEvent(
                event_index=i,
                event_uid=f"evt_{i:05d}",
                log_type="Standard Event Log",
                event_timestamp=f"2024-05-22T10:{minute % 60:02d}:00",
                event_id=code,
                event_name=name,
                source_position=i,
            )
            handle.write(json.dumps(event.model_dump(mode="json"), ensure_ascii=False) + "\n")

    units = []
    count = 0 if event_count < 20 else ((event_count - 20) // 5) + 1
    for seq in range(count):
        start = seq * 5
        core = list(range(start, start + 20))
        units.append(
            AnalysisUnit(
                schema_version="1.0",
                analysis_id=analysis_id,
                analysis_unit_id=f"seq_{seq:05d}",
                sequence_index=seq,
                start_event_index=core[0],
                end_event_index=core[-1],
                event_indices=core,
                window_size=20,
                stride=5,
                context=AnalysisContext(
                    before_event_indices=list(range(max(0, start - 5), start)),
                    after_event_indices=list(range(start + 20, min(event_count, start + 25))),
                ),
            )
        )
    with (shared / "analysis_units.jsonl").open("w", encoding="utf-8") as handle:
        for unit in units:
            handle.write(json.dumps(unit.model_dump(mode="json"), ensure_ascii=False) + "\n")


class TestDLPreprocessingCanonicalV4(unittest.TestCase):

    def test_tool_output_and_shared_memory_state_are_decoupled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis_id = "analysis_001"
            _write_analysis(root, analysis_id, 30)
            _, state_file = create_analysis_state(
                analysis_id=analysis_id,
                output_root=root,
                product="volta",
                meter_id="MTR1030712345671",
                meter_type="MX100",
            )
            before_state = state_file.read_bytes()
            before_hash = hashlib.sha256(before_state).hexdigest()
            journals_before = {
                name: (state_file.parent / name).read_bytes()
                for name in JOURNAL_FILENAMES.values()
            }

            result = dl_preprocess(
                analysis_id=analysis_id,
                output_root=root,
                artifacts_dir=ARTIFACTS,
            )
            report = root / analysis_id / "dl" / "dl_preprocessing_report.json"
            self.assertEqual(result["status"], "success", result)
            self.assertTrue(report.is_file())
            self.assertEqual(
                hashlib.sha256(state_file.read_bytes()).hexdigest(),
                before_hash,
            )
            self.assertEqual(
                journals_before,
                {
                    name: (state_file.parent / name).read_bytes()
                    for name in JOURNAL_FILENAMES.values()
                },
            )

            state = SharedMemoryAdapter(root).register_tool_result(
                analysis_id=analysis_id,
                tool_name="dl_preprocessing",
                output_ref=report,
                status="success",
            )
            self.assertNotEqual(state_file.read_bytes(), before_state)
            self.assertEqual(state.preprocessing.dl.status, "completed")
            self.assertEqual(state.preprocessing.dl.output_ref, str(report.resolve()))
            self.assertEqual(state.preprocessing.logs.status, "pending")
            self.assertEqual(state.preprocessing.non_logs.status, "pending")
            self.assertEqual(load_state(state_file).schema_version, "3.0")
            self.assertEqual(
                journals_before,
                {
                    name: (state_file.parent / name).read_bytes()
                    for name in JOURNAL_FILENAMES.values()
                },
            )

    def test_real_artifacts_are_valid(self):
        result = validate_artifacts(ARTIFACTS)
        self.assertEqual(result["status"], "success", result)
        self.assertEqual(result["expected_features"], 386)

    def test_validate_canonical_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            result = validate_input_files(
                analysis_id="analysis_001",
                output_root=root,
            )
            self.assertEqual(result["status"], "success", result)
            self.assertEqual(result["sequence_count"], 3)

    def test_canonical_bridge_preserves_identity(self):
        from meterwatch.detection.dl_preprocessing.canonical_input import load_events, load_manifest
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            shared = root / "analysis_001" / "shared"
            artifacts = load_artifacts(ARTIFACTS)
            manifest = load_manifest(shared / "canonical_manifest.json")
            events = load_events(shared / "canonical_events.jsonl")
            frame, diagnostics = canonical_events_to_dl_rows(
                manifest=manifest,
                events=events,
                log_encoder=artifacts.le_log,
            )
            self.assertEqual(frame["event_index"].tolist(), list(range(30)))
            self.assertEqual(frame.iloc[0]["event_uid"], "evt_00000")
            self.assertIn("Standard Event Log", diagnostics["log_type_mapping"])

    def test_full_preprocessing_uses_analysis_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            result = dl_preprocess(
                analysis_id="analysis_001",
                output_root=root,
                artifacts_dir=ARTIFACTS,
            )
            self.assertEqual(result["status"], "success", result)
            self.assertEqual(result["shapes"]["sequences"], [3, 20, 386])
            self.assertFalse(result["sequence_alignment"]["dl_created_its_own_windows"])

            arrays = root / "analysis_001" / "dl" / "arrays"
            canonical_windows = np.load(arrays / "window_event_indices.npy")
            self.assertEqual(canonical_windows[0].tolist(), list(range(20)))
            self.assertEqual(canonical_windows[1].tolist(), list(range(5, 25)))
            self.assertEqual(canonical_windows[2].tolist(), list(range(10, 30)))

    def test_timestamp_sort_does_not_break_canonical_tensor_alignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            result = dl_preprocess(
                analysis_id="analysis_001",
                output_root=root,
                artifacts_dir=ARTIFACTS,
            )
            self.assertEqual(result["status"], "success", result)
            arrays = root / "analysis_001" / "dl" / "arrays"
            feature_rows = np.load(arrays / "window_indices.npy")
            canonical_windows = np.load(arrays / "window_event_indices.npy")
            # Feature rows are allowed to differ because feature engineering sorts by ts.
            self.assertEqual(canonical_windows[0].tolist(), list(range(20)))
            self.assertEqual(len(set(feature_rows[0].tolist())), 20)

    def test_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            first = dl_preprocess(
                analysis_id="analysis_001",
                output_root=root,
                artifacts_dir=ARTIFACTS,
            )
            self.assertEqual(first["status"], "success")
            second = dl_preprocess(
                analysis_id="analysis_001",
                output_root=root,
                artifacts_dir=ARTIFACTS,
            )
            self.assertEqual(second["status"], "error")
            self.assertEqual(second["error_type"], "dl_output_already_exists")
            third = dl_preprocess(
                analysis_id="analysis_001",
                output_root=root,
                artifacts_dir=ARTIFACTS,
                overwrite=True,
            )
            self.assertEqual(third["status"], "success", third)

    def test_invalid_unit_reference_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_analysis(root, "analysis_001", 30)
            path = root / "analysis_001" / "shared" / "analysis_units.jsonl"
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            rows[0]["event_indices"][-1] = 999
            rows[0]["end_event_index"] = 999
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            result = validate_input_files(
                analysis_id="analysis_001",
                output_root=root,
            )
            self.assertEqual(result["status"], "error")


if __name__ == "__main__":
    unittest.main()
