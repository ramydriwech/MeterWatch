from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.contracts import (
    CanonicalEvent,
    CanonicalManifest,
    CanonicalizationInfo,
    MeterInfo,
    SourceInfo,
)
from meterwatch.ingestion.sequences.tool import (
    build_sequences,
    validate_generated_output,
)
from meterwatch.ingestion.sequences import (
    STRIDE_V1,
    WINDOW_SIZE_V1,
    expected_sequence_count,
    iter_analysis_units,
    iter_analysis_units_from_indices,
)


def _write_fixture(root: Path, analysis_id: str, event_count: int) -> Path:
    shared = root / analysis_id / "shared"
    shared.mkdir(parents=True, exist_ok=True)

    manifest = CanonicalManifest(
        schema_version="1.0",
        analysis_id=analysis_id,
        source=SourceInfo(raw_file="meter.json"),
        meter=MeterInfo(
            meter_id="MTR_TEST",
            meter_type="MX100",
            product="VOLTA",
        ),
        canonicalization=CanonicalizationInfo(event_count=event_count),
    )
    (shared / "canonical_manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with (shared / "canonical_events.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(event_count):
            # Deliberately include timestamp rollbacks: Sequence Builder must ignore
            # event_timestamp for ordering and preserve event_index.
            if i == 8:
                ts = "2024-05-22T09:59:00"
            else:
                ts = f"2024-05-22T10:{i % 60:02d}:00"

            event = CanonicalEvent(
                event_index=i,
                event_uid=f"evt_{i:05d}",
                log_type="Standard Event Log",
                event_timestamp=ts,
                event_id=i % 10,
                event_name=f"Event {i}",
                source_position=i,
            )
            handle.write(
                json.dumps(event.model_dump(mode="json"), ensure_ascii=False)
                + "\n"
            )

    return shared


class TestSequenceBuilderV1(unittest.TestCase):

    def test_expected_sequence_count(self):
        self.assertEqual(expected_sequence_count(0), 0)
        self.assertEqual(expected_sequence_count(19), 0)
        self.assertEqual(expected_sequence_count(20), 1)
        self.assertEqual(expected_sequence_count(24), 1)
        self.assertEqual(expected_sequence_count(25), 2)
        self.assertEqual(expected_sequence_count(30), 3)

    def test_v1_constants(self):
        self.assertEqual(WINDOW_SIZE_V1, 20)
        self.assertEqual(STRIDE_V1, 5)

    def test_build_three_units_for_30_events(self):
        units = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(30)),
                context_before=5,
                context_after=5,
            )
        )
        self.assertEqual(len(units), 3)
        self.assertEqual(units[0].event_indices, list(range(0, 20)))
        self.assertEqual(units[1].event_indices, list(range(5, 25)))
        self.assertEqual(units[2].event_indices, list(range(10, 30)))

    def test_boundary_context(self):
        units = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(30)),
                context_before=5,
                context_after=5,
            )
        )
        self.assertEqual(units[0].context.before_event_indices, [])
        self.assertEqual(units[0].context.after_event_indices, [20, 21, 22, 23, 24])
        self.assertEqual(units[-1].context.before_event_indices, [5, 6, 7, 8, 9])
        self.assertEqual(units[-1].context.after_event_indices, [])

    def test_exact_20_events_produces_one_unit(self):
        units = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(20)),
            )
        )
        self.assertEqual(len(units), 1)
        self.assertEqual(units[0].analysis_unit_id, "seq_00000")
        self.assertEqual(units[0].start_event_index, 0)
        self.assertEqual(units[0].end_event_index, 19)

    def test_less_than_20_events_produces_no_unit(self):
        units = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(19)),
            )
        )
        self.assertEqual(units, [])

    def test_noncanonical_event_indices_rejected(self):
        with self.assertRaises(ValueError):
            list(
                iter_analysis_units_from_indices(
                    analysis_id="a1",
                    event_indices=[0, 1, 3, 4],
                )
            )

    def test_negative_context_rejected(self):
        with self.assertRaises(ValueError):
            list(
                iter_analysis_units_from_indices(
                    analysis_id="a1",
                    event_indices=list(range(20)),
                    context_before=-1,
                )
            )

    def test_build_sequences_writes_valid_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, "analysis_001", 30)

            report = build_sequences(
                analysis_id="analysis_001",
                output_root=root,
            )

            self.assertEqual(report["status"], "success")
            self.assertEqual(report["sequence_count"], 3)

            output = root / "analysis_001" / "shared" / "analysis_units.jsonl"
            units = list(iter_analysis_units(output))
            self.assertEqual(len(units), 3)
            self.assertEqual(units[1].analysis_unit_id, "seq_00001")

    def test_timestamp_rollback_does_not_change_core_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, "analysis_rollback", 30)

            build_sequences(
                analysis_id="analysis_rollback",
                output_root=root,
            )

            output = (
                root
                / "analysis_rollback"
                / "shared"
                / "analysis_units.jsonl"
            )
            units = list(iter_analysis_units(output))
            self.assertEqual(units[0].event_indices, list(range(20)))

    def test_manifest_count_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = _write_fixture(root, "analysis_bad_count", 30)

            manifest_path = shared / "canonical_manifest.json"
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["canonicalization"]["event_count"] = 31
            manifest_path.write_text(
                json.dumps(payload),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                build_sequences(
                    analysis_id="analysis_bad_count",
                    output_root=root,
                )

    def test_analysis_id_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shared = _write_fixture(root, "analysis_a", 20)

            with self.assertRaises(ValueError):
                build_sequences(
                    analysis_id="analysis_b",
                    output_root=root,
                    manifest_path=shared / "canonical_manifest.json",
                    events_path=shared / "canonical_events.jsonl",
                )

    def test_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, "analysis_001", 30)

            build_sequences(
                analysis_id="analysis_001",
                output_root=root,
            )
            with self.assertRaises(FileExistsError):
                build_sequences(
                    analysis_id="analysis_001",
                    output_root=root,
                )

            # Explicit overwrite succeeds.
            report = build_sequences(
                analysis_id="analysis_001",
                output_root=root,
                overwrite=True,
            )
            self.assertEqual(report["sequence_count"], 3)

    def test_validate_generated_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture(root, "analysis_001", 35)

            build_sequences(
                analysis_id="analysis_001",
                output_root=root,
                context_before=3,
                context_after=7,
            )
            result = validate_generated_output(
                analysis_id="analysis_001",
                output_root=root,
            )
            self.assertEqual(result["status"], "valid")
            self.assertEqual(result["sequence_count"], 4)

    def test_stable_unit_ids(self):
        units_a = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(40)),
            )
        )
        units_b = list(
            iter_analysis_units_from_indices(
                analysis_id="a1",
                event_indices=list(range(40)),
            )
        )
        self.assertEqual(
            [u.analysis_unit_id for u in units_a],
            [u.analysis_unit_id for u in units_b],
        )


if __name__ == "__main__":
    unittest.main()
