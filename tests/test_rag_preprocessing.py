from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.contracts import (
    AnalysisContext,
    AnalysisUnit,
    CanonicalEvent,
    CanonicalManifest,
    CanonicalizationInfo,
    MeterInfo,
    SourceInfo,
)
from meterwatch.ingestion.rag_preprocessing.tool import (
    run_preprocessing,
    validate_output,
)
from meterwatch.ingestion.rag_preprocessing import (
    build_sequence_view,
    iter_jsonl,
)


def _write_canonical_fixture(
    root: Path,
    *,
    analysis_id: str = "analysis_001",
    event_count: int = 30,
):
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
        json.dumps(manifest.model_dump(mode="json")),
        encoding="utf-8",
    )

    events = []
    with (shared / "canonical_events.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(event_count):
            # Timestamp rollback is intentional. RAG view must preserve event_index.
            timestamp = (
                "2024-01-01T09:00:00"
                if i == 8
                else f"2024-01-01T10:{i % 60:02d}:00"
            )
            event = CanonicalEvent(
                event_index=i,
                event_uid=f"evt_{i:05d}",
                log_type="Standard Event Log",
                event_timestamp=timestamp,
                event_id=(21 if i % 5 == 0 else 200),
                event_name=(
                    "Power failure grid"
                    if i % 5 == 0
                    else "E-meter configuration locally modified"
                ),
                source_position=i,
            )
            events.append(event)
            fh.write(json.dumps(event.model_dump(mode="json")) + "\n")

    units = []
    for seq_idx, start in enumerate(range(0, event_count - 20 + 1, 5)):
        core = list(range(start, start + 20))
        before = list(range(max(0, start - 5), start))
        after = list(range(start + 20, min(event_count, start + 25)))
        unit = AnalysisUnit(
            schema_version="1.0",
            analysis_id=analysis_id,
            analysis_unit_id=f"seq_{seq_idx:05d}",
            sequence_index=seq_idx,
            start_event_index=core[0],
            end_event_index=core[-1],
            event_indices=core,
            window_size=20,
            stride=5,
            context=AnalysisContext(
                before_event_indices=before,
                after_event_indices=after,
            ),
        )
        units.append(unit)

    with (shared / "analysis_units.jsonl").open("w", encoding="utf-8") as fh:
        for unit in units:
            fh.write(json.dumps(unit.model_dump(mode="json")) + "\n")

    return manifest, events, units


def _write_raw_fixture(path: Path, *, meter_id: str = "MTR_TEST"):
    docs = [
        {
            "COSEM Logical Device Name": meter_id,
            "MeterType": "MX100",
            "Product": "VOLTA",
            "@timestamp": "2026-01-01T00:00:00",
            "Breaker mode": 5,
            "App Fw Version": "04.22",
            "Standard Event Log": [
                ["01/01/2024 10:00:00", "21:Power failure grid"],
                ["01/01/2024 10:00:05", "2:Power Up"],
            ],
            "LED Rate Event Log": [],
            "Load Profile With Period 1": [
                {"Clock": "01/01/2024 10:00:00", "P": 1.0},
                {"Clock": "01/01/2024 10:15:00", "P": 1.2},
            ],
            "Raised errors bits": ["bit1", "bit2"],
        },
        {
            "COSEM Logical Device Name": meter_id,
            "MeterType": "MX100",
            "Product": "VOLTA",
            "@timestamp": "2026-01-02T00:00:00",
            "Breaker mode": 6,
            "App Fw Version": "04.22",
            "Standard Event Log": [
                ["01/01/2024 10:00:00", "21:Power failure grid"],
                ["01/01/2024 10:00:05", "2:Power Up"],
            ],
            "LED Rate Event Log": [],
            "Load Profile With Period 1": [
                {"Clock": "01/02/2024 10:00:00", "P": 2.0},
            ],
            "Raised errors bits": ["bit3"],
        },
    ]
    path.write_text(json.dumps(docs), encoding="utf-8")


class TestRagPreprocessingCanonicalV4(unittest.TestCase):

    def test_sequence_view_preserves_canonical_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, events, units = _write_canonical_fixture(root)
            view = build_sequence_view(
                analysis_id="analysis_001",
                unit=units[0],
                events_by_index={e.event_index: e for e in events},
            )
            self.assertEqual(
                [e["event_index"] for e in view["core"]["events"]],
                list(range(20)),
            )
            self.assertEqual(
                view["core"]["events"][8]["event_timestamp"],
                "2024-01-01T09:00:00",
            )

    def test_context_is_separate_from_core(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, events, units = _write_canonical_fixture(root)
            view = build_sequence_view(
                analysis_id="analysis_001",
                unit=units[1],
                events_by_index={e.event_index: e for e in events},
            )
            self.assertEqual(view["core"]["event_indices"], list(range(5, 25)))
            self.assertEqual(
                view["context"]["before_event_indices"],
                [0, 1, 2, 3, 4],
            )
            self.assertEqual(
                view["context"]["after_event_indices"],
                [25, 26, 27, 28, 29],
            )

    def test_no_dl_or_fusion_fields_in_view(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, events, units = _write_canonical_fixture(root)
            view = build_sequence_view(
                analysis_id="analysis_001",
                unit=units[0],
                events_by_index={e.event_index: e for e in events},
            )
            text = json.dumps(view).lower()
            self.assertNotIn("reconstruction_error", text)
            self.assertNotIn('"fusion"', text)
            self.assertNotIn('"dl"', text)

    def test_run_without_raw_json_builds_sequence_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, units = _write_canonical_fixture(root)

            report = run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                skip_auxiliary=True,
            )
            self.assertEqual(report["status"], "success")
            self.assertEqual(
                report["sequence_views"]["count"],
                len(units),
            )
            self.assertEqual(
                report["auxiliary_context"]["status"],
                "skipped",
            )

    def test_event_logs_excluded_from_auxiliary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)
            raw = root / "meter.json"
            _write_raw_fixture(raw)

            run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                raw_json=raw,
            )

            catalog = json.loads(
                (
                    root
                    / "analysis_001"
                    / "rag"
                    / "auxiliary"
                    / "catalog.json"
                ).read_text(encoding="utf-8")
            )
            paths = {entry["path"] for entry in catalog["blocks"]}
            self.assertNotIn("Standard Event Log", paths)
            self.assertIn("Load Profile With Period 1", paths)
            self.assertIn("Breaker mode", paths)

    def test_scalar_change_history_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)
            raw = root / "meter.json"
            _write_raw_fixture(raw)

            run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                raw_json=raw,
            )

            changes = list(
                iter_jsonl(
                    root
                    / "analysis_001"
                    / "rag"
                    / "auxiliary"
                    / "scalar_changes.jsonl"
                )
            )
            breaker = [r for r in changes if r["path"] == "Breaker mode"]
            firmware = [r for r in changes if r["path"] == "App Fw Version"]
            self.assertEqual([r["value"] for r in breaker], [5, 6])
            self.assertEqual([r["value"] for r in firmware], ["04.22"])

    def test_latest_heavy_block_is_written(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)
            raw = root / "meter.json"
            _write_raw_fixture(raw)

            run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                raw_json=raw,
            )

            catalog = json.loads(
                (
                    root
                    / "analysis_001"
                    / "rag"
                    / "auxiliary"
                    / "catalog.json"
                ).read_text(encoding="utf-8")
            )
            entry = next(
                e for e in catalog["blocks"]
                if e["path"] == "Load Profile With Period 1"
            )
            block = json.loads(
                Path(entry["artifact_path"]).read_text(encoding="utf-8")
            )
            self.assertEqual(block["item_count"], 1)
            self.assertEqual(block["data"][0]["P"], 2.0)

    def test_raw_metadata_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)
            raw = root / "meter.json"
            _write_raw_fixture(raw, meter_id="MTR_OTHER")

            with self.assertRaises(ValueError):
                run_preprocessing(
                    analysis_id="analysis_001",
                    output_root=root,
                    raw_json=raw,
                )

    def test_manifest_event_count_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)

            manifest_path = (
                root
                / "analysis_001"
                / "shared"
                / "canonical_manifest.json"
            )
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
            payload["canonicalization"]["event_count"] = 31
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")

            with self.assertRaises(ValueError):
                run_preprocessing(
                    analysis_id="analysis_001",
                    output_root=root,
                    skip_auxiliary=True,
                )

    def test_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)

            run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                skip_auxiliary=True,
            )

            with self.assertRaises(FileExistsError):
                run_preprocessing(
                    analysis_id="analysis_001",
                    output_root=root,
                    skip_auxiliary=True,
                )

            report = run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                skip_auxiliary=True,
                overwrite=True,
            )
            self.assertEqual(report["status"], "success")

    def test_validate_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_canonical_fixture(root)
            raw = root / "meter.json"
            _write_raw_fixture(raw)

            run_preprocessing(
                analysis_id="analysis_001",
                output_root=root,
                raw_json=raw,
            )
            result = validate_output(
                analysis_id="analysis_001",
                output_root=root,
            )
            self.assertEqual(result["status"], "valid")
            self.assertEqual(result["sequence_views"]["sequence_count"], 3)
            self.assertIsNotNone(result["auxiliary"])

    def test_observed_terms_are_neutral_facts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, events, units = _write_canonical_fixture(root)
            view = build_sequence_view(
                analysis_id="analysis_001",
                unit=units[0],
                events_by_index={e.event_index: e for e in events},
            )
            terms = view["observed_terms"]
            self.assertIn(21, terms["event_ids"])
            self.assertIn("Power failure grid", terms["event_names"])
            self.assertNotIn("is_anomaly", terms)


if __name__ == "__main__":
    unittest.main()
