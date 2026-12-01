from __future__ import annotations

import json
import shutil
from copy import deepcopy

from tests.e2e.test_hybrid_fusion_one_sequence_e2e import (
    E2EFailure,
    HybridFusionE2ERunner,
    _read_json,
    build_parser,
)


class ExistingSequenceFusionRunner(HybridFusionE2ERunner):
    """Run one new sequence inside an existing, preprocessed analysis."""

    def __init__(self, args):
        super().__init__(args)
        target = args.analysis_unit_id
        self.report_path = self.analysis_dir / "e2e" / f"{target}_run" / f"fusion_{target}_report.json"
        self.original_units: dict = {}
        self.dl_backup = self.analysis_dir / f".e2e_{target}_dl_backup"
        self.dl_root = self.analysis_dir / "dl"
        self.runtime_archive = self.analysis_dir / "e2e" / f"{target}_artifacts" / "dl_runtime"
        self.phase1_archive = self.analysis_dir / "e2e" / f"{target}_artifacts" / "dl_phase1"

    def initialize(self) -> None:
        if not self.state_path.is_file():
            raise E2EFailure(f"Existing Shared Memory is missing: {self.state_path}")
        state = self.state()
        target = self.args.analysis_unit_id
        if target not in state.get("logs", {}):
            raise E2EFailure(f"Unknown log sequence: {target}")
        unit = state["logs"][target]
        if unit.get("iterations") or unit.get("final_result"):
            raise E2EFailure(f"Sequence already has workflow results: {target}")
        if self.dl_backup.exists() or self.runtime_archive.exists() or self.phase1_archive.exists():
            raise E2EFailure("A previous test workspace already exists for the target sequence")
        self.original_units = {
            unit_id: deepcopy(state["logs"][unit_id])
            for unit_id in ("seq_00000", "seq_00001")
            if unit_id in state["logs"]
        }
        self.validate_state("before_target_run")
        self.report["preprocessing"] = {
            "status": "REUSED",
            "rag": str((self.analysis_dir / "rag" / "rag_preprocessing_report.json").resolve()),
        }

    def preprocessing(self) -> None:
        target = self.args.analysis_unit_id
        source = self.analysis_dir / "shared" / "analysis_units.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        first = next((row for row in rows if row.get("analysis_unit_id") == "seq_00000"), None)
        selected = next((row for row in rows if row.get("analysis_unit_id") == target), None)
        if first is None or selected is None:
            raise E2EFailure("Required AnalysisUnit rows are missing")

        # DL preprocessing currently requires IDs/indexes to start at zero and be contiguous.
        # Alias only the contract identity; the target's real canonical event window is retained.
        alias = dict(selected)
        alias["analysis_unit_id"] = "seq_00001"
        alias["sequence_index"] = 1
        selection = self.analysis_dir / "dl_selection" / f"analysis_units_{target}_isolated.jsonl"
        selection.parent.mkdir(parents=True, exist_ok=True)
        selection.write_text(
            "\n".join(json.dumps(row, separators=(",", ":")) for row in (first, alias)) + "\n",
            encoding="utf-8",
        )

        if not self.dl_root.is_dir():
            raise E2EFailure(f"Existing DL preprocessing root is missing: {self.dl_root}")
        self.dl_root.rename(self.dl_backup)
        try:
            self.run_decoupled(
                "DL_Preprocessing",
                "meterwatch.detection.dl_preprocessing.tool",
                (
                    "run", "--analysis-id", self.args.analysis_id,
                    "--output-root", str(self.output_root),
                    "--artifacts-dir", str((self.repo / "models" / "dl_preprocessing").resolve()),
                    "--analysis-units-path", str(selection.resolve()),
                ),
            )
            self.report["preprocessing"]["dl_transient_batch"] = ["seq_00000", target]
            self.report["preprocessing"]["selection_ref"] = str(selection.resolve())
        except BaseException:
            self._restore_dl_root()
            raise

    def run_dl_phase1(self) -> None:
        target = self.args.analysis_unit_id
        try:
            self.run_decoupled(
                "DL_Detection",
                "meterwatch.detection.dl_detection.tool",
                (
                    "run", "--analysis-id", self.args.analysis_id,
                    "--output-root", str(self.output_root),
                    "--iteration", "1", "--device", self.args.dl_device,
                ),
            )
            detection = self.dl_root / "detection"
            shutil.copytree(detection, self.phase1_archive)
            rows = [
                json.loads(line)
                for line in (self.phase1_archive / "dl_detection_results.jsonl").read_text(encoding="utf-8-sig").splitlines()
                if line.strip()
            ]
            result = next((row for row in rows if row.get("analysis_unit_id") == "seq_00001"), None)
            if result is None:
                raise E2EFailure("DL detection did not produce the isolated target result")
            result["analysis_unit_id"] = target
            result["sequence_index"] = int(target.split("_")[-1])
            results_ref = self.phase1_archive / "dl_detection_results.jsonl"
            results_ref.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")

            report_ref = self.phase1_archive / "dl_detection_report.json"
            report = _read_json(report_ref)
            report.setdefault("artifacts", {})["primary_results"] = str(results_ref.resolve())
            report["artifacts"]["anomalous_sequences"] = str((self.phase1_archive / "dl_anomalies.jsonl").resolve())
            report["alignment"]["result_count"] = 1
            report["alignment"]["analysis_unit_count"] = 1
            report["results"]["num_sequences"] = 1
            report["results"]["num_anomalous_sequences"] = int(bool(result["decision"]["is_anomaly"]))
            report_ref.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

            self.register(
                label="dl_detection_i1", tool_name="DL_Detection", output_ref=report_ref,
                analysis_unit_id=target, iteration=1, phase="phase1",
            )
            self.report["phase1"]["dl"] = {
                "status": "PASS",
                "iteration": 1,
                "output_ref": str(results_ref.resolve()),
                "verdict": "anomaly" if result["decision"]["is_anomaly"] else "non_anomaly",
                "confidence": result["decision"].get("confidence"),
                "score": result.get("score"),
                "decision": result.get("decision"),
            }
            self.report["chain"].append(f"DL1 {target} isolated")
            shutil.move(str(self.dl_root), str(self.runtime_archive))
            self.dl_backup.rename(self.dl_root)
        except BaseException:
            self._restore_dl_root()
            raise

    def _restore_dl_root(self) -> None:
        if self.dl_root.exists() and self.dl_backup.exists():
            failed = self.analysis_dir / "e2e" / f"{self.args.analysis_unit_id}_artifacts" / "dl_failed_runtime"
            failed.parent.mkdir(parents=True, exist_ok=True)
            if failed.exists():
                shutil.rmtree(failed)
            shutil.move(str(self.dl_root), str(failed))
        if self.dl_backup.exists() and not self.dl_root.exists():
            self.dl_backup.rename(self.dl_root)

    def final_validation(self) -> None:
        self.validate_state("after_target_fusion")
        state = self.state()
        target = self.args.analysis_unit_id
        unit = state["logs"][target]
        if unit.get("status") != "completed" or not unit.get("final_result"):
            raise E2EFailure(f"Target sequence did not reach final_result: {target}")
        for unit_id, snapshot in self.original_units.items():
            if state["logs"][unit_id] != snapshot:
                raise E2EFailure(f"Previously completed unit was modified: {unit_id}")
        local = self.fusion_memory_root / self.args.analysis_id / target
        errors = local / "errors.jsonl"
        diagnostics = local / "diagnostics"
        self.report["fusion_memory"] = {
            "root": str(local.resolve()),
            "errors_count": len(errors.read_text(encoding="utf-8-sig").splitlines()) if errors.is_file() else None,
            "diagnostics_count": len(list(diagnostics.glob("*.json"))) if diagnostics.is_dir() else 0,
        }
        self.report["scope_validation"] = {
            "target": target,
            "target_completed": True,
            "previous_completed_units_preserved": sorted(self.original_units),
            "shared_memory_schema_version": state.get("schema_version"),
        }
        self.report["status"] = "PASS"

    def run(self) -> None:
        try:
            super().run()
        finally:
            self._restore_dl_root()


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    runner = ExistingSequenceFusionRunner(args)
    runner.run()
    print(json.dumps({"status": runner.report["status"], "report": str(runner.report_path)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
