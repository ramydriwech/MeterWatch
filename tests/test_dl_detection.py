from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from meterwatch.contracts import AnalysisContext, AnalysisUnit, CanonicalManifest, CanonicalizationInfo, MeterInfo, SourceInfo
from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import register_log_units
from meterwatch.memory.analysis_state.store import JOURNAL_FILENAMES, load_state
from meterwatch.detection.dl_detection.tool import (
    aggregate_window_scores, decision_confidence, load_model, predict_reconstruction_errors, resolve_device,
    run_dl_detection, validate_analysis_input, validate_model, validate_output,
)
from meterwatch.detection.dl_detection import DLDetectionResultV1, input_paths
from meterwatch.memory.adapter import SharedMemoryAdapter


class DLDetectionCanonicalV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.models = cls.root / "models" / "demo" / "dl_detection"
        cls.best = cls.models / "best_lstm_transformer.pt"
        cls.final = cls.models / "final_lstm_transformer.pt"

    def test_both_checkpoints_are_strictly_compatible(self):
        for checkpoint in (self.best, self.final):
            report = validate_model(checkpoint)
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["signature"]["input_dim"], 386)
            self.assertEqual(report["signature"]["window_size"], 20)

    def test_inference_returns_one_finite_score_per_sequence(self):
        device = resolve_device("cpu"); model = load_model(self.best, device)
        rng = np.random.default_rng(42)
        seq = rng.normal(size=(3,20,386)).astype(np.float32)
        recon, scores = predict_reconstruction_errors(model, seq, batch_size=2, device=device)
        self.assertIsNone(recon); self.assertEqual(scores.shape, (3,)); self.assertTrue(np.isfinite(scores).all())

    def test_result_contract_rejects_wrong_core(self):
        payload = {
            "schema_version":"1.0", "analysis_id":"a", "analysis_unit_id":"seq_00000",
            "sequence_index":0, "start_event_index":0, "end_event_index":19,
            "event_indices":list(range(19))+[20], "iteration":1, "status":"success",
            "score":{"reconstruction_error":0.2,"score_kind":"reconstruction_mse","higher_is_more_anomalous":True},
            "decision":{"is_anomaly":False,"threshold":0.5,"threshold_mode":"percentile","threshold_percentile":95.0,"confidence":0.6,"confidence_method":"normalized_threshold_margin_v1"},
            "model":{"architecture":"lstm_transformer","checkpoint_sha256":"a"*64},
        }
        with self.assertRaises(Exception): DLDetectionResultV1.model_validate(payload)

    def test_overlapping_window_scores_can_still_be_projected_to_feature_rows(self):
        idx = np.asarray([[0,1,2],[1,2,3]], dtype=np.int64)
        scores = np.asarray([1.0,3.0], dtype=np.float32)
        event_scores, counts = aggregate_window_scores(idx,scores,n_rows=4,aggregation="max")
        np.testing.assert_allclose(event_scores,[1,3,3,3]); np.testing.assert_array_equal(counts,[1,2,2,1])

    def test_decision_confidence_is_normalized_distance_from_threshold(self):
        self.assertEqual(decision_confidence(0.5, 0.5), 0.0)
        self.assertAlmostEqual(decision_confidence(0.75, 0.5), 0.5)
        self.assertAlmostEqual(decision_confidence(0.25, 0.5), 0.5)
        self.assertEqual(decision_confidence(1.5, 0.5), 1.0)

    def _make_analysis(self, root: Path, tamper_ids=False, tamper_event_windows=False):
        analysis_id = "run_001"; shared = root/analysis_id/"shared"; arrays=root/analysis_id/"dl"/"arrays"; features=root/analysis_id/"dl"/"features"
        for d in (shared,arrays,features): d.mkdir(parents=True, exist_ok=True)
        manifest = CanonicalManifest(schema_version="1.0", analysis_id=analysis_id, source=SourceInfo(raw_file="x.json"), meter=MeterInfo(meter_id="MTR_TEST",meter_type="MX100",product="VOLTA"), canonicalization=CanonicalizationInfo(event_count=35))
        (shared/"canonical_manifest.json").write_text(json.dumps(manifest.model_dump(mode="json")), encoding="utf-8")
        units=[]
        for i,start in enumerate([0,5,10,15]):
            core=list(range(start,start+20))
            units.append(AnalysisUnit(schema_version="1.0",analysis_id=analysis_id,analysis_unit_id=f"seq_{i:05d}",sequence_index=i,start_event_index=core[0],end_event_index=core[-1],event_indices=core,window_size=20,stride=5,context=AnalysisContext()))
        with (shared/"analysis_units.jsonl").open("w",encoding="utf-8") as h:
            for u in units: h.write(json.dumps(u.model_dump(mode="json"))+"\n")
        rng=np.random.default_rng(7); np.save(arrays/"X_inference_seq.npy",rng.normal(size=(4,20,386)).astype(np.float32))
        feature_rows=np.stack([np.arange(0,20),np.arange(5,25),np.arange(10,30),np.arange(15,35)]).astype(np.int64)
        np.save(arrays/"window_indices.npy",feature_rows)
        event_windows=feature_rows.copy()
        if tamper_event_windows: event_windows[1,0]=999
        np.save(arrays/"window_event_indices.npy",event_windows)
        ids=[u.analysis_unit_id for u in units]
        if tamper_ids: ids[2]="seq_WRONG"
        (arrays/"analysis_unit_ids.json").write_text(json.dumps(ids),encoding="utf-8")
        frame=pd.DataFrame({"event_index":np.arange(35),"timestamp":pd.date_range("2026-01-01",periods=35,freq="min").astype(str),"cosemlogical_name":["MTR_TEST"]*35,"meter_type":["MX100"]*35,"product":["VOLTA"]*35,"log_type":["Standard Event Log"]*35,"event_name":[f"Event {i}" for i in range(35)],"event_code":[i%5 for i in range(35)]})
        frame.to_pickle(features/"features_inference.pkl")
        return analysis_id

    def test_validate_input_requires_exact_analysis_unit_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp),tamper_ids=True)
            report=validate_analysis_input(aid,output_root=tmp)
            self.assertEqual(report["status"],"error"); self.assertTrue(any("analysis_unit_ids" in x for x in report["errors"]))

    def test_input_paths_follow_preprocessing_analysis_unit_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            aid = self._make_analysis(root)
            selected = root / aid / "dl_selection" / "analysis_units_seq_00000.jsonl"
            selected.parent.mkdir(parents=True, exist_ok=True)
            source = root / aid / "shared" / "analysis_units.jsonl"
            selected.write_text(
                source.read_text(encoding="utf-8").splitlines()[0] + "\n",
                encoding="utf-8",
            )
            report = root / aid / "dl" / "dl_preprocessing_report.json"
            report.write_text(json.dumps({
                "status": "success",
                "canonical_inputs": {"analysis_units": str(selected.resolve())},
            }), encoding="utf-8")
            self.assertEqual(
                input_paths(root / aid)["analysis_units"],
                selected.resolve(),
            )

    def test_validate_input_requires_exact_canonical_event_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp),tamper_event_windows=True)
            report=validate_analysis_input(aid,output_root=tmp)
            self.assertEqual(report["status"],"error"); self.assertTrue(any("window_event_indices" in x for x in report["errors"]))

    def test_end_to_end_produces_one_primary_result_per_analysis_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            report=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu",threshold_percentile=75)
            self.assertEqual(report["status"],"success",report)
            path=Path(report["artifacts"]["primary_results"])
            rows=[json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(rows),4); self.assertEqual([r["analysis_unit_id"] for r in rows],[f"seq_{i:05d}" for i in range(4)])
            self.assertTrue(all(len(r["event_indices"])==20 for r in rows))
            self.assertTrue(all(0.0 <= r["decision"]["confidence"] <= 1.0 for r in rows))
            self.assertTrue(all(r["decision"]["confidence_method"] == "normalized_threshold_margin_v1" for r in rows))

    def test_detection_can_be_scoped_after_full_preprocessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid = self._make_analysis(Path(tmp))
            report = run_dl_detection(
                analysis_id=aid,
                output_root=tmp,
                model_path=self.best,
                batch_size=2,
                device="cpu",
                threshold_percentile=75,
                analysis_unit_ids=["seq_00000", "seq_00002"],
            )
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["detection_scope"]["mode"], "selected_analysis_units")
            self.assertEqual(report["detection_scope"]["source_sequence_count"], 4)
            self.assertEqual(report["detection_scope"]["selected_sequence_count"], 2)
            path = Path(report["artifacts"]["primary_results"])
            rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual([row["analysis_unit_id"] for row in rows], ["seq_00000", "seq_00002"])
            validation = validate_output(aid, output_root=tmp)
            self.assertEqual(validation["status"], "success", validation)
            self.assertEqual(validation["result_count"], 2)

    def test_batch_output_and_shared_memory_state_are_decoupled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            analysis_id = self._make_analysis(root)
            _, state_file = create_analysis_state(
                analysis_id=analysis_id,
                output_root=root,
                product="volta",
                meter_id="MTR_TEST",
                meter_type="MX100",
            )
            register_log_units(
                state_path=state_file,
                log_units_jsonl=root / analysis_id / "shared" / "analysis_units.jsonl",
                journal_event=False,
            )
            before_state = state_file.read_bytes()
            before_hash = hashlib.sha256(before_state).hexdigest()
            journals_before = {
                name: (state_file.parent / name).read_bytes()
                for name in JOURNAL_FILENAMES.values()
            }

            report = run_dl_detection(
                analysis_id=analysis_id,
                output_root=root,
                model_path=self.best,
                batch_size=2,
                device="cpu",
                threshold_percentile=75,
            )
            report_path = root / analysis_id / "dl" / "detection" / "dl_detection_report.json"
            self.assertEqual(report["status"], "success", report)
            self.assertTrue(report_path.is_file())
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
                tool_name="dl_detection",
                output_ref=report_path,
                status="success",
            )
            self.assertNotEqual(state_file.read_bytes(), before_state)
            self.assertEqual(state.revision, 2)
            for index in range(4):
                unit = state.logs[f"seq_{index:05d}"]
                self.assertEqual(unit.current_iteration, 1)
                self.assertEqual(len(unit.iterations), 1)
                self.assertEqual(unit.iterations[0].dl.status, "completed")
                self.assertEqual(unit.iterations[0].rag.query_builder.status, "pending")
                self.assertEqual(unit.iterations[0].fusion.status, "pending")
            self.assertEqual(state.preprocessing.dl.status, "pending")
            self.assertEqual(load_state(state_file).schema_version, "3.0")
            self.assertEqual(
                journals_before,
                {
                    name: (state_file.parent / name).read_bytes()
                    for name in JOURNAL_FILENAMES.values()
                },
            )

    def test_primary_results_include_normal_and_anomalous_sequences(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            report=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu",threshold_percentile=50)
            rows=[json.loads(x) for x in Path(report["artifacts"]["primary_results"]).read_text().splitlines() if x.strip()]
            flags=[r["decision"]["is_anomaly"] for r in rows]
            self.assertIn(True,flags); self.assertIn(False,flags)

    def test_fixed_threshold_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            report=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu",threshold_value=0.1)
            row=json.loads(Path(report["artifacts"]["primary_results"]).read_text().splitlines()[0])
            self.assertEqual(row["decision"]["threshold_mode"],"fixed"); self.assertIsNone(row["decision"]["threshold_percentile"])

    def test_validate_output_cross_checks_analysis_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            report=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu")
            self.assertEqual(report["status"],"success")
            result=validate_output(aid,output_root=tmp)
            self.assertEqual(result["status"],"success",result); self.assertEqual(result["result_count"],4)

    def test_existing_detection_requires_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            first=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu")
            second=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu")
            self.assertEqual(first["status"],"success"); self.assertEqual(second["error_type"],"detection_output_already_exists")

    def test_iteration_is_propagated(self):
        with tempfile.TemporaryDirectory() as tmp:
            aid=self._make_analysis(Path(tmp))
            report=run_dl_detection(analysis_id=aid,output_root=tmp,model_path=self.best,batch_size=2,device="cpu",iteration=2)
            row=json.loads(Path(report["artifacts"]["primary_results"]).read_text().splitlines()[0])
            self.assertEqual(row["iteration"],2)

if __name__ == "__main__": unittest.main()
