from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meterwatch.knowledge.rerank.tool import rerank_evidence
from tests.shared_memory_snapshot import assert_external_journals_updated, seed_shared_memory, snapshot_shared_memory


class FakeCrossEncoder:
    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        del batch_size, show_progress_bar
        values = []
        for query, document in pairs:
            if "clock rollback" in document.lower():
                values.append(4.0)
            elif "firmware" in document.lower():
                values.append(1.0)
            else:
                values.append(-1.0)
        return np.asarray(values, dtype=float)


class RerankEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.output_root = self.root / "data" / "processed"

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, evidence, **kwargs):
        return rerank_evidence(
            analysis_id=kwargs.pop("analysis_id", "run_001"),
            query=kwargs.pop("query", "clock rollback after power restoration"),
            evidence=evidence,
            output_root=self.output_root,
            **kwargs,
        )

    def test_lexical_reranking_places_relevant_evidence_first(self):
        shared_memory_before = seed_shared_memory(self.output_root, "run_001")
        evidence = [
            {"rank": 1, "source_type": "spec", "ref_id": "a", "content": "general meter configuration"},
            {"rank": 2, "source_type": "spec", "ref_id": "b", "content": "clock rollback can occur after power restoration"},
            {"rank": 3, "source_type": "jira", "ref_id": "J-1", "content": "firmware download issue"},
        ]
        result = self._run(evidence, rerank_mode="lexical", top_k=3)
        self.assertEqual(result["results"][0]["ref_id"], "b")
        self.assertEqual(result["effective_mode"], "lexical")
        self.assertTrue(Path(result["output_file"]).is_file())
        assert_external_journals_updated(
            self, shared_memory_before, snapshot_shared_memory(self.output_root, "run_001")
        )

    def test_expanded_content_is_preferred_and_duplicates_are_merged(self):
        search = {
            "results": [{"rank": 1, "source_type": "jira", "ref_id": "J-1", "content": "truncated"}]
        }
        expanded = {
            "items": [{
                "original_rank": 1,
                "source_type": "jira",
                "ref_id": "J-1",
                "expanded_content": "complete clock rollback after power restoration resolution",
                "context_strategy": "full_jira_issue_from_csv",
            }]
        }
        p1 = self.root / "search.json"; p1.write_text(json.dumps(search), encoding="utf-8")
        p2 = self.root / "expand.json"; p2.write_text(json.dumps(expanded), encoding="utf-8")
        result = rerank_evidence(
            analysis_id="merge_run",
            query="clock rollback resolution",
            evidence_files=[p1, p2],
            output_root=self.output_root,
        )
        self.assertEqual(result["diagnostics"]["duplicates_merged"], 1)
        self.assertEqual(result["results"][0]["content_kind"], "expanded_content")
        self.assertIn("complete clock rollback", result["results"][0]["content"])
        self.assertEqual(len(result["results"][0]["origins"]), 2)

    def test_source_filters(self):
        evidence = [
            {"source_type": "spec", "ref_id": "s", "content": "clock rollback"},
            {"source_type": "jira", "ref_id": "j", "content": "clock rollback"},
        ]
        result = self._run(evidence, include_source_types=["jira"])
        self.assertEqual([item["source_type"] for item in result["results"]], ["jira"])
        self.assertEqual(result["diagnostics"]["source_filtered"], 1)

    def test_source_weight_can_change_order(self):
        evidence = [
            {"rank": 1, "source_type": "spec", "ref_id": "s", "content": "clock rollback after power restoration"},
            {"rank": 2, "source_type": "jira", "ref_id": "j", "content": "clock rollback after power restoration"},
        ]
        result = self._run(evidence, source_weights={"jira": 2.0}, top_k=2)
        self.assertEqual(result["results"][0]["ref_id"], "j")

    def test_max_per_source_enforces_diversity(self):
        evidence = [
            {"rank": 1, "source_type": "spec", "ref_id": "s1", "content": "clock rollback power restoration"},
            {"rank": 2, "source_type": "spec", "ref_id": "s2", "content": "clock rollback after power restoration"},
            {"rank": 3, "source_type": "jira", "ref_id": "j1", "content": "clock rollback incident"},
        ]
        result = self._run(evidence, top_k=3, max_per_source=1)
        self.assertEqual(len(result["results"]), 2)
        self.assertEqual({item["source_type"] for item in result["results"]}, {"spec", "jira"})

    def test_min_score_filters_weak_candidates(self):
        evidence = [
            {"source_type": "spec", "ref_id": "good", "content": "clock rollback after power restoration"},
            {"source_type": "spec", "ref_id": "bad", "content": "unrelated tariff table"},
        ]
        result = self._run(evidence, min_score=0.3, top_k=5)
        self.assertEqual([item["ref_id"] for item in result["results"]], ["good"])
        self.assertGreaterEqual(result["diagnostics"]["below_threshold"], 1)

    def test_cross_encoder_mode_with_injected_model(self):
        evidence = [
            {"source_type": "spec", "ref_id": "fw", "content": "firmware verification failure"},
            {"source_type": "jira", "ref_id": "clock", "content": "clock rollback was observed"},
        ]
        result = self._run(
            evidence,
            rerank_mode="cross_encoder",
            cross_encoder_model="fake",
            cross_encoder_factory=lambda _: FakeCrossEncoder(),
            top_k=2,
        )
        self.assertEqual(result["results"][0]["ref_id"], "clock")
        self.assertIn("cross_encoder_raw_score", result["results"][0]["score_components"])

    def test_hybrid_mode_combines_lexical_and_cross_encoder(self):
        evidence = [
            {"rank": 1, "source_type": "spec", "ref_id": "fw", "content": "firmware verification failure"},
            {"rank": 2, "source_type": "jira", "ref_id": "clock", "content": "clock rollback after power restoration"},
        ]
        result = self._run(
            evidence,
            rerank_mode="hybrid",
            cross_encoder_model="fake",
            cross_encoder_factory=lambda _: FakeCrossEncoder(),
            top_k=2,
        )
        self.assertEqual(result["effective_mode"], "hybrid")
        self.assertEqual(result["results"][0]["ref_id"], "clock")

    def test_auto_falls_back_to_lexical_without_model(self):
        result = self._run([
            {"source_type": "spec", "ref_id": "s", "content": "clock rollback"}
        ], rerank_mode="auto")
        self.assertEqual(result["effective_mode"], "lexical")
        self.assertTrue(result["warnings"])

    def test_multiple_json_input_shapes(self):
        p1 = self.root / "faiss.json"
        p2 = self.root / "expand.json"
        p1.write_text(json.dumps({"results": [{"source_type": "spec", "ref_id": "s", "content": "clock rollback"}]}), encoding="utf-8")
        p2.write_text(json.dumps({"items": [{"source_type": "jira", "ref_id": "j", "expanded_content": "power restoration incident"}]}), encoding="utf-8")
        result = rerank_evidence(
            analysis_id="files_run",
            query="clock rollback power restoration",
            evidence_files=[p1, p2],
            output_root=self.output_root,
            top_k=2,
        )
        self.assertEqual(result["diagnostics"]["raw_candidate_count"], 2)
        self.assertEqual(len(result["results"]), 2)

    def test_overwrite_protection(self):
        evidence = [{"source_type": "spec", "ref_id": "s", "content": "clock rollback"}]
        first = self._run(evidence)
        self.assertTrue(Path(first["output_file"]).exists())
        with self.assertRaises(FileExistsError):
            self._run(evidence)
        second = self._run(evidence, overwrite=True)
        self.assertEqual(first["output_file"], second["output_file"])

    def test_path_traversal_analysis_id_is_rejected(self):
        with self.assertRaises(ValueError):
            self._run([{"content": "x"}], analysis_id="../run")

    def test_cli_module_and_direct_help(self):
        package_root = Path(__file__).resolve().parents[1]
        module = subprocess.run(
            [sys.executable, "-m", "meterwatch.knowledge.rerank.tool", "--help"],
            cwd=package_root, capture_output=True, text=True,
        )
        self.assertEqual(module.returncode, 0, module.stderr)
        direct = subprocess.run(
            [sys.executable, "-m", "meterwatch.knowledge.rerank", "--help"],
            cwd=package_root, capture_output=True, text=True,
        )
        self.assertEqual(direct.returncode, 0, direct.stderr)

    def test_cli_end_to_end(self):
        evidence_path = self.root / "retrieval.json"
        evidence_path.write_text(json.dumps({"results": [
            {"rank": 1, "source_type": "spec", "ref_id": "a", "content": "unrelated"},
            {"rank": 2, "source_type": "jira", "ref_id": "b", "content": "clock rollback after power restoration"},
        ]}), encoding="utf-8")
        package_root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable, "-m", "meterwatch.knowledge.rerank.tool", "run",
            "--analysis-id", "cli_run", "--query", "clock rollback power restoration",
            "--evidence-json", str(evidence_path), "--output-root", str(self.output_root),
        ]
        completed = subprocess.run(command, cwd=package_root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["results"][0]["ref_id"], "b")


if __name__ == "__main__":
    unittest.main()
