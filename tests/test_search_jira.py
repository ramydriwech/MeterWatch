from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from meterwatch.knowledge.search_jira.tool import (
    load_jira_issues,
    search_jira,
    validate_jira_dataset,
)
from tests.shared_memory_snapshot import assert_external_journals_updated, seed_shared_memory, snapshot_shared_memory


class FakeSemanticModel:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False):
        rows = []
        for text in texts:
            value = str(text).lower()
            rows.append(
                [
                    float("clock" in value or "rollback" in value),
                    float("communication" in value),
                    float("firmware" in value),
                    0.1,
                ]
            )
        array = np.asarray(rows, dtype=np.float32)
        if normalize_embeddings:
            norms = np.linalg.norm(array, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            array = array / norms
        return array


class SearchJiraTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(__file__).resolve().parents[1]
        cls.raw = cls.root / "tests" / "fixtures" / "jira_raw.csv"
        cls.rag = cls.root / "tests" / "fixtures" / "jira_rag.csv"

    def test_validate_dataset_accepts_raw_and_rag_schemas(self) -> None:
        report = validate_jira_dataset(jira_csvs=[self.raw, self.rag])
        self.assertEqual(report["status"], "success", report)
        self.assertEqual(report["dataset"]["rows_loaded"], 6)
        self.assertEqual(report["dataset"]["duplicates_merged"], 1)
        self.assertEqual(report["dataset"]["unique_issues"], 5)
        self.assertGreaterEqual(report["dataset"]["issues_with_rag_text"], 2)

    def test_duplicate_issue_prefers_rag_text(self) -> None:
        issues, diagnostics = load_jira_issues(jira_csvs=[self.raw, self.rag])
        issue = next(item for item in issues if item.issue_key == "METERVOLTA-200")
        self.assertEqual(issue.body_source, "rag_text")
        self.assertIn("Resolution", issue.body)
        self.assertEqual(len(issue.source_files), 2)
        self.assertEqual(diagnostics["duplicates_merged"], 1)

    def test_exact_issue_key_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = search_jira(
                analysis_id="exact_key",
                query="METERVOLTA-200",
                jira_csvs=[self.raw, self.rag],
                output_root=tmp,
                search_mode="exact",
            )
            self.assertEqual(report["results"][0]["issue_key"], "METERVOLTA-200")
            self.assertEqual(report["results"][0]["score"], 1.0)
            self.assertIn("issue_key", report["results"][0]["matched_fields"])

    def test_exact_numeric_code_uses_boundaries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = search_jira(
                analysis_id="exact_code",
                query="68",
                jira_csvs=[self.raw],
                output_root=tmp,
                search_mode="exact",
                top_k=10,
            )
            keys = [item["issue_key"] for item in report["results"]]
            self.assertIn("METERVOLTA-68", keys)
            self.assertNotIn("METERVOLTA-680", keys)

    def test_text_search_ranks_relevant_issue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = search_jira(
                analysis_id="text_search",
                query="clock moved backward after power restoration",
                jira_csvs=[self.raw, self.rag],
                output_root=tmp,
                search_mode="text",
                top_k=3,
            )
            self.assertEqual(report["results"][0]["issue_key"], "METERVOLTA-200")
            self.assertEqual(report["results"][0]["score_kind"], "lexical_relevance")
            self.assertIn("score_components", report["results"][0])

    def test_metadata_filters_use_inferred_product_meter_and_priority(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = search_jira(
                analysis_id="filtered",
                query="power failure",
                jira_csvs=[self.raw, self.rag],
                output_root=tmp,
                search_mode="text",
                top_k=10,
                metadata_filters={
                    "product": "VOLTA",
                    "meter_type": "MX300",
                    "priority": "Medium",
                },
            )
            self.assertEqual([row["issue_key"] for row in report["results"]], ["METERVOLTA-300"])
            self.assertGreater(report["retrieval_diagnostics"]["metadata_filtered_out"], 0)

    def test_auto_mode_routes_technical_query_to_exact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = search_jira(
                analysis_id="auto",
                query="METERVOLTA-68",
                jira_csvs=[self.raw],
                output_root=tmp,
                search_mode="auto",
            )
            self.assertEqual(report["search_modes_executed"], ["exact"])
            self.assertEqual(report["results"][0]["issue_key"], "METERVOLTA-68")

    def test_semantic_search_supports_model_injection_and_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            kwargs = dict(
                analysis_id="semantic",
                query="backward clock",
                jira_csvs=[self.raw, self.rag],
                output_root=base / "processed",
                search_mode="semantic",
                semantic_model_path="fake-model",
                semantic_cache_root=base / "cache",
                semantic_model_factory=lambda _: FakeSemanticModel(),
                top_k=2,
            )
            first = search_jira(**kwargs)
            kwargs["analysis_id"] = "semantic_second"
            second = search_jira(**kwargs)
            self.assertEqual(first["results"][0]["issue_key"], "METERVOLTA-200")
            self.assertFalse(first["retrieval_diagnostics"]["search_attempts"][0]["cache_hit"])
            self.assertTrue(second["retrieval_diagnostics"]["search_attempts"][0]["cache_hit"])

    def test_semantic_dimension_mismatch_has_clear_error(self) -> None:
        class BrokenSemanticModel:
            calls = 0

            def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False):
                self.calls += 1
                if self.calls == 1:
                    return np.ones((len(texts), 384), dtype=np.float32)
                return np.zeros((len(texts), 0), dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "dimension mismatch"):
                search_jira(
                    analysis_id="semantic_bad_dimension",
                    query="backward clock",
                    jira_csvs=[self.raw],
                    output_root=Path(tmp) / "processed",
                    search_mode="semantic",
                    semantic_model_path="fake-model",
                    semantic_cache_root=Path(tmp) / "cache",
                    use_semantic_cache=False,
                    semantic_model_factory=lambda _: BrokenSemanticModel(),
                )

    def test_output_is_structured_and_read_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            shared_memory_before = seed_shared_memory(tmp, "saved")
            report = search_jira(
                analysis_id="saved",
                query="communication failure",
                jira_csvs=[self.raw],
                output_root=tmp,
                search_mode="text",
            )
            output = Path(report["output_file"])
            self.assertTrue(output.is_file())
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["tool"], "Search_Jira")
            self.assertEqual(saved["results"][0]["source_type"], "jira")
            self.assertNotIn("jira_base_url", json.dumps(saved).lower())
            assert_external_journals_updated(
                self, shared_memory_before, snapshot_shared_memory(tmp, "saved")
            )

    def test_direct_script_and_module_help(self) -> None:
        commands = [
            [sys.executable, "-m", "meterwatch.knowledge.search_jira.tool", "--help"],
            [sys.executable, "-m", "meterwatch.knowledge.search_jira", "--help"],
        ]
        for command in commands:
            completed = subprocess.run(
                command,
                cwd=self.root,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertIn("Search_Jira", completed.stdout)


if __name__ == "__main__":
    unittest.main()
