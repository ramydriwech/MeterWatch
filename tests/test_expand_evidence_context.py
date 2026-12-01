from __future__ import annotations

import csv
import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from meterwatch.knowledge.expand_context.tool import expand_evidence_context
from tests.shared_memory_snapshot import assert_external_journals_updated, seed_shared_memory, snapshot_shared_memory


class ExpandEvidenceContextTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.kb_root = self.root / "knowledge_base"
        self.product_dir = self.kb_root / "vector_db" / "volta"
        self.product_dir.mkdir(parents=True)
        self.output_root = self.root / "data" / "processed"
        self.jira_dir = self.root / "data" / "jira_data"
        self.jira_dir.mkdir(parents=True)

    def tearDown(self):
        self.tmp.cleanup()

    def _write_lexical(self, documents):
        payload = {
            "schema_version": 1,
            "document_count": len(documents),
            "documents": documents,
        }
        with (self.product_dir / "lexical_index.pkl").open("wb") as stream:
            pickle.dump(payload, stream)

    def _run(self, evidence, **kwargs):
        return expand_evidence_context(
            analysis_id=kwargs.pop("analysis_id", "run_001"),
            product=kwargs.pop("product", "volta"),
            evidence=evidence,
            knowledge_base_root=self.kb_root,
            jira_data_dir=self.jira_dir,
            output_root=self.output_root,
            **kwargs,
        )

    def test_spec_expands_neighbor_chunks(self):
        shared_memory_before = seed_shared_memory(self.output_root, "run_001")
        docs = []
        for idx in range(4):
            docs.append({
                "page_content": f"chunk {idx}",
                "metadata": {
                    "source": "spec", "chunk_id": f"c{idx}", "spec_file": "clock.md",
                    "start_line": idx * 50 + 1, "end_line": idx * 50 + 60,
                },
            })
        self._write_lexical(docs)
        result = self._run([{"rank": 1, "source_type": "spec", "ref_id": "c2", "chunk_id": "c2", "content": "chunk 2", "metadata": {"source": "spec", "chunk_id": "c2", "spec_file": "clock.md"}}], before=1, after=1)
        item = result["items"][0]
        self.assertEqual(item["context_strategy"], "neighbor_chunks_from_lexical_index")
        self.assertEqual([d["relation"] for d in item["context_documents"]], ["before", "anchor", "after"])
        self.assertIn("chunk 1", item["expanded_content"])
        self.assertIn("chunk 3", item["expanded_content"])
        self.assertTrue(Path(result["output_path"]).is_file())
        assert_external_journals_updated(
            self, shared_memory_before, snapshot_shared_memory(self.output_root, "run_001")
        )

    def test_subchunks_of_anchor_are_kept_together(self):
        docs = [
            {"page_content": "part zero", "metadata": {"source": "spec", "chunk_id": "c1", "subchunk_id": "s0", "part_idx": 0, "spec_file": "a.md", "start_line": 1, "end_line": 60}},
            {"page_content": "part one", "metadata": {"source": "spec", "chunk_id": "c1", "subchunk_id": "s1", "part_idx": 1, "spec_file": "a.md", "start_line": 1, "end_line": 60}},
        ]
        self._write_lexical(docs)
        result = self._run([{"source_type": "spec", "ref_id": "c1", "content": "part one", "metadata": {"source": "spec", "chunk_id": "c1", "subchunk_id": "s1", "spec_file": "a.md"}}], before=0, after=0)
        self.assertEqual(result["items"][0]["context_document_count"], 2)
        self.assertIn("part zero", result["items"][0]["expanded_content"])
        self.assertIn("part one", result["items"][0]["expanded_content"])

    def test_rule_is_atomic(self):
        self._write_lexical([
            {"page_content": "RULE: counter shall be monotonic", "metadata": {"source": "rule", "rule_id": "r1", "rules_file": "rules.json"}},
            {"page_content": "RULE: unrelated", "metadata": {"source": "rule", "rule_id": "r2", "rules_file": "rules.json"}},
        ])
        result = self._run([{"source_type": "rule", "ref_id": "r1", "content": "RULE: counter shall be monotonic", "metadata": {"source": "rule", "rule_id": "r1"}}], before=2, after=2)
        item = result["items"][0]
        self.assertEqual(item["context_strategy"], "atomic_document_from_lexical_index")
        self.assertEqual(item["context_document_count"], 1)

    def test_markdown_line_fallback_without_lexical_index(self):
        md_dir = self.kb_root / "documents" / "volta" / "md"
        md_dir.mkdir(parents=True)
        lines = [f"line {i}" for i in range(1, 31)]
        (md_dir / "spec.md").write_text("\n".join(lines), encoding="utf-8")
        evidence = [{"source_type": "spec", "ref_id": "c1", "content": "line 11", "metadata": {"source": "spec", "chunk_id": "c1", "spec_file": "spec.md", "start_line": 11, "end_line": 20}}]
        result = self._run(evidence, before=1, after=1)
        item = result["items"][0]
        self.assertEqual(item["context_strategy"], "source_line_window_fallback")
        self.assertIn("line 1", item["expanded_content"])
        self.assertIn("line 30", item["expanded_content"])

    def test_jira_expands_truncated_result_to_full_issue(self):
        raw_path = self.jira_dir / "jira_raw.csv"
        rag_path = self.jira_dir / "jira_rag.csv"
        with raw_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["Issue key", "Summary", "Description"])
            writer.writeheader(); writer.writerow({"Issue key": "ABC-1", "Summary": "Clock problem", "Description": "short raw body"})
        with rag_path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["issue key", "summary", "RAG_TEXT"])
            writer.writeheader(); writer.writerow({"issue key": "ABC-1", "summary": "Clock problem", "RAG_TEXT": "full enriched jira context with resolution"})
        result = self._run([{"rank": 1, "source_type": "jira", "ref_id": "ABC-1", "issue_key": "ABC-1", "content": "[ABC-1] Clock…"}])
        item = result["items"][0]
        self.assertEqual(item["context_strategy"], "full_jira_issue_from_csv")
        self.assertIn("full enriched jira context", item["expanded_content"])
        self.assertEqual(item["context_documents"][0]["metadata"]["body_source"], "rag_text")

    def test_missing_anchor_falls_back_to_original_evidence(self):
        self._write_lexical([])
        result = self._run([{"source_type": "spec", "ref_id": "missing", "content": "original evidence"}])
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["items"][0]["context_strategy"], "original_evidence_only")
        self.assertIn("original evidence", result["items"][0]["expanded_content"])

    def test_product_path_traversal_is_rejected(self):
        with self.assertRaises(ValueError):
            self._run([], product="../volta")

    def test_overwrite_protection(self):
        evidence = [{"source_type": "unknown", "ref_id": "x", "content": "x"}]
        first = self._run(evidence)
        self.assertTrue(Path(first["output_path"]).exists())
        with self.assertRaises(FileExistsError):
            self._run(evidence)
        second = self._run(evidence, overwrite=True)
        self.assertEqual(first["output_path"], second["output_path"])

    def test_cli_module_and_direct_help(self):
        package_root = Path(__file__).resolve().parents[1]
        module = subprocess.run([sys.executable, "-m", "meterwatch.knowledge.expand_context.tool", "--help"], cwd=package_root, capture_output=True, text=True)
        self.assertEqual(module.returncode, 0, module.stderr)
        direct = subprocess.run([sys.executable, "-m", "meterwatch.knowledge.expand_context", "--help"], cwd=package_root, capture_output=True, text=True)
        self.assertEqual(direct.returncode, 0, direct.stderr)

    def test_cli_rank_selection(self):
        evidence_path = self.root / "retrieval.json"
        evidence_path.write_text(json.dumps({"results": [
            {"rank": 1, "source_type": "unknown", "ref_id": "a", "content": "A"},
            {"rank": 2, "source_type": "unknown", "ref_id": "b", "content": "B"},
        ]}), encoding="utf-8")
        package_root = Path(__file__).resolve().parents[1]
        command = [
            sys.executable, "-m", "meterwatch.knowledge.expand_context.tool", "run",
            "--analysis-id", "cli_run", "--product", "volta",
            "--evidence-json", str(evidence_path), "--rank", "2",
            "--knowledge-base-root", str(self.kb_root), "--jira-data-dir", str(self.jira_dir),
            "--output-root", str(self.output_root),
        ]
        completed = subprocess.run(command, cwd=package_root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(len(payload["items"]), 1)
        self.assertEqual(payload["items"][0]["ref_id"], "b")


if __name__ == "__main__":
    unittest.main()
