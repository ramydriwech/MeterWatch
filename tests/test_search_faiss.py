from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from meterwatch.knowledge.search_faiss.tool import search_faiss, validate_faiss_index
from meterwatch.knowledge.search_faiss.lexical_index import (
    create_lexical_index_payload,
    save_lexical_index,
)
from tests.shared_memory_snapshot import assert_external_journals_updated, seed_shared_memory, snapshot_shared_memory


class FakeDocument:
    def __init__(self, content: str, metadata: dict):
        self.page_content = content
        self.metadata = metadata


class FakeIndex:
    metric_type = 1  # FAISS L2


class FakeVectorStore:
    index = FakeIndex()

    def __init__(self, rows):
        self.rows = rows
        self.last_query = None
        self.last_k = None

    def similarity_search_with_score(self, query: str, k: int):
        self.last_query = query
        self.last_k = k
        return self.rows[:k]


class SearchFAISSTests(unittest.TestCase):
    def _make_index(
        self,
        root: Path,
        product: str = "volta",
        *,
        embedding_backend: str = "ollama",
        embedding_model: str = "nomic-embed-text:v1.5",
        embedding_host: str = "http://localhost:11434",
    ) -> Path:
        index_dir = root / "vector_db" / product
        index_dir.mkdir(parents=True)
        (index_dir / "index.faiss").write_bytes(b"FAISS")
        (index_dir / "index.pkl").write_bytes(b"PKL")
        (index_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "product": product,
                    "embedding": {
                        "backend": embedding_backend,
                        "model": embedding_model,
                        "host": embedding_host,
                        "base_url": (
                            embedding_host if "://" in embedding_host else f"http://{embedding_host}"
                        ),
                    },
                }
            ),
            encoding="utf-8",
        )
        return index_dir

    def _add_lexical_index(self, index_dir: Path, documents) -> dict:
        payload = create_lexical_index_payload(documents)
        save_lexical_index(payload, index_dir / "lexical_index.pkl")
        return payload

    def test_validate_index_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            self._make_index(root)
            report = validate_faiss_index(
                product="VOLTA",
                knowledge_base_root=root,
            )
            self.assertEqual(report["status"], "success", report)
            self.assertTrue(report["manifest_present"])
            self.assertEqual(
                report["embedding"]["model"],
                "nomic-embed-text:v1.5",
            )
            self.assertTrue(report["capabilities"]["semantic"]["available"])
            self.assertFalse(report["capabilities"]["lexical"]["available"])

    def test_validate_index_detects_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            index_dir = root / "vector_db" / "volta"
            index_dir.mkdir(parents=True)
            (index_dir / "index.faiss").write_bytes(b"FAISS")
            report = validate_faiss_index(
                product="volta",
                knowledge_base_root=root,
            )
            self.assertEqual(report["status"], "error")
            self.assertTrue(
                any("index.pkl" in error for error in report["errors"])
            )

    def test_search_filters_jira_deduplicates_and_saves(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "knowledge_base"
            index_dir = self._make_index(root)
            output_root = base / "processed"
            shared_memory_before = seed_shared_memory(output_root, "run_001")

            rows = [
                (
                    FakeDocument(
                        "Clock rollback rule",
                        {"source": "spec", "chunk_id": "spec-1", "spec_file": "clock.md"},
                    ),
                    0.10,
                ),
                (
                    FakeDocument(
                        "Clock rollback rule",
                        {"source": "spec", "chunk_id": "spec-1", "spec_file": "clock.md"},
                    ),
                    0.11,
                ),
                (
                    FakeDocument(
                        "Jira example",
                        {"source": "jira", "issue_key": "ABC-1"},
                    ),
                    0.12,
                ),
                (
                    FakeDocument(
                        "Event 158 details",
                        {"source": "event", "event_id": 158},
                    ),
                    0.20,
                ),
                (
                    FakeDocument(
                        "Power restoration section",
                        {"source": "spec", "chunk_id": "spec-2"},
                    ),
                    0.30,
                ),
            ]
            store = FakeVectorStore(rows)
            captured = {}

            def embedding_factory(**kwargs):
                captured["embedding"] = kwargs
                return SimpleNamespace()

            def loader(path, embeddings):
                captured["index_dir"] = path
                captured["embeddings"] = embeddings
                return store

            def bootstrap(hostname):
                captured["bootstrap"] = hostname

            report = search_faiss(
                analysis_id="run_001",
                product="VOLTA",
                query="clock rollback after power restoration",
                knowledge_base_root=root,
                output_root=output_root,
                top_k=3,
                overfetch_factor=3,
                vectorstore_loader=loader,
                embeddings_factory=embedding_factory,
                bootstrapper=bootstrap,
            )

            self.assertEqual(report["status"], "success", report)
            self.assertEqual(store.last_k, 9)
            self.assertEqual(captured["index_dir"], index_dir)
            self.assertNotIn("bootstrap", captured)
            self.assertEqual(report["counts"]["returned"], 3)
            self.assertEqual(report["counts"]["duplicates_removed"], 1)
            self.assertEqual(report["counts"]["filtered_out"], 1)
            self.assertEqual(
                [item["source_type"] for item in report["results"]],
                ["spec", "event", "spec"],
            )
            self.assertEqual(len({item["ref_id"] for item in report["results"]}), 3)
            output = Path(report["output_file"])
            self.assertTrue(output.is_file())
            saved = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(saved["search_id"], report["search_id"])
            assert_external_journals_updated(
                self, shared_memory_before, snapshot_shared_memory(output_root, "run_001")
            )


    def test_exact_search_scans_docstore_without_embedding_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "knowledge_base"
            self._make_index(root)
            output_root = base / "processed"

            documents = [
                FakeDocument(
                    "Firmware verification failed after restart",
                    {
                        "source": "event",
                        "event_id": 68,
                        "meter_type": "MX100",
                        "event_name": "FW_VERIFICATION_FAILED",
                    },
                ),
                FakeDocument(
                    "Generic firmware verification procedure",
                    {
                        "source": "spec",
                        "chunk_id": "spec-2",
                        "meter_type": "MX500",
                    },
                ),
                FakeDocument(
                    "Ticket with firmware verification failed",
                    {"source": "jira", "issue_key": "ABC-1"},
                ),
            ]

            def fail_embedding(**kwargs):
                raise AssertionError("Exact search must not create embeddings")

            def fail_bootstrap(hostname):
                raise AssertionError("Exact search must not bootstrap Ollama")

            report = search_faiss(
                analysis_id="run_exact",
                product="volta",
                query="FW_VERIFICATION_FAILED",
                search_mode="exact",
                knowledge_base_root=root,
                output_root=output_root,
                metadata_filters={"meter_type": "MX100"},
                document_loader=lambda _: documents,
                embeddings_factory=fail_embedding,
                bootstrapper=fail_bootstrap,
            )

            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["search_mode"], "exact")
            self.assertFalse(report["embedding"]["used"])
            self.assertEqual(report["counts"]["returned"], 1)
            self.assertEqual(report["results"][0]["source_type"], "event")
            self.assertEqual(report["results"][0]["metadata"]["event_id"], 68)
            self.assertGreater(report["results"][0]["exact_match_score"], 0)
            self.assertTrue(Path(report["output_file"]).is_file())


    def test_exact_search_reads_standard_index_pickle_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            index_dir = self._make_index(root)
            doc = SimpleNamespace(
                page_content="Disconnect control object 0-0:96.3.10.255",
                metadata={"source": "spec", "chunk_id": "disconnect-1"},
            )
            docstore = SimpleNamespace(_dict={"doc-1": doc})
            with (index_dir / "index.pkl").open("wb") as stream:
                pickle.dump((docstore, {0: "doc-1"}), stream)

            report = search_faiss(
                analysis_id="run_pickle",
                product="volta",
                query="0-0:96.3.10.255",
                search_mode="exact",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
            )
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["counts"]["returned"], 1)
            self.assertEqual(report["results"][0]["chunk_id"], "disconnect-1")

    def test_exact_search_can_match_numeric_code_in_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            self._make_index(root)
            documents = [
                FakeDocument(
                    "Critical meter event",
                    {"source": "event", "event_code": 68, "event_id": "evt-68"},
                ),
                FakeDocument(
                    "Event 680 is unrelated",
                    {"source": "event", "event_code": 680, "event_id": "evt-680"},
                ),
            ]
            report = search_faiss(
                analysis_id="run_code",
                product="volta",
                query="68",
                search_mode="exact",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
                document_loader=lambda _: documents,
            )
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["counts"]["returned"], 1)
            self.assertEqual(report["results"][0]["metadata"]["event_code"], 68)

    def test_semantic_metadata_filter_and_score_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            self._make_index(root)
            rows = [
                (FakeDocument("A", {"source": "spec", "meter_type": "MX500"}), 0.10),
                (FakeDocument("B", {"source": "spec", "meter_type": "MX100"}), 0.20),
                (FakeDocument("C", {"source": "spec", "meter_type": "MX100"}), 0.90),
            ]
            store = FakeVectorStore(rows)
            report = search_faiss(
                analysis_id="run_filter",
                product="volta",
                query="clock",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
                top_k=3,
                metadata_filters={"meter_type": "MX100"},
                max_distance=0.5,
                vectorstore_loader=lambda *_: store,
                embeddings_factory=lambda **_: SimpleNamespace(),
                bootstrapper=lambda *_: None,
            )
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["counts"]["returned"], 1)
            self.assertEqual(report["results"][0]["content"], "B")
            self.assertEqual(
                report["retrieval_diagnostics"]["filtered_metadata"], 1
            )
            self.assertEqual(
                report["retrieval_diagnostics"]["filtered_score_threshold"], 1
            )

    def test_embedding_model_mismatch_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            self._make_index(root)
            report = search_faiss(
                analysis_id="run_001",
                product="volta",
                query="test",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
                embedding_model="another/model",
                vectorstore_loader=lambda *_: None,
                embeddings_factory=lambda **_: None,
                bootstrapper=lambda *_: None,
            )
            self.assertEqual(report["status"], "error")
            self.assertEqual(report["error_type"], "ValueError")
            self.assertIn("differs from manifest", report["message"])

    def test_product_path_traversal_is_rejected(self) -> None:
        report = validate_faiss_index(
            product="../volta",
            knowledge_base_root="knowledge_base",
        )
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["error_type"], "ValueError")

    def test_lexical_mode_ranks_bm25_result_without_embeddings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            index_dir = self._make_index(root)
            documents = [
                {
                    "page_content": "The meter firmware verification process failed after restart",
                    "metadata": {"source": "spec", "chunk_id": "firmware-1", "meter_type": "MX100"},
                },
                {
                    "page_content": "Clock synchronization requirements",
                    "metadata": {"source": "spec", "chunk_id": "clock-1", "meter_type": "MX100"},
                },
            ]
            payload = self._add_lexical_index(index_dir, documents)

            def fail_embedding(**kwargs):
                raise AssertionError("Lexical mode must not create embeddings")

            report = search_faiss(
                analysis_id="run_lexical",
                product="volta",
                query="FW_VERIFICATION_FAILED restart",
                search_mode="lexical",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
                metadata_filters={"meter_type": "MX100"},
                lexical_index_loader=lambda _: payload,
                embeddings_factory=fail_embedding,
            )
            self.assertEqual(report["status"], "success", report)
            self.assertFalse(report["embedding"]["used"])
            self.assertEqual(report["results"][0]["chunk_id"], "firmware-1")
            self.assertEqual(report["results"][0]["score_kind"], "bm25")

    def test_hybrid_mode_uses_rrf_and_promotes_dual_path_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            index_dir = self._make_index(root)
            dual = {
                "page_content": "Firmware verification failed after restart",
                "metadata": {"source": "spec", "chunk_id": "dual-1"},
            }
            payload = self._add_lexical_index(index_dir, [dual])
            semantic_rows = [
                (FakeDocument("Semantically close but lexically unrelated", {"source": "spec", "chunk_id": "semantic-only"}), 0.10),
                (FakeDocument(dual["page_content"], dual["metadata"]), 0.20),
            ]
            store = FakeVectorStore(semantic_rows)
            report = search_faiss(
                analysis_id="run_hybrid",
                product="volta",
                query="firmware verification restart",
                search_mode="hybrid",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
                top_k=2,
                vectorstore_loader=lambda *_: store,
                embeddings_factory=lambda **_: SimpleNamespace(),
                bootstrapper=lambda *_: None,
                lexical_index_loader=lambda _: payload,
            )
            self.assertEqual(report["status"], "success", report)
            self.assertEqual(report["results"][0]["chunk_id"], "dual-1")
            self.assertEqual(report["results"][0]["score_kind"], "rrf")
            self.assertEqual(
                {path["mode"] for path in report["results"][0]["retrieval_paths"]},
                {"semantic", "lexical"},
            )

    def test_lexical_mode_is_unavailable_for_legacy_index(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "knowledge_base"
            self._make_index(root)
            report = search_faiss(
                analysis_id="legacy",
                product="volta",
                query="firmware",
                search_mode="lexical",
                knowledge_base_root=root,
                output_root=Path(tmp) / "processed",
            )
            self.assertEqual(report["status"], "unavailable")
            self.assertIn("rebuild", report["message"].lower())

    def test_direct_script_invocation_help(self) -> None:
        root = Path(__file__).resolve().parents[1]
        completed = subprocess.run(
            [sys.executable, "-m", "meterwatch.knowledge.search_faiss", "--help"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Search_FAISS", completed.stdout)


    def test_local_ollama_manifest_routes_without_sc_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "knowledge_base"
            self._make_index(
                root,
                embedding_backend="ollama",
                embedding_model="nomic-embed-text:v1.5",
                embedding_host="http://localhost:11434",
            )
            captured = {}
            store = FakeVectorStore([
                (FakeDocument("Clock rollback rule", {"source": "spec", "chunk_id": "s1"}), 0.1)
            ])

            def embedding_factory(**kwargs):
                captured.update(kwargs)
                return SimpleNamespace()

            def fail_bootstrap(hostname):
                raise AssertionError("Local Ollama must not call the SC TLS bootstrap")

            report = search_faiss(
                analysis_id="run_local",
                product="volta",
                query="clock rollback",
                knowledge_base_root=root,
                output_root=base / "processed",
                vectorstore_loader=lambda path, embeddings: store,
                embeddings_factory=embedding_factory,
                bootstrapper=fail_bootstrap,
            )

            self.assertEqual(report["status"], "success", report)
            self.assertEqual(captured["backend"], "ollama")
            self.assertEqual(captured["base_url"], "http://localhost:11434")
            self.assertEqual(captured["model"], "nomic-embed-text:v1.5")
            self.assertFalse(report["embedding"]["bootstrap_applied"])
            self.assertEqual(report["embedding"]["backend"], "ollama")



if __name__ == "__main__":
    unittest.main()
