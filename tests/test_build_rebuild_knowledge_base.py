from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from meterwatch.knowledge.kb.build import build_rebuild_knowledge_base
from meterwatch.knowledge.kb.embeddings import LocalOllamaEmbeddings
from meterwatch.knowledge.kb.lexical_index import (
    bm25_scores,
    create_lexical_index_payload,
    save_lexical_index,
    tokenize_technical_text,
)


class BuildRebuildKnowledgeBaseTests(unittest.TestCase):
    def _write(self, path: Path, content: bytes = b"content") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    @staticmethod
    def _fake_converter(*, source_dir: Path, output_dir: Path) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "spec.md").write_text("# Specification\n\nValid rule text.", encoding="utf-8")
        return {
            "converted_count": 1,
            "converted": ["spec.md"],
            "failed_count": 0,
            "failed": [],
        }

    @staticmethod
    def _fake_index_builder(
        *,
        md_dir: Path,
        raw_dir: Path,
        output_dir: Path,
        ollama_host: str,
        embedding_model: str,
        embedding_backend: str = "ollama",
        embedding_timeout: float = 600.0,
        skip_bootstrap: bool = False,
    ) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "index.faiss").write_bytes(b"fake-faiss")
        (output_dir / "index.pkl").write_bytes(b"fake-pickle")
        payload = create_lexical_index_payload([
            {"page_content": "Valid rule text.", "metadata": {"source": "spec", "chunk_id": "spec-1"}}
        ])
        save_lexical_index(payload, output_dir / "lexical_index.pkl")
        return {
            "documents_indexed": 1,
            "vector_count": 1,
            "embedding": {
                "backend": embedding_backend,
                "model": embedding_model,
                "host": ollama_host,
                "base_url": (ollama_host if "://" in ollama_host else f"http://{ollama_host}"),
                "bootstrap_applied": False,
            },
            "lexical": {
                "algorithm": "bm25_okapi",
                "document_count": 1,
                "parameters": {"k1": 1.5, "b": 0.75},
            },
        }

    def test_technical_tokenizer_preserves_identifier_and_parts(self) -> None:
        tokens = tokenize_technical_text("FW_VERIFICATION_FAILED 0-0:96.3.10.255")
        self.assertIn("fw_verification_failed", tokens)
        self.assertIn("verification", tokens)
        self.assertIn("0-0:96.3.10.255", tokens)

    def test_bm25_payload_ranks_relevant_document(self) -> None:
        payload = create_lexical_index_payload([
            {"page_content": "Clock synchronization rules", "metadata": {}},
            {"page_content": "Firmware verification failed after restart", "metadata": {}},
        ])
        scores = bm25_scores(payload, "firmware verification restart")
        self.assertGreater(scores[1], scores[0])

    def test_auto_builds_missing_product_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write(root / "documents" / "volta" / "raw" / "spec.pdf")

            report = build_rebuild_knowledge_base(
                knowledge_base_root=root,
                products=["volta"],
                mode="auto",
                verify_existing_faiss=False,
                converter=self._fake_converter,
                index_builder=self._fake_index_builder,
            )

            self.assertTrue(report["success"])
            self.assertEqual(report["products"]["volta"]["selected_action"], "build")
            self.assertTrue((root / "documents" / "volta" / "md" / "spec.md").is_file())
            self.assertTrue((root / "vector_db" / "volta" / "index.faiss").is_file())
            self.assertTrue((root / "vector_db" / "volta" / "lexical_index.pkl").is_file())
            manifest = root / "vector_db" / "volta" / "manifest.json"
            self.assertTrue(manifest.is_file())
            import json
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema_version"], 2)
            self.assertTrue(payload["capabilities"]["lexical"])
            self.assertTrue(payload["capabilities"]["hybrid"])

    def test_auto_skips_ready_product(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write(root / "documents" / "volta" / "raw" / "spec.pdf")
            time.sleep(0.02)
            self._write(root / "vector_db" / "volta" / "index.faiss")
            self._write(root / "vector_db" / "volta" / "index.pkl")

            calls = {"converter": 0}

            def converter(**kwargs):
                calls["converter"] += 1
                return self._fake_converter(**kwargs)

            report = build_rebuild_knowledge_base(
                knowledge_base_root=root,
                products=["volta"],
                mode="auto",
                verify_existing_faiss=False,
                converter=converter,
                index_builder=self._fake_index_builder,
            )

            self.assertEqual(report["global_status"], "no_action_needed")
            self.assertEqual(report["products"]["volta"]["status"], "skipped")
            self.assertEqual(calls["converter"], 0)

    def test_rebuild_replaces_generated_data_but_preserves_raw(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_file = root / "documents" / "volta" / "raw" / "spec.pdf"
            self._write(raw_file, b"original-raw")
            self._write(root / "documents" / "volta" / "md" / "old.md", b"old")
            self._write(root / "vector_db" / "volta" / "index.faiss", b"old")
            self._write(root / "vector_db" / "volta" / "index.pkl", b"old")
            self._write(root / "vector_db" / "volta" / "lexical_index.pkl", b"old")

            report = build_rebuild_knowledge_base(
                knowledge_base_root=root,
                products=["volta"],
                mode="rebuild",
                verify_existing_faiss=False,
                converter=self._fake_converter,
                index_builder=self._fake_index_builder,
            )

            self.assertTrue(report["success"])
            self.assertEqual(raw_file.read_bytes(), b"original-raw")
            self.assertFalse((root / "documents" / "volta" / "md" / "old.md").exists())
            self.assertTrue((root / "documents" / "volta" / "md" / "spec.md").exists())

    def test_failed_conversion_keeps_previous_generated_data(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write(root / "documents" / "volta" / "raw" / "spec.pdf")
            old_md = root / "documents" / "volta" / "md" / "old.md"
            old_index = root / "vector_db" / "volta" / "index.faiss"
            old_pkl = root / "vector_db" / "volta" / "index.pkl"
            self._write(old_md, b"old-md")
            self._write(old_index, b"old-faiss")
            self._write(old_pkl, b"old-pkl")

            def failing_converter(**kwargs):
                return {
                    "converted_count": 0,
                    "failed_count": 1,
                    "failed": [{"source": "spec.pdf", "error": "failure"}],
                }

            report = build_rebuild_knowledge_base(
                knowledge_base_root=root,
                products=["volta"],
                mode="rebuild",
                verify_existing_faiss=False,
                converter=failing_converter,
                index_builder=self._fake_index_builder,
            )

            self.assertFalse(report["success"])
            self.assertEqual(report["products"]["volta"]["status"], "failed")
            self.assertEqual(old_md.read_bytes(), b"old-md")
            self.assertEqual(old_index.read_bytes(), b"old-faiss")
            self.assertEqual(old_pkl.read_bytes(), b"old-pkl")


    def test_local_ollama_http_adapter_supports_batch_and_query(self) -> None:
        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload
            def raise_for_status(self):
                return None
            def json(self):
                return self._payload

        class FakeClient:
            def __init__(self):
                self.calls = []
            def post(self, url, json):
                self.calls.append((url, json))
                inputs = json["input"]
                if isinstance(inputs, str):
                    inputs = [inputs]
                return FakeResponse({
                    "embeddings": [[float(len(text)), 1.0, 0.0] for text in inputs]
                })

        client = FakeClient()
        embeddings = LocalOllamaEmbeddings(
            base_url="http://localhost:11434",
            model="nomic-embed-text:v1.5",
            client=client,
        )
        docs = embeddings.embed_documents(["alpha", "beta"])
        query = embeddings.embed_query("gamma")
        self.assertEqual(len(docs), 2)
        self.assertEqual(len(query), 3)
        self.assertTrue(all(url.endswith("/api/embed") for url, _ in client.calls))

    def test_local_ollama_backend_is_written_to_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._write(root / "documents" / "volta" / "raw" / "spec.pdf")

            report = build_rebuild_knowledge_base(
                knowledge_base_root=root,
                products=["volta"],
                mode="build",
                embedding_backend="ollama",
                embedding_model="nomic-embed-text:v1.5",
                ollama_host="http://localhost:11434",
                verify_existing_faiss=False,
                converter=self._fake_converter,
                index_builder=self._fake_index_builder,
            )

            self.assertTrue(report["success"], report)
            import json
            manifest = json.loads(
                (root / "vector_db" / "volta" / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["embedding"]["backend"], "ollama")
            self.assertEqual(manifest["embedding"]["model"], "nomic-embed-text:v1.5")
            self.assertEqual(manifest["embedding"]["base_url"], "http://localhost:11434")



if __name__ == "__main__":
    unittest.main()
