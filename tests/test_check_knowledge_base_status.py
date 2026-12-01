from __future__ import annotations

import pickle
import tempfile
import time
import unittest
from pathlib import Path

from meterwatch.knowledge.kb.status import check_knowledge_base_status


class CheckKnowledgeBaseStatusTests(unittest.TestCase):
    def _touch(self, path: Path, content: bytes = b"x") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def test_missing_documents_blocks_system(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = check_knowledge_base_status(
                knowledge_base_root=tmp,
                products=["volta"],
                verify_faiss=False,
            )

            product = report["products"]["volta"]
            self.assertEqual(report["global_status"], "blocked")
            self.assertEqual(product["status"], "missing_documents_directory")
            self.assertEqual(product["recommended_action"], "fix_documents")

    def test_documents_without_index_require_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._touch(root / "documents" / "volta" / "raw" / "spec.pdf")

            report = check_knowledge_base_status(
                knowledge_base_root=root,
                products=["volta"],
                verify_faiss=False,
            )

            product = report["products"]["volta"]
            self.assertEqual(product["status"], "missing_index")
            self.assertEqual(product["recommended_action"], "build")

    def test_complete_recent_index_is_ready(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            doc = root / "documents" / "volta" / "raw" / "spec.pdf"
            self._touch(doc)

            time.sleep(0.02)
            self._touch(root / "vector_db" / "volta" / "index.faiss")
            self._touch(root / "vector_db" / "volta" / "index.pkl")

            report = check_knowledge_base_status(
                knowledge_base_root=root,
                products=["volta"],
                verify_faiss=False,
            )

            product = report["products"]["volta"]
            self.assertTrue(report["ready"])
            self.assertEqual(product["status"], "ready")
            self.assertEqual(product["recommended_action"], "none")

    def test_legacy_index_is_ready_but_has_limited_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._touch(root / "documents" / "volta" / "raw" / "spec.pdf")
            time.sleep(0.02)
            self._touch(root / "vector_db" / "volta" / "index.faiss")
            self._touch(root / "vector_db" / "volta" / "index.pkl")
            report = check_knowledge_base_status(
                knowledge_base_root=root, products=["volta"], verify_faiss=False
            )
            product = report["products"]["volta"]
            self.assertTrue(product["ready"])
            self.assertTrue(product["capabilities"]["semantic"]["available"])
            self.assertTrue(product["capabilities"]["exact"]["available"])
            self.assertFalse(product["capabilities"]["lexical"]["available"])
            self.assertFalse(product["capabilities"]["hybrid"]["available"])
            self.assertTrue(report["optional_actions"])

    def test_valid_lexical_index_enables_lexical_and_hybrid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._touch(root / "documents" / "volta" / "raw" / "spec.pdf")
            time.sleep(0.02)
            self._touch(root / "vector_db" / "volta" / "index.faiss")
            self._touch(root / "vector_db" / "volta" / "index.pkl")
            payload = {
                "schema_version": 1,
                "algorithm": "bm25_okapi",
                "parameters": {"k1": 1.5, "b": 0.75},
                "document_count": 1,
                "average_document_length": 2.0,
                "documents": [{"page_content": "clock rollback", "metadata": {}}],
                "document_lengths": [2],
                "document_frequencies": {"clock": 1, "rollback": 1},
                "term_frequencies": [{"clock": 1, "rollback": 1}],
            }
            lexical = root / "vector_db" / "volta" / "lexical_index.pkl"
            with lexical.open("wb") as stream:
                pickle.dump(payload, stream)
            report = check_knowledge_base_status(
                knowledge_base_root=root, products=["volta"], verify_faiss=False
            )
            product = report["products"]["volta"]
            self.assertTrue(product["capabilities"]["lexical"]["available"])
            self.assertTrue(product["capabilities"]["hybrid"]["available"])
            self.assertEqual(product["lexical_index"]["document_count"], 1)

    def test_invalid_lexical_index_does_not_break_core_readiness(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._touch(root / "documents" / "volta" / "raw" / "spec.pdf")
            time.sleep(0.02)
            self._touch(root / "vector_db" / "volta" / "index.faiss")
            self._touch(root / "vector_db" / "volta" / "index.pkl")
            self._touch(root / "vector_db" / "volta" / "lexical_index.pkl", b"invalid")
            report = check_knowledge_base_status(
                knowledge_base_root=root, products=["volta"], verify_faiss=False
            )
            product = report["products"]["volta"]
            self.assertTrue(product["ready"])
            self.assertFalse(product["capabilities"]["lexical"]["available"])
            self.assertIsNotNone(product["lexical_index"]["load_error"])

    def test_newer_document_requires_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            faiss_path = root / "vector_db" / "volta" / "index.faiss"
            pkl_path = root / "vector_db" / "volta" / "index.pkl"
            self._touch(faiss_path)
            self._touch(pkl_path)

            time.sleep(0.02)
            self._touch(root / "documents" / "volta" / "raw" / "spec.pdf")

            report = check_knowledge_base_status(
                knowledge_base_root=root,
                products=["volta"],
                verify_faiss=False,
            )

            product = report["products"]["volta"]
            self.assertEqual(product["status"], "stale_index")
            self.assertEqual(product["recommended_action"], "rebuild")


if __name__ == "__main__":
    unittest.main()
