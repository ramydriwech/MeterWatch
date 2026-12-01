from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from meterwatch.knowledge.kb.embeddings import create_embeddings
from meterwatch.knowledge.kb.lexical_index import LEXICAL_INDEX_FILENAME, build_lexical_index

LOGGER = logging.getLogger("hybrid-kb")

MD_PATTERN = "*.md"
CHUNK_LINES = 60
CHUNK_OVERLAP = 10
MIN_CHUNK_CHARS = 200
MAX_EMBED_CHARS = 8000
SAFE_EMBED_CHARS = 6000
FAISS_BATCH_SIZE = 8

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)\s*$")


def _stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


@dataclass
class HeadingContext:
    levels: dict[int, str] = field(default_factory=dict)

    def update(self, level: int, title: str) -> None:
        self.levels[level] = title.strip()
        for current_level in list(self.levels):
            if current_level > level:
                del self.levels[current_level]

    def breadcrumb(self) -> str:
        return " > ".join(
            self.levels[level] for level in sorted(self.levels)
        )


def _chunk_markdown_file(
    path: Path,
    *,
    chunk_lines: int,
    overlap_lines: int,
    min_chunk_chars: int,
) -> list[dict[str, Any]]:
    lines = path.read_text(
        encoding="utf-8-sig", errors="replace"
    ).splitlines()
    if not lines:
        return []

    context = HeadingContext()
    breadcrumb_by_line: list[str] = []
    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            context.update(len(match.group(1)), match.group(2))
        breadcrumb_by_line.append(context.breadcrumb())

    chunk_lines = max(20, int(chunk_lines))
    overlap_lines = max(0, int(overlap_lines))
    if overlap_lines >= chunk_lines:
        overlap_lines = max(0, chunk_lines // 6)
    step = max(1, chunk_lines - overlap_lines)

    chunks: list[dict[str, Any]] = []
    start = 0
    while start < len(lines):
        end = min(len(lines), start + chunk_lines)
        text = "\n".join(lines[start:end]).strip()

        if len(text) < min_chunk_chars and end < len(lines):
            end = min(len(lines), end + chunk_lines // 2)
            text = "\n".join(lines[start:end]).strip()

        if len(text) >= min_chunk_chars:
            breadcrumbs = [value for value in breadcrumb_by_line[start:end] if value]
            breadcrumb = ""
            if breadcrumbs:
                breadcrumb = max(set(breadcrumbs), key=breadcrumbs.count)
            chunks.append(
                {
                    "chunk_id": _stable_hash(
                        f"spec\n{path}\n{start}-{end}\n{breadcrumb}\n{text[:200]}"
                    ),
                    "text": text,
                    "breadcrumb": breadcrumb,
                    "start_line": start + 1,
                    "end_line": end,
                }
            )

        if end >= len(lines):
            break
        start += step

    return chunks


def _markdown_documents(md_dir: Path):
    from langchain_core.documents import Document

    files = sorted(md_dir.rglob(MD_PATTERN))
    documents: list[Document] = []
    total_chunks = 0

    for path in files:
        chunks = _chunk_markdown_file(
            path,
            chunk_lines=CHUNK_LINES,
            overlap_lines=CHUNK_OVERLAP,
            min_chunk_chars=MIN_CHUNK_CHARS,
        )
        total_chunks += len(chunks)
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk["text"],
                    metadata={
                        "source": "spec",
                        "chunk_id": chunk["chunk_id"],
                        "spec_file": path.name,
                        "spec_path": str(path),
                        "breadcrumb": chunk["breadcrumb"],
                        "start_line": chunk["start_line"],
                        "end_line": chunk["end_line"],
                    },
                )
            )

    return documents, {
        "markdown_files": len(files),
        "spec_chunks": total_chunks,
        "spec_documents": len(documents),
    }


def _events_json_documents(path: Path):
    from langchain_core.documents import Document

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Events JSON must be an object of event lists.")

    documents: list[Document] = []
    for group_name, rows in data.items():
        if not isinstance(rows, list):
            continue
        for event in rows:
            if not isinstance(event, dict):
                continue
            event_id_raw = str(event.get("Event ID", "")).strip()
            event_name = str(event.get("Event Name", "")).strip()
            match = re.search(r"\d+", event_id_raw)
            if not match and not event_name:
                continue
            event_id = int(match.group(0)) if match else None
            description = str(event.get("Description", "")).strip()
            causes = str(event.get("Trigger & Possible causes", "")).strip()
            actions = str(event.get("Impact & Required Actions", "")).strip()
            content = (
                f"EVENT_ID: {event_id}\n"
                f"EVENT_NAME: {event_name}\n\n"
                f"DESCRIPTION:\n{description}\n\n"
                f"TRIGGER_POSSIBLE_CAUSES:\n{causes}\n\n"
                f"IMPACT_REQUIRED_ACTIONS:\n{actions}"
            ).strip()
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "event",
                        "event_ref": _stable_hash(
                            json.dumps(
                                {
                                    "event_id": event_id,
                                    "event_name": event_name,
                                    "group": group_name,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                        ),
                        "event_id": event_id,
                        "event_name": event_name,
                        "group": group_name,
                        "events_file": path.name,
                    },
                )
            )
    return documents


def _rules_json_documents(path: Path):
    from langchain_core.documents import Document

    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        for key in ("items", "data", "rules", "requirement"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise ValueError("Rules JSON must contain a list of rules.")

    documents: list[Document] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        rule = str(row.get("rule") or row.get("requirement") or "").strip()
        if not rule:
            continue
        citation = str(row.get("citation") or "").strip()
        document_name = str(
            row.get("document_name") or row.get("document") or ""
        ).strip()
        page = row.get("page")
        sheet = row.get("sheet_name") or row.get("sheet")
        content = f"RULE: {rule}"
        if citation:
            content += f"\nCITATION: {citation}"
        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": "rule",
                    "rule_id": _stable_hash(
                        json.dumps(
                            {
                                "document": document_name,
                                "page": page,
                                "sheet": sheet,
                                "head": rule[:120],
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    ),
                    "document_name": document_name,
                    "page": page,
                    "sheet_name": sheet,
                    "rules_file": path.name,
                },
            )
        )
    return documents


def _json_documents(raw_dir: Path):
    documents = []
    summary = {
        "json_files": 0,
        "rules_documents": 0,
        "events_documents": 0,
        "unsupported_json_files": [],
    }

    for path in sorted(raw_dir.rglob("*.json")):
        summary["json_files"] += 1
        loaded = False
        for source_type, loader in (
            ("rules", _rules_json_documents),
            ("events", _events_json_documents),
        ):
            try:
                loaded_documents = loader(path)
                if not loaded_documents:
                    continue
                documents.extend(loaded_documents)
                summary[f"{source_type}_documents"] += len(loaded_documents)
                loaded = True
                break
            except Exception:
                continue
        if not loaded:
            summary["unsupported_json_files"].append(str(path.relative_to(raw_dir)))

    return documents, summary


def _split_for_embedding(text: str, max_chars: int) -> list[str]:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return [text]

    parts: list[str] = []
    buffer: list[str] = []
    size = 0
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(paragraph) > max_chars:
            parts.extend(
                paragraph[index : index + max_chars]
                for index in range(0, len(paragraph), max_chars)
            )
            continue
        if size + len(paragraph) + 2 > max_chars and buffer:
            parts.append("\n\n".join(buffer).strip())
            buffer = [paragraph]
            size = len(paragraph)
        else:
            buffer.append(paragraph)
            size += len(paragraph) + 2
    if buffer:
        parts.append("\n\n".join(buffer).strip())
    return [part for part in parts if part]


def _prepare_documents(documents):
    from langchain_core.documents import Document

    prepared = []
    for document in documents:
        text = document.page_content or ""
        metadata = dict(document.metadata or {})
        if len(text) <= MAX_EMBED_CHARS:
            prepared.append(document)
            continue
        pieces = _split_for_embedding(text, MAX_EMBED_CHARS)
        for index, piece in enumerate(pieces):
            part_metadata = dict(metadata)
            part_metadata["part_idx"] = index
            part_metadata["part_total"] = len(pieces)
            part_metadata["subchunk_id"] = _stable_hash(
                f"{metadata.get('source')}\n"
                f"{metadata.get('chunk_id') or metadata.get('rule_id') or metadata.get('event_ref')}\n"
                f"{index}\n{piece[:120]}"
            )
            prepared.append(
                Document(
                    page_content=piece.strip()[:SAFE_EMBED_CHARS],
                    metadata=part_metadata,
                )
            )
    return prepared


def _build_faiss(documents, embeddings):
    from langchain_community.vectorstores import FAISS

    vector_store = None
    for index in range(0, len(documents), FAISS_BATCH_SIZE):
        batch = documents[index : index + FAISS_BATCH_SIZE]
        if not batch:
            continue
        if vector_store is None:
            vector_store = FAISS.from_documents(batch, embeddings)
        else:
            vector_store.add_documents(batch)
    if vector_store is None:
        raise RuntimeError("No valid documents were available to build FAISS.")
    return vector_store


def build_product_faiss_index(
    *,
    md_dir: str | Path,
    raw_dir: str | Path,
    output_dir: str | Path,
    ollama_host: str,
    embedding_model: str,
    embedding_backend: str = "ollama",
    embedding_timeout: float = 600.0,
    skip_bootstrap: bool = False,
) -> dict[str, Any]:
    """Build a product-only index from Markdown plus product JSON.

    Jira is deliberately excluded. It will be queried by the separate
    Search_Jira tool.
    """
    markdown_root = Path(md_dir).expanduser().resolve()
    raw_root = Path(raw_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    embeddings, embedding_info = create_embeddings(
        backend=embedding_backend,
        endpoint=ollama_host,
        model=embedding_model,
        timeout=float(embedding_timeout),
        skip_bootstrap=bool(skip_bootstrap),
    )

    markdown_documents, markdown_summary = _markdown_documents(markdown_root)
    json_documents, json_summary = _json_documents(raw_root)
    documents = markdown_documents + json_documents
    if not documents:
        raise RuntimeError(
            "No indexable Markdown, rules JSON, or events JSON were found."
        )

    prepared = _prepare_documents(documents)
    vector_store = _build_faiss(prepared, embeddings)
    vector_store.save_local(str(output_root))
    lexical_summary = build_lexical_index(
        prepared, output_root / LEXICAL_INDEX_FILENAME
    )

    vector_count = None
    index_object = getattr(vector_store, "index", None)
    if index_object is not None and hasattr(index_object, "ntotal"):
        vector_count = int(index_object.ntotal)

    return {
        "markdown": markdown_summary,
        "json": json_summary,
        "documents_before_long_text_split": len(documents),
        "documents_indexed": len(prepared),
        "vector_count": vector_count,
        "lexical": lexical_summary,
        "embedding": embedding_info,
        "embedding_backend": embedding_info["backend"],
        "embedding_model": embedding_model,
        "ollama_host": ollama_host,
        "output_directory": str(output_root),
        "jira_included": False,
    }
