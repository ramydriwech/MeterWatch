from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pickle
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from meterwatch.knowledge.expand_context.config import (
    DEFAULT_AFTER,
    DEFAULT_BEFORE,
    DEFAULT_JIRA_DATA_DIR,
    DEFAULT_KNOWLEDGE_BASE_ROOT,
    DEFAULT_MAX_EXPANDED_CHARS,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_TOP_N,
    LEXICAL_INDEX_FILE,
)

from meterwatch.memory.analysis_state.external_journal import journaled_tool

TOOL_NAME = "Expand_Evidence_Context"
_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
_COLUMN_NORMALIZE_RE = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class LocalDocument:
    content: str
    metadata: dict[str, Any]
    ordinal: int


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _stable_hash(value: str, length: int = 20) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _safe_slug(value: str, field_name: str) -> str:
    text = str(value or "").strip()
    if not _SAFE_SLUG_RE.fullmatch(text) or text in {".", ".."}:
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return text


def _resolve_root(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _product_dir(root: Path, product: str) -> Path:
    safe_product = _safe_slug(product.lower(), "product")
    candidate = (root / "vector_db" / safe_product).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Resolved product path escapes the knowledge-base root") from exc
    return candidate


def _read_json(path: str | Path) -> Any:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _write_json(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace it.")
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(_json_safe(payload), stream, ensure_ascii=False, indent=2)
    temp.replace(path)


def _as_evidence_list(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, Mapping):
        for key in ("results", "evidence", "evidences", "items"):
            if isinstance(payload.get(key), list):
                rows = payload[key]
                break
        else:
            rows = [payload]
    else:
        raise ValueError("Evidence payload must be an object or a list of objects")
    return [dict(row) for row in rows if isinstance(row, Mapping)]


def _select_evidence(
    rows: Sequence[dict[str, Any]],
    *,
    ranks: Sequence[int] | None,
    top_n: int | None,
) -> list[dict[str, Any]]:
    if ranks:
        wanted = {int(rank) for rank in ranks}
        selected = [row for row in rows if int(row.get("rank") or -1) in wanted]
    else:
        selected = list(rows)
    if top_n is not None:
        selected = selected[: max(0, int(top_n))]
    return selected


def _source_type(evidence: Mapping[str, Any]) -> str:
    metadata = evidence.get("metadata") if isinstance(evidence.get("metadata"), Mapping) else {}
    raw = evidence.get("source_type") or metadata.get("source") or metadata.get("source_type") or "unknown"
    return str(raw).strip().lower() or "unknown"


def _source_file(metadata: Mapping[str, Any], evidence: Mapping[str, Any] | None = None) -> str | None:
    if evidence:
        value = evidence.get("source_file")
        if value:
            return Path(str(value)).name
    for key in (
        "spec_file", "source_file", "file", "filename", "events_file", "rules_file",
        "document_name", "spec_path", "path",
    ):
        value = metadata.get(key)
        if value:
            return Path(str(value)).name
    return None


def _document_ids(metadata: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in (
        "subchunk_id", "chunk_id", "rule_id", "event_ref", "issue_key", "ref_id", "id",
    ):
        value = metadata.get(key)
        if value is not None and str(value).strip():
            ids.add(str(value).strip())
    return ids


def _evidence_ids(evidence: Mapping[str, Any]) -> set[str]:
    ids: set[str] = set()
    for key in ("ref_id", "chunk_id", "subchunk_id", "issue_key"):
        value = evidence.get(key)
        if value is not None and str(value).strip():
            ids.add(str(value).strip())
    metadata = evidence.get("metadata")
    if isinstance(metadata, Mapping):
        ids.update(_document_ids(metadata))
    return ids


def _load_lexical_documents(product_dir: Path) -> tuple[list[LocalDocument], dict[str, Any]]:
    path = (product_dir / LEXICAL_INDEX_FILE).resolve()
    try:
        path.relative_to(product_dir.resolve())
    except ValueError as exc:
        raise ValueError("Lexical index path escapes the product directory") from exc
    if not path.is_file():
        return [], {"available": False, "path": str(path), "reason": "lexical_index_missing"}
    with path.open("rb") as stream:
        payload = pickle.load(stream)  # trusted project-generated local KB file only
    if not isinstance(payload, Mapping) or not isinstance(payload.get("documents"), list):
        raise ValueError("Invalid lexical_index.pkl: missing documents list")
    expected = int(payload.get("document_count") or len(payload["documents"]))
    if expected != len(payload["documents"]):
        raise ValueError("Invalid lexical_index.pkl: document_count mismatch")
    documents: list[LocalDocument] = []
    for ordinal, raw in enumerate(payload["documents"]):
        if not isinstance(raw, Mapping):
            continue
        content = str(raw.get("page_content") or raw.get("content") or "")
        metadata_raw = raw.get("metadata") or {}
        metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
        documents.append(LocalDocument(content=content, metadata=metadata, ordinal=ordinal))
    return documents, {
        "available": True,
        "path": str(path),
        "document_count": len(documents),
        "schema_version": payload.get("schema_version"),
    }


def _candidate_score(document: LocalDocument, evidence: Mapping[str, Any]) -> int:
    metadata = document.metadata
    evidence_meta = evidence.get("metadata") if isinstance(evidence.get("metadata"), Mapping) else {}
    score = 0
    evidence_subchunk = str(evidence_meta.get("subchunk_id") or evidence.get("subchunk_id") or "")
    if evidence_subchunk and metadata.get("subchunk_id") == evidence_subchunk:
        score += 1000
    overlap = _document_ids(metadata).intersection(_evidence_ids(evidence))
    score += 100 * len(overlap)
    evidence_file = _source_file(evidence_meta, evidence)
    document_file = _source_file(metadata)
    if evidence_file and document_file and evidence_file == document_file:
        score += 20
    content = str(evidence.get("content") or "").strip()
    if content:
        if content == document.content.strip():
            score += 500
        elif content[:240] and content[:240] in document.content:
            score += 40
    return score


def _find_anchor(documents: Sequence[LocalDocument], evidence: Mapping[str, Any]) -> LocalDocument | None:
    candidates = [( _candidate_score(doc, evidence), doc) for doc in documents]
    candidates = [item for item in candidates if item[0] > 0]
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], item[1].ordinal))
    return candidates[0][1]


def _group_key(document: LocalDocument) -> tuple[str, str]:
    metadata = document.metadata
    file_name = _source_file(metadata) or ""
    identity = (
        metadata.get("chunk_id")
        or metadata.get("rule_id")
        or metadata.get("event_ref")
        or metadata.get("subchunk_id")
        or f"ordinal:{document.ordinal}"
    )
    return file_name, str(identity)


def _sort_key(document: LocalDocument) -> tuple[int, int, int]:
    metadata = document.metadata
    try:
        start_line = int(metadata.get("start_line"))
    except (TypeError, ValueError):
        start_line = 10**12
    try:
        part_idx = int(metadata.get("part_idx"))
    except (TypeError, ValueError):
        part_idx = 0
    return start_line, part_idx, document.ordinal


def _context_document_payload(document: LocalDocument, relation: str) -> dict[str, Any]:
    metadata = document.metadata
    source = str(metadata.get("source") or metadata.get("source_type") or "unknown").lower()
    ref_id = next(iter(_document_ids(metadata)), _stable_hash(document.content, 24))
    return {
        "relation": relation,
        "source_type": source,
        "ref_id": ref_id,
        "source_file": _source_file(metadata),
        "chunk_id": metadata.get("chunk_id"),
        "subchunk_id": metadata.get("subchunk_id"),
        "start_line": metadata.get("start_line"),
        "end_line": metadata.get("end_line"),
        "part_idx": metadata.get("part_idx"),
        "content": document.content,
        "metadata": _json_safe(metadata),
    }


def _expand_from_lexical(
    evidence: Mapping[str, Any],
    documents: Sequence[LocalDocument],
    before: int,
    after: int,
) -> dict[str, Any] | None:
    anchor = _find_anchor(documents, evidence)
    if anchor is None:
        return None
    source = _source_type(evidence)
    if source != "spec":
        same_group = [doc for doc in documents if _group_key(doc) == _group_key(anchor)]
        same_group.sort(key=_sort_key)
        context_docs = [_context_document_payload(doc, "anchor") for doc in same_group]
        return {
            "context_strategy": "atomic_document_from_lexical_index",
            "context_documents": context_docs,
            "anchor_found": True,
        }

    anchor_file = _source_file(anchor.metadata)
    same_file = [doc for doc in documents if _source_file(doc.metadata) == anchor_file and str(doc.metadata.get("source") or "").lower() == "spec"]
    same_file.sort(key=_sort_key)
    grouped: list[tuple[tuple[str, str], list[LocalDocument]]] = []
    for doc in same_file:
        key = _group_key(doc)
        if grouped and grouped[-1][0] == key:
            grouped[-1][1].append(doc)
        else:
            grouped.append((key, [doc]))
    anchor_key = _group_key(anchor)
    anchor_group_index = next((idx for idx, (key, _) in enumerate(grouped) if key == anchor_key), None)
    if anchor_group_index is None:
        return None
    first = max(0, anchor_group_index - max(0, before))
    last = min(len(grouped), anchor_group_index + max(0, after) + 1)
    context_docs: list[dict[str, Any]] = []
    for group_index in range(first, last):
        relation = "anchor" if group_index == anchor_group_index else ("before" if group_index < anchor_group_index else "after")
        for doc in grouped[group_index][1]:
            context_docs.append(_context_document_payload(doc, relation))
    return {
        "context_strategy": "neighbor_chunks_from_lexical_index",
        "context_documents": context_docs,
        "anchor_found": True,
        "available_group_count": len(grouped),
        "anchor_group_index": anchor_group_index,
    }


def _find_markdown_source(kb_root: Path, product: str, evidence: Mapping[str, Any]) -> Path | None:
    metadata = evidence.get("metadata") if isinstance(evidence.get("metadata"), Mapping) else {}
    source_file = _source_file(metadata, evidence)
    if not source_file:
        return None
    md_root = (kb_root / "documents" / product.lower() / "md").resolve()
    if not md_root.exists():
        return None
    matches = [path for path in md_root.rglob(source_file) if path.is_file()]
    return sorted(matches)[0] if matches else None


def _expand_from_markdown_lines(
    evidence: Mapping[str, Any],
    kb_root: Path,
    product: str,
    before: int,
    after: int,
) -> dict[str, Any] | None:
    metadata = evidence.get("metadata") if isinstance(evidence.get("metadata"), Mapping) else {}
    try:
        start_line = int(metadata.get("start_line"))
        end_line = int(metadata.get("end_line"))
    except (TypeError, ValueError):
        return None
    path = _find_markdown_source(kb_root, product, evidence)
    if path is None:
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    chunk_height = max(1, end_line - start_line + 1)
    expanded_start = max(1, start_line - max(0, before) * chunk_height)
    expanded_end = min(len(lines), end_line + max(0, after) * chunk_height)
    content = "\n".join(lines[expanded_start - 1 : expanded_end])
    return {
        "context_strategy": "source_line_window_fallback",
        "context_documents": [
            {
                "relation": "expanded_window",
                "source_type": "spec",
                "ref_id": str(evidence.get("ref_id") or evidence.get("chunk_id") or _stable_hash(content, 24)),
                "source_file": path.name,
                "chunk_id": evidence.get("chunk_id") or metadata.get("chunk_id"),
                "start_line": expanded_start,
                "end_line": expanded_end,
                "content": content,
                "metadata": {
                    **_json_safe(metadata),
                    "expanded_start_line": expanded_start,
                    "expanded_end_line": expanded_end,
                },
            }
        ],
        "anchor_found": True,
    }


def _canonical_column(name: str) -> str:
    normalized = _COLUMN_NORMALIZE_RE.sub("_", str(name or "").strip().lower()).strip("_")
    aliases = {
        "issue_key": "issue_key", "key": "issue_key", "issue": "issue_key",
        "issue_id": "issue_id", "id": "issue_id",
        "summary": "summary", "title": "summary",
        "rag_text": "rag_text", "ragtext": "rag_text",
        "description": "description", "body": "description",
    }
    return aliases.get(normalized, normalized)


def _read_csv_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        reader = csv.DictReader(stream)
        for raw in reader:
            row: dict[str, str] = {}
            for key, value in (raw or {}).items():
                row[_canonical_column(key)] = str(value or "").strip()
            yield row


def _discover_jira_csvs(jira_data_dir: Path, explicit: Sequence[str | Path] | None) -> list[Path]:
    if explicit:
        paths = [Path(value).expanduser().resolve() for value in explicit]
    elif jira_data_dir.exists():
        paths = sorted(path.resolve() for path in jira_data_dir.glob("*.csv") if path.is_file())
    else:
        paths = []
    return [path for path in paths if path.is_file()]


def _load_jira_issue(issue_key: str, csv_paths: Sequence[Path]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    target = issue_key.strip().lower()
    matches: list[dict[str, Any]] = []
    rows_scanned = 0
    for path in csv_paths:
        for row in _read_csv_rows(path):
            rows_scanned += 1
            if row.get("issue_key", "").lower() != target:
                continue
            rag_text = row.get("rag_text", "")
            description = row.get("description", "")
            body = rag_text or description
            matches.append({
                "issue_key": row.get("issue_key", issue_key),
                "issue_id": row.get("issue_id", ""),
                "summary": row.get("summary", ""),
                "body": body,
                "body_source": "rag_text" if rag_text else "description",
                "source_file": path.name,
                "raw_metadata": row,
            })
    if not matches:
        return None, {"rows_scanned": rows_scanned, "csv_files": [str(path) for path in csv_paths]}
    matches.sort(key=lambda row: (row["body_source"] != "rag_text", -len(row["body"])))
    best = dict(matches[0])
    best["source_files"] = sorted({row["source_file"] for row in matches})
    return best, {
        "rows_scanned": rows_scanned,
        "csv_files": [str(path) for path in csv_paths],
        "duplicate_rows_found": len(matches),
    }


def _expand_jira(
    evidence: Mapping[str, Any],
    jira_data_dir: Path,
    jira_csvs: Sequence[str | Path] | None,
) -> dict[str, Any] | None:
    issue_key = str(evidence.get("issue_key") or evidence.get("ref_id") or "").strip()
    if not issue_key:
        return None
    paths = _discover_jira_csvs(jira_data_dir, jira_csvs)
    issue, diagnostics = _load_jira_issue(issue_key, paths)
    if issue is None:
        return None
    content = f"[{issue['issue_key']}] {issue['summary']}\n\n{issue['body']}".strip()
    return {
        "context_strategy": "full_jira_issue_from_csv",
        "context_documents": [
            {
                "relation": "anchor",
                "source_type": "jira",
                "ref_id": issue["issue_key"],
                "issue_key": issue["issue_key"],
                "source_file": issue["source_files"],
                "content": content,
                "metadata": {
                    "issue_id": issue["issue_id"] or None,
                    "summary": issue["summary"],
                    "body_source": issue["body_source"],
                    "source_files": issue["source_files"],
                    **_json_safe(issue["raw_metadata"]),
                },
            }
        ],
        "anchor_found": True,
        "jira_diagnostics": diagnostics,
    }


def _compose_expanded_content(context_documents: Sequence[Mapping[str, Any]], max_chars: int) -> tuple[str, bool]:
    blocks: list[str] = []
    for doc in context_documents:
        relation = str(doc.get("relation") or "context").upper()
        source_file = doc.get("source_file")
        lines = ""
        if doc.get("start_line") is not None or doc.get("end_line") is not None:
            lines = f" lines={doc.get('start_line')}-{doc.get('end_line')}"
        header = f"--- {relation} | {source_file or doc.get('ref_id')}{lines} ---"
        blocks.append(f"{header}\n{str(doc.get('content') or '').strip()}".strip())
    full = "\n\n".join(blocks).strip()
    truncated = len(full) > max_chars
    if truncated:
        full = full[: max(0, max_chars - 1)] + "…"
    return full, truncated


def _fallback_anchor(evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "context_strategy": "original_evidence_only",
        "context_documents": [
            {
                "relation": "anchor",
                "source_type": _source_type(evidence),
                "ref_id": evidence.get("ref_id") or evidence.get("issue_key"),
                "source_file": evidence.get("source_file"),
                "chunk_id": evidence.get("chunk_id"),
                "content": str(evidence.get("content") or ""),
                "metadata": _json_safe(evidence.get("metadata") or {}),
            }
        ],
        "anchor_found": False,
    }


@journaled_tool(
    TOOL_NAME,
    input_fields=("analysis_id", "product", "before", "after"),
)
def expand_evidence_context(
    *,
    analysis_id: str,
    product: str,
    evidence: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    knowledge_base_root: str | Path = DEFAULT_KNOWLEDGE_BASE_ROOT,
    jira_data_dir: str | Path = DEFAULT_JIRA_DATA_DIR,
    jira_csvs: Sequence[str | Path] | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_path: str | Path | None = None,
    before: int = DEFAULT_BEFORE,
    after: int = DEFAULT_AFTER,
    max_expanded_chars: int = DEFAULT_MAX_EXPANDED_CHARS,
    overwrite: bool = False,
) -> dict[str, Any]:
    safe_analysis_id = _safe_slug(analysis_id, "analysis_id")
    safe_product = _safe_slug(product.lower(), "product")
    before = max(0, int(before))
    after = max(0, int(after))
    max_expanded_chars = max(500, int(max_expanded_chars))
    kb_root = _resolve_root(knowledge_base_root)
    jira_root = _resolve_root(jira_data_dir)
    product_dir = _product_dir(kb_root, safe_product)

    evidence_rows = _as_evidence_list(evidence)
    lexical_docs: list[LocalDocument] = []
    lexical_diagnostics: dict[str, Any]
    try:
        lexical_docs, lexical_diagnostics = _load_lexical_documents(product_dir)
    except Exception as exc:
        lexical_diagnostics = {"available": False, "reason": "lexical_index_invalid", "error": str(exc)}

    items: list[dict[str, Any]] = []
    expanded_count = 0
    for index, raw_evidence in enumerate(evidence_rows, start=1):
        evidence_row = dict(raw_evidence)
        source = _source_type(evidence_row)
        expansion: dict[str, Any] | None = None
        if source == "jira":
            expansion = _expand_jira(evidence_row, jira_root, jira_csvs)
        elif lexical_docs:
            expansion = _expand_from_lexical(evidence_row, lexical_docs, before, after)
        if expansion is None and source == "spec":
            expansion = _expand_from_markdown_lines(evidence_row, kb_root, safe_product, before, after)
        if expansion is None:
            expansion = _fallback_anchor(evidence_row)

        context_documents = expansion.get("context_documents", [])
        expanded_content, content_truncated = _compose_expanded_content(context_documents, max_expanded_chars)
        anchor_found = bool(expansion.get("anchor_found"))
        if anchor_found:
            expanded_count += 1
        item = {
            "item_index": index,
            "status": "success" if anchor_found else "fallback",
            "source_type": source,
            "ref_id": evidence_row.get("ref_id") or evidence_row.get("issue_key") or evidence_row.get("chunk_id"),
            "original_rank": evidence_row.get("rank"),
            "original_score": evidence_row.get("score", evidence_row.get("raw_score")),
            "original_score_kind": evidence_row.get("score_kind"),
            "context_strategy": expansion.get("context_strategy"),
            "anchor_found": anchor_found,
            "context_document_count": len(context_documents),
            "context_documents": context_documents,
            "expanded_content": expanded_content,
            "expanded_content_truncated": content_truncated,
        }
        for key in ("available_group_count", "anchor_group_index", "jira_diagnostics"):
            if key in expansion:
                item[key] = expansion[key]
        items.append(item)

    identity_material = json.dumps(
        {
            "analysis_id": safe_analysis_id,
            "product": safe_product,
            "before": before,
            "after": after,
            "refs": [item.get("ref_id") for item in items],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    expansion_id = _stable_hash(identity_material, 16)
    status = "success" if expanded_count == len(items) else ("partial" if expanded_count else "fallback")
    payload: dict[str, Any] = {
        "status": status,
        "tool": TOOL_NAME,
        "analysis_id": safe_analysis_id,
        "product": safe_product,
        "expansion_id": expansion_id,
        "created_at": _utc_now(),
        "parameters": {
            "before": before,
            "after": after,
            "max_expanded_chars": max_expanded_chars,
            "knowledge_base_root": str(kb_root),
            "jira_data_dir": str(jira_root),
        },
        "diagnostics": {
            "requested_evidence_count": len(evidence_rows),
            "expanded_count": expanded_count,
            "fallback_count": len(evidence_rows) - expanded_count,
            "lexical_index": lexical_diagnostics,
        },
        "items": items,
    }

    if output_path is None:
        output = _resolve_root(output_root) / safe_analysis_id / "rag" / "retrieval" / f"context_expansion_{expansion_id}.json"
    else:
        output = Path(output_path).expanduser().resolve()
    _write_json(output, payload, overwrite=overwrite)
    payload["output_path"] = str(output)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Expand Search_FAISS or Search_Jira evidence with neighboring/full context."
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Expand evidence from a retrieval JSON payload.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--product", required=True)
    run.add_argument("--evidence-json", required=True, help="Search_FAISS/Search_Jira output or a list of evidence objects.")
    run.add_argument("--rank", action="append", type=int, default=[], help="Expand only a retrieval rank; repeat as needed.")
    run.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="Maximum selected evidence rows after rank filtering.")
    run.add_argument("--before", type=int, default=DEFAULT_BEFORE)
    run.add_argument("--after", type=int, default=DEFAULT_AFTER)
    run.add_argument("--knowledge-base-root", default=str(DEFAULT_KNOWLEDGE_BASE_ROOT))
    run.add_argument("--jira-data-dir", default=str(DEFAULT_JIRA_DATA_DIR))
    run.add_argument("--jira-csv", action="append", default=[], help="Explicit Jira CSV; repeat for multiple files.")
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--output", default=None)
    run.add_argument("--max-expanded-chars", type=int, default=DEFAULT_MAX_EXPANDED_CHARS)
    run.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        source_payload = _read_json(args.evidence_json)
        rows = _as_evidence_list(source_payload)
        selected = _select_evidence(rows, ranks=args.rank, top_n=args.top_n)
        result = expand_evidence_context(
            analysis_id=args.analysis_id,
            product=args.product,
            evidence=selected,
            knowledge_base_root=args.knowledge_base_root,
            jira_data_dir=args.jira_data_dir,
            jira_csvs=args.jira_csv or None,
            output_root=args.output_root,
            output_path=args.output,
            before=args.before,
            after=args.after,
            max_expanded_chars=args.max_expanded_chars,
            overwrite=args.overwrite,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        error = {"status": "error", "tool": TOOL_NAME, "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
