from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

SUPPORTED_DOCUMENT_EXTENSIONS = {
    ".pdf", ".docx", ".xlsx", ".xls", ".txt", ".json", ".md",
}
CORE_INDEX_FILES = ("index.faiss", "index.pkl")
LEXICAL_INDEX_FILE = "lexical_index.pkl"


def _iso_utc(timestamp: Optional[float]) -> Optional[str]:
    if timestamp is None:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()


def _source_files(product_documents_dir: Path) -> list[Path]:
    if not product_documents_dir.is_dir():
        return []
    return sorted(
        path
        for path in product_documents_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_DOCUMENT_EXTENSIONS
    )


def _check_faiss_readability(index_path: Path) -> tuple[Optional[bool], Optional[str], Optional[int]]:
    try:
        import faiss  # type: ignore
    except ImportError:
        return None, "FAISS package is not installed; load check skipped.", None
    try:
        index = faiss.read_index(str(index_path))
        return True, None, int(index.ntotal)
    except Exception as exc:  # pragma: no cover
        return False, f"{type(exc).__name__}: {exc}", None


def _validate_lexical_payload(payload: Any) -> tuple[bool, list[str], Optional[int], Optional[str]]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return False, ["payload is not a mapping"], None, None
    required = {
        "schema_version", "algorithm", "document_count", "documents",
        "document_lengths", "document_frequencies", "term_frequencies",
        "average_document_length", "parameters",
    }
    missing = sorted(required.difference(payload.keys()))
    if missing:
        errors.append("missing fields: " + ", ".join(missing))
        return False, errors, None, str(payload.get("algorithm") or "") or None

    documents = payload.get("documents")
    lengths = payload.get("document_lengths")
    term_frequencies = payload.get("term_frequencies")
    if not isinstance(documents, list):
        errors.append("documents must be a list")
    if not isinstance(lengths, list):
        errors.append("document_lengths must be a list")
    if not isinstance(term_frequencies, list):
        errors.append("term_frequencies must be a list")

    count = int(payload.get("document_count") or 0)
    if not errors:
        if len(documents) != count:
            errors.append("document_count does not match documents length")
        if len(lengths) != count:
            errors.append("document_count does not match document_lengths length")
        if len(term_frequencies) != count:
            errors.append("document_count does not match term_frequencies length")
    algorithm = str(payload.get("algorithm") or "")
    if algorithm != "bm25_okapi":
        errors.append(f"unsupported algorithm: {algorithm or '<empty>'}")
    return not errors, errors, count, algorithm or None


def _check_lexical_readability(path: Path) -> tuple[bool, Optional[str], Optional[int], Optional[str]]:
    try:
        with path.open("rb") as stream:
            payload = pickle.load(stream)  # trusted project-generated KB file only
        valid, errors, count, algorithm = _validate_lexical_payload(payload)
        return valid, "; ".join(errors) if errors else None, count, algorithm
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}", None, None


def _manifest_capabilities(vector_dir: Path) -> dict[str, Any]:
    path = vector_dir / "manifest.json"
    if not path.is_file():
        return {"present": False, "schema_version": None, "declared": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "present": True,
            "schema_version": None,
            "declared": {},
            "error": f"{type(exc).__name__}: {exc}",
        }
    declared = payload.get("capabilities") if isinstance(payload, Mapping) else {}
    return {
        "present": True,
        "schema_version": payload.get("schema_version") if isinstance(payload, Mapping) else None,
        "declared": dict(declared) if isinstance(declared, Mapping) else {},
    }


def _product_status(*, knowledge_base_root: Path, product: str, verify_faiss: bool) -> dict[str, Any]:
    product_key = product.strip().lower()
    documents_dir = knowledge_base_root / "documents" / product_key
    vector_dir = knowledge_base_root / "vector_db" / product_key
    source_files = _source_files(documents_dir)
    documents_exist = documents_dir.is_dir()
    has_source_documents = bool(source_files)

    core_paths = {name: vector_dir / name for name in CORE_INDEX_FILES}
    missing_core = [name for name, path in core_paths.items() if not path.is_file()]
    empty_core = [name for name, path in core_paths.items() if path.is_file() and path.stat().st_size == 0]
    core_complete = not missing_core and not empty_core

    lexical_path = vector_dir / LEXICAL_INDEX_FILE
    lexical_exists = lexical_path.is_file()
    lexical_size = lexical_path.stat().st_size if lexical_exists else 0
    lexical_loadable: Optional[bool] = None
    lexical_error: Optional[str] = None
    lexical_document_count: Optional[int] = None
    lexical_algorithm: Optional[str] = None
    if lexical_exists and lexical_size > 0:
        lexical_loadable, lexical_error, lexical_document_count, lexical_algorithm = _check_lexical_readability(lexical_path)
    elif lexical_exists:
        lexical_loadable = False
        lexical_error = "lexical_index.pkl is empty"

    latest_source_mtime = max((path.stat().st_mtime for path in source_files), default=None)
    existing_index_paths = [path for path in core_paths.values() if path.is_file()]
    if lexical_exists:
        existing_index_paths.append(lexical_path)
    oldest_index_mtime = min((path.stat().st_mtime for path in existing_index_paths), default=None) if core_complete else None
    is_stale = bool(
        latest_source_mtime is not None
        and oldest_index_mtime is not None
        and latest_source_mtime > oldest_index_mtime
    )

    index_loadable: Optional[bool] = None
    load_error: Optional[str] = None
    vector_count: Optional[int] = None
    if verify_faiss and core_complete:
        index_loadable, load_error, vector_count = _check_faiss_readability(core_paths["index.faiss"])

    reasons: list[str] = []
    if not documents_exist:
        status, action = "missing_documents_directory", "fix_documents"
        reasons.append(f"Documents directory does not exist: {documents_dir}")
    elif not has_source_documents:
        status, action = "missing_documents", "fix_documents"
        reasons.append(f"No supported source documents found under: {documents_dir}")
    elif missing_core:
        status, action = "missing_index", "build"
        reasons.append("Missing vector index files: " + ", ".join(missing_core))
    elif empty_core:
        status, action = "corrupted_index", "rebuild"
        reasons.append("Empty vector index files: " + ", ".join(empty_core))
    elif index_loadable is False:
        status, action = "corrupted_index", "rebuild"
        reasons.append(f"FAISS index could not be loaded: {load_error}")
    elif is_stale:
        status, action = "stale_index", "rebuild"
        reasons.append("At least one product document is newer than the generated indexes.")
    else:
        status, action = "ready", "none"

    if verify_faiss and index_loadable is None and core_complete:
        reasons.append(load_error or "FAISS load check was skipped.")

    semantic_available = core_complete and index_loadable is not False
    exact_available = core_paths["index.pkl"].is_file() and core_paths["index.pkl"].stat().st_size > 0
    lexical_available = bool(lexical_exists and lexical_size > 0 and lexical_loadable is True)
    hybrid_available = bool(semantic_available and lexical_available)

    capability_reasons = {
        "semantic": None if semantic_available else "FAISS core index is unavailable",
        "exact": None if exact_available else "index.pkl is unavailable",
        "lexical": None if lexical_available else (
            lexical_error if lexical_exists else "lexical_index.pkl is missing"
        ),
        "hybrid": None if hybrid_available else "semantic and lexical modes must both be available",
    }

    manifest = _manifest_capabilities(vector_dir)
    optional_actions: list[dict[str, str]] = []
    if status == "ready" and not lexical_available:
        optional_actions.append({
            "action": "rebuild",
            "reason": "Rebuild this product to enable lexical and hybrid retrieval.",
        })

    return {
        "product": product_key,
        "status": status,
        "ready": status == "ready",
        "recommended_action": action,
        "reasons": reasons,
        "paths": {"documents": str(documents_dir), "vector_db": str(vector_dir)},
        "documents": {
            "directory_exists": documents_exist,
            "count": len(source_files),
            "latest_modified_at": _iso_utc(latest_source_mtime),
            "files": [str(path.relative_to(documents_dir)) for path in source_files],
        },
        "index": {
            "directory_exists": vector_dir.is_dir(),
            "missing_files": missing_core,
            "empty_files": empty_core,
            "oldest_modified_at": _iso_utc(oldest_index_mtime),
            "is_stale": is_stale,
            "loadable": index_loadable,
            "load_error": load_error,
            "vector_count": vector_count,
        },
        "lexical_index": {
            "path": str(lexical_path),
            "exists": lexical_exists,
            "size_bytes": lexical_size,
            "loadable": lexical_loadable,
            "load_error": lexical_error,
            "algorithm": lexical_algorithm,
            "document_count": lexical_document_count,
        },
        "capabilities": {
            name: {"available": available, "reason": capability_reasons[name]}
            for name, available in {
                "semantic": semantic_available,
                "exact": exact_available,
                "lexical": lexical_available,
                "hybrid": hybrid_available,
            }.items()
        },
        "manifest": manifest,
        "optional_actions": optional_actions,
    }


def check_knowledge_base_status(
    *,
    knowledge_base_root: str | Path = "knowledge_base",
    products: Iterable[str] = ("volta", "norda"),
    verify_faiss: bool = True,
) -> dict[str, Any]:
    """Read-only status check with backward-compatible optional lexical support."""
    root = Path(knowledge_base_root).expanduser().resolve()
    normalized_products = list(dict.fromkeys(
        product.strip().lower() for product in products if product and product.strip()
    ))
    if not normalized_products:
        raise ValueError("At least one product must be provided.")

    product_reports = {
        product: _product_status(
            knowledge_base_root=root, product=product, verify_faiss=verify_faiss
        )
        for product in normalized_products
    }
    ready = all(report["ready"] for report in product_reports.values())
    if ready:
        global_status = "ready"
    elif any(report["recommended_action"] == "fix_documents" for report in product_reports.values()):
        global_status = "blocked"
    else:
        global_status = "action_required"

    return {
        "schema_version": 2,
        "global_status": global_status,
        "ready": ready,
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "knowledge_base_root": str(root),
        "products": product_reports,
        "required_actions": [
            {"product": product, "action": report["recommended_action"], "status": report["status"]}
            for product, report in product_reports.items()
            if report["recommended_action"] != "none"
        ],
        "optional_actions": [
            {"product": product, **action}
            for product, report in product_reports.items()
            for action in report.get("optional_actions", [])
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check product knowledge-base capabilities.")
    parser.add_argument("--root", default="knowledge_base")
    parser.add_argument("--products", nargs="+", default=["volta", "norda"])
    parser.add_argument("--skip-faiss-load-check", action="store_true")
    args = parser.parse_args()
    report = check_knowledge_base_status(
        knowledge_base_root=args.root,
        products=args.products,
        verify_faiss=not args.skip_faiss_load_check,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
