from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import pickle
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse

from meterwatch.knowledge.search_faiss.config import (
    DEFAULT_EMBEDDING_BACKEND,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_EXCLUDED_SOURCE_TYPES,
    DEFAULT_KNOWLEDGE_BASE_ROOT,
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_OVERFETCH_FACTOR,
    DEFAULT_RRF_K,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_TOP_K,
    REQUIRED_INDEX_FILES,
    LEXICAL_INDEX_FILE,
)

from meterwatch.memory.analysis_state.external_journal import journaled_tool

LOGGER = logging.getLogger("search-faiss")
_PRODUCT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_ANALYSIS_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ALLOWED_SEARCH_MODES = {"semantic", "exact", "lexical", "hybrid"}


class SearchModeUnavailableError(RuntimeError):
    """Raised when a requested retrieval mode has no built index."""



def _configure_logging(verbose: bool = False) -> None:
    if LOGGER.handlers:
        LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
        return
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    )
    LOGGER.addHandler(handler)
    LOGGER.propagate = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(text: str, length: int = 16) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]


def _safe_product(product: str) -> str:
    value = str(product or "").strip().lower()
    if not value or not _PRODUCT_RE.fullmatch(value):
        raise ValueError(
            "product must contain only letters, digits, underscores or hyphens."
        )
    return value


def _safe_analysis_id(analysis_id: str) -> str:
    value = str(analysis_id or "").strip()
    if not value or not _ANALYSIS_ID_RE.fullmatch(value):
        raise ValueError(
            "analysis_id must contain only letters, digits, dots, underscores or hyphens."
        )
    return value


def _safe_search_mode(search_mode: str) -> str:
    value = str(search_mode or "semantic").strip().lower()
    if value not in _ALLOWED_SEARCH_MODES:
        raise ValueError(
            f"search_mode must be one of: {', '.join(sorted(_ALLOWED_SEARCH_MODES))}."
        )
    return value


def _resolve_product_index(
    knowledge_base_root: str | Path,
    product: str,
) -> tuple[Path, Path]:
    root = Path(knowledge_base_root).expanduser().resolve()
    product_name = _safe_product(product)
    index_dir = (root / "vector_db" / product_name).resolve()
    expected_parent = (root / "vector_db").resolve()
    if index_dir.parent != expected_parent:
        raise ValueError("Resolved product index is outside knowledge_base/vector_db.")
    return root, index_dir


def _load_manifest(index_dir: Path) -> tuple[dict[str, Any] | None, list[str]]:
    warnings: list[str] = []
    path = index_dir / "manifest.json"
    if not path.is_file():
        warnings.append(
            "manifest.json is missing; default embedding settings will be used for semantic search."
        )
        return None, warnings
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        warnings.append(f"manifest.json could not be parsed: {exc}")
        return None, warnings
    if not isinstance(data, dict):
        warnings.append("manifest.json is not a JSON object.")
        return None, warnings
    return data, warnings


def _manifest_embedding(manifest: Mapping[str, Any] | None) -> dict[str, str | None]:
    result: dict[str, str | None] = {
        "backend": None,
        "model": None,
        "host": None,
        "base_url": None,
    }
    if not manifest:
        return result
    embedding = manifest.get("embedding")
    if not isinstance(embedding, Mapping):
        return result
    result["backend"] = str(embedding.get("backend") or "").strip().lower() or None
    result["model"] = str(embedding.get("model") or "").strip() or None
    result["host"] = str(embedding.get("host") or "").strip() or None
    result["base_url"] = str(embedding.get("base_url") or "").strip() or None
    return result


def _safe_embedding_backend(value: str | None) -> str:
    normalized = str(value or DEFAULT_EMBEDDING_BACKEND).strip().lower().replace("_", "-")
    aliases = {
        "local-ollama": "ollama",
        "st": "sentence-transformers",
        "hf": "sentence-transformers",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"ollama", "sentence-transformers"}:
        raise ValueError("embedding_backend must be one of: ollama, sentence-transformers")
    return normalized


def _endpoint(value: str, backend: str) -> tuple[str, str, str]:
    selected_backend = _safe_embedding_backend(backend)
    raw = str(value or "").strip().rstrip("/")
    if not raw:
        raise ValueError("ollama_host is empty.")
    if selected_backend == "sentence-transformers" and not raw:
        return "", "", ""
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    if not parsed.hostname:
        raise ValueError(f"Invalid Ollama endpoint: {value!r}")
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    if base_url.endswith("/api"):
        base_url = base_url[:-4]
    return base_url.rstrip("/"), parsed.hostname, parsed.scheme


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return str(value)


def _source_type(metadata: Mapping[str, Any]) -> str:
    raw = metadata.get("source") or metadata.get("source_type") or "unknown"
    return str(raw).strip().lower() or "unknown"


def _reference_id(source: str, metadata: Mapping[str, Any], content: str) -> str:
    keys_by_source = {
        "jira": ("issue_key", "key"),
        "rule": ("rule_id",),
        "event": ("event_id", "event_ref"),
        "spec": ("chunk_id", "spec_file", "file"),
    }
    for key in keys_by_source.get(source, ("chunk_id", "id", "ref_id")):
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return _stable_hash(f"{source}\n{content}", 24)


def _source_file(metadata: Mapping[str, Any]) -> str | None:
    for key in ("spec_file", "source_file", "file", "filename", "spec_path", "path"):
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _metric_details(vectorstore: Any) -> dict[str, Any]:
    metric_type = getattr(getattr(vectorstore, "index", None), "metric_type", None)
    name = "unknown"
    score_kind = "raw_score"
    higher_is_better: bool | None = None

    try:
        import faiss

        if metric_type == faiss.METRIC_L2:
            name = "l2"
            score_kind = "distance"
            higher_is_better = False
        elif metric_type == faiss.METRIC_INNER_PRODUCT:
            name = "inner_product"
            score_kind = "similarity"
            higher_is_better = True
        elif metric_type is not None:
            name = f"faiss_metric_{metric_type}"
    except ImportError:
        if metric_type == 1:
            name = "l2"
            score_kind = "distance"
            higher_is_better = False
        elif metric_type == 0:
            name = "inner_product"
            score_kind = "similarity"
            higher_is_better = True

    return {
        "faiss_metric_type": metric_type,
        "name": name,
        "score_kind": score_kind,
        "higher_is_better": higher_is_better,
        "ordering_note": "The result order returned by FAISS is preserved.",
    }


def _default_vectorstore_loader(index_dir: Path, embeddings: Any) -> Any:
    try:
        from langchain_community.vectorstores import FAISS
    except ImportError as exc:
        raise ImportError(
            "Install langchain-community and faiss-cpu before running Search_FAISS."
        ) from exc
    return FAISS.load_local(
        str(index_dir),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def _default_document_loader(index_dir: Path) -> list[Any]:
    """Load LangChain documents directly from the trusted local index.pkl.

    This supports exact search without contacting the embedding backend. LangChain's
    FAISS.save_local stores a tuple of (docstore, index_to_docstore_id).
    """
    with (index_dir / "index.pkl").open("rb") as stream:
        payload = pickle.load(stream)  # trusted local KB only; see README security note

    if not (isinstance(payload, tuple) and len(payload) == 2):
        raise ValueError("Unsupported index.pkl structure; expected a 2-item tuple.")

    docstore, index_to_docstore_id = payload
    if not isinstance(index_to_docstore_id, Mapping):
        raise ValueError("Unsupported index.pkl mapping structure.")

    ordered_keys = sorted(
        index_to_docstore_id,
        key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)),
    )
    documents: list[Any] = []
    for key in ordered_keys:
        doc_id = index_to_docstore_id[key]
        document = None
        if hasattr(docstore, "search"):
            document = docstore.search(doc_id)
        if isinstance(document, str):
            document = None
        if document is None and hasattr(docstore, "_dict"):
            document = getattr(docstore, "_dict", {}).get(doc_id)
        if document is not None:
            documents.append(document)
    return documents


def _default_lexical_index_loader(index_dir: Path) -> dict[str, Any]:
    from meterwatch.knowledge.search_faiss.lexical_index import load_lexical_index
    return load_lexical_index(index_dir / LEXICAL_INDEX_FILE)


def _lexical_payload_valid(payload: Any) -> tuple[bool, list[str]]:
    from meterwatch.knowledge.search_faiss.lexical_index import validate_lexical_index_payload
    return validate_lexical_index_payload(payload)


def _default_embeddings_factory(*, backend: str, base_url: str, model: str, timeout: float) -> Any:
    from meterwatch.knowledge.kb.embeddings import (
        DEFAULT_ST_MODEL,
        LocalOllamaEmbeddings,
        SentenceTransformerEmbeddings,
    )

    selected_backend = _safe_embedding_backend(backend)
    if selected_backend == "sentence-transformers":
        return SentenceTransformerEmbeddings(model=model if model and ":" not in model else DEFAULT_ST_MODEL)
    return LocalOllamaEmbeddings(base_url=base_url, model=model, timeout=timeout)


def validate_faiss_index(
    *,
    product: str,
    knowledge_base_root: str | Path = DEFAULT_KNOWLEDGE_BASE_ROOT,
    inspect_faiss: bool = False,
) -> dict[str, Any]:
    started_at = _utc_now()
    try:
        root, index_dir = _resolve_product_index(knowledge_base_root, product)
        product_name = _safe_product(product)
        manifest, warnings = _load_manifest(index_dir)

        files: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        for filename in REQUIRED_INDEX_FILES:
            path = index_dir / filename
            exists = path.is_file()
            size = path.stat().st_size if exists else 0
            files[filename] = {"path": str(path), "exists": exists, "size_bytes": size}
            if not exists:
                errors.append(f"Missing required index file: {path}")
            elif size <= 0:
                errors.append(f"Index file is empty: {path}")

        lexical_path = index_dir / LEXICAL_INDEX_FILE
        lexical_exists = lexical_path.is_file()
        lexical_size = lexical_path.stat().st_size if lexical_exists else 0
        lexical_valid = False
        lexical_errors: list[str] = []
        lexical_document_count: int | None = None
        lexical_algorithm: str | None = None
        if lexical_exists and lexical_size > 0:
            try:
                payload = _default_lexical_index_loader(index_dir)
                valid, payload_errors = _lexical_payload_valid(payload)
                lexical_valid = valid
                lexical_errors.extend(payload_errors)
                if valid:
                    lexical_document_count = int(payload.get("document_count") or 0)
                    lexical_algorithm = str(payload.get("algorithm") or "") or None
            except Exception as exc:
                lexical_errors.append(f"{type(exc).__name__}: {exc}")
        elif lexical_exists:
            lexical_errors.append("lexical_index.pkl is empty")

        files[LEXICAL_INDEX_FILE] = {
            "path": str(lexical_path),
            "exists": lexical_exists,
            "size_bytes": lexical_size,
            "required": False,
            "valid": lexical_valid,
            "errors": lexical_errors,
        }

        if manifest:
            manifest_product = str(manifest.get("product") or "").strip().lower()
            if manifest_product and manifest_product != product_name:
                errors.append(
                    "manifest.json product mismatch: "
                    f"{manifest_product!r} != {product_name!r}"
                )

        faiss_info: dict[str, Any] | None = None
        if inspect_faiss and not errors:
            try:
                import faiss

                index = faiss.read_index(str(index_dir / "index.faiss"))
                faiss_info = {
                    "dimension": int(index.d),
                    "vectors_count": int(index.ntotal),
                    "metric_type": getattr(index, "metric_type", None),
                }
            except Exception as exc:
                errors.append(f"FAISS binary inspection failed: {exc}")

        core_available = not errors
        capabilities = {
            "semantic": {"available": core_available, "reason": None if core_available else "FAISS core index validation failed"},
            "exact": {"available": core_available, "reason": None if core_available else "index.pkl is unavailable"},
            "lexical": {
                "available": lexical_valid,
                "reason": None if lexical_valid else (
                    "; ".join(lexical_errors) if lexical_errors else "lexical_index.pkl is missing"
                ),
            },
            "hybrid": {
                "available": bool(core_available and lexical_valid),
                "reason": None if core_available and lexical_valid else "semantic and lexical modes must both be available",
            },
        }

        manifest_embedding = _manifest_embedding(manifest)
        return {
            "status": "success" if not errors else "error",
            "tool": "Search_FAISS",
            "product": product_name,
            "knowledge_base_root": str(root),
            "index_directory": str(index_dir),
            "files": files,
            "manifest_present": manifest is not None,
            "embedding": manifest_embedding,
            "supported_search_modes": sorted(_ALLOWED_SEARCH_MODES),
            "capabilities": capabilities,
            "lexical": {
                "algorithm": lexical_algorithm,
                "document_count": lexical_document_count,
            },
            "faiss": faiss_info,
            "warnings": warnings,
            "errors": errors,
            "started_at": started_at,
            "finished_at": _utc_now(),
        }
    except Exception as exc:
        return {
            "status": "error",
            "tool": "Search_FAISS",
            "product": str(product),
            "error_type": type(exc).__name__,
            "message": str(exc),
            "started_at": started_at,
            "finished_at": _utc_now(),
        }


def _atomic_json_write(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}")

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(_json_safe(payload), stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        os.replace(temp_path, path)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _normalize_sources(values: Iterable[str] | None) -> set[str]:
    if not values:
        return set()
    return {str(value).strip().lower() for value in values if str(value).strip()}


def _get_nested(metadata: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = metadata
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _value_matches(actual: Any, expected: Any, *, case_sensitive: bool) -> bool:
    if isinstance(actual, (list, tuple, set)):
        return any(
            _value_matches(item, expected, case_sensitive=case_sensitive)
            for item in actual
        )
    if actual is None:
        return expected is None
    if isinstance(expected, (list, tuple, set)):
        return any(
            _value_matches(actual, item, case_sensitive=case_sensitive)
            for item in expected
        )
    if isinstance(actual, str) or isinstance(expected, str):
        left = str(actual).strip()
        right = str(expected).strip()
        if not case_sensitive:
            left = left.casefold()
            right = right.casefold()
        return left == right
    return actual == expected


def _metadata_matches(
    metadata: Mapping[str, Any],
    filters: Mapping[str, Any] | None,
    *,
    case_sensitive: bool,
) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = _get_nested(metadata, str(key))
        if not _value_matches(actual, expected, case_sensitive=case_sensitive):
            return False
    return True


def _flatten_metadata(metadata: Mapping[str, Any], prefix: str = "metadata") -> list[tuple[str, str]]:
    values: list[tuple[str, str]] = []
    for key, value in metadata.items():
        field = f"{prefix}.{key}"
        if isinstance(value, Mapping):
            values.extend(_flatten_metadata(value, field))
        elif isinstance(value, (list, tuple, set)):
            for item in value:
                if item is not None:
                    values.append((field, str(item)))
        elif value is not None:
            values.append((field, str(value)))
    return values


def _normalize_exact_text(text: str, *, case_sensitive: bool) -> str:
    value = re.sub(r"\s+", " ", str(text or "").strip())
    return value if case_sensitive else value.casefold()


def _separator_variant(text: str, *, case_sensitive: bool) -> str:
    value = re.sub(r"[_-]+", " ", str(text or ""))
    return _normalize_exact_text(value, case_sensitive=case_sensitive)


def _count_bounded_phrase(haystack: str, needle: str) -> int:
    if not needle:
        return 0
    escaped = re.escape(needle)
    left = r"(?<!\w)" if needle[0].isalnum() else ""
    right = r"(?!\w)" if needle[-1].isalnum() else ""
    return len(re.findall(f"{left}{escaped}{right}", haystack))


def _exact_match_details(
    query: str,
    content: str,
    metadata: Mapping[str, Any],
    *,
    case_sensitive: bool,
    search_metadata: bool,
) -> dict[str, Any] | None:
    query_main = _normalize_exact_text(query, case_sensitive=case_sensitive)
    query_alt = _separator_variant(query, case_sensitive=case_sensitive)
    variants = [query_main]
    if query_alt and query_alt != query_main:
        variants.append(query_alt)

    fields: list[tuple[str, str]] = [("content", content)]
    if search_metadata:
        fields.extend(_flatten_metadata(metadata))

    matched_fields: list[dict[str, Any]] = []
    total_occurrences = 0
    exact_value_matches = 0
    content_occurrences = 0
    metadata_occurrences = 0

    for field_name, raw_value in fields:
        normalized = _normalize_exact_text(raw_value, case_sensitive=case_sensitive)
        normalized_alt = _separator_variant(raw_value, case_sensitive=case_sensitive)
        field_occurrences = 0
        exact_equal = False
        for variant in variants:
            field_occurrences = max(
                field_occurrences,
                _count_bounded_phrase(normalized, variant),
                _count_bounded_phrase(normalized_alt, variant),
            )
            if normalized == variant or normalized_alt == variant:
                exact_equal = True

        if field_occurrences:
            matched_fields.append(
                {
                    "field": field_name,
                    "occurrences": field_occurrences,
                    "exact_value": exact_equal,
                }
            )
            total_occurrences += field_occurrences
            if field_name == "content":
                content_occurrences += field_occurrences
            else:
                metadata_occurrences += field_occurrences
            if exact_equal:
                exact_value_matches += 1

    if not matched_fields:
        return None

    score = (
        content_occurrences * 10
        + metadata_occurrences * 20
        + exact_value_matches * 100
    )
    return {
        "score": float(score),
        "occurrences": total_occurrences,
        "content_occurrences": content_occurrences,
        "metadata_occurrences": metadata_occurrences,
        "exact_value_matches": exact_value_matches,
        "matched_fields": matched_fields,
        "normalized_query": query_main,
        "separator_normalized_query": query_alt,
    }


def _semantic_score_allowed(
    score: float,
    metric: Mapping[str, Any],
    *,
    max_distance: float | None,
    min_similarity: float | None,
) -> tuple[bool, str | None]:
    kind = metric.get("score_kind")
    if kind == "distance" and max_distance is not None and score > max_distance:
        return False, "above_max_distance"
    if kind == "similarity" and min_similarity is not None and score < min_similarity:
        return False, "below_min_similarity"
    return True, None


def _base_document_fields(document: Any) -> tuple[str, dict[str, Any], str, str, str | None]:
    if isinstance(document, Mapping):
        content = str(document.get("page_content") or document.get("content") or "").strip()
        metadata_raw = document.get("metadata") or {}
    else:
        content = str(getattr(document, "page_content", "") or "").strip()
        metadata_raw = getattr(document, "metadata", None) or {}
    metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
    source = _source_type(metadata)
    ref_id = _reference_id(source, metadata, content)
    source_file = _source_file(metadata)
    return content, metadata, source, ref_id, source_file


def _dedup_key(source: str, ref_id: str, content: str) -> str:
    return _stable_hash(f"{source}\n{ref_id}\n{content}", 32)


def _run_semantic_search(
    *,
    vectorstore: Any,
    query: str,
    top_k: int,
    overfetch_factor: int,
    include_sources: set[str],
    exclude_sources: set[str],
    metadata_filters: Mapping[str, Any] | None,
    case_sensitive_filters: bool,
    max_distance: float | None,
    min_similarity: float | None,
    adaptive_overfetch: bool,
    max_overfetch_k: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], list[str]]:
    metric = _metric_details(vectorstore)
    initial_k = max(top_k, top_k * overfetch_factor)
    limit_k = max_overfetch_k or max(initial_k, top_k * overfetch_factor * 4)
    limit_k = max(initial_k, int(limit_k))
    current_k = initial_k
    attempts: list[dict[str, Any]] = []
    warnings: list[str] = []
    final_selected: list[dict[str, Any]] = []
    final_stats: dict[str, int] = {}

    while True:
        raw_results = vectorstore.similarity_search_with_score(query, k=current_k)
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        filtered_source = 0
        filtered_metadata = 0
        filtered_threshold = 0
        empty_removed = 0
        duplicate_count = 0

        for document, raw_score in raw_results:
            content, metadata, source, ref_id, source_file = _base_document_fields(document)
            if not content:
                empty_removed += 1
                continue
            if include_sources and source not in include_sources:
                filtered_source += 1
                continue
            if source in exclude_sources:
                filtered_source += 1
                continue
            if not _metadata_matches(
                metadata,
                metadata_filters,
                case_sensitive=case_sensitive_filters,
            ):
                filtered_metadata += 1
                continue

            numeric_score = float(raw_score)
            allowed, _ = _semantic_score_allowed(
                numeric_score,
                metric,
                max_distance=max_distance,
                min_similarity=min_similarity,
            )
            if not allowed:
                filtered_threshold += 1
                continue

            key = _dedup_key(source, ref_id, content)
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)

            item: dict[str, Any] = {
                "rank": len(selected) + 1,
                "raw_score": numeric_score,
                "score_kind": metric["score_kind"],
                "higher_is_better": metric["higher_is_better"],
                "content": content,
                "source_type": source,
                "ref_id": ref_id,
                "source_file": source_file,
                "chunk_id": metadata.get("chunk_id"),
                "chunk_index": metadata.get("chunk_index", metadata.get("chunk_idx")),
                "metadata": _json_safe(metadata),
            }
            if metric["score_kind"] == "distance":
                item["distance"] = numeric_score
            elif metric["score_kind"] == "similarity":
                item["similarity"] = numeric_score
            selected.append(item)
            if len(selected) >= top_k:
                break

        attempts.append(
            {
                "requested_k": current_k,
                "retrieved": len(raw_results),
                "eligible_after_filters": len(selected),
            }
        )
        final_selected = selected
        final_stats = {
            "retrieved": len(raw_results),
            "filtered_source": filtered_source,
            "filtered_metadata": filtered_metadata,
            "filtered_score_threshold": filtered_threshold,
            "empty_removed": empty_removed,
            "duplicates_removed": duplicate_count,
            "returned": len(selected),
        }

        can_expand = (
            adaptive_overfetch
            and len(selected) < top_k
            and len(raw_results) >= current_k
            and current_k < limit_k
        )
        if not can_expand:
            break
        next_k = min(limit_k, max(current_k + 1, current_k * 2))
        if next_k == current_k:
            break
        current_k = next_k

    if metric["score_kind"] == "raw_score" and (
        max_distance is not None or min_similarity is not None
    ):
        warnings.append(
            "Score threshold was not applied because the FAISS metric semantics are unknown."
        )

    diagnostics = {
        "attempts": attempts,
        "adaptive_overfetch_used": len(attempts) > 1,
        "initial_overfetch_k": initial_k,
        "final_requested_k": attempts[-1]["requested_k"] if attempts else initial_k,
        "max_overfetch_k": limit_k,
        "enough_results": len(final_selected) >= top_k,
        **final_stats,
    }
    return final_selected, metric, diagnostics, warnings


def _run_exact_search(
    *,
    documents: Sequence[Any],
    query: str,
    top_k: int,
    include_sources: set[str],
    exclude_sources: set[str],
    metadata_filters: Mapping[str, Any] | None,
    case_sensitive: bool,
    search_metadata: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    filtered_source = 0
    filtered_metadata = 0
    empty_removed = 0
    duplicates_removed = 0
    no_exact_match = 0

    for original_order, document in enumerate(documents):
        content, metadata, source, ref_id, source_file = _base_document_fields(document)
        if not content:
            empty_removed += 1
            continue
        if include_sources and source not in include_sources:
            filtered_source += 1
            continue
        if source in exclude_sources:
            filtered_source += 1
            continue
        if not _metadata_matches(
            metadata,
            metadata_filters,
            case_sensitive=case_sensitive,
        ):
            filtered_metadata += 1
            continue

        details = _exact_match_details(
            query,
            content,
            metadata,
            case_sensitive=case_sensitive,
            search_metadata=search_metadata,
        )
        if details is None:
            no_exact_match += 1
            continue

        key = _dedup_key(source, ref_id, content)
        if key in seen:
            duplicates_removed += 1
            continue
        seen.add(key)

        item = {
            "rank": 0,
            "raw_score": details["score"],
            "score_kind": "exact_match_score",
            "higher_is_better": True,
            "exact_match_score": details["score"],
            "content": content,
            "source_type": source,
            "ref_id": ref_id,
            "source_file": source_file,
            "chunk_id": metadata.get("chunk_id"),
            "chunk_index": metadata.get("chunk_index", metadata.get("chunk_idx")),
            "exact_match": {
                "occurrences": details["occurrences"],
                "content_occurrences": details["content_occurrences"],
                "metadata_occurrences": details["metadata_occurrences"],
                "exact_value_matches": details["exact_value_matches"],
                "matched_fields": details["matched_fields"],
            },
            "metadata": _json_safe(metadata),
        }
        candidates.append((original_order, item))

    candidates.sort(
        key=lambda pair: (
            -float(pair[1]["exact_match_score"]),
            -int(pair[1]["exact_match"]["occurrences"]),
            pair[0],
        )
    )
    selected = [item for _, item in candidates[:top_k]]
    for rank, item in enumerate(selected, 1):
        item["rank"] = rank

    diagnostics = {
        "documents_scanned": len(documents),
        "exact_candidates": len(candidates),
        "filtered_source": filtered_source,
        "filtered_metadata": filtered_metadata,
        "empty_removed": empty_removed,
        "duplicates_removed": duplicates_removed,
        "documents_without_exact_match": no_exact_match,
        "returned": len(selected),
        "enough_results": len(selected) >= top_k,
        "embedding_backend_contacted": False,
    }
    return selected, diagnostics


def _run_lexical_search(
    *,
    lexical_payload: Mapping[str, Any],
    query: str,
    top_k: int,
    include_sources: set[str],
    exclude_sources: set[str],
    metadata_filters: Mapping[str, Any] | None,
    case_sensitive_filters: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from meterwatch.knowledge.search_faiss.lexical_index import bm25_scores, tokenize_technical_text

    documents = list(lexical_payload.get("documents") or [])
    scores = bm25_scores(lexical_payload, query)
    ranked_indices = sorted(range(len(scores)), key=lambda idx: (-float(scores[idx]), idx))

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    filtered_source = 0
    filtered_metadata = 0
    empty_removed = 0
    zero_score_removed = 0
    duplicates_removed = 0

    for index in ranked_indices:
        score = float(scores[index])
        if score <= 0:
            zero_score_removed += 1
            continue
        document = documents[index]
        content, metadata, source, ref_id, source_file = _base_document_fields(document)
        if not content:
            empty_removed += 1
            continue
        if include_sources and source not in include_sources:
            filtered_source += 1
            continue
        if source in exclude_sources:
            filtered_source += 1
            continue
        if not _metadata_matches(
            metadata, metadata_filters, case_sensitive=case_sensitive_filters
        ):
            filtered_metadata += 1
            continue

        key = _dedup_key(source, ref_id, content)
        if key in seen:
            duplicates_removed += 1
            continue
        seen.add(key)
        selected.append(
            {
                "rank": len(selected) + 1,
                "raw_score": score,
                "score": score,
                "bm25_score": score,
                "score_kind": "bm25",
                "higher_is_better": True,
                "retrieval_mode": "lexical",
                "content": content,
                "source_type": source,
                "ref_id": ref_id,
                "source_file": source_file,
                "chunk_id": metadata.get("chunk_id"),
                "chunk_index": metadata.get("chunk_index", metadata.get("chunk_idx")),
                "metadata": _json_safe(metadata),
            }
        )
        if len(selected) >= top_k:
            break

    diagnostics = {
        "documents_indexed": len(documents),
        "documents_scored": len(scores),
        "query_tokens": tokenize_technical_text(query),
        "positive_score_candidates": sum(1 for score in scores if float(score) > 0),
        "filtered_source": filtered_source,
        "filtered_metadata": filtered_metadata,
        "empty_removed": empty_removed,
        "zero_score_removed": zero_score_removed,
        "duplicates_removed": duplicates_removed,
        "returned": len(selected),
        "enough_results": len(selected) >= top_k,
        "embedding_backend_contacted": False,
    }
    return selected, diagnostics


def _run_hybrid_fusion(
    *,
    semantic_results: Sequence[Mapping[str, Any]],
    lexical_results: Sequence[Mapping[str, Any]],
    top_k: int,
    rrf_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if rrf_k <= 0:
        raise ValueError("rrf_k must be greater than zero.")

    fused: dict[str, dict[str, Any]] = {}
    contributions = {"semantic": 0, "lexical": 0}
    for mode, results in (("semantic", semantic_results), ("lexical", lexical_results)):
        for rank, raw_item in enumerate(results, start=1):
            item = dict(raw_item)
            identity = _dedup_key(
                str(item.get("source_type") or "unknown"),
                str(item.get("ref_id") or ""),
                str(item.get("content") or ""),
            )
            contribution = 1.0 / (float(rrf_k) + rank)
            if identity not in fused:
                base = dict(item)
                base.pop("rank", None)
                base["rrf_score"] = 0.0
                base["retrieval_paths"] = []
                fused[identity] = base
            fused[identity]["rrf_score"] += contribution
            fused[identity]["retrieval_paths"].append(
                {
                    "mode": mode,
                    "rank": rank,
                    "raw_score": item.get("raw_score"),
                    "score_kind": item.get("score_kind"),
                }
            )
            contributions[mode] += 1

    ordered = sorted(
        fused.values(),
        key=lambda item: (
            -float(item["rrf_score"]),
            -len(item["retrieval_paths"]),
            str(item.get("ref_id") or ""),
        ),
    )
    selected: list[dict[str, Any]] = []
    for rank, item in enumerate(ordered[:top_k], start=1):
        result = dict(item)
        result["rank"] = rank
        result["raw_score"] = float(result["rrf_score"])
        result["score"] = float(result["rrf_score"])
        result["score_kind"] = "rrf"
        result["higher_is_better"] = True
        result["retrieval_mode"] = "hybrid"
        selected.append(result)

    diagnostics = {
        "semantic_candidates": len(semantic_results),
        "lexical_candidates": len(lexical_results),
        "unique_candidates_after_fusion": len(ordered),
        "supported_by_both_paths": sum(
            1 for item in ordered if len({p["mode"] for p in item["retrieval_paths"]}) > 1
        ),
        "rrf_k": int(rrf_k),
        "path_contributions": contributions,
        "duplicates_removed": len(semantic_results) + len(lexical_results) - len(ordered),
        "returned": len(selected),
        "enough_results": len(selected) >= top_k,
    }
    return selected, diagnostics


@journaled_tool(
    "Search_FAISS",
    input_fields=("analysis_id", "product", "query", "search_mode", "top_k"),
)
def search_faiss(
    *,
    analysis_id: str,
    product: str,
    query: str,
    search_mode: str = "semantic",
    knowledge_base_root: str | Path = DEFAULT_KNOWLEDGE_BASE_ROOT,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    top_k: int = DEFAULT_TOP_K,
    overfetch_factor: int = DEFAULT_OVERFETCH_FACTOR,
    include_source_types: Sequence[str] | None = None,
    exclude_source_types: Sequence[str] | None = DEFAULT_EXCLUDED_SOURCE_TYPES,
    metadata_filters: Mapping[str, Any] | None = None,
    case_sensitive: bool = False,
    search_metadata: bool = True,
    max_distance: float | None = None,
    min_similarity: float | None = None,
    adaptive_overfetch: bool = True,
    max_overfetch_k: int | None = None,
    embedding_backend: str | None = None,
    embedding_model: str | None = None,
    ollama_host: str | None = None,
    embedding_timeout: float = DEFAULT_TIMEOUT_SECONDS,
    allow_embedding_override: bool = False,
    skip_bootstrap: bool = False,
    rrf_k: int = DEFAULT_RRF_K,
    output_file: str | Path | None = None,
    overwrite: bool = False,
    vectorstore_loader: Callable[[Path, Any], Any] | None = None,
    embeddings_factory: Callable[..., Any] | None = None,
    bootstrapper: Callable[[str], None] | None = None,
    document_loader: Callable[[Path], Sequence[Any]] | None = None,
    lexical_index_loader: Callable[[Path], Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    started_at = _utc_now()
    report: dict[str, Any] = {
        "schema_version": 3,
        "tool": "Search_FAISS",
        "status": "error",
        "started_at": started_at,
        "analysis_id": str(analysis_id),
        "product": str(product),
        "query": str(query),
        "search_mode": str(search_mode),
    }

    try:
        analysis_name = _safe_analysis_id(analysis_id)
        product_name = _safe_product(product)
        mode = _safe_search_mode(search_mode)
        query_text = str(query or "").strip()
        if not query_text:
            raise ValueError("query must not be empty.")
        if int(top_k) <= 0:
            raise ValueError("top_k must be greater than zero.")
        if int(overfetch_factor) <= 0:
            raise ValueError("overfetch_factor must be greater than zero.")
        if float(embedding_timeout) <= 0:
            raise ValueError("embedding_timeout must be greater than zero.")
        if max_overfetch_k is not None and int(max_overfetch_k) <= 0:
            raise ValueError("max_overfetch_k must be greater than zero.")
        if int(rrf_k) <= 0:
            raise ValueError("rrf_k must be greater than zero.")

        validation = validate_faiss_index(
            product=product_name,
            knowledge_base_root=knowledge_base_root,
        )
        if validation.get("status") != "success":
            raise RuntimeError(
                "FAISS index validation failed: "
                + "; ".join(validation.get("errors") or [validation.get("message", "unknown error")])
            )

        capabilities = validation.get("capabilities") or {}
        if mode in {"lexical", "hybrid"}:
            capability = capabilities.get(mode) or {}
            if not capability.get("available"):
                raise SearchModeUnavailableError(
                    f"{mode} mode is unavailable: "
                    f"{capability.get('reason') or 'lexical_index.pkl is missing or invalid'}. "
                    "Run Build_Rebuild_Knowledge_Base in rebuild mode for this product."
                )

        root = Path(validation["knowledge_base_root"])
        index_dir = Path(validation["index_directory"])
        manifest, manifest_warnings = _load_manifest(index_dir)
        manifest_embedding = _manifest_embedding(manifest)
        manifest_backend = manifest_embedding.get("backend")
        manifest_model = manifest_embedding.get("model")
        manifest_host = manifest_embedding.get("base_url") or manifest_embedding.get("host")
        warnings = list(validation.get("warnings") or []) + manifest_warnings
        included = _normalize_sources(include_source_types)
        excluded = _normalize_sources(exclude_source_types)
        filters = dict(metadata_filters or {})

        vectorstore: Any | None = None
        selected_model: str | None = None
        selected_host: str | None = None
        base_url: str | None = None
        should_bootstrap = False

        if mode in {"semantic", "hybrid"}:
            selected_backend = _safe_embedding_backend(
                embedding_backend or manifest_backend or DEFAULT_EMBEDDING_BACKEND
            )
            selected_model = str(embedding_model or manifest_model or DEFAULT_EMBEDDING_MODEL).strip()
            selected_host = str(ollama_host or manifest_host or DEFAULT_OLLAMA_HOST).strip()
            if not selected_model:
                raise ValueError("The embedding model is empty.")

            mismatches: list[str] = []
            if embedding_backend and manifest_backend and selected_backend != _safe_embedding_backend(manifest_backend):
                mismatches.append(
                    f"backend {selected_backend!r} != manifest {manifest_backend!r}"
                )
            if embedding_model and manifest_model and embedding_model != manifest_model:
                mismatches.append(
                    f"model {embedding_model!r} != manifest {manifest_model!r}"
                )
            if ollama_host and manifest_host:
                requested_url, _, _ = _endpoint(ollama_host, selected_backend)
                manifest_url, _, _ = _endpoint(manifest_host, manifest_backend or selected_backend)
                if requested_url != manifest_url:
                    mismatches.append(
                        f"endpoint {requested_url!r} != manifest {manifest_url!r}"
                    )
            if mismatches:
                message = "Embedding configuration differs from manifest.json: " + "; ".join(mismatches)
                if not allow_embedding_override:
                    raise ValueError(
                        message + " Use allow_embedding_override=True only intentionally."
                    )
                warnings.append(message)

            base_url, hostname, scheme = _endpoint(selected_host, selected_backend)
            embeddings = (embeddings_factory or _default_embeddings_factory)(
                backend=selected_backend,
                base_url=base_url,
                model=selected_model,
                timeout=float(embedding_timeout),
            )
            vectorstore = (vectorstore_loader or _default_vectorstore_loader)(index_dir, embeddings)
        elif embedding_backend or embedding_model or ollama_host:
            warnings.append(
                f"Embedding options were ignored because {mode} mode does not contact an embedding backend."
            )

        lexical_payload: Mapping[str, Any] | None = None
        if mode in {"lexical", "hybrid"}:
            lexical_payload = (lexical_index_loader or _default_lexical_index_loader)(index_dir)

        metric: dict[str, Any]
        diagnostics: dict[str, Any]
        if mode == "semantic":
            selected, metric, diagnostics, search_warnings = _run_semantic_search(
                vectorstore=vectorstore,
                query=query_text,
                top_k=int(top_k),
                overfetch_factor=int(overfetch_factor),
                include_sources=included,
                exclude_sources=excluded,
                metadata_filters=filters,
                case_sensitive_filters=case_sensitive,
                max_distance=max_distance,
                min_similarity=min_similarity,
                adaptive_overfetch=bool(adaptive_overfetch),
                max_overfetch_k=max_overfetch_k,
            )
            warnings.extend(search_warnings)
            for item in selected:
                item.setdefault("retrieval_mode", "semantic")
        elif mode == "exact":
            documents = list((document_loader or _default_document_loader)(index_dir))
            selected, diagnostics = _run_exact_search(
                documents=documents,
                query=query_text,
                top_k=int(top_k),
                include_sources=included,
                exclude_sources=excluded,
                metadata_filters=filters,
                case_sensitive=case_sensitive,
                search_metadata=search_metadata,
            )
            for item in selected:
                item.setdefault("retrieval_mode", "exact")
            metric = {
                "name": "exact_substring",
                "score_kind": "exact_match_score",
                "higher_is_better": True,
                "ordering_note": "Exact equality and occurrence count determine ordering.",
            }
        elif mode == "lexical":
            selected, diagnostics = _run_lexical_search(
                lexical_payload=lexical_payload,
                query=query_text,
                top_k=int(top_k),
                include_sources=included,
                exclude_sources=excluded,
                metadata_filters=filters,
                case_sensitive_filters=case_sensitive,
            )
            metric = {
                "name": "bm25_okapi",
                "score_kind": "bm25",
                "higher_is_better": True,
                "ordering_note": "Higher BM25 score is better.",
            }
        else:  # hybrid
            candidate_k = max(int(top_k), int(top_k) * int(overfetch_factor))
            semantic_results, semantic_metric, semantic_diag, search_warnings = _run_semantic_search(
                vectorstore=vectorstore,
                query=query_text,
                top_k=candidate_k,
                overfetch_factor=1,
                include_sources=included,
                exclude_sources=excluded,
                metadata_filters=filters,
                case_sensitive_filters=case_sensitive,
                max_distance=max_distance,
                min_similarity=min_similarity,
                adaptive_overfetch=bool(adaptive_overfetch),
                max_overfetch_k=max_overfetch_k,
            )
            warnings.extend(search_warnings)
            for item in semantic_results:
                item.setdefault("retrieval_mode", "semantic")
            lexical_results, lexical_diag = _run_lexical_search(
                lexical_payload=lexical_payload,
                query=query_text,
                top_k=candidate_k,
                include_sources=included,
                exclude_sources=excluded,
                metadata_filters=filters,
                case_sensitive_filters=case_sensitive,
            )
            selected, fusion_diag = _run_hybrid_fusion(
                semantic_results=semantic_results,
                lexical_results=lexical_results,
                top_k=int(top_k),
                rrf_k=int(rrf_k),
            )
            diagnostics = {
                "candidate_k_per_path": candidate_k,
                "semantic": semantic_diag,
                "lexical": lexical_diag,
                "fusion": fusion_diag,
                "retrieved": len(semantic_results) + len(lexical_results),
                "duplicates_removed": fusion_diag["duplicates_removed"],
                "returned": fusion_diag["returned"],
                "enough_results": fusion_diag["enough_results"],
            }
            metric = {
                "name": "reciprocal_rank_fusion",
                "score_kind": "rrf",
                "higher_is_better": True,
                "rrf_k": int(rrf_k),
                "semantic_metric": semantic_metric,
                "ordering_note": "FAISS and BM25 ranks are fused; raw scores are not mixed.",
            }

        embedding_report = {
            "used": mode in {"semantic", "hybrid"},
            "backend": selected_backend if mode in {"semantic", "hybrid"} else None,
            "model": selected_model,
            "base_url": base_url,
            "manifest_backend": manifest_backend,
            "manifest_model": manifest_model,
            "manifest_host": manifest_host,
            "bootstrap_applied": should_bootstrap,
        }

        search_id = _stable_hash(
            f"{analysis_name}\n{product_name}\n{mode}\n{query_text}\n{started_at}", 16
        )
        if output_file is None:
            output_path = (
                Path(output_root).expanduser().resolve()
                / analysis_name / "rag" / "retrieval"
                / f"faiss_search_{search_id}.json"
            )
        else:
            output_path = Path(output_file).expanduser().resolve()

        report.update(
            {
                "status": "success",
                "analysis_id": analysis_name,
                "product": product_name,
                "search_id": search_id,
                "query": query_text,
                "search_mode": mode,
                "knowledge_base_root": str(root),
                "index_directory": str(index_dir),
                "available_modes": [
                    name for name, details in capabilities.items() if details.get("available")
                ],
                "embedding": embedding_report,
                "parameters": {
                    "top_k": int(top_k),
                    "overfetch_factor": int(overfetch_factor),
                    "adaptive_overfetch": bool(adaptive_overfetch),
                    "max_overfetch_k": max_overfetch_k,
                    "rrf_k": int(rrf_k),
                    "include_source_types": sorted(included),
                    "exclude_source_types": sorted(excluded),
                    "metadata_filters": _json_safe(filters),
                    "case_sensitive": bool(case_sensitive),
                    "search_metadata": bool(search_metadata),
                    "max_distance": max_distance,
                    "min_similarity": min_similarity,
                },
                "metric": metric,
                "retrieval_diagnostics": diagnostics,
                "counts": {
                    "retrieved": diagnostics.get("retrieved", diagnostics.get("documents_scanned", diagnostics.get("documents_scored", 0))),
                    "filtered_out": sum(
                        int(diagnostics.get(key, 0))
                        for key in ("filtered_source", "filtered_metadata", "filtered_score_threshold", "empty_removed", "zero_score_removed")
                    ),
                    "duplicates_removed": int(diagnostics.get("duplicates_removed", 0)),
                    "returned": int(diagnostics.get("returned", len(selected))),
                },
                "results": selected,
                "warnings": list(dict.fromkeys(warnings)),
                "output_file": str(output_path),
                "finished_at": _utc_now(),
            }
        )
        _atomic_json_write(output_path, report, overwrite=overwrite)
        return report

    except SearchModeUnavailableError as exc:
        report.update(
            {
                "status": "unavailable",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "finished_at": _utc_now(),
            }
        )
        return report
    except Exception as exc:
        report.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "finished_at": _utc_now(),
            }
        )
        return report


def _csv_values(values: Sequence[str] | None) -> list[str]:
    result: list[str] = []
    for value in values or []:
        result.extend(item.strip() for item in value.split(",") if item.strip())
    return result


def _parse_metadata_filters(values: Sequence[str] | None) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    for raw in values or []:
        if "=" not in raw:
            raise ValueError(
                f"Invalid metadata filter {raw!r}; expected key=value."
            )
        key, value = raw.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError("Metadata filter key must not be empty.")
        value = value.strip()
        if key in filters:
            existing = filters[key]
            if not isinstance(existing, list):
                existing = [existing]
            existing.append(value)
            filters[key] = existing
        else:
            filters[key] = value
    return filters


def _print_report(report: Mapping[str, Any]) -> None:
    print(json.dumps(_json_safe(report), ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Search_FAISS",
        description=(
            "Search one isolated product knowledge base using semantic, exact, "
            "lexical BM25, or hybrid RRF retrieval."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-index", help="Validate one product index.")
    validate.add_argument("--product", required=True)
    validate.add_argument(
        "--knowledge-base-root", default=DEFAULT_KNOWLEDGE_BASE_ROOT
    )
    validate.add_argument(
        "--inspect-faiss",
        action="store_true",
        help="Read the FAISS binary to report dimension and vector count.",
    )

    run = sub.add_parser("run", help="Execute a search and save JSON output.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--product", required=True)
    run.add_argument("--query", required=True)
    run.add_argument(
        "--search-mode",
        choices=sorted(_ALLOWED_SEARCH_MODES),
        default="semantic",
        help=(
            "semantic=FAISS embeddings, exact=docstore phrase match, "
            "lexical=BM25, hybrid=FAISS+BM25 with RRF."
        ),
    )
    run.add_argument("--knowledge-base-root", default=DEFAULT_KNOWLEDGE_BASE_ROOT)
    run.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    run.add_argument("--output-file")
    run.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    run.add_argument("--overfetch-factor", type=int, default=DEFAULT_OVERFETCH_FACTOR)
    run.add_argument("--max-overfetch-k", type=int)
    run.add_argument(
        "--no-adaptive-overfetch",
        action="store_true",
        help="Disable automatic semantic retry with a larger candidate pool.",
    )
    run.add_argument(
        "--include-source-type",
        action="append",
        default=[],
        help="Repeat or use comma-separated values.",
    )
    run.add_argument(
        "--exclude-source-type",
        action="append",
        default=None,
        help=(
            "Repeat or use comma-separated values. Jira is excluded by default; "
            "pass an empty value to clear the default."
        ),
    )
    run.add_argument(
        "--metadata-filter",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help=(
            "Exact metadata equality filter; repeat for multiple fields. "
            "Nested keys may use dot notation."
        ),
    )
    run.add_argument("--case-sensitive", action="store_true")
    run.add_argument(
        "--content-only",
        action="store_true",
        help="In exact mode, search only page content and not metadata values.",
    )
    run.add_argument("--max-distance", type=float)
    run.add_argument("--min-similarity", type=float)
    run.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Reciprocal Rank Fusion constant used by hybrid mode.",
    )
    run.add_argument(
        "--embedding-backend",
        choices=["ollama", "sentence-transformers"],
        help="Override the backend stored in manifest.json.",
    )
    run.add_argument("--embedding-model")
    run.add_argument(
        "--ollama-host",
        help="Hostname or full URL, for example http://localhost:11434.",
    )
    run.add_argument("--embedding-timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    run.add_argument("--allow-embedding-override", action="store_true")
    run.add_argument("--skip-bootstrap", action="store_true")
    run.add_argument("--overwrite", action="store_true")
    run.add_argument("--verbose", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(getattr(args, "verbose", False))

    if args.command == "validate-index":
        report = validate_faiss_index(
            product=args.product,
            knowledge_base_root=args.knowledge_base_root,
            inspect_faiss=args.inspect_faiss,
        )
    else:
        include = _csv_values(args.include_source_type)
        exclude = (
            list(DEFAULT_EXCLUDED_SOURCE_TYPES)
            if args.exclude_source_type is None
            else _csv_values(args.exclude_source_type)
        )
        try:
            metadata_filters = _parse_metadata_filters(args.metadata_filter)
        except ValueError as exc:
            report = {
                "status": "error",
                "tool": "Search_FAISS",
                "error_type": type(exc).__name__,
                "message": str(exc),
            }
            _print_report(report)
            return 1

        report = search_faiss(
            analysis_id=args.analysis_id,
            product=args.product,
            query=args.query,
            search_mode=args.search_mode,
            knowledge_base_root=args.knowledge_base_root,
            output_root=args.output_root,
            output_file=args.output_file,
            top_k=args.top_k,
            overfetch_factor=args.overfetch_factor,
            max_overfetch_k=args.max_overfetch_k,
            adaptive_overfetch=not args.no_adaptive_overfetch,
            include_source_types=include or None,
            exclude_source_types=exclude,
            metadata_filters=metadata_filters,
            case_sensitive=args.case_sensitive,
            search_metadata=not args.content_only,
            max_distance=args.max_distance,
            min_similarity=args.min_similarity,
            rrf_k=args.rrf_k,
            embedding_backend=args.embedding_backend,
            embedding_model=args.embedding_model,
            ollama_host=args.ollama_host,
            embedding_timeout=args.embedding_timeout,
            allow_embedding_override=args.allow_embedding_override,
            skip_bootstrap=args.skip_bootstrap,
            overwrite=args.overwrite,
        )

    _print_report(report)
    return 0 if report.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
