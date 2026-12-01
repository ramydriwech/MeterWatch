from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from meterwatch.knowledge.rerank.config import (
    DEFAULT_CANDIDATE_LIMIT,
    DEFAULT_CROSS_ENCODER_BATCH_SIZE,
    DEFAULT_CROSS_ENCODER_WEIGHT,
    DEFAULT_LEXICAL_WEIGHT,
    DEFAULT_MAX_CONTENT_CHARS,
    DEFAULT_MIN_SCORE,
    DEFAULT_ORIGINAL_RANK_WEIGHT,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_RERANK_MODE,
    DEFAULT_TOP_K,
    SCHEMA_VERSION,
    SUPPORTED_MODES,
    TOOL_NAME,
)
from meterwatch.knowledge.rerank.scoring import (
    apply_cross_encoder,
    json_safe,
    lexical_components,
    original_rank_prior,
)
from meterwatch.memory.analysis_state.external_journal import journaled_tool

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _safe_analysis_id(value: str) -> str:
    text = str(value or "").strip()
    if not _SAFE_ID_RE.fullmatch(text):
        raise ValueError(
            "analysis_id must contain only letters, digits, dots, underscores or hyphens, "
            "and must not contain path traversal."
        )
    return text


def _safe_product(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    text = str(value).strip().lower()
    if not _SAFE_ID_RE.fullmatch(text):
        raise ValueError("product contains unsafe characters or path traversal.")
    return text


def _safe_mode(value: str) -> str:
    mode = str(value or "").strip().lower()
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported rerank_mode={value!r}; expected one of {SUPPORTED_MODES}.")
    return mode


def _read_json(path: str | Path) -> Any:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Evidence JSON not found: {source}")
    try:
        return json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid evidence JSON {source}: {exc}") from exc


def _extract_rows(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, Mapping):
        for key in ("results", "items", "evidence", "evidences"):
            value = payload.get(key)
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
                return [dict(row) for row in value if isinstance(row, Mapping)]
        # A single evidence object is also accepted.
        if any(key in payload for key in ("content", "expanded_content", "ref_id", "issue_key")):
            return [dict(payload)]
        return []
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes, bytearray)):
        return [dict(row) for row in payload if isinstance(row, Mapping)]
    raise TypeError("Evidence must be a JSON object, a JSON list, or a path to a JSON file.")


def _load_inputs(
    evidence: Any = None,
    evidence_files: Sequence[str | Path] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    labels: list[str] = []
    if evidence is not None:
        payload = _read_json(evidence) if isinstance(evidence, (str, Path)) else evidence
        extracted = _extract_rows(payload)
        for row in extracted:
            row.setdefault("_input_origin", "inline" if not isinstance(evidence, (str, Path)) else str(Path(evidence)))
        rows.extend(extracted)
        labels.append("inline" if not isinstance(evidence, (str, Path)) else str(Path(evidence).expanduser().resolve()))
    for raw_path in evidence_files or []:
        source = Path(raw_path).expanduser().resolve()
        extracted = _extract_rows(_read_json(source))
        for row in extracted:
            row.setdefault("_input_origin", str(source))
        rows.extend(extracted)
        labels.append(str(source))
    return rows, labels


def _source_type(row: Mapping[str, Any]) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    raw = row.get("source_type") or metadata.get("source_type") or metadata.get("source") or "unknown"
    return str(raw).strip().lower() or "unknown"


def _reference_id(row: Mapping[str, Any]) -> str:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    for value in (
        row.get("ref_id"), row.get("issue_key"), row.get("chunk_id"),
        metadata.get("issue_key"), metadata.get("chunk_id"), metadata.get("rule_id"),
        metadata.get("event_ref"), metadata.get("subchunk_id"),
    ):
        if value is not None and str(value).strip():
            return str(value).strip()
    content = row.get("expanded_content") or row.get("content") or ""
    return _stable_hash(str(content), 24)


def _content_from_row(row: Mapping[str, Any], prefer_expanded: bool, max_chars: int) -> tuple[str, str, bool]:
    expanded = str(row.get("expanded_content") or "").strip()
    original = str(row.get("content") or "").strip()
    if prefer_expanded and expanded:
        content = expanded
        kind = "expanded_content"
    else:
        content = original or expanded
        kind = "content" if original else "expanded_content"
    truncated = len(content) > max_chars
    if truncated:
        content = content[:max_chars]
    return content, kind, truncated


def _candidate_identity(source: str, ref_id: str, content: str) -> str:
    if ref_id:
        return f"{source}:{ref_id}".lower()
    return f"{source}:hash:{_stable_hash(content, 32)}"


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result


def _normalize_candidate(row: Mapping[str, Any], *, prefer_expanded: bool, max_chars: int) -> dict[str, Any] | None:
    source = _source_type(row)
    ref_id = _reference_id(row)
    content, content_kind, content_truncated = _content_from_row(row, prefer_expanded, max_chars)
    if not content:
        return None
    metadata = dict(row.get("metadata") or {}) if isinstance(row.get("metadata"), Mapping) else {}
    original_rank = row.get("original_rank", row.get("rank"))
    original_score = row.get("original_score", row.get("score", row.get("raw_score")))
    original_score_kind = row.get("original_score_kind", row.get("score_kind"))
    origin = str(row.get("_input_origin") or "inline")
    return {
        "identity": _candidate_identity(source, ref_id, content),
        "source_type": source,
        "ref_id": ref_id,
        "content": content,
        "content_kind": content_kind,
        "content_truncated_for_reranking": content_truncated,
        "metadata": metadata,
        "original_rank": original_rank,
        "original_score": original_score,
        "original_score_kind": original_score_kind,
        "context_strategy": row.get("context_strategy"),
        "context_document_count": row.get("context_document_count"),
        "anchor_found": row.get("anchor_found"),
        "retrieval_mode": row.get("retrieval_mode"),
        "retrieval_paths": json_safe(row.get("retrieval_paths")) if row.get("retrieval_paths") else None,
        "origins": [origin],
        "raw_evidence": {key: json_safe(value) for key, value in row.items() if not str(key).startswith("_")},
    }


def _merge_candidates(candidates: Sequence[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    merged: dict[str, dict[str, Any]] = {}
    duplicate_count = 0
    for candidate in candidates:
        identity = candidate["identity"]
        current = merged.get(identity)
        if current is None:
            merged[identity] = candidate
            continue
        duplicate_count += 1
        # Prefer expanded content, then the longest available context.
        current_is_expanded = current.get("content_kind") == "expanded_content"
        incoming_is_expanded = candidate.get("content_kind") == "expanded_content"
        if (incoming_is_expanded and not current_is_expanded) or (
            incoming_is_expanded == current_is_expanded
            and len(candidate.get("content", "")) > len(current.get("content", ""))
        ):
            preserved_origins = current.get("origins", [])
            preserved_metadata = current.get("metadata", {})
            current.update(candidate)
            current["origins"] = preserved_origins
            current["metadata"] = {**preserved_metadata, **candidate.get("metadata", {})}
        current["origins"] = list(dict.fromkeys(current.get("origins", []) + candidate.get("origins", [])))
        for key, value in candidate.get("metadata", {}).items():
            current.setdefault("metadata", {}).setdefault(key, value)
        ranks = [value for value in (current.get("original_rank"), candidate.get("original_rank")) if value is not None]
        numeric_ranks = []
        for value in ranks:
            try:
                numeric_ranks.append(int(value))
            except (TypeError, ValueError):
                pass
        if numeric_ranks:
            current["original_rank"] = min(numeric_ranks)
    return list(merged.values()), duplicate_count


def _parse_source_weights(values: Mapping[str, float] | None) -> dict[str, float]:
    output: dict[str, float] = {}
    for source, raw_weight in (values or {}).items():
        weight = float(raw_weight)
        if weight < 0:
            raise ValueError("source weights must be non-negative.")
        output[str(source).strip().lower()] = weight
    return output


def _default_cross_encoder_factory(model_name_or_path: str) -> Any:
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise RuntimeError(
            "cross_encoder mode requires sentence-transformers. Install "
            "requirements/rerank_evidence_cross_encoder.txt."
        ) from exc
    return CrossEncoder(model_name_or_path)


def _write_json(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    destination = path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {destination}. Use overwrite=True to replace it.")
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        delete=False,
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    ) as stream:
        json.dump(json_safe(payload), stream, ensure_ascii=False, indent=2)
        temporary = Path(stream.name)
    os.replace(temporary, destination)


@journaled_tool(
    TOOL_NAME,
    input_fields=("analysis_id", "query", "product", "rerank_mode", "top_k"),
)
def rerank_evidence(
    *,
    analysis_id: str,
    query: str,
    evidence: Any = None,
    evidence_files: Sequence[str | Path] | None = None,
    product: str | None = None,
    rerank_mode: str = DEFAULT_RERANK_MODE,
    top_k: int = DEFAULT_TOP_K,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    include_source_types: Sequence[str] | None = None,
    exclude_source_types: Sequence[str] | None = None,
    source_weights: Mapping[str, float] | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    max_per_source: int | None = None,
    prefer_expanded_content: bool = True,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    original_rank_weight: float = DEFAULT_ORIGINAL_RANK_WEIGHT,
    lexical_weight: float = DEFAULT_LEXICAL_WEIGHT,
    cross_encoder_weight: float = DEFAULT_CROSS_ENCODER_WEIGHT,
    cross_encoder_model: str | None = None,
    cross_encoder_batch_size: int = DEFAULT_CROSS_ENCODER_BATCH_SIZE,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    output_file: str | Path | None = None,
    overwrite: bool = False,
    cross_encoder_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    started_at = _utc_now()
    safe_analysis_id = _safe_analysis_id(analysis_id)
    safe_product = _safe_product(product)
    mode = _safe_mode(rerank_mode)
    query_text = str(query or "").strip()
    if not query_text:
        raise ValueError("query must not be empty.")
    if int(top_k) <= 0:
        raise ValueError("top_k must be greater than zero.")
    if int(candidate_limit) <= 0:
        raise ValueError("candidate_limit must be greater than zero.")
    if int(max_content_chars) <= 0:
        raise ValueError("max_content_chars must be greater than zero.")
    if max_per_source is not None and int(max_per_source) <= 0:
        raise ValueError("max_per_source must be greater than zero.")
    if int(cross_encoder_batch_size) <= 0:
        raise ValueError("cross_encoder_batch_size must be greater than zero.")
    if float(min_score) < 0:
        raise ValueError("min_score must be non-negative.")
    if any(float(weight) < 0 for weight in (original_rank_weight, lexical_weight, cross_encoder_weight)):
        raise ValueError("reranking weights must be non-negative.")

    raw_rows, input_labels = _load_inputs(evidence=evidence, evidence_files=evidence_files)
    if not raw_rows:
        raise ValueError("No evidence candidates were found in the supplied inputs.")

    included = {str(value).strip().lower() for value in (include_source_types or []) if str(value).strip()}
    excluded = {str(value).strip().lower() for value in (exclude_source_types or []) if str(value).strip()}
    weights_by_source = _parse_source_weights(source_weights)

    normalized: list[dict[str, Any]] = []
    empty_removed = 0
    source_filtered = 0
    for row in raw_rows:
        candidate = _normalize_candidate(
            row,
            prefer_expanded=bool(prefer_expanded_content),
            max_chars=int(max_content_chars),
        )
        if candidate is None:
            empty_removed += 1
            continue
        source = candidate["source_type"]
        if included and source not in included:
            source_filtered += 1
            continue
        if source in excluded:
            source_filtered += 1
            continue
        normalized.append(candidate)

    unique, duplicates_merged = _merge_candidates(normalized)
    # Candidate limit uses the best original retrieval rank as a cheap first-stage cutoff.
    unique.sort(
        key=lambda item: (
            int(item["original_rank"]) if str(item.get("original_rank", "")).isdigit() else 10**9,
            item["source_type"],
            item["ref_id"],
        )
    )
    limited = unique[: int(candidate_limit)]
    if not limited:
        raise ValueError("All evidence candidates were empty or excluded by source filters.")

    effective_mode = mode
    warnings: list[str] = []
    if mode == "auto":
        if cross_encoder_model:
            effective_mode = "hybrid"
        else:
            effective_mode = "lexical"
            warnings.append("auto mode selected lexical reranking because no cross_encoder_model was provided.")
    if effective_mode in {"cross_encoder", "hybrid"} and not cross_encoder_model:
        raise ValueError(f"{effective_mode} mode requires cross_encoder_model.")

    documents = [candidate["content"] for candidate in limited]
    lexical_rows = lexical_components(query_text, documents)
    lexical_scores = [row["lexical_score"] for row in lexical_rows]

    cross_raw: list[float] | None = None
    cross_normalized: list[float] | None = None
    if effective_mode in {"cross_encoder", "hybrid"}:
        model = (cross_encoder_factory or _default_cross_encoder_factory)(str(cross_encoder_model))
        cross_raw, cross_normalized = apply_cross_encoder(
            model=model,
            query=query_text,
            documents=documents,
            batch_size=int(cross_encoder_batch_size),
        )

    scored: list[dict[str, Any]] = []
    for index, candidate in enumerate(limited):
        rank_prior = original_rank_prior(candidate.get("original_rank"))
        lexical_score = lexical_scores[index]
        cross_score = cross_normalized[index] if cross_normalized is not None else 0.0
        if effective_mode == "lexical":
            denominator = float(lexical_weight) + float(original_rank_weight)
            score = (
                float(lexical_weight) * lexical_score
                + float(original_rank_weight) * rank_prior
            ) / denominator if denominator else lexical_score
        elif effective_mode == "cross_encoder":
            denominator = float(cross_encoder_weight) + float(original_rank_weight)
            score = (
                float(cross_encoder_weight) * cross_score
                + float(original_rank_weight) * rank_prior
            ) / denominator if denominator else cross_score
        else:
            denominator = float(lexical_weight) + float(cross_encoder_weight) + float(original_rank_weight)
            score = (
                float(lexical_weight) * lexical_score
                + float(cross_encoder_weight) * cross_score
                + float(original_rank_weight) * rank_prior
            ) / denominator if denominator else (lexical_score + cross_score) / 2.0
        source_weight = weights_by_source.get(candidate["source_type"], 1.0)
        weighted_score = float(score) * float(source_weight)
        components = {
            **lexical_rows[index],
            "original_rank_prior": rank_prior,
            "source_weight": source_weight,
        }
        if cross_raw is not None and cross_normalized is not None:
            components.update(
                {
                    "cross_encoder_raw_score": cross_raw[index],
                    "cross_encoder_normalized_score": cross_normalized[index],
                }
            )
        scored.append(
            {
                **candidate,
                "rerank_score": weighted_score,
                "score_components": components,
            }
        )

    scored.sort(
        key=lambda item: (
            -float(item["rerank_score"]),
            int(item["original_rank"]) if str(item.get("original_rank", "")).isdigit() else 10**9,
            item["source_type"],
            item["ref_id"],
        )
    )

    selected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = defaultdict(int)
    below_threshold = 0
    source_cap_removed = 0
    for item in scored:
        if float(item["rerank_score"]) < float(min_score):
            below_threshold += 1
            continue
        source = item["source_type"]
        if max_per_source is not None and source_counts[source] >= int(max_per_source):
            source_cap_removed += 1
            continue
        source_counts[source] += 1
        selected.append(item)
        if len(selected) >= int(top_k):
            break

    results: list[dict[str, Any]] = []
    for rank, item in enumerate(selected, start=1):
        result = {
            "rank": rank,
            "rerank_score": float(item["rerank_score"]),
            "score": float(item["rerank_score"]),
            "score_kind": f"rerank_{effective_mode}",
            "higher_is_better": True,
            "rerank_mode": effective_mode,
            "source_type": item["source_type"],
            "ref_id": item["ref_id"],
            "content": item["content"],
            "content_kind": item["content_kind"],
            "content_truncated_for_reranking": item["content_truncated_for_reranking"],
            "metadata": json_safe(item["metadata"]),
            "original_rank": item.get("original_rank"),
            "original_score": item.get("original_score"),
            "original_score_kind": item.get("original_score_kind"),
            "origins": item.get("origins", []),
            "score_components": json_safe(item["score_components"]),
        }
        for key in (
            "context_strategy", "context_document_count", "anchor_found",
            "retrieval_mode", "retrieval_paths",
        ):
            if item.get(key) is not None:
                result[key] = json_safe(item[key])
        results.append(result)

    identity = json.dumps(
        {
            "analysis_id": safe_analysis_id,
            "product": safe_product,
            "query": query_text,
            "mode": effective_mode,
            "refs": [item["ref_id"] for item in limited],
            "top_k": int(top_k),
            "min_score": float(min_score),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    rerank_id = _stable_hash(identity, 16)
    if output_file is None:
        destination = (
            Path(output_root).expanduser().resolve()
            / safe_analysis_id / "rag" / "retrieval"
            / f"evidence_rerank_{rerank_id}.json"
        )
    else:
        destination = Path(output_file).expanduser().resolve()

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "status": "success",
        "tool": TOOL_NAME,
        "analysis_id": safe_analysis_id,
        "product": safe_product,
        "rerank_id": rerank_id,
        "query": query_text,
        "requested_mode": mode,
        "effective_mode": effective_mode,
        "created_at": _utc_now(),
        "parameters": {
            "top_k": int(top_k),
            "candidate_limit": int(candidate_limit),
            "include_source_types": sorted(included),
            "exclude_source_types": sorted(excluded),
            "source_weights": weights_by_source,
            "min_score": float(min_score),
            "max_per_source": max_per_source,
            "prefer_expanded_content": bool(prefer_expanded_content),
            "max_content_chars": int(max_content_chars),
            "original_rank_weight": float(original_rank_weight),
            "lexical_weight": float(lexical_weight),
            "cross_encoder_weight": float(cross_encoder_weight),
            "cross_encoder_model": cross_encoder_model,
            "cross_encoder_batch_size": int(cross_encoder_batch_size),
        },
        "input_files": input_labels,
        "diagnostics": {
            "raw_candidate_count": len(raw_rows),
            "empty_removed": empty_removed,
            "source_filtered": source_filtered,
            "duplicates_merged": duplicates_merged,
            "unique_candidate_count": len(unique),
            "candidate_limit_applied": len(unique) > len(limited),
            "candidates_scored": len(limited),
            "below_threshold": below_threshold,
            "source_cap_removed": source_cap_removed,
            "returned": len(results),
            "source_counts": dict(source_counts),
        },
        "results": results,
        "warnings": warnings,
        "started_at": started_at,
        "finished_at": _utc_now(),
        "output_file": str(destination),
    }
    _write_json(destination, payload, overwrite=overwrite)
    return payload


def _csv_values(values: Sequence[str] | None) -> list[str]:
    output: list[str] = []
    for value in values or []:
        output.extend(part.strip() for part in str(value).split(",") if part.strip())
    return output


def _parse_source_weight(values: Sequence[str] | None) -> dict[str, float]:
    output: dict[str, float] = {}
    for value in values or []:
        if "=" not in value:
            raise ValueError(f"Invalid source weight {value!r}; expected source=weight.")
        source, weight = value.split("=", 1)
        output[source.strip().lower()] = float(weight)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Rerank evidence returned by Search_FAISS, Search_Jira and Expand_Evidence_Context."
    )
    sub = parser.add_subparsers(dest="command")
    run = sub.add_parser("run", help="Rerank evidence and save a structured JSON report.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--product", default=None)
    run.add_argument("--query", required=True)
    run.add_argument("--evidence-json", action="append", required=True, help="Repeat for multiple search/expansion JSON files.")
    run.add_argument("--rerank-mode", choices=SUPPORTED_MODES, default=DEFAULT_RERANK_MODE)
    run.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    run.add_argument("--candidate-limit", type=int, default=DEFAULT_CANDIDATE_LIMIT)
    run.add_argument("--include-source-type", action="append")
    run.add_argument("--exclude-source-type", action="append")
    run.add_argument("--source-weight", action="append", help="Optional source=weight, e.g. spec=1.1")
    run.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    run.add_argument("--max-per-source", type=int, default=None)
    run.add_argument("--no-expanded-content", action="store_true")
    run.add_argument("--max-content-chars", type=int, default=DEFAULT_MAX_CONTENT_CHARS)
    run.add_argument("--original-rank-weight", type=float, default=DEFAULT_ORIGINAL_RANK_WEIGHT)
    run.add_argument("--lexical-weight", type=float, default=DEFAULT_LEXICAL_WEIGHT)
    run.add_argument("--cross-encoder-weight", type=float, default=DEFAULT_CROSS_ENCODER_WEIGHT)
    run.add_argument("--cross-encoder-model", default=None)
    run.add_argument("--cross-encoder-batch-size", type=int, default=DEFAULT_CROSS_ENCODER_BATCH_SIZE)
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--output-file", default=None)
    run.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        result = rerank_evidence(
            analysis_id=args.analysis_id,
            product=args.product,
            query=args.query,
            evidence_files=args.evidence_json,
            rerank_mode=args.rerank_mode,
            top_k=args.top_k,
            candidate_limit=args.candidate_limit,
            include_source_types=_csv_values(args.include_source_type),
            exclude_source_types=_csv_values(args.exclude_source_type),
            source_weights=_parse_source_weight(args.source_weight),
            min_score=args.min_score,
            max_per_source=args.max_per_source,
            prefer_expanded_content=not args.no_expanded_content,
            max_content_chars=args.max_content_chars,
            original_rank_weight=args.original_rank_weight,
            lexical_weight=args.lexical_weight,
            cross_encoder_weight=args.cross_encoder_weight,
            cross_encoder_model=args.cross_encoder_model,
            cross_encoder_batch_size=args.cross_encoder_batch_size,
            output_root=args.output_root,
            output_file=args.output_file,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(json.dumps({"status": "error", "tool": TOOL_NAME, "error_type": type(exc).__name__, "message": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(json_safe(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
