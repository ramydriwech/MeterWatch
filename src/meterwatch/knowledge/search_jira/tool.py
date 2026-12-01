from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from meterwatch.knowledge.search_jira.config import (
    DEFAULT_CACHE_ROOT,
    DEFAULT_JIRA_DATA_DIR,
    DEFAULT_KNOWN_METER_TYPES,
    DEFAULT_KNOWN_PRODUCTS,
    DEFAULT_MAX_CONTENT_CHARS,
    DEFAULT_MIN_SCORE,
    DEFAULT_OUTPUT_ROOT,
    DEFAULT_SEMANTIC_MODEL,
    DEFAULT_TOP_K,
    SUPPORTED_SEARCH_MODES,
)

from meterwatch.memory.analysis_state.external_journal import journaled_tool

LOGGER = logging.getLogger("search-jira")
_ANALYSIS_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_ISSUE_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]+[- ]\d+$")
_TECHNICAL_QUERY_RE = re.compile(r"^[A-Za-z0-9_.:/-]+$")


@dataclass
class JiraIssue:
    issue_key: str
    summary: str
    body: str
    issue_id: str = ""
    reporter: str = ""
    priority: str = ""
    labels: list[str] = field(default_factory=list)
    products: list[str] = field(default_factory=list)
    meter_types: list[str] = field(default_factory=list)
    source_files: list[str] = field(default_factory=list)
    raw_metadata: dict[str, Any] = field(default_factory=dict)
    body_source: str = ""

    @property
    def jira_text(self) -> str:
        pieces = [self.summary, self.summary, self.body]
        if self.labels:
            pieces.append("labels: " + " ".join(self.labels))
        if self.priority:
            pieces.append("priority: " + self.priority)
        if self.products:
            pieces.append("product: " + " ".join(self.products))
        if self.meter_types:
            pieces.append("meter_type: " + " ".join(self.meter_types))
        return "\n".join(piece for piece in pieces if str(piece).strip())


def _configure_logging(verbose: bool = False) -> None:
    if LOGGER.handlers:
        LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
        return
    LOGGER.setLevel(logging.DEBUG if verbose else logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    LOGGER.addHandler(handler)
    LOGGER.propagate = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_hash(value: str, length: int = 16) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:length]


def _safe_analysis_id(analysis_id: str) -> str:
    value = str(analysis_id or "").strip()
    if not value or not _ANALYSIS_ID_RE.fullmatch(value):
        raise ValueError(
            "analysis_id must contain only letters, digits, dots, underscores or hyphens."
        )
    return value


def _canonical_column(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text


def _clean_scalar(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except Exception:
        pass
    text = unicodedata.normalize("NFKC", str(value)).replace("\xa0", " ")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()
    return "" if text.casefold() in {"nan", "none", "null"} else text


def _normal_text(value: Any, *, case_sensitive: bool = False) -> str:
    text = _clean_scalar(value)
    if not case_sensitive:
        text = text.casefold()
    return re.sub(r"\s+", " ", text).strip()


def _loose_text(value: Any, *, case_sensitive: bool = False) -> str:
    text = _normal_text(value, case_sensitive=case_sensitive)
    text = re.sub(r"[_\-]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokenize(value: Any) -> list[str]:
    text = _loose_text(value)
    return re.findall(r"[a-z0-9]+(?:\.[a-z0-9]+)*", text)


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


def _read_csv(path: Path) -> tuple[pd.DataFrame, str]:
    attempts: list[str] = []
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            frame = pd.read_csv(path, dtype=str, encoding=encoding).fillna("")
            return frame, encoding
        except UnicodeDecodeError as exc:
            attempts.append(f"{encoding}: {exc}")
        except pd.errors.ParserError as exc:
            attempts.append(f"{encoding}: {exc}")
    raise ValueError(f"Could not read Jira CSV {path}: {' | '.join(attempts)}")


def _first_column(columns: Mapping[str, str], candidates: Sequence[str]) -> str | None:
    for candidate in candidates:
        found = columns.get(_canonical_column(candidate))
        if found is not None:
            return found
    return None


def _row_value(row: pd.Series, column: str | None) -> str:
    if column is None:
        return ""
    return _clean_scalar(row.get(column, ""))


def _extract_labels(row: pd.Series, columns: Mapping[str, str]) -> list[str]:
    values: list[str] = []
    for canonical, original in columns.items():
        if canonical == "labels" or canonical.startswith("labels_") or canonical == "label":
            value = _row_value(row, original)
            if value:
                values.append(value)
    return sorted(dict.fromkeys(values), key=str.casefold)


def _extract_products(text: str, explicit: str = "") -> list[str]:
    products: list[str] = []
    for value in [explicit, text]:
        upper = _clean_scalar(value).upper()
        for candidate in DEFAULT_KNOWN_PRODUCTS:
            if re.search(rf"(?<![A-Z0-9]){re.escape(candidate.upper())}(?![A-Z0-9])", upper):
                products.append(candidate.upper())
    return sorted(dict.fromkeys(products))


def _extract_meter_types(text: str, explicit: str = "") -> list[str]:
    values: list[str] = []
    combined = f"{explicit}\n{text}".upper()
    for candidate in DEFAULT_KNOWN_METER_TYPES:
        if re.search(rf"(?<![A-Z0-9]){re.escape(candidate.upper())}(?![A-Z0-9])", combined):
            values.append(candidate.upper())
    # Generic support for related future variants without treating issue keys as meter types.
    for match in re.findall(r"(?<![A-Z0-9])(?:MS|MT|T)\d{3,4}(?![A-Z0-9])", combined):
        values.append(match)
    return sorted(dict.fromkeys(values))


def _body_priority(source: str, body: str) -> tuple[int, int]:
    priorities = {"rag_text": 3, "description": 2, "content": 1, "fallback": 0}
    return priorities.get(source, 0), len(body)


def _extract_inline_field(text: str, field_name: str) -> str:
    """Extract common key:value fields embedded in RAG_TEXT exports."""
    cleaned = _clean_scalar(text)
    if not cleaned:
        return ""
    if field_name == "priority":
        match = re.search(
            r"(?i)(?:^|\s)priority\s*:\s*(highest|high|medium|low|lowest)(?=\s|$)",
            cleaned,
        )
        return match.group(1).title() if match else ""
    patterns = {
        "issue_id": r"(?i)(?:^|\s)issue\s+id\s*:\s*([^\s]+)",
        "reporter": r"(?i)(?:^|\s)reporter\s*:\s*([^\s]+)",
    }
    pattern = patterns.get(field_name)
    if not pattern:
        return ""
    match = re.search(pattern, cleaned)
    return _clean_scalar(match.group(1)) if match else ""


def _issue_from_row(path: Path, row: pd.Series, columns: Mapping[str, str]) -> JiraIssue | None:
    issue_col = _first_column(columns, ("issue_key", "issue key", "key", "issue"))
    summary_col = _first_column(columns, ("summary", "title"))
    rag_col = _first_column(columns, ("rag_text", "rag text"))
    description_col = _first_column(columns, ("description", "body"))
    content_col = _first_column(columns, ("content", "text"))
    issue_id_col = _first_column(columns, ("issue_id", "issue id"))
    reporter_col = _first_column(columns, ("reporter",))
    priority_col = _first_column(columns, ("priority",))
    product_col = _first_column(columns, ("product", "client", "customer"))
    meter_col = _first_column(columns, ("meter_type", "meter type", "variant"))

    issue_key = _row_value(row, issue_col)
    summary = _row_value(row, summary_col)
    if not issue_key and not summary:
        return None

    if rag_col and _row_value(row, rag_col):
        body = _row_value(row, rag_col)
        body_source = "rag_text"
    elif description_col and _row_value(row, description_col):
        body = _row_value(row, description_col)
        body_source = "description"
    elif content_col and _row_value(row, content_col):
        body = _row_value(row, content_col)
        body_source = "content"
    else:
        ignored = {
            _canonical_column(x)
            for x in (issue_col, summary_col, issue_id_col, reporter_col, priority_col)
            if x
        }
        pieces = []
        for canonical, original in columns.items():
            if canonical in ignored or canonical.startswith("labels"):
                continue
            value = _row_value(row, original)
            if value:
                pieces.append(f"{original}: {value}")
        body = "\n".join(pieces)
        body_source = "fallback"

    labels = _extract_labels(row, columns)
    searchable = "\n".join([summary, body, " ".join(labels)])
    products = _extract_products(searchable, _row_value(row, product_col))
    meter_types = _extract_meter_types(searchable, _row_value(row, meter_col))

    selected_metadata: dict[str, Any] = {}
    for key in (
        "status",
        "resolution",
        "component",
        "components",
        "fix_version",
        "fix_versions",
        "created",
        "updated",
        "assignee",
    ):
        column = columns.get(key)
        value = _row_value(row, column)
        if value:
            selected_metadata[key] = value

    issue_id = _row_value(row, issue_id_col) or _extract_inline_field(body, "issue_id")
    reporter = _row_value(row, reporter_col) or _extract_inline_field(body, "reporter")
    priority = _row_value(row, priority_col) or _extract_inline_field(body, "priority")

    return JiraIssue(
        issue_key=issue_key,
        summary=summary,
        body=body,
        issue_id=issue_id,
        reporter=reporter,
        priority=priority,
        labels=labels,
        products=products,
        meter_types=meter_types,
        source_files=[path.name],
        raw_metadata=selected_metadata,
        body_source=body_source,
    )


def _merge_issue(existing: JiraIssue, incoming: JiraIssue) -> JiraIssue:
    if _body_priority(incoming.body_source, incoming.body) > _body_priority(
        existing.body_source, existing.body
    ):
        existing.body = incoming.body
        existing.body_source = incoming.body_source
    if len(incoming.summary) > len(existing.summary):
        existing.summary = incoming.summary
    for attr in ("issue_id", "reporter", "priority"):
        if not getattr(existing, attr) and getattr(incoming, attr):
            setattr(existing, attr, getattr(incoming, attr))
    existing.labels = sorted(dict.fromkeys(existing.labels + incoming.labels), key=str.casefold)
    existing.products = sorted(dict.fromkeys(existing.products + incoming.products))
    existing.meter_types = sorted(dict.fromkeys(existing.meter_types + incoming.meter_types))
    existing.source_files = sorted(dict.fromkeys(existing.source_files + incoming.source_files))
    existing.raw_metadata.update(
        {key: value for key, value in incoming.raw_metadata.items() if value}
    )
    return existing


def _discover_csvs(
    jira_csvs: Sequence[str | Path] | None,
    jira_data_dir: str | Path,
) -> list[Path]:
    if jira_csvs:
        paths = [Path(path).expanduser().resolve() for path in jira_csvs]
    else:
        directory = Path(jira_data_dir).expanduser().resolve()
        if not directory.is_dir():
            raise FileNotFoundError(f"Jira data directory not found: {directory}")
        paths = sorted(path.resolve() for path in directory.glob("*.csv"))
    if not paths:
        raise FileNotFoundError("No Jira CSV files were found.")
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Jira CSV file(s) not found: {missing}")
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path not in seen:
            unique.append(path)
            seen.add(path)
    return unique


def load_jira_issues(
    jira_csvs: Sequence[str | Path] | None = None,
    jira_data_dir: str | Path = DEFAULT_JIRA_DATA_DIR,
) -> tuple[list[JiraIssue], dict[str, Any]]:
    paths = _discover_csvs(jira_csvs, jira_data_dir)
    issues_by_key: dict[str, JiraIssue] = {}
    anonymous: list[JiraIssue] = []
    file_reports: list[dict[str, Any]] = []
    total_rows = 0
    skipped_rows = 0
    duplicates_merged = 0

    for path in paths:
        frame, encoding = _read_csv(path)
        columns = {_canonical_column(column): str(column) for column in frame.columns}
        issue_column = _first_column(columns, ("issue_key", "issue key", "key", "issue"))
        summary_column = _first_column(columns, ("summary", "title"))
        body_column = _first_column(
            columns, ("rag_text", "rag text", "description", "body", "content", "text")
        )
        file_report = {
            "path": str(path),
            "name": path.name,
            "encoding": encoding,
            "rows": int(len(frame)),
            "columns": [str(column) for column in frame.columns],
            "issue_key_column": issue_column,
            "summary_column": summary_column,
            "body_column": body_column,
            "has_rag_text": _first_column(columns, ("rag_text", "rag text")) is not None,
        }
        file_reports.append(file_report)
        total_rows += len(frame)

        for _, row in frame.iterrows():
            issue = _issue_from_row(path, row, columns)
            if issue is None:
                skipped_rows += 1
                continue
            key_norm = _normal_text(issue.issue_key)
            if key_norm:
                if key_norm in issues_by_key:
                    duplicates_merged += 1
                    _merge_issue(issues_by_key[key_norm], issue)
                else:
                    issues_by_key[key_norm] = issue
            else:
                anonymous.append(issue)

    issues = list(issues_by_key.values()) + anonymous
    issues.sort(key=lambda item: (_normal_text(item.issue_key), _normal_text(item.summary)))
    diagnostics = {
        "files": file_reports,
        "files_count": len(paths),
        "rows_loaded": int(total_rows),
        "rows_skipped": int(skipped_rows),
        "duplicates_merged": int(duplicates_merged),
        "unique_issues": int(len(issues)),
        "issues_with_rag_text": int(sum(issue.body_source == "rag_text" for issue in issues)),
        "issues_with_description": int(
            sum(issue.body_source == "description" for issue in issues)
        ),
    }
    return issues, diagnostics


def _value_for_filter(issue: JiraIssue, key: str) -> list[str]:
    canonical = _canonical_column(key)
    aliases = {
        "key": "issue_key",
        "issue": "issue_key",
        "issue_key": "issue_key",
        "issue_id": "issue_id",
        "summary": "summary",
        "priority": "priority",
        "reporter": "reporter",
        "label": "labels",
        "labels": "labels",
        "product": "products",
        "meter_type": "meter_types",
        "variant": "meter_types",
        "source_file": "source_files",
        "source_files": "source_files",
    }
    attr = aliases.get(canonical)
    if attr:
        value = getattr(issue, attr)
        if isinstance(value, list):
            return [str(item) for item in value]
        return [str(value)]
    if canonical in issue.raw_metadata:
        value = issue.raw_metadata[canonical]
        return [str(item) for item in value] if isinstance(value, list) else [str(value)]
    return []


def _matches_filters(
    issue: JiraIssue,
    metadata_filters: Mapping[str, Sequence[str] | str] | None,
) -> bool:
    if not metadata_filters:
        return True
    for key, expected in metadata_filters.items():
        wanted = [expected] if isinstance(expected, str) else list(expected)
        wanted_norm = [_loose_text(value) for value in wanted if _clean_scalar(value)]
        if not wanted_norm:
            continue
        actual_norm = [_loose_text(value) for value in _value_for_filter(issue, key)]
        if not actual_norm:
            return False
        matched = any(
            expected_value == actual_value or expected_value in actual_value
            for expected_value in wanted_norm
            for actual_value in actual_norm
        )
        if not matched:
            return False
    return True


def _field_map(issue: JiraIssue) -> dict[str, str]:
    return {
        "issue_key": issue.issue_key,
        "summary": issue.summary,
        "body": issue.body,
        "labels": " ".join(issue.labels),
        "product": " ".join(issue.products),
        "meter_type": " ".join(issue.meter_types),
        "priority": issue.priority,
        "reporter": issue.reporter,
        "issue_id": issue.issue_id,
    }


def _contains_exact(field_value: str, query: str, *, case_sensitive: bool) -> bool:
    query_basic = _normal_text(query, case_sensitive=case_sensitive)
    query_loose = _loose_text(query, case_sensitive=case_sensitive)
    field_basic = _normal_text(field_value, case_sensitive=case_sensitive)
    field_loose = _loose_text(field_value, case_sensitive=case_sensitive)
    if not query_basic:
        return False
    # Short numeric/alphanumeric identifiers require boundaries to avoid 68 matching 680.
    compact = re.fullmatch(r"[A-Za-z0-9]+", query_basic)
    if compact and len(query_basic) <= 12:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(query_loose)}(?![A-Za-z0-9])")
        return bool(pattern.search(field_loose))
    return query_basic in field_basic or query_loose in field_loose


def _exact_match_details(
    issue: JiraIssue,
    query: str,
    *,
    case_sensitive: bool = False,
) -> tuple[float, list[str]]:
    fields = _field_map(issue)
    matched: list[str] = []
    weights = {
        "issue_key": 1.0,
        "summary": 0.94,
        "labels": 0.91,
        "body": 0.88,
        "product": 0.87,
        "meter_type": 0.87,
        "priority": 0.82,
        "reporter": 0.80,
        "issue_id": 0.98,
    }
    score = 0.0
    query_normal = _normal_text(query, case_sensitive=case_sensitive)
    for field_name, value in fields.items():
        if _contains_exact(value, query, case_sensitive=case_sensitive):
            matched.append(field_name)
            field_score = weights[field_name]
            if field_name == "issue_key" and _normal_text(value, case_sensitive=case_sensitive) == query_normal:
                field_score = 1.0
            score = max(score, field_score)
    if matched:
        score = min(1.0, score + min(0.03, 0.005 * (len(matched) - 1)))
    return score, matched


def _matched_fields_from_tokens(issue: JiraIssue, query_tokens: set[str]) -> list[str]:
    matched: list[str] = []
    for field_name, value in _field_map(issue).items():
        tokens = set(_tokenize(value))
        if query_tokens & tokens:
            matched.append(field_name)
    return matched


def _exact_search(
    issues: Sequence[JiraIssue],
    query: str,
    *,
    case_sensitive: bool,
    min_score: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for issue in issues:
        score, matched_fields = _exact_match_details(
            issue, query, case_sensitive=case_sensitive
        )
        if score >= max(float(min_score), 0.000001):
            rows.append(
                {
                    "issue": issue,
                    "score": float(score),
                    "score_kind": "exact_match",
                    "matched_fields": matched_fields,
                }
            )
    rows.sort(
        key=lambda row: (
            -row["score"],
            _normal_text(row["issue"].issue_key),
            _normal_text(row["issue"].summary),
        )
    )
    return rows, {
        "documents_scanned": len(issues),
        "exact_candidates": len(rows),
        "embedding_backend_contacted": False,
    }


def _safe_cosine(vectorizer: TfidfVectorizer, documents: list[str], query: str) -> np.ndarray:
    if not documents:
        return np.zeros(0, dtype=np.float32)
    try:
        matrix = vectorizer.fit_transform(documents + [query])
    except ValueError:
        return np.zeros(len(documents), dtype=np.float32)
    scores = cosine_similarity(matrix[-1], matrix[:-1]).reshape(-1)
    return scores.astype(np.float32)


def _text_search(
    issues: Sequence[JiraIssue],
    query: str,
    *,
    min_score: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    documents = [issue.jira_text for issue in issues]
    word_scores = _safe_cosine(
        TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        ),
        documents,
        query,
    )
    char_scores = _safe_cosine(
        TfidfVectorizer(
            strip_accents="unicode",
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
        ),
        documents,
        query,
    )
    query_tokens = set(_tokenize(query))
    rows: list[dict[str, Any]] = []
    for index, issue in enumerate(issues):
        document_tokens = set(_tokenize(issue.jira_text))
        coverage = (
            len(query_tokens & document_tokens) / len(query_tokens) if query_tokens else 0.0
        )
        exact_score, exact_fields = _exact_match_details(issue, query)
        bonus = 0.0
        if "issue_key" in exact_fields:
            bonus += 0.25
        if "summary" in exact_fields:
            bonus += 0.12
        elif "body" in exact_fields:
            bonus += 0.06
        if "labels" in exact_fields:
            bonus += 0.05
        score = min(
            1.0,
            0.55 * float(word_scores[index])
            + 0.30 * float(char_scores[index])
            + 0.15 * float(coverage)
            + bonus,
        )
        if score < float(min_score) or score <= 0.0:
            continue
        matched_fields = sorted(
            dict.fromkeys(exact_fields + _matched_fields_from_tokens(issue, query_tokens))
        )
        rows.append(
            {
                "issue": issue,
                "score": float(score),
                "score_kind": "lexical_relevance",
                "matched_fields": matched_fields,
                "score_components": {
                    "word_tfidf": float(word_scores[index]),
                    "char_tfidf": float(char_scores[index]),
                    "query_token_coverage": float(coverage),
                    "exact_bonus": float(bonus),
                    "exact_match_score": float(exact_score),
                },
            }
        )
    rows.sort(
        key=lambda row: (
            -row["score"],
            _normal_text(row["issue"].issue_key),
        )
    )
    return rows, {
        "documents_scanned": len(issues),
        "word_tfidf": True,
        "character_tfidf": True,
        "embedding_backend_contacted": False,
    }


def _default_semantic_model_factory(model_path: str | Path) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            'Semantic Jira search requires sentence-transformers: pip install -e ".[rag]".'
        ) from exc
    local = Path(model_path).expanduser()
    # A local directory wins; otherwise treat the value as a Hugging Face Hub id
    # (Path() turns "org/model" into "org\model" on Windows, so normalise it back).
    name = str(local) if local.exists() else str(model_path).replace("\\", "/")
    return SentenceTransformer(name)


def _dataset_fingerprint(issues: Sequence[JiraIssue], model_path: str | Path) -> str:
    digest = hashlib.sha256()
    digest.update(str(model_path).encode("utf-8"))
    for issue in issues:
        digest.update(issue.issue_key.encode("utf-8", errors="replace"))
        digest.update(issue.jira_text.encode("utf-8", errors="replace"))
    return digest.hexdigest()[:24]


def _encode_normalized(model: Any, texts: Sequence[str]) -> np.ndarray:
    try:
        values = model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except TypeError:
        values = model.encode(list(texts), convert_to_numpy=True)
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return array / norms


def _load_or_build_embeddings(
    issues: Sequence[JiraIssue],
    *,
    model_path: str | Path,
    cache_root: str | Path,
    use_cache: bool,
    semantic_model_factory: Callable[[str | Path], Any],
) -> tuple[np.ndarray, dict[str, Any], Any]:
    fingerprint = _dataset_fingerprint(issues, model_path)
    cache_dir = Path(cache_root).expanduser().resolve()
    cache_file = cache_dir / f"jira_embeddings_{fingerprint}.npz"
    issue_keys = np.asarray([issue.issue_key for issue in issues], dtype=str)
    if use_cache and cache_file.is_file():
        try:
            cached = np.load(cache_file, allow_pickle=False)
            cached_keys = cached["issue_keys"].astype(str)
            embeddings = cached["embeddings"].astype(np.float32)
            if cached_keys.tolist() == issue_keys.tolist() and len(embeddings) == len(issues):
                model = semantic_model_factory(model_path)
                return embeddings, {
                    "cache_hit": True,
                    "cache_file": str(cache_file),
                    "dataset_fingerprint": fingerprint,
                }, model
        except Exception as exc:
            LOGGER.warning("Ignoring invalid semantic cache %s: %s", cache_file, exc)

    model = semantic_model_factory(model_path)
    embeddings = _encode_normalized(model, [issue.jira_text for issue in issues])
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".jira-emb-", suffix=".npz", dir=cache_dir)
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            np.savez_compressed(tmp_path, embeddings=embeddings, issue_keys=issue_keys)
            os.replace(tmp_path, cache_file)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
    return embeddings, {
        "cache_hit": False,
        "cache_file": str(cache_file) if use_cache else None,
        "dataset_fingerprint": fingerprint,
    }, model


def _semantic_search(
    issues: Sequence[JiraIssue],
    query: str,
    *,
    model_path: str | Path,
    cache_root: str | Path,
    use_cache: bool,
    min_score: float,
    semantic_model_factory: Callable[[str | Path], Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    embeddings, cache_info, model = _load_or_build_embeddings(
        issues,
        model_path=model_path,
        cache_root=cache_root,
        use_cache=use_cache,
        semantic_model_factory=semantic_model_factory,
    )
    query_matrix = _encode_normalized(model, [query])
    if query_matrix.ndim != 2 or query_matrix.shape[0] != 1:
        raise ValueError(
            f"Semantic model returned an invalid query embedding shape: {query_matrix.shape}."
        )
    query_embedding = query_matrix[0]
    if embeddings.ndim != 2:
        raise ValueError(
            f"Cached Jira embeddings have an invalid shape: {embeddings.shape}. "
            "Delete data/cache/search_jira and rebuild the semantic cache."
        )
    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            "Jira semantic embedding dimension mismatch: "
            f"cached/document dimension={embeddings.shape[1]}, "
            f"query dimension={query_embedding.shape[0]}. "
            "Check --semantic-model-path and delete data/cache/search_jira before retrying."
        )
    scores = embeddings @ query_embedding
    rows: list[dict[str, Any]] = []
    query_tokens = set(_tokenize(query))
    for index, issue in enumerate(issues):
        score = float(scores[index])
        if score < float(min_score):
            continue
        rows.append(
            {
                "issue": issue,
                "score": score,
                "score_kind": "cosine_similarity",
                "matched_fields": _matched_fields_from_tokens(issue, query_tokens),
            }
        )
    rows.sort(key=lambda row: (-row["score"], _normal_text(row["issue"].issue_key)))
    return rows, {
        "documents_scanned": len(issues),
        "embedding_backend_contacted": True,
        "model_path": str(model_path),
        **cache_info,
    }


def _looks_technical(query: str) -> bool:
    value = _clean_scalar(query)
    if _ISSUE_KEY_RE.fullmatch(value):
        return True
    if _TECHNICAL_QUERY_RE.fullmatch(value) and (
        any(character.isdigit() for character in value)
        or "_" in value
        or ":" in value
        or "." in value
    ):
        return True
    return False


def _merge_ranked_rows(*groups: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for group in groups:
        for row in group:
            issue: JiraIssue = row["issue"]
            key = _normal_text(issue.issue_key) or _stable_hash(issue.jira_text, 24)
            existing = merged.get(key)
            if existing is None or float(row["score"]) > float(existing["score"]):
                merged[key] = row
            elif existing is not None:
                existing["matched_fields"] = sorted(
                    dict.fromkeys(existing.get("matched_fields", []) + row.get("matched_fields", []))
                )
    return sorted(
        merged.values(),
        key=lambda row: (-float(row["score"]), _normal_text(row["issue"].issue_key)),
    )


def _result_from_row(
    row: Mapping[str, Any],
    rank: int,
    max_content_chars: int,
) -> dict[str, Any]:
    issue: JiraIssue = row["issue"]
    full_content = f"[{issue.issue_key}] {issue.summary}\n\n{issue.body}".strip()
    truncated = len(full_content) > max_content_chars
    content = full_content[:max_content_chars]
    if truncated and max_content_chars > 1:
        content = content[:-1] + "…"
    result = {
        "rank": rank,
        "source_type": "jira",
        "ref_id": issue.issue_key or _stable_hash(issue.jira_text, 24),
        "issue_key": issue.issue_key,
        "summary": issue.summary,
        "content": content,
        "content_truncated": truncated,
        "score": float(row["score"]),
        "score_kind": row["score_kind"],
        "higher_is_better": True,
        "matched_fields": list(row.get("matched_fields", [])),
        "metadata": {
            "issue_id": issue.issue_id or None,
            "reporter": issue.reporter or None,
            "priority": issue.priority or None,
            "labels": issue.labels,
            "products": issue.products,
            "meter_types": issue.meter_types,
            "source_files": issue.source_files,
            "body_source": issue.body_source,
            **_json_safe(issue.raw_metadata),
        },
    }
    if row.get("score_components"):
        result["score_components"] = _json_safe(row["score_components"])
    return result


def _parse_metadata_filter(values: Sequence[str] | None) -> dict[str, list[str]]:
    parsed: dict[str, list[str]] = defaultdict(list)
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"Invalid metadata filter {item!r}; expected key=value.")
        key, value = item.split("=", 1)
        key = _canonical_column(key)
        value = _clean_scalar(value)
        if not key or not value:
            raise ValueError(f"Invalid metadata filter {item!r}; expected non-empty key=value.")
        parsed[key].append(value)
    return dict(parsed)


def _atomic_write_json(path: Path, payload: Mapping[str, Any], overwrite: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists: {path}. Use overwrite=True.")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(
            json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def validate_jira_dataset(
    *,
    jira_csvs: Sequence[str | Path] | None = None,
    jira_data_dir: str | Path = DEFAULT_JIRA_DATA_DIR,
) -> dict[str, Any]:
    started = _utc_now()
    errors: list[str] = []
    warnings: list[str] = []
    try:
        issues, dataset = load_jira_issues(jira_csvs=jira_csvs, jira_data_dir=jira_data_dir)
        if not issues:
            errors.append("No usable Jira issues were loaded.")
        if not any(issue.issue_key for issue in issues):
            errors.append("No issue keys were found.")
        if not any(issue.summary for issue in issues):
            warnings.append("No summaries were found.")
        if not any(issue.body for issue in issues):
            errors.append("No Jira descriptions or RAG_TEXT values were found.")
        if dataset["duplicates_merged"]:
            warnings.append(
                f"Merged {dataset['duplicates_merged']} duplicate issue rows across CSV files."
            )
        if not dataset["issues_with_rag_text"]:
            warnings.append(
                "No RAG_TEXT column was found; Description/content fields will be searched instead."
            )
    except Exception as exc:
        issues = []
        dataset = {}
        errors.append(f"{type(exc).__name__}: {exc}")
    return {
        "status": "success" if not errors else "error",
        "tool": "Search_Jira",
        "operation": "validate-dataset",
        "started_at": started,
        "finished_at": _utc_now(),
        "dataset": dataset,
        "sample_issue_keys": [issue.issue_key for issue in issues[:5]],
        "warnings": warnings,
        "errors": errors,
    }


@journaled_tool(
    "Search_Jira",
    input_fields=("analysis_id", "query", "search_mode", "top_k"),
)
def search_jira(
    *,
    analysis_id: str,
    query: str,
    jira_csvs: Sequence[str | Path] | None = None,
    jira_data_dir: str | Path = DEFAULT_JIRA_DATA_DIR,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    search_mode: str = "auto",
    top_k: int = DEFAULT_TOP_K,
    metadata_filters: Mapping[str, Sequence[str] | str] | None = None,
    min_score: float = DEFAULT_MIN_SCORE,
    case_sensitive: bool = False,
    max_content_chars: int = DEFAULT_MAX_CONTENT_CHARS,
    semantic_model_path: str | Path = DEFAULT_SEMANTIC_MODEL,
    semantic_cache_root: str | Path = DEFAULT_CACHE_ROOT,
    use_semantic_cache: bool = True,
    min_auto_exact_results: int = 1,
    output_file: str | Path | None = None,
    overwrite: bool = False,
    semantic_model_factory: Callable[[str | Path], Any] = _default_semantic_model_factory,
) -> dict[str, Any]:
    started = _utc_now()
    analysis = _safe_analysis_id(analysis_id)
    cleaned_query = _clean_scalar(query)
    if not cleaned_query:
        raise ValueError("query must not be empty.")
    mode = str(search_mode or "auto").strip().lower()
    if mode not in SUPPORTED_SEARCH_MODES:
        raise ValueError(f"search_mode must be one of: {', '.join(SUPPORTED_SEARCH_MODES)}")
    if int(top_k) < 1:
        raise ValueError("top_k must be at least 1.")
    if int(max_content_chars) < 100:
        raise ValueError("max_content_chars must be at least 100.")

    issues, dataset = load_jira_issues(jira_csvs=jira_csvs, jira_data_dir=jira_data_dir)
    filtered_issues = [
        issue for issue in issues if _matches_filters(issue, metadata_filters)
    ]
    diagnostics: dict[str, Any] = {
        "dataset_rows_before_filters": len(issues),
        "dataset_rows_after_filters": len(filtered_issues),
        "metadata_filtered_out": len(issues) - len(filtered_issues),
        "search_attempts": [],
    }
    modes_executed: list[str] = []

    if mode == "exact":
        rows, detail = _exact_search(
            filtered_issues,
            cleaned_query,
            case_sensitive=case_sensitive,
            min_score=min_score,
        )
        modes_executed.append("exact")
        diagnostics["search_attempts"].append({"mode": "exact", **detail})
    elif mode == "text":
        rows, detail = _text_search(
            filtered_issues, cleaned_query, min_score=min_score
        )
        modes_executed.append("text")
        diagnostics["search_attempts"].append({"mode": "text", **detail})
    elif mode == "semantic":
        rows, detail = _semantic_search(
            filtered_issues,
            cleaned_query,
            model_path=semantic_model_path,
            cache_root=semantic_cache_root,
            use_cache=use_semantic_cache,
            min_score=min_score,
            semantic_model_factory=semantic_model_factory,
        )
        modes_executed.append("semantic")
        diagnostics["search_attempts"].append({"mode": "semantic", **detail})
    else:
        if _looks_technical(cleaned_query):
            exact_rows, exact_detail = _exact_search(
                filtered_issues,
                cleaned_query,
                case_sensitive=case_sensitive,
                min_score=min_score,
            )
            modes_executed.append("exact")
            diagnostics["search_attempts"].append({"mode": "exact", **exact_detail})
            if len(exact_rows) < int(min_auto_exact_results):
                text_rows, text_detail = _text_search(
                    filtered_issues, cleaned_query, min_score=min_score
                )
                modes_executed.append("text")
                diagnostics["search_attempts"].append({"mode": "text", **text_detail})
                rows = _merge_ranked_rows(exact_rows, text_rows)
            else:
                rows = exact_rows
        else:
            rows, text_detail = _text_search(
                filtered_issues, cleaned_query, min_score=min_score
            )
            modes_executed.append("text")
            diagnostics["search_attempts"].append({"mode": "text", **text_detail})

    selected = rows[: int(top_k)]
    results = [
        _result_from_row(row, rank=index + 1, max_content_chars=int(max_content_chars))
        for index, row in enumerate(selected)
    ]
    diagnostics.update(
        {
            "candidates_before_top_k": len(rows),
            "returned": len(results),
            "requested_top_k": int(top_k),
            "enough_results": len(results) >= int(top_k),
            "no_results": len(results) == 0,
        }
    )

    search_material = json.dumps(
        {
            "analysis_id": analysis,
            "query": cleaned_query,
            "mode": mode,
            "filters": _json_safe(metadata_filters or {}),
            "top_k": int(top_k),
            "started": started,
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    search_id = _stable_hash(search_material, 20)
    if output_file is None:
        destination = (
            Path(output_root).expanduser().resolve()
            / analysis
            / "rag"
            / "retrieval"
            / f"jira_search_{search_id}.json"
        )
    else:
        destination = Path(output_file).expanduser().resolve()

    payload: dict[str, Any] = {
        "status": "success",
        "schema_version": 1,
        "tool": "Search_Jira",
        "search_id": search_id,
        "started_at": started,
        "finished_at": _utc_now(),
        "analysis_id": analysis,
        "query": cleaned_query,
        "search_mode_requested": mode,
        "search_modes_executed": modes_executed,
        "parameters": {
            "top_k": int(top_k),
            "min_score": float(min_score),
            "case_sensitive": bool(case_sensitive),
            "metadata_filters": _json_safe(metadata_filters or {}),
            "max_content_chars": int(max_content_chars),
            "semantic_model_path": str(semantic_model_path) if "semantic" in modes_executed else None,
            "semantic_cache_enabled": bool(use_semantic_cache) if "semantic" in modes_executed else False,
        },
        "dataset": dataset,
        "counts": {
            "issues_loaded": len(issues),
            "issues_after_filters": len(filtered_issues),
            "candidates": len(rows),
            "returned": len(results),
        },
        "retrieval_diagnostics": diagnostics,
        "results": results,
        "output_file": str(destination),
    }
    _atomic_write_json(destination, payload, overwrite=overwrite)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="Search_Jira",
        description=(
            "Read-only retrieval over historical Jira CSV exports. "
            "It never creates or modifies Jira tickets."
        ),
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-dataset", help="Validate Jira CSV exports.")
    validate.add_argument("--jira-csv", action="append", default=None, help="CSV path; repeat for multiple files.")
    validate.add_argument("--jira-data-dir", default=str(DEFAULT_JIRA_DATA_DIR))

    run = subparsers.add_parser("run", help="Search historical Jira issues.")
    run.add_argument("--analysis-id", required=True)
    run.add_argument("--query", required=True)
    run.add_argument("--jira-csv", action="append", default=None, help="CSV path; repeat for multiple files.")
    run.add_argument("--jira-data-dir", default=str(DEFAULT_JIRA_DATA_DIR))
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--output-file", default=None)
    run.add_argument("--search-mode", choices=SUPPORTED_SEARCH_MODES, default="auto")
    run.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    run.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    run.add_argument("--metadata-filter", action="append", default=[], help="Repeat key=value filters. Repeated values for a key use OR semantics.")
    run.add_argument("--case-sensitive", action="store_true")
    run.add_argument("--max-content-chars", type=int, default=DEFAULT_MAX_CONTENT_CHARS)
    run.add_argument("--semantic-model-path", default=str(DEFAULT_SEMANTIC_MODEL))
    run.add_argument("--semantic-cache-root", default=str(DEFAULT_CACHE_ROOT))
    run.add_argument("--no-semantic-cache", action="store_true")
    run.add_argument("--min-auto-exact-results", type=int, default=1)
    run.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    try:
        if args.command == "validate-dataset":
            report = validate_jira_dataset(
                jira_csvs=args.jira_csv,
                jira_data_dir=args.jira_data_dir,
            )
        else:
            report = search_jira(
                analysis_id=args.analysis_id,
                query=args.query,
                jira_csvs=args.jira_csv,
                jira_data_dir=args.jira_data_dir,
                output_root=args.output_root,
                output_file=args.output_file,
                search_mode=args.search_mode,
                top_k=args.top_k,
                metadata_filters=_parse_metadata_filter(args.metadata_filter),
                min_score=args.min_score,
                case_sensitive=args.case_sensitive,
                max_content_chars=args.max_content_chars,
                semantic_model_path=args.semantic_model_path,
                semantic_cache_root=args.semantic_cache_root,
                use_semantic_cache=not args.no_semantic_cache,
                min_auto_exact_results=args.min_auto_exact_results,
                overwrite=args.overwrite,
            )
        print(json.dumps(_json_safe(report), ensure_ascii=False, indent=2))
        return 0 if report.get("status") == "success" else 1
    except Exception as exc:
        error = {
            "status": "error",
            "tool": "Search_Jira",
            "error_type": type(exc).__name__,
            "message": str(exc),
        }
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
