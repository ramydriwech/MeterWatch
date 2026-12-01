from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_:.\\/][A-Za-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_:.\\/]+")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(value: Any) -> str:
    return _SPACE_RE.sub(" ", str(value or "").strip().lower())


def separator_normalized(value: Any) -> str:
    text = normalize_text(value)
    return _SPACE_RE.sub(" ", re.sub(r"[-_:.\\/]+", " ", text)).strip()


def tokenize(value: Any) -> list[str]:
    text = normalize_text(value)
    output: list[str] = []
    for token in _TOKEN_RE.findall(text):
        output.append(token)
        for part in _SPLIT_RE.split(token):
            if part and part != token:
                output.append(part)
    return output


def _safe_cosine(vectorizer: TfidfVectorizer, query: str, documents: Sequence[str]) -> np.ndarray:
    if not documents:
        return np.zeros(0, dtype=np.float64)
    try:
        matrix = vectorizer.fit_transform([query, *documents])
    except ValueError:
        return np.zeros(len(documents), dtype=np.float64)
    return cosine_similarity(matrix[0:1], matrix[1:]).reshape(-1)


def lexical_components(query: str, documents: Sequence[str]) -> list[dict[str, Any]]:
    query_text = normalize_text(query)
    docs = [normalize_text(value) for value in documents]

    word_scores = _safe_cosine(
        TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            token_pattern=r"(?u)\b[\w:./-]+\b",
            sublinear_tf=True,
        ),
        query_text,
        docs,
    )
    char_scores = _safe_cosine(
        TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
        ),
        query_text,
        docs,
    )

    query_tokens = set(tokenize(query_text))
    query_separator = separator_normalized(query_text)
    rows: list[dict[str, Any]] = []
    for index, document in enumerate(docs):
        document_tokens = set(tokenize(document))
        matched = sorted(query_tokens.intersection(document_tokens))
        coverage = len(matched) / len(query_tokens) if query_tokens else 0.0
        exact_phrase = 1.0 if query_text and query_text in document else 0.0
        separator_phrase = (
            1.0
            if query_separator and query_separator in separator_normalized(document)
            else 0.0
        )
        phrase_score = max(exact_phrase, separator_phrase)
        composite = (
            0.45 * float(word_scores[index])
            + 0.25 * float(char_scores[index])
            + 0.20 * float(coverage)
            + 0.10 * phrase_score
        )
        rows.append(
            {
                "lexical_score": float(np.clip(composite, 0.0, 1.0)),
                "word_tfidf_cosine": float(word_scores[index]),
                "char_tfidf_cosine": float(char_scores[index]),
                "query_token_coverage": float(coverage),
                "exact_phrase": bool(exact_phrase),
                "separator_normalized_phrase": bool(separator_phrase),
                "matched_query_terms": matched,
            }
        )
    return rows


def minmax_normalize(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    numbers = np.asarray([float(value) for value in values], dtype=np.float64)
    finite = np.isfinite(numbers)
    if not finite.any():
        return [0.0] * len(numbers)
    valid = numbers[finite]
    minimum = float(valid.min())
    maximum = float(valid.max())
    output = np.zeros_like(numbers)
    if math.isclose(minimum, maximum):
        output[finite] = 1.0 if maximum > 0 else 0.5
    else:
        output[finite] = (numbers[finite] - minimum) / (maximum - minimum)
    return [float(np.clip(value, 0.0, 1.0)) for value in output]


def original_rank_prior(rank: Any) -> float:
    try:
        numeric = int(rank)
    except (TypeError, ValueError):
        return 0.0
    if numeric <= 0:
        return 0.0
    return 1.0 / float(numeric)


def apply_cross_encoder(
    *,
    model: Any,
    query: str,
    documents: Sequence[str],
    batch_size: int,
) -> tuple[list[float], list[float]]:
    pairs = [(query, document) for document in documents]
    raw = model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
    array = np.asarray(raw, dtype=np.float64).reshape(-1)
    if len(array) != len(documents):
        raise ValueError(
            "Cross-encoder returned an unexpected number of scores: "
            f"{len(array)} != {len(documents)}"
        )
    raw_scores = [float(value) for value in array]
    return raw_scores, minmax_normalize(raw_scores)


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [json_safe(item) for item in value]
    return str(value)
