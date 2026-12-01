from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

LEXICAL_INDEX_FILENAME = "lexical_index.pkl"
LEXICAL_SCHEMA_VERSION = 1
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

# Preserve complete technical identifiers while also indexing their components.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-_:.\\/][A-Za-z0-9]+)*")
_SPLIT_RE = re.compile(r"[-_:.\\/]+")


def tokenize_technical_text(text: str) -> list[str]:
    """Tokenize prose and technical identifiers deterministically.

    Example:
        FW_VERIFICATION_FAILED ->
        ["fw_verification_failed", "fw", "verification", "failed"]
    """
    tokens: list[str] = []
    for raw_token in _TOKEN_RE.findall(str(text or "").lower()):
        tokens.append(raw_token)
        parts = [part for part in _SPLIT_RE.split(raw_token) if part]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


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


def _document_payload(document: Any) -> dict[str, Any]:
    if isinstance(document, Mapping):
        content = str(document.get("page_content") or document.get("content") or "")
        metadata_raw = document.get("metadata") or {}
    else:
        content = str(getattr(document, "page_content", "") or "")
        metadata_raw = getattr(document, "metadata", None) or {}
    metadata = dict(metadata_raw) if isinstance(metadata_raw, Mapping) else {}
    return {
        "page_content": content,
        "metadata": _json_safe(metadata),
    }


def create_lexical_index_payload(
    documents: Sequence[Any] | Iterable[Any],
    *,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> dict[str, Any]:
    docs = [_document_payload(document) for document in documents]
    tokenized_corpus = [tokenize_technical_text(doc["page_content"]) for doc in docs]
    term_frequencies = [dict(Counter(tokens)) for tokens in tokenized_corpus]
    document_lengths = [len(tokens) for tokens in tokenized_corpus]

    document_frequencies: Counter[str] = Counter()
    for tokens in tokenized_corpus:
        document_frequencies.update(set(tokens))

    document_count = len(docs)
    average_document_length = (
        sum(document_lengths) / document_count if document_count else 0.0
    )

    return {
        "schema_version": LEXICAL_SCHEMA_VERSION,
        "algorithm": "bm25_okapi",
        "parameters": {"k1": float(k1), "b": float(b)},
        "tokenizer": {
            "name": "technical_identifier_tokenizer",
            "lowercase": True,
            "preserve_full_identifier": True,
            "split_separators": "-_:.\\/",
        },
        "document_count": document_count,
        "average_document_length": float(average_document_length),
        "documents": docs,
        "document_lengths": document_lengths,
        "document_frequencies": dict(document_frequencies),
        "term_frequencies": term_frequencies,
    }


def validate_lexical_index_payload(payload: Any) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(payload, Mapping):
        return False, ["lexical index payload must be a mapping"]

    required = {
        "schema_version",
        "algorithm",
        "parameters",
        "document_count",
        "average_document_length",
        "documents",
        "document_lengths",
        "document_frequencies",
        "term_frequencies",
    }
    missing = sorted(required.difference(payload.keys()))
    if missing:
        errors.append("missing fields: " + ", ".join(missing))
        return False, errors

    documents = payload.get("documents")
    lengths = payload.get("document_lengths")
    term_frequencies = payload.get("term_frequencies")
    if not isinstance(documents, list):
        errors.append("documents must be a list")
    if not isinstance(lengths, list):
        errors.append("document_lengths must be a list")
    if not isinstance(term_frequencies, list):
        errors.append("term_frequencies must be a list")

    if not errors:
        expected = int(payload.get("document_count") or 0)
        if len(documents) != expected:
            errors.append("document_count does not match documents length")
        if len(lengths) != expected:
            errors.append("document_count does not match document_lengths length")
        if len(term_frequencies) != expected:
            errors.append("document_count does not match term_frequencies length")

    if str(payload.get("algorithm")) != "bm25_okapi":
        errors.append("unsupported lexical algorithm")

    return not errors, errors


def save_lexical_index(payload: Mapping[str, Any], output_path: str | Path) -> Path:
    valid, errors = validate_lexical_index_payload(payload)
    if not valid:
        raise ValueError("Invalid lexical index payload: " + "; ".join(errors))
    path = Path(output_path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("wb") as stream:
        pickle.dump(dict(payload), stream, protocol=pickle.HIGHEST_PROTOCOL)
    temp_path.replace(path)
    return path


def load_lexical_index(input_path: str | Path) -> dict[str, Any]:
    path = Path(input_path).expanduser().resolve()
    with path.open("rb") as stream:
        payload = pickle.load(stream)  # trusted project-generated KB file only
    valid, errors = validate_lexical_index_payload(payload)
    if not valid:
        raise ValueError("Invalid lexical index payload: " + "; ".join(errors))
    return dict(payload)


def build_lexical_index(
    documents: Sequence[Any] | Iterable[Any],
    output_path: str | Path,
    *,
    k1: float = DEFAULT_BM25_K1,
    b: float = DEFAULT_BM25_B,
) -> dict[str, Any]:
    payload = create_lexical_index_payload(documents, k1=k1, b=b)
    path = save_lexical_index(payload, output_path)
    return {
        "algorithm": payload["algorithm"],
        "schema_version": payload["schema_version"],
        "document_count": payload["document_count"],
        "average_document_length": payload["average_document_length"],
        "parameters": payload["parameters"],
        "output_file": str(path),
        "size_bytes": path.stat().st_size,
    }


def bm25_scores(payload: Mapping[str, Any], query: str) -> list[float]:
    """Compute BM25 Okapi scores from a validated persisted payload."""
    valid, errors = validate_lexical_index_payload(payload)
    if not valid:
        raise ValueError("Invalid lexical index payload: " + "; ".join(errors))

    query_tokens = tokenize_technical_text(query)
    document_count = int(payload["document_count"])
    if not query_tokens or document_count == 0:
        return [0.0] * document_count

    params = payload.get("parameters") or {}
    k1 = float(params.get("k1", DEFAULT_BM25_K1))
    b = float(params.get("b", DEFAULT_BM25_B))
    avgdl = float(payload.get("average_document_length") or 0.0)
    lengths = payload["document_lengths"]
    dfs = payload["document_frequencies"]
    tfs = payload["term_frequencies"]

    scores = [0.0] * document_count
    for token in dict.fromkeys(query_tokens):
        df = int(dfs.get(token, 0))
        if df <= 0:
            continue
        # rank_bm25-compatible positive-idf variant with +1 stabilization.
        idf = math.log(1.0 + (document_count - df + 0.5) / (df + 0.5))
        for index in range(document_count):
            frequency = int(tfs[index].get(token, 0))
            if frequency <= 0:
                continue
            length = float(lengths[index])
            norm = 1.0 - b + b * (length / avgdl if avgdl > 0 else 0.0)
            denominator = frequency + k1 * norm
            if denominator > 0:
                scores[index] += idf * (frequency * (k1 + 1.0)) / denominator
    return scores
