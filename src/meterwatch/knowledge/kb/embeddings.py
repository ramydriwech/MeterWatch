from __future__ import annotations

import logging
import time
from typing import Any, Callable, Sequence
from urllib.parse import urlparse

LOGGER = logging.getLogger("hybrid-kb")

try:
    from langchain_core.embeddings import Embeddings
except ImportError:  # pragma: no cover - diagnostics before optional deps install
    class Embeddings:  # type: ignore[no-redef]
        pass

_ALLOWED_BACKENDS = {"ollama", "sentence-transformers"}
DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def normalize_embedding_backend(value: str) -> str:
    normalized = str(value or "ollama").strip().lower().replace("_", "-")
    aliases = {
        "local-ollama": "ollama",
        "ollama": "ollama",
        "st": "sentence-transformers",
        "hf": "sentence-transformers",
        "sentence-transformers": "sentence-transformers",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in _ALLOWED_BACKENDS:
        raise ValueError(
            "embedding_backend must be one of: " + ", ".join(sorted(_ALLOWED_BACKENDS))
        )
    return normalized


def normalize_embedding_endpoint(backend: str, value: str) -> tuple[str, str, str]:
    normalize_embedding_backend(backend)
    raw = str(value or "").strip().rstrip("/")
    if not raw:
        raise ValueError("The embedding endpoint/ollama host is empty.")
    if "://" not in raw:
        raw = f"http://{raw}"
    parsed = urlparse(raw)
    if not parsed.hostname:
        raise ValueError(f"Invalid embedding endpoint: {value!r}")
    base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}".rstrip("/")
    if base_url.endswith("/api"):
        base_url = base_url[:-4]
    return base_url.rstrip("/"), parsed.hostname, parsed.scheme


def _extract_vector(value: Any) -> list[float]:
    if isinstance(value, list) and value and isinstance(value[0], (float, int)):
        return [float(item) for item in value]
    if isinstance(value, list) and len(value) == 1 and isinstance(value[0], list):
        return [float(item) for item in value[0]]
    if isinstance(value, dict) and "embedding" in value:
        return [float(item) for item in value["embedding"]]
    if isinstance(value, dict) and "embeddings" in value:
        embeddings = value["embeddings"]
        if isinstance(embeddings, list) and embeddings and isinstance(embeddings[0], list):
            return [float(item) for item in embeddings[0]]
    if isinstance(value, dict) and "data" in value:
        data = value["data"]
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return [float(item) for item in data[0]["embedding"]]
    raise ValueError(f"Unsupported embedding response format: {type(value)!r}")


class SentenceTransformerEmbeddings(Embeddings):
    """In-process embeddings with sentence-transformers (no server needed).

    Used by the hosted demo, where no Ollama server is available. The model is
    downloaded from the Hugging Face Hub on first use and cached locally.
    """

    def __init__(self, model: str = DEFAULT_ST_MODEL, batch_size: int = 32):

        self.model = model or DEFAULT_ST_MODEL
        self.batch_size = max(1, int(batch_size))
        self._model = _load_sentence_transformer(self.model)
        dimension = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
        self._dimension = int(dimension())

    def _encode(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode([(text or "").strip()[:6000] for text in texts])

    def embed_query(self, text: str) -> list[float]:
        normalized = (text or "").strip()
        if not normalized:
            raise ValueError("The embedding query is empty.")
        return self._encode([normalized])[0]


_ST_CACHE: dict[str, Any] = {}


def _load_sentence_transformer(name: str) -> Any:
    if name not in _ST_CACHE:
        from sentence_transformers import SentenceTransformer

        _ST_CACHE[name] = SentenceTransformer(name)
    return _ST_CACHE[name]


class LocalOllamaEmbeddings(Embeddings):
    """LangChain-compatible adapter for the official local Ollama `/api/embed` API."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float = 600.0,
        batch_size: int = 16,
        client: Any | None = None,
    ):
        if client is None:
            try:
                import httpx
            except ImportError as exc:  # pragma: no cover
                raise ImportError("Install httpx before using the local Ollama backend.") from exc
            client = httpx.Client(timeout=float(timeout))

        self.base_url = base_url.rstrip("/")
        self.model = str(model).strip()
        self.timeout = float(timeout)
        self.batch_size = max(1, int(batch_size))
        self._client = client
        self._dimension: int | None = None
        probe = self._request(["dimension probe"], retries=3)
        if not probe or not probe[0]:
            raise RuntimeError("Local Ollama returned no embedding for the dimension probe.")
        self._dimension = len(probe[0])
        LOGGER.info(
            "Local Ollama embedding backend ready: model=%s dimension=%d endpoint=%s",
            self.model,
            self._dimension,
            self.base_url,
        )

    @staticmethod
    def _normalize_text(text: str, max_chars: int = 6000) -> str:
        cleaned = (text or "").replace("\x00", "")
        cleaned = cleaned.encode("utf-8", "ignore").decode("utf-8").strip()
        return cleaned[:max_chars]

    def _zero_vector(self) -> list[float]:
        assert self._dimension is not None
        return [0.0] * self._dimension

    def _request(self, texts: Sequence[str], *, retries: int = 4) -> list[list[float]]:
        payload = {
            "model": self.model,
            "input": list(texts),
            "truncate": True,
        }
        last_error: Exception | None = None
        for attempt in range(1, retries + 1):
            try:
                response = self._client.post(f"{self.base_url}/api/embed", json=payload)
                response.raise_for_status()
                data = response.json()
                vectors = data.get("embeddings")
                if not isinstance(vectors, list) or len(vectors) != len(texts):
                    raise ValueError(
                        "Unexpected Ollama response: number of embeddings does not match inputs."
                    )
                parsed = [[float(value) for value in vector] for vector in vectors]
                if any(not vector for vector in parsed):
                    raise ValueError("Ollama returned an empty embedding vector.")
                return parsed
            except Exception as exc:
                last_error = exc
                LOGGER.warning("Local Ollama embed request failed (%d/%d): %r", attempt, retries, exc)
                time.sleep(min(2 * attempt, 8))
        raise RuntimeError(f"Local Ollama embed request failed after retries: {last_error!r}")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._dimension is None:
            raise RuntimeError("Embedding dimension is not initialized.")
        normalized = [self._normalize_text(text) for text in texts]
        output: list[list[float]] = []
        for start in range(0, len(normalized), self.batch_size):
            batch = normalized[start : start + self.batch_size]
            positions = [index for index, text in enumerate(batch) if text]
            nonempty = [batch[index] for index in positions]
            batch_vectors = [self._zero_vector() for _ in batch]
            if nonempty:
                try:
                    vectors = self._request(nonempty)
                except Exception:
                    # A single malformed item should not invalidate the whole product build.
                    vectors = []
                    for text in nonempty:
                        try:
                            vectors.append(self._request([text])[0])
                        except Exception as exc:
                            LOGGER.warning("Using zero vector after local Ollama failure: %r", exc)
                            vectors.append(self._zero_vector())
                for position, vector in zip(positions, vectors):
                    if len(vector) != self._dimension:
                        raise ValueError(
                            f"Embedding dimension mismatch: {len(vector)} != {self._dimension}"
                        )
                    batch_vectors[position] = vector
            output.extend(batch_vectors)
        return output

    def embed_query(self, text: str) -> list[float]:
        normalized = self._normalize_text(text)
        if not normalized:
            raise ValueError("The embedding query is empty.")
        vector = self._request([normalized])[0]
        if len(vector) != self._dimension:
            raise ValueError(
                f"Embedding dimension mismatch: {len(vector)} != {self._dimension}"
            )
        return vector


def create_embeddings(
    *,
    backend: str,
    endpoint: str,
    model: str,
    timeout: float = 600.0,
    skip_bootstrap: bool = False,
    bootstrapper: Callable[[str], None] | None = None,
) -> tuple[Embeddings, dict[str, Any]]:
    """Build the embeddings backend used for indexing and querying the knowledge base.

    ``skip_bootstrap`` and ``bootstrapper`` are accepted for backward compatibility
    with older callers and are ignored.
    """
    selected_backend = normalize_embedding_backend(backend)
    if selected_backend == "sentence-transformers":
        st_model = model if model and ":" not in model else DEFAULT_ST_MODEL
        embeddings: Embeddings = SentenceTransformerEmbeddings(model=st_model)
        return embeddings, {
            "backend": selected_backend,
            "model": st_model,
            "host": None,
            "base_url": None,
            "bootstrap_applied": False,
        }
    base_url, _, _ = normalize_embedding_endpoint(selected_backend, endpoint)
    embeddings = LocalOllamaEmbeddings(base_url=base_url, model=model, timeout=timeout)
    return embeddings, {
        "backend": selected_backend,
        "model": model,
        "host": endpoint,
        "base_url": base_url,
        "bootstrap_applied": False,
    }
