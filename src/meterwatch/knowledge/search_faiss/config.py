from __future__ import annotations

DEFAULT_KNOWLEDGE_BASE_ROOT = "knowledge_base"
DEFAULT_OUTPUT_ROOT = "data/processed"
DEFAULT_EMBEDDING_BACKEND = "ollama"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:v1.5"
DEFAULT_TOP_K = 5
DEFAULT_OVERFETCH_FACTOR = 3
DEFAULT_TIMEOUT_SECONDS = 600.0
DEFAULT_EXCLUDED_SOURCE_TYPES = ("jira",)
DEFAULT_RRF_K = 60
REQUIRED_INDEX_FILES = ("index.faiss", "index.pkl")
LEXICAL_INDEX_FILE = "lexical_index.pkl"
