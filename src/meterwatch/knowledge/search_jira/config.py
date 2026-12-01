from __future__ import annotations

from pathlib import Path

DEFAULT_JIRA_DATA_DIR = Path("sample_data/jira")
DEFAULT_OUTPUT_ROOT = Path("data/processed")
DEFAULT_CACHE_ROOT = Path("data/cache/search_jira")
DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.0
DEFAULT_MAX_CONTENT_CHARS = 6000
DEFAULT_SEMANTIC_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_KNOWN_PRODUCTS = ("VOLTA", "NORDA", "SOLIS")
DEFAULT_KNOWN_METER_TYPES = ("MX100", "MX300", "MX500")
SUPPORTED_SEARCH_MODES = ("auto", "exact", "text", "semantic")
