from __future__ import annotations

from pathlib import Path

DEFAULT_KNOWLEDGE_BASE_ROOT = Path("knowledge_base")
DEFAULT_JIRA_DATA_DIR = Path("data/jira_data")
DEFAULT_OUTPUT_ROOT = Path("data/processed")
DEFAULT_BEFORE = 1
DEFAULT_AFTER = 1
DEFAULT_TOP_N = 5
DEFAULT_MAX_EXPANDED_CHARS = 30000
LEXICAL_INDEX_FILE = "lexical_index.pkl"
SUPPORTED_SOURCE_TYPES = ("spec", "rule", "event", "jira", "unknown")
