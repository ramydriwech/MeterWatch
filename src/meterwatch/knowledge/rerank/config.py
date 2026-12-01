from __future__ import annotations

from pathlib import Path

TOOL_NAME = "Rerank_Evidence"
SCHEMA_VERSION = 1
DEFAULT_OUTPUT_ROOT = Path("data/processed")
DEFAULT_RERANK_MODE = "lexical"
DEFAULT_TOP_K = 5
DEFAULT_CANDIDATE_LIMIT = 50
DEFAULT_MAX_CONTENT_CHARS = 30000
DEFAULT_MIN_SCORE = 0.0
DEFAULT_ORIGINAL_RANK_WEIGHT = 0.05
DEFAULT_LEXICAL_WEIGHT = 0.45
DEFAULT_CROSS_ENCODER_WEIGHT = 0.50
DEFAULT_CROSS_ENCODER_BATCH_SIZE = 16
SUPPORTED_MODES = ("lexical", "cross_encoder", "hybrid", "auto")
SUPPORTED_SOURCE_TYPES = ("spec", "rule", "event", "jira", "unknown")
