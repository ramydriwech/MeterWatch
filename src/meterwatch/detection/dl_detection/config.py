from __future__ import annotations

MODEL_CONFIG = {
    "architecture": "lstm_transformer",
    "window_size": 20,
    "input_dim": 386,
    "latent_dim": 64,
    "lstm_units": (128, 64),
    "num_heads": 4,
    "ff_dim": 128,
    "n_transformer_layers": 2,
    "dropout_rate": 0.1,
}

TOOL_VERSION = "2.0.0-canonical-aligned"
DL_RESULT_SCHEMA_VERSION = "1.0"
DEFAULT_BATCH_SIZE = 128
DEFAULT_THRESHOLD_PERCENTILE = 95.0
DEFAULT_SCORE_AGGREGATION = "max"
SUPPORTED_AGGREGATIONS = {"max", "mean", "median"}
