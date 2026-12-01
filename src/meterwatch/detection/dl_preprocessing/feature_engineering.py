from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

from .artifacts import ArtifactBundle
from .config import (
    CLOCK_ADJUSTMENT_CODES,
    CRITICAL_EVENT_CODES,
    EMBEDDING_FEATURES,
    NUMERIC_FEATURES,
    PCA_DIM,
    RAW_EMBEDDING_DIM,
    WINDOWS_SECONDS,
)


def _encode_with_oov(encoder: Any, values: pd.Series) -> tuple[np.ndarray, list[str]]:
    classes = [str(value) for value in getattr(encoder, "classes_", [])]
    mapping = {value: index for index, value in enumerate(classes)}
    text_values = values.astype(str)
    encoded = np.asarray([mapping.get(value, -1) for value in text_values], dtype=np.int32)
    unknown = sorted({value for value in text_values if value not in mapping})
    return encoded, unknown


def _safe_kurtosis(values: np.ndarray) -> float:
    if len(values) < 4:
        return math.nan
    std = float(values.std())
    if std < 1e-8:
        return math.nan
    centred = (values - float(values.mean())) / std
    return float(np.mean(centred ** 4) - 3.0)


def _rolling_stats(
    timestamps: np.ndarray,
    event_ids: np.ndarray,
    log_ids: np.ndarray,
    window_seconds: int,
) -> dict[str, np.ndarray]:
    n = len(timestamps)
    count = np.zeros(n, dtype=np.int32)
    count_log = np.zeros(n, dtype=np.int32)
    count_event = np.zeros(n, dtype=np.int32)
    mean_ia = np.full(n, np.nan, dtype=np.float32)
    std_ia = np.full(n, np.nan, dtype=np.float32)
    kurt_ia = np.full(n, np.nan, dtype=np.float32)
    min_ia = np.full(n, np.nan, dtype=np.float32)
    max_ia = np.full(n, np.nan, dtype=np.float32)
    count_intervals = np.zeros(n, dtype=np.int32)

    for index in range(n):
        current = timestamps[index]
        if np.isnan(current):
            continue
        low = int(np.searchsorted(timestamps, current - window_seconds, side="left"))
        high = index + 1
        window_ts = timestamps[low:high]
        window_events = event_ids[low:high]
        window_logs = log_ids[low:high]

        count[index] = high - low
        count_log[index] = int(np.sum(window_logs == log_ids[index]))
        count_event[index] = int(np.sum(window_events == event_ids[index]))

        if len(window_ts) >= 2:
            intervals = np.diff(window_ts)
            intervals = intervals[intervals > 0]
            if len(intervals):
                count_intervals[index] = len(intervals)
                mean_ia[index] = float(intervals.mean())
                std_ia[index] = float(intervals.std()) if len(intervals) > 1 else 0.0
                kurt_ia[index] = _safe_kurtosis(intervals)
                min_ia[index] = float(intervals.min())
                max_ia[index] = float(intervals.max())

    return {
        "count": count,
        "count_log": count_log,
        "count_event": count_event,
        "mean_ia": mean_ia,
        "std_ia": std_ia,
        "kurt_ia": kurt_ia,
        "min_ia": min_ia,
        "max_ia": max_ia,
        "count_intervals": count_intervals,
    }


def _add_rolling_features(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Preserve the historical DL feature semantics: rolling statistics are
    computed in timestamp order. event_index remains attached to every row and
    is later used to restore canonical AnalysisUnit order for the model tensor.
    """
    parts = []
    for _, group in frame.groupby("cosemlogical_name", sort=False):
        group = group.sort_values("ts", na_position="last").reset_index(drop=True)
        ts = group["ts"].to_numpy(dtype=np.float64)
        events = group["event_type_idx"].to_numpy(dtype=np.int32)
        logs = group["log_type_idx"].to_numpy(dtype=np.int32)

        for name, seconds in WINDOWS_SECONDS.items():
            stats = _rolling_stats(ts, events, logs, seconds)
            group[f"count_{name}"] = stats["count"]
            group[f"count_{name}_sameLogtype"] = stats["count_log"]
            group[f"same_event_count_{name}"] = stats["count_event"]
            group[f"mean_interarrival_{name}"] = stats["mean_ia"]
            group[f"std_interarrival_{name}"] = stats["std_ia"]
            group[f"kurt_interarrival_{name}"] = stats["kurt_ia"]
            group[f"min_interarrival_{name}"] = stats["min_ia"]
            group[f"max_interarrival_{name}"] = stats["max_ia"]
            group[f"count_intervals_{name}"] = stats["count_intervals"]
            denom = np.maximum(stats["count"], 1).astype(np.float32)
            group[f"same_event_share_{name}"] = stats["count_event"] / denom
            group[f"same_logtype_share_{name}"] = stats["count_log"] / denom

        parts.append(group)

    if not parts:
        return frame
    return pd.concat(parts, ignore_index=True).sort_values(
        ["cosemlogical_name", "ts"], na_position="last"
    ).reset_index(drop=True)


def _parse_embedding(value: Any, dimension: int = RAW_EMBEDDING_DIM) -> np.ndarray:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.zeros(dimension, dtype=np.float32)

    if isinstance(value, np.ndarray):
        array = value.astype(np.float32).reshape(-1)
    elif isinstance(value, (list, tuple)):
        array = np.asarray(value, dtype=np.float32).reshape(-1)
    elif isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in {"nan", "none"}:
            return np.zeros(dimension, dtype=np.float32)
        try:
            array = np.asarray(ast.literal_eval(text), dtype=np.float32).reshape(-1)
        except Exception:
            cleaned = re.sub(r"[\[\]\(\),]", " ", text)
            try:
                array = np.asarray([float(item) for item in cleaned.split()], dtype=np.float32)
            except Exception:
                return np.zeros(dimension, dtype=np.float32)
    else:
        return np.zeros(dimension, dtype=np.float32)

    if len(array) >= dimension:
        return array[:dimension]
    output = np.zeros(dimension, dtype=np.float32)
    output[:len(array)] = array
    return output


def _normalise_event_label(series: pd.Series) -> pd.Series:
    split = series.astype(str).str.split(":", n=1, expand=True)
    if split.shape[1] > 1:
        label = split[1].fillna(split[0])
    else:
        label = split[0]
    return label.astype(str).str.strip().str.lower()


def _load_embedding_reference(path: Optional[str | Path]) -> Optional[pd.DataFrame]:
    if path is None:
        return None
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Embedding reference not found: {source}")
    if source.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(source)
    else:
        frame = pd.read_csv(source, low_memory=False)
    if "event_name" not in frame.columns:
        raise ValueError("Embedding reference must contain an 'event_name' column.")
    frame = frame.copy()
    frame["event_name2"] = frame["event_name"].astype(str).str.strip().str.lower()
    return frame.drop_duplicates("event_name2", keep="first")


def build_features(
    raw_events: pd.DataFrame,
    artifacts: ArtifactBundle,
    *,
    embeddings_file: Optional[str | Path] = None,
) -> tuple[pd.DataFrame, dict]:
    required_identity = {
        "event_index", "event_uid", "timestamp", "event_name",
        "cosemlogical_name", "meter_type", "product", "log_type",
    }
    missing_identity = sorted(required_identity - set(raw_events.columns))
    if missing_identity:
        raise ValueError("Canonical DL rows are missing: " + ", ".join(missing_identity))

    frame = raw_events.copy()
    if frame["event_index"].duplicated().any():
        raise ValueError("event_index must be unique before DL feature engineering.")

    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce", utc=True)
    frame["ts"] = (
        frame["timestamp"].astype("int64") // 10 ** 9
    ).where(frame["timestamp"].notna(), other=np.nan)

    minimum_valid = pd.Timestamp("2015-01-01", tz="UTC")
    frame["is_invalid_clock"] = (
        frame["timestamp"].isna() | frame["timestamp"].lt(minimum_valid)
    ).astype(np.int8)

    # Historical feature pipeline semantics: chronological feature computation.
    frame = frame.sort_values(
        ["cosemlogical_name", "ts"], na_position="last"
    ).reset_index(drop=True)

    valid = frame["is_invalid_clock"] == 0
    timestamps = frame.loc[valid, "timestamp"]
    frame["year"] = 0
    frame["month"] = 0
    frame["day"] = 0
    frame["hour"] = 0
    frame["minute"] = 0
    frame["second"] = 0
    frame["dayofweek"] = 0
    frame["is_weekend"] = 0
    frame["hour_sin"] = 0.0
    frame["hour_cos"] = 0.0
    frame["is_holiday"] = 0
    frame["is_workday"] = 0

    frame.loc[valid, "year"] = timestamps.dt.year
    frame.loc[valid, "month"] = timestamps.dt.month
    frame.loc[valid, "day"] = timestamps.dt.day
    frame.loc[valid, "hour"] = timestamps.dt.hour
    frame.loc[valid, "minute"] = timestamps.dt.minute
    frame.loc[valid, "second"] = timestamps.dt.second
    frame.loc[valid, "dayofweek"] = timestamps.dt.dayofweek
    frame.loc[valid, "is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype(np.int8)
    frame.loc[valid, "hour_sin"] = np.sin(2 * np.pi * frame.loc[valid, "hour"].astype(float) / 24)
    frame.loc[valid, "hour_cos"] = np.cos(2 * np.pi * frame.loc[valid, "hour"].astype(float) / 24)

    try:
        import holidays
        years = sorted(set(timestamps.dt.year.dropna().astype(int).tolist()))
        calendar = holidays.Tunisia(years=years) if years else {}
        holiday_dates = set(calendar.keys())
        frame.loc[valid, "is_holiday"] = timestamps.dt.date.isin(holiday_dates).astype(np.int8)
    except Exception:
        frame["is_holiday"] = np.int8(0)

    frame.loc[valid, "is_workday"] = (
        (frame.loc[valid, "is_weekend"] == 0)
        & (frame.loc[valid, "is_holiday"] == 0)
    ).astype(np.int8)

    date_key = frame["timestamp"].dt.date.astype(str)
    frame["daily_event_count"] = (
        frame.groupby(["cosemlogical_name", date_key])["event_name"]
        .transform("count")
        .fillna(0)
        .astype(np.int32)
    )

    split = frame["event_name"].astype(str).str.split(":", n=1, expand=True)
    frame["event_code"] = pd.to_numeric(split[0], errors="coerce")
    frame["event_name2"] = _normalise_event_label(frame["event_name"])
    frame["is_critical_event"] = frame["event_code"].isin(CRITICAL_EVENT_CODES).astype(np.int8)
    frame["is_clock_adjustment"] = frame["event_code"].isin(CLOCK_ADJUSTMENT_CODES).astype(np.int8)

    frame["ts_prev"] = frame.groupby("cosemlogical_name")["ts"].shift(1)
    frame["ts_next"] = frame.groupby("cosemlogical_name")["ts"].shift(-1)
    frame["time_delta_prev"] = frame["ts"] - frame["ts_prev"]
    frame["time_delta_next"] = frame["ts_next"] - frame["ts"]
    frame["is_time_rollback"] = (
        (frame["time_delta_prev"] < 0)
        & (frame["is_clock_adjustment"] == 0)
    ).astype(np.int8)
    frame.loc[frame["time_delta_prev"] <= 0, "time_delta_prev"] = np.nan
    frame.loc[frame["time_delta_next"] <= 0, "time_delta_next"] = np.nan

    log_encoded, unknown_logs = _encode_with_oov(artifacts.le_log, frame["log_type"])
    meter_encoded, unknown_meters = _encode_with_oov(artifacts.le_meter, frame["meter_type"])
    event_encoded, unknown_events = _encode_with_oov(artifacts.le_event, frame["event_name2"])
    frame["log_type_idx"] = log_encoded.astype(np.int16)
    frame["meter_type_idx"] = meter_encoded.astype(np.int16)
    frame["event_type_idx"] = event_encoded.astype(np.int32)

    frame = _add_rolling_features(frame)
    frame["ewma_interarrival_0.3"] = (
        frame.groupby("cosemlogical_name")["time_delta_prev"]
        .transform(lambda values: values.ewm(alpha=0.3, adjust=False, ignore_na=True).mean())
        .astype(np.float32)
    )

    reference = _load_embedding_reference(embeddings_file)
    coverage = {}
    for column in EMBEDDING_FEATURES:
        lookup = {}
        if reference is not None and column in reference.columns:
            lookup = reference.set_index("event_name2")[column].to_dict()
        mapped = []
        matched = 0
        for event_name in frame["event_name2"]:
            value = lookup.get(event_name)
            if value is not None and not (isinstance(value, float) and np.isnan(value)):
                matched += 1
            mapped.append(_parse_embedding(value).tolist())
        frame[column] = mapped
        coverage[column] = {
            "matched_rows": matched,
            "total_rows": len(frame),
            "coverage_ratio": matched / len(frame) if len(frame) else 0.0,
        }

    diagnostics = {
        "unknown_categories": {
            "events": unknown_events,
            "logs": unknown_logs,
            "meters": unknown_meters,
        },
        "unknown_counts": {
            "events": int(np.sum(event_encoded == -1)),
            "logs": int(np.sum(log_encoded == -1)),
            "meters": int(np.sum(meter_encoded == -1)),
        },
        "embedding_reference": str(Path(embeddings_file).expanduser().resolve()) if embeddings_file else None,
        "embedding_coverage": coverage,
        "feature_computation_order": "timestamp_order",
        "sequence_tensor_order": "restored_from_analysis_unit_event_indices",
    }
    return frame, diagnostics


def _load_training_medians(path: Optional[str | Path]) -> dict[str, float]:
    if path is None:
        return {}
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Training metadata not found: {source}")
    payload = json.loads(source.read_text(encoding="utf-8"))
    medians = payload.get("numeric_medians", payload.get("medians", {}))
    if not isinstance(medians, dict):
        return {}
    return {
        str(key): float(value)
        for key, value in medians.items()
        if isinstance(value, (int, float))
    }


def scale_features(
    features: pd.DataFrame,
    artifacts: ArtifactBundle,
    *,
    training_metadata: Optional[str | Path] = None,
) -> tuple[np.ndarray, dict]:
    missing_numeric = [name for name in NUMERIC_FEATURES if name not in features.columns]
    if missing_numeric:
        raise ValueError("Missing required numeric features: " + ", ".join(missing_numeric))

    numeric = features[NUMERIC_FEATURES].copy().replace([np.inf, -np.inf], np.nan)
    training_medians = _load_training_medians(training_metadata)
    used_medians = {}
    for column in NUMERIC_FEATURES:
        if column in training_medians:
            median = training_medians[column]
        else:
            non_null = numeric[column].dropna()
            median = float(non_null.median()) if not non_null.empty else 0.0
        numeric[column] = numeric[column].fillna(median)
        used_medians[column] = median

    numeric_matrix = numeric.astype(np.float32).to_numpy()
    embedding_parts = []
    for column in EMBEDDING_FEATURES:
        if column not in features.columns:
            raw = np.zeros((len(features), RAW_EMBEDDING_DIM), dtype=np.float32)
        else:
            raw = np.stack([_parse_embedding(value) for value in features[column]]).astype(np.float32)
        pca = artifacts.pca_objects.get(column)
        if pca is None:
            raise ValueError(f"Missing PCA object for {column}.")
        reduced = pca.transform(raw).astype(np.float32)
        if reduced.shape[1] < PCA_DIM:
            reduced = np.hstack([
                reduced,
                np.zeros((len(reduced), PCA_DIM - reduced.shape[1]), dtype=np.float32),
            ])
        elif reduced.shape[1] > PCA_DIM:
            reduced = reduced[:, :PCA_DIM]
        embedding_parts.append(reduced)

    embedding_matrix = np.hstack(embedding_parts).astype(np.float32)
    combined = np.hstack([numeric_matrix, embedding_matrix]).astype(np.float32)
    expected = int(getattr(artifacts.scaler, "n_features_in_", -1))
    if combined.shape[1] != expected:
        raise ValueError(
            f"Feature dimension mismatch: built {combined.shape[1]}, scaler expects {expected}."
        )
    scaled = artifacts.scaler.transform(combined).astype(np.float32)

    metadata = {
        "num_features": NUMERIC_FEATURES,
        "embedding_features": EMBEDDING_FEATURES,
        "numeric_feature_count": len(NUMERIC_FEATURES),
        "embedding_feature_count": len(EMBEDDING_FEATURES),
        "pca_dimension": PCA_DIM,
        "nb_features": combined.shape[1],
        "imputation_source": (
            "training_metadata_and_local_fallback" if training_metadata else "local_medians"
        ),
        "used_medians": used_medians,
    }
    return scaled, metadata
