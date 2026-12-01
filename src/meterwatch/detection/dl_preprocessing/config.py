from __future__ import annotations

NUMERIC_FEATURES = [
    "ts", "hour_sin", "hour_cos", "minute", "second", "dayofweek",
    "is_weekend", "is_workday", "is_holiday", "is_invalid_clock",
    "log_type_idx", "meter_type_idx", "daily_event_count",
    "time_delta_prev", "time_delta_next",
    "count_5min", "count_5min_sameLogtype", "same_event_count_5min",
    "mean_interarrival_5min", "std_interarrival_5min", "kurt_interarrival_5min",
    "count_intervals_5min", "same_event_share_5min", "same_logtype_share_5min",
    "count_10min", "count_10min_sameLogtype", "same_event_count_10min",
    "mean_interarrival_10min", "std_interarrival_10min",
    "count_intervals_10min", "same_event_share_10min", "same_logtype_share_10min",
    "count_15min", "count_15min_sameLogtype", "same_event_count_15min",
    "mean_interarrival_15min", "count_intervals_15min",
    "count_30min", "count_30min_sameLogtype", "same_event_count_30min",
    "mean_interarrival_30min", "count_intervals_30min",
    "count_1h", "count_1h_sameLogtype", "same_event_count_1h",
    "mean_interarrival_1h", "std_interarrival_1h",
    "count_intervals_1h", "same_event_share_1h", "same_logtype_share_1h",
    "count_6h", "count_6h_sameLogtype", "same_event_count_6h",
    "mean_interarrival_6h", "count_intervals_6h",
    "count_24h", "count_24h_sameLogtype", "same_event_count_24h",
    "mean_interarrival_24h", "count_intervals_24h",
    "count_7d", "count_7d_sameLogtype", "same_event_count_7d",
    "mean_interarrival_7d", "count_intervals_7d",
    "ewma_interarrival_0.3",
]

EMBEDDING_FEATURES = [
    "event_name_embedding",
    "description_embedding",
    "trigger_and_possible_causes_embedding",
    "impact_and_required_actions_embedding",
    "configuration_objects_embedding",
]

WINDOWS_SECONDS = {
    "5min": 5 * 60,
    "10min": 10 * 60,
    "15min": 15 * 60,
    "30min": 30 * 60,
    "1h": 60 * 60,
    "6h": 6 * 60 * 60,
    "24h": 24 * 60 * 60,
    "7d": 7 * 24 * 60 * 60,
}

WINDOW_SIZE = 20
STRIDE = 5
RAW_EMBEDDING_DIM = 384
PCA_DIM = 64

CRITICAL_EVENT_CODES = {6, 12, 13, 14, 15, 16, 68}
CLOCK_ADJUSTMENT_CODES = {4, 5}
