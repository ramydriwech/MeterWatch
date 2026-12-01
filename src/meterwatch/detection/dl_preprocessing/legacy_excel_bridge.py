from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pandas as pd


TIME_KEYS = [
    "timestamp", "time", "date", "datetime", "horod", "ts", "heure", "horaire"
]
EVENT_KEYS = [
    "event", "type", "message", "log", "description", "code",
    "status", "etat", "valeur", "value", "name",
]


def _normalise_columns(columns):
    return [
        re.sub(r"\s+", "_", str(column).strip().lower())
        for column in columns
    ]


def detect_timestamp_column(frame: pd.DataFrame) -> str | None:
    """Logic adapted from the supplied 01_data_loading_inference.py."""
    mapping = dict(zip(_normalise_columns(frame.columns), frame.columns))
    candidates = [
        mapping[column]
        for column in mapping
        if any(key in column for key in TIME_KEYS)
    ]
    if candidates:
        for candidate in candidates:
            lowered = str(candidate).lower()
            if "timestamp" in lowered or "datetime" in lowered:
                return candidate
        return candidates[0]

    best_column = None
    best_score = 0.0
    for column in frame.columns:
        sample = frame[column].dropna().astype(str).head(200)
        if sample.empty:
            continue
        score = pd.to_datetime(
            sample,
            errors="coerce",
            utc=True,
        ).notna().mean()
        if score > best_score:
            best_score = float(score)
            best_column = column
    return best_column if best_score >= 0.6 else None


def detect_event_column(
    frame: pd.DataFrame,
    timestamp_column: str | None = None,
) -> str | None:
    """Logic adapted from the supplied 01_data_loading_inference.py."""
    mapping = dict(zip(_normalise_columns(frame.columns), frame.columns))
    candidates = [
        mapping[column]
        for column in mapping
        if any(key in column for key in EVENT_KEYS)
        and mapping[column] != timestamp_column
    ]
    if candidates:
        return max(
            candidates,
            key=lambda column: int(frame[column].notna().sum()),
        )
    other_columns = [
        column for column in frame.columns
        if column != timestamp_column
    ]
    return other_columns[0] if other_columns else None


def _extract_and_merge_logs(documents: list[dict[str, Any]]) -> dict[str, list]:
    """
    Historical JSON-to-Excel behaviour:
    merge every top-level [timestamp, event] block by log name.
    """
    merged: dict[str, list] = {}
    for document in documents:
        if not isinstance(document, dict):
            continue
        for key, value in document.items():
            if not isinstance(value, list) or not value:
                continue
            first = value[0]
            if not isinstance(first, (list, tuple)) or len(first) < 2:
                continue
            merged.setdefault(str(key), []).extend(value)
    return merged


def _clean_log_events(events: list) -> pd.DataFrame:
    timestamps = []
    event_names = []
    for entry in events:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            timestamps.append(entry[0])
            event_names.append(entry[1])

    if not timestamps:
        return pd.DataFrame(columns=["timestamp", "event"])

    frame = pd.DataFrame(
        {"timestamp": timestamps, "event": event_names}
    ).dropna()

    frame["_timestamp"] = pd.to_datetime(
        frame["timestamp"],
        dayfirst=True,
        errors="coerce",
    )
    frame = frame.dropna(subset=["_timestamp"])
    frame = frame.drop_duplicates(
        subset=["_timestamp", "event"],
        keep="first",
    )
    frame = frame.sort_values(
        "_timestamp",
        ascending=False,
    ).reset_index(drop=True)
    frame["timestamp"] = frame["_timestamp"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    return frame.drop(columns=["_timestamp"])


def _safe_excel_stem(log_name: str) -> str:
    return (
        str(log_name)
        .replace(" ", "_")
        .replace(":", "")
        .replace("/", "_")
        .replace("\\", "_")
    )


def export_documents_to_excel(
    documents: list[dict[str, Any]],
    meter_id: str,
    excel_root: str | Path,
) -> dict[str, Any]:
    """
    Reproduce 01_json_to_excel_loader.py inside an analysis-scoped directory.
    """
    output_root = Path(excel_root).expanduser().resolve()
    meter_dir = output_root / str(meter_id)
    meter_dir.mkdir(parents=True, exist_ok=True)

    merged = _extract_and_merge_logs(documents)
    files: list[str] = []
    rows_by_log: dict[str, int] = {}

    for log_name, events in merged.items():
        frame = _clean_log_events(events)
        if frame.empty:
            continue
        destination = meter_dir / f"{_safe_excel_stem(log_name)}.xlsx"
        frame.to_excel(destination, index=False, engine="openpyxl")
        files.append(str(destination))
        rows_by_log[str(log_name)] = len(frame)

    return {
        "meter_directory": str(meter_dir),
        "excel_files": files,
        "excel_files_count": len(files),
        "rows_by_log": rows_by_log,
        "rows_total": sum(rows_by_log.values()),
    }


def load_excel_file_as_events(
    path: str | Path,
    meter_id: str,
    log_type: str,
) -> pd.DataFrame:
    """
    Reproduce load_excel_as_events() from 01_data_loading_inference.py.
    """
    source = Path(path)
    parts = []

    # Important on Windows: ExcelFile keeps an open handle until close() is
    # called. The previous implementation left that handle open, which made
    # the atomic rename of the temporary DL directory fail with WinError 5/32.
    try:
        with pd.ExcelFile(source, engine="openpyxl") as workbook:
            for sheet_name in workbook.sheet_names:
                try:
                    # Parse through the already-open workbook instead of
                    # opening the same file again with pd.read_excel(path).
                    raw = workbook.parse(
                        sheet_name=sheet_name,
                        dtype=object,
                    )
                except Exception:
                    continue

                timestamp_column = detect_timestamp_column(raw)
                event_column = detect_event_column(raw, timestamp_column)

                timestamp_series = (
                    pd.to_datetime(
                        raw[timestamp_column],
                        errors="coerce",
                        utc=True,
                    )
                    if timestamp_column
                    else pd.Series([pd.NaT] * len(raw))
                )
                event_series = (
                    raw[event_column].astype(str).str.strip()
                    if event_column
                    else pd.Series([""] * len(raw))
                )

                parts.append(
                    pd.DataFrame(
                        {
                            "timestamp": timestamp_series.values,
                            "event_name": event_series.values,
                            "cosemlogical_name": str(meter_id),
                            "log_type": str(log_type),
                        }
                    )
                )
    except Exception:
        return pd.DataFrame()

    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def _resolve_trained_log_label(
    meter_id: str,
    raw_log_type: str,
    trained_classes: set[str],
) -> tuple[str, bool]:
    """
    The supplied training encoder contains labels such as:
    MTR..._Standard_Event_Log.xlsx.xlsx

    The supplied data loader returns only Standard_Event_Log. Resolve the
    historical stem to the trained representation without refitting an encoder.
    """
    candidates = [
        f"{meter_id}_{raw_log_type}.xlsx.xlsx",
        f"{meter_id}_{raw_log_type}.xlsx",
        f"{meter_id}_{raw_log_type}",
        raw_log_type,
    ]
    for candidate in candidates:
        if candidate in trained_classes:
            return candidate, True
    return candidates[0], False


def load_excel_tree_as_events(
    excel_root: str | Path,
    meter_id: str,
    log_encoder: Any,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Load all generated Excel files and return the exact four-column raw schema.
    """
    root = Path(excel_root).expanduser().resolve()
    files = sorted(root.rglob("*.xlsx"))
    trained_classes = {
        str(value)
        for value in getattr(log_encoder, "classes_", [])
    }

    frames = []
    mapping = {}
    unresolved = []

    for excel_file in files:
        raw_log_type = excel_file.stem
        trained_log_type, matched = _resolve_trained_log_label(
            str(meter_id),
            raw_log_type,
            trained_classes,
        )
        mapping[raw_log_type] = trained_log_type
        if not matched:
            unresolved.append(raw_log_type)

        frame = load_excel_file_as_events(
            excel_file,
            meter_id=str(meter_id),
            log_type=trained_log_type,
        )
        if not frame.empty:
            frames.append(frame)

    if not frames:
        output = pd.DataFrame(
            columns=[
                "timestamp",
                "event_name",
                "cosemlogical_name",
                "log_type",
            ]
        )
    else:
        output = pd.concat(frames, ignore_index=True)

    diagnostics = {
        "excel_files_count": len(files),
        "log_type_mapping": mapping,
        "unresolved_log_types": sorted(set(unresolved)),
        "raw_schema": list(output.columns),
        "rows_total": len(output),
    }
    return output, diagnostics
