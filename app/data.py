"""Data access for the Streamlit app: meter exports, example meters (ground truth) and recorded analyses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "sample_data"
DEMO_RUNS_DIR = ROOT / "demo_runs"
TS_FORMAT = "%d/%m/%Y %H:%M:%S"


@dataclass(frozen=True)
class ExampleMeter:
    """A synthetic meter shipped with the demo, with the anomalies injected on purpose."""

    meter_id: str
    meter_type: str
    title: str
    path: Path
    anomalies: tuple[dict[str, str], ...]


@st.cache_data(show_spinner=False)
def _ground_truth() -> list[dict[str, Any]]:
    path = SAMPLE_DIR / "ground_truth.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def example_meters() -> list[ExampleMeter]:
    return [
        ExampleMeter(
            meter_id=row["meter_id"],
            meter_type=row["meter_type"],
            title=row.get("title", ""),
            path=SAMPLE_DIR / row["file"],
            anomalies=tuple(row.get("anomalies", [])),
        )
        for row in _ground_truth()
    ]


@st.cache_data(show_spinner=False)
def load_export(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload[0] if isinstance(payload, list) else payload


def parse_export(raw: bytes) -> dict[str, Any]:
    payload = json.loads(raw.decode("utf-8-sig"))
    if isinstance(payload, list):
        if not payload or not isinstance(payload[0], dict):
            raise ValueError("Expected a JSON object or a list of objects.")
        return payload[0]
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object or a list of objects.")
    return payload


def event_logs(record: dict[str, Any]) -> dict[str, list]:
    return {
        key: value
        for key, value in record.items()
        if isinstance(value, list) and value and key.lower().endswith("log")
        and isinstance(value[0], (list, tuple))
    }


def events_frame(record: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for log, entries in event_logs(record).items():
        for position, entry in enumerate(entries):
            if len(entry) < 2:
                continue
            text = str(entry[1])
            code, _, name = text.partition(":")
            try:
                when = datetime.strptime(str(entry[0]), TS_FORMAT)
            except ValueError:
                when = pd.NaT
            rows.append({"timestamp": when, "log": log, "code": code.strip(), "event": name.strip() or text,
                         "position": position})
    frame = pd.DataFrame(rows, columns=["timestamp", "log", "code", "event", "position"])
    return frame.sort_values("timestamp", na_position="first").reset_index(drop=True)


def profile_frame(record: dict[str, Any], key: str) -> pd.DataFrame:
    rows = record.get(key)
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    if "Clock" in frame:
        frame["Clock"] = pd.to_datetime(frame["Clock"], errors="coerce")
    return frame


def example_meter(meter_id: str | None) -> ExampleMeter | None:
    return next((meter for meter in example_meters() if meter.meter_id == meter_id), None)


def truth_windows(anomalies: list[dict[str, str]] | None) -> list[tuple[datetime, datetime, str]]:
    windows = []
    for item in anomalies or []:
        try:
            windows.append((datetime.strptime(item["start"], TS_FORMAT), datetime.strptime(item["end"], TS_FORMAT),
                            item["scenario"]))
        except (KeyError, ValueError):
            continue
    return windows


def demo_runs() -> dict[str, Path]:
    if not DEMO_RUNS_DIR.is_dir():
        return {}
    return {path.name: path for path in sorted(DEMO_RUNS_DIR.iterdir()) if (path / "report.json").is_file()}


@st.cache_data(show_spinner=False)
def load_demo_run(path: str) -> dict[str, Any]:
    return json.loads((Path(path) / "report.json").read_text(encoding="utf-8"))


def profile_blocks(record: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load profiles and other tabular blocks: lists of records with a ``Clock`` column."""
    return {
        key: value
        for key, value in record.items()
        if isinstance(value, list) and value and isinstance(value[0], dict) and "Clock" in value[0]
    }


def inspect_export(record: dict[str, Any]) -> dict[str, Any]:
    """What an import contains, and what may prevent or weaken its analysis."""
    blocks, warnings = [], []
    events = events_frame(record)
    for log in [key for key, value in record.items() if isinstance(value, list) and key.lower().endswith("log")]:
        part = events[events["log"] == log]
        stamps = part["timestamp"].dropna()
        blocks.append({"block": log, "kind": "Event log", "records": len(part),
                       "first": stamps.min() if len(stamps) else None, "last": stamps.max() if len(stamps) else None})
    for name, rows in profile_blocks(record).items():
        clock = pd.to_datetime(pd.Series([row.get("Clock") for row in rows]), errors="coerce").dropna()
        blocks.append({"block": name, "kind": "Load profile", "records": len(rows),
                       "first": clock.min() if len(clock) else None, "last": clock.max() if len(clock) else None})

    if events.empty:
        warnings.append(("error", "No event log found. Event logs are lists of [\"dd/mm/YYYY HH:MM:SS\", "
                                  "\"code:name\"] pairs under keys ending with \"Log\"."))
    invalid = int(events["timestamp"].isna().sum())
    if invalid:
        warnings.append(("warn", f"{invalid} event(s) have an unreadable timestamp (expected dd/mm/YYYY HH:MM:SS)."))
    old = int((events["timestamp"].dropna().dt.year < 2015).sum())
    if old:
        warnings.append(("info", f"{old} event(s) are stamped before 2015: an invalid clock on the meter, which the "
                                 "analysis treats as a symptom."))
    empty = [block["block"] for block in blocks if block["records"] == 0]
    if empty:
        warnings.append(("info", f"Empty block(s): {', '.join(empty)}."))
    if not profile_blocks(record):
        warnings.append(("info", "No load profile found: only the event logs will be analysed."))
    if len(events) and len(events) < 20:
        warnings.append(("warn", "Fewer than 20 events: the deep-learning model needs at least one full "
                                 "20-event sequence."))
    return {
        "meter_id": str(record.get("COSEM Logical Device Name") or ""),
        "meter_type": str(record.get("MeterType") or ""),
        "product": str(record.get("Product") or ""),
        "firmware": " / ".join(str(record[key]) for key in ("App Fw Version", "Mtr Fw Version") if record.get(key)),
        "snapshot": str(record.get("Date and Time") or ""),
        "blocks": blocks,
        "events": len(events),
        "warnings": warnings,
        "ok": not any(level == "error" for level, _ in warnings),
    }
