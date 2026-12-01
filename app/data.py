"""Data access for the Streamlit app: sample meters, ground truth and pre-computed runs."""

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
class SampleMeter:
    meter_id: str
    meter_type: str
    title: str
    path: Path
    anomalies: tuple[dict[str, str], ...]

    @property
    def label(self) -> str:
        return f"{self.meter_id} · {self.meter_type} — {self.title}"


@st.cache_data(show_spinner=False)
def _ground_truth() -> list[dict[str, Any]]:
    path = SAMPLE_DIR / "ground_truth.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []


def sample_meters() -> list[SampleMeter]:
    return [
        SampleMeter(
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


def anomaly_windows(meter: SampleMeter | None) -> list[tuple[datetime, datetime, str]]:
    if meter is None:
        return []
    windows = []
    for item in meter.anomalies:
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
