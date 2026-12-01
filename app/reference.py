"""Reference material behind each decision: requirements, event catalogue and past incidents.

Everything comes from the knowledge base the pipeline itself searches (synthetic VOLTA product line),
so what the engineer reads next to a finding is what the agents could cite.
"""

from __future__ import annotations

import csv
import json
import re
from typing import Any

import streamlit as st

from .services import JIRA_DIR, KB_ROOT, PRODUCT, WORK_ROOT

RAW = KB_ROOT / "documents" / PRODUCT / "raw"
RULE_ID = re.compile(r"[A-Z]+-REQ-[A-Z]+-\d+")
_CODE = re.compile(r"\((\d+)\)")
_FIELD = re.compile(r"\*(Version|Expected|Result|Resolution):\*\s*(.*)")
CATEGORIES = {
    "PWR": "Power failure", "CLK": "Clock", "FW": "Firmware", "SELF": "Self-check", "FRD": "Fraud and tamper",
    "SEC": "Security", "PQ": "Power quality", "LP": "Load profile", "COM": "Communication",
}


def rule_ids(*texts: Any) -> list[str]:
    """Requirement ids quoted in any of the texts (non-breaking hyphens normalised), in order of appearance."""
    found: list[str] = []
    for text in texts:
        for rule in RULE_ID.findall(str(text or "").replace("‑", "-")):
            if rule not in found:
                found.append(rule)
    return found


@st.cache_data(show_spinner=False)
def rules() -> dict[str, dict[str, Any]]:
    path = RAW / "rules.json"
    out: dict[str, dict[str, Any]] = {}
    for row in json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []:
        rule_id, _, text = str(row.get("requirement", "")).partition(":")
        rule_id = rule_id.strip()
        family = rule_id.split("-")[2] if rule_id.count("-") >= 3 else ""
        out[rule_id] = {
            "id": rule_id,
            "text": text.strip(),
            "category": CATEGORIES.get(family, family or "Other"),
            "source": row.get("citation") or row.get("document_name") or "",
            "codes": list(dict.fromkeys(_CODE.findall(text))),
        }
    return out


@st.cache_data(show_spinner=False)
def catalogue() -> dict[str, dict[str, Any]]:
    """Event catalogue keyed by event code."""
    path = RAW / "events.json"
    out: dict[str, dict[str, Any]] = {}
    groups = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for group, entries in groups.items():
        for entry in entries:
            code = str(entry.get("Event ID", "")).strip()
            actions = str(entry.get("Impact & Required Actions") or "").split(" Related requirements:")[0].strip()
            out[code] = {
                "code": code,
                "name": entry.get("Event Name", ""),
                "log": group,
                "description": entry.get("Description", ""),
                "causes": entry.get("Trigger & Possible causes", ""),
                "actions": actions,
                "objects": entry.get("Configuration Objects", ""),
            }
    return out


@st.cache_data(show_spinner=False)
def incidents() -> list[dict[str, Any]]:
    path = JIRA_DIR / "jira_past_issues.csv"
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            fields = {key.lower(): value.strip() for key, value in _FIELD.findall(row.get("Description", ""))}
            labels = [row.get(key) for key in ("Labels", "Labels.1", "Labels.2") if row.get(key)]
            rows.append({
                "key": row.get("Issue key", ""),
                "priority": row.get("Priority", ""),
                "summary": re.sub(r"\s+on\s+MX\d+\s*$", "",
                                  re.sub(r"^\[[^\]]+\]\[[^\]]+\]:\s*", "", row.get("Summary", ""))),
                "meter_type": next((label.split("_")[0] for label in labels if "_" in label), ""),
                "labels": [label for label in labels if "_" not in label],
                "version": fields.get("version", ""),
                "expected": fields.get("expected", ""),
                "result": fields.get("result", ""),
                "resolution": fields.get("resolution", ""),
            })
    return rows


@st.cache_data(show_spinner=False, max_entries=256)
def similar_incidents(query: str, top_k: int = 8) -> list[dict[str, Any]]:
    """Past incidents closest to ``query`` (the project's Jira search), grouped by recurring summary."""
    from meterwatch.knowledge.search_jira.tool import search_jira

    try:
        hits = search_jira(analysis_id="reference", query=query, jira_data_dir=JIRA_DIR,
                           output_root=WORK_ROOT / "reference", search_mode="text", top_k=top_k,
                           overwrite=True).get("results") or []
    except Exception:
        return []
    by_key = {row["key"]: row for row in incidents()}
    groups: dict[str, dict[str, Any]] = {}
    for hit in hits:
        row = by_key.get(hit.get("issue_key"))
        if not row:
            continue
        group = groups.setdefault(row["summary"], {**row, "keys": [], "score": float(hit.get("score") or 0)})
        group["keys"].append(row["key"])
    return sorted(groups.values(), key=lambda group: -group["score"])[:3]


_WORD = re.compile(r"[a-z]{4,}")
_STOP = {"shall", "with", "from", "that", "this", "than", "within", "events", "event", "meter", "between", "after",
         "before", "every", "each", "must", "more", "into", "without", "detected"}


def _stem(word: str) -> str:
    return word[:-1] if word.endswith("s") else word


def closest_rule(text: str, event_codes: list[str] | None = None) -> dict[str, Any] | None:
    """Requirement whose wording best matches a finding title (when the AI did not cite one): at least two
    shared content words, or one plus a shared event code."""
    words = {_stem(w) for w in _WORD.findall(text.lower())} - _STOP
    codes = set(event_codes or [])
    best, best_score = None, 0.0
    for rule in rules().values():
        shared = words & ({_stem(w) for w in _WORD.findall(rule["text"].lower())} - _STOP)
        score = len(shared) + (0.5 if codes & set(rule["codes"]) else 0)
        if score > best_score:
            best, best_score = rule, score
    return best if best_score >= 1.5 else None


def reference_for(rule_list: list[str], event_codes: list[str], titles: list[str] | None = None) -> dict[str, Any]:
    """Requirements, catalogue entries and similar incidents for one finding. ``inferred`` is True when the
    requirement was matched from the finding title because the AI did not cite one."""
    known = rules()
    cat = catalogue()
    found_rules = [known[rule] for rule in rule_list if rule in known]
    inferred = False
    if not found_rules and titles:
        match = closest_rule(" ".join(titles), event_codes)
        if match:
            found_rules, inferred = [match], True
    codes = [code for rule in found_rules for code in rule["codes"]] or event_codes
    entries = [cat[code] for code in dict.fromkeys(codes) if code in cat]
    if found_rules:
        query = " ".join(rule["text"] for rule in found_rules)
    else:
        query = " ".join(f'{entry["name"]} ({entry["code"]})' for entry in entries[:4])
    return {"rules": found_rules, "events": entries[:4], "incidents": similar_incidents(query) if query else [],
            "inferred": inferred}
