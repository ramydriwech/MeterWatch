"""Fictional knowledge base and Jira history for the VOLTA demo product.

Writes the same artefact formats the pipeline consumes in production:

* ``documents/<product>/raw/*.md``   - functional specification (Markdown)
* ``documents/<product>/raw/rules.json``  - requirement list (``requirement``/``citation``)
* ``documents/<product>/raw/events.json``  - event catalogue grouped per log
* ``jira/*.csv``                      - past incidents (raw export + RAG text export)
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from .catalog import EVENTS, LOGS, METER_TYPES, PRODUCT, RULES

SPEC_NAME = "VOLTA-SPEC-001 Functional specification"


def _spec_markdown() -> str:
    by_section: dict[str, list[dict[str, str]]] = {}
    for rule in RULES:
        by_section.setdefault(rule["section"], []).append(rule)
    lines = [
        f"# {SPEC_NAME}",
        "",
        "> Fictional document written for the MeterWatch demo. It describes the expected",
        "> behaviour of the VOLTA smart-meter product line (MX100 single-phase, MX300 three-phase).",
        "",
        "## 1. Scope",
        "",
        "This specification defines the event logs, load profiles and diagnostic behaviour that a",
        f"{PRODUCT} meter shall expose to the head-end system. It is the reference used to decide",
        "whether a sequence of events or a profile record is an anomaly.",
        "",
        "## 2. Meter types",
        "",
    ]
    for meter_type, description in METER_TYPES.items():
        lines.append(f"- **{meter_type}** - {description}.")
    lines += [
        "",
        "## 3. Event logs",
        "",
        "Each log is a circular buffer of `[timestamp, code:name]` entries stored in insertion order.",
        "Timestamps use the meter clock (`DD/MM/YYYY hh:mm:ss`).",
        "",
    ]
    for log in LOGS:
        lines += [f"### 3.{LOGS.index(log) + 1} {log}", "", "| Code | Event | Meaning |", "|---|---|---|"]
        for definition in EVENTS.values():
            if definition.log == log:
                lines.append(f"| {definition.code} | {definition.name} | {definition.description} |")
        lines.append("")
    lines += ["## 4. Behavioural requirements", ""]
    for section, rules in by_section.items():
        lines += [f"### {section}", ""]
        for rule in rules:
            lines.append(f"- **{rule['id']}** - {rule['requirement']}")
        lines.append("")
    lines += [
        "## 5. Load profiles",
        "",
        "| Profile | Period | Columns |",
        "|---|---|---|",
        "| Load Profile With Period 1 | 15 min | Clock, LP1 Status, Average Active Import/Export Power (W) |",
        "| Load Profile With Period 2 | 1 day | Clock, LP2 Status, Active Energy Import/Export Total (Wh) |",
        "| Load Profile With Period 3 | 2 h | Clock, LP3 Status, Min/Max voltage L1 (V), Average Current L1 (A) |",
        "",
        "Status bit `0x80` (128) means that the supply was down during the capture period.",
        "",
    ]
    return "\n".join(lines)


def _related_rules(code: int) -> str:
    """Requirements that cite this event code, e.g. "Power Down (1)" -> VOLTA-REQ-PWR-*."""
    pattern = re.compile(rf"\({code}\)")
    related = [f"{rule['id']}: {rule['requirement']}" for rule in RULES if pattern.search(rule["requirement"])]
    return (" Related requirements: " + " ".join(related)) if related else ""


def _events_json() -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for definition in EVENTS.values():
        groups.setdefault(definition.log, []).append({
            "Event ID": str(definition.code),
            "Event Name": definition.name,
            "Description": definition.description,
            "Trigger & Possible causes": definition.causes,
            "Impact & Required Actions": definition.impact + _related_rules(definition.code),
            "Configuration Objects": definition.objects,
        })
    return groups


def _rules_json() -> list[dict[str, str]]:
    return [
        {
            "requirement": f"{rule['id']}: {rule['requirement']}",
            "citation": f"{SPEC_NAME}, section {rule['section']}",
            "document_name": SPEC_NAME,
            "page": str(4 + index // 4),
        }
        for index, rule in enumerate(RULES)
    ]


# --------------------------------------------------------------------- Jira

_TICKET_TEMPLATES: tuple[dict[str, str], ...] = (
    {"summary": "Burst of Power Down / Power Up events on {mt}", "labels": "Events|PowerFailure", "priority": "High",
     "expected": "One Power Down and one Power Up per outage.",
     "result": "Between 7 and 10 Power Down/Power Up pairs logged within 15 minutes.",
     "resolution": "Supply instability on the feeder confirmed by the grid operator; meter behaviour compliant with VOLTA-REQ-PWR-02."},
    {"summary": "Power Up missing after Power Down on {mt}", "labels": "Events|PowerFailure", "priority": "High",
     "expected": "Power Up (2) recorded after every Power Down (1).",
     "result": "Two consecutive Power Down events, the first outage is never closed.",
     "resolution": "Firmware defect when the supply returns during the shutdown sequence; fixed in App FW 02.15."},
    {"summary": "Clock rollback to 01/01/2000 after long outage on {mt}", "labels": "Clock|RTC", "priority": "High",
     "expected": "Clock kept during outages shorter than 7 days.",
     "result": "After restart the events are stamped 01/01/2000 until the next synchronisation; Clock invalid (6) logged.",
     "resolution": "Backup capacitor depleted; head-end now forces a clock synchronisation after any Clock invalid event."},
    {"summary": "Firmware verification failed during upgrade campaign on {mt}", "labels": "Firmware|FOTA", "priority": "Critical",
     "expected": "Firmware ready for activation (17) followed by Firmware activated (18).",
     "result": "Firmware verification failed (68) logged, image never activated.",
     "resolution": "Corrupted image blocks during transfer; campaign retried with smaller block size."},
    {"summary": "Terminal cover left open and strong DC field detected on {mt}", "labels": "Fraud|Tamper", "priority": "Critical",
     "expected": "Terminal cover closed (41) after every removal.",
     "result": "Terminal cover removed (40) followed by Strong DC field detected (42), cover never closed.",
     "resolution": "Magnet found on site; case forwarded to the revenue-protection team."},
    {"summary": "Repeated association authentication failures on {mt}", "labels": "Security|DLMS", "priority": "High",
     "expected": "At most occasional authentication failures.",
     "result": "More than 10 Association authentication failure (46) events within 10 minutes.",
     "resolution": "Misconfigured hand-held terminal using outdated keys; association lock enabled after 3 failures."},
    {"summary": "NV memory error followed by watchdog resets on {mt}", "labels": "SelfTest|Hardware", "priority": "Critical",
     "expected": "No self-test error during normal operation.",
     "result": "NV memory error (14) then two Watchdog error (15) events within 30 minutes.",
     "resolution": "Flash wear-out on an early production batch; meters replaced."},
    {"summary": "Over-voltage recorded in voltage profile on {mt}", "labels": "PowerQuality|Voltage", "priority": "Medium",
     "expected": "Voltage between 207 V and 253 V.",
     "result": "Max voltage L1 between 255 V and 266 V for three hours in Load Profile 3.",
     "resolution": "Transformer tap position corrected by the grid operator."},
    {"summary": "Energy register decreased between two daily records on {mt}", "labels": "Billing|Registers", "priority": "Critical",
     "expected": "Active Energy Import Total is cumulative and never decreases.",
     "result": "Daily Load Profile 2 value lower than the previous day.",
     "resolution": "Register restored from backup after an NV memory corruption; billing corrected."},
    {"summary": "Missing load profile records without outage on {mt}", "labels": "LoadProfile", "priority": "Medium",
     "expected": "One record every 15 minutes except during outages.",
     "result": "Six hours of missing records in Load Profile 1 while no Power Down was logged.",
     "resolution": "Capture period changed by a local configuration (event 200); configuration restored."},
    {"summary": "Remote session not closed on {mt}", "labels": "Communication", "priority": "Low",
     "expected": "Each session start (30) closed by an end event (31).",
     "result": "Session start logged without end after a modem reset.",
     "resolution": "Known modem behaviour, no impact on data; documented."},
    {"summary": "Short outage correctly recorded on {mt} (not a defect)", "labels": "Events|PowerFailure", "priority": "Low",
     "expected": "Power Down, Missing voltage L1, Power Up, Voltage L1 normal.",
     "result": "Sequence logged as expected; reported by mistake.",
     "resolution": "Closed as not a defect: the meter is compliant with VOLTA-REQ-PWR-01 and VOLTA-REQ-PWR-03."},
)


def _tickets(count: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    tickets = []
    for index in range(count):
        template = _TICKET_TEMPLATES[index % len(_TICKET_TEMPLATES)]
        meter_type = rng.choice(tuple(METER_TYPES))
        key = f"METER{PRODUCT}-{1000 + index * 7 + rng.randint(0, 6)}"
        summary = f"[{PRODUCT}][{meter_type}]: " + template["summary"].format(mt=meter_type)
        description = (
            f"*Version:* App FW 02.{rng.randint(10, 14)}\n"
            f"*Expected:* {template['expected']}\n"
            f"*Result:* {template['result']}\n"
            f"*Resolution:* {template['resolution']}"
        )
        labels = template["labels"].split("|")
        tickets.append({
            "Issue key": key,
            "Issue id": str(500000 + index),
            "Reporter": f"tester{rng.randint(1, 9):02d}",
            "Priority": template["priority"],
            "Labels": labels[0],
            "Labels.1": labels[1] if len(labels) > 1 else "",
            "Labels.2": f"{meter_type}_{PRODUCT}",
            "Description": description,
            "Summary": summary,
        })
    return tickets


def _rag_text(ticket: dict[str, str]) -> str:
    labels = " ".join(value for key, value in ticket.items() if key.startswith("Labels") and value)
    return (
        f"issue key:{ticket['Issue key']} priority:{ticket['Priority']} labels:{labels} "
        f"description:{ticket['Description'].replace(chr(10), ' ')} summary:{ticket['Summary']}"
    )


def write_knowledge_base(root: str | Path, *, product: str = PRODUCT) -> Path:
    raw = Path(root) / "documents" / product.lower() / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / "VOLTA-SPEC-001_functional_specification.md").write_text(_spec_markdown(), encoding="utf-8")
    (raw / "rules.json").write_text(json.dumps(_rules_json(), indent=2, ensure_ascii=False), encoding="utf-8")
    (raw / "events.json").write_text(json.dumps(_events_json(), indent=2, ensure_ascii=False), encoding="utf-8")
    return raw


def write_jira(directory: str | Path, *, count: int = 60, seed: int = 7) -> list[Path]:
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    tickets = _tickets(count, seed)
    raw_path = target / "jira_past_issues.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tickets[0]))
        writer.writeheader()
        writer.writerows(tickets)
    rag_path = target / "jira_past_issues_RAG_text.csv"
    with rag_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["issue key", "Summary", "RAG_TEXT"])
        writer.writeheader()
        for ticket in tickets:
            writer.writerow({"issue key": ticket["Issue key"], "Summary": ticket["Summary"], "RAG_TEXT": _rag_text(ticket)})
    return [raw_path, rag_path]
