"""Knowledge base: requirements, event catalogue and incident history to consult, plus the indexed documents."""

from __future__ import annotations

import csv
import json
from datetime import datetime

import streamlit as st

from app.layout import header
from app.reference import catalogue, incidents, rules
from app.services import JIRA_DIR, KB_ROOT, PRODUCT
from app.theme import ACCENT, HEADING, esc, icon

_GRID = "grid-template-columns: minmax(0,2.4fr) minmax(0,1.3fr) 90px 110px"


def _documents() -> list[dict]:
    raw = KB_ROOT / "documents" / PRODUCT / "raw"
    docs = []
    for path in sorted(raw.glob("*")):
        if path.suffix == ".md":
            entries = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#"))
            docs.append((path, "Specification", f"{entries} sections"))
        elif path.name == "rules.json":
            docs.append((path, "Requirements", f"{len(json.loads(path.read_text(encoding='utf-8')))} rules"))
        elif path.name == "events.json":
            groups = json.loads(path.read_text(encoding="utf-8"))
            docs.append((path, "Event catalogue", f"{sum(len(v) for v in groups.values())} events"))
    jira = JIRA_DIR / "jira_past_issues.csv"
    if jira.is_file():
        with jira.open(encoding="utf-8") as handle:
            docs.append((jira, "Incident history", f"{sum(1 for _ in csv.DictReader(handle))} tickets"))
    return [
        {"path": path, "name": path.name, "ext": path.suffix.lstrip(".").upper(), "collection": collection,
         "entries": entries, "size": f"{path.stat().st_size / 1024:.0f} KB",
         "updated": datetime.fromtimestamp(path.stat().st_mtime).strftime("%d %b %Y")}
        for path, collection, entries in docs
    ]


def _index_status() -> tuple[bool, int | None]:
    manifest = KB_ROOT / "vector_db" / PRODUCT / "manifest.json"
    lexical = KB_ROOT / "vector_db" / PRODUCT / "lexical_index.pkl"
    chunks = None
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            chunks = (data.get("index_summary") or {}).get("documents_indexed")
        except ValueError:
            pass
    return lexical.is_file(), chunks


def _matches(texts, query: str) -> bool:
    words = query.strip().lower().split()
    blob = " ".join(str(text) for text in texts).lower()
    return all(word in blob for word in words)


def _html_table(grid: str, head: list[str], rows: list[list[str]], min_width: int = 900) -> str:
    out = [f'<div class="mw-tr h" style="{grid}">' + "".join(f"<div>{esc(h)}</div>" for h in head) + "</div>"]
    for row in rows:
        out.append(f'<div class="mw-tr" style="{grid};align-items:start">' + "".join(f"<div>{cell}</div>" for cell in row)
                   + "</div>")
    if not rows:
        out.append('<div class="mw-empty" style="padding:24px">Nothing matches the search.</div>')
    return f'<div class="mw-table"><div class="in" style="min-width:{min_width}px">{"".join(out)}</div></div>'


def _requirements() -> None:
    query = st.text_input("Search the requirements", placeholder="e.g. voltage, PWR-02, firmware", key="kb_q_rules")
    rows = []
    for rule in rules().values():
        if not _matches((rule["id"], rule["category"], rule["text"], rule["source"]), query):
            continue
        source = rule["source"].replace("Functional specification, section ", "§")
        rows.append([f'<span class="mono" style="color:{ACCENT};font-weight:600">{esc(rule["id"])}</span>',
                     f'<span class="ex">{esc(rule["category"])}</span>', f'<span class="ex">{esc(rule["text"])}</span>',
                     f'<span class="mw-meta" style="margin:0">{esc(source)}</span>'])
    st.markdown(_html_table("grid-template-columns: 150px 120px minmax(0,1fr) 200px",
                            ["Requirement", "Category", "Text", "Source"], rows), unsafe_allow_html=True)


def _catalogue() -> None:
    entries = list(catalogue().values())
    c1, c2 = st.columns([1, 1.6])
    logs = ["All event logs", *sorted({entry["log"] for entry in entries})]
    log = c1.selectbox("Event log", logs, key="kb_cat_log")
    query = c2.text_input("Search the catalogue", placeholder="code or word, e.g. 42 or magnetic", key="kb_q_cat")
    rows = []
    for entry in entries:
        if log != logs[0] and entry["log"] != log:
            continue
        if not _matches(entry.values(), query):
            continue
        rows.append([f'<span class="mono" style="font-weight:600">{esc(entry["code"])}</span>',
                     f'<b style="color:{HEADING}">{esc(entry["name"])}</b><div class="mw-meta" style="margin:2px 0 0 0">'
                     f'{esc(entry["log"])}</div>',
                     f'<span class="ex">{esc(entry["description"])}</span>',
                     f'<span class="ex">{esc(entry["causes"])}</span>',
                     f'<span class="ex">{esc(entry["actions"])}</span>'])
    st.markdown(_html_table("grid-template-columns: 56px 190px repeat(3, minmax(0,1fr))",
                            ["Code", "Event", "Description", "Possible causes", "Required actions"], rows, 1000),
                unsafe_allow_html=True)


def _incidents() -> None:
    items = incidents()
    if not items:
        st.caption("No incident history.")
        return
    c1, c2 = st.columns([1, 1.6])
    priorities = c1.multiselect("Priority", sorted({item["priority"] for item in items}), key="kb_inc_prio")
    query = c2.text_input("Search the incidents", placeholder="e.g. clock, magnet, MX300", key="kb_q_inc")
    groups: dict[str, list[dict]] = {}
    for item in items:
        if priorities and item["priority"] not in priorities:
            continue
        if _matches((*item.values(), " ".join(item["labels"])), query):
            groups.setdefault(item["summary"], []).append(item)
    st.caption(f"{sum(len(g) for g in groups.values())} tickets in {len(groups)} recurring issues, most frequent first.")
    for summary, tickets in sorted(groups.items(), key=lambda group: -len(group[1])):
        first = tickets[0]
        keys = ", ".join(t["key"] for t in tickets[:6]) + (" …" if len(tickets) > 6 else "")
        types = ", ".join(sorted({t["meter_type"] for t in tickets if t["meter_type"]}))
        firmware = ", ".join(sorted({t["version"] for t in tickets if t["version"]}))
        st.markdown(
            f'<div class="mw-inc"><div class="h">{esc(summary)} · {len(tickets)} ticket{"s" if len(tickets) > 1 else ""}</div>'
            f'<div class="m">{esc(keys)} · priority {esc(first["priority"])} · {esc(types)} · FW {esc(firmware)}</div>'
            f'<div class="r"><b>Expected:</b> {esc(first["expected"])}</div>'
            f'<div class="r"><b>Observed:</b> {esc(first["result"])}</div>'
            f'<div class="r"><b>Resolution:</b> {esc(first["resolution"])}</div></div>',
            unsafe_allow_html=True,
        )


def _documents_tab(docs: list[dict], built: bool) -> None:
    status = ('<span class="mw-pill" style="color:#127A5E;background:#EAF7F3;border-color:#CBEBE1">Indexed</span>' if built
              else '<span class="mw-pill" style="color:#B7791F;background:#FEF6E7;border-color:#F2DFB8">On first query</span>')
    rows = [f'<div class="mw-tr h" style="{_GRID}"><div>Document</div><div>Collection</div><div>Entries</div><div>Status</div></div>']
    for doc in docs:
        rows.append(
            f'<div class="mw-tr" style="{_GRID}"><div style="display:flex;gap:12px;align-items:center;min-width:0">'
            f'<span class="mw-ext">{esc(doc["ext"])}</span><div style="min-width:0"><div class="id" style="font-size:13.2px;'
            f'font-weight:700">{esc(doc["name"])}</div><div class="mw-meta" style="margin:0">{esc(doc["size"])} · generated '
            f'{esc(doc["updated"])}</div></div></div><div class="ex">{esc(doc["collection"])}</div>'
            f'<div class="mono">{esc(doc["entries"])}</div><div>{status}</div></div>'
        )
    st.markdown(f'<div class="mw-table"><div class="in" style="min-width:680px">{"".join(rows)}</div></div>',
                unsafe_allow_html=True)
    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="mw-tiles">'
        '<div class="mw-tile"><div class="k">Semantic</div><div class="h">FAISS</div><p>all-MiniLM-L6-v2 sentence '
        "embeddings, one index per product.</p></div>"
        '<div class="mw-tile"><div class="k">Lexical</div><div class="h">BM25 Okapi</div><p>Exact identifiers, event codes '
        "and rule ids that embeddings blur.</p></div>"
        '<div class="mw-tile"><div class="k">Hybrid</div><div class="h">Reciprocal Rank Fusion</div><p>Merges both rankings '
        "without calibrating their scores.</p></div>"
        '<div class="mw-tile"><div class="k">Incidents</div><div class="h">Jira search</div><p>Issue key, keyword relevance or '
        "semantic similarity over past tickets.</p></div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="mw-note">{icon("info", 14, ACCENT)} Read-only in the public demo: every document is generated by '
        "<code>meterwatch.demo</code> (fictional VOLTA product line) and the index is rebuilt automatically.</div>",
        unsafe_allow_html=True,
    )


def render() -> None:
    docs = _documents()
    built, chunks = _index_status()
    header("Knowledge base", subtitle=f"product VOLTA · {len(rules())} requirements · {len(catalogue())} events · "
                                      f"{len(incidents())} past incidents")
    st.markdown(
        '<div class="mw-lead">The reference the AI agents search, and that you can consult directly: the requirements '
        "of the functional specification, the event catalogue with causes and required actions, and the incident "
        "history with each resolution.</div>",
        unsafe_allow_html=True,
    )
    tabs = st.tabs(["Requirements", "Event catalogue", "Past incidents", f"Indexed documents · {chunks or '—'} chunks"])
    with tabs[0]:
        _requirements()
    with tabs[1]:
        _catalogue()
    with tabs[2]:
        _incidents()
    with tabs[3]:
        _documents_tab(docs, built)
