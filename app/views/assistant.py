"""Knowledge assistant: hybrid retrieval over the specification and past incidents, answered by an LLM."""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from app.components import source_rows
from app.layout import current_llm, current_meter, header
from app.reference import rules
from app.results import findings, unit_rules, units_frame
from app.services import answer, retrieve
from app.theme import brand_mark, esc, icon

SUGGESTIONS = (
    ("Rule", "What is power flapping and when is it an anomaly?"),
    ("Event", "What must happen after a Power Down event?"),
    ("Incidents", "Which past incidents were caused by a magnet on the meter?"),
    ("Profiles", "What is the allowed voltage range on L1?"),
)


def _suggestions() -> list[tuple[str, str]]:
    """Questions about the current meter's findings first, then general ones."""
    meter = current_meter()
    contextual: list[tuple[str, str]] = []
    if meter and meter.get("analysis"):
        known = rules()
        for _, row in findings(units_frame(meter["analysis"])).iterrows():
            for rule in unit_rules(row):
                if rule in known and len(contextual) < 2 and all(rule not in q for _, q in contextual):
                    contextual.append(("This meter", f"What are the possible causes of a {rule} violation and what "
                                                      "should I do?"))
    return [*contextual, *SUGGESTIONS][:4]


def _to_sources(retrieved: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Retrieval hits → rows of the sources panel (name, meta, file type, relative relevance)."""
    rows = []
    for group in ("spec", "jira"):
        items = retrieved.get(group) or []
        scores = [float(item.get("rrf_score") or item.get("score") or item.get("raw_score") or 0) for item in items]
        peak = max(scores) if scores and max(scores) > 0 else 1.0
        for item, score in zip(items, scores, strict=True):
            meta = item.get("metadata") or {}
            kind = item.get("source_type")
            content = " ".join(str(item.get("content") or "").split())
            if kind == "rule":
                name = content.split(":", 2)[1].strip() if content.startswith("RULE:") else "Requirement"
                rows.append({"name": f"{name} · rules.json", "ext": "JSON",
                             "meta": f'{meta.get("document_name", "Specification")} · page {meta.get("page", "?")}'})
            elif kind == "event":
                rows.append({"name": f'Event {meta.get("event_id", "?")} · {meta.get("event_name", "")}', "ext": "JSON",
                             "meta": f'{meta.get("group", "Event catalogue")} · events.json'})
            elif kind == "jira":
                rows.append({"name": f'{item.get("issue_key")} · {item.get("summary", "")}', "ext": "CSV",
                             "meta": f'Past incident · priority {meta.get("priority", "?")} · {", ".join(meta.get("labels") or [])}'})
            else:
                rows.append({"name": meta.get("document_name") or item.get("source_file") or "VOLTA-SPEC-001",
                             "ext": "MD", "meta": content[:90]})
            rows[-1]["score"] = score / peak * 100
            rows[-1]["text"] = content
    return rows


def _assistant_block(index: int, turn: dict[str, Any]) -> None:
    grounded = turn["grounded"]
    badge = ('<span class="mw-badge doc">Knowledge base</span>' if grounded
             else '<span class="mw-badge ret">Retrieval only</span>')
    st.markdown(f'<div class="mw-chat"><div class="mw-asshead">{brand_mark(26)}<span class="n">MeterWatch Assistant</span>'
                f'{badge}</div></div>', unsafe_allow_html=True)
    with st.container(key=f"amsg_{index}"):
        st.markdown(turn["answer"])
        if turn["sources"]:
            st.markdown(source_rows(turn["sources"]), unsafe_allow_html=True)
        if not grounded and turn.get("llm"):
            st.markdown(f'<div class="mw-callout">{icon("warn", 16)} <span>The written answer could not be produced '
                        f'({esc(turn["llm"])}). The retrieved passages are listed above.</span></div>',
                        unsafe_allow_html=True)
        st.markdown(f'<div class="mw-chatnote" style="text-align:right">Answered in {turn["latency"]:.1f}s</div>',
                    unsafe_allow_html=True)


def _ask(question: str) -> dict[str, Any]:
    llm, _ = current_llm()
    started = time.time()
    retrieved = retrieve(question)
    sources = _to_sources(retrieved)
    error = None
    if not sources:
        text, grounded = "Nothing relevant was found in the knowledge base.", False
    elif llm.available:
        try:
            text, grounded = answer(question, retrieved, llm), True
        except Exception as exc:  # network, quota, invalid key
            text, grounded, error = "**Retrieved passages** — most relevant first:", False, f"{type(exc).__name__}"
    else:
        best = sources[0]["text"][:600]
        text = ("No LLM is configured (add a Groq key in **Settings**), so here is the most relevant passage:\n\n"
                f"> {best}")
        grounded = False
    return {"question": question, "answer": text, "sources": sources, "grounded": grounded,
            "llm": error, "latency": time.time() - started}


def render() -> None:
    history = st.session_state.setdefault("assistant_history", [])
    header("Ask the knowledge base", pill='<span class="mw-okpill"><i></i>Knowledge base connected</span>')

    clicked = None
    if not history:
        st.markdown(
            '<div class="mw-welcome" style="margin-top:22px"><h1>Ask the VOLTA knowledge base</h1>'
            '<div class="mw-intro">Hybrid retrieval (FAISS + BM25) over the product specification, the event '
            "catalogue and the incident history — answers cite their sources.</div></div>",
            unsafe_allow_html=True,
        )
        left, center, right = st.columns([0.08, 1, 0.08])
        with center:
            cols = st.columns(2)
            for index, (category, prompt) in enumerate(_suggestions()):
                if cols[index % 2].button(f"{category.upper()} · {prompt}", key=f"sugg_{index}", width="stretch"):
                    clicked = prompt

    for index, turn in enumerate(history):
        st.markdown(f'<div class="mw-chat"><div class="mw-user"><div>{esc(turn["question"])}</div></div></div>',
                    unsafe_allow_html=True)
        _assistant_block(index, turn)

    question = st.chat_input("Ask anything about the VOLTA specification and incident history…") or clicked
    if question:
        st.markdown(f'<div class="mw-chat"><div class="mw-user"><div>{esc(question)}</div></div></div>',
                    unsafe_allow_html=True)
        with st.spinner("Searching the specification and 60 past incidents…"):
            history.append(_ask(question))
        st.rerun()
    st.markdown('<div class="mw-chatnote">Answers are generated from the synthetic VOLTA documents. '
                "Always check the cited sources.</div>", unsafe_allow_html=True)
