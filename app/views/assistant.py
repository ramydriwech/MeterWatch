"""Knowledge assistant: hybrid retrieval over the specification and past incidents, answered by an LLM."""

from __future__ import annotations

import html

import streamlit as st

from app.services import GROQ_MODELS, answer, resolve_llm, retrieve

EXAMPLES = (
    "What must happen after a Power Down event?",
    "How should a firmware verification failure be handled?",
    "Which incidents were caused by a magnet on the meter?",
    "What is the allowed voltage range?",
)


def _sources(sources: dict[str, list[dict]]) -> None:
    items = [*sources["spec"], *sources["jira"]]
    for index, item in enumerate(items, start=1):
        ref = item.get("issue_key") or item.get("ref_id") or item.get("chunk_id") or ""
        kind = item.get("source_type") or "doc"
        content = html.escape(" ".join(str(item.get("content") or "").split())[:420])
        st.markdown(f'<div class="mw-evidence"><b>[S{index}] {html.escape(kind)} {html.escape(str(ref))}</b><br>{content}…</div>',
                    unsafe_allow_html=True)


def render() -> None:
    st.title("Knowledge assistant")
    st.caption("Hybrid retrieval (FAISS + BM25 + Jira) over the fictional VOLTA specification and incident history.")
    with st.sidebar:
        st.markdown("### Assistant LLM")
        user_key = st.text_input("Groq API key (optional)", type="password", key="assistant_key",
                                 help="Free at console.groq.com. Used only for your session, never stored.")
        model = st.selectbox("Groq model", GROQ_MODELS, index=0, key="assistant_model")
    llm = resolve_llm(user_key, model)
    if not llm.available:
        st.info("No LLM configured: the assistant shows the retrieved passages only. Add a Groq key in the sidebar for written answers.")

    history = st.session_state.setdefault("assistant_history", [])
    cols = st.columns(len(EXAMPLES))
    clicked = next((q for col, q in zip(cols, EXAMPLES) if col.button(q, width="stretch")), None)
    question = st.chat_input("Ask about events, rules or past incidents…") or clicked

    for turn in history:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            with st.expander("Sources"):
                _sources(turn["sources"])

    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching the knowledge base…"):
                sources = retrieve(question)
            if not sources["spec"] and not sources["jira"]:
                text = "Nothing relevant was found in the knowledge base."
            elif llm.available:
                try:
                    with st.spinner(f"Writing the answer with {llm.label}…"):
                        text = answer(question, sources, llm)
                except Exception as exc:  # network, quota, invalid key
                    text = f"The LLM call failed ({type(exc).__name__}: {exc}). The retrieved sources are listed below."
            else:
                text = "Retrieved passages (no LLM configured):"
            st.markdown(text)
            with st.expander("Sources", expanded=not llm.available):
                _sources(sources)
        history.append({"question": question, "answer": text, "sources": sources})
