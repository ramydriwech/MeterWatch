"""How the pipeline works, tool by tool, and where the project comes from."""

from __future__ import annotations

import streamlit as st

TOOLS = [
    ("Ingestion", [
        ("Canonical Event Builder", "Parses the raw export, reconstructs logical events across snapshots and assigns stable identities."),
        ("Sequence Builder", "Cuts the canonical event stream into overlapping 20-event analysis units (stride 5)."),
        ("RAG Preprocessing", "Splits load profiles and registers into text blocks for the non-log detector."),
    ]),
    ("Deep-learning branch", [
        ("DL Preprocessing", "66 temporal/statistical features + 5 text embeddings (MiniLM, PCA 384→64) per event, standardised."),
        ("DL Detection", "LSTM-Transformer autoencoder; the reconstruction error scores each sequence against a threshold calibrated on healthy meters (p99)."),
    ]),
    ("RAG / LLM branch", [
        ("Sequence Query Builder", "Turns a sequence into a grounded question and retrieval goal for the Knowledge Agent."),
        ("Knowledge Agent", "LangGraph agent planning searches over FAISS/BM25 specs and Jira history, with guardrails, grading and semantic memory."),
        ("Expand / Rerank Evidence", "Widens evidence with neighbouring chunks and reranks it (lexical or cross-encoder)."),
        ("Hybrid Detector", "LLM that lists rule violations in the sequence, citing the retrieved evidence."),
        ("LLM-as-a-Judge", "Second LLM that audits each candidate: true positive, false positive or needs review."),
    ]),
    ("Decision", [
        ("Fusion Agent", "Reconciles the DL and RAG verdicts; on conflict it requests a guided re-analysis (knowledge, detector or DL) within a bounded budget."),
        ("Orchestrator + Shared Memory v3", "Runs every tool as a contract-validated CLI and records an auditable, append-only analysis state."),
    ]),
]


def render() -> None:
    st.title("How it works")
    for group, tools in TOOLS:
        st.markdown(f"#### {group}")
        for name, text in tools:
            st.markdown(f"- **{name}** — {text}")

    st.markdown("#### Engineering choices")
    st.markdown(
        "- **Contracts everywhere** — Pydantic models and JSON schemas between tools; outputs are validated, not trusted.\n"
        "- **Bounded agents** — the fusion loop has a hard budget of three guided re-analyses; every LLM call has a deterministic fallback.\n"
        "- **Provider-agnostic LLM layer** — the same pipeline runs on a local Ollama model or on Groq's OpenAI-compatible API.\n"
        "- **Cost-aware** — the cheap DL model triages every sequence and only the most suspicious ones reach the LLM agents.\n"
        "- **Tested** — 437 automated tests with fake runtimes and injected LLM clients; no network needed."
    )

    st.markdown("#### About")
    st.markdown(
        "MeterWatch AI started as an engineering internship project (SUP'COM, 2025-2026) on the detection of "
        "anomalies in smart-meter data. This public version runs on **synthetic data only**: the event catalogue, "
        "specification, incidents, meters and the demo model were generated for the demo.\n\n"
        "Source code, documentation and tests: see the GitHub repository."
    )
