"""Landing page: what MeterWatch does and how the hybrid pipeline is built."""

from __future__ import annotations

import json

import streamlit as st

from app.data import ROOT
from app.theme import card, hero, kpi

PIPELINE_DOT = """
digraph G {
  graph [rankdir=LR, bgcolor="transparent", pad="0.2", nodesep="0.35", ranksep="0.45", fontname="Helvetica"];
  node  [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#D3E4F7", fillcolor="#FFFFFF", fontcolor="#0F2438", penwidth=1.2];
  edge  [color="#93A3B6", arrowsize=0.6, penwidth=1.1];

  raw   [label="Meter export\\n(JSON)", fillcolor="#F4F7FA"];
  canon [label="Canonical events\\n+ 20-event sequences"];
  subgraph cluster_dl { label="Deep-learning branch"; fontsize=10; fontcolor="#6B7C90"; color="#E3E9F0"; style="rounded";
    dlp [label="Feature engineering\\n386 features"]; dl [label="LSTM-Transformer\\nautoencoder"]; }
  subgraph cluster_rag { label="RAG / LLM branch"; fontsize=10; fontcolor="#6B7C90"; color="#E3E9F0"; style="rounded";
    qb [label="Query builder"]; ka [label="Knowledge Agent\\n(LangGraph)"]; det [label="Hybrid detector\\n(LLM)"]; judge [label="LLM-as-a-Judge"]; }
  kb    [label="Specs + rules\\n(FAISS + BM25)", shape=cylinder, fillcolor="#EAF2FC"];
  jira  [label="Past incidents\\n(Jira)", shape=cylinder, fillcolor="#EAF2FC"];
  fusion [label="Fusion Agent", fillcolor="#EAF2FC", color="#0A6BEE"];
  report [label="Verdict + evidence\\nreport", fillcolor="#F4F7FA"];

  raw -> canon; canon -> dlp -> dl -> fusion;
  canon -> qb -> ka -> det -> judge -> fusion;
  kb -> ka; jira -> ka;
  fusion -> report;
  fusion -> ka [style=dashed, label=" guided re-analysis", fontsize=9, fontcolor="#6B7C90"];
}
"""


def _evaluation() -> dict:
    path = ROOT / "models" / "demo" / "dl_detection" / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def render() -> None:
    hero(
        "MeterWatch AI",
        "Hybrid anomaly detection for smart-meter event logs: a deep-learning autoencoder flags "
        "suspicious sequences, a retrieval-augmented LLM explains them against the product "
        "specification and past incidents, and a fusion agent reconciles both into one verdict.",
    )

    evaluation = _evaluation()
    cols = st.columns(4)
    cols[0].markdown(kpi("Pipeline tools", "18", "orchestrated, contract-validated"), unsafe_allow_html=True)
    cols[1].markdown(kpi("Automated tests", "437", "unit + integration"), unsafe_allow_html=True)
    auc = evaluation.get("roc_auc")
    cols[2].markdown(kpi("DL ranking ROC-AUC", f"{auc:.2f}" if auc else "—", "synthetic demo meters"), unsafe_allow_html=True)
    cols[3].markdown(kpi("LLM backends", "Groq · Ollama", "cloud or fully local"), unsafe_allow_html=True)

    st.markdown("### Why a hybrid approach?")
    a, b, c = st.columns(3)
    a.markdown(card(
        "Deep learning alone",
        "Fast and label-free: an autoencoder learns normal event sequences and scores everything. "
        "But a reconstruction error is not an explanation, and rare-but-legal behaviour looks suspicious.",
    ), unsafe_allow_html=True)
    b.markdown(card(
        "RAG / LLM alone",
        "Reads the specification and past tickets and explains its reasoning. But it is slow, costly "
        "and can hallucinate when the retrieved evidence is thin.",
    ), unsafe_allow_html=True)
    c.markdown(card(
        "Fusion",
        "The DL score triages and the LLM branch explains; a judge audits the explanation and a fusion "
        "agent reconciles disagreements, asking for a guided re-analysis when needed.",
    ), unsafe_allow_html=True)

    st.markdown("### Pipeline")
    st.graphviz_chart(PIPELINE_DOT, width="stretch")
    st.caption(
        "Every tool is a CLI with a JSON contract; a shared analysis state (Shared Memory v3) records "
        "each step so runs are auditable and resumable."
    )

    st.markdown("### Try it")
    st.markdown(
        "- **Data explorer** - browse the synthetic meter exports and their injected anomalies.\n"
        "- **Analyse a meter** - replay a pre-computed analysis instantly, or run the live pipeline.\n"
        "- **Knowledge assistant** - ask questions answered from the specification and incident history.\n"
    )
    st.info(
        "All data in this demo is synthetic (fictional *VOLTA* product line). The original project was "
        "built during an engineering internship on confidential field data, which is not published.",
        icon="ℹ️",
    )
