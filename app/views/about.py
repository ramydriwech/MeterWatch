"""How it works: the hybrid pipeline, tool by tool, and where the project comes from."""

from __future__ import annotations

import json

import streamlit as st

from app.data import ROOT
from app.layout import GITHUB_URL, header
from app.theme import esc, kpi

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
        ("Expand / Rerank Evidence", "Widens evidence with neighbouring chunks and reranks it."),
        ("Hybrid Detector", "LLM that lists rule violations in the sequence, citing the retrieved evidence."),
        ("LLM-as-a-Judge", "Second LLM that audits each candidate: true positive, false positive or needs review."),
    ]),
    ("Decision", [
        ("Fusion Agent", "Reconciles the DL and RAG verdicts; on conflict it requests a guided re-analysis within a bounded budget."),
        ("Orchestrator + Shared Memory v3", "Runs every tool as a contract-validated CLI and records an auditable, append-only analysis state."),
    ]),
]

READING = (
    ("Anomaly", "The final verdict says a rule is violated or the behaviour is clearly abnormal. Each anomaly comes "
                "with the evidence, the requirement and similar past incidents: confirm it, dismiss it or escalate it."),
    ("Needs review", "The two branches disagree, or the confidence stays below 0.65 after the re-analysis rounds. "
                     "MeterWatch does not guess: an engineer decides."),
    ("Normal", "Both branches agree the reviewed unit is normal. Only the reviewed units can be called normal."),
    ("Flagged by DL", "The DL score is above the threshold calibrated on healthy meters, but the AI did not review the "
                      "sequence (budget). Unusual is not the same as faulty: review it before acting."),
    ("DL threshold", "4.74: the 99th percentile of the reconstruction error on 30 held-out healthy meters. A healthy "
                     "meter has about 1 % of its sequences above it."),
    ("Limits", "Synthetic data and a demo model. The AI only reviews the selected units, and LLM verdicts can be wrong: "
               "the report shows its sources so that you can check them."),
)

WHY = (
    ("Deep learning alone", "Fast and label-free: an autoencoder learns normal event sequences and scores everything. "
     "But a reconstruction error is not an explanation."),
    ("RAG / LLM alone", "Reads the specification and past tickets and explains its reasoning. But it is slow, costly "
     "and can hallucinate when the evidence is thin."),
    ("Fusion", "The DL score triages and the LLM branch explains; a judge audits the explanation and a fusion agent "
     "reconciles disagreements with a guided re-analysis."),
)


def _evaluation() -> dict:
    path = ROOT / "models" / "demo" / "dl_detection" / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _tiles(items, key: str = "") -> str:
    return '<div class="mw-tiles">' + "".join(
        f'<div class="mw-tile"><div class="k">{esc(key)}</div><div class="h">{esc(name)}</div><p>{esc(text)}</p></div>'
        for name, text in items
    ) + "</div>"


def render() -> None:
    header("Method & limits", subtitle="hybrid anomaly detection for smart-meter event logs")
    evaluation = _evaluation()
    auc = evaluation.get("roc_auc")
    calib = (evaluation.get("decision_threshold") or {}).get("on_sample_meters") or {}
    st.markdown(
        '<div class="mw-lead">A deep-learning autoencoder flags suspicious event sequences, a retrieval-augmented LLM '
        "explains them against the product specification and past incidents, and a fusion agent reconciles both into "
        "one verdict with its evidence.</div>"
        '<div class="mw-kpis">'
        + kpi("Pipeline tools", "18", "orchestrated, contract-validated")
        + kpi("Automated tests", "441", "unit + integration, no network")
        + kpi("DL ranking ROC-AUC", f"{auc:.2f}" if auc else "—", "synthetic demo meters")
        + kpi("DL precision / recall", f'{calib.get("precision", 0):.2f} / {calib.get("recall", 0):.2f}' if calib else "—",
              "at the calibrated threshold")
        + "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="mw-sect"><span class="t">How to read a report</span></div>' + _tiles(READING, "Reading"),
                unsafe_allow_html=True)
    st.markdown('<div class="mw-sect"><span class="t">Why a hybrid approach?</span></div>' + _tiles(WHY, "Approach"),
                unsafe_allow_html=True)

    st.markdown('<div style="height:16px"></div>', unsafe_allow_html=True)
    with st.container(key="card_pipeline"):
        st.markdown("<h4>Pipeline</h4>", unsafe_allow_html=True)
        st.graphviz_chart(PIPELINE_DOT, width="stretch")
        st.caption("Every tool is a CLI with a JSON contract; a shared analysis state (Shared Memory v3) records each "
                   "step so runs are auditable and resumable.")

    for group, tools in TOOLS:
        st.markdown(f'<div class="mw-sect"><span class="t">{esc(group)}</span></div>' + _tiles(tools, group),
                    unsafe_allow_html=True)

    st.markdown(
        '<div class="mw-sect"><span class="t">About</span></div>'
        '<div class="mw-lead">MeterWatch AI started as an engineering internship project (SUP\'COM, 2025-2026) on the '
        "detection of anomalies in smart-meter data. This public version runs on <b>synthetic data only</b>: the event "
        "catalogue, specification, incidents, meters and the demo model were generated for the demo. "
        f'Source code, documentation and tests: <a href="{GITHUB_URL}" target="_blank">GitHub repository</a>.</div>',
        unsafe_allow_html=True,
    )
