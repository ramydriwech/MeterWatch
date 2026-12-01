# Architecture

MeterWatch analyses one smart-meter export at a time. The export is a JSON document with
identity fields, **event logs** (`[timestamp, "code:name"]` pairs) and **profile blocks**
(load profiles, billing data, registers). The pipeline produces one verdict per analysis
unit — `anomaly`, `needs_review` or `non_anomaly` — with the evidence behind it.

## Analysis units

| Unit | Built by | Content | Analysed by |
|---|---|---|---|
| **Log sequence** (`seq_xxxxx`) | Sequence Builder | 20 consecutive canonical events (stride 5) across all event logs | DL branch **and** RAG branch, reconciled by the Fusion Agent |
| **Profile chunk** (`aux_xxxx`) | RAG Preprocessing + Auxiliary Adapter | 20 rows of a load profile / register block, rendered as text | RAG branch (auxiliary detector + judge) |

## Data flow

```
export.json
  └─ Canonical Event Builder ── canonical_manifest.json, canonical_events.jsonl
       └─ Sequence Builder ──── analysis_units.jsonl (20-event windows)
            ├─ DL Preprocessing ─ features (66 numeric + 5 text embeddings → PCA 64) → scaled tensors
            │    └─ DL Detection ─ reconstruction error per sequence vs a fixed threshold
            └─ Query Builder ──── grounded question + retrieval goal
                 └─ Knowledge Agent ─ plan → Search FAISS / Search Jira → expand → rerank → grade
                      └─ Hybrid Detector (LLM) ─ candidate rule violations with evidence refs
                           └─ LLM-as-a-Judge ── TP / FP / needs_review per candidate
  Fusion Agent ◄── DL result + judged RAG result
     ├─ final verdict, or
     └─ guided re-analysis (knowledge | detector | DL), at most 3 rounds
  Display Results ── reports/detection_report.{md,json}
```

## Orchestration and contracts

- Every tool is a module runnable as `python -m meterwatch.<package>` with a JSON output
  contract (Pydantic models in `meterwatch.contracts` and per-tool `models.py`, JSON schemas
  in `meterwatch/schemas/`).
- The **orchestrator** runs each tool in a subprocess, validates its output and registers it in
  the **shared analysis state** (`shared_memory/analysis_state.json`). Tools never write the
  state directly — the orchestrator checks the state digest before and after each call.
- The state stores the *current* status of every unit and iteration; append-only journals
  (`events.jsonl`, `tool_runs.jsonl`, `artifacts_index.jsonl`, `errors.jsonl`) keep the history,
  so a run is auditable after the fact.
- Failures are recorded per unit and the run continues: a run is `completed`, `partial` or
  `failed`.

## Knowledge layer

- **Knowledge base** per product: Markdown specifications are chunked by heading, rules and
  event catalogues (JSON) are indexed one document per entry. Each product gets a FAISS index
  (dense embeddings) and a BM25 index; `hybrid` mode fuses both with Reciprocal Rank Fusion.
- **Jira history** is searched by exact issue key, lexical relevance or sentence-transformer
  similarity.
- The **Knowledge Agent** (LangGraph) plans retrieval steps with a rule-based or LLM planner,
  applies guardrails (allowed tools, modes and metadata filters), grades the evidence and
  iterates (max 3) until coverage is sufficient. A semantic memory tracks identifiers, symptoms
  and product context across iterations.

## Fusion

The Fusion Agent compares the DL decision with the judged RAG result. When they agree with
enough confidence it finalises the verdict. When they conflict or evidence is thin, it asks for
one targeted action — retrieve more knowledge, re-run the detector with guidance, or re-run the
DL detection on a widened window — and re-decides. The budget is bounded (default three rounds);
if no reliable branch remains, the unit ends as `needs_review` rather than a guessed label.

The RAG branch reports rule violations; finding none is *neutral* (confidence 0), not a proof of
normality. A sequence that both branches consider normal is therefore finalised as `non_anomaly`
only when the DL confidence reaches `minimum_final_confidence` (0.65). On a healthy meter the DL
triage sends the sequences closest to the threshold, so these typically end as `needs_review`: no
false alarm, borderline cases escalated to a human.

## DL threshold

An autoencoder only gives a score; the decision needs a threshold. The orchestrator passes a
**fixed threshold** to DL Detection: `--dl-threshold`, or by default the `decision_threshold`
stored in the model manifest by `scripts/evaluate_demo_model.py` (99th percentile of the
reconstruction errors of healthy meters never seen in training). Without calibration the tool
falls back to the 95th percentile of the analysed meter's own scores, which always flags about
5 % of sequences, even on a healthy meter.

## DL triage

With `--log-unit-selection dl_top --max-log-units K`, the DL branch scores **every** sequence
first and only the K highest reconstruction errors go through the LLM branch. This keeps the
cost of a run proportional to K instead of the size of the export.

## LLM and embedding backends

| Concern | Backends | Configuration |
|---|---|---|
| Chat (detectors, judges, fusion, query builder, planner) | `ollama`, `groq` (any OpenAI-compatible API) | `--llm-backend`, `GROQ_API_KEY`, `MW_GROQ_MODEL`, `MW_OPENAI_BASE_URL` |
| Embeddings (knowledge base) | `ollama` (`/api/embed`), `sentence-transformers` (in-process) | `--knowledge-embedding-backend`, recorded in the index manifest |

All LLM calls go through `meterwatch.llm` (rate-limit retries, model fallback, JSON mode).
Ollama model tags (`family:tag`) sent to Groq are mapped to the configured Groq model, so the
same command line works with both providers.
