# Analysis_State_Shared_Memory v3.0

## Purpose

`Analysis_State_Shared_Memory` is the lightweight operational memory for the hybrid DL + RAG/LLM anomaly-analysis workflow.

Version 3.0 separates **current orchestration state** from **append-only technical history**:

```text
data/processed/<analysis_id>/shared_memory/
├── analysis_state.json
├── artifacts_index.jsonl
├── tool_runs.jsonl
├── events.jsonl
└── errors.jsonl
```

`analysis_state.json` contains only information needed by the Supervisor and pipeline tools. Large retrieval plans, tool inputs, artifact registries, event history and full error details are not duplicated in the main state.

## v3 state contract

Top-level keys:

```text
schema_version
analysis_id
revision
status
created_at
updated_at
request
canonical_data
workflow
preprocessing
logs
non_logs
conflict_resolution
global_evaluation
final_incidents
errors
```

Removed from the main state:

```text
analysis_units
detections
retrieval
knowledge_agent (global)
artifacts
tool_runs
events
extensions
final_decision
orchestrator
```

### Logs

```text
logs.seq_x
├── sequence
├── status
├── current_iteration
├── iterations[]
│   ├── dl
│   ├── rag
│   │   ├── query_builder
│   │   ├── knowledge_agent
│   │   ├── detector
│   │   └── llm_as_judge
│   └── fusion
└── final_result
```

### Non-logs

```text
non_logs.aux_x
├── source
├── status
├── current_iteration
├── iterations[]
│   └── rag
│       ├── query_builder
│       ├── knowledge_agent
│       ├── detector
│       └── llm_as_judge
└── final_result
```

There is deliberately **no `dl` and no `fusion`** under non-log iterations.

`judge` is renamed to `llm_as_judge`. `llm_reasoning` is removed and attempts to route `LLM_Reasoning` raise an explicit error.

## Initialize a v3 analysis

```bash
python -m meterwatch.memory.analysis_state.tool init \
  --analysis-id analysis_001 \
  --product volta \
  --meter-id MTR1030712345671 \
  --meter-type MX100 \
  --input-file "data/raw/example.json" \
  --goal "Hybrid anomaly analysis"
```

This creates all five shared-memory files immediately.

## Register log sequences

Preferred command:

```bash
python -m meterwatch.memory.analysis_state.tool register-log-units \
  --analysis-id analysis_001 \
  --log-units-jsonl "data/processed/analysis_001/shared/analysis_units.jsonl" \
  --event-count 2474
```

For compatibility, `register-analysis-units --analysis-units-jsonl ...` remains an alias and writes into `logs`.

## Register non-log chunks

The command accepts the JSONL requests produced by `Auxiliary_Detector_Adapter`:

```bash
python -m meterwatch.memory.analysis_state.tool register-non-log-units \
  --analysis-id analysis_001 \
  --non-log-units-jsonl "data/processed/analysis_001/rag/auxiliary_detector/query_requests.jsonl"
```

## Register tool output

```bash
python -m meterwatch.memory.analysis_state.tool register-tool-output \
  --analysis-id analysis_001 \
  --tool-name LLM_as_a_Judge \
  --output-json "data/processed/analysis_001/rag/judge/seq_00000/llm_judge_i1.json"
```

The unit is normally read from the tool output. `--analysis-unit-id`, `--unit-type` and `--iteration` are available when explicit routing is needed.

Recognized operational routes:

```text
DL_Detection            -> logs.<seq>.iterations[i].dl
Sequence_Query_Builder  -> *.iterations[i].rag.query_builder
Auxiliary_Detector_Adapter -> non_logs.<aux>.iterations[i].rag.query_builder
Knowledge_Agent         -> *.iterations[i].rag.knowledge_agent
Hybrid_Detector         -> *.iterations[i].rag.detector
LLM_as_a_Judge          -> *.iterations[i].rag.llm_as_judge
Fusion_Agent            -> logs.<seq>.iterations[i].fusion
```

## Orchestrator scoped test runs

For a lightweight end-to-end run after full JSON ingestion and preprocessing:

```bash
python -m meterwatch.orchestration.tool run \
  --input-json "data/raw/MTR1030712345671_MX100_VOLTA 1.json" \
  --analysis-id scoped_test_5x5 \
  --knowledge-base-root knowledge_base \
  --llm-backend ollama \
  --knowledge-planner-backend ollama \
  --ollama-host http://localhost:11434 \
  --knowledge-embedding-backend ollama \
  --knowledge-embedding-model nomic-embed-text:v1.5 \
  --knowledge-embedding-host http://localhost:11434 \
  --max-log-units 5 \
  --max-non-log-blocks 5 \
  --dl-preprocess-all-logs \
  --overwrite-artifacts
```

`--max-log-units 5` limits log detection/fusion to the first 5 log sequences.
`--max-non-log-blocks 5` selects the first 5 non-log source blocks and keeps all
chunks generated from those blocks. `--dl-preprocess-all-logs` keeps DL
preprocessing global, then scopes DL detection to the selected log IDs.

When `Fusion_Agent` finalizes a log anomaly from an anomalous DL sequence and
RAG candidate evidence, `logs.<seq>.final_result.summary.anomaly_candidates`
contains the cited RAG candidates. Each candidate keeps the compact
`candidate_id`, `title`, `issue_type`, optional span/event metadata, confidence
signals, and evidence refs.

`Search_FAISS`, `Search_Jira`, `Expand_Evidence_Context` and `Rerank_Evidence` are **external-only**: their artifacts are indexed without adding retrieval history to `analysis_state.json` and without incrementing the state revision.

## External journals

```bash
python -m meterwatch.memory.analysis_state.tool show-journal \
  --analysis-id analysis_001 \
  --journal artifacts \
  --tail 20
```

Allowed journal names: `artifacts`, `tool_runs`, `events`, `errors`.

## Validate

```bash
python -m meterwatch.memory.analysis_state.tool validate \
  --analysis-id analysis_001
```

## Explicit migration from v2

v3 intentionally does not silently rewrite v2 files.

```bash
python -m meterwatch.memory.analysis_state.tool migrate-v2 \
  --analysis-id rag_e2e_test_001
```

Default behavior:

1. create `analysis_state.v2.backup.json`;
2. convert `analysis_units -> logs`;
3. convert `rag.judge -> rag.llm_as_judge`;
4. remove `llm_reasoning`;
5. externalize old artifacts, tool runs, events and errors;
6. validate the resulting v3 state.

## Tests

```bash
python -m unittest -v tests.test_analysis_state_shared_memory_v3
```
