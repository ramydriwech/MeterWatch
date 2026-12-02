# Contract examples

One example per data contract exchanged by the pipeline tools, to read alongside the tool
documentation. All values are synthetic.

| File | What it is | Produced by | Docs |
|---|---|---|---|
| `canonical_manifest.example.json` | Identity of the export: meter, source file, canonicalisation settings | Canonical Event Builder | [canonical contracts](../docs/tools/canonical-contracts.md) |
| `canonical_event.example.json` | One canonical event (log, timestamp, event id and name, source position) | Canonical Event Builder | [canonical event builder](../docs/tools/canonical-event-builder.md) |
| `event_occurrence.example.json` | Every raw occurrence of one logical event across export snapshots | Canonical Event Builder | [canonical event builder](../docs/tools/canonical-event-builder.md) |
| `canonicalization_report.example.json` | Counts and checks of one canonicalisation run | Canonical Event Builder | [canonical event builder](../docs/tools/canonical-event-builder.md) |
| `analysis_unit.example.json`, `analysis_units.example.jsonl` | A 20-event analysis unit (one, then a list) | Sequence Builder | [sequence builder](../docs/tools/sequence-builder.md) |
| `sequence_view.example.json` | The rendered view of a unit given to the RAG branch | RAG preprocessing | [rag preprocessing](../docs/tools/rag-preprocessing.md) |
| `dl_detection_result_v1.example.json` | Reconstruction error and decision for one sequence | DL Detection | [dl detection](../docs/tools/dl-detection.md) |
| `sequence_query_request.example.json` | The grounded question built for the Knowledge Agent | Sequence Query Builder | [query builder](../docs/tools/sequence-query-builder.md) |
| `knowledge_agent_config.example.json` | Planner, retrieval and iteration settings of the Knowledge Agent | configuration | [knowledge agent](../docs/tools/knowledge-agent.md) |
| `llm_reasoning_input.example.json`, `llm_reasoning_output.example.json` | Input (question, sequence, retrieved knowledge) and output (verdict, candidates) of the LLM reasoning step | Hybrid Detector | [hybrid detector](../docs/tools/hybrid-detector.md) |
| `guided_reanalysis_guidance.example.json` | What the Fusion Agent asks for when it requests a re-analysis | Fusion Agent | [architecture](../docs/architecture.md#fusion) |
| `analysis_state.example.json` | The shared analysis state (schema 3.0) that the orchestrator keeps for a whole run | Orchestrator | [shared memory](../docs/tools/analysis-state-shared-memory.md) |
