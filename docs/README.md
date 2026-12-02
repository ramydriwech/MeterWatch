# Documentation

Start with the **[architecture](architecture.md)**: analysis units, data flow, orchestration and
contracts, knowledge layer, fusion and the DL threshold. Then each tool has its own page, in the
order the pipeline runs them. Example payloads of every contract are in [`examples/`](../examples/).

## Ingestion

- [Canonical contracts](tools/canonical-contracts.md): the canonical event and manifest models
- [Canonical Event Builder](tools/canonical-event-builder.md): raw export → deduplicated canonical events
- [Sequence Builder](tools/sequence-builder.md): canonical events → 20-event analysis units
- [RAG preprocessing](tools/rag-preprocessing.md): load profiles and registers → text chunks

## Deep-learning branch

- [DL preprocessing](tools/dl-preprocessing.md): 66 numeric features + text embeddings per event
- [DL detection](tools/dl-detection.md): LSTM-Transformer autoencoder and the calibrated threshold

## Knowledge layer

- [Knowledge base build](tools/knowledge-base-build.md) and [status](tools/knowledge-base-status.md)
- [Search FAISS](tools/search-faiss.md): dense, BM25 and hybrid (RRF) search over the specification
- [Search Jira](tools/search-jira.md): exact, lexical and semantic search over past incidents
- [Expand evidence context](tools/expand-evidence-context.md) and [Rerank evidence](tools/rerank-evidence.md)
- [Knowledge Agent](tools/knowledge-agent.md) and its [architecture](tools/knowledge-agent-architecture.md) (LangGraph)

## Detection and decision

- [Sequence Query Builder](tools/sequence-query-builder.md): a grounded question per unit
- [Sequence detector adapter](tools/sequence-detector-adapter.md): unit → detector input
- [Hybrid Detector](tools/hybrid-detector.md): LLM rule-violation candidates with evidence
- [LLM-as-a-Judge](tools/llm-as-a-judge.md): true positive, false positive or needs review
- [Shared memory](tools/analysis-state-shared-memory.md) and [auxiliary shared memory](tools/auxiliary-shared-memory.md): the auditable analysis state

## Media

[`assets/`](assets/) holds the demo of the app (`demo.gif`, `demo.mp4`) and the logo.
