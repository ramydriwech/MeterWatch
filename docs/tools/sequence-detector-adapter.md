# Sequence_Detector_Adapter v1.0.0

Purpose: adapt the **current validated RAG sequence representation** to the input contract used by the historical `hybrid_detect_all` detector, without modifying `rag_preprocessing`.

Mapping:
- sequence `core_text` -> historical `METER_DATA_CHUNK`
- `context_before_text` -> historical `CONTEXT_CHUNK.prev_lines`
- Query Builder `device_context` -> `CONTEXT_CHUNK.device_context`
- auxiliary refs are preserved as references only
- `context_after` is intentionally **not injected into the detector prompt**, because the historical detector used lookback only.

Integrated PowerShell:
```bash
python -m meterwatch.detection.sequence_adapter build-one \
  --analysis-id $analysisId \
  --analysis-unit-id $unitId \
  --analysis-iteration 1 \
  --output-root "data/processed" \
  --write-output \
  --overwrite
```

Output:
`data/processed/<analysis_id>/rag/detector_adapter/<analysis_unit_id>/detector_input_i<iteration>.json`

No detection or anomaly inference is performed by this adapter.

## Shared Memory v3 note (v1.1.0)

For orchestrated log processing, the adapter now reads the sequence from:

```text
logs.<seq_id>
```

and the target Query Builder output from:

```text
logs.<seq_id>.iterations[N].rag.query_builder.output_ref
```

`preprocessing.logs.output_ref` is used as a lightweight discovery pointer for `sequence_views.jsonl`. The CLI override `--sequence-views-path` remains available.

This adapter is log-only. Non-log chunks use `Auxiliary_Detector_Adapter`.
