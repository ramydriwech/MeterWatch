# Hybrid_Detector (historical logic adapted) v1.0.0

This package replaces the failed new `LLM_Reasoning` business logic with the validated historical `hybrid_detect_all` detection philosophy.

## Preserved historical behavior
- original `system_prompt.md` and `user_prompt.md` are copied unchanged;
- **unknown anomalies only**;
- known Jira patterns are suppressed;
- FP feedback suppresses emission; UNCERTAIN feedback favors abstention;
- historical `CandidateList` / Pydantic validation;
- candidate span normalization, exact previous-row context, event enrichment, stable candidate IDs;
- no new `known/unknown/uncertain` candidate schema, no new business repair layer.

## Interface adaptations only
1. input comes from `Sequence_Detector_Adapter` or `Auxiliary_Detector_Adapter` instead of scanning legacy TOON/JSON directories;
2. documentary context comes from `Knowledge_Agent.selected_evidence` instead of the detector's internal FAISS retrieval;
3. Ollama transport is configurable; local Ollama uses `format="json"` (not JSON Schema);
4. feedback retrieval remains separate and optional. Existing FAISS feedback can be reused when `langchain_community` is installed, or preselected feedback can be provided as JSONL.

Integrated PowerShell:
```bash
python -m meterwatch.detection.hybrid_detector.tool run \
  --analysis-id $analysisId \
  --analysis-unit-id $unitId \
  --analysis-iteration 1 \
  --output-root "data/processed" \
  --backend ollama \
  --model "qwen3:4b-instruct" \
  --ollama-host "http://localhost:11434" \
  --feedback-faiss-dir "db/feedback_faiss" \
  --overwrite
```

Default Knowledge Agent evidence count is **5**, matching the historical detector `top_k=5`; text limits remain 9000 total / 800 per evidence document.

Output:
`data/processed/<analysis_id>/rag/detector/<analysis_unit_id>/hybrid_detector_i<iteration>.json`

## v1.0.1 invalid-JSON resilience
The first detector prompt remains identical to v1.0. When an LLM returns invalid/incomplete JSON, the tool retries up to `--max-attempts` (default 3) with a larger generation budget. If all attempts fail, a failed artifact plus raw-response debug files are written instead of silently treating the sequence as normal.

Recommended local test:
```bash
python -m meterwatch.detection.hybrid_detector.tool run \
  --analysis-id $analysisId \
  --analysis-unit-id $unitId \
  --analysis-iteration $iteration \
  --output-root $outputRoot \
  --backend ollama \
  --model $llmModel \
  --ollama-host $ollamaHost \
  --timeout 300 \
  --num-predict 1200 \
  --max-attempts 3 \
  --temperature 0.1 \
  --overwrite
```
