# LLM_as_a_Judge (historical logic adapted) v1.0.0

Reuses the old validated judge logic after the adapted historical detector.

Preserved:
- exact old judge prompts (`judge_system_prompt`, `judge_user_prompt`, `judge_fix_prompt`);
- verdicts `true_positive`, `false_positive`, `needs_review`;
- severity only for true positives;
- strict JSON/schema checks;
- **exact-substring grounding** for judge evidence;
- repair prompt after an invalid response;
- historical default `max_attempts=4`;
- deterministic grounded `needs_review` fallback.

Interface-only adaptation: nested detector records are deterministically flattened before the historical judge logic, equivalent to the old cleaning/flattening stage.

If the detector emits zero candidates, the judge performs **zero LLM calls** and returns `no_anomaly`.

PowerShell:
```bash
python -m meterwatch.detection.llm_judge.tool run \
  --analysis-id $analysisId \
  --analysis-unit-id $unitId \
  --analysis-iteration 1 \
  --output-root "data/processed" \
  --backend ollama \
  --model "qwen3:4b-instruct" \
  --ollama-host "http://localhost:11434" \
  --overwrite
```

Output: `data/processed/<analysis_id>/rag/judge/<analysis_unit_id>/llm_judge_i<iteration>.json`.

## Shared Memory v3 routing (v1.0.1)

For an integrated `seq_*` run, the detector output is resolved from `logs.<seq>.iterations[N].rag.detector.output_ref`. The Judge result is registered as `logs.<seq>.iterations[N].rag.llm_as_judge`. The physical output file remains under `rag/judge/<seq>/`.
