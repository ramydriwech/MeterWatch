# End-to-end checks (manual)

These scripts run real tools against a **local Ollama server** and real run directories, so they
are not part of the automated suite: CI and the quick start run `pytest tests --ignore=tests/e2e`.

| File | What it checks |
|---|---|
| `test_hybrid_fusion_one_sequence_e2e.py` | The complete DL + RAG + Fusion workflow on exactly one log sequence, with the shared-memory journals |
| `retest_fusion_existing_sequence.py` | Re-runs the Fusion Agent on a sequence of an existing run |
| `TEST_FUSION_AGENT_INTEGRATION.ps1` | DL preprocessing and detection, results registered in the shared analysis state, then the Fusion Agent (PowerShell) |
| `TEST_DL_LOG_ADAPTER_E2E.ps1` | Canonical events → sequences → DL preprocessing and detection, each result registered in the shared analysis state (PowerShell) |
| `COMPARE_FUSION_MODELS.ps1` | Same unit fused with several local models, to compare their verdicts |

Prerequisites: `ollama serve` with the models given in each script, and a run directory under
`data/processed/` produced by `python -m meterwatch.orchestration run`.
