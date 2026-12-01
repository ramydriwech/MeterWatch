# llm_as_a_judge_aux v1.0.1

Shared Memory v3 routing-only adaptation for non-log `aux_*` units.

Routing:

`non_logs[aux_*].iterations[N].rag.detector.output_ref`
→ `llm_as_a_judge_aux`
→ `non_logs[aux_*].iterations[N].rag.llm_as_judge`

Unit tests:

```bash
python -m unittest -v \
  tests.test_llm_as_a_judge_aux_historical \
  tests.test_llm_as_a_judge_aux_shared_memory_v3
```

Optional stale-routing regression test:

```bash
pytest -q tests/test_aux_copy_routing.py
```
