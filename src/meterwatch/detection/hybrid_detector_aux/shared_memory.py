from __future__ import annotations
import json
from pathlib import Path
from typing import Any


def read_json(path: str | Path) -> dict[str, Any]:
    p = Path(path).expanduser().resolve()
    obj = json.loads(p.read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object: {p}")
    return obj


def resolve_integrated_inputs(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    iteration: int,
    output_root: str | Path,
    detector_input: str | None = None,
    knowledge_output: str | None = None,
) -> tuple[Path, Path]:
    adapter = Path(detector_input).expanduser().resolve() if detector_input else None
    ka = Path(knowledge_output).expanduser().resolve() if knowledge_output else None

    if adapter is None or ka is None:
        try:
            from meterwatch.memory.analysis_state.store import load_state_for_analysis
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Shared Memory v3 required unless both --detector-input and --knowledge-output are provided"
            ) from exc

        state = load_state_for_analysis(output_root, analysis_id)
        if analysis_unit_id not in state.non_logs:
            raise KeyError(
                f"Unknown non-log unit: {analysis_unit_id}. "
                "hybrid_detector_aux uses non_logs[...] in Shared Memory v3."
            )
        unit = state.non_logs[analysis_unit_id]
        row = next(
            (x for x in unit.iterations if int(x.iteration) == int(iteration)),
            None,
        )
        if row is None:
            raise ValueError(f"Iteration {iteration} is missing for non-log unit {analysis_unit_id}")

        if adapter is None:
            if not row.rag.query_builder.output_ref:
                raise ValueError("Auxiliary_Detector_Adapter/query_builder output_ref is missing")
            adapter = Path(row.rag.query_builder.output_ref).expanduser().resolve()

        if ka is None:
            if not row.rag.knowledge_agent.output_ref:
                raise ValueError("Knowledge_Agent output_ref is missing")
            ka = Path(row.rag.knowledge_agent.output_ref).expanduser().resolve()

    if not adapter.is_file():
        raise FileNotFoundError(adapter)
    if not ka.is_file():
        raise FileNotFoundError(ka)
    return adapter, ka
