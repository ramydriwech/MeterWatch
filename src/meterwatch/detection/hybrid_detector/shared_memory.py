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
    root = Path(output_root).expanduser().resolve()
    adapter = (
        Path(detector_input).expanduser().resolve()
        if detector_input
        else root
        / analysis_id
        / "rag"
        / "detector_adapter"
        / analysis_unit_id
        / f"detector_input_i{iteration}.json"
    )

    if knowledge_output:
        ka = Path(knowledge_output).expanduser().resolve()
    else:
        try:
            from meterwatch.memory.analysis_state.store import load_state_for_analysis
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "Shared Memory v3 required unless --knowledge-output is provided"
            ) from exc

        state = load_state_for_analysis(output_root, analysis_id)
        if analysis_unit_id not in state.logs:
            raise KeyError(
                f"Unknown log unit: {analysis_unit_id}. "
                "Hybrid_Detector uses logs[...] in Shared Memory v3; "
                "use the auxiliary detector tool for non_logs."
            )
        unit = state.logs[analysis_unit_id]
        rows = sorted(
            (x for x in unit.iterations if int(x.iteration) <= int(iteration)),
            key=lambda x: int(x.iteration),
            reverse=True,
        )
        row = next(
            (
                x for x in rows
                if x.rag.knowledge_agent.status == "completed"
                and x.rag.knowledge_agent.output_ref
                and Path(x.rag.knowledge_agent.output_ref).expanduser().is_file()
            ),
            None,
        )
        if row is None:
            raise ValueError("Knowledge_Agent output_ref is missing")
        ka = Path(row.rag.knowledge_agent.output_ref).expanduser().resolve()

    if not adapter.is_file():
        raise FileNotFoundError(adapter)
    if not ka.is_file():
        raise FileNotFoundError(ka)
    return adapter, ka
