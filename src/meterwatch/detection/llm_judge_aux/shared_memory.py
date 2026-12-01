from __future__ import annotations
import json
from pathlib import Path
from typing import Any

def read_json(path: str|Path) -> dict[str,Any]:
    p=Path(path).expanduser().resolve(); obj=json.loads(p.read_text(encoding='utf-8-sig'))
    if not isinstance(obj,dict): raise ValueError(f'Expected JSON object: {p}')
    return obj

def resolve_detector_output(*, analysis_id: str, analysis_unit_id: str, iteration: int, output_root: str|Path, explicit: str|None=None) -> Path:
    if explicit:
        p=Path(explicit).expanduser().resolve()
    else:
        root=Path(output_root).expanduser().resolve(); p=root/analysis_id/'rag'/'detector'/analysis_unit_id/f'hybrid_detector_i{iteration}.json'
        if not p.is_file():
            try:
                from meterwatch.memory.analysis_state.store import load_state_for_analysis
            except ModuleNotFoundError as exc:
                raise RuntimeError(
                    'Shared Memory v3 required unless --detector-output is provided'
                ) from exc
            state=load_state_for_analysis(output_root,analysis_id)
            if analysis_unit_id not in state.non_logs:
                raise KeyError(
                    f'Unknown non-log unit: {analysis_unit_id}. '
                    'llm_as_a_judge_aux uses non_logs[...] in Shared Memory v3; '
                    'use the standard judge tool for logs.'
                )
            unit=state.non_logs[analysis_unit_id]
            row=next((x for x in unit.iterations if int(x.iteration)==int(iteration)),None)
            ref=getattr(getattr(row.rag,'detector',None),'output_ref',None) if row else None
            if ref: p=Path(ref).expanduser().resolve()
    if not p.is_file(): raise FileNotFoundError(p)
    return p
