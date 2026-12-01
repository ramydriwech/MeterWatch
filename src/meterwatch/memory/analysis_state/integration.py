from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .models import (
    AnalysisState,
    ArtifactRecord,
    CompactError,
    ErrorRecord,
    EventRecord,
    LogIteration,
    LogSequenceRef,
    LogUnitState,
    NonLogIteration,
    NonLogSourceRef,
    NonLogUnitState,
    ToolRunRecord,
    UnitFinalResult,
    utc_now,
)
from .store import (
    JOURNAL_FILENAMES,
    _append_jsonl_unlocked,
    _atomic_write,
    append_journal_records,
    ensure_journal_files,
    journal_path_for_state,
    load_raw_state_payload,
    load_state,
    mutate_state_only,
    mutate_state_and_append,
    read_jsonl,
    state_lock,
)


RETRIEVAL_TOOL_KEYS = {"searchfaiss", "searchjira", "expandevidencecontext", "rerankevidence"}


def stable_id(*parts: Any, prefix: str, length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def read_tool_output(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Tool output not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid tool output JSON {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("Tool output JSON must contain an object.")
    return payload


def _tool_key(value: str) -> str:
    return "".join(ch for ch in str(value or "").strip().lower() if ch.isalnum())


def _status_from_payload(payload: Mapping[str, Any]) -> str:
    raw = str(payload.get("status") or "success").strip().lower()
    if raw in {"success", "completed", "ready", "ok", "final"}:
        return "success"
    if raw in {"failed", "error"}:
        return "failed"
    if raw in {"skipped", "unavailable", "running", "pending"}:
        return raw
    return "success"


def _stage_status(payload: Mapping[str, Any]) -> str:
    status = _status_from_payload(payload)
    return "completed" if status == "success" else status


def _small_scalar(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:300]
    return None


def _compact_mapping(value: Mapping[str, Any], *, limit: int = 16) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for key, item in value.items():
        if len(output) >= limit:
            break
        scalar = _small_scalar(item)
        if scalar is not None or item is None:
            output[str(key)] = scalar
    return output


def _summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only orchestration-sized facts; full tool output remains on disk."""
    summary: dict[str, Any] = {}
    for key in (
        "status", "tool", "analysis_id", "analysis_unit_id", "iteration",
        "evidence_sufficient", "verdict", "confidence", "severity",
        "fusion_status", "requested_action",
    ):
        if key in payload:
            scalar = _small_scalar(payload.get(key))
            if scalar is not None or payload.get(key) is None:
                summary[key] = scalar
    nested = payload.get("summary")
    if isinstance(nested, Mapping):
        compact = _compact_mapping(nested)
        if compact:
            summary["summary"] = compact
    final_grade = payload.get("final_grade")
    if isinstance(final_grade, Mapping):
        compact_grade = {
            key: final_grade.get(key)
            for key in ("sufficient", "score", "result_count", "best_score", "next_action")
            if key in final_grade and _small_scalar(final_grade.get(key)) is not None
        }
        if compact_grade:
            summary["final_grade"] = compact_grade
    return summary


def _artifact_kind(tool_key: str) -> str:
    mapping = {
        "sequencequerybuilder": "sequence_query_request",
        "auxiliarydetectoradapter": "auxiliary_detector_input",
        "searchfaiss": "faiss_search",
        "searchjira": "jira_search",
        "expandevidencecontext": "context_expansion",
        "rerankevidence": "evidence_rerank",
        "knowledgeagent": "knowledge_agent_result",
        "hybriddetector": "hybrid_detector_result",
        "llmasajudge": "llm_judge_result",
        "dldetection": "dl_detection_result",
        "dldetectiontool": "dl_detection_result",
        "fusionagent": "fusion_result",
    }
    return mapping.get(tool_key, tool_key or "tool_output")


def _unit_type_for_id(state: AnalysisState, unit_id: str, requested: str | None = None) -> str:
    if requested is not None:
        if requested not in {"log", "non_log"}:
            raise ValueError("unit_type must be 'log' or 'non_log'")
        if requested == "log" and unit_id not in state.logs:
            raise KeyError(f"Unknown log unit: {unit_id}")
        if requested == "non_log" and unit_id not in state.non_logs:
            raise KeyError(f"Unknown non-log unit: {unit_id}")
        return requested
    in_logs = unit_id in state.logs
    in_non_logs = unit_id in state.non_logs
    if in_logs and not in_non_logs:
        return "log"
    if in_non_logs and not in_logs:
        return "non_log"
    if in_logs and in_non_logs:
        raise ValueError(f"Ambiguous unit id present in logs and non_logs: {unit_id}")
    raise KeyError(
        f"Unknown analysis_unit_id: {unit_id}. Register it in logs or non_logs before routing tool outputs."
    )


def _ensure_iteration(state: AnalysisState, unit_type: str, unit_id: str, iteration: int, phase: str | None):
    if iteration < 1:
        raise ValueError("iteration must be >= 1")
    effective_phase = phase or ("phase1" if iteration == 1 else "guided_reanalysis")
    if effective_phase not in {"phase1", "guided_reanalysis"}:
        raise ValueError("phase must be phase1 or guided_reanalysis")
    if unit_type == "log":
        unit = state.logs[unit_id]
        for row in unit.iterations:
            if row.iteration == iteration:
                if phase and row.phase != phase:
                    raise ValueError(f"Iteration {iteration} already exists with phase={row.phase!r}")
                return unit, row
        row = LogIteration(iteration=iteration, phase=effective_phase)
        unit.iterations.append(row)
    else:
        unit = state.non_logs[unit_id]
        for row in unit.iterations:
            if row.iteration == iteration:
                if phase and row.phase != phase:
                    raise ValueError(f"Iteration {iteration} already exists with phase={row.phase!r}")
                return unit, row
        row = NonLogIteration(iteration=iteration, phase=effective_phase)
        unit.iterations.append(row)
    unit.iterations.sort(key=lambda item: item.iteration)
    unit.current_iteration = max(unit.current_iteration, iteration)
    return unit, row


def _set_stage(stage: Any, source: Path, payload: Mapping[str, Any]) -> None:
    stage.status = _stage_status(payload)
    stage.output_ref = str(source)
    stage.summary = _summary(payload)
    if stage.status == "failed":
        stage.last_error = str(payload.get("error") or payload.get("message") or payload.get("failure_reason") or "") or None
    else:
        stage.last_error = None
    stage.updated_at = utc_now()


def _route_unit_tool_output(
    state: AnalysisState,
    *,
    unit_type: str,
    unit_id: str,
    iteration: int,
    phase: str | None,
    tool_name: str,
    source: Path,
    payload: Mapping[str, Any],
) -> bool:
    key = _tool_key(tool_name)
    if key == "llmreasoning":
        raise ValueError(
            "LLM_Reasoning is not part of Analysis_State_Shared_Memory v3.0. "
            "Use LLM_as_a_Judge, routed to rag.llm_as_judge."
        )
    # Retrieval sub-tools are intentionally journal-only in v3.
    if key in RETRIEVAL_TOOL_KEYS:
        return False

    unit, row = _ensure_iteration(state, unit_type, unit_id, iteration, phase)
    routed = True
    if key in {"dldetection", "dldetectiontool"}:
        if unit_type != "log":
            raise ValueError("DL output cannot be routed to non_logs in v3.0")
        _set_stage(row.dl, source, payload)
    elif key in {"sequencequerybuilder", "auxiliarydetectoradapter"}:
        _set_stage(row.rag.query_builder, source, payload)
    elif key == "knowledgeagent":
        _set_stage(row.rag.knowledge_agent, source, payload)
        value = payload.get("evidence_sufficient")
        if isinstance(value, bool):
            row.rag.knowledge_agent.evidence_sufficient = value
    elif key == "hybriddetector":
        _set_stage(row.rag.detector, source, payload)
    elif key == "llmasajudge":
        _set_stage(row.rag.llm_as_judge, source, payload)
        verdict = payload.get("verdict")
        row.rag.llm_as_judge.verdict = str(verdict) if verdict is not None else None
        confidence = payload.get("confidence")
        if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
            row.rag.llm_as_judge.confidence = float(confidence)
        else:
            row.rag.llm_as_judge.confidence = None
    elif key == "fusionagent":
        if unit_type != "log":
            raise ValueError("Fusion output cannot be routed to non_logs in v3.0")
        _set_stage(row.fusion, source, payload)
        row.fusion.fusion_status = str(payload.get("fusion_status") or payload.get("status") or "") or None
        action = payload.get("requested_action")
        if action is None and isinstance(payload.get("phase2"), Mapping):
            action = payload["phase2"].get("required_action")
        if action is None and isinstance(payload.get("actions"), list) and payload["actions"]:
            first = payload["actions"][0]
            if isinstance(first, Mapping):
                action = first.get("type")
        row.fusion.requested_action = str(action) if action else None
    else:
        routed = False

    if routed:
        row.updated_at = utc_now()
        if unit.status == "pending":
            unit.status = "phase1_running"
        if key == "fusionagent" and unit_type == "log":
            action_to_status = {
                "guided_knowledge_retrieval": "rag_reanalysis_required",
                "guided_hybrid_detection": "rag_reanalysis_required",
                "guided_dl_reanalysis": "dl_reanalysis_required",
                "rag_reanalysis": "rag_reanalysis_required",
                "llm_reanalysis": "llm_reanalysis_required",
                "dl_reanalysis": "dl_reanalysis_required",
                "extend_context": "extended_context_required",
                "needs_review": "needs_review",
            }
            unit.status = action_to_status.get(row.fusion.requested_action, "evaluating")
        state.workflow.active_unit_type = unit_type
        state.workflow.active_unit_id = unit_id
        state.workflow.current_iteration = iteration
        state.workflow.current_phase = row.phase
        state.workflow.status = "running"
        state.status = "running" if state.status == "initialized" else state.status
    return routed


def _set_preprocessing_component(component: Any, source: Path, payload: Mapping[str, Any]) -> None:
    component.status = _stage_status(payload)
    component.output_ref = str(source)
    component.last_error = (
        str(payload.get("error") or payload.get("message") or "") or None
        if component.status == "failed" else None
    )
    component.updated_at = utc_now()


def _route_global_tool_output(state: AnalysisState, tool_name: str, source: Path, payload: Mapping[str, Any]) -> bool:
    key = _tool_key(tool_name)
    if key == "llmreasoning":
        raise ValueError("LLM_Reasoning is removed from v3.0")
    if key in {"ragpreprocessing", "ragpreprocessor"}:
        _set_preprocessing_component(state.preprocessing.logs, source, payload)
        _set_preprocessing_component(state.preprocessing.non_logs, source, payload)
        return True
    if key in {"dlpreprocessing", "dlpreprocessor"}:
        _set_preprocessing_component(state.preprocessing.dl, source, payload)
        return True
    if key in {"canonicaleventbuilder", "sequencebuilder"}:
        _set_preprocessing_component(state.preprocessing.logs, source, payload)
        return True
    return False


def _artifact_and_event(
    state: AnalysisState,
    *,
    tool_name: str,
    source: Path,
    unit_type: str | None,
    unit_id: str | None,
    iteration: int | None,
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any] | None,
) -> tuple[ArtifactRecord, EventRecord]:
    artifact_id = stable_id(
        tool_name, unit_type, unit_id, iteration, source, source.stat().st_mtime_ns,
        prefix="artifact",
    )
    artifact = ArtifactRecord(
        artifact_id=artifact_id,
        tool_name=tool_name,
        kind=_artifact_kind(_tool_key(tool_name)),
        path=str(source),
        unit_type=unit_type,
        analysis_unit_id=unit_id,
        iteration=iteration,
        metadata={**dict(metadata or {}), "payload_status": payload.get("status")},
    )
    event = EventRecord(
        event_id=stable_id(state.analysis_id, artifact_id, "tool_output", prefix="event"),
        event_type="tool_output_registered",
        source=tool_name,
        unit_type=unit_type,
        analysis_unit_id=unit_id,
        iteration=iteration,
        payload={
            "artifact_id": artifact_id,
            "path": str(source),
            "status": _status_from_payload(payload),
        },
    )
    return artifact, event


def register_tool_output(
    *,
    state_path: str | Path,
    tool_name: str,
    output_json: str | Path,
    analysis_unit_id: str | None = None,
    unit_type: str | None = None,
    iteration: int | None = None,
    phase: str | None = None,
    expected_revision: int | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> AnalysisState:
    state_file = Path(state_path).expanduser().resolve()
    source = Path(output_json).expanduser().resolve()
    payload = read_tool_output(source)
    current = load_state(state_file)
    if expected_revision is not None and current.revision != expected_revision:
        from .store import RevisionConflictError
        raise RevisionConflictError(f"Expected revision {expected_revision}, found {current.revision}.")
    payload_analysis_id = str(payload.get("analysis_id") or "").strip()
    if payload_analysis_id and payload_analysis_id != current.analysis_id:
        raise ValueError(
            f"Tool output analysis_id={payload_analysis_id!r} does not match state analysis_id={current.analysis_id!r}."
        )
    payload_unit = str(payload.get("analysis_unit_id") or "").strip() or None
    target_unit = analysis_unit_id or payload_unit
    if analysis_unit_id and payload_unit and analysis_unit_id != payload_unit:
        raise ValueError("CLI/API analysis_unit_id does not match output payload analysis_unit_id")
    target_iteration = iteration
    if target_iteration is None and payload.get("iteration") is not None:
        target_iteration = int(payload["iteration"])
    if target_unit and target_iteration is None:
        target_iteration = 1
    effective_unit_type: str | None = None
    if target_unit:
        effective_unit_type = _unit_type_for_id(current, target_unit, unit_type)
    elif unit_type is not None:
        raise ValueError("unit_type requires analysis_unit_id")

    key = _tool_key(tool_name)
    if key == "llmreasoning":
        raise ValueError(
            "LLM_Reasoning is removed from v3.0; no llm_reasoning route exists."
        )
    artifact, event = _artifact_and_event(
        current,
        tool_name=tool_name,
        source=source,
        unit_type=effective_unit_type,
        unit_id=target_unit,
        iteration=target_iteration,
        payload=payload,
        metadata=metadata,
    )
    records = {
        "artifacts": [artifact.model_dump(mode="json")],
        "events": [event.model_dump(mode="json")],
    }

    # Internal retrieval/unknown outputs are intentionally external-only unless a
    # recognized operational stage is actually routed.
    will_route = key in {
        "dldetection", "dldetectiontool", "sequencequerybuilder", "auxiliarydetectoradapter",
        "knowledgeagent", "hybriddetector", "llmasajudge", "fusionagent",
        "ragpreprocessing", "ragpreprocessor", "dlpreprocessing", "dlpreprocessor",
        "canonicaleventbuilder", "sequencebuilder",
    }
    if not will_route or key in RETRIEVAL_TOOL_KEYS:
        append_journal_records(state_file, "artifacts", records["artifacts"])
        append_journal_records(state_file, "events", records["events"])
        return load_state(state_file)

    def mutate(state: AnalysisState) -> None:
        routed = False
        if target_unit:
            routed = _route_unit_tool_output(
                state,
                unit_type=str(effective_unit_type),
                unit_id=target_unit,
                iteration=int(target_iteration),
                phase=phase,
                tool_name=tool_name,
                source=source,
                payload=payload,
            )
        else:
            routed = _route_global_tool_output(state, tool_name, source, payload)
        if not routed:
            return
        if state.status == "initialized":
            state.status = "running"

    return mutate_state_and_append(
        state_file,
        mutate,
        journal_records=records,
        expected_revision=expected_revision,
    )


def _read_jsonl_objects(source: Path, label: str) -> list[dict[str, Any]]:
    if not source.is_file():
        raise FileNotFoundError(f"{label} JSONL not found: {source}")
    rows: list[dict[str, Any]] = []
    for line_no, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {label} JSONL line {line_no}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{label} line {line_no} must be an object")
        rows.append(payload)
    if not rows:
        raise ValueError(f"{label} JSONL contains no units")
    return rows


def register_log_units(
    *,
    state_path: str | Path,
    log_units_jsonl: str | Path,
    replace: bool = False,
    manifest_path: str | None = None,
    events_path: str | None = None,
    occurrences_path: str | None = None,
    event_count: int | None = None,
    expected_revision: int | None = None,
    journal_event: bool = True,
) -> AnalysisState:
    source = Path(log_units_jsonl).expanduser().resolve()
    rows = _read_jsonl_objects(source, "log units")
    seen: set[str] = set()
    normalized: list[tuple[LogSequenceRef, int, int, str | None]] = []
    for idx, payload in enumerate(rows, start=1):
        unit_id = str(payload.get("analysis_unit_id") or "").strip()
        if not unit_id:
            raise ValueError(f"log units line {idx}: missing analysis_unit_id")
        if unit_id in seen:
            raise ValueError(f"duplicate analysis_unit_id: {unit_id}")
        seen.add(unit_id)
        event_indices = payload.get("event_indices")
        if not isinstance(event_indices, list) or not event_indices:
            raise ValueError(f"log units line {idx}: event_indices must be a non-empty list")
        try:
            indices = [int(x) for x in event_indices]
        except Exception as exc:
            raise ValueError(f"log units line {idx}: event_indices must contain integers") from exc
        window_size = int(payload.get("window_size"))
        stride = int(payload.get("stride"))
        if len(indices) != window_size:
            raise ValueError(f"log units line {idx}: len(event_indices) must equal window_size")
        if indices[0] != int(payload.get("start_event_index")) or indices[-1] != int(payload.get("end_event_index")):
            raise ValueError(f"log units line {idx}: start/end bounds do not match event_indices")
        if any(b != a + 1 for a, b in zip(indices, indices[1:])):
            raise ValueError(f"log units line {idx}: event_indices must be contiguous")
        ref = LogSequenceRef(
            analysis_unit_id=unit_id,
            sequence_index=int(payload.get("sequence_index")),
            start_event_index=indices[0],
            end_event_index=indices[-1],
        )
        normalized.append((ref, window_size, stride, str(payload.get("analysis_id") or "").strip() or None))
    window_sizes = {w for _, w, _, _ in normalized}
    strides = {s for _, _, s, _ in normalized}
    if len(window_sizes) != 1 or len(strides) != 1:
        raise ValueError("all log units must use the same window_size and stride")

    current = load_state(state_path)
    event = EventRecord(
        event_id=stable_id(current.analysis_id, source, source.stat().st_mtime_ns, "logs_registered", prefix="event"),
        event_type="logs_registered",
        source="Analysis_State_Shared_Memory",
        payload={
            "logs_units_path": str(source),
            "sequence_count": len(normalized),
            "window_size": next(iter(window_sizes)),
            "stride": next(iter(strides)),
        },
    )

    def mutate(state: AnalysisState) -> None:
        for _, _, _, source_analysis_id in normalized:
            if source_analysis_id and source_analysis_id != state.analysis_id:
                raise ValueError(
                    f"Log unit analysis_id={source_analysis_id!r} does not match state analysis_id={state.analysis_id!r}"
                )
        if replace:
            state.logs = {}
        for ref, _, _, _ in normalized:
            if ref.analysis_unit_id in state.non_logs:
                raise ValueError(f"unit id already used by non_logs: {ref.analysis_unit_id}")
            if ref.analysis_unit_id in state.logs and not replace:
                raise ValueError(f"log unit already registered: {ref.analysis_unit_id}")
            state.logs[ref.analysis_unit_id] = LogUnitState(sequence=ref)
        state.canonical_data.logs_units_path = str(source)
        state.canonical_data.log_sequence_count = len(state.logs)
        state.canonical_data.window_size = next(iter(window_sizes))
        state.canonical_data.stride = next(iter(strides))
        if manifest_path is not None:
            state.canonical_data.manifest_path = str(Path(manifest_path).expanduser().resolve())
        if events_path is not None:
            state.canonical_data.events_path = str(Path(events_path).expanduser().resolve())
        if occurrences_path is not None:
            state.canonical_data.occurrences_path = str(Path(occurrences_path).expanduser().resolve())
        if event_count is not None:
            state.canonical_data.event_count = int(event_count)
        state.workflow.status = "running"
        state.status = "running"

    if not journal_event:
        return mutate_state_only(
            state_path,
            mutate,
            expected_revision=expected_revision,
        )
    return mutate_state_and_append(
        state_path,
        mutate,
        journal_records={"events": [event.model_dump(mode="json")]},
        expected_revision=expected_revision,
    )


# Backward-compatible API name for already-developed sequence builder wrappers.
register_analysis_units = register_log_units


def register_non_log_units(
    *,
    state_path: str | Path,
    non_log_units_jsonl: str | Path,
    replace: bool = False,
    expected_revision: int | None = None,
    journal_event: bool = True,
) -> AnalysisState:
    source = Path(non_log_units_jsonl).expanduser().resolve()
    rows = _read_jsonl_objects(source, "non-log units")
    seen: set[str] = set()
    normalized: list[tuple[NonLogSourceRef, str | None]] = []
    for idx, payload in enumerate(rows, start=1):
        unit_id = str(payload.get("analysis_unit_id") or "").strip()
        if not unit_id:
            raise ValueError(f"non-log units line {idx}: missing analysis_unit_id")
        if unit_id in seen:
            raise ValueError(f"duplicate analysis_unit_id: {unit_id}")
        seen.add(unit_id)
        chunk = payload.get("chunk") if isinstance(payload.get("chunk"), Mapping) else {}
        source_refs = payload.get("source_refs") if isinstance(payload.get("source_refs"), Mapping) else {}
        source_file = chunk.get("file_name") or source_refs.get("input_path")
        ref = NonLogSourceRef(
            analysis_unit_id=unit_id,
            block_name=str(payload.get("block_name") or "").strip() or None,
            source_file=str(source_file) if source_file else None,
            chunk_index=int(chunk["chunk_index"]) if chunk.get("chunk_index") is not None else None,
            start_row=int(chunk["start_row"]) if chunk.get("start_row") is not None else None,
            end_row_exclusive=int(chunk["end_row_exclusive"]) if chunk.get("end_row_exclusive") is not None else None,
        )
        normalized.append((ref, str(payload.get("analysis_id") or "").strip() or None))

    current = load_state(state_path)
    event = EventRecord(
        event_id=stable_id(current.analysis_id, source, source.stat().st_mtime_ns, "non_logs_registered", prefix="event"),
        event_type="non_logs_registered",
        source="Analysis_State_Shared_Memory",
        payload={"non_logs_units_path": str(source), "non_log_unit_count": len(normalized)},
    )

    def mutate(state: AnalysisState) -> None:
        for _, source_analysis_id in normalized:
            if source_analysis_id and source_analysis_id != state.analysis_id:
                raise ValueError(
                    f"Non-log unit analysis_id={source_analysis_id!r} does not match state analysis_id={state.analysis_id!r}"
                )
        if replace:
            state.non_logs = {}
        for ref, _ in normalized:
            if ref.analysis_unit_id in state.logs:
                raise ValueError(f"unit id already used by logs: {ref.analysis_unit_id}")
            if ref.analysis_unit_id in state.non_logs and not replace:
                raise ValueError(f"non-log unit already registered: {ref.analysis_unit_id}")
            state.non_logs[ref.analysis_unit_id] = NonLogUnitState(source=ref)
        state.canonical_data.non_logs_units_path = str(source)
        state.canonical_data.non_log_unit_count = len(state.non_logs)
        state.workflow.status = "running"
        state.status = "running"

    if not journal_event:
        return mutate_state_only(
            state_path,
            mutate,
            expected_revision=expected_revision,
        )
    return mutate_state_and_append(
        state_path,
        mutate,
        journal_records={"events": [event.model_dump(mode="json")]},
        expected_revision=expected_revision,
    )


def set_unit_status(
    *, state_path: str | Path, analysis_unit_id: str, status: str,
    unit_type: str | None = None, expected_revision: int | None = None,
) -> AnalysisState:
    current = load_state(state_path)
    effective_type = _unit_type_for_id(current, analysis_unit_id, unit_type)
    event = EventRecord(
        event_id=stable_id(current.analysis_id, analysis_unit_id, status, current.revision, prefix="event"),
        event_type="unit_status_changed",
        source="Analysis_State_Shared_Memory",
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        payload={"status": status},
    )

    def mutate(state: AnalysisState) -> None:
        target = state.logs[analysis_unit_id] if effective_type == "log" else state.non_logs[analysis_unit_id]
        target.status = status
        state.workflow.active_unit_type = effective_type
        state.workflow.active_unit_id = analysis_unit_id

    return mutate_state_and_append(
        state_path,
        mutate,
        journal_records={"events": [event.model_dump(mode="json")]},
        expected_revision=expected_revision,
    )


def set_unit_final_result(
    *, state_path: str | Path, analysis_unit_id: str, status: str,
    result_ref: str | None = None, summary: Mapping[str, Any] | None = None,
    unit_type: str | None = None, expected_revision: int | None = None,
) -> AnalysisState:
    current = load_state(state_path)
    effective_type = _unit_type_for_id(current, analysis_unit_id, unit_type)
    event = EventRecord(
        event_id=stable_id(current.analysis_id, analysis_unit_id, status, result_ref, current.revision, prefix="event"),
        event_type="unit_final_result_set",
        source="Analysis_State_Shared_Memory",
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        payload={"status": status, "result_ref": result_ref},
    )

    def mutate(state: AnalysisState) -> None:
        target = state.logs[analysis_unit_id] if effective_type == "log" else state.non_logs[analysis_unit_id]
        target.final_result = UnitFinalResult(
            status=status,
            result_ref=str(Path(result_ref).expanduser().resolve()) if result_ref else None,
            summary=_compact_mapping(dict(summary or {}), limit=24),
            decided_at=utc_now(),
        )
        target.status = "completed" if status in {"success", "completed", "final"} else target.status

    return mutate_state_and_append(
        state_path,
        mutate,
        journal_records={"events": [event.model_dump(mode="json")]},
        expected_revision=expected_revision,
    )


def add_event(
    *, state_path: str | Path, event_type: str, source: str,
    payload: Mapping[str, Any] | None = None, analysis_unit_id: str | None = None,
    unit_type: str | None = None, iteration: int | None = None,
    expected_revision: int | None = None,
) -> AnalysisState:
    state = load_state(state_path)
    if expected_revision is not None and state.revision != expected_revision:
        from .store import RevisionConflictError
        raise RevisionConflictError(f"Expected revision {expected_revision}, found {state.revision}.")
    effective_type = None
    if analysis_unit_id:
        effective_type = _unit_type_for_id(state, analysis_unit_id, unit_type)
    event = EventRecord(
        event_id=stable_id(state.analysis_id, event_type, source, analysis_unit_id, iteration, utc_now(), prefix="event"),
        event_type=event_type,
        source=source,
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        payload=dict(payload or {}),
    )
    append_journal_records(state_path, "events", [event.model_dump(mode="json")])
    return load_state(state_path)


def start_tool_run(
    *, state_path: str | Path, tool_name: str, inputs: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None, analysis_unit_id: str | None = None,
    unit_type: str | None = None, iteration: int | None = None,
    expected_revision: int | None = None,
) -> tuple[AnalysisState, str]:
    state = load_state(state_path)
    if expected_revision is not None and state.revision != expected_revision:
        from .store import RevisionConflictError
        raise RevisionConflictError(f"Expected revision {expected_revision}, found {state.revision}.")
    effective_type = None
    if analysis_unit_id:
        effective_type = _unit_type_for_id(state, analysis_unit_id, unit_type)
    run_id = stable_id(state.analysis_id, tool_name, analysis_unit_id, iteration, utc_now(), prefix="run")
    now = utc_now()
    record = ToolRunRecord(
        record_type="started",
        run_id=run_id,
        tool_name=tool_name,
        status="running",
        created_at=now,
        started_at=now,
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        inputs=dict(inputs or {}),
        metadata=dict(metadata or {}),
    )
    event = EventRecord(
        event_id=stable_id(state.analysis_id, run_id, "started", prefix="event"),
        event_type="tool_run_started",
        source=tool_name,
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        payload={"run_id": run_id},
    )
    append_journal_records(state_path, "tool_runs", [record.model_dump(mode="json")])
    append_journal_records(state_path, "events", [event.model_dump(mode="json")])
    return load_state(state_path), run_id


def _find_run_start(state_path: str | Path, run_id: str) -> dict[str, Any]:
    rows = read_jsonl(journal_path_for_state(state_path, "tool_runs"))
    for row in reversed(rows):
        if row.get("run_id") == run_id and row.get("record_type") == "started":
            return row
    raise KeyError(f"Unknown run_id: {run_id}")


def complete_tool_run(
    *, state_path: str | Path, run_id: str, status: str,
    output_artifact_ids: Sequence[str] | None = None, error: str | None = None,
    expected_revision: int | None = None,
) -> AnalysisState:
    state = load_state(state_path)
    if expected_revision is not None and state.revision != expected_revision:
        from .store import RevisionConflictError
        raise RevisionConflictError(f"Expected revision {expected_revision}, found {state.revision}.")
    start = _find_run_start(state_path, run_id)
    if status not in {"success", "failed", "skipped"}:
        raise ValueError("tool run completion status must be success, failed or skipped")
    now = utc_now()
    record = ToolRunRecord(
        record_type="completed",
        run_id=run_id,
        tool_name=str(start.get("tool_name") or "unknown"),
        status=status,
        created_at=now,
        started_at=start.get("started_at"),
        completed_at=now,
        unit_type=start.get("unit_type"),
        analysis_unit_id=start.get("analysis_unit_id"),
        iteration=start.get("iteration"),
        output_artifact_ids=list(output_artifact_ids or []),
        error=error,
        metadata=dict(start.get("metadata") or {}),
    )
    event = EventRecord(
        event_id=stable_id(state.analysis_id, run_id, status, prefix="event"),
        event_type="tool_run_completed",
        source=record.tool_name,
        unit_type=record.unit_type,
        analysis_unit_id=record.analysis_unit_id,
        iteration=record.iteration,
        payload={"run_id": run_id, "status": status},
    )
    append_journal_records(state_path, "tool_runs", [record.model_dump(mode="json")])
    append_journal_records(state_path, "events", [event.model_dump(mode="json")])
    if status == "failed" and error:
        record_error(
            state_path=state_path,
            source=record.tool_name,
            message=error,
            recoverable=True,
            analysis_unit_id=record.analysis_unit_id,
            unit_type=record.unit_type,
            iteration=record.iteration,
        )
    return load_state(state_path)


def record_error(
    *, state_path: str | Path, source: str, message: str, recoverable: bool = True,
    details: Mapping[str, Any] | None = None, analysis_unit_id: str | None = None,
    unit_type: str | None = None, iteration: int | None = None,
    expected_revision: int | None = None,
) -> AnalysisState:
    current = load_state(state_path)
    effective_type = None
    if analysis_unit_id:
        effective_type = _unit_type_for_id(current, analysis_unit_id, unit_type)
    error_id = stable_id(current.analysis_id, source, analysis_unit_id, iteration, message, utc_now(), prefix="error")
    full = ErrorRecord(
        error_id=error_id,
        source=source,
        message=message,
        recoverable=recoverable,
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        details=dict(details or {}),
    )
    compact = CompactError(
        source=source,
        message=message[:1000],
        created_at=full.created_at,
        recoverable=recoverable,
        unit_type=effective_type,
        unit_id=analysis_unit_id,
        iteration=iteration,
    )
    event = EventRecord(
        event_id=stable_id(current.analysis_id, error_id, "error", prefix="event"),
        event_type="error_recorded",
        source=source,
        unit_type=effective_type,
        analysis_unit_id=analysis_unit_id,
        iteration=iteration,
        payload={"error_id": error_id, "recoverable": recoverable},
    )

    def mutate(state: AnalysisState) -> None:
        state.errors.count += 1
        if not recoverable:
            state.errors.fatal_count += 1
        state.errors.last_error = compact
        if not recoverable:
            state.status = "failed"

    return mutate_state_and_append(
        state_path,
        mutate,
        journal_records={
            "errors": [full.model_dump(mode="json")],
            "events": [event.model_dump(mode="json")],
        },
        expected_revision=expected_revision,
    )


def _v2_stage(stage: Any) -> dict[str, Any]:
    data = dict(stage or {}) if isinstance(stage, Mapping) else {}
    return {
        "status": data.get("status", "pending"),
        "output_ref": data.get("output_ref") or data.get("report_path"),
        "summary": _compact_mapping(data.get("summary") or {}, limit=16),
        "last_error": data.get("last_error"),
        "updated_at": data.get("updated_at"),
    }


def _v2_to_v3_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if str(payload.get("schema_version") or "") != "2.0":
        raise ValueError("migrate-v2 requires a schema_version 2.0 state")
    request = dict(payload.get("request") or {})
    request = {key: request.get(key) for key in (
        "product", "meter_id", "meter_ids", "meter_type", "time_range", "raw_input_files",
        "goal", "user_goal", "options",
    ) if key in request}
    canonical = dict(payload.get("canonical_data") or {})
    old_workflow = dict(payload.get("workflow") or {})
    old_orchestrator = dict(payload.get("orchestrator") or {})

    logs: dict[str, Any] = {}
    for unit_id, unit_raw in dict(payload.get("analysis_units") or {}).items():
        unit = dict(unit_raw or {})
        sequence = dict(unit.get("sequence") or {})
        iterations: list[dict[str, Any]] = []
        for old_row in list(unit.get("iterations") or []):
            if not isinstance(old_row, Mapping):
                continue
            rag = dict(old_row.get("rag") or {})
            judge_source = rag.get("judge") if isinstance(rag.get("judge"), Mapping) else None
            if not judge_source or not judge_source.get("output_ref"):
                judge_source = rag.get("llm_reasoning") if isinstance(rag.get("llm_reasoning"), Mapping) else {}
            ka = _v2_stage(rag.get("knowledge_agent"))
            if isinstance(rag.get("knowledge_agent"), Mapping):
                ka["evidence_sufficient"] = rag["knowledge_agent"].get("evidence_sufficient")
            judge = _v2_stage(judge_source)
            judge_summary = dict(judge.get("summary") or {})
            judge["verdict"] = judge_summary.get("verdict")
            judge["confidence"] = judge_summary.get("confidence") if isinstance(judge_summary.get("confidence"), (int, float)) else None
            fusion = _v2_stage(old_row.get("fusion"))
            if isinstance(old_row.get("fusion"), Mapping):
                fusion["fusion_status"] = old_row["fusion"].get("fusion_status")
                fusion["requested_action"] = old_row["fusion"].get("requested_action")
            iterations.append({
                "iteration": int(old_row.get("iteration") or 1),
                "phase": old_row.get("phase") or "phase1",
                "status": old_row.get("status") or "running",
                "dl": _v2_stage(old_row.get("dl")),
                "rag": {
                    "query_builder": _v2_stage(rag.get("query_builder")),
                    "knowledge_agent": ka,
                    "detector": _v2_stage(rag.get("detector")),
                    "llm_as_judge": judge,
                },
                "fusion": fusion,
                "created_at": old_row.get("created_at") or utc_now(),
                "updated_at": old_row.get("updated_at") or utc_now(),
            })
        final_result = unit.get("final_result") if isinstance(unit.get("final_result"), Mapping) else None
        logs[str(unit_id)] = {
            "sequence": {
                "analysis_unit_id": sequence.get("analysis_unit_id") or unit_id,
                "sequence_index": int(sequence.get("sequence_index") or 0),
                "start_event_index": int(sequence.get("start_event_index") or 0),
                "end_event_index": int(sequence.get("end_event_index") or 0),
            },
            "status": unit.get("status") or "pending",
            "current_iteration": int(unit.get("current_iteration") or 0),
            "iterations": iterations,
            "final_result": final_result,
        }

    old_pre = dict(payload.get("preprocessing") or {})
    old_rag_pre = dict(old_pre.get("rag") or {})
    old_dl_pre = dict(old_pre.get("dl") or {})
    def pre_component(src: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "status": src.get("status", "pending"),
            "output_ref": src.get("output_ref") or src.get("report_path"),
            "last_error": src.get("last_error"),
            "updated_at": src.get("updated_at"),
        }

    old_conflict = dict(payload.get("conflict_resolution") or {})
    conflict_detected = bool(old_conflict.get("conflict_detected"))
    conflict_status = old_conflict.get("status") or "not_started"
    conflict_count = 1 if conflict_detected else 0
    resolved_count = 1 if conflict_detected and conflict_status == "resolved" else 0
    unresolved_count = 1 if old_conflict.get("unresolved") or conflict_status == "unresolved" else 0

    old_errors = [row for row in list(payload.get("errors") or []) if isinstance(row, Mapping)]
    last_error = None
    if old_errors:
        row = old_errors[-1]
        unit_id = row.get("analysis_unit_id")
        last_error = {
            "source": str(row.get("source") or "unknown"),
            "message": str(row.get("message") or "")[:1000],
            "created_at": row.get("created_at") or utc_now(),
            "recoverable": bool(row.get("recoverable", True)),
            "unit_type": "log" if unit_id in logs else None,
            "unit_id": unit_id,
            "iteration": row.get("iteration"),
        }

    old_global = dict(payload.get("global_evaluation") or {})
    global_defaults = {
        "status": old_global.get("status", "pending"),
        "logs_processed": int(old_global.get("logs_processed") or 0),
        "non_logs_processed": int(old_global.get("non_logs_processed") or 0),
        "log_anomalies": int(old_global.get("log_anomalies") or 0),
        "non_log_anomalies": int(old_global.get("non_log_anomalies") or 0),
        "total_anomalies": int(old_global.get("total_anomalies") or 0),
        "conflicts_detected": int(old_global.get("conflicts_detected") or 0),
        "conflicts_resolved": int(old_global.get("conflicts_resolved") or 0),
        "needs_review_count": int(old_global.get("needs_review_count") or 0),
        "updated_at": old_global.get("updated_at"),
    }

    active_unit = old_workflow.get("active_analysis_unit_id")
    result = {
        "schema_version": "3.0",
        "analysis_id": payload.get("analysis_id"),
        "revision": int(payload.get("revision") or 0),
        "status": payload.get("status") or "initialized",
        "created_at": payload.get("created_at") or utc_now(),
        "updated_at": utc_now(),
        "request": request,
        "canonical_data": {
            "manifest_path": canonical.get("manifest_path"),
            "events_path": canonical.get("events_path"),
            "occurrences_path": canonical.get("occurrences_path"),
            "logs_units_path": canonical.get("logs_units_path") or canonical.get("analysis_units_path"),
            "non_logs_units_path": canonical.get("non_logs_units_path"),
            "event_count": int(canonical.get("event_count") or 0),
            "log_sequence_count": int(canonical.get("log_sequence_count") or canonical.get("sequence_count") or len(logs)),
            "non_log_unit_count": 0,
            "window_size": canonical.get("window_size"),
            "stride": canonical.get("stride"),
        },
        "workflow": {
            "status": old_workflow.get("status") or payload.get("status") or "initialized",
            "active_unit_type": "log" if active_unit in logs else None,
            "active_unit_id": active_unit if active_unit in logs else None,
            "current_phase": old_orchestrator.get("current_phase") or "initialization",
            "current_iteration": int(old_orchestrator.get("iteration") or 0),
            "requested_action": old_orchestrator.get("requested_action"),
        },
        "preprocessing": {
            "logs": pre_component(old_rag_pre),
            "non_logs": pre_component(old_rag_pre),
            "dl": pre_component(old_dl_pre),
        },
        "logs": logs,
        "non_logs": {},
        "conflict_resolution": {
            "status": conflict_status,
            "iteration": int(old_conflict.get("iteration") or 0),
            "max_iterations": int(old_conflict.get("max_iterations") or 3),
            "conflict_count": conflict_count,
            "resolved_count": resolved_count,
            "unresolved_count": unresolved_count,
        },
        "global_evaluation": global_defaults,
        "final_incidents": list(payload.get("final_incidents") or []),
        "errors": {
            "count": len(old_errors),
            "fatal_count": sum(1 for row in old_errors if not bool(row.get("recoverable", True))),
            "last_error": last_error,
        },
    }
    return AnalysisState.model_validate(result).model_dump(mode="json")


def migrate_v2_state_file(
    *, state_path: str | Path, backup: bool = True, overwrite_journals: bool = True,
) -> tuple[AnalysisState, Path | None]:
    state_file = Path(state_path).expanduser().resolve()
    raw = load_raw_state_payload(state_file)
    if str(raw.get("schema_version") or "") != "2.0":
        raise ValueError("migrate-v2 requires an existing schema_version 2.0 analysis_state.json")
    converted = _v2_to_v3_payload(raw)
    backup_path: Path | None = None

    with state_lock(state_file):
        if backup:
            backup_path = state_file.with_name("analysis_state.v2.backup.json")
            shutil.copy2(state_file, backup_path)
        _atomic_write(state_file, converted)
        ensure_journal_files(state_file)
        if overwrite_journals:
            for filename in JOURNAL_FILENAMES.values():
                (state_file.parent / filename).write_text("", encoding="utf-8")

        logs = set(converted.get("logs") or {})
        artifacts: list[dict[str, Any]] = []
        for row in list(raw.get("artifacts") or []):
            if not isinstance(row, Mapping):
                continue
            unit_id = row.get("analysis_unit_id")
            item = dict(row)
            item["unit_type"] = "log" if unit_id in logs else None
            item.pop("metadata", None) if item.get("metadata") is None else None
            item.setdefault("metadata", {})
            artifacts.append(ArtifactRecord.model_validate(item).model_dump(mode="json"))
        if artifacts:
            _append_jsonl_unlocked(journal_path_for_state(state_file, "artifacts"), artifacts)

        tool_runs: list[dict[str, Any]] = []
        for row in list(raw.get("tool_runs") or []):
            if not isinstance(row, Mapping):
                continue
            unit_id = row.get("analysis_unit_id")
            status = str(row.get("status") or "running")
            record_type = "completed" if status in {"success", "failed", "skipped"} or row.get("completed_at") else "started"
            item = ToolRunRecord(
                record_type=record_type,
                run_id=str(row.get("run_id") or stable_id(row, prefix="run")),
                tool_name=str(row.get("tool_name") or "unknown"),
                status=status if status in {"running", "success", "failed", "skipped"} else "running",
                created_at=row.get("completed_at") or row.get("started_at") or utc_now(),
                started_at=row.get("started_at"),
                completed_at=row.get("completed_at"),
                unit_type="log" if unit_id in logs else None,
                analysis_unit_id=unit_id,
                iteration=row.get("iteration"),
                inputs=dict(row.get("inputs") or {}),
                output_artifact_ids=list(row.get("output_artifact_ids") or []),
                error=row.get("error"),
                metadata=dict(row.get("metadata") or {}),
            )
            tool_runs.append(item.model_dump(mode="json"))
        if tool_runs:
            _append_jsonl_unlocked(journal_path_for_state(state_file, "tool_runs"), tool_runs)

        events: list[dict[str, Any]] = []
        for row in list(raw.get("events") or []):
            if not isinstance(row, Mapping):
                continue
            unit_id = row.get("analysis_unit_id")
            item = EventRecord(
                event_id=str(row.get("event_id") or stable_id(row, prefix="event")),
                event_type=str(row.get("event_type") or "legacy_event"),
                source=str(row.get("source") or "unknown"),
                created_at=row.get("created_at") or utc_now(),
                unit_type="log" if unit_id in logs else None,
                analysis_unit_id=unit_id,
                iteration=row.get("iteration"),
                payload=dict(row.get("payload") or {}),
            )
            events.append(item.model_dump(mode="json"))
        migration_event = EventRecord(
            event_id=stable_id(converted["analysis_id"], "v2_to_v3", utc_now(), prefix="event"),
            event_type="state_migrated_v2_to_v3",
            source="Analysis_State_Shared_Memory",
            payload={"backup_path": str(backup_path) if backup_path else None},
        )
        events.append(migration_event.model_dump(mode="json"))
        _append_jsonl_unlocked(journal_path_for_state(state_file, "events"), events)

        errors: list[dict[str, Any]] = []
        for row in list(raw.get("errors") or []):
            if not isinstance(row, Mapping):
                continue
            unit_id = row.get("analysis_unit_id")
            item = ErrorRecord(
                error_id=str(row.get("error_id") or stable_id(row, prefix="error")),
                source=str(row.get("source") or "unknown"),
                message=str(row.get("message") or ""),
                created_at=row.get("created_at") or utc_now(),
                recoverable=bool(row.get("recoverable", True)),
                unit_type="log" if unit_id in logs else None,
                analysis_unit_id=unit_id,
                iteration=row.get("iteration"),
                details=dict(row.get("details") or {}),
            )
            errors.append(item.model_dump(mode="json"))
        if errors:
            _append_jsonl_unlocked(journal_path_for_state(state_file, "errors"), errors)

    return load_state(state_file), backup_path
