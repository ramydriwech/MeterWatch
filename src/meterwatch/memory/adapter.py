from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from meterwatch.memory.analysis_state.integration import (
    _route_global_tool_output,
    _route_unit_tool_output,
    add_event as add_state_event,
    record_error as record_state_error,
    register_log_units,
    set_unit_status as set_state_unit_status,
)
from meterwatch.memory.analysis_state.models import (
    AnalysisState,
    NonLogSourceRef,
    NonLogUnitState,
    UnitFinalResult,
    utc_now,
)
from meterwatch.memory.analysis_state.store import (
    RevisionConflictError,
    load_state,
    mutate_state_only,
    safe_analysis_id,
    state_path,
)

TOOL_NAME = "Shared_Memory_Adapter"
TOOL_VERSION = "1.0.0"
DEFAULT_OUTPUT_ROOT = Path("data/processed")


@dataclass(frozen=True)
class UnitRoute:
    routed_tool_name: str
    allowed_unit_types: frozenset[str]


UNIT_ROUTES: dict[str, UnitRoute] = {
    "sequencequerybuilder": UnitRoute("Sequence_Query_Builder", frozenset({"log"})),
    "knowledgeagent": UnitRoute("Knowledge_Agent", frozenset({"log", "non_log"})),
    "hybriddetector": UnitRoute("Hybrid_Detector", frozenset({"log"})),
    "hybriddetectoraux": UnitRoute("Hybrid_Detector", frozenset({"non_log"})),
    "llmasajudge": UnitRoute("LLM_as_a_Judge", frozenset({"log"})),
    "llmasajudgeaux": UnitRoute("LLM_as_a_Judge", frozenset({"non_log"})),
    "dldetection": UnitRoute("DL_Detection", frozenset({"log"})),
    "dldetectiontool": UnitRoute("DL_Detection", frozenset({"log"})),
    "fusionagent": UnitRoute("Fusion_Agent", frozenset({"log"})),
}

GLOBAL_TOOLS = {
    "ragpreprocessing": "RAG_Preprocessing",
    "ragpreprocessor": "RAG_Preprocessing",
    "dlpreprocessing": "DL_Preprocessing",
    "dlpreprocessor": "DL_Preprocessing",
}

JOURNAL_ONLY_TOOLS = {
    "sequencedetectoradapter",
    "searchfaiss",
    "searchjira",
    "expandevidencecontext",
    "rerankevidence",
}

SPECIAL_TOOLS = {
    "auxiliarydetectoradapter",
    "canonicaleventbuilder",
    "sequencebuilder",
}

ACCEPTED_STATUSES = {
    "success", "completed", "ready", "ok", "final", "partial",
    "failed", "error", "skipped", "unavailable", "running", "pending",
}

FUSION_ACTIONS = {
    "guided_knowledge_retrieval",
    "guided_hybrid_detection",
    "guided_dl_reanalysis",
}
FUSION_TRIGGER_REASONS = {
    "critical_dl_rag_disagreement",
    "low_fusion_confidence",
    "insufficient_knowledge",
    "rag_internal_conflict",
    "dl_uncertainty",
    "conflicting_evidence",
}
FUSION_FINAL_LABELS = {"anomaly", "non_anomaly", "needs_review"}


def _tool_key(value: str) -> str:
    return "".join(character for character in str(value or "").strip().lower() if character.isalnum())


def _read_json_object(source: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label} JSON {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {source}")
    return payload


def _read_jsonl_objects(source: Path, label: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid {label} JSONL line {line_number}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{label} JSONL line {line_number} must contain an object")
        rows.append(payload)
    if not rows:
        raise ValueError(f"{label} contains no records: {source}")
    return rows


def _path_from(value: Any, label: str) -> Path:
    if value is None or not str(value).strip():
        raise ValueError(f"Missing {label}")
    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _optional_path(value: Any, label: str) -> str | None:
    if value is None or not str(value).strip():
        return None
    return str(_path_from(value, label))


def _json_mapping(value: str | None, label: str) -> dict[str, Any]:
    if not value:
        return {}
    try:
        payload = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid {label} JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must be a JSON object")
    return payload


def _validate_fusion_payload(payload: Mapping[str, Any]) -> None:
    phase2 = payload.get("phase2")
    if not isinstance(phase2, Mapping) or not isinstance(phase2.get("required"), bool):
        raise ValueError("Fusion_Agent output requires phase2.required as a boolean")
    trigger_reasons = phase2.get("trigger_reasons")
    if not isinstance(trigger_reasons, list):
        raise ValueError("Fusion_Agent phase2.trigger_reasons must be a list")
    unknown_reasons = sorted({str(item) for item in trigger_reasons} - FUSION_TRIGGER_REASONS)
    if unknown_reasons:
        raise ValueError(f"Unsupported Fusion trigger reasons: {unknown_reasons}")
    action = phase2.get("required_action")
    top_level_action = payload.get("requested_action")
    if top_level_action is not None and action != top_level_action:
        raise ValueError("Fusion requested_action must match phase2.required_action")
    final_result = payload.get("final_result")
    if phase2["required"]:
        if action not in FUSION_ACTIONS:
            raise ValueError("Fusion Phase 2 requires exactly one supported required_action")
        if not isinstance(phase2.get("recommendation"), Mapping):
            raise ValueError("Fusion Phase 2 requires a structured recommendation")
        if not trigger_reasons:
            raise ValueError("Fusion Phase 2 requires at least one trigger reason")
        if final_result is not None:
            raise ValueError("Intermediate Fusion output cannot contain final_result")
    else:
        if action is not None or phase2.get("recommendation") is not None or trigger_reasons:
            raise ValueError("Final Fusion output cannot request Phase 2")
        if not isinstance(final_result, Mapping):
            raise ValueError("Final Fusion output requires final_result")
        if final_result.get("label") not in FUSION_FINAL_LABELS:
            raise ValueError(f"Unsupported Fusion final label: {final_result.get('label')!r}")
        confidence = final_result.get("confidence")
        if (
            not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            raise ValueError("Fusion final_result.confidence must be between 0 and 1")
        if not str(final_result.get("reason_summary") or "").strip():
            raise ValueError("Fusion final_result.reason_summary is required")
        evidence_refs = final_result.get("evidence_refs")
        if not isinstance(evidence_refs, list) or not evidence_refs:
            raise ValueError("Fusion final_result.evidence_refs must be a non-empty list")
        if final_result.get("final_result_source") not in {"dl", "rag", "fusion_agent"}:
            raise ValueError("Fusion final_result.final_result_source must be dl, rag or fusion_agent")
        anomaly_candidates = final_result.get("anomaly_candidates", [])
        if anomaly_candidates is None:
            anomaly_candidates = []
        if not isinstance(anomaly_candidates, list):
            raise ValueError("Fusion final_result.anomaly_candidates must be a list")
        if final_result.get("label") != "anomaly" and anomaly_candidates:
            raise ValueError("Fusion anomaly_candidates are only valid for anomaly final results")
        for index, candidate in enumerate(anomaly_candidates, start=1):
            if not isinstance(candidate, Mapping):
                raise ValueError(f"Fusion anomaly_candidates[{index}] must be an object")
            if not str(candidate.get("title") or "").strip():
                raise ValueError(f"Fusion anomaly_candidates[{index}].title is required")
            candidate_refs = candidate.get("evidence_refs", [])
            if candidate_refs is None:
                candidate_refs = []
            if not isinstance(candidate_refs, list):
                raise ValueError(f"Fusion anomaly_candidates[{index}].evidence_refs must be a list")
    phase2_iteration = payload.get("phase2_iteration")
    if phase2_iteration is not None:
        try:
            normalized_iteration = int(phase2_iteration)
        except (TypeError, ValueError) as exc:
            raise ValueError("Fusion phase2_iteration must be an integer between 0 and 3") from exc
        if not 0 <= normalized_iteration <= 3:
            raise ValueError("Fusion phase2_iteration must be between 0 and 3")


def _fusion_final_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    final = payload.get("final_result")
    if not isinstance(final, Mapping):
        return {}
    anomaly_candidates = final.get("anomaly_candidates", [])
    if not isinstance(anomaly_candidates, list):
        anomaly_candidates = []
    return {
        "label": str(final["label"]),
        "confidence": float(final["confidence"]),
        "final_result_source": str(final["final_result_source"]),
        "reason_summary": str(final["reason_summary"]),
        "evidence_refs": [
            str(item) for item in list(final.get("evidence_refs") or [])[:20]
        ],
        "anomaly_candidates": [
            dict(item) for item in anomaly_candidates[:20]
            if isinstance(item, Mapping)
        ],
    }


def _aux_judge_final_summary(payload: Mapping[str, Any]) -> dict[str, Any]:
    verdict = str(payload.get("verdict") or "").strip().lower()
    label = {
        "anomaly_detected": "anomaly",
        "anomaly": "anomaly",
        "no_anomaly": "non_anomaly",
        "non_anomaly": "non_anomaly",
        "needs_review": "needs_review",
    }.get(verdict)
    if label is None:
        return {}
    confidence = payload.get("confidence")
    if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
        confidence = None
    summary = payload.get("summary") if isinstance(payload.get("summary"), Mapping) else {}
    reason_summary = payload.get("reason_summary") or summary.get("reason_summary")
    evidence_refs = payload.get("evidence_refs")
    if not isinstance(evidence_refs, list):
        evidence_refs = []
    return {
        "label": label,
        "confidence": float(confidence) if confidence is not None else None,
        "reason_summary": str(reason_summary) if reason_summary else None,
        "evidence_refs": [str(item) for item in evidence_refs[:20]],
        "judge_verdict": verdict,
    }


def _existing_unit_type(state: AnalysisState, unit_id: str, requested: str | None) -> str:
    in_logs = unit_id in state.logs
    in_non_logs = unit_id in state.non_logs
    if in_logs and in_non_logs:
        raise ValueError(f"Ambiguous unit registered in logs and non_logs: {unit_id}")
    if not in_logs and not in_non_logs:
        hint = "log" if unit_id.startswith("seq_") else "non_log" if unit_id.startswith("aux_") else None
        suffix = f" (prefix suggests {hint})" if hint else ""
        raise KeyError(f"Unknown analysis_unit_id: {unit_id}{suffix}")
    actual = "log" if in_logs else "non_log"
    if requested is not None and requested != actual:
        raise ValueError(
            f"unit_type={requested!r} conflicts with Shared Memory: {unit_id!r} is registered as {actual}."
        )
    return actual


def _iteration_number(
    explicit: int | None,
    payload: Mapping[str, Any],
    current_iteration: int,
) -> int:
    raw = explicit if explicit is not None else payload.get("iteration")
    if raw is None:
        raw = current_iteration or 1
    try:
        iteration = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("iteration must be an integer >= 1") from exc
    if iteration < 1:
        raise ValueError("iteration must be >= 1")
    return iteration


def _normalized_payload(
    *,
    artifact_payload: Mapping[str, Any],
    analysis_id: str,
    tool_name: str,
    analysis_unit_id: str | None,
    iteration: int | None,
    status: str,
    summary: Mapping[str, Any] | None,
    error: str | None,
) -> dict[str, Any]:
    payload = dict(artifact_payload)
    artifact_analysis_id = str(payload.get("analysis_id") or "").strip()
    if artifact_analysis_id and artifact_analysis_id != analysis_id:
        raise ValueError(
            f"Output analysis_id={artifact_analysis_id!r} does not match {analysis_id!r}."
        )
    artifact_unit_id = str(payload.get("analysis_unit_id") or "").strip() or None
    if analysis_unit_id and artifact_unit_id and artifact_unit_id != analysis_unit_id:
        raise ValueError(
            f"Output analysis_unit_id={artifact_unit_id!r} does not match {analysis_unit_id!r}."
        )
    payload.update({"analysis_id": analysis_id, "tool": tool_name, "status": status})
    if analysis_unit_id:
        payload["analysis_unit_id"] = analysis_unit_id
    if iteration is not None:
        payload["iteration"] = iteration
    if summary is not None:
        payload["summary"] = dict(summary)
    if error is not None:
        payload["error"] = str(error)
    return payload


def _dl_result_summary(
    row: Mapping[str, Any],
    report: Mapping[str, Any],
    supplied: Mapping[str, Any] | None,
) -> dict[str, Any]:
    score = row.get("score") if isinstance(row.get("score"), Mapping) else {}
    decision = row.get("decision") if isinstance(row.get("decision"), Mapping) else {}
    compact = {
        "detection_run_id": report.get("detection_run_id"),
        "sequence_index": row.get("sequence_index"),
        "reconstruction_error": score.get("reconstruction_error"),
        "score_kind": score.get("score_kind"),
        "is_anomaly": decision.get("is_anomaly"),
        "confidence": decision.get("confidence"),
        "confidence_method": decision.get("confidence_method"),
        "threshold": decision.get("threshold"),
        "threshold_mode": decision.get("threshold_mode"),
        "threshold_percentile": decision.get("threshold_percentile"),
    }
    compact = {key: value for key, value in compact.items() if value is not None}
    compact.update(dict(supplied or {}))
    return compact


class SharedMemoryAdapter:
    """The only orchestration-facing component that routes tool results into v3 state."""

    def __init__(self, output_root: str | Path = DEFAULT_OUTPUT_ROOT) -> None:
        self.output_root = Path(output_root).expanduser().resolve()

    def _state_file(self, analysis_id: str) -> Path:
        return state_path(self.output_root, safe_analysis_id(analysis_id))

    @staticmethod
    def _validate_common(tool_name: str, unit_type: str | None, status: str) -> str:
        key = _tool_key(tool_name)
        supported = set(UNIT_ROUTES) | set(GLOBAL_TOOLS) | JOURNAL_ONLY_TOOLS | SPECIAL_TOOLS
        if key not in supported:
            raise ValueError(f"Unsupported tool_name={tool_name!r} for Shared Memory Adapter")
        if unit_type not in {None, "log", "non_log"}:
            raise ValueError("unit_type must be 'log', 'non_log' or None")
        normalized_status = str(status or "").strip().lower()
        if normalized_status not in ACCEPTED_STATUSES:
            raise ValueError(f"Unsupported tool status: {status!r}")
        return key

    def register_tool_result(
        self,
        *,
        analysis_id: str,
        tool_name: str,
        output_ref: str | Path,
        status: str,
        analysis_unit_id: str | None = None,
        unit_type: str | None = None,
        iteration: int | None = None,
        phase: str | None = None,
        summary: Mapping[str, Any] | None = None,
        error: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        expected_revision: int | None = None,
    ) -> AnalysisState:
        safe_id = safe_analysis_id(analysis_id)
        key = self._validate_common(tool_name, unit_type, status)
        source = _path_from(output_ref, "output_ref")
        state_file = self._state_file(safe_id)
        if not state_file.is_file():
            raise FileNotFoundError(f"Analysis state not found: {state_file}")
        normalized_status = str(status).strip().lower()
        metadata_dict = dict(metadata or {})

        if key == "auxiliarydetectoradapter":
            return self._register_auxiliary_result(
                state_file=state_file,
                analysis_id=safe_id,
                source=source,
                status=normalized_status,
                analysis_unit_id=analysis_unit_id,
                unit_type=unit_type,
                iteration=iteration,
                phase=phase,
                summary=summary,
                error=error,
                metadata=metadata_dict,
                expected_revision=expected_revision,
            )

        artifact_payload = _read_json_object(source, "tool output")
        payload_unit_id = str(artifact_payload.get("analysis_unit_id") or "").strip() or None
        effective_unit_id = str(analysis_unit_id or payload_unit_id or "").strip() or None

        if key == "fusionagent":
            _validate_fusion_payload(artifact_payload)

        if key == "canonicaleventbuilder":
            return self._register_canonical_result(
                state_file=state_file,
                analysis_id=safe_id,
                source=source,
                artifact_payload=artifact_payload,
                status=normalized_status,
                summary=summary,
                error=error,
                metadata=metadata_dict,
                expected_revision=expected_revision,
            )

        if key == "sequencebuilder":
            return self._register_sequence_result(
                state_file=state_file,
                analysis_id=safe_id,
                source=source,
                artifact_payload=artifact_payload,
                status=normalized_status,
                metadata=metadata_dict,
                expected_revision=expected_revision,
            )

        if key in {"dldetection", "dldetectiontool"}:
            artifacts = (
                artifact_payload.get("artifacts")
                if isinstance(artifact_payload.get("artifacts"), Mapping)
                else {}
            )
            if artifacts.get("primary_results"):
                return self._register_dl_detection_batch(
                    state_file=state_file,
                    analysis_id=safe_id,
                    source=source,
                    artifact_payload=artifact_payload,
                    status=normalized_status,
                    analysis_unit_id=effective_unit_id,
                    unit_type=unit_type,
                    iteration=iteration,
                    phase=phase,
                    summary=summary,
                    error=error,
                    expected_revision=expected_revision,
                )

        if key in JOURNAL_ONLY_TOOLS:
            state = load_state(state_file)
            if state.analysis_id != safe_id:
                raise ValueError("State analysis_id mismatch")
            if expected_revision is not None and state.revision != expected_revision:
                raise RevisionConflictError(
                    f"Expected revision {expected_revision}, found {state.revision}."
                )
            if effective_unit_id:
                _existing_unit_type(state, effective_unit_id, unit_type)
            return state

        payload = _normalized_payload(
            artifact_payload=artifact_payload,
            analysis_id=safe_id,
            tool_name=tool_name,
            analysis_unit_id=effective_unit_id,
            iteration=iteration,
            status=normalized_status,
            summary=summary,
            error=error,
        )

        if key in GLOBAL_TOOLS:
            if effective_unit_id is not None or unit_type is not None or iteration is not None:
                raise ValueError(f"{tool_name} is a global tool and must not target an analysis unit")

            def mutate_global(state: AnalysisState) -> None:
                if state.analysis_id != safe_id:
                    raise ValueError("State analysis_id mismatch")
                routed = _route_global_tool_output(state, GLOBAL_TOOLS[key], source, payload)
                if not routed:
                    raise ValueError(f"No global v3 route for {tool_name}")
                state.workflow.status = "running"
                if state.status == "initialized":
                    state.status = "running"

            return mutate_state_only(
                state_file,
                mutate_global,
                expected_revision=expected_revision,
            )

        route = UNIT_ROUTES[key]
        if effective_unit_id is None:
            raise ValueError(f"analysis_unit_id is required for {tool_name}")
        if phase not in {None, "phase1", "guided_reanalysis"}:
            raise ValueError("phase must be 'phase1', 'guided_reanalysis' or None")

        def mutate_unit(state: AnalysisState) -> None:
            if state.analysis_id != safe_id:
                raise ValueError("State analysis_id mismatch")
            actual_type = _existing_unit_type(state, effective_unit_id, unit_type)
            if actual_type not in route.allowed_unit_types:
                expected = " or ".join(sorted(route.allowed_unit_types))
                raise ValueError(
                    f"{tool_name} requires unit_type={expected!r}; "
                    f"{effective_unit_id!r} is registered as {actual_type}."
                )
            unit = state.logs[effective_unit_id] if actual_type == "log" else state.non_logs[effective_unit_id]
            effective_iteration = _iteration_number(iteration, payload, unit.current_iteration)
            payload["iteration"] = effective_iteration
            routed = _route_unit_tool_output(
                state,
                unit_type=actual_type,
                unit_id=effective_unit_id,
                iteration=effective_iteration,
                phase=phase,
                tool_name=route.routed_tool_name,
                source=source,
                payload=payload,
            )
            if not routed:
                raise ValueError(f"No v3 route for {tool_name}")
            payload_status = str(payload.get("status") or "").strip().lower()
            if payload_status in {"failed", "error"}:
                row = next(
                    item for item in unit.iterations if item.iteration == effective_iteration
                )
                row.status = "failed"
                unit.status = "failed"
            elif key == "fusionagent":
                action = payload.get("requested_action")
                if action is None and isinstance(payload.get("phase2"), Mapping):
                    action = payload["phase2"].get("required_action")
                state.workflow.requested_action = str(action) if action else None
                row = next(
                    item for item in unit.iterations if item.iteration == effective_iteration
                )
                row.status = "completed"
                final_summary = _fusion_final_summary(payload)
                if final_summary:
                    unit.final_result = UnitFinalResult(
                        status="completed",
                        result_ref=str(source),
                        summary=final_summary,
                        decided_at=utc_now(),
                    )
                    unit.status = "completed"
            elif key == "llmasajudgeaux" and actual_type == "non_log":
                row = next(
                    item for item in unit.iterations if item.iteration == effective_iteration
                )
                row.status = "completed"
                final_summary = _aux_judge_final_summary(payload)
                if final_summary:
                    unit.final_result = UnitFinalResult(
                        status="completed",
                        result_ref=str(source),
                        summary=final_summary,
                        decided_at=utc_now(),
                    )
                    unit.status = "completed"

        return mutate_state_only(
            state_file,
            mutate_unit,
            expected_revision=expected_revision,
        )

    def set_unit_status(
        self,
        *,
        analysis_id: str,
        analysis_unit_id: str,
        unit_type: str,
        status: str,
        iteration: int | None = None,
        expected_revision: int | None = None,
    ) -> AnalysisState:
        state = set_state_unit_status(
            state_path=self._state_file(safe_analysis_id(analysis_id)),
            analysis_unit_id=analysis_unit_id,
            unit_type=unit_type,
            status=status,
            expected_revision=expected_revision,
        )
        if iteration is not None and state.workflow.current_iteration != iteration:
            def mutate(current: AnalysisState) -> None:
                current.workflow.current_iteration = int(iteration)

            state = mutate_state_only(self._state_file(analysis_id), mutate)
        return state

    def record_error(
        self,
        *,
        analysis_id: str,
        source: str,
        message: str,
        fatal: bool,
        unit_type: str | None = None,
        analysis_unit_id: str | None = None,
        iteration: int | None = None,
        details: Mapping[str, Any] | None = None,
        expected_revision: int | None = None,
    ) -> AnalysisState:
        return record_state_error(
            state_path=self._state_file(safe_analysis_id(analysis_id)),
            source=source,
            message=message,
            recoverable=not fatal,
            unit_type=unit_type,
            analysis_unit_id=analysis_unit_id,
            iteration=iteration,
            details=details,
            expected_revision=expected_revision,
        )

    def finalize_analysis(
        self,
        *,
        analysis_id: str,
        status: str,
        expected_revision: int | None = None,
    ) -> AnalysisState:
        normalized = str(status).strip().lower()
        state_status = {
            "completed": "completed",
            "partial": "needs_review",
            "failed": "failed",
        }.get(normalized)
        if state_status is None:
            raise ValueError("analysis status must be completed, partial or failed")
        state_file = self._state_file(safe_analysis_id(analysis_id))

        def mutate(state: AnalysisState) -> None:
            state.status = state_status
            state.workflow.status = state_status
            state.workflow.active_unit_type = None
            state.workflow.active_unit_id = None
            state.workflow.current_phase = "finalization"
            state.workflow.requested_action = None

        state = mutate_state_only(
            state_file,
            mutate,
            expected_revision=expected_revision,
        )
        add_state_event(
            state_path=state_file,
            event_type="analysis_finalized",
            source=TOOL_NAME,
            payload={"orchestrator_status": normalized, "state_status": state_status},
        )
        return state

    def _register_dl_detection_batch(
        self,
        *,
        state_file: Path,
        analysis_id: str,
        source: Path,
        artifact_payload: Mapping[str, Any],
        status: str,
        analysis_unit_id: str | None,
        unit_type: str | None,
        iteration: int | None,
        phase: str | None,
        summary: Mapping[str, Any] | None,
        error: str | None,
        expected_revision: int | None,
    ) -> AnalysisState:
        if unit_type not in {None, "log"}:
            raise ValueError("DL_Detection requires unit_type='log'; non_log is not supported")
        if phase not in {None, "phase1", "guided_reanalysis"}:
            raise ValueError("phase must be 'phase1', 'guided_reanalysis' or None")

        report_analysis_id = str(artifact_payload.get("analysis_id") or "").strip()
        if report_analysis_id and report_analysis_id != analysis_id:
            raise ValueError(
                f"Output analysis_id={report_analysis_id!r} does not match {analysis_id!r}."
            )
        artifacts = artifact_payload.get("artifacts")
        if not isinstance(artifacts, Mapping):
            raise ValueError("DL_Detection batch report is missing artifacts")
        results_source = _path_from(artifacts.get("primary_results"), "DL detection primary results")
        rows = _read_jsonl_objects(results_source, "DL_Detection primary results")
        if analysis_unit_id:
            rows = [
                row for row in rows
                if str(row.get("analysis_unit_id") or "").strip() == analysis_unit_id
            ]
            if not rows:
                raise KeyError(f"DL detection output does not contain unit {analysis_unit_id!r}")

        report_iteration = artifact_payload.get("iteration")
        normalized: list[tuple[str, dict[str, Any], Any]] = []
        seen: set[str] = set()
        for index, raw in enumerate(rows, start=1):
            row = dict(raw)
            row_analysis_id = str(row.get("analysis_id") or "").strip()
            if row_analysis_id and row_analysis_id != analysis_id:
                raise ValueError(
                    f"DL detection result {index} analysis_id={row_analysis_id!r} "
                    f"does not match {analysis_id!r}."
                )
            unit_id = str(row.get("analysis_unit_id") or "").strip()
            if not unit_id:
                raise ValueError(f"DL detection result {index}: missing analysis_unit_id")
            if unit_id in seen:
                raise ValueError(f"Duplicate DL detection analysis_unit_id: {unit_id}")
            seen.add(unit_id)
            iteration_hint = (
                iteration
                if iteration is not None
                else row.get("iteration", report_iteration)
            )
            row_payload = _normalized_payload(
                artifact_payload=row,
                analysis_id=analysis_id,
                tool_name="DL_Detection",
                analysis_unit_id=unit_id,
                iteration=iteration if iteration is not None else None,
                status=status,
                summary=_dl_result_summary(row, artifact_payload, summary),
                error=error,
            )
            normalized.append((unit_id, row_payload, iteration_hint))

        def mutate(state: AnalysisState) -> None:
            if state.analysis_id != analysis_id:
                raise ValueError("State analysis_id mismatch")
            for unit_id, row_payload, iteration_hint in normalized:
                actual_type = _existing_unit_type(state, unit_id, unit_type)
                if actual_type != "log":
                    raise ValueError(
                        f"DL_Detection requires unit_type='log'; "
                        f"{unit_id!r} is registered as {actual_type}."
                    )
                unit = state.logs[unit_id]
                effective_iteration = _iteration_number(
                    iteration_hint,
                    row_payload,
                    unit.current_iteration,
                )
                row_payload["iteration"] = effective_iteration
                routed = _route_unit_tool_output(
                    state,
                    unit_type="log",
                    unit_id=unit_id,
                    iteration=effective_iteration,
                    phase=phase,
                    tool_name="DL_Detection",
                    source=results_source,
                    payload=row_payload,
                )
                if not routed:
                    raise ValueError("No v3 route for DL_Detection")

        return mutate_state_only(
            state_file,
            mutate,
            expected_revision=expected_revision,
        )

    def _register_canonical_result(
        self,
        *,
        state_file: Path,
        analysis_id: str,
        source: Path,
        artifact_payload: Mapping[str, Any],
        status: str,
        summary: Mapping[str, Any] | None,
        error: str | None,
        metadata: Mapping[str, Any],
        expected_revision: int | None,
    ) -> AnalysisState:
        payload = _normalized_payload(
            artifact_payload=artifact_payload,
            analysis_id=analysis_id,
            tool_name="Canonical_Event_Builder",
            analysis_unit_id=None,
            iteration=None,
            status=status,
            summary=summary,
            error=error,
        )
        outputs = artifact_payload.get("outputs") if isinstance(artifact_payload.get("outputs"), Mapping) else {}
        manifest_ref = metadata.get("manifest_path") or outputs.get("manifest")
        events_ref = metadata.get("events_path") or outputs.get("events")
        occurrences_ref = metadata.get("occurrences_path") or outputs.get("occurrences")
        event_count_raw = metadata.get("event_count", artifact_payload.get("canonical_event_count"))

        resolved_manifest = _optional_path(manifest_ref, "canonical manifest") if manifest_ref else None
        resolved_events = _optional_path(events_ref, "canonical events") if events_ref else None
        resolved_occurrences = _optional_path(occurrences_ref, "event occurrences") if occurrences_ref else None

        def mutate(state: AnalysisState) -> None:
            if state.analysis_id != analysis_id:
                raise ValueError("State analysis_id mismatch")
            _route_global_tool_output(state, "Canonical_Event_Builder", source, payload)
            if status not in {"failed", "error"}:
                if resolved_manifest:
                    state.canonical_data.manifest_path = resolved_manifest
                if resolved_events:
                    state.canonical_data.events_path = resolved_events
                if resolved_occurrences:
                    state.canonical_data.occurrences_path = resolved_occurrences
                if event_count_raw is not None:
                    state.canonical_data.event_count = int(event_count_raw)
            state.workflow.status = "running"
            if state.status == "initialized":
                state.status = "running"

        return mutate_state_only(state_file, mutate, expected_revision=expected_revision)

    def _register_sequence_result(
        self,
        *,
        state_file: Path,
        analysis_id: str,
        source: Path,
        artifact_payload: Mapping[str, Any],
        status: str,
        metadata: Mapping[str, Any],
        expected_revision: int | None,
    ) -> AnalysisState:
        if status in {"failed", "error"}:
            payload = _normalized_payload(
                artifact_payload=artifact_payload,
                analysis_id=analysis_id,
                tool_name="Sequence_Builder",
                analysis_unit_id=None,
                iteration=None,
                status=status,
                summary=None,
                error=str(artifact_payload.get("error") or "") or None,
            )

            def mutate_failed(state: AnalysisState) -> None:
                _route_global_tool_output(state, "Sequence_Builder", source, payload)
                state.workflow.status = "running"
                if state.status == "initialized":
                    state.status = "running"

            return mutate_state_only(state_file, mutate_failed, expected_revision=expected_revision)

        outputs = artifact_payload.get("outputs") if isinstance(artifact_payload.get("outputs"), Mapping) else {}
        inputs = artifact_payload.get("inputs") if isinstance(artifact_payload.get("inputs"), Mapping) else {}
        units_path = _path_from(
            metadata.get("analysis_units_path") or outputs.get("analysis_units"),
            "analysis units",
        )
        return register_log_units(
            state_path=state_file,
            log_units_jsonl=units_path,
            replace=bool(metadata.get("replace", False)),
            manifest_path=str(metadata.get("manifest_path") or inputs.get("manifest_path") or "") or None,
            events_path=str(metadata.get("events_path") or inputs.get("events_path") or "") or None,
            occurrences_path=str(metadata.get("occurrences_path") or "") or None,
            event_count=(
                int(metadata["event_count"])
                if metadata.get("event_count") is not None
                else int(artifact_payload["event_count"])
                if artifact_payload.get("event_count") is not None
                else None
            ),
            expected_revision=expected_revision,
            journal_event=False,
        )

    def _register_auxiliary_result(
        self,
        *,
        state_file: Path,
        analysis_id: str,
        source: Path,
        status: str,
        analysis_unit_id: str | None,
        unit_type: str | None,
        iteration: int | None,
        phase: str | None,
        summary: Mapping[str, Any] | None,
        error: str | None,
        metadata: Mapping[str, Any],
        expected_revision: int | None,
    ) -> AnalysisState:
        if unit_type not in {None, "non_log"}:
            raise ValueError("Auxiliary_Detector_Adapter requires unit_type='non_log'")
        if phase not in {None, "phase1", "guided_reanalysis"}:
            raise ValueError("phase must be 'phase1', 'guided_reanalysis' or None")
        if source.suffix.casefold() == ".jsonl":
            rows = _read_jsonl_objects(source, "Auxiliary_Detector_Adapter output")
        else:
            payload = json.loads(source.read_text(encoding="utf-8-sig"))
            if isinstance(payload, dict):
                rows = [payload]
            elif isinstance(payload, list) and all(isinstance(row, dict) for row in payload):
                rows = [dict(row) for row in payload]
            else:
                raise ValueError("Auxiliary_Detector_Adapter output must be an object, list or JSONL")
        if analysis_unit_id:
            rows = [row for row in rows if str(row.get("analysis_unit_id") or "") == analysis_unit_id]
            if not rows:
                raise KeyError(f"Auxiliary output does not contain unit {analysis_unit_id!r}")

        normalized: list[tuple[NonLogSourceRef, dict[str, Any], Path, int]] = []
        seen: set[str] = set()
        chunk_paths = metadata.get("chunk_paths") if isinstance(metadata.get("chunk_paths"), Mapping) else {}
        for index, raw in enumerate(rows, start=1):
            row = dict(raw)
            row_analysis_id = str(row.get("analysis_id") or "").strip()
            if row_analysis_id and row_analysis_id != analysis_id:
                raise ValueError(
                    f"Auxiliary output analysis_id={row_analysis_id!r} does not match {analysis_id!r}."
                )
            unit_id = str(row.get("analysis_unit_id") or "").strip()
            if not unit_id:
                raise ValueError(f"Auxiliary output record {index}: missing analysis_unit_id")
            if unit_id in seen:
                raise ValueError(f"Duplicate auxiliary analysis_unit_id: {unit_id}")
            seen.add(unit_id)
            chunk = row.get("chunk") if isinstance(row.get("chunk"), Mapping) else {}
            source_refs = row.get("source_refs") if isinstance(row.get("source_refs"), Mapping) else {}
            source_file = chunk.get("file_name") or source_refs.get("input_path")
            ref = NonLogSourceRef(
                analysis_unit_id=unit_id,
                block_name=str(row.get("block_name") or "").strip() or None,
                source_file=str(source_file) if source_file else None,
                chunk_index=int(chunk["chunk_index"]) if chunk.get("chunk_index") is not None else None,
                start_row=int(chunk["start_row"]) if chunk.get("start_row") is not None else None,
                end_row_exclusive=(
                    int(chunk["end_row_exclusive"])
                    if chunk.get("end_row_exclusive") is not None
                    else None
                ),
            )
            candidate_path = chunk_paths.get(unit_id) or source.parent / "chunks" / f"{unit_id}.json"
            chunk_path = Path(candidate_path).expanduser().resolve()
            if not chunk_path.is_file():
                chunk_path = source
            effective_iteration = _iteration_number(iteration, row, 0)
            row_payload = _normalized_payload(
                artifact_payload=row,
                analysis_id=analysis_id,
                tool_name="Auxiliary_Detector_Adapter",
                analysis_unit_id=unit_id,
                iteration=effective_iteration,
                status=str(row.get("status") or status).strip().lower(),
                summary=summary,
                error=error,
            )
            normalized.append((ref, row_payload, chunk_path, effective_iteration))

        def mutate(state: AnalysisState) -> None:
            if state.analysis_id != analysis_id:
                raise ValueError("State analysis_id mismatch")
            if bool(metadata.get("replace", False)):
                state.non_logs = {}
            for ref, row_payload, chunk_path, effective_iteration in normalized:
                unit_id = ref.analysis_unit_id
                if unit_id in state.logs:
                    raise ValueError(f"unit id already used by logs: {unit_id}")
                if unit_id not in state.non_logs:
                    state.non_logs[unit_id] = NonLogUnitState(source=ref)
                else:
                    state.non_logs[unit_id].source = ref
                _route_unit_tool_output(
                    state,
                    unit_type="non_log",
                    unit_id=unit_id,
                    iteration=effective_iteration,
                    phase=phase,
                    tool_name="Auxiliary_Detector_Adapter",
                    source=chunk_path,
                    payload=row_payload,
                )
            state.canonical_data.non_logs_units_path = str(source)
            state.canonical_data.non_log_unit_count = len(state.non_logs)
            state.workflow.status = "running"
            if state.status == "initialized":
                state.status = "running"

        return mutate_state_only(state_file, mutate, expected_revision=expected_revision)


def register_tool_result(
    *,
    analysis_id: str,
    tool_name: str,
    output_ref: str | Path,
    status: str,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    analysis_unit_id: str | None = None,
    unit_type: str | None = None,
    iteration: int | None = None,
    phase: str | None = None,
    summary: Mapping[str, Any] | None = None,
    error: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    expected_revision: int | None = None,
) -> AnalysisState:
    return SharedMemoryAdapter(output_root).register_tool_result(
        analysis_id=analysis_id,
        tool_name=tool_name,
        output_ref=output_ref,
        status=status,
        analysis_unit_id=analysis_unit_id,
        unit_type=unit_type,
        iteration=iteration,
        phase=phase,
        summary=summary,
        error=error,
        metadata=metadata,
        expected_revision=expected_revision,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Route normalized tool results into Analysis_State_Shared_Memory v3."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    register = subparsers.add_parser("register-tool-result")
    register.add_argument("--analysis-id", required=True)
    register.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    register.add_argument("--tool-name", required=True)
    register.add_argument("--output-ref", required=True)
    register.add_argument("--status", required=True)
    register.add_argument("--analysis-unit-id")
    register.add_argument("--unit-type", choices=("log", "non_log"))
    register.add_argument("--iteration", type=int)
    register.add_argument("--phase", choices=("phase1", "guided_reanalysis"))
    register.add_argument("--summary-json")
    register.add_argument("--error")
    register.add_argument("--metadata-json")
    register.add_argument("--expected-revision", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "register-tool-result":
        state = register_tool_result(
            analysis_id=args.analysis_id,
            tool_name=args.tool_name,
            output_ref=args.output_ref,
            status=args.status,
            output_root=args.output_root,
            analysis_unit_id=args.analysis_unit_id,
            unit_type=args.unit_type,
            iteration=args.iteration,
            phase=args.phase,
            summary=_json_mapping(args.summary_json, "summary") if args.summary_json else None,
            error=args.error,
            metadata=_json_mapping(args.metadata_json, "metadata") if args.metadata_json else None,
            expected_revision=args.expected_revision,
        )
        print(json.dumps({
            "status": "success",
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "analysis_id": state.analysis_id,
            "revision": state.revision,
            "state_path": str(state_path(args.output_root, args.analysis_id)),
        }, ensure_ascii=False, indent=2))
        return 0
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
