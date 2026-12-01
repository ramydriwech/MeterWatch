from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from meterwatch.memory.analysis_state.store import load_state, state_path
from meterwatch.detection.hybrid_detector.runtime import generate_with_fallback
from meterwatch.knowledge.query_builder.parser import _extract_json_object

from .models import (
    FusionAnomalyCandidate,
    FusionAssessment,
    FusionConfig,
    FusionFinalResult,
    FusionEffectiveInputs,
    FusionEffectiveRAGInputs,
    FusionInputRefs,
    FusionLLMDecision,
    FusionMemoryState,
    FusionRuntime,
    FusionStageInputRef,
    GuidedDLRecommendation,
    GuidedHybridRecommendation,
    GuidedKnowledgeRecommendation,
    Phase2Decision,
)


MAX_COMPACT_RAG_CANDIDATES = 20
RAG_TRUE_POSITIVE_VERDICTS = {"true_positive", "tp", "anomaly", "anomaly_detected"}


class FusionLLMClient(Protocol):
    def generate(self, *, system_prompt: str, user_prompt: str) -> Any: ...


@dataclass
class ConfiguredFusionLLMClient:
    backend: str
    model: str
    host: str
    fallback_models: list[str]
    timeout: float
    num_predict: int
    temperature: float
    validation_call_count: int = field(default=0, init=False)

    def generate(self, *, system_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        self.validation_call_count += 1
        fallback_models = [item for item in self.fallback_models if item != self.model]
        if self.validation_call_count >= 3 and fallback_models:
            models = [*fallback_models, self.model]
        else:
            models = [self.model, *fallback_models]
        raw, model_used, failures = generate_with_fallback(
            backend=self.backend,
            host=self.host,
            models=models,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout=self.timeout,
            num_predict=self.num_predict,
            temperature=self.temperature,
            think=False,
        )
        return raw, {
            "model_used": model_used,
            "backend_failures": failures,
            "model_attempt_order": models,
        }


@dataclass(frozen=True)
class ResolvedFusionInputs:
    refs: FusionInputRefs
    effective_inputs: FusionEffectiveInputs
    payloads: dict[str, dict[str, Any]]
    compact: dict[str, Any]
    allowed_evidence_refs: list[str]


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid Fusion input JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Fusion input must contain a JSON object: {path}")
    return value


def _read_json_or_select_jsonl(
    path: Path,
    *,
    analysis_unit_id: str,
    analysis_iteration: int,
    effective_iteration: int | None = None,
) -> dict[str, Any]:
    if path.suffix.lower() != ".jsonl":
        return _read_json(path)
    candidates: list[dict[str, Any]] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid Fusion input JSONL {path} line {line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Fusion input JSONL {path} line {line_number} must be an object")
        if str(row.get("analysis_unit_id") or "") != analysis_unit_id:
            continue
        try:
            row_iteration = int(row.get("iteration") or 1)
        except (TypeError, ValueError):
            row_iteration = 1
        if effective_iteration is not None and row_iteration == effective_iteration:
            candidates.append(row)
        elif effective_iteration is None and row_iteration <= analysis_iteration:
            candidates.append(row)
    if not candidates:
        raise KeyError(
            f"No result for {analysis_unit_id} at or before iteration "
            f"{analysis_iteration} in {path}"
        )
    return max(candidates, key=lambda row: int(row.get("iteration") or 1))


def _validate_payload_identity(
    payload: Mapping[str, Any],
    *,
    label: str,
    analysis_id: str,
    analysis_unit_id: str,
) -> None:
    payload_analysis = str(payload.get("analysis_id") or "").strip()
    payload_unit = str(payload.get("analysis_unit_id") or "").strip()
    if payload_analysis and payload_analysis != analysis_id:
        raise ValueError(
            f"{label} analysis_id={payload_analysis!r} does not match {analysis_id!r}"
        )
    if payload_unit and payload_unit != analysis_unit_id:
        raise ValueError(
            f"{label} analysis_unit_id={payload_unit!r} does not match {analysis_unit_id!r}"
        )
    status = str(payload.get("status") or "success").lower()
    if status in {"failed", "error", "unavailable"}:
        raise ValueError(
            f"{label} contains a technical failure ({status}); the orchestrator must handle it"
        )


def _latest_stage_refs(unit: Any, analysis_iteration: int) -> dict[str, FusionStageInputRef]:
    refs: dict[str, FusionStageInputRef] = {}
    rows = sorted(
        (row for row in unit.iterations if row.iteration <= analysis_iteration),
        key=lambda row: row.iteration,
        reverse=True,
    )
    for row in rows:
        candidates = {
            "dl": row.dl,
            "query_builder": row.rag.query_builder,
            "knowledge_agent": row.rag.knowledge_agent,
            "detector": row.rag.detector,
            "llm_as_judge": row.rag.llm_as_judge,
        }
        for name, stage in candidates.items():
            value = stage.output_ref
            if (
                name not in refs
                and stage.status == "completed"
                and value
                and Path(value).expanduser().is_file()
            ):
                refs[name] = FusionStageInputRef(
                    iteration=int(row.iteration),
                    output_ref=str(Path(value).expanduser().resolve()),
                )
    return refs


def resolve_fusion_inputs(
    *,
    analysis_id: str,
    analysis_unit_id: str,
    analysis_iteration: int,
    output_root: str | Path,
    config: FusionConfig,
    explicit_refs: Mapping[str, str | Path | None] | None = None,
) -> ResolvedFusionInputs:
    if not analysis_unit_id.startswith("seq_"):
        raise ValueError("Fusion Agent only supports seq_* log units")
    state_file = state_path(output_root, analysis_id)
    state = load_state(state_file)
    if state.analysis_id != analysis_id:
        raise ValueError("Global Shared Memory analysis_id mismatch")
    if analysis_unit_id in state.non_logs:
        raise ValueError("Fusion Agent cannot process non_log/auxiliary units")
    if analysis_unit_id not in state.logs:
        raise KeyError(f"Unknown log unit: {analysis_unit_id}")
    if analysis_iteration < 1 or analysis_iteration > 4:
        raise ValueError("analysis_iteration must be between 1 and 4")

    effective_refs = _latest_stage_refs(state.logs[analysis_unit_id], analysis_iteration)
    for name, value in dict(explicit_refs or {}).items():
        if value is not None and str(value).strip():
            effective_refs[name] = FusionStageInputRef(
                iteration=analysis_iteration,
                output_ref=str(Path(value).expanduser().resolve()),
            )
    required = ("dl", "query_builder", "knowledge_agent", "detector", "llm_as_judge")
    missing = [name for name in required if not effective_refs.get(name)]
    if missing:
        raise ValueError(
            "Fusion inputs are incomplete for "
            f"{analysis_unit_id} iteration {analysis_iteration}: missing {', '.join(missing)}"
        )

    resolved_paths: dict[str, Path] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for name in required:
        path = Path(effective_refs[name].output_ref).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Fusion input {name} not found: {path}")
        payload = _read_json_or_select_jsonl(
            path,
            analysis_unit_id=analysis_unit_id,
            analysis_iteration=analysis_iteration,
            effective_iteration=effective_refs[name].iteration,
        )
        _validate_payload_identity(
            payload,
            label=name,
            analysis_id=analysis_id,
            analysis_unit_id=analysis_unit_id,
        )
        payload_iteration = payload.get("iteration")
        if payload_iteration is not None and int(payload_iteration) != effective_refs[name].iteration:
            raise ValueError(
                f"{name} payload iteration {payload_iteration} does not match "
                f"its effective Shared Memory provenance {effective_refs[name].iteration}"
            )
        resolved_paths[name] = path
        payloads[name] = payload

    input_refs = FusionInputRefs(**{name: str(path) for name, path in resolved_paths.items()})
    effective_inputs = FusionEffectiveInputs(
        dl=effective_refs["dl"],
        rag=FusionEffectiveRAGInputs(
            query_builder=effective_refs["query_builder"],
            knowledge_agent=effective_refs["knowledge_agent"],
            detector=effective_refs["detector"],
            llm_as_judge=effective_refs["llm_as_judge"],
        ),
    )
    compact = compact_fusion_inputs(payloads)
    evidence_refs = collect_allowed_evidence_refs(
        payloads,
        input_refs,
        limit=config.max_evidence_refs,
    )
    return ResolvedFusionInputs(
        refs=input_refs,
        effective_inputs=effective_inputs,
        payloads=payloads,
        compact=compact,
        allowed_evidence_refs=evidence_refs,
    )


def _short(value: Any, limit: int = 500) -> Any:
    if value is None or isinstance(value, (bool, int, float)):
        return value
    text = str(value).strip()
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _confidence(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if 0.0 <= number <= 1.0:
            return number
    return None


def _compact_evidence(items: Any, limit: int = 6) -> list[dict[str, Any]]:
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes, bytearray)):
        return []
    output: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        compact = {
            key: _short(item.get(key), 300)
            for key in ("source", "source_type", "ref_id", "issue_key", "chunk_id", "quote", "content")
            if item.get(key) is not None
        }
        if compact:
            output.append(compact)
        if len(output) >= limit:
            break
    return output


def compact_fusion_inputs(payloads: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    dl = payloads["dl"]
    decision = dl.get("decision") if isinstance(dl.get("decision"), Mapping) else {}
    score = dl.get("score") if isinstance(dl.get("score"), Mapping) else {}
    dl_confidence = _confidence(dl.get("confidence", decision.get("confidence")))
    dl_compact = {
        "verdict": (
            "anomaly" if decision.get("is_anomaly") is True
            else "non_anomaly" if decision.get("is_anomaly") is False
            else "indeterminate"
        ),
        "confidence": dl_confidence,
        "confidence_status": (
            "unavailable" if dl_confidence is None
            else "neutral" if dl_confidence == 0.0
            else "informative"
        ),
        "reconstruction_error": score.get("reconstruction_error"),
        "score_kind": score.get("score_kind"),
        "threshold": decision.get("threshold"),
        "threshold_mode": decision.get("threshold_mode"),
        "threshold_percentile": decision.get("threshold_percentile"),
        "event_indices": list(dl.get("event_indices") or [])[:20],
        "salient_event_indices": list(
            dl.get("salient_event_indices")
            or (dl.get("explainability") or {}).get("focus_event_indices", [])
            if isinstance(dl.get("explainability"), Mapping)
            else dl.get("salient_event_indices") or []
        )[:20],
        "note": "reconstruction_error is not a probability",
    }

    query = payloads["query_builder"]
    facts = query.get("context_facts") if isinstance(query.get("context_facts"), Mapping) else {}
    query_compact = {
        "question": _short(query.get("question"), 1200),
        "goal": _short(query.get("goal"), 1000),
        "event_ids": list(facts.get("event_ids") or [])[:20],
        "event_names": list(facts.get("event_names") or [])[:20],
        "log_types": list(facts.get("log_types") or [])[:8],
        "observations": facts.get("observations") if isinstance(facts.get("observations"), Mapping) else {},
    }

    knowledge = payloads["knowledge_agent"]
    grade = knowledge.get("final_grade") if isinstance(knowledge.get("final_grade"), Mapping) else {}
    knowledge_compact = {
        "sufficient": (
            knowledge.get("evidence_sufficient")
            if isinstance(knowledge.get("evidence_sufficient"), bool)
            else grade.get("sufficient")
        ),
        "score": grade.get("score"),
        "best_score": grade.get("best_score"),
        "result_count": grade.get("result_count"),
        "critical_gaps": [_short(item, 300) for item in list(grade.get("critical_gaps") or [])[:10]],
        "gaps": [_short(item, 300) for item in list(grade.get("gaps") or [])[:10]],
        "missing_required_sources": list(grade.get("missing_required_sources") or [])[:10],
        "next_action": _short(grade.get("next_action"), 300),
        "evidence": _compact_evidence(
            knowledge.get("evidence") or knowledge.get("results") or knowledge.get("final_evidence")
        ),
    }

    detector = payloads["detector"]
    detections: list[dict[str, Any]] = []
    for row in list(detector.get("detections") or [])[:MAX_COMPACT_RAG_CANDIDATES]:
        if not isinstance(row, Mapping):
            continue
        candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else row
        detections.append({
            "candidate_id": candidate.get("candidate_id"),
            "issue_type": _short(candidate.get("issue_type"), 200),
            "title": _short(candidate.get("title"), 300),
            "explanation": _short(candidate.get("explanation"), 700),
            "violated_rule": _short(candidate.get("violated_rule"), 300),
            "candidate_confidence": _confidence(candidate.get("confidence")),
            "event_id": candidate.get("event_id"),
            "span": candidate.get("span") if isinstance(candidate.get("span"), Mapping) else None,
            "evidence": _compact_evidence(candidate.get("evidence")),
        })
    detector_compact = {
        "candidate_count": len(detector.get("detections") or []),
        "summary": detector.get("summary") if isinstance(detector.get("summary"), Mapping) else {},
        "detections": detections,
    }

    judge = payloads["llm_as_judge"]
    judge_rows: list[dict[str, Any]] = []
    for row in list(judge.get("judged_detections") or [])[:MAX_COMPACT_RAG_CANDIDATES]:
        if not isinstance(row, Mapping):
            continue
        judge_rows.append({
            "candidate_id": row.get("candidate.candidate_id") or row.get("candidate_id"),
            "verdict": row.get("verdict"),
            "judge_confidence": _confidence(row.get("judge_confidence")),
            "reason": _short(row.get("reason_of_verdict"), 700),
            "evidence": [_short(item, 300) for item in list(row.get("judge_evidence") or [])[:6]],
        })
    judge_confidence = _confidence(judge.get("confidence"))
    judge_summary = judge.get("summary") if isinstance(judge.get("summary"), Mapping) else {}
    judge_compact = {
        "verdict": judge.get("verdict"),
        "confidence": judge_confidence,
        "confidence_status": (
            "unavailable" if judge_confidence is None
            else "abstained"
            if judge_confidence == 0.0
            and not detector_compact["candidate_count"]
            and bool(judge_summary.get("llm_calls_skipped"))
            else "neutral" if judge_confidence == 0.0
            else "informative"
        ),
        "summary": judge_summary,
        "judged_detections": judge_rows,
    }
    return {
        "dl": dl_compact,
        "rag": {
            "query_builder": query_compact,
            "knowledge_agent": knowledge_compact,
            "detector": detector_compact,
            "llm_as_judge": judge_compact,
        },
    }


def collect_allowed_evidence_refs(
    payloads: Mapping[str, Mapping[str, Any]],
    refs: FusionInputRefs,
    *,
    limit: int,
) -> list[str]:
    output = list(refs.model_dump(mode="json").values())

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text not in output and len(output) < limit:
            output.append(text)

    knowledge = payloads["knowledge_agent"]
    evidence = knowledge.get("evidence") or knowledge.get("results") or knowledge.get("final_evidence")
    if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes, bytearray)):
        for row in evidence:
            if not isinstance(row, Mapping):
                continue
            source = row.get("source") or row.get("source_type") or "knowledge"
            ref_id = row.get("ref_id") or row.get("issue_key") or row.get("chunk_id")
            if ref_id:
                add(f"{source}:{ref_id}")

    for row in list(payloads["detector"].get("detections") or []):
        if not isinstance(row, Mapping):
            continue
        candidate = row.get("candidate") if isinstance(row.get("candidate"), Mapping) else row
        add(candidate.get("candidate_id"))
        for evidence_row in list(candidate.get("evidence") or []):
            if isinstance(evidence_row, Mapping) and evidence_row.get("ref_id"):
                add(f"{evidence_row.get('source') or 'detector'}:{evidence_row['ref_id']}")
    return output[:limit]


def _rag_verdict(judge: Mapping[str, Any]) -> str:
    value = str(judge.get("verdict") or "").strip().lower()
    if value in {"anomaly", "anomaly_detected", "true_positive", "tp"}:
        return "anomaly"
    if value in {"non_anomaly", "no_anomaly", "false_positive", "fp"}:
        return "non_anomaly"
    return "indeterminate"


def _compact_candidate_ref(value: Any) -> str | None:
    text = str(value or "").strip()
    return text or None


def _candidate_evidence_refs(
    candidate: Mapping[str, Any],
    *,
    allowed_evidence_refs: Sequence[str],
) -> list[str]:
    allowed = set(str(item) for item in allowed_evidence_refs)
    refs: list[str] = []

    def add(value: Any) -> None:
        text = str(value or "").strip()
        if text and text in allowed and text not in refs:
            refs.append(text)

    add(candidate.get("candidate_id"))
    evidence = candidate.get("evidence")
    if isinstance(evidence, Sequence) and not isinstance(evidence, (str, bytes, bytearray)):
        for row in evidence:
            if not isinstance(row, Mapping):
                continue
            ref_id = _compact_candidate_ref(row.get("ref_id") or row.get("issue_key") or row.get("chunk_id"))
            if not ref_id:
                continue
            add(f"{row.get('source') or row.get('source_type') or 'detector'}:{ref_id}")
    return refs


def rag_anomaly_candidates_from_compact(
    compact_inputs: Mapping[str, Any],
    *,
    allowed_evidence_refs: Sequence[str],
) -> list[dict[str, Any]]:
    rag = compact_inputs.get("rag") if isinstance(compact_inputs.get("rag"), Mapping) else {}
    detector = rag.get("detector") if isinstance(rag.get("detector"), Mapping) else {}
    judge = rag.get("llm_as_judge") if isinstance(rag.get("llm_as_judge"), Mapping) else {}
    if _rag_verdict(judge) != "anomaly":
        return []

    judged_rows = [
        row for row in list(judge.get("judged_detections") or [])
        if isinstance(row, Mapping)
    ]
    tp_by_id: dict[str, Mapping[str, Any]] = {}
    for row in judged_rows:
        candidate_id = _compact_candidate_ref(row.get("candidate_id"))
        verdict = str(row.get("verdict") or "").strip().lower()
        if candidate_id and verdict in RAG_TRUE_POSITIVE_VERDICTS:
            tp_by_id[candidate_id] = row

    output: list[dict[str, Any]] = []
    for index, row in enumerate(list(detector.get("detections") or []), start=1):
        if not isinstance(row, Mapping):
            continue
        candidate_id = _compact_candidate_ref(row.get("candidate_id"))
        judge_row = tp_by_id.get(candidate_id or "")
        if judged_rows and judge_row is None:
            continue
        title = _compact_candidate_ref(row.get("title"))
        if not title:
            title = _compact_candidate_ref(row.get("issue_type")) or candidate_id or f"RAG candidate {index}"
        payload = {
            "candidate_id": candidate_id,
            "issue_type": _compact_candidate_ref(row.get("issue_type")),
            "title": title,
            "explanation": _short(row.get("explanation"), 700),
            "span": row.get("span") if isinstance(row.get("span"), Mapping) else None,
            "event_id": row.get("event_id"),
            "candidate_confidence": _confidence(row.get("candidate_confidence")),
            "judge_verdict": (
                _compact_candidate_ref(judge_row.get("verdict"))
                if isinstance(judge_row, Mapping)
                else None
            ),
            "judge_confidence": (
                _confidence(judge_row.get("judge_confidence"))
                if isinstance(judge_row, Mapping)
                else None
            ),
            "evidence_refs": _candidate_evidence_refs(
                row,
                allowed_evidence_refs=allowed_evidence_refs,
            ),
        }
        output.append(FusionAnomalyCandidate.model_validate(payload).model_dump(mode="json"))
        if len(output) >= MAX_COMPACT_RAG_CANDIDATES:
            break
    return output


def expected_assessment(compact: Mapping[str, Any]) -> dict[str, Any]:
    dl = compact.get("dl") if isinstance(compact.get("dl"), Mapping) else {}
    rag = compact.get("rag") if isinstance(compact.get("rag"), Mapping) else {}
    judge = rag.get("llm_as_judge") if isinstance(rag.get("llm_as_judge"), Mapping) else {}
    knowledge = rag.get("knowledge_agent") if isinstance(rag.get("knowledge_agent"), Mapping) else {}
    dl_verdict = str(dl.get("verdict") or "indeterminate")
    rag_verdict = _rag_verdict(judge)
    agreement = (
        "agreement" if dl_verdict == rag_verdict and dl_verdict != "indeterminate"
        else "disagreement" if "indeterminate" not in {dl_verdict, rag_verdict}
        else "indeterminate"
    )
    return {
        "dl_verdict": dl_verdict,
        "rag_verdict": rag_verdict,
        "agreement": agreement,
        "knowledge_sufficient": knowledge.get("sufficient") if isinstance(knowledge.get("sufficient"), bool) else None,
        "dl_confidence": _confidence(dl.get("confidence")),
        "rag_confidence": _confidence(judge.get("confidence")),
    }


def fusion_confidence_ceiling(expected: Mapping[str, Any]) -> float | None:
    """Return the deterministic ceiling for LLM-generated Fusion confidence."""
    dl_confidence = expected.get("dl_confidence")
    rag_confidence = expected.get("rag_confidence")
    if not isinstance(dl_confidence, (int, float)) or isinstance(dl_confidence, bool):
        return None
    if not isinstance(rag_confidence, (int, float)) or isinstance(rag_confidence, bool):
        return None
    if expected.get("knowledge_sufficient") is False or expected.get("agreement") == "indeterminate":
        return 0.0
    if expected.get("agreement") == "agreement":
        return float(min(dl_confidence, rag_confidence))
    if expected.get("agreement") == "disagreement":
        return float(abs(dl_confidence - rag_confidence))
    return 0.0


def single_source_final_candidate(
    expected: Mapping[str, Any],
    config: FusionConfig,
) -> tuple[str, str, float] | None:
    """Select one reliable branch only when the other explicitly returns zero confidence."""
    dl_confidence = expected.get("dl_confidence")
    rag_confidence = expected.get("rag_confidence")
    dl_verdict = expected.get("dl_verdict")
    rag_verdict = expected.get("rag_verdict")
    if (
        dl_confidence == 0.0
        and isinstance(rag_confidence, (int, float))
        and rag_confidence >= config.minimum_final_confidence
        and rag_verdict in {"anomaly", "non_anomaly"}
        and expected.get("knowledge_sufficient") is True
    ):
        return "rag", str(rag_verdict), float(rag_confidence)
    if (
        rag_confidence == 0.0
        and isinstance(dl_confidence, (int, float))
        and dl_confidence >= config.minimum_final_confidence
        and dl_verdict in {"anomaly", "non_anomaly"}
    ):
        return "dl", str(dl_verdict), float(dl_confidence)
    return None


def _history_for_prompt(memory: FusionMemoryState, limit: int) -> list[dict[str, Any]]:
    rows = memory.phase2.iterations[-limit:]
    return [
        {
            "phase2_iteration": row.phase2_iteration,
            "analysis_iteration": row.analysis_iteration,
            "trigger_reasons": row.trigger_reasons,
            "required_action": row.required_action,
            "reason_summary": row.reason_summary,
            "output_ref": row.output_ref,
        }
        for row in rows
    ]


def build_user_prompt(
    *,
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
    memory: FusionMemoryState,
    phase2_iteration: int,
    config: FusionConfig,
    validation_feedback: str | None = None,
) -> str:
    immutable_assessment = expected_assessment(compact_inputs)
    confidence_ceiling = fusion_confidence_ceiling(immutable_assessment)
    payload = {
        "task": "Arbitrate DL and RAG for this one log sequence.",
        "sequence_anomaly_policy": {
            "dl_scope": (
                "The DL branch is sequence-level: a DL anomaly verdict means the sequence "
                "contains one or more anomalous signals, but DL does not enumerate them."
            ),
            "rag_scope": (
                "The RAG detector enumerates candidate anomalies. When RAG verdict is anomaly "
                "and DL verdict is anomaly for the same sequence, a final anomaly result must "
                "cite the RAG anomaly candidates in final_result.anomaly_candidates."
            ),
        },
        "phase2_iteration": phase2_iteration,
        "phase2_budget": {
            "max_iterations": config.max_phase2_iterations,
            "remaining_actions": max(0, config.max_phase2_iterations - phase2_iteration),
            "must_finalize_now": phase2_iteration >= config.max_phase2_iterations,
        },
        "configurable_thresholds": {
            "minimum_final_confidence": config.minimum_final_confidence,
            "low_branch_confidence_threshold": config.low_branch_confidence_threshold,
        },
        "fusion_confidence_policy": {
            "confidence_ceiling": confidence_ceiling,
            "agreement_rule": "min(dl_confidence, rag_confidence)",
            "disagreement_rule": "abs(dl_confidence - rag_confidence)",
            "instruction": "Choose fusion_confidence at or below the ceiling; use a lower value when evidence quality warrants it.",
            "post_phase2_single_source_rule": (
                "After the Phase 2 budget is exhausted, if exactly one branch has confidence 0.0 "
                "and the other branch confidence meets minimum_final_confidence, use the reliable "
                "branch verdict/confidence and identify it with final_result_source."
            ),
        },
        "inputs": compact_inputs,
        "previous_fusion_decisions": _history_for_prompt(
            memory, config.max_history_entries_in_prompt
        ),
        "allowed_evidence_refs": list(allowed_evidence_refs),
        "immutable_assessment_fields": {
            **immutable_assessment,
            "instruction": (
                "These six values are supplied by the runtime and will be materialized "
                "deterministically. Do not reinterpret them; choose only fusion_confidence "
                "and respect fusion_confidence_policy."
            ),
        },
        "response_contract": {
            "assessment": {
                "dl_verdict": "anomaly | non_anomaly | indeterminate",
                "rag_verdict": "anomaly | non_anomaly | indeterminate",
                "agreement": "agreement | disagreement | indeterminate",
                "knowledge_sufficient": "boolean or null",
                "dl_confidence": "0..1 or null; never derive it from reconstruction_error",
                "rag_confidence": "0..1 or null",
                "fusion_confidence": "0..1",
            },
            "phase2": {
                "required": "boolean",
                "trigger_reasons": "array from the closed list",
                "required_action": "one allowed action or null",
                "recommendation": "exact action-specific object below or null",
            },
            "final_result": (
                "{label, confidence, final_result_source: dl|rag|fusion_agent, "
                "reason_summary, evidence_refs, anomaly_candidates} or null"
            ),
            "anomaly_candidates": {
                "candidate_id": "candidate id from inputs.rag.detector.detections, or null",
                "issue_type": "short issue type or null",
                "title": "candidate title",
                "explanation": "short candidate explanation or null",
                "span": "candidate span object or null",
                "event_id": "candidate event id or null",
                "candidate_confidence": "candidate-level detector confidence or null",
                "judge_verdict": "candidate judge verdict or null",
                "judge_confidence": "candidate judge confidence or null",
                "evidence_refs": "zero or more refs from allowed_evidence_refs",
            },
            "reason_summary": "short explanation without chain-of-thought",
            "evidence_refs": "non-empty subset of allowed_evidence_refs",
        },
        "recommendation_contract_by_action": {
            "guided_knowledge_retrieval": {
                "goal": "non-empty string",
                "question": "non-empty string",
                "knowledge_gaps": ["at least one gap"],
                "focus_evidence": ["zero or more allowed evidence refs"],
                "reason": "non-empty string",
            },
            "guided_hybrid_detection": {
                "conflict": "non-empty string",
                "facts_to_reconsider": ["at least one fact"],
                "evidence_refs": ["zero or more allowed evidence refs"],
                "detector_guidance": "non-empty string",
                "reason": "non-empty string",
            },
            "guided_dl_reanalysis": {
                "reason": "non-empty string",
                "focus_event_indices": [
                    "zero or more integer indices; when empty, the adapter anchors context to the source-window boundary"
                ],
                "need_context_before": "boolean",
                "need_context_after": "boolean",
                "context_before_events": "0 unless need_context_before is true; otherwise 1..100",
                "context_after_events": "0 unless need_context_after is true; otherwise 1..100",
                "context_reason": "non-empty string",
            },
        },
        "strict_shape_rules": [
            "Return all five top-level keys: assessment, phase2, final_result, reason_summary, evidence_refs.",
            "Do not add an action field inside phase2; the field name is required_action.",
            "If phase2.required is true, final_result must be null.",
            "If phase2.required is false, required_action and recommendation must be null and final_result must be an object.",
            "If Phase 2 budget remains and uncertainty prevents anomaly/non_anomaly, request one targeted Phase 2 action; do not return needs_review.",
            "Do not add fields that are absent from this contract.",
        ],
        "response_example": _build_response_example(
            compact_inputs=compact_inputs,
            allowed_evidence_refs=allowed_evidence_refs,
            phase2_iteration=phase2_iteration,
            config=config,
            memory=memory,
        ).model_dump(mode="json"),
        "response_example_instruction": (
            "Return exactly one JSON object with the same field placement and null/array "
            "conventions as response_example. The example shows structure only: every value "
            f"equal to \"{_EXAMPLE_PLACEHOLDER}\" is a placeholder you must replace with your "
            "own wording. Choose required_action yourself from the definitions in the system "
            "prompt and the evidence in dl, rag and knowledge_agent; the action shown in the "
            "example is not necessarily the right one for this unit. Do not wrap the answer in "
            "Markdown and do not add fields."
        ),
    }
    if validation_feedback:
        payload["validation_feedback"] = validation_feedback
        payload["instruction"] = "Correct the previous invalid response and return only valid JSON."
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _normalize_client_result(value: Any) -> tuple[str, dict[str, Any]]:
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], Mapping):
        return str(value[0]), dict(value[1])
    return str(value), {}


def _validate_semantics(
    decision: FusionLLMDecision,
    *,
    expected: Mapping[str, Any],
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
    phase2_iteration: int,
    config: FusionConfig,
) -> None:
    for key in (
        "dl_verdict",
        "rag_verdict",
        "agreement",
        "knowledge_sufficient",
        "dl_confidence",
        "rag_confidence",
    ):
        if getattr(decision.assessment, key) != expected.get(key):
            raise ValueError(
                f"assessment.{key} must reflect the supplied inputs: expected {expected.get(key)!r}"
            )
    if phase2_iteration >= config.max_phase2_iterations and decision.phase2.required:
        raise ValueError("Phase 2 budget is exhausted; Fusion must return a final result")
    confidence_ceiling = fusion_confidence_ceiling(expected)
    source_candidate = (
        single_source_final_candidate(expected, config)
        if phase2_iteration >= config.max_phase2_iterations
        else None
    )
    final_source = decision.final_result.final_result_source if decision.final_result else None
    if source_candidate is not None and final_source in {"dl", "rag"}:
        confidence_ceiling = source_candidate[2]
    if (
        confidence_ceiling is not None
        and decision.assessment.fusion_confidence > confidence_ceiling + 1e-9
    ):
        raise ValueError(
            "assessment.fusion_confidence exceeds the deterministic confidence ceiling: "
            f"maximum {confidence_ceiling}"
        )
    if decision.final_result is not None:
        if abs(decision.final_result.confidence - decision.assessment.fusion_confidence) > 1e-9:
            raise ValueError(
                "final_result.confidence must equal assessment.fusion_confidence"
            )
        if (
            decision.final_result.label == "needs_review"
            and phase2_iteration < config.max_phase2_iterations
        ):
            raise ValueError(
                "needs_review is only allowed after the Phase 2 budget is exhausted; "
                "request one targeted Phase 2 action instead"
            )
        if decision.final_result.label == "needs_review":
            if decision.final_result.final_result_source != "fusion_agent":
                raise ValueError("needs_review must use final_result_source='fusion_agent'")
            if source_candidate is not None:
                raise ValueError(
                    "needs_review is not allowed when one reliable branch remains after Phase 2"
                )
        elif decision.final_result.final_result_source in {"dl", "rag"}:
            if phase2_iteration < config.max_phase2_iterations:
                raise ValueError("A single-source final result is allowed only after Phase 2 is exhausted")
            if source_candidate is None:
                raise ValueError("No reliable single-source final result is available")
            source, label, confidence = source_candidate
            if decision.final_result.final_result_source != source:
                raise ValueError(f"final_result_source must be {source!r}")
            if decision.final_result.label != label:
                raise ValueError("Single-source final label must match the reliable branch")
            if abs(decision.final_result.confidence - confidence) > 1e-9:
                raise ValueError("Single-source final confidence must equal the reliable branch confidence")
        if (
            decision.final_result.label in {"anomaly", "non_anomaly"}
            and decision.final_result.confidence < config.minimum_final_confidence
        ):
            raise ValueError(
                "Final anomaly/non_anomaly confidence is below the configured minimum"
            )
        if (
            decision.final_result.label in {"anomaly", "non_anomaly"}
            and expected.get("knowledge_sufficient") is False
            and decision.final_result.final_result_source != "dl"
        ):
            raise ValueError("Insufficient knowledge cannot support a final anomaly/non_anomaly")
        if (
            decision.final_result.label in {"anomaly", "non_anomaly"}
            and expected.get("agreement") == "disagreement"
            and isinstance(expected.get("dl_confidence"), (int, float))
            and isinstance(expected.get("rag_confidence"), (int, float))
        ):
            stronger_verdict = (
                expected.get("dl_verdict")
                if expected["dl_confidence"] > expected["rag_confidence"]
                else expected.get("rag_verdict")
                if expected["rag_confidence"] > expected["dl_confidence"]
                else None
            )
            if stronger_verdict is not None and decision.final_result.label != stronger_verdict:
                raise ValueError(
                    "A direct disagreement decision must match the higher-confidence branch"
                )
        expected_candidates = rag_anomaly_candidates_from_compact(
            compact_inputs,
            allowed_evidence_refs=allowed_evidence_refs,
        )
        observed_candidates = [
            row.model_dump(mode="json")
            for row in decision.final_result.anomaly_candidates
        ]
        if (
            decision.final_result.label == "anomaly"
            and expected.get("dl_verdict") == "anomaly"
            and expected.get("rag_verdict") == "anomaly"
            and expected_candidates
            and observed_candidates != expected_candidates
        ):
            raise ValueError(
                "final_result.anomaly_candidates must cite the validated RAG anomaly candidates"
            )
    allowed = set(allowed_evidence_refs)
    claimed = [*decision.evidence_refs]
    if decision.final_result:
        claimed.extend(decision.final_result.evidence_refs)
        for candidate in decision.final_result.anomaly_candidates:
            claimed.extend(candidate.evidence_refs)
    recommendation = decision.phase2.recommendation or {}
    for key in ("focus_evidence", "evidence_refs"):
        values = recommendation.get(key)
        if isinstance(values, list):
            claimed.extend(str(value) for value in values)
    unknown = sorted({value for value in claimed if value not in allowed})
    if unknown:
        raise ValueError(f"Fusion response contains unknown evidence refs: {unknown}")


def _materialize_immutable_assessment(
    payload: Mapping[str, Any],
    *,
    expected: Mapping[str, Any],
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
) -> dict[str, Any]:
    """Inject runtime-owned assessment facts without changing the LLM decision fields."""
    materialized = dict(payload)
    assessment_value = materialized.get("assessment")
    if not isinstance(assessment_value, Mapping):
        return materialized
    assessment = dict(assessment_value)
    for key in (
        "dl_verdict",
        "rag_verdict",
        "agreement",
        "knowledge_sufficient",
        "dl_confidence",
        "rag_confidence",
    ):
        assessment[key] = expected.get(key)
    materialized["assessment"] = assessment
    final_value = materialized.get("final_result")
    if isinstance(final_value, Mapping):
        final_result = dict(final_value)
        if final_result.get("label") == "anomaly":
            final_result["anomaly_candidates"] = rag_anomaly_candidates_from_compact(
                compact_inputs,
                allowed_evidence_refs=allowed_evidence_refs,
            )
        else:
            final_result["anomaly_candidates"] = []
        materialized["final_result"] = final_result
    return materialized


_GUIDED_CONTEXT_LADDER = (5, 15, 40)

# guided_dl_reanalysis widens its window on every retry, so repeating it can still
# bring something back. The other two actions carry identical guidance each time:
# replaying one burns a Phase 2 round without a single new input reaching Fusion.
_MAX_ACTION_ATTEMPTS = {
    "guided_knowledge_retrieval": 1,
    "guided_hybrid_detection": 1,
    "guided_dl_reanalysis": len(_GUIDED_CONTEXT_LADDER),
}


def _action_is_exhausted(memory: "FusionMemoryState | None", action: str) -> bool:
    """Return True when replaying this action cannot change Fusion's inputs."""
    if memory is None:
        return False
    already = sum(
        1
        for row in memory.phase2.iterations
        if str(getattr(row, "required_action", "") or "") == action
    )
    return already >= _MAX_ACTION_ATTEMPTS.get(action, 1)


def _guided_context_events(phase2_iteration: int) -> int:
    """Return the temporal window to request for a guided DL retry.

    The contract caps context_before/after_events at 100.
    """
    index = max(0, int(phase2_iteration))
    if index >= len(_GUIDED_CONTEXT_LADDER):
        return _GUIDED_CONTEXT_LADDER[-1]
    return _GUIDED_CONTEXT_LADDER[index]


def _safe_fallback(
    *,
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
    phase2_iteration: int,
    config: FusionConfig,
    memory: "FusionMemoryState | None" = None,
) -> FusionLLMDecision:
    expected = expected_assessment(compact_inputs)
    assessment = FusionAssessment(**expected, fusion_confidence=0.0)
    reference = str(allowed_evidence_refs[0])
    rag = compact_inputs.get("rag") if isinstance(compact_inputs.get("rag"), Mapping) else {}
    knowledge = rag.get("knowledge_agent") if isinstance(rag.get("knowledge_agent"), Mapping) else {}
    query = rag.get("query_builder") if isinstance(rag.get("query_builder"), Mapping) else {}
    if (
        knowledge.get("sufficient") is False
        and phase2_iteration < config.max_phase2_iterations
        and not _action_is_exhausted(memory, "guided_knowledge_retrieval")
    ):
        gaps = [str(item) for item in list(knowledge.get("critical_gaps") or knowledge.get("gaps") or []) if str(item).strip()]
        if not gaps:
            gaps = ["Knowledge Agent marked the available evidence as insufficient."]
        recommendation = GuidedKnowledgeRecommendation(
            goal=str(query.get("goal") or "Resolve the documented knowledge gap for this sequence."),
            question=str(query.get("question") or "Which documented evidence resolves the identified gap?"),
            knowledge_gaps=gaps[:12],
            focus_evidence=[reference],
            reason="The validated inputs explicitly mark knowledge as insufficient.",
        )
        return FusionLLMDecision(
            assessment=assessment,
            phase2=Phase2Decision(
                required=True,
                trigger_reasons=["insufficient_knowledge"],
                required_action="guided_knowledge_retrieval",
                recommendation=recommendation.model_dump(mode="json"),
            ),
            final_result=None,
            reason_summary="Safe fallback requested targeted retrieval because knowledge is explicitly insufficient.",
            evidence_refs=[reference],
        )
    if phase2_iteration < config.max_phase2_iterations:
        dl = compact_inputs.get("dl") if isinstance(compact_inputs.get("dl"), Mapping) else {}
        dl_confidence = expected.get("dl_confidence")
        dl_uncertain = expected.get("dl_verdict") == "indeterminate" or (
            isinstance(dl_confidence, (int, float))
            and dl_confidence < config.low_branch_confidence_threshold
        )
        if dl_uncertain and not _action_is_exhausted(memory, "guided_dl_reanalysis"):
            focus_indices: list[int] = []
            for value in list(dl.get("salient_event_indices") or dl.get("event_indices") or [])[:20]:
                try:
                    focus_indices.append(int(value))
                except (TypeError, ValueError):
                    continue
            # Widen the window on every round. A constant request replays the same
            # guidance, the DL returns the same score, and the Phase 2 budget is
            # spent without a single new input reaching Fusion.
            context_events = _guided_context_events(phase2_iteration)
            recommendation = GuidedDLRecommendation(
                reason="The validated inputs leave the DL branch indeterminate or below its confidence threshold.",
                focus_event_indices=focus_indices,
                need_context_before=True,
                need_context_after=True,
                context_before_events=context_events,
                context_after_events=context_events,
                context_reason=(
                    f"Retry {phase2_iteration + 1} widens the temporal window to "
                    f"{context_events} events on each side to resolve the remaining DL uncertainty."
                ),
            )
            return FusionLLMDecision(
                assessment=assessment,
                phase2=Phase2Decision(
                    required=True,
                    trigger_reasons=["dl_uncertainty"],
                    required_action="guided_dl_reanalysis",
                    recommendation=recommendation.model_dump(mode="json"),
                ),
                final_result=None,
                reason_summary="Safe fallback requested targeted DL reanalysis before using needs_review.",
                evidence_refs=[reference],
            )

    if phase2_iteration < config.max_phase2_iterations and not _action_is_exhausted(
        memory, "guided_hybrid_detection"
    ):
        disagreement = expected.get("agreement") == "disagreement"
        recommendation = GuidedHybridRecommendation(
            conflict=(
                f"DL verdict {expected.get('dl_verdict')} conflicts with RAG verdict "
                f"{expected.get('rag_verdict')}."
                if disagreement
                else "A grounded final decision could not be validated from the current DL and RAG evidence."
            ),
            facts_to_reconsider=[
                "Re-evaluate the detector conclusion against the cited DL and RAG evidence."
            ],
            evidence_refs=[reference],
            detector_guidance=(
                "Reassess the existing candidate evidence without assuming an anomaly or non-anomaly verdict."
            ),
            reason="A targeted hybrid reassessment may resolve the uncertainty before manual review.",
        )
        return FusionLLMDecision(
            assessment=assessment,
            phase2=Phase2Decision(
                required=True,
                trigger_reasons=[
                    "critical_dl_rag_disagreement" if disagreement else "low_fusion_confidence"
                ],
                required_action="guided_hybrid_detection",
                recommendation=recommendation.model_dump(mode="json"),
            ),
            final_result=None,
            reason_summary="Safe fallback requested targeted hybrid detection before using needs_review.",
            evidence_refs=[reference],
        )
    candidate = single_source_final_candidate(expected, config)
    if candidate is not None:
        source, label, confidence = candidate
        assessment = FusionAssessment(**expected, fusion_confidence=confidence)
        reason = (
            f"The {source.upper()} branch remained reliable after Phase 2 while the other "
            "branch remained neutral, so the reliable branch result was adopted."
        )
        final = FusionFinalResult(
            label=label,
            confidence=confidence,
            final_result_source=source,
            reason_summary=reason,
            evidence_refs=[reference],
            anomaly_candidates=(
                rag_anomaly_candidates_from_compact(
                    compact_inputs,
                    allowed_evidence_refs=allowed_evidence_refs,
                )
                if label == "anomaly"
                else []
            ),
        )
    else:
        final = FusionFinalResult(
            label="needs_review",
            confidence=0.0,
            final_result_source="fusion_agent",
            reason_summary="No reliable branch remained after the retry or Phase 2 budget.",
            evidence_refs=[reference],
            anomaly_candidates=[],
        )
    return FusionLLMDecision(
        assessment=assessment,
        phase2=Phase2Decision(
            required=False,
            trigger_reasons=[],
            required_action=None,
            recommendation=None,
        ),
        final_result=final,
        reason_summary=final.reason_summary,
        evidence_refs=[reference],
    )


_EXAMPLE_PLACEHOLDER = "<PLACEHOLDER - derive this from the inputs, do not copy>"


def _validation_feedback(exc: BaseException, attempt: int) -> str:
    """Describe a rejected answer field by field.

    A bare exception repr tells the model that something is wrong but not what to
    change, so it tends to resend the same shape until the budget runs out.
    """
    header = f"Attempt {attempt} was rejected."
    if isinstance(exc, ValidationError):
        lines = []
        for error in exc.errors()[:6]:
            location = ".".join(str(part) for part in error.get("loc", ())) or "<root>"
            received = error.get("input")
            received_text = json.dumps(received, ensure_ascii=False, default=str)
            if len(received_text) > 120:
                received_text = received_text[:117] + "..."
            lines.append(
                f"- field '{location}': {error.get('msg')}. You sent {received_text}."
            )
        return (
            f"{header} Fix exactly these fields and resend the whole JSON object:\n"
            + "\n".join(lines)
        )
    if isinstance(exc, json.JSONDecodeError):
        return (
            f"{header} The answer was not parsable JSON ({exc}). Return one JSON object "
            "only, with no Markdown fence and no text around it."
        )
    return f"{header} {type(exc).__name__}: {exc}. Correct that specific point and resend."


def _scrub_example_decision(decision: FusionLLMDecision) -> FusionLLMDecision:
    """Blank every decision-bearing string of a Phase 2 example.

    The structure, the field placement and the null conventions are what the
    example must teach. The wording is not: reusing it verbatim is how
    reason_summary ends up identical on every unit.
    """
    payload = decision.model_dump(mode="json")
    payload["reason_summary"] = _EXAMPLE_PLACEHOLDER
    phase2 = payload.get("phase2")
    if isinstance(phase2, dict):
        # trigger_reasons stays: it is a controlled vocabulary, not wording, and
        # Phase2Decision validates it against required_action.
        recommendation = phase2.get("recommendation")
        if isinstance(recommendation, dict):
            for key, value in list(recommendation.items()):
                # Evidence references are checked against the allow-list, so a
                # placeholder there would fail validation for a reason unrelated
                # to the wording this scrub is about.
                if "evidence" in key or "refs" in key:
                    continue
                if isinstance(value, str):
                    recommendation[key] = _EXAMPLE_PLACEHOLDER
                elif isinstance(value, list) and all(isinstance(x, str) for x in value):
                    recommendation[key] = [_EXAMPLE_PLACEHOLDER] if value else []
    return FusionLLMDecision.model_validate(payload)


def _build_response_example(
    *,
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
    phase2_iteration: int,
    config: FusionConfig,
    memory: "FusionMemoryState | None" = None,
) -> FusionLLMDecision:
    """Build one concrete, phase-aware JSON example for the current prompt."""
    expected = expected_assessment(compact_inputs)
    confidence_ceiling = fusion_confidence_ceiling(expected)
    can_finalize = (
        expected.get("agreement") == "agreement"
        and expected.get("knowledge_sufficient") is True
        and expected.get("dl_verdict") in {"anomaly", "non_anomaly"}
        and isinstance(confidence_ceiling, (int, float))
        and confidence_ceiling >= config.minimum_final_confidence
    )
    if not can_finalize:
        # Shape only. Handing over the ready-made decision here makes the model
        # transcribe it instead of choosing, so every decision-bearing string is
        # replaced by a placeholder. _safe_fallback still catches an unusable
        # answer after max_llm_attempts, which bounds the downside.
        return _scrub_example_decision(
            _safe_fallback(
                compact_inputs=compact_inputs,
                allowed_evidence_refs=allowed_evidence_refs,
                phase2_iteration=phase2_iteration,
                config=config,
                memory=memory,
            )
        )

    confidence = float(confidence_ceiling)
    label = str(expected["dl_verdict"])
    reference = str(allowed_evidence_refs[0])
    reason = "The supplied DL and RAG results agree with sufficient confidence and knowledge."
    return FusionLLMDecision(
        assessment=FusionAssessment(**expected, fusion_confidence=confidence),
        phase2=Phase2Decision(
            required=False,
            trigger_reasons=[],
            required_action=None,
            recommendation=None,
        ),
        final_result=FusionFinalResult(
            label=label,
            confidence=confidence,
            final_result_source="fusion_agent",
            reason_summary=reason,
            evidence_refs=[reference],
            anomaly_candidates=(
                rag_anomaly_candidates_from_compact(
                    compact_inputs,
                    allowed_evidence_refs=allowed_evidence_refs,
                )
                if label == "anomaly"
                else []
            ),
        ),
        reason_summary=reason,
        evidence_refs=[reference],
    )


def decide_with_llm(
    *,
    system_prompt: str,
    client: FusionLLMClient,
    backend: str,
    model: str,
    compact_inputs: Mapping[str, Any],
    allowed_evidence_refs: Sequence[str],
    memory: FusionMemoryState,
    phase2_iteration: int,
    config: FusionConfig,
) -> tuple[FusionLLMDecision, FusionRuntime, list[dict[str, Any]]]:
    expected = expected_assessment(compact_inputs)
    errors: list[dict[str, Any]] = []
    feedback: str | None = None
    model_used: str | None = None
    backend_failures: list[dict[str, str]] = []
    total_latency = 0.0
    for attempt in range(1, config.max_llm_attempts + 1):
        user_prompt = build_user_prompt(
            compact_inputs=compact_inputs,
            allowed_evidence_refs=allowed_evidence_refs,
            memory=memory,
            phase2_iteration=phase2_iteration,
            config=config,
            validation_feedback=feedback,
        )
        started = time.perf_counter()
        latency_recorded = False
        raw: str | None = None
        metadata: dict[str, Any] = {}
        try:
            raw_value = client.generate(system_prompt=system_prompt, user_prompt=user_prompt)
            raw, metadata = _normalize_client_result(raw_value)
            total_latency += time.perf_counter() - started
            latency_recorded = True
            model_used = str(metadata.get("model_used") or model)
            failures = metadata.get("backend_failures")
            if isinstance(failures, list):
                backend_failures.extend(
                    dict(item) for item in failures if isinstance(item, Mapping)
                )
            payload = _materialize_immutable_assessment(
                json.loads(_extract_json_object(raw)),
                expected=expected,
                compact_inputs=compact_inputs,
                allowed_evidence_refs=allowed_evidence_refs,
            )
            decision = FusionLLMDecision.model_validate(payload)
            _validate_semantics(
                decision,
                expected=expected,
                compact_inputs=compact_inputs,
                allowed_evidence_refs=allowed_evidence_refs,
                phase2_iteration=phase2_iteration,
                config=config,
            )
            runtime = FusionRuntime(
                backend=backend,
                model_requested=model,
                model_used=model_used,
                latency_seconds=round(total_latency, 4),
                retry_count=attempt - 1,
                attempt_count=attempt,
                fallback_used=False,
                backend_failures=backend_failures,
            )
            return decision, runtime, errors
        except Exception as exc:
            if not latency_recorded:
                total_latency += max(0.0, time.perf_counter() - started)
            error_type = "schema_validation" if isinstance(exc, (ValidationError, ValueError, json.JSONDecodeError)) else "llm_call"
            feedback = _validation_feedback(exc, attempt)
            errors.append({
                "attempt": attempt,
                "error_type": error_type,
                "message": feedback,
                "model_used": metadata.get("model_used"),
                "model_attempt_order": metadata.get("model_attempt_order"),
                "raw_response": raw,
            })

    fallback = _safe_fallback(
        compact_inputs=compact_inputs,
        allowed_evidence_refs=allowed_evidence_refs,
        phase2_iteration=phase2_iteration,
        config=config,
        memory=memory,
    )
    runtime = FusionRuntime(
        backend=backend,
        model_requested=model,
        model_used=model_used,
        latency_seconds=round(total_latency, 4),
        retry_count=max(0, config.max_llm_attempts - 1),
        attempt_count=config.max_llm_attempts,
        fallback_used=True,
        backend_failures=backend_failures,
    )
    return fallback, runtime, errors
