from __future__ import annotations

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from meterwatch.memory.analysis_state.models import (
    ArtifactRecord,
    ErrorRecord,
    EventRecord,
    ToolRunRecord,
    utc_now,
)
from meterwatch.memory.analysis_state.store import (
    JOURNAL_FILENAMES,
    _append_jsonl_unlocked,
    _atomic_write,
    safe_analysis_id,
    state_lock,
)

from .models import (
    FusionAgentOutput,
    FusionInputRefs,
    FusionMemoryIteration,
    FusionMemoryState,
)


TOOL_NAME = "Fusion_Agent"


def _stable_id(*parts: Any, prefix: str, length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    return f"{prefix}_{hashlib.sha256(text.encode('utf-8')).hexdigest()[:length]}"


class FusionLocalStore:
    """Per-sequence Fusion state and journals, isolated from global Shared Memory."""

    def __init__(
        self,
        *,
        fusion_memory_root: str | Path,
        analysis_id: str,
        analysis_unit_id: str,
    ) -> None:
        self.analysis_id = safe_analysis_id(analysis_id)
        self.analysis_unit_id = safe_analysis_id(analysis_unit_id)
        if not self.analysis_unit_id.startswith("seq_"):
            raise ValueError("Fusion Agent only supports log units whose id starts with 'seq_'")
        self.root = Path(fusion_memory_root).expanduser().resolve()
        self.directory = (self.root / self.analysis_id / self.analysis_unit_id).resolve()
        if self.root not in self.directory.parents:
            raise ValueError("Resolved Fusion memory path escapes fusion_memory_root")
        self.state_file = self.directory / "analysis_state_seq.json"
        self.journals = {
            key: self.directory / filename for key, filename in JOURNAL_FILENAMES.items()
        }

    @contextmanager
    def run_guard(self) -> Iterator[None]:
        self.directory.mkdir(parents=True, exist_ok=True)
        with state_lock(self.directory / ".fusion_run", timeout_seconds=10.0):
            yield

    def _ensure_unlocked(self) -> FusionMemoryState:
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.journals.values():
            path.touch(exist_ok=True)
        if not self.state_file.is_file():
            state = FusionMemoryState(
                analysis_id=self.analysis_id,
                analysis_unit_id=self.analysis_unit_id,
            )
            _atomic_write(self.state_file, state.model_dump(mode="json"))
            return state
        return self._load_unlocked()

    def _load_unlocked(self) -> FusionMemoryState:
        return FusionMemoryState.model_validate_json(
            self.state_file.read_text(encoding="utf-8-sig")
        )

    def load(self) -> FusionMemoryState:
        with state_lock(self.state_file):
            return self._ensure_unlocked()

    def _append_unlocked(self, journal: str, records: Sequence[Mapping[str, Any]]) -> None:
        _append_jsonl_unlocked(self.journals[journal], records)

    def prepare_call(
        self,
        *,
        analysis_iteration: int,
        backend: str,
        model: str,
    ) -> tuple[FusionMemoryState, int, str, str]:
        with state_lock(self.state_file):
            state = self._ensure_unlocked()
            if state.final_result is not None or state.status == "completed":
                raise RuntimeError("Fusion decision is already final for this analysis unit")
            phase2_iteration = (
                0 if state.phase2.current_iteration is None
                else state.phase2.current_iteration + 1
            )
            if phase2_iteration > state.phase2.max_iterations:
                raise ValueError(
                    f"Phase 2 iteration {phase2_iteration} exceeds the maximum "
                    f"{state.phase2.max_iterations}"
                )
            expected_analysis_iteration = phase2_iteration + 1
            if analysis_iteration != expected_analysis_iteration:
                raise ValueError(
                    f"analysis_iteration must be {expected_analysis_iteration} for "
                    f"phase2_iteration {phase2_iteration}; got {analysis_iteration}"
                )
            started_at = utc_now()
            run_id = _stable_id(
                self.analysis_id,
                self.analysis_unit_id,
                analysis_iteration,
                phase2_iteration,
                started_at,
                prefix="fusion_run",
            )
            state.status = "running"
            state.updated_at = started_at
            _atomic_write(self.state_file, state.model_dump(mode="json"))
            run = ToolRunRecord(
                record_type="started",
                run_id=run_id,
                tool_name=TOOL_NAME,
                status="running",
                created_at=started_at,
                started_at=started_at,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=analysis_iteration,
                inputs={
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": self.analysis_unit_id,
                    "analysis_iteration": analysis_iteration,
                    "phase2_iteration": phase2_iteration,
                    "backend": backend,
                    "model": model,
                },
            )
            event = EventRecord(
                event_id=_stable_id(run_id, "started", prefix="fusion_event"),
                event_type="fusion_run_started",
                source=TOOL_NAME,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=analysis_iteration,
                payload={"run_id": run_id, "phase2_iteration": phase2_iteration},
            )
            self._append_unlocked("tool_runs", [run.model_dump(mode="json")])
            self._append_unlocked("events", [event.model_dump(mode="json")])
            return state, phase2_iteration, run_id, started_at

    def output_path(self, *, analysis_iteration: int, phase2_iteration: int) -> Path:
        return (
            self.directory
            / "outputs"
            / f"fusion_analysis_i{analysis_iteration}_phase2_i{phase2_iteration}.json"
        )

    def write_output(self, output: FusionAgentOutput, *, overwrite: bool = False) -> Path:
        destination = self.output_path(
            analysis_iteration=output.iteration,
            phase2_iteration=output.phase2_iteration,
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"Fusion output already exists: {destination}")
        _atomic_write(destination, output.model_dump(mode="json"))
        return destination

    def finish_success(
        self,
        *,
        output: FusionAgentOutput,
        output_ref: Path,
        refs: FusionInputRefs,
        run_id: str,
        started_at: str,
        recoverable_errors: Sequence[Mapping[str, Any]] = (),
    ) -> FusionMemoryState:
        with state_lock(self.state_file):
            state = self._ensure_unlocked()
            expected_previous = output.phase2_iteration - 1
            actual_previous = state.phase2.current_iteration
            if output.phase2_iteration == 0:
                if actual_previous is not None:
                    raise RuntimeError("Fusion memory changed concurrently before initial decision")
                state.phase1.input_refs = refs
                state.phase1.effective_inputs = output.effective_inputs
            elif actual_previous != expected_previous:
                raise RuntimeError(
                    "Fusion memory changed concurrently: "
                    f"expected phase2 iteration {expected_previous}, found {actual_previous}"
                )

            state.phase2.iterations.append(
                FusionMemoryIteration(
                    phase2_iteration=output.phase2_iteration,
                    analysis_iteration=output.iteration,
                    trigger_reasons=output.phase2.trigger_reasons,
                    required_action=output.phase2.required_action,
                    recommendation=output.phase2.recommendation,
                    input_refs=refs,
                    effective_inputs=output.effective_inputs,
                    output_ref=str(output_ref.resolve()),
                    reason_summary=output.reason_summary,
                )
            )
            state.phase2.current_iteration = output.phase2_iteration
            state.final_result = output.final_result
            state.status = "awaiting_action" if output.phase2.required else "completed"
            state.updated_at = utc_now()
            validated = FusionMemoryState.model_validate(state.model_dump(mode="python"))
            _atomic_write(self.state_file, validated.model_dump(mode="json"))

            artifact_id = _stable_id(
                self.analysis_id,
                self.analysis_unit_id,
                output.phase2_iteration,
                output_ref.resolve(),
                prefix="fusion_artifact",
            )
            artifact = ArtifactRecord(
                artifact_id=artifact_id,
                tool_name=TOOL_NAME,
                kind="fusion_result",
                path=str(output_ref.resolve()),
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=output.iteration,
                metadata={
                    "phase2_iteration": output.phase2_iteration,
                    "fusion_status": output.fusion_status,
                    "required_action": output.requested_action,
                },
            )
            artifacts = [artifact]
            diagnostic_refs: dict[int, str] = {}
            for index, item in enumerate(recoverable_errors, start=1):
                raw_response = item.get("raw_response")
                if not isinstance(raw_response, str) or not raw_response:
                    continue
                attempt = int(item.get("attempt") or index)
                diagnostic_path = (
                    self.directory
                    / "diagnostics"
                    / f"invalid_llm_response_i{output.iteration}_a{attempt}.json"
                )
                max_characters = 100_000
                _atomic_write(diagnostic_path, {
                    "analysis_id": self.analysis_id,
                    "analysis_unit_id": self.analysis_unit_id,
                    "analysis_iteration": output.iteration,
                    "phase2_iteration": output.phase2_iteration,
                    "attempt": attempt,
                    "error_type": item.get("error_type"),
                    "message": item.get("message"),
                    "model_used": item.get("model_used"),
                    "model_attempt_order": item.get("model_attempt_order"),
                    "raw_response": raw_response[:max_characters],
                    "raw_response_sha256": hashlib.sha256(
                        raw_response.encode("utf-8")
                    ).hexdigest(),
                    "raw_response_truncated": len(raw_response) > max_characters,
                })
                diagnostic_ref = str(diagnostic_path.resolve())
                diagnostic_refs[index] = diagnostic_ref
                artifacts.append(ArtifactRecord(
                    artifact_id=_stable_id(
                        run_id,
                        attempt,
                        diagnostic_ref,
                        prefix="fusion_diagnostic",
                    ),
                    tool_name=TOOL_NAME,
                    kind="invalid_llm_response",
                    path=diagnostic_ref,
                    unit_type="log",
                    analysis_unit_id=self.analysis_unit_id,
                    iteration=output.iteration,
                    metadata={
                        "phase2_iteration": output.phase2_iteration,
                        "attempt": attempt,
                        "error_type": item.get("error_type"),
                        "model_used": item.get("model_used"),
                    },
                ))
            events = [
                EventRecord(
                    event_id=_stable_id(run_id, output.fusion_status, prefix="fusion_event"),
                    event_type=(
                        "fusion_phase2_required"
                        if output.phase2.required
                        else "fusion_final_decision"
                    ),
                    source=TOOL_NAME,
                    unit_type="log",
                    analysis_unit_id=self.analysis_unit_id,
                    iteration=output.iteration,
                    payload={
                        "run_id": run_id,
                        "phase2_iteration": output.phase2_iteration,
                        "trigger_reasons": output.phase2.trigger_reasons,
                        "required_action": output.requested_action,
                        "final_label": output.final_result.label if output.final_result else None,
                    },
                )
            ]
            if output.requested_action:
                events.append(
                    EventRecord(
                        event_id=_stable_id(run_id, output.requested_action, prefix="fusion_event"),
                        event_type="fusion_action_selected",
                        source=TOOL_NAME,
                        unit_type="log",
                        analysis_unit_id=self.analysis_unit_id,
                        iteration=output.iteration,
                        payload={
                            "run_id": run_id,
                            "phase2_iteration": output.phase2_iteration,
                            "required_action": output.requested_action,
                        },
                    )
                )

            completed_at = utc_now()
            completed = ToolRunRecord(
                record_type="completed",
                run_id=run_id,
                tool_name=TOOL_NAME,
                status="success",
                created_at=completed_at,
                started_at=started_at,
                completed_at=completed_at,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=output.iteration,
                output_artifact_ids=[item.artifact_id for item in artifacts],
                metadata={
                    "phase2_iteration": output.phase2_iteration,
                    "retry_count": output.runtime.retry_count,
                    "fallback_used": output.runtime.fallback_used,
                },
            )
            error_records: list[dict[str, Any]] = []
            error_events: list[dict[str, Any]] = []
            for index, item in enumerate(recoverable_errors, start=1):
                message = str(item.get("message") or "Fusion LLM validation error")
                error_id = _stable_id(run_id, index, message, prefix="fusion_error")
                error_records.append(
                    ErrorRecord(
                        error_id=error_id,
                        source=TOOL_NAME,
                        message=message,
                        recoverable=True,
                        unit_type="log",
                        analysis_unit_id=self.analysis_unit_id,
                        iteration=output.iteration,
                        details={
                            "run_id": run_id,
                            "attempt": item.get("attempt"),
                            "error_type": item.get("error_type"),
                            "model_used": item.get("model_used"),
                            "model_attempt_order": item.get("model_attempt_order"),
                            "diagnostic_ref": diagnostic_refs.get(index),
                        },
                    ).model_dump(mode="json")
                )
                error_events.append(
                    EventRecord(
                        event_id=_stable_id(error_id, "recorded", prefix="fusion_event"),
                        event_type="fusion_recoverable_error",
                        source=TOOL_NAME,
                        unit_type="log",
                        analysis_unit_id=self.analysis_unit_id,
                        iteration=output.iteration,
                        payload={"error_id": error_id, "run_id": run_id},
                    ).model_dump(mode="json")
                )

            self._append_unlocked(
                "artifacts",
                [item.model_dump(mode="json") for item in artifacts],
            )
            self._append_unlocked("events", [
                *(event.model_dump(mode="json") for event in events),
                *error_events,
            ])
            self._append_unlocked("errors", error_records)
            self._append_unlocked("tool_runs", [completed.model_dump(mode="json")])
            return validated

    def finish_failure(
        self,
        *,
        analysis_iteration: int,
        phase2_iteration: int,
        run_id: str,
        started_at: str,
        error: BaseException,
    ) -> FusionMemoryState:
        with state_lock(self.state_file):
            state = self._ensure_unlocked()
            state.status = "failed"
            state.updated_at = utc_now()
            _atomic_write(self.state_file, state.model_dump(mode="json"))
            message = f"{type(error).__name__}: {error}"
            now = utc_now()
            error_id = _stable_id(run_id, message, now, prefix="fusion_error")
            completed = ToolRunRecord(
                record_type="completed",
                run_id=run_id,
                tool_name=TOOL_NAME,
                status="failed",
                created_at=now,
                started_at=started_at,
                completed_at=now,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=analysis_iteration,
                error=message,
                metadata={"phase2_iteration": phase2_iteration},
            )
            error_record = ErrorRecord(
                error_id=error_id,
                source=TOOL_NAME,
                message=message,
                recoverable=True,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=analysis_iteration,
                details={"run_id": run_id, "phase2_iteration": phase2_iteration},
            )
            event = EventRecord(
                event_id=_stable_id(error_id, "failed", prefix="fusion_event"),
                event_type="fusion_run_failed",
                source=TOOL_NAME,
                unit_type="log",
                analysis_unit_id=self.analysis_unit_id,
                iteration=analysis_iteration,
                payload={"run_id": run_id, "error_id": error_id},
            )
            self._append_unlocked("tool_runs", [completed.model_dump(mode="json")])
            self._append_unlocked("errors", [error_record.model_dump(mode="json")])
            self._append_unlocked("events", [event.model_dump(mode="json")])
            return state
