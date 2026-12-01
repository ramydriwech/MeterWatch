from __future__ import annotations

import argparse
import json
import os
import re
import traceback
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from meterwatch.memory.analysis_state.external_journal import ExternalToolJournal
from meterwatch.orchestration import (
    AnalysisInput,
    DefaultToolRuntime,
    NormalizedInput,
    OrchestratorOptions,
    ToolArtifact,
    ToolStateMutationError,
    normalize_json_input,
)
from meterwatch.orchestration.models import RunTrace


TOOL_NAME = "Orchestrator"
TOOL_VERSION = "1.0.0"
DEFAULT_OUTPUT_ROOT = Path("data/processed")
ALLOWED_PHASE2_ACTIONS = {
    "guided_knowledge_retrieval",
    "guided_hybrid_detection",
    "guided_dl_reanalysis",
}
FINAL_LABELS = {"anomaly", "non_anomaly", "needs_review"}


class RuntimeProtocol(Protocol):
    analysis_id: str

    def initialize(
        self,
        *,
        normalized: NormalizedInput,
        input_mode: str,
        start_time: str | None,
        end_time: str | None,
    ) -> None: ...

    def execute(self, operation: str, **kwargs: Any) -> ToolArtifact: ...

    def register(
        self,
        artifact: ToolArtifact,
        *,
        tool_name: str,
        unit_id: str | None = None,
        unit_type: str | None = None,
        iteration: int | None = None,
        phase: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None: ...

    def load_state(self) -> dict[str, Any]: ...
    def mark_unit_failed(
        self, *, unit_type: str, unit_id: str, iteration: int | None = None
    ) -> None: ...
    def record_error(self, **kwargs: Any) -> None: ...
    def finalize(self, status: str) -> None: ...


RuntimeFactory = Callable[..., RuntimeProtocol]


class OrchestratorFailure(RuntimeError):
    pass


class Phase2LimitError(OrchestratorFailure):
    pass


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_analysis_id(value: str | None) -> str:
    if value:
        text = value.strip()
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", text):
            raise ValueError("analysis_id contains unsupported characters")
        return text
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"analysis_{stamp}_{uuid.uuid4().hex[:8]}"


def _status(payload: Mapping[str, Any]) -> str:
    return str(
        payload.get("status")
        or payload.get("global_status")
        or ("success" if payload.get("success") is True else "")
        or "success"
    ).strip().lower()


def _require_success(artifact: ToolArtifact) -> ToolArtifact:
    status = _status(artifact.payload)
    if status in {"failed", "error", "blocked", "no_data", "unavailable"}:
        message = (
            artifact.payload.get("message")
            or artifact.payload.get("error")
            or artifact.payload.get("error_type")
            or status
        )
        raise OrchestratorFailure(f"{artifact.operation} failed: {message}")
    return artifact


def _unit_sort_key(item: tuple[str, Any], unit_type: str) -> tuple[Any, ...]:
    unit_id, unit = item
    if unit_type == "log":
        sequence = unit.get("sequence") if isinstance(unit, Mapping) else {}
        sequence = sequence if isinstance(sequence, Mapping) else {}
        return (int(sequence.get("sequence_index", 10**12)), _numeric_tail(unit_id), unit_id)
    source = unit.get("source") if isinstance(unit, Mapping) else {}
    source = source if isinstance(source, Mapping) else {}
    return (
        int(source.get("chunk_index", 10**12) if source.get("chunk_index") is not None else 10**12),
        _numeric_tail(unit_id),
        unit_id,
    )


def _numeric_tail(value: str) -> int:
    match = re.search(r"(\d+)$", value)
    return int(match.group(1)) if match else 10**12


def _unit_ids(state: Mapping[str, Any], unit_type: str) -> list[str]:
    branch_name = "logs" if unit_type == "log" else "non_logs"
    branch = state.get(branch_name)
    if not isinstance(branch, Mapping):
        return []
    return [key for key, _ in sorted(branch.items(), key=lambda item: _unit_sort_key(item, unit_type))]


def _explicit_units(
    available: Sequence[str], requested: Sequence[str], unit_type: str
) -> list[str]:
    """Keep the requested units, in state order, failing on unknown ids."""
    known = set(available)
    missing = [unit_id for unit_id in requested if unit_id not in known]
    if missing:
        raise ValueError(f"unknown {unit_type} analysis units: {', '.join(missing)}")
    wanted = set(requested)
    return [unit_id for unit_id in available if unit_id in wanted]


def _block_key(name: str) -> str:
    return " ".join(str(name).split("__", 1)[-1].replace("_", " ").lower().split())


def _units_for_chunks(state: Mapping[str, Any], chunks: Sequence[str]) -> list[str]:
    """Resolve "<block name>:<chunk index>" selectors to non-log unit ids, in state order."""
    wanted: set[tuple[str, int]] = set()
    for chunk in chunks:
        block, sep, index = str(chunk).rpartition(":")
        if not sep or not index.strip().isdigit():
            raise ValueError(f"invalid non-log chunk {chunk!r}: expected '<block name>:<chunk index>'")
        wanted.add((_block_key(block), int(index)))
    branch = state.get("non_logs")
    found: list[str] = []
    resolved: set[tuple[str, int]] = set()
    for unit_id, unit in (branch.items() if isinstance(branch, Mapping) else []):
        source = unit.get("source") if isinstance(unit, Mapping) else None
        if not isinstance(source, Mapping) or source.get("chunk_index") is None:
            continue
        key = (_block_key(str(source.get("block_name") or "")), int(source["chunk_index"]))
        if key in wanted:
            found.append(unit_id)
            resolved.add(key)
    missing = sorted(wanted - resolved)
    if missing:
        raise ValueError("unknown non-log chunks: " + ", ".join(f"{block}:{index}" for block, index in missing))
    return found


def _limited(values: Sequence[str], limit: int | None) -> list[str]:
    return list(values if limit is None else values[:limit])


def _non_log_block_identity(unit_id: str, unit: Mapping[str, Any]) -> str:
    source = unit.get("source") if isinstance(unit, Mapping) else {}
    source = source if isinstance(source, Mapping) else {}
    source_file = str(source.get("source_file") or "").strip()
    if source_file:
        return source_file
    block_name = str(source.get("block_name") or "").strip()
    return f"{block_name or 'unknown'}::{unit_id}"


def _non_log_block_sort_key(item: tuple[str, Any]) -> tuple[Any, ...]:
    unit_id, unit = item
    source = unit.get("source") if isinstance(unit, Mapping) else {}
    source = source if isinstance(source, Mapping) else {}
    identity = _non_log_block_identity(unit_id, unit if isinstance(unit, Mapping) else {})
    return (
        identity,
        int(source.get("chunk_index", 10**12) if source.get("chunk_index") is not None else 10**12),
        _numeric_tail(unit_id),
        unit_id,
    )


def _limited_non_logs_by_blocks(
    state: Mapping[str, Any],
    *,
    block_limit: int | None,
    unit_limit: int | None,
) -> list[str]:
    all_unit_ids = _unit_ids(state, "non_log")
    if block_limit is None:
        return _limited(all_unit_ids, unit_limit)

    branch = state.get("non_logs")
    if not isinstance(branch, Mapping) or block_limit <= 0:
        return []

    selected_blocks: set[str] = set()
    selected_units: list[str] = []
    for unit_id, unit in sorted(branch.items(), key=_non_log_block_sort_key):
        if not isinstance(unit, Mapping):
            continue
        block_id = _non_log_block_identity(unit_id, unit)
        if block_id not in selected_blocks:
            if len(selected_blocks) >= block_limit:
                continue
            selected_blocks.add(block_id)
        selected_units.append(unit_id)
    return selected_units


def _non_log_block_count(state: Mapping[str, Any], unit_ids: Sequence[str]) -> int:
    branch = state.get("non_logs")
    if not isinstance(branch, Mapping):
        return 0
    blocks = {
        _non_log_block_identity(unit_id, unit)
        for unit_id in unit_ids
        if isinstance((unit := branch.get(unit_id)), Mapping)
    }
    return len(blocks)


def _phase(iteration: int) -> str:
    return "phase1" if iteration == 1 else "guided_reanalysis"


def _artifact_ref(artifact: ToolArtifact) -> Path:
    if artifact.output_ref is None:
        raise OrchestratorFailure(f"{artifact.operation} produced no output artifact")
    return artifact.output_ref


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class Orchestrator:
    def __init__(
        self,
        *,
        output_root: str | Path = DEFAULT_OUTPUT_ROOT,
        options: OrchestratorOptions | Mapping[str, Any] | None = None,
        runtime_factory: RuntimeFactory = DefaultToolRuntime,
        technical_id_factory: Callable[[], str] | None = None,
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.options = OrchestratorOptions.from_value(options)
        self.runtime_factory = runtime_factory
        self.technical_id_factory = technical_id_factory
        self.trace = RunTrace()
        self.runtime: RuntimeProtocol | None = None
        self.analysis_id = ""
        self.normalized: NormalizedInput | None = None
        self.journal: ExternalToolJournal | None = None

    def run(
        self,
        *,
        raw_json_path: str | Path | None = None,
        analysis_id: str | None = None,
    ) -> dict[str, Any]:
        request = AnalysisInput(raw_json_path=raw_json_path)
        request.validate()
        self.analysis_id = _safe_analysis_id(analysis_id)
        self.runtime = self.runtime_factory(
            analysis_id=self.analysis_id,
            output_root=self.output_root,
            options=self.options,
        )

        source_path = self._resolve_input(request)
        staging_dir = self.output_root / self.analysis_id / "input"
        self.normalized = normalize_json_input(
            raw_json_path=source_path,
            staging_dir=staging_dir,
            technical_id_factory=self.technical_id_factory,
            overwrite=self.options.overwrite_artifacts,
        )
        self.trace.step(
            "filename_normalization",
            "success",
            normalized_input=self.normalized.as_dict(),
        )

        self.runtime.initialize(
            normalized=self.normalized,
            input_mode=request.mode,
            start_time=None,
            end_time=None,
        )
        self.journal = ExternalToolJournal(
            output_root=self.output_root,
            analysis_id=self.analysis_id,
            tool_name=TOOL_NAME,
        )
        self.journal.start(
            inputs={
                "input_mode": request.mode,
                "normalized_input": str(self.normalized.normalized_path),
            },
            metadata={"tool_version": TOOL_VERSION},
        )

        try:
            result = self._run_initialized_workflow()
            self._write_trace(result)
            if self.journal:
                self.journal.finish("success")
            return result
        except BaseException as exc:
            return self._handle_fatal_failure(exc)

    @property
    def _rt(self) -> RuntimeProtocol:
        if self.runtime is None:
            raise RuntimeError("Orchestrator runtime is not initialized")
        return self.runtime

    def _resolve_input(self, request: AnalysisInput) -> Path:
        return Path(str(request.raw_json_path)).expanduser().resolve()

    def _run_initialized_workflow(self) -> dict[str, Any]:
        assert self.normalized is not None
        self._ensure_knowledge_base()
        self._run_common_preprocessing()

        state = self._rt.load_state()
        all_logs = _unit_ids(state, "log")
        all_non_logs = _unit_ids(state, "non_log")
        selected_logs = (
            _explicit_units(all_logs, self.options.log_unit_ids, "log")
            if self.options.log_unit_ids
            else _limited(all_logs, self.options.max_log_units)
        )
        selected_non_logs = (
            _explicit_units(all_non_logs, self.options.non_log_unit_ids, "non_log")
            if self.options.non_log_unit_ids
            else _explicit_units(all_non_logs, _units_for_chunks(state, self.options.non_log_chunks), "non_log")
            if self.options.non_log_chunks
            else _limited_non_logs_by_blocks(
                state,
                block_limit=self.options.max_non_log_blocks,
                unit_limit=self.options.max_non_log_units,
            )
        )

        dl_triage = (
            self.options.log_unit_selection == "dl_top"
            and not self.options.log_unit_ids
            and self.options.max_log_units is not None
            and bool(all_logs)
        )
        if dl_triage:
            # The DL branch is cheap: score every sequence, then spend the LLM
            # budget on the most suspicious ones only.
            dl_ok = self._run_dl_branch(preprocessing_unit_ids=all_logs, detection_unit_ids=all_logs)
            limit = int(self.options.max_log_units or 0)
            # Never rank on scores left over by an earlier run: only a successful
            # DL detection in this run may drive the selection.
            selected_logs = self._top_dl_units(all_logs, limit) if dl_ok else _limited(all_logs, limit)
            self.trace.step(
                "dl_triage", "success", candidates=len(all_logs), selected_log_units=list(selected_logs)
            )
        elif selected_logs:
            dl_preprocessing_logs = all_logs if self.options.dl_preprocess_all_logs else selected_logs
            self._run_dl_branch(
                preprocessing_unit_ids=dl_preprocessing_logs,
                detection_unit_ids=selected_logs,
            )

        state = self._rt.load_state()
        failed_logs = {
            unit_id
            for unit_id in selected_logs
            if str((state.get("logs", {}).get(unit_id) or {}).get("status")) == "failed"
        }
        for unit_id in selected_logs:
            if unit_id in failed_logs:
                continue
            self._run_log_unit(unit_id)

        for unit_id in selected_non_logs:
            self._run_non_log_unit(unit_id)

        final_state = self._rt.load_state()
        status = self._overall_status(
            final_state,
            all_logs=all_logs,
            selected_logs=selected_logs,
            all_non_logs=all_non_logs,
            selected_non_logs=selected_non_logs,
        )
        self._rt.finalize(status)
        display = _require_success(self._rt.execute("display_results"))
        self.trace.step(
            "display_results",
            "success",
            report_path=display.payload.get("report_path"),
            json_report_path=display.payload.get("json_report_path"),
        )
        result = {
            "analysis_id": self.analysis_id,
            "status": status,
            "normalized_input_path": str(self.normalized.normalized_path),
            "identifier_kind": self.normalized.identifier_kind,
            "technical_input_id": self.normalized.technical_input_id,
            "meter_id": self.normalized.meter_id,
            "report_path": display.payload.get("report_path"),
            "report_json_path": display.payload.get("json_report_path"),
            "summary": display.payload.get("summary") or {},
            "anomaly_count": display.payload.get("anomaly_count", 0),
            "orchestrator_report_path": str(self._trace_path()),
            "scope": {
                "total_logs": len(all_logs),
                "selected_logs": len(selected_logs),
                "total_non_logs": len(all_non_logs),
                "selected_non_logs": len(selected_non_logs),
                "selected_non_log_blocks": _non_log_block_count(final_state, selected_non_logs),
                "dl_preprocessed_logs": (
                    len(all_logs) if self.options.dl_preprocess_all_logs else len(selected_logs)
                ),
            },
        }
        return result

    def _ensure_knowledge_base(self) -> None:
        assert self.normalized is not None
        product = self.normalized.product.lower()
        check = self._rt.execute("kb_check", product=product)
        if bool(check.payload.get("ready")):
            self.trace.step("knowledge_base_check", "ready", product=product)
            return
        self.trace.step(
            "knowledge_base_check",
            "action_required",
            product=product,
            required_actions=check.payload.get("required_actions"),
        )
        build = _require_success(self._rt.execute("kb_build", product=product))
        self.trace.step(
            "knowledge_base_build",
            "success",
            product=product,
            global_status=build.payload.get("global_status"),
        )
        recheck = self._rt.execute("kb_check", product=product)
        if not bool(recheck.payload.get("ready")):
            raise OrchestratorFailure(
                f"Knowledge base remains unavailable for product {product!r} after build"
            )
        self.trace.step("knowledge_base_recheck", "ready", product=product)

    def _run_common_preprocessing(self) -> None:
        assert self.normalized is not None
        canonical = _require_success(
            self._rt.execute("canonical", input_json=self.normalized.normalized_path)
        )
        self._rt.register(canonical, tool_name="Canonical_Event_Builder")
        self.trace.step(
            "canonical_event_builder",
            "success",
            output_ref=str(canonical.output_ref),
            event_count=canonical.payload.get("canonical_event_count"),
        )

        sequences = _require_success(self._rt.execute("sequence_builder"))
        self._rt.register(sequences, tool_name="Sequence_Builder")
        self.trace.step(
            "sequence_builder",
            "success",
            output_ref=str(sequences.output_ref),
            sequence_count=sequences.payload.get("sequence_count"),
        )

        rag = _require_success(
            self._rt.execute("rag_preprocessing", input_json=self.normalized.normalized_path)
        )
        self._rt.register(rag, tool_name="RAG_Preprocessing")
        self.trace.step("rag_preprocessing", "success", output_ref=str(rag.output_ref))

        auxiliary = rag.payload.get("auxiliary_context")
        if not isinstance(auxiliary, Mapping) or auxiliary.get("status") != "success":
            self.trace.step(
                "auxiliary_detector_adapter",
                "skipped",
                reason=(auxiliary or {}).get("reason") if isinstance(auxiliary, Mapping) else "no auxiliary context",
            )
            return
        blocks_dir = Path(str(auxiliary.get("blocks_dir") or "")).expanduser().resolve()
        if not blocks_dir.is_dir() or not any(blocks_dir.glob("*.json")):
            self.trace.step("auxiliary_detector_adapter", "skipped", reason="no auxiliary blocks")
            return
        aux = _require_success(
            self._rt.execute(
                "auxiliary_adapter",
                blocks_dir=blocks_dir,
                processing_identifier=self.normalized.identifier,
                product=self.normalized.product,
                meter_type=self.normalized.meter_type,
            )
        )
        self._rt.register(
            aux,
            tool_name="Auxiliary_Detector_Adapter",
            metadata={"identifier_kind": self.normalized.identifier_kind},
        )
        self.trace.step("auxiliary_detector_adapter", "success", output_ref=str(aux.output_ref))

    def _run_dl_branch(
        self,
        *,
        preprocessing_unit_ids: Sequence[str],
        detection_unit_ids: Sequence[str],
    ) -> bool:
        try:
            preprocessing = _require_success(
                self._rt.execute(
                    "dl_preprocessing",
                    unit_ids=(
                        None
                        if self.options.dl_preprocess_all_logs
                        else list(preprocessing_unit_ids)
                    ),
                )
            )
            self._rt.register(preprocessing, tool_name="DL_Preprocessing")
            self.trace.step(
                "dl_preprocessing",
                "success",
                output_ref=str(preprocessing.output_ref),
                unit_count=len(preprocessing_unit_ids),
                scope=("all_logs" if self.options.dl_preprocess_all_logs else "selected_logs"),
            )
            detection = _require_success(
                self._rt.execute("dl_detection", unit_ids=list(detection_unit_ids))
            )
            self._rt.register(
                detection,
                tool_name="DL_Detection",
                iteration=1,
                phase="phase1",
            )
            self.trace.step(
                "dl_detection",
                "success",
                output_ref=str(detection.output_ref),
                unit_count=len(detection_unit_ids),
            )
            return True
        except ToolStateMutationError:
            raise
        except BaseException as exc:
            for unit_id in detection_unit_ids:
                self._record_unit_failure(
                    unit_type="log",
                    unit_id=unit_id,
                    iteration=1,
                    source="DL pipeline",
                    exc=exc,
                )
            return False

    def _top_dl_units(self, unit_ids: Sequence[str], limit: int) -> list[str]:
        """Return the ``limit`` units with the highest DL reconstruction error, in sequence order."""
        results = self.output_root / self.analysis_id / "dl" / "detection" / "dl_detection_results.jsonl"
        scores: dict[str, float] = {}
        if results.is_file():
            for line in results.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                    scores[str(row["analysis_unit_id"])] = float(row["score"]["reconstruction_error"])
                except (ValueError, KeyError, TypeError):
                    continue
        if not scores:
            return _limited(unit_ids, limit)
        ranked = sorted(unit_ids, key=lambda unit: scores.get(unit, float("-inf")), reverse=True)[:limit]
        chosen = set(ranked)
        return [unit for unit in unit_ids if unit in chosen]

    def _run_log_unit(self, unit_id: str) -> None:
        try:
            query = _require_success(self._rt.execute("query_builder", unit_id=unit_id))
            self._rt.register(
                query,
                tool_name="Sequence_Query_Builder",
                unit_id=unit_id,
                unit_type="log",
                iteration=1,
                phase="phase1",
            )
            knowledge = _require_success(
                self._rt.execute(
                    "knowledge_agent",
                    unit_id=unit_id,
                    unit_type="log",
                    iteration=1,
                )
            )
            self._rt.register(
                knowledge,
                tool_name="Knowledge_Agent",
                unit_id=unit_id,
                unit_type="log",
                iteration=1,
                phase="phase1",
            )
            detector_input = _require_success(
                self._rt.execute(
                    "sequence_detector_adapter", unit_id=unit_id, iteration=1
                )
            )
            detector = _require_success(
                self._rt.execute(
                    "hybrid_detector",
                    unit_id=unit_id,
                    unit_type="log",
                    iteration=1,
                    detector_input=_artifact_ref(detector_input),
                )
            )
            self._rt.register(
                detector,
                tool_name="Hybrid_Detector",
                unit_id=unit_id,
                unit_type="log",
                iteration=1,
                phase="phase1",
            )
            judge = _require_success(
                self._rt.execute(
                    "judge",
                    unit_id=unit_id,
                    unit_type="log",
                    iteration=1,
                    detector_output=_artifact_ref(detector),
                )
            )
            self._rt.register(
                judge,
                tool_name="LLM_as_a_Judge",
                unit_id=unit_id,
                unit_type="log",
                iteration=1,
                phase="phase1",
            )
            final, rounds = self._run_fusion_loop(unit_id)
            self.trace.unit_results.append(
                {
                    "unit_type": "log",
                    "unit_id": unit_id,
                    "status": "completed",
                    "final_label": final.get("label"),
                    "phase2_rounds": rounds,
                }
            )
        except ToolStateMutationError:
            raise
        except BaseException as exc:
            self._record_unit_failure(
                unit_type="log",
                unit_id=unit_id,
                iteration=self._current_iteration("log", unit_id),
                source="LOG pipeline",
                exc=exc,
            )

    def _run_fusion_loop(self, unit_id: str) -> tuple[dict[str, Any], int]:
        iteration = 1
        phase2_rounds = 0
        fusion = self._run_and_register_fusion(unit_id, iteration)
        while bool((fusion.payload.get("phase2") or {}).get("required")):
            if phase2_rounds >= self.options.max_phase2_rounds or iteration >= 4:
                raise Phase2LimitError(
                    f"Fusion requested another action after {phase2_rounds} allowed Phase 2 round(s)"
                )
            phase2 = fusion.payload.get("phase2")
            if not isinstance(phase2, Mapping):
                raise OrchestratorFailure("Fusion returned an invalid phase2 object")
            action = str(phase2.get("required_action") or "")
            recommendation = phase2.get("recommendation")
            if action not in ALLOWED_PHASE2_ACTIONS or not isinstance(recommendation, Mapping):
                raise OrchestratorFailure("Fusion returned an invalid Phase 2 action contract")
            iteration += 1
            phase2_rounds += 1
            self._execute_phase2_action(
                unit_id=unit_id,
                iteration=iteration,
                action=action,
                recommendation=recommendation,
                fusion_output=_artifact_ref(fusion),
            )
            fusion = self._run_and_register_fusion(unit_id, iteration)

        final = fusion.payload.get("final_result")
        if not isinstance(final, Mapping) or final.get("label") not in FINAL_LABELS:
            raise OrchestratorFailure("Fusion terminated without a valid final_result")
        return dict(final), phase2_rounds

    def _run_and_register_fusion(self, unit_id: str, iteration: int) -> ToolArtifact:
        fusion = _require_success(
            self._rt.execute("fusion", unit_id=unit_id, iteration=iteration)
        )
        expected_phase2 = iteration - 1
        if int(fusion.payload.get("phase2_iteration", -1)) != expected_phase2:
            raise OrchestratorFailure(
                "Fusion analysis_iteration/phase2_iteration mapping mismatch"
            )
        if not isinstance(fusion.payload.get("effective_inputs"), Mapping):
            raise OrchestratorFailure("Fusion output lacks effective_inputs provenance")
        self._rt.register(
            fusion,
            tool_name="Fusion_Agent",
            unit_id=unit_id,
            unit_type="log",
            iteration=iteration,
            phase=_phase(iteration),
        )
        return fusion

    def _execute_phase2_action(
        self,
        *,
        unit_id: str,
        iteration: int,
        action: str,
        recommendation: Mapping[str, Any],
        fusion_output: Path,
    ) -> None:
        if action == "guided_dl_reanalysis":
            guided = _require_success(
                self._rt.execute(
                    "guided_dl_input",
                    unit_id=unit_id,
                    iteration=iteration,
                    fusion_output=fusion_output,
                )
            )
            detection = _require_success(
                self._rt.execute(
                    "guided_dl_detection",
                    unit_id=unit_id,
                    iteration=iteration,
                    guided_input=_artifact_ref(guided),
                )
            )
            self._rt.register(
                detection,
                tool_name="DL_Detection",
                unit_id=unit_id,
                unit_type="log",
                iteration=iteration,
                phase="guided_reanalysis",
            )
            return

        if action == "guided_knowledge_retrieval":
            knowledge = _require_success(
                self._rt.execute(
                    "knowledge_agent",
                    unit_id=unit_id,
                    unit_type="log",
                    iteration=iteration,
                    recommendation=recommendation,
                )
            )
            self._rt.register(
                knowledge,
                tool_name="Knowledge_Agent",
                unit_id=unit_id,
                unit_type="log",
                iteration=iteration,
                phase="guided_reanalysis",
            )

        detector_input = _require_success(
            self._rt.execute(
                "sequence_detector_adapter", unit_id=unit_id, iteration=iteration
            )
        )
        detector = _require_success(
            self._rt.execute(
                "hybrid_detector",
                unit_id=unit_id,
                unit_type="log",
                iteration=iteration,
                detector_input=_artifact_ref(detector_input),
                guidance_ref=fusion_output if action == "guided_hybrid_detection" else None,
            )
        )
        self._rt.register(
            detector,
            tool_name="Hybrid_Detector",
            unit_id=unit_id,
            unit_type="log",
            iteration=iteration,
            phase="guided_reanalysis",
        )
        judge = _require_success(
            self._rt.execute(
                "judge",
                unit_id=unit_id,
                unit_type="log",
                iteration=iteration,
                detector_output=_artifact_ref(detector),
            )
        )
        self._rt.register(
            judge,
            tool_name="LLM_as_a_Judge",
            unit_id=unit_id,
            unit_type="log",
            iteration=iteration,
            phase="guided_reanalysis",
        )

    def _run_non_log_unit(self, unit_id: str) -> None:
        try:
            knowledge = _require_success(
                self._rt.execute(
                    "knowledge_agent",
                    unit_id=unit_id,
                    unit_type="non_log",
                    iteration=1,
                )
            )
            self._rt.register(
                knowledge,
                tool_name="Knowledge_Agent",
                unit_id=unit_id,
                unit_type="non_log",
                iteration=1,
                phase="phase1",
            )
            state = self._rt.load_state()
            query_stage = (
                state.get("non_logs", {}).get(unit_id, {}).get("iterations", [{}])[0]
                .get("rag", {}).get("query_builder", {})
            )
            detector_input = Path(str(query_stage.get("output_ref") or "")).expanduser().resolve()
            if not detector_input.is_file():
                raise FileNotFoundError(
                    f"Auxiliary Detector Adapter input missing for {unit_id}: {detector_input}"
                )
            detector = _require_success(
                self._rt.execute(
                    "hybrid_detector",
                    unit_id=unit_id,
                    unit_type="non_log",
                    iteration=1,
                    detector_input=detector_input,
                )
            )
            self._rt.register(
                detector,
                tool_name="hybrid_detector_aux",
                unit_id=unit_id,
                unit_type="non_log",
                iteration=1,
                phase="phase1",
            )
            judge = _require_success(
                self._rt.execute(
                    "judge",
                    unit_id=unit_id,
                    unit_type="non_log",
                    iteration=1,
                    detector_output=_artifact_ref(detector),
                )
            )
            self._rt.register(
                judge,
                tool_name="llm_as_a_judge_aux",
                unit_id=unit_id,
                unit_type="non_log",
                iteration=1,
                phase="phase1",
            )
            stored = self._rt.load_state().get("non_logs", {}).get(unit_id, {}).get("final_result")
            if not isinstance(stored, Mapping):
                raise OrchestratorFailure(
                    f"Shared Memory Adapter did not finalize non-log unit {unit_id}"
                )
            self.trace.unit_results.append(
                {
                    "unit_type": "non_log",
                    "unit_id": unit_id,
                    "status": "completed",
                    "final_label": (stored.get("summary") or {}).get("label"),
                    "phase2_rounds": 0,
                }
            )
        except ToolStateMutationError:
            raise
        except BaseException as exc:
            self._record_unit_failure(
                unit_type="non_log",
                unit_id=unit_id,
                iteration=1,
                source="NON-LOG pipeline",
                exc=exc,
            )

    def _record_unit_failure(
        self,
        *,
        unit_type: str,
        unit_id: str,
        iteration: int,
        source: str,
        exc: BaseException,
    ) -> None:
        message = f"{type(exc).__name__}: {exc}"
        self._rt.mark_unit_failed(
            unit_type=unit_type,
            unit_id=unit_id,
            iteration=max(1, iteration),
        )
        self._rt.record_error(
            source=source,
            message=message,
            fatal=False,
            unit_type=unit_type,
            unit_id=unit_id,
            iteration=max(1, iteration),
            details={"exception_type": type(exc).__name__},
        )
        self.trace.error(
            source=source,
            message=message,
            fatal=False,
            unit_type=unit_type,
            unit_id=unit_id,
            iteration=max(1, iteration),
        )
        self.trace.unit_results.append(
            {
                "unit_type": unit_type,
                "unit_id": unit_id,
                "status": "failed",
                "error": message,
            }
        )

    def _current_iteration(self, unit_type: str, unit_id: str) -> int:
        branch = "logs" if unit_type == "log" else "non_logs"
        unit = self._rt.load_state().get(branch, {}).get(unit_id, {})
        return max(1, int(unit.get("current_iteration") or 1))

    def _overall_status(
        self,
        state: Mapping[str, Any],
        *,
        all_logs: Sequence[str],
        selected_logs: Sequence[str],
        all_non_logs: Sequence[str],
        selected_non_logs: Sequence[str],
    ) -> str:
        scoped = [("logs", unit_id) for unit_id in selected_logs] + [
            ("non_logs", unit_id) for unit_id in selected_non_logs
        ]
        failed = 0
        unfinished = 0
        for branch, unit_id in scoped:
            unit = state.get(branch, {}).get(unit_id, {})
            if unit.get("status") == "failed":
                failed += 1
            if not isinstance(unit.get("final_result"), Mapping):
                unfinished += 1
        scope_limited = (
            len(selected_logs) < len(all_logs)
            or len(selected_non_logs) < len(all_non_logs)
        )
        return "partial" if failed or unfinished or scope_limited else "completed"

    def _handle_fatal_failure(self, exc: BaseException) -> dict[str, Any]:
        message = f"{type(exc).__name__}: {exc}"
        self.trace.error(source=TOOL_NAME, message=message, fatal=True)
        report_payload: dict[str, Any] = {}
        try:
            self._rt.record_error(
                source=TOOL_NAME,
                message=message,
                fatal=True,
                details={
                    "exception_type": type(exc).__name__,
                    "traceback": traceback.format_exc()[-8000:],
                },
            )
            self._rt.finalize("failed")
            display = self._rt.execute("display_results")
            report_payload = display.payload
        except BaseException as reporting_exc:
            self.trace.error(
                source="failure_reporting",
                message=f"{type(reporting_exc).__name__}: {reporting_exc}",
                fatal=True,
            )
        result = {
            "analysis_id": self.analysis_id,
            "status": "failed",
            "normalized_input_path": (
                str(self.normalized.normalized_path) if self.normalized else None
            ),
            "report_path": report_payload.get("report_path"),
            "report_json_path": report_payload.get("json_report_path"),
            "summary": report_payload.get("summary") or {},
            "anomaly_count": report_payload.get("anomaly_count", 0),
            "orchestrator_report_path": str(self._trace_path()),
            "error": message,
        }
        self._write_trace(result)
        if self.journal:
            self.journal.finish("failed", error=message)
        return result

    def _trace_path(self) -> Path:
        return self.output_root / self.analysis_id / "orchestrator" / "orchestrator_run.json"

    def _write_trace(self, result: Mapping[str, Any]) -> None:
        payload = {
            "tool": TOOL_NAME,
            "tool_version": TOOL_VERSION,
            "analysis_id": self.analysis_id,
            "status": result.get("status"),
            "generated_at": _utc_now(),
            "normalized_input": self.normalized.as_dict() if self.normalized else None,
            "options": self.options.public_dict(),
            "steps": self.trace.steps,
            "unit_results": self.trace.unit_results,
            "errors": self.trace.errors,
            "result": dict(result),
        }
        path = self._trace_path()
        _atomic_json(path, payload)
        if self.journal:
            self.journal.artifact(path, kind="orchestrator_run_report")


def run_analysis(
    *,
    raw_json_path: str | Path | None = None,
    analysis_id: str | None = None,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    options: OrchestratorOptions | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return Orchestrator(output_root=output_root, options=options).run(
        raw_json_path=raw_json_path,
        analysis_id=analysis_id,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m meterwatch.orchestration.tool",
        description="Run the complete Shared Memory v3 detection workflow.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--input-json", required=True)
    run.add_argument("--analysis-id")
    run.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    run.add_argument("--knowledge-base-root", default="sample_data/knowledge_base")
    run.add_argument("--jira-data-dir", default="sample_data/jira")
    run.add_argument("--dl-preprocessing-artifacts", default="models/demo/dl_preprocessing")
    run.add_argument(
        "--dl-embeddings-file",
        help="Event text-embedding reference (default: <artifacts>/event_embeddings.csv when present).",
    )
    run.add_argument("--dl-model", default="models/demo/dl_detection/best_lstm_transformer.pt")
    run.add_argument(
        "--dl-threshold", type=float,
        help="Fixed DL decision threshold (default: calibrated value in the model manifest).",
    )
    run.add_argument("--dl-device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--llm-backend", choices=("ollama", "groq"), default="ollama")
    run.add_argument("--rag-model")
    run.add_argument("--fusion-model")
    run.add_argument(
        "--knowledge-planner-backend",
        choices=("rules", "ollama", "groq"),
        default="rules",
    )
    run.add_argument("--knowledge-planner-model")
    run.add_argument("--ollama-host", default="http://localhost:11434")
    run.add_argument(
        "--knowledge-embedding-backend",
        choices=("ollama", "sentence-transformers"),
        default="ollama",
    )
    run.add_argument("--knowledge-embedding-model", default="nomic-embed-text:v1.5")
    run.add_argument("--knowledge-embedding-host", default="http://localhost:11434")
    run.add_argument("--knowledge-embedding-timeout", type=float, default=600.0)
    run.add_argument("--max-phase2-rounds", type=int, default=3)
    run.add_argument("--max-tool-retries", type=int, default=0)
    run.add_argument("--command-timeout", type=int, default=900)
    run.add_argument("--max-log-units", type=int)
    run.add_argument(
        "--log-unit-id", action="append", dest="log_unit_ids", default=[],
        help="Analyse exactly this log unit. Repeatable; overrides --max-log-units.",
    )
    run.add_argument(
        "--non-log-unit-id", action="append", dest="non_log_unit_ids", default=[],
        help="Analyse exactly this non-log unit. Repeatable; overrides the non-log limits.",
    )
    run.add_argument(
        "--non-log-chunk", action="append", dest="non_log_chunks", default=[],
        help='Analyse this load-profile chunk, as "<block name>:<chunk index>" (e.g. '
             '"Load Profile With Period 3:5"). Repeatable; overrides the non-log limits.',
    )
    run.add_argument("--max-non-log-units", type=int)
    run.add_argument(
        "--max-non-log-blocks",
        type=int,
        help="Select the first N complete non-log blocks, including all chunks in those blocks.",
    )
    run.add_argument(
        "--log-unit-selection",
        choices=("first", "dl_top"),
        default="first",
        help="first: the first --max-log-units sequences; dl_top: score every sequence with the DL "
        "model and send the --max-log-units most anomalous ones to the RAG/LLM branch.",
    )
    run.add_argument(
        "--dl-preprocess-all-logs",
        action="store_true",
        help="Run DL preprocessing on every log sequence, then limit DL detection to --max-log-units.",
    )
    run.add_argument("--overwrite-artifacts", action="store_true")
    run.add_argument("--no-state-immutability-check", action="store_true")
    run.add_argument("--skip-kb-faiss-load-check", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        options = OrchestratorOptions(
            knowledge_base_root=args.knowledge_base_root,
            jira_data_dir=args.jira_data_dir,
            dl_preprocessing_artifacts=args.dl_preprocessing_artifacts,
            dl_embeddings_file=args.dl_embeddings_file,
            dl_model_path=args.dl_model,
            dl_threshold=args.dl_threshold,
            dl_device=args.dl_device,
            llm_backend=args.llm_backend,
            rag_model=args.rag_model,
            fusion_model=args.fusion_model,
            knowledge_planner_backend=args.knowledge_planner_backend,
            knowledge_planner_model=args.knowledge_planner_model,
            ollama_host=args.ollama_host,
            knowledge_embedding_backend=args.knowledge_embedding_backend,
            knowledge_embedding_model=args.knowledge_embedding_model,
            knowledge_embedding_host=args.knowledge_embedding_host,
            knowledge_embedding_timeout=args.knowledge_embedding_timeout,
            max_phase2_rounds=args.max_phase2_rounds,
            max_tool_retries=args.max_tool_retries,
            command_timeout_seconds=args.command_timeout,
            max_log_units=args.max_log_units,
            max_non_log_units=args.max_non_log_units,
            max_non_log_blocks=args.max_non_log_blocks,
            log_unit_ids=tuple(args.log_unit_ids or ()),
            non_log_unit_ids=tuple(args.non_log_unit_ids or ()),
            non_log_chunks=tuple(args.non_log_chunks or ()),
            dl_preprocess_all_logs=args.dl_preprocess_all_logs,
            log_unit_selection=args.log_unit_selection,
            overwrite_artifacts=args.overwrite_artifacts,
            verify_state_immutability=not args.no_state_immutability_check,
            skip_kb_faiss_load_check=args.skip_kb_faiss_load_check,
        )
        result = run_analysis(
            raw_json_path=args.input_json,
            analysis_id=args.analysis_id,
            output_root=args.output_root,
            options=options,
        )
    except BaseException as exc:
        result = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
        }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"completed", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
