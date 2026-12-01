from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.store import (
    load_raw_state_payload,
    safe_analysis_id,
    state_path,
)
from meterwatch.knowledge.kb.build import build_rebuild_knowledge_base
from meterwatch.knowledge.kb.status import check_knowledge_base_status
from meterwatch.reporting.report import generate_report
from meterwatch.memory.adapter import SharedMemoryAdapter

from meterwatch.paths import PACKAGE_ROOT

from .models import NormalizedInput, OrchestratorOptions, ToolArtifact


class ToolExecutionError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        operation: str,
        command: Sequence[str] | None = None,
        output: str | None = None,
    ) -> None:
        super().__init__(message)
        self.operation = operation
        self.command = list(command or [])
        self.output = output or ""


class ToolStateMutationError(ToolExecutionError):
    pass


def _read_json(path: str | Path) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Expected tool artifact not found: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid tool artifact JSON {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Tool artifact must contain a JSON object: {source}")
    return payload


def _json_from_stdout(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    try:
        payload = json.loads(text)
        if isinstance(payload, dict):
            return payload
    except json.JSONDecodeError:
        pass
    for offset in range(len(text) - 1, -1, -1):
        if text[offset] != "{":
            continue
        try:
            payload = json.loads(text[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Tool stdout does not contain a JSON object: {text[-4000:]}")


def _path_from_last_line(stdout: str) -> Path:
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("Tool stdout does not contain an artifact path")
    path = Path(lines[-1]).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Tool-reported artifact does not exist: {path}")
    return path


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reset_fusion_memory_unit(path: Path) -> None:
    if not path.exists():
        return
    shutil.rmtree(path, ignore_errors=True)
    if path.exists():
        state_file = path / "analysis_state_seq.json"
        try:
            state_file.unlink(missing_ok=True)
        except OSError:
            pass


class DefaultToolRuntime:
    """Execute existing tools and route their artifacts through SharedMemoryAdapter."""

    def __init__(
        self,
        *,
        analysis_id: str,
        output_root: str | Path,
        options: OrchestratorOptions,
        process_runner: Callable[..., Any] | None = None,
    ) -> None:
        self.analysis_id = analysis_id
        self.output_root = Path(output_root).expanduser().resolve()
        self.options = options
        self.repo_root = Path.cwd()
        self.python = Path(sys.executable).resolve()
        self.analysis_dir = self.output_root / analysis_id
        self.state_file = state_path(self.output_root, analysis_id)
        self.adapter = SharedMemoryAdapter(self.output_root)
        self._process_runner = process_runner or subprocess.run

    def initialize(
        self,
        *,
        normalized: NormalizedInput,
        input_mode: str,
        start_time: str | None,
        end_time: str | None,
    ) -> None:
        request_options = {
            "input_mode": input_mode,
            "identifier_kind": normalized.identifier_kind,
            "normalized_input_path": str(normalized.normalized_path),
            "source_input_path": str(normalized.source_path),
            "orchestrator": {
                "max_phase2_rounds": self.options.max_phase2_rounds,
                "max_log_units": self.options.max_log_units,
                "max_non_log_units": self.options.max_non_log_units,
                "max_non_log_blocks": self.options.max_non_log_blocks,
                "dl_preprocess_all_logs": self.options.dl_preprocess_all_logs,
            },
        }
        if normalized.technical_input_id:
            request_options["technical_input_id"] = normalized.technical_input_id
        create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.output_root,
            product=normalized.product,
            meter_id=normalized.meter_id,
            meter_ids=[normalized.meter_id] if normalized.meter_id else [],
            meter_type=normalized.meter_type,
            start_date=start_time,
            end_date=end_time,
            raw_input_files=[str(normalized.normalized_path)],
            user_goal=self.options.goal,
            options=request_options,
            overwrite=self.options.overwrite_artifacts,
        )

    def load_state(self) -> dict[str, Any]:
        return load_raw_state_payload(self.state_file)

    def state_digest(self) -> str | None:
        return _sha256(self.state_file)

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
    ) -> None:
        if artifact.output_ref is None:
            raise ValueError(f"{artifact.operation} did not produce an output_ref")
        status = str(artifact.payload.get("status") or "success")
        self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name=tool_name,
            output_ref=artifact.output_ref,
            status=status,
            analysis_unit_id=unit_id,
            unit_type=unit_type,
            iteration=iteration,
            phase=phase,
            metadata=metadata,
        )

    def mark_unit_failed(
        self, *, unit_type: str, unit_id: str, iteration: int | None = None
    ) -> None:
        self.adapter.set_unit_status(
            analysis_id=self.analysis_id,
            unit_type=unit_type,
            analysis_unit_id=unit_id,
            status="failed",
            iteration=iteration,
        )

    def record_error(
        self,
        *,
        source: str,
        message: str,
        fatal: bool,
        unit_type: str | None = None,
        unit_id: str | None = None,
        iteration: int | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        self.adapter.record_error(
            analysis_id=self.analysis_id,
            source=source,
            message=message,
            fatal=fatal,
            unit_type=unit_type,
            analysis_unit_id=unit_id,
            iteration=iteration,
            details=details,
        )

    def finalize(self, status: str) -> None:
        self.adapter.finalize_analysis(
            analysis_id=self.analysis_id,
            status=status,
        )

    def execute(self, operation: str, **kwargs: Any) -> ToolArtifact:
        handler = getattr(self, f"_execute_{operation}", None)
        if handler is None:
            raise ValueError(f"Unsupported orchestrator operation: {operation}")
        return handler(**kwargs)

    def _run_module(
        self,
        operation: str,
        module: str,
        arguments: Sequence[str],
    ) -> str:
        command = [str(self.python), "-m", module, *map(str, arguments)]
        before = self.state_digest()
        environment = dict(os.environ)
        environment.setdefault("PYTHONUTF8", "1")
        # Tools work on small matrices: single-threaded BLAS/OpenMP keeps the
        # memory footprint low (OpenBLAS reserves a buffer per thread).
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            environment.setdefault(variable, "1")
        src_dir = str(PACKAGE_ROOT.parent)
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = src_dir + (os.pathsep + existing if existing else "")
        attempts = self.options.max_tool_retries + 1
        last_output = ""
        execution_error: ToolExecutionError | None = None
        for attempt in range(1, attempts + 1):
            try:
                completed = self._process_runner(
                    command,
                    cwd=self.repo_root,
                    env=environment,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.options.command_timeout_seconds,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                if attempt < attempts:
                    continue
                execution_error = ToolExecutionError(
                    f"{operation} timed out after {self.options.command_timeout_seconds}s",
                    operation=operation,
                    command=command,
                    output=str(exc.stdout or ""),
                )
                execution_error.__cause__ = exc
                last_output = str(exc.stdout or "")
                break
            last_output = str(completed.stdout or "")
            if int(completed.returncode) == 0:
                break
            if attempt == attempts:
                execution_error = ToolExecutionError(
                    f"{operation} failed with exit code {completed.returncode}: "
                    f"{last_output[-4000:]}",
                    operation=operation,
                    command=command,
                    output=last_output,
                )
                break
        after = self.state_digest()
        if (
            self.options.verify_state_immutability
            and before is not None
            and after != before
        ):
            raise ToolStateMutationError(
                f"{operation} modified analysis_state.json directly",
                operation=operation,
                command=command,
                output=last_output,
            )
        if execution_error is not None:
            raise execution_error
        return last_output

    def _overwrite_arg(self) -> list[str]:
        return ["--overwrite"] if self.options.overwrite_artifacts else []

    def _backend_args(self, *, model: str | None, model_flag: str = "--model") -> list[str]:
        args = ["--backend", self.options.llm_backend]
        if model:
            args.extend((model_flag, model))
        args.extend(("--ollama-host", self.options.ollama_host))
        return args

    def _execute_kb_check(self, *, product: str) -> ToolArtifact:
        payload = check_knowledge_base_status(
            knowledge_base_root=self.options.knowledge_base_root,
            products=[product.lower()],
            verify_faiss=not self.options.skip_kb_faiss_load_check,
        )
        return ToolArtifact(operation="kb_check", payload=payload)

    def _execute_kb_build(self, *, product: str) -> ToolArtifact:
        payload = build_rebuild_knowledge_base(
            knowledge_base_root=self.options.knowledge_base_root,
            products=[product.lower()],
            mode="auto",
            embedding_backend=self.options.knowledge_embedding_backend,
            embedding_model=self.options.knowledge_embedding_model,
            ollama_host=self.options.knowledge_embedding_host,
            embedding_timeout=self.options.knowledge_embedding_timeout,
            verify_existing_faiss=not self.options.skip_kb_faiss_load_check,
            continue_on_error=False,
        )
        return ToolArtifact(operation="kb_build", payload=payload)

    def _execute_canonical(self, *, input_json: Path) -> ToolArtifact:
        arguments = [
            "run", "--input-json", str(input_json),
            "--analysis-id", self.analysis_id,
            "--output-root", str(self.output_root),
            *self._overwrite_arg(),
        ]
        self._run_module("canonical", "meterwatch.ingestion.canonical_events.tool", arguments)
        output = self.analysis_dir / "shared" / "canonicalization_report.json"
        return ToolArtifact("canonical", _read_json(output), output)

    def _execute_sequence_builder(self) -> ToolArtifact:
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--output-root", str(self.output_root),
            *self._overwrite_arg(),
        ]
        self._run_module("sequence_builder", "meterwatch.ingestion.sequences.tool", arguments)
        output = self.analysis_dir / "shared" / "sequence_build_report.json"
        return ToolArtifact("sequence_builder", _read_json(output), output)

    def _execute_rag_preprocessing(self, *, input_json: Path) -> ToolArtifact:
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--output-root", str(self.output_root),
            "--raw-json", str(input_json),
            *self._overwrite_arg(),
        ]
        self._run_module("rag_preprocessing", "meterwatch.ingestion.rag_preprocessing.tool", arguments)
        output = self.analysis_dir / "rag" / "rag_preprocessing_report.json"
        return ToolArtifact("rag_preprocessing", _read_json(output), output)

    def _execute_auxiliary_adapter(
        self,
        *,
        blocks_dir: Path,
        processing_identifier: str,
        product: str,
        meter_type: str,
    ) -> ToolArtifact:
        arguments = [
            "--analysis-id", self.analysis_id,
            "--meter-id", processing_identifier,
            "--product", product,
            "--meter-type", meter_type,
            "--auxiliary-dir", str(blocks_dir),
            "--output-root", str(self.output_root),
            *self._overwrite_arg(),
        ]
        stdout = self._run_module(
            "auxiliary_adapter", "meterwatch.detection.auxiliary_adapter", arguments
        )
        output = _path_from_last_line(stdout)
        return ToolArtifact(
            "auxiliary_adapter", {"status": "success", "output_ref": str(output)}, output
        )

    def _selection_path(self, unit_ids: Sequence[str]) -> Path:
        source = self.analysis_dir / "shared" / "analysis_units.jsonl"
        wanted = set(unit_ids)
        selected: list[str] = []
        for raw in source.read_text(encoding="utf-8-sig").splitlines():
            if not raw.strip():
                continue
            payload = json.loads(raw)
            if payload.get("analysis_unit_id") in wanted:
                selected.append(json.dumps(payload, ensure_ascii=False))
        found = {json.loads(raw)["analysis_unit_id"] for raw in selected}
        missing = sorted(wanted - found)
        if missing:
            raise KeyError(f"DL selection is missing analysis units: {missing}")
        output = self.analysis_dir / "orchestrator" / "selected_analysis_units.jsonl"
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".jsonl.tmp")
        temporary.write_text("\n".join(selected) + "\n", encoding="utf-8")
        os.replace(temporary, output)
        return output

    def _execute_dl_preprocessing(self, *, unit_ids: Sequence[str] | None = None) -> ToolArtifact:
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--output-root", str(self.output_root),
            "--artifacts-dir", str(Path(self.options.dl_preprocessing_artifacts).expanduser()),
            *self._overwrite_arg(),
        ]
        embeddings = self.options.dl_embeddings_file
        if embeddings is None:
            candidate = Path(self.options.dl_preprocessing_artifacts).expanduser() / "event_embeddings.csv"
            embeddings = candidate if candidate.is_file() else None
        if embeddings is not None:
            arguments.extend(("--embeddings-file", str(Path(embeddings).expanduser())))
        if unit_ids is not None:
            selection = self._selection_path(unit_ids)
            arguments.extend(("--analysis-units-path", str(selection)))
        self._run_module("dl_preprocessing", "meterwatch.detection.dl_preprocessing.tool", arguments)
        output = self.analysis_dir / "dl" / "dl_preprocessing_report.json"
        return ToolArtifact("dl_preprocessing", _read_json(output), output)

    def _dl_threshold_args(self) -> list[str]:
        """``--threshold-value`` from the options or the model's calibrated manifest."""
        value = self.options.dl_threshold
        if value is None:
            manifest = Path(self.options.dl_model_path).expanduser().parent / "manifest.json"
            try:
                value = json.loads(manifest.read_text(encoding="utf-8"))["decision_threshold"]["value"]
            except (OSError, ValueError, KeyError, TypeError):
                return []  # no calibration: per-meter percentile (historical behaviour)
        return ["--threshold-value", repr(float(value))]

    def _execute_dl_detection(self, *, unit_ids: Sequence[str] | None = None) -> ToolArtifact:
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--output-root", str(self.output_root),
            "--model", str(Path(self.options.dl_model_path).expanduser()),
            "--device", self.options.dl_device,
            "--iteration", "1",
            *self._dl_threshold_args(),
            *self._overwrite_arg(),
        ]
        for unit_id in unit_ids or []:
            arguments.extend(("--analysis-unit-id", str(unit_id)))
        self._run_module("dl_detection", "meterwatch.detection.dl_detection.tool", arguments)
        output = self.analysis_dir / "dl" / "detection" / "dl_detection_report.json"
        return ToolArtifact("dl_detection", _read_json(output), output)

    def _execute_query_builder(self, *, unit_id: str) -> ToolArtifact:
        arguments = [
            "build-one", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--output-root", str(self.output_root),
            "--iteration", "1", "--mode", "independent", "--write-output",
            "--llm-backend", self.options.llm_backend,
            "--ollama-host", self.options.ollama_host,
        ]
        if self.options.rag_model:
            arguments.extend(("--llm-model", self.options.rag_model))
        arguments.extend(self._overwrite_arg())
        stdout = self._run_module("query_builder", "meterwatch.knowledge.query_builder.tool", arguments)
        payload = _json_from_stdout(stdout)
        output = Path(str(payload.get("_output_path") or "")).expanduser().resolve()
        if not output.is_file():
            raise FileNotFoundError(f"Query Builder output not found: {output}")
        return ToolArtifact("query_builder", payload, output)

    def _execute_knowledge_agent(
        self,
        *,
        unit_id: str,
        unit_type: str,
        iteration: int,
        recommendation: Mapping[str, Any] | None = None,
    ) -> ToolArtifact:
        phase = "phase1" if iteration == 1 else "guided_reanalysis"
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--analysis-phase", phase,
            "--output-root", str(self.output_root),
            "--knowledge-base-root", str(self.options.knowledge_base_root),
            "--jira-data-dir", str(self.options.jira_data_dir),
            "--planner-backend", self.options.knowledge_planner_backend,
            "--ollama-host", self.options.ollama_host,
        ]
        if self.options.knowledge_planner_model:
            arguments.extend(("--planner-model", self.options.knowledge_planner_model))
        if recommendation is not None:
            question = str(recommendation.get("question") or "").strip()
            goal = str(recommendation.get("goal") or "").strip()
            if not question or not goal:
                raise ValueError(
                    "guided_knowledge_retrieval recommendation requires question and goal"
                )
            arguments.extend(("--question", question, "--goal", goal))
        if self.options.overwrite_artifacts:
            arguments.append("--overwrite-agent-output")
        stdout = self._run_module("knowledge_agent", "meterwatch.knowledge.agent.tool", arguments)
        payload = _json_from_stdout(stdout)
        output = Path(str(payload.get("output_file") or "")).expanduser().resolve()
        if not output.is_file():
            raise FileNotFoundError(f"Knowledge Agent output not found: {output}")
        return ToolArtifact("knowledge_agent", payload, output)

    def _execute_sequence_detector_adapter(
        self, *, unit_id: str, iteration: int
    ) -> ToolArtifact:
        arguments = [
            "build-one", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--output-root", str(self.output_root), "--write-output",
            *self._overwrite_arg(),
        ]
        stdout = self._run_module(
            "sequence_detector_adapter", "meterwatch.detection.sequence_adapter", arguments
        )
        output = _path_from_last_line(stdout)
        return ToolArtifact("sequence_detector_adapter", _read_json(output), output)

    def _execute_hybrid_detector(
        self,
        *,
        unit_id: str,
        unit_type: str,
        iteration: int,
        detector_input: Path,
        guidance_ref: Path | None = None,
    ) -> ToolArtifact:
        module = "meterwatch.detection.hybrid_detector.tool" if unit_type == "log" else "meterwatch.detection.hybrid_detector_aux.tool"
        operation = "hybrid_detector" if unit_type == "log" else "hybrid_detector_aux"
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--output-root", str(self.output_root),
            "--detector-input", str(detector_input),
            *self._backend_args(model=self.options.rag_model),
        ]
        if guidance_ref is not None:
            if unit_type != "log":
                raise ValueError("Detector guidance is only supported for log units")
            arguments.extend(("--detector-guidance-path", str(guidance_ref)))
        arguments.extend(self._overwrite_arg())
        stdout = self._run_module(operation, module, arguments)
        output = _path_from_last_line(stdout)
        return ToolArtifact(operation, _read_json(output), output)

    def _execute_judge(
        self,
        *,
        unit_id: str,
        unit_type: str,
        iteration: int,
        detector_output: Path,
    ) -> ToolArtifact:
        module = "meterwatch.detection.llm_judge.tool" if unit_type == "log" else "meterwatch.detection.llm_judge_aux.tool"
        operation = "judge" if unit_type == "log" else "judge_aux"
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--output-root", str(self.output_root),
            "--detector-output", str(detector_output),
            *self._backend_args(model=self.options.rag_model),
            *self._overwrite_arg(),
        ]
        stdout = self._run_module(operation, module, arguments)
        output = _path_from_last_line(stdout)
        return ToolArtifact(operation, _read_json(output), output)

    def _execute_fusion(self, *, unit_id: str, iteration: int) -> ToolArtifact:
        memory_root = self.analysis_dir / "fusion_local_memory"
        if self.options.overwrite_artifacts and iteration == 1:
            _reset_fusion_memory_unit(
                memory_root / safe_analysis_id(self.analysis_id) / safe_analysis_id(unit_id)
            )
        arguments = [
            "run", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--output-root", str(self.output_root),
            "--fusion-memory-root", str(memory_root),
            *self._backend_args(model=self.options.fusion_model),
            *self._overwrite_arg(),
        ]
        stdout = self._run_module("fusion", "meterwatch.fusion.tool", arguments)
        result = _json_from_stdout(stdout)
        output = Path(str(result.get("output_ref") or "")).expanduser().resolve()
        payload = _read_json(output)
        return ToolArtifact("fusion", payload, output)

    def _execute_guided_dl_input(
        self, *, unit_id: str, iteration: int, fusion_output: Path
    ) -> ToolArtifact:
        arguments = [
            "build-one", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--analysis-iteration", str(iteration),
            "--recommendation-path", str(fusion_output),
            "--output-root", str(self.output_root),
            *self._overwrite_arg(),
        ]
        stdout = self._run_module(
            "guided_dl_input", "meterwatch.detection.guided_dl_reanalysis", arguments
        )
        output = _path_from_last_line(stdout)
        return ToolArtifact("guided_dl_input", _read_json(output), output)

    def _execute_guided_dl_detection(
        self, *, unit_id: str, iteration: int, guided_input: Path
    ) -> ToolArtifact:
        arguments = [
            "run-guided", "--analysis-id", self.analysis_id,
            "--analysis-unit-id", unit_id,
            "--iteration", str(iteration),
            "--guided-input", str(guided_input),
            "--output-root", str(self.output_root),
            "--model", str(Path(self.options.dl_model_path).expanduser()),
            "--device", self.options.dl_device,
            *self._overwrite_arg(),
        ]
        self._run_module("guided_dl_detection", "meterwatch.detection.dl_detection.tool", arguments)
        output = (
            self.analysis_dir / "dl" / "guided_reanalysis" / unit_id
            / f"iteration_{iteration}" / "detection" / "dl_detection_report.json"
        )
        return ToolArtifact("guided_dl_detection", _read_json(output), output)

    def _execute_display_results(self) -> ToolArtifact:
        before = self.state_digest()
        payload = generate_report(
            analysis_id=self.analysis_id,
            output_root=self.output_root,
        )
        after = self.state_digest()
        if self.options.verify_state_immutability and before != after:
            raise ToolStateMutationError(
                "display_results modified analysis_state.json",
                operation="display_results",
            )
        output = Path(payload["report_path"]).expanduser().resolve()
        return ToolArtifact("display_results", dict(payload), output)
