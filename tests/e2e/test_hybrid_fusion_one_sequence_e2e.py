from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any, Sequence


JOURNALS = (
    "artifacts_index.jsonl",
    "events.jsonl",
    "tool_runs.jsonl",
    "errors.jsonl",
)


class E2EFailure(RuntimeError):
    pass


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise E2EFailure(f"Expected a JSON object: {path}")
    return payload


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _json_from_stdout(stdout: str) -> dict[str, Any]:
    text = stdout.strip()
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    for offset, character in reversed(list(enumerate(text))):
        if character != "{":
            continue
        try:
            value = json.loads(text[offset:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    raise E2EFailure(f"Command did not return a JSON object:\n{text[-4000:]}")


def _iteration(state: dict[str, Any], unit_id: str, number: int) -> dict[str, Any]:
    unit = state.get("logs", {}).get(unit_id)
    if not isinstance(unit, dict):
        raise E2EFailure(f"Missing logs[{unit_id!r}]")
    for row in unit.get("iterations", []):
        if int(row.get("iteration") or 0) == number:
            return row
    raise E2EFailure(f"Missing logs[{unit_id!r}].iterations[{number}]")


def _stage(state: dict[str, Any], unit_id: str, iteration: int, route: str) -> dict[str, Any]:
    value: Any = _iteration(state, unit_id, iteration)
    for part in route.split("."):
        if not isinstance(value, dict) or part not in value:
            raise E2EFailure(f"Missing stage {route} for {unit_id} iteration {iteration}")
        value = value[part]
    if not isinstance(value, dict):
        raise E2EFailure(f"Invalid stage object: {route}")
    return value


class HybridFusionE2ERunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.repo = Path(__file__).resolve().parents[2]
        self.python = Path(sys.executable).resolve()
        self.output_root = (self.repo / args.output_root).resolve()
        self.raw_json = (self.repo / args.raw_json).resolve()
        self.knowledge_base = (self.repo / args.knowledge_base_root).resolve()
        self.jira_data = (self.repo / args.jira_data_dir).resolve()
        self.analysis_dir = self.output_root / args.analysis_id
        self.state_path = self.analysis_dir / "shared_memory" / "analysis_state.json"
        self.fusion_memory_root = self.analysis_dir / "fusion_local_memory"
        self.report_path = self.analysis_dir / "e2e" / "hybrid_fusion_one_sequence_e2e_report.json"
        self.report: dict[str, Any] = {
            "status": "running",
            "analysis_id": args.analysis_id,
            "raw_json": str(self.raw_json),
            "selected_sequence": args.analysis_unit_id,
            "rag_model": args.rag_model,
            "fusion_model": args.fusion_model,
            "preprocessing": {},
            "phase1": {"dl": {}, "rag": {}},
            "fusion_calls": [],
            "phase2_rounds": [],
            "decoupling": {},
            "adapter_updates": [],
            "chain": [],
        }

    def command(self, module: str, *arguments: str, timeout: int | None = None) -> str:
        command = [str(self.python), "-m", module, *map(str, arguments)]
        printable = " ".join(command[1:])
        print(f"\n[RUN] {printable}", flush=True)
        environment = dict(os.environ)
        environment.setdefault("PYTHONUTF8", "1")
        completed = subprocess.run(
            command,
            cwd=self.repo,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout or self.args.command_timeout,
            check=False,
        )
        output = completed.stdout or ""
        if output.strip():
            print(output.rstrip(), flush=True)
        if completed.returncode != 0:
            raise E2EFailure(
                f"Command failed with exit code {completed.returncode}: {printable}\n"
                f"{output[-8000:]}"
            )
        return output

    def state(self) -> dict[str, Any]:
        return _read_json(self.state_path)

    def journals(self) -> dict[str, str | None]:
        root = self.analysis_dir / "shared_memory"
        return {
            name: (_hash(root / name) if (root / name).is_file() else None)
            for name in JOURNALS
        }

    def run_decoupled(
        self,
        label: str,
        module: str,
        arguments: Sequence[str],
        *,
        local_journals_only: bool = False,
    ) -> str:
        before_state = _hash(self.state_path)
        before_journals = self.journals()
        output = self.command(module, *arguments)
        after_state = _hash(self.state_path)
        after_journals = self.journals()
        if after_state != before_state:
            raise E2EFailure(f"{label} modified global analysis_state.json directly")
        if local_journals_only and after_journals != before_journals:
            raise E2EFailure(f"{label} modified global journals instead of its local memory")
        self.report["decoupling"].setdefault(label, []).append(
            {
                "analysis_state_before": before_state,
                "analysis_state_after_tool": after_state,
                "direct_global_state_mutation": False,
                "global_journals_changed_by_tool": after_journals != before_journals,
            }
        )
        return output

    def register(
        self,
        *,
        label: str,
        tool_name: str,
        output_ref: Path,
        analysis_unit_id: str | None = None,
        iteration: int | None = None,
        phase: str | None = None,
    ) -> dict[str, Any]:
        if not output_ref.is_file():
            raise E2EFailure(f"Adapter input does not exist: {output_ref}")
        before_state = _hash(self.state_path)
        before_journals = self.journals()
        arguments = [
            "register-tool-result",
            "--analysis-id", self.args.analysis_id,
            "--output-root", str(self.output_root),
            "--tool-name", tool_name,
            "--output-ref", str(output_ref),
            "--status", "success",
        ]
        if analysis_unit_id is not None:
            arguments.extend(("--analysis-unit-id", analysis_unit_id, "--unit-type", "log"))
        if iteration is not None:
            arguments.extend(("--iteration", str(iteration)))
        if phase is not None:
            arguments.extend(("--phase", phase))
        stdout = self.command("meterwatch.memory.adapter", *arguments)
        after_state = _hash(self.state_path)
        after_journals = self.journals()
        if after_state == before_state:
            raise E2EFailure(f"Shared Memory Adapter did not update state after {label}")
        if after_journals != before_journals:
            raise E2EFailure(f"Shared Memory Adapter duplicated journal writes after {label}")
        record = {
            "label": label,
            "tool_name": tool_name,
            "output_ref": str(output_ref.resolve()),
            "analysis_unit_id": analysis_unit_id,
            "iteration": iteration,
            "phase": phase,
            "analysis_state_before": before_state,
            "analysis_state_after_adapter": after_state,
            "adapter_update": True,
        }
        self.report["adapter_updates"].append(record)
        return _json_from_stdout(stdout)

    def validate_state(self, label: str) -> None:
        self.command(
            "meterwatch.memory.analysis_state.tool",
            "validate",
            "--analysis-id", self.args.analysis_id,
            "--output-root", str(self.output_root),
        )
        self.report.setdefault("validators", []).append({"label": label, "status": "PASS"})

    def initialize(self) -> None:
        if self.analysis_dir.exists():
            raise E2EFailure(
                f"Analysis already exists; use a fresh --analysis-id: {self.analysis_dir}"
            )
        for required in (self.raw_json, self.knowledge_base, self.jira_data):
            if not required.exists():
                raise E2EFailure(f"Required input does not exist: {required}")
        self.command(
            "meterwatch.memory.analysis_state.tool",
            "init",
            "--analysis-id", self.args.analysis_id,
            "--output-root", str(self.output_root),
            "--product", "volta",
            "--meter-id", "MTR1030712345671",
            "--meter-type", "MX100",
            "--input-file", str(self.raw_json),
            "--goal", "Validate the complete single-sequence DL, RAG, Fusion and conditional Phase 2 workflow.",
        )
        self.validate_state("initial")
        self.report["chain"].append("Shared Memory init")

    def preprocessing(self) -> None:
        canonical_stdout = self.run_decoupled(
            "Canonical_Event_Builder",
            "meterwatch.ingestion.canonical_events.tool",
            (
                "run", "--input-json", str(self.raw_json),
                "--analysis-id", self.args.analysis_id,
                "--output-root", str(self.output_root),
            ),
        )
        canonical = _json_from_stdout(canonical_stdout)
        canonical_report = self.analysis_dir / "shared" / "canonicalization_report.json"
        self.register(label="canonical", tool_name="Canonical_Event_Builder", output_ref=canonical_report)
        self.report["preprocessing"]["canonical"] = {
            "status": "PASS",
            "output_ref": str(canonical_report.resolve()),
            "event_count": canonical.get("canonical_event_count"),
            "manifest": str((self.analysis_dir / "shared" / "canonical_manifest.json").resolve()),
            "events": str((self.analysis_dir / "shared" / "canonical_events.jsonl").resolve()),
            "occurrences": str((self.analysis_dir / "shared" / "event_occurrences.jsonl").resolve()),
        }
        self.report["chain"].append("Canonical_Event_Builder")

        sequence_stdout = self.run_decoupled(
            "Sequence_Builder",
            "meterwatch.ingestion.sequences.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--output-root", str(self.output_root),
            ),
        )
        sequence = _json_from_stdout(sequence_stdout)
        sequence_report = self.analysis_dir / "shared" / "sequence_build_report.json"
        self.register(label="sequences", tool_name="Sequence_Builder", output_ref=sequence_report)
        state = self.state()
        target = self.args.analysis_unit_id
        if target not in state.get("logs", {}):
            logs = list(state.get("logs", {}))
            if not logs:
                raise E2EFailure("Sequence Builder did not register any log sequence")
            target = logs[0]
            self.args.analysis_unit_id = target
            self.report["selected_sequence"] = target
        units_ref = self.analysis_dir / "shared" / "analysis_units.jsonl"
        selected_line = None
        for raw in units_ref.read_text(encoding="utf-8-sig").splitlines():
            if raw.strip() and json.loads(raw).get("analysis_unit_id") == target:
                selected_line = raw
                break
        if selected_line is None:
            raise E2EFailure(f"Selected sequence is missing from {units_ref}: {target}")
        selection = self.analysis_dir / "dl_selection" / f"analysis_units_{target}.jsonl"
        selection.parent.mkdir(parents=True, exist_ok=True)
        selection.write_text(selected_line + "\n", encoding="utf-8")
        self.report["preprocessing"]["sequences"] = {
            "status": "PASS",
            "output_ref": str(sequence_report.resolve()),
            "analysis_units": str(units_ref.resolve()),
            "sequence_count": sequence.get("sequence_count"),
            "window_size": sequence.get("window_size"),
            "stride": sequence.get("stride"),
            "selected_units_ref": str(selection.resolve()),
        }
        self.report["chain"].append("Sequence_Builder")

        rag_stdout = self.run_decoupled(
            "RAG_Preprocessing",
            "meterwatch.ingestion.rag_preprocessing.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--output-root", str(self.output_root),
                "--raw-json", str(self.raw_json),
            ),
        )
        rag = _json_from_stdout(rag_stdout)
        rag_report = self.analysis_dir / "rag" / "rag_preprocessing_report.json"
        self.register(label="rag_preprocessing", tool_name="RAG_Preprocessing", output_ref=rag_report)
        self.report["preprocessing"]["rag"] = {
            "status": "PASS",
            "output_ref": str(rag_report.resolve()),
            "sequence_views": str((self.analysis_dir / "rag" / "sequence_views.jsonl").resolve()),
            "summary": rag.get("summary"),
        }
        self.report["chain"].append("RAG_Preprocessing")

        dl_stdout = self.run_decoupled(
            "DL_Preprocessing",
            "meterwatch.detection.dl_preprocessing.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--output-root", str(self.output_root),
                "--artifacts-dir", str((self.repo / "models" / "dl_preprocessing").resolve()),
                "--analysis-units-path", str(selection.resolve()),
            ),
        )
        dl = _json_from_stdout(dl_stdout)
        dl_report = self.analysis_dir / "dl" / "dl_preprocessing_report.json"
        self.register(label="dl_preprocessing", tool_name="DL_Preprocessing", output_ref=dl_report)
        if int((dl.get("sequence_alignment") or {}).get("sequence_count") or 0) != 1:
            raise E2EFailure("DL_Preprocessing did not restrict its sequence tensor to one unit")
        self.report["preprocessing"]["dl"] = {
            "status": "PASS",
            "output_ref": str(dl_report.resolve()),
            "sequence_count": 1,
            "tensor_ref": (dl.get("artifacts") or {}).get("sequences"),
        }
        self.report["chain"].append("DL_Preprocessing")

    def run_dl_phase1(self) -> None:
        target = self.args.analysis_unit_id
        self.run_decoupled(
            "DL_Detection",
            "meterwatch.detection.dl_detection.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--output-root", str(self.output_root),
                "--iteration", "1", "--device", self.args.dl_device,
            ),
        )
        report_ref = self.analysis_dir / "dl" / "detection" / "dl_detection_report.json"
        results_ref = self.analysis_dir / "dl" / "detection" / "dl_detection_results.jsonl"
        rows = [json.loads(line) for line in results_ref.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        if len(rows) != 1 or rows[0].get("analysis_unit_id") != target:
            raise E2EFailure(f"DL_Detection must produce exactly one result for {target}")
        self.register(
            label="dl_detection_i1", tool_name="DL_Detection", output_ref=report_ref,
            analysis_unit_id=target, iteration=1, phase="phase1",
        )
        stage = _stage(self.state(), target, 1, "dl")
        if stage.get("status") != "completed":
            raise E2EFailure("DL iteration 1 is not completed")
        result = rows[0]
        self.report["phase1"]["dl"] = {
            "status": "PASS",
            "iteration": 1,
            "output_ref": str(results_ref.resolve()),
            "report_ref": str(report_ref.resolve()),
            "verdict": "anomaly" if (result.get("decision") or {}).get("is_anomaly") else "non_anomaly",
            "confidence": (result.get("decision") or {}).get("confidence"),
            "score": result.get("score"),
            "decision": result.get("decision"),
            "model": result.get("model"),
            "event_indices": result.get("event_indices"),
        }
        self.report["chain"].append("DL1")

    def query_builder(self) -> Path:
        target = self.args.analysis_unit_id
        stdout = self.run_decoupled(
            "Sequence_Query_Builder",
            "meterwatch.knowledge.query_builder.tool",
            (
                "build-one", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", target,
                "--output-root", str(self.output_root),
                "--iteration", "1", "--mode", "independent", "--write-output",
                "--llm-backend", "ollama", "--llm-model", self.args.rag_model,
                "--ollama-host", self.args.ollama_host,
            ),
        )
        payload = _json_from_stdout(stdout)
        output_ref = Path(str(payload.get("_output_path") or "")).resolve()
        self.register(
            label="query_builder_i1", tool_name="Sequence_Query_Builder", output_ref=output_ref,
            analysis_unit_id=target, iteration=1, phase="phase1",
        )
        self.report["phase1"]["rag"]["query_builder"] = {
            "status": "PASS", "output_ref": str(output_ref),
            "question": payload.get("question"), "goal": payload.get("goal"),
            "generation": payload.get("query_generation"),
        }
        self.report["chain"].append("QB1")
        return output_ref

    def knowledge_agent(self, iteration: int, *, recommendation: dict[str, Any] | None = None) -> Path:
        target = self.args.analysis_unit_id
        phase = "phase1" if iteration == 1 else "guided_reanalysis"
        arguments = [
            "run", "--analysis-id", self.args.analysis_id,
            "--analysis-unit-id", target,
            "--analysis-iteration", str(iteration),
            "--analysis-phase", phase,
            "--output-root", str(self.output_root),
            "--knowledge-base-root", str(self.knowledge_base),
            "--jira-data-dir", str(self.jira_data),
            "--planner-backend", "rules",
            "--ollama-host", self.args.ollama_host,
        ]
        if recommendation is not None:
            question = str(recommendation.get("question") or "").strip()
            goal = str(recommendation.get("goal") or "").strip()
            if not question or not goal:
                raise E2EFailure("guided_knowledge_retrieval lacks question or goal")
            arguments.extend(("--question", question, "--goal", goal))
        stdout = self.run_decoupled("Knowledge_Agent", "meterwatch.knowledge.agent.tool", arguments)
        payload = _json_from_stdout(stdout)
        output_ref = Path(str(payload.get("output_file") or "")).resolve()
        self.register(
            label=f"knowledge_agent_i{iteration}", tool_name="Knowledge_Agent",
            output_ref=output_ref, analysis_unit_id=target, iteration=iteration, phase=phase,
        )
        summary = {
            "status": "PASS", "output_ref": str(output_ref),
            "tool_status": payload.get("status"),
            "knowledge_sufficient": payload.get("evidence_sufficient"),
            "knowledge_gaps": (payload.get("final_grade") or {}).get("gaps"),
            "critical_gaps": (payload.get("final_grade") or {}).get("critical_gaps"),
            "selected_evidence_count": len(payload.get("selected_evidence") or []),
            "question": payload.get("question"), "goal": payload.get("goal"),
        }
        if iteration == 1:
            self.report["phase1"]["rag"]["knowledge_agent"] = summary
            self.report["chain"].append("KA1")
        return output_ref

    def detector_input(self, iteration: int) -> Path:
        target = self.args.analysis_unit_id
        stdout = self.run_decoupled(
            "Sequence_Detector_Adapter",
            "meterwatch.detection.sequence_adapter",
            (
                "build-one", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", target,
                "--analysis-iteration", str(iteration),
                "--output-root", str(self.output_root), "--write-output",
            ),
        )
        output_ref = Path(stdout.strip().splitlines()[-1]).resolve()
        payload = _read_json(output_ref)
        if int(payload.get("iteration") or 0) != iteration:
            raise E2EFailure("Sequence Detector Adapter output iteration mismatch")
        return output_ref

    def hybrid_detector(
        self,
        iteration: int,
        *,
        detector_input: Path,
        guidance_ref: Path | None = None,
    ) -> Path:
        target = self.args.analysis_unit_id
        phase = "phase1" if iteration == 1 else "guided_reanalysis"
        arguments = [
            "run", "--analysis-id", self.args.analysis_id,
            "--analysis-unit-id", target,
            "--analysis-iteration", str(iteration),
            "--output-root", str(self.output_root),
            "--detector-input", str(detector_input),
            "--backend", "ollama", "--model", self.args.rag_model,
            "--ollama-host", self.args.ollama_host,
        ]
        if guidance_ref is not None:
            arguments.extend(("--detector-guidance-path", str(guidance_ref)))
        stdout = self.run_decoupled("Hybrid_Detector", "meterwatch.detection.hybrid_detector.tool", arguments)
        output_ref = Path(stdout.strip().splitlines()[-1]).resolve()
        payload = _read_json(output_ref)
        if payload.get("status") != "success":
            raise E2EFailure(f"Hybrid Detector failed: {payload.get('error')}")
        if bool((payload.get("summary") or {}).get("guidance_applied")) != (guidance_ref is not None):
            raise E2EFailure("Hybrid Detector guidance_applied does not match the requested mode")
        self.register(
            label=f"hybrid_detector_i{iteration}", tool_name="Hybrid_Detector",
            output_ref=output_ref, analysis_unit_id=target, iteration=iteration, phase=phase,
        )
        summary = {
            "status": "PASS", "output_ref": str(output_ref),
            "candidate_count": (payload.get("summary") or {}).get("candidate_count"),
            "aggregate_verdict": None,
            "confidence": None,
            "guidance_applied": (payload.get("summary") or {}).get("guidance_applied"),
            "knowledge_output_ref": (payload.get("refs") or {}).get("knowledge_output_path"),
            "detector_input_ref": (payload.get("refs") or {}).get("detector_input_path"),
            "guidance_ref": (payload.get("refs") or {}).get("detector_guidance_path"),
        }
        if iteration == 1:
            self.report["phase1"]["rag"]["hybrid_detector"] = summary
            self.report["chain"].append("D1")
        return output_ref

    def judge(self, iteration: int, detector_output: Path) -> Path:
        target = self.args.analysis_unit_id
        phase = "phase1" if iteration == 1 else "guided_reanalysis"
        stdout = self.run_decoupled(
            "LLM_as_a_Judge",
            "meterwatch.detection.llm_judge.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", target,
                "--analysis-iteration", str(iteration),
                "--output-root", str(self.output_root),
                "--detector-output", str(detector_output),
                "--backend", "ollama", "--model", self.args.rag_model,
                "--ollama-host", self.args.ollama_host,
            ),
        )
        output_ref = Path(stdout.strip().splitlines()[-1]).resolve()
        payload = _read_json(output_ref)
        self.register(
            label=f"llm_as_a_judge_i{iteration}", tool_name="LLM_as_a_Judge",
            output_ref=output_ref, analysis_unit_id=target, iteration=iteration, phase=phase,
        )
        summary = {
            "status": "PASS", "output_ref": str(output_ref),
            "verdict": payload.get("verdict"), "confidence": payload.get("confidence"),
            "detector_output_ref": (payload.get("refs") or {}).get("detector_output_path"),
            "judged_detection_count": len(payload.get("judged_detections") or []),
        }
        if iteration == 1:
            self.report["phase1"]["rag"]["llm_as_a_judge"] = summary
            self.report["chain"].append("J1")
        return output_ref

    def phase1_rag(self) -> None:
        self.query_builder()
        self.knowledge_agent(1)
        detector_input = self.detector_input(1)
        self.report["phase1"]["rag"]["sequence_detector_adapter"] = {
            "status": "PASS", "output_ref": str(detector_input), "shared_memory_stage": None,
        }
        detector = self.hybrid_detector(1, detector_input=detector_input)
        self.judge(1, detector)
        row = _iteration(self.state(), self.args.analysis_unit_id, 1)
        required = {
            "dl": row["dl"],
            "query_builder": row["rag"]["query_builder"],
            "knowledge_agent": row["rag"]["knowledge_agent"],
            "detector": row["rag"]["detector"],
            "llm_as_a_judge": row["rag"]["llm_as_judge"],
        }
        missing = [name for name, stage in required.items() if stage.get("status") != "completed"]
        if missing:
            raise E2EFailure(f"Phase 1 is incomplete: {missing}")
        self.report["phase1"]["status"] = "PASS"

    def fusion(self, iteration: int) -> tuple[dict[str, Any], Path]:
        stdout = self.run_decoupled(
            "Fusion_Agent",
            "meterwatch.fusion.tool",
            (
                "run", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", self.args.analysis_unit_id,
                "--analysis-iteration", str(iteration),
                "--output-root", str(self.output_root),
                "--fusion-memory-root", str(self.fusion_memory_root),
                "--backend", "ollama", "--model", self.args.fusion_model,
                "--ollama-host", self.args.ollama_host,
            ),
            local_journals_only=True,
        )
        run_result = _json_from_stdout(stdout)
        output_ref = Path(str(run_result.get("output_ref") or "")).resolve()
        payload = _read_json(output_ref)
        expected_phase2 = iteration - 1
        if int(payload.get("phase2_iteration") or 0) != expected_phase2:
            raise E2EFailure("Fusion analysis_iteration/phase2_iteration mapping mismatch")
        effective = payload.get("effective_inputs")
        if not isinstance(effective, dict):
            raise E2EFailure("Fusion output lacks effective input provenance")
        self.register(
            label=f"fusion_i{iteration}", tool_name="Fusion_Agent", output_ref=output_ref,
            analysis_unit_id=self.args.analysis_unit_id, iteration=iteration,
            phase="phase1" if iteration == 1 else "guided_reanalysis",
        )
        record = {
            "status": "PASS",
            "analysis_iteration": iteration,
            "phase2_iteration": expected_phase2,
            "output_ref": str(output_ref),
            "effective_inputs": effective,
            "assessment": payload.get("assessment"),
            "trigger_reasons": (payload.get("phase2") or {}).get("trigger_reasons"),
            "phase2_required": (payload.get("phase2") or {}).get("required"),
            "required_action": (payload.get("phase2") or {}).get("required_action"),
            "recommendation": (payload.get("phase2") or {}).get("recommendation"),
            "final_result": payload.get("final_result"),
            "runtime": payload.get("runtime"),
        }
        self.report["fusion_calls"].append(record)
        self.report["chain"].append(f"Fusion{iteration}")
        return payload, output_ref

    def guided_dl(self, iteration: int, fusion_output: Path) -> dict[str, Any]:
        target = self.args.analysis_unit_id
        stdout = self.run_decoupled(
            "Guided_DL_Reanalysis_Adapter",
            "meterwatch.detection.guided_dl_reanalysis",
            (
                "build-one", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", target,
                "--analysis-iteration", str(iteration),
                "--recommendation-path", str(fusion_output),
                "--output-root", str(self.output_root),
            ),
        )
        guided_input = Path(stdout.strip().splitlines()[-1]).resolve()
        guided_payload = _read_json(guided_input)
        if guided_payload.get("model_input", {}).get("shape") != [1, 20, 386]:
            raise E2EFailure("Guided DL input shape is not [1, 20, 386]")
        self.run_decoupled(
            "DL_Detection",
            "meterwatch.detection.dl_detection.tool",
            (
                "run-guided", "--analysis-id", self.args.analysis_id,
                "--analysis-unit-id", target, "--iteration", str(iteration),
                "--guided-input", str(guided_input),
                "--output-root", str(self.output_root), "--device", self.args.dl_device,
            ),
        )
        detection_dir = self.analysis_dir / "dl" / "guided_reanalysis" / target / f"iteration_{iteration}" / "detection"
        report_ref = detection_dir / "dl_detection_report.json"
        results_ref = detection_dir / "dl_detection_results.jsonl"
        self.register(
            label=f"dl_detection_i{iteration}", tool_name="DL_Detection", output_ref=report_ref,
            analysis_unit_id=target, iteration=iteration, phase="guided_reanalysis",
        )
        return {
            "tools": ["Guided_DL_Reanalysis_Adapter", "DL_Detection"],
            "new_outputs": [str(guided_input), str(results_ref.resolve())],
            "shared_memory_routes": [f"logs[{target}].iterations[{iteration}].dl"],
            "guided_input": guided_payload,
        }

    def execute_phase2_action(
        self,
        *,
        iteration: int,
        action: str,
        recommendation: dict[str, Any],
        fusion_output: Path,
    ) -> dict[str, Any]:
        target = self.args.analysis_unit_id
        if action == "guided_dl_reanalysis":
            return self.guided_dl(iteration, fusion_output)

        if action == "guided_knowledge_retrieval":
            knowledge = self.knowledge_agent(iteration, recommendation=recommendation)
            detector_input = self.detector_input(iteration)
            detector = self.hybrid_detector(iteration, detector_input=detector_input)
            judge = self.judge(iteration, detector)
            return {
                "tools": ["Knowledge_Agent", "Sequence_Detector_Adapter", "Hybrid_Detector", "LLM_as_a_Judge"],
                "new_outputs": [str(knowledge), str(detector_input), str(detector), str(judge)],
                "shared_memory_routes": [
                    f"logs[{target}].iterations[{iteration}].rag.knowledge_agent",
                    f"logs[{target}].iterations[{iteration}].rag.detector",
                    f"logs[{target}].iterations[{iteration}].rag.llm_as_judge",
                ],
            }

        if action == "guided_hybrid_detection":
            detector_input = self.detector_input(iteration)
            detector = self.hybrid_detector(
                iteration, detector_input=detector_input, guidance_ref=fusion_output
            )
            judge = self.judge(iteration, detector)
            detector_payload = _read_json(detector)
            if not (detector_payload.get("summary") or {}).get("guidance_applied"):
                raise E2EFailure("Fusion detector guidance was not applied")
            return {
                "tools": ["Sequence_Detector_Adapter", "Hybrid_Detector", "LLM_as_a_Judge"],
                "new_outputs": [str(detector_input), str(detector), str(judge)],
                "shared_memory_routes": [
                    f"logs[{target}].iterations[{iteration}].rag.detector",
                    f"logs[{target}].iterations[{iteration}].rag.llm_as_judge",
                ],
                "detector_guidance_ref": str(fusion_output),
            }
        raise E2EFailure(f"Unsupported Fusion action: {action!r}")

    def fusion_workflow(self) -> None:
        payload, output_ref = self.fusion(1)
        current_iteration = 1
        while bool((payload.get("phase2") or {}).get("required")):
            if current_iteration >= 4:
                raise E2EFailure("Fusion requested a fourth Phase 2 action")
            phase2 = payload["phase2"]
            action = str(phase2.get("required_action") or "")
            recommendation = phase2.get("recommendation")
            if action not in {
                "guided_knowledge_retrieval", "guided_hybrid_detection", "guided_dl_reanalysis"
            } or not isinstance(recommendation, dict):
                raise E2EFailure("Fusion returned an invalid Phase 2 action contract")
            next_iteration = current_iteration + 1
            action_result = self.execute_phase2_action(
                iteration=next_iteration,
                action=action,
                recommendation=recommendation,
                fusion_output=output_ref,
            )
            self.report["chain"].append(action)
            next_payload, next_output_ref = self.fusion(next_iteration)
            self.report["phase2_rounds"].append(
                {
                    "round": next_iteration - 1,
                    "analysis_iteration": next_iteration,
                    "phase2_iteration": next_iteration - 1,
                    "required_action": action,
                    "recommendation": recommendation,
                    "executed_subworkflow": action_result,
                    "effective_view": next_payload.get("effective_inputs"),
                    "next_fusion_decision": {
                        "phase2_required": (next_payload.get("phase2") or {}).get("required"),
                        "required_action": (next_payload.get("phase2") or {}).get("required_action"),
                        "final_result": next_payload.get("final_result"),
                    },
                }
            )
            current_iteration = next_iteration
            payload, output_ref = next_payload, next_output_ref

        final = payload.get("final_result")
        if not isinstance(final, dict):
            raise E2EFailure("Fusion terminated without final_result")
        if final.get("label") not in {"anomaly", "non_anomaly", "needs_review"}:
            raise E2EFailure(f"Invalid final label: {final.get('label')!r}")
        stored = self.state().get("logs", {}).get(self.args.analysis_unit_id, {}).get("final_result")
        if not isinstance(stored, dict) or stored.get("status") != "completed":
            raise E2EFailure("Shared Memory logs[seq].final_result is missing")
        self.report["final_result"] = {
            **final,
            "number_of_phase2_rounds": len(self.report["phase2_rounds"]),
            "stored_at": f"logs[{self.args.analysis_unit_id}].final_result",
            "result_ref": stored.get("result_ref"),
        }
        self.report["chain"].append("final_result")

    def final_validation(self) -> None:
        self.validate_state("final")
        state = self.state()
        target = self.args.analysis_unit_id
        completed_dl_units = {
            unit_id
            for unit_id, unit in state.get("logs", {}).items()
            if any((row.get("dl") or {}).get("status") == "completed" for row in unit.get("iterations", []))
        }
        completed_rag_units = {
            unit_id
            for unit_id, unit in state.get("logs", {}).items()
            if any(
                any((row.get("rag", {}).get(name) or {}).get("status") == "completed" for name in (
                    "query_builder", "knowledge_agent", "detector", "llm_as_judge"
                ))
                for row in unit.get("iterations", [])
            )
        }
        if completed_dl_units != {target} or completed_rag_units != {target}:
            raise E2EFailure(
                f"Costly workflow escaped target sequence: DL={completed_dl_units}, RAG={completed_rag_units}"
            )
        for unit_id, unit in state.get("non_logs", {}).items():
            for row in unit.get("iterations", []):
                if "dl" in row:
                    raise E2EFailure(f"Forbidden DL branch under non_logs[{unit_id}]")

        local = self.fusion_memory_root / self.args.analysis_id / target
        memory_files = {}
        for name in ("analysis_state_seq.json", *JOURNALS):
            path = local / name
            if not path.is_file():
                raise E2EFailure(f"Missing Fusion local memory file: {path}")
            memory_files[name] = {
                "status": "PASS",
                "path": str(path.resolve()),
                "line_count": len(path.read_text(encoding="utf-8-sig").splitlines()) if path.suffix == ".jsonl" else None,
            }
        memory = _read_json(local / "analysis_state_seq.json")
        history = (memory.get("phase2") or {}).get("iterations") or []
        if len(history) != len(self.report["fusion_calls"]):
            raise E2EFailure("Fusion local history does not preserve every Fusion call")
        self.report["fusion_memory"] = {
            "root": str(local.resolve()),
            "files": memory_files,
            "history_preserved": True,
            "history_count": len(history),
        }
        self.report["scope_validation"] = {
            "selected_sequence_only": True,
            "completed_dl_units": sorted(completed_dl_units),
            "completed_rag_units": sorted(completed_rag_units),
            "non_log_workflow_executed": False,
            "shared_memory_schema_version": state.get("schema_version"),
        }
        self.report["status"] = "PASS"

    def write_report(self) -> None:
        if not self.analysis_dir.exists():
            return
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.report_path.with_suffix(".json.tmp")
        temporary.write_text(
            json.dumps(self.report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.report_path)

    def run(self) -> None:
        try:
            self.initialize()
            self.preprocessing()
            self.run_dl_phase1()
            self.phase1_rag()
            self.fusion_workflow()
            self.final_validation()
        except BaseException as exc:
            self.report["status"] = "FAIL"
            self.report["error"] = {
                "type": type(exc).__name__,
                "message": str(exc),
                "traceback": traceback.format_exc(),
            }
            raise
        finally:
            self.write_report()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the complete DL + RAG + Fusion workflow for exactly one log sequence."
    )
    parser.add_argument("--analysis-id", default="hybrid_fusion_e2e_seq_001")
    parser.add_argument("--analysis-unit-id", default="seq_00000")
    parser.add_argument("--raw-json", default="data/raw/MTR1030712345671_MX100_VOLTA 1.json")
    parser.add_argument("--output-root", default="data/processed")
    parser.add_argument("--knowledge-base-root", default="knowledge_base_local_test")
    parser.add_argument("--jira-data-dir", default="data/jira_data")
    parser.add_argument("--ollama-host", default="http://localhost:11434")
    parser.add_argument("--rag-model", default="qwen3:4b-instruct")
    parser.add_argument("--fusion-model", default="qwen3:8b")
    parser.add_argument("--dl-device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--command-timeout", type=int, default=900)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    runner = HybridFusionE2ERunner(build_parser().parse_args(argv))
    try:
        runner.run()
    except BaseException as exc:
        print(f"\nE2E FAIL: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        if runner.report_path.is_file():
            print(f"Partial report: {runner.report_path}", file=sys.stderr, flush=True)
        return 1
    print(f"\nE2E PASS: {runner.report_path}", flush=True)
    print(json.dumps(runner.report, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
