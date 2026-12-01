from __future__ import annotations

import functools
import hashlib
import inspect
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .models import ArtifactRecord, ErrorRecord, EventRecord, ToolRunRecord, utc_now
from .store import append_journal_records, state_path


def _stable_id(*parts: Any, prefix: str, length: int = 16) -> str:
    text = "\n".join(str(part or "") for part in parts)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{digest}"


def _artifact_kind(tool_name: str) -> str:
    key = "".join(ch for ch in str(tool_name).lower() if ch.isalnum())
    return {
        "sequencequerybuilder": "sequence_query_request",
        "auxiliarydetectoradapter": "auxiliary_detector_input",
        "searchfaiss": "faiss_search",
        "searchjira": "jira_search",
        "expandevidencecontext": "context_expansion",
        "rerankevidence": "evidence_rerank",
        "knowledgeagent": "knowledge_agent_result",
        "hybriddetector": "hybrid_detector_result",
        "llmasajudge": "llm_judge_result",
    }.get(key, key or "tool_output")


def _run_status(payload_status: Any) -> str:
    value = str(payload_status or "success").strip().lower()
    if value in {"failed", "error"}:
        return "failed"
    if value in {"skipped", "unavailable"}:
        return "skipped"
    return "success"


def _unit_type_from_id(analysis_unit_id: str | None) -> str | None:
    value = str(analysis_unit_id or "")
    if value.startswith("seq_"):
        return "log"
    if value.startswith("aux_"):
        return "non_log"
    return None


def _json_safe_input(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        output: dict[str, Any] = {}
        for key, item in list(value.items())[:24]:
            converted = _json_safe_input(item)
            if converted is not None:
                output[str(key)] = converted
        return output
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        output = []
        for item in list(value)[:24]:
            converted = _json_safe_input(item)
            if converted is not None:
                output.append(converted)
        return output
    return None


@dataclass(frozen=True)
class JournalArtifact:
    path: str | Path
    kind: str | None = None
    status: str = "success"
    metadata: Mapping[str, Any] | None = None
    analysis_unit_id: str | None = None
    unit_type: str | None = None
    iteration: int | None = None


class ExternalToolJournal:
    """Append external Shared Memory journals without reading or mutating state JSON."""

    def __init__(
        self,
        *,
        output_root: str | Path,
        analysis_id: str,
        tool_name: str,
        analysis_unit_id: str | None = None,
        unit_type: str | None = None,
        iteration: int | None = None,
    ) -> None:
        if unit_type not in {None, "log", "non_log"}:
            raise ValueError("unit_type must be 'log', 'non_log' or None")
        self.analysis_id = str(analysis_id)
        self.tool_name = str(tool_name)
        self.analysis_unit_id = str(analysis_unit_id) if analysis_unit_id else None
        self.unit_type = unit_type
        self.iteration = int(iteration) if iteration is not None else None
        self.state_file = state_path(output_root, self.analysis_id)
        self.enabled = self.state_file.is_file()
        self.run_id: str | None = None
        self.started_at: str | None = None
        self.metadata: dict[str, Any] = {}
        self.artifact_ids: list[str] = []
        self.completed = False

    def start(
        self,
        *,
        inputs: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        self.started_at = utc_now()
        self.metadata = dict(_json_safe_input(metadata or {}) or {})
        self.run_id = _stable_id(
            self.analysis_id,
            self.tool_name,
            self.analysis_unit_id,
            self.iteration,
            self.started_at,
            prefix="run",
        )
        record = ToolRunRecord(
            record_type="started",
            run_id=self.run_id,
            tool_name=self.tool_name,
            status="running",
            created_at=self.started_at,
            started_at=self.started_at,
            unit_type=self.unit_type,
            analysis_unit_id=self.analysis_unit_id,
            iteration=self.iteration,
            inputs=dict(_json_safe_input(inputs or {}) or {}),
            metadata=self.metadata,
        )
        event = EventRecord(
            event_id=_stable_id(self.analysis_id, self.run_id, "started", prefix="event"),
            event_type="tool_run_started",
            source=self.tool_name,
            unit_type=self.unit_type,
            analysis_unit_id=self.analysis_unit_id,
            iteration=self.iteration,
            payload={"run_id": self.run_id},
        )
        append_journal_records(self.state_file, "tool_runs", [record.model_dump(mode="json")])
        append_journal_records(self.state_file, "events", [event.model_dump(mode="json")])
        return self.run_id

    def artifact(
        self,
        path: str | Path,
        *,
        kind: str | None = None,
        status: str = "success",
        metadata: Mapping[str, Any] | None = None,
        analysis_unit_id: str | None = None,
        unit_type: str | None = None,
        iteration: int | None = None,
    ) -> str | None:
        if not self.enabled:
            return None
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Tool artifact not found: {source}")
        effective_unit_type = unit_type if unit_type is not None else self.unit_type
        if effective_unit_type not in {None, "log", "non_log"}:
            raise ValueError("unit_type must be 'log', 'non_log' or None")
        effective_unit_id = analysis_unit_id or self.analysis_unit_id
        effective_iteration = int(iteration) if iteration is not None else self.iteration
        artifact_id = _stable_id(
            self.tool_name,
            effective_unit_type,
            effective_unit_id,
            effective_iteration,
            source,
            source.stat().st_mtime_ns,
            prefix="artifact",
        )
        artifact = ArtifactRecord(
            artifact_id=artifact_id,
            tool_name=self.tool_name,
            kind=kind or _artifact_kind(self.tool_name),
            path=str(source),
            unit_type=effective_unit_type,
            analysis_unit_id=effective_unit_id,
            iteration=effective_iteration,
            metadata={
                **dict(_json_safe_input(metadata or {}) or {}),
                "payload_status": status,
            },
        )
        event = EventRecord(
            event_id=_stable_id(self.analysis_id, artifact_id, "tool_output", prefix="event"),
            event_type="tool_output_registered",
            source=self.tool_name,
            unit_type=effective_unit_type,
            analysis_unit_id=effective_unit_id,
            iteration=effective_iteration,
            payload={"artifact_id": artifact_id, "path": str(source), "status": status},
        )
        append_journal_records(self.state_file, "artifacts", [artifact.model_dump(mode="json")])
        append_journal_records(self.state_file, "events", [event.model_dump(mode="json")])
        self.artifact_ids.append(artifact_id)
        return artifact_id

    def finish(self, status: str = "success", *, error: str | None = None) -> None:
        if not self.enabled or self.completed:
            return
        if status not in {"success", "failed", "skipped"}:
            raise ValueError("tool run status must be success, failed or skipped")
        if self.run_id is None:
            self.start()
        assert self.run_id is not None
        now = utc_now()
        record = ToolRunRecord(
            record_type="completed",
            run_id=self.run_id,
            tool_name=self.tool_name,
            status=status,
            created_at=now,
            started_at=self.started_at,
            completed_at=now,
            unit_type=self.unit_type,
            analysis_unit_id=self.analysis_unit_id,
            iteration=self.iteration,
            output_artifact_ids=self.artifact_ids,
            error=error,
            metadata=self.metadata,
        )
        event = EventRecord(
            event_id=_stable_id(self.analysis_id, self.run_id, status, prefix="event"),
            event_type="tool_run_completed",
            source=self.tool_name,
            unit_type=self.unit_type,
            analysis_unit_id=self.analysis_unit_id,
            iteration=self.iteration,
            payload={"run_id": self.run_id, "status": status},
        )
        append_journal_records(self.state_file, "tool_runs", [record.model_dump(mode="json")])
        append_journal_records(self.state_file, "events", [event.model_dump(mode="json")])
        if status == "failed" and error:
            error_id = _stable_id(
                self.analysis_id,
                self.tool_name,
                self.analysis_unit_id,
                self.iteration,
                error,
                now,
                prefix="error",
            )
            error_record = ErrorRecord(
                error_id=error_id,
                source=self.tool_name,
                message=error,
                recoverable=True,
                unit_type=self.unit_type,
                analysis_unit_id=self.analysis_unit_id,
                iteration=self.iteration,
                details={"run_id": self.run_id},
            )
            error_event = EventRecord(
                event_id=_stable_id(self.analysis_id, error_id, "error", prefix="event"),
                event_type="error_recorded",
                source=self.tool_name,
                unit_type=self.unit_type,
                analysis_unit_id=self.analysis_unit_id,
                iteration=self.iteration,
                payload={"error_id": error_id, "recoverable": True, "run_id": self.run_id},
            )
            append_journal_records(self.state_file, "errors", [error_record.model_dump(mode="json")])
            append_journal_records(self.state_file, "events", [error_event.model_dump(mode="json")])
        self.completed = True


def _default_artifacts(result: Any) -> list[JournalArtifact]:
    if not isinstance(result, Mapping):
        return []
    status = str(result.get("status") or "success")
    for key in ("output_file", "output_path"):
        if result.get(key):
            return [JournalArtifact(path=result[key], status=status)]
    return []


def journaled_tool(
    tool_name: str,
    *,
    artifact_resolver: Callable[[Any], Sequence[JournalArtifact]] | None = None,
    input_fields: Sequence[str] = (),
):
    """Decorate a Python tool API with schema-independent external journaling."""

    def decorate(function: Callable[..., Any]):
        signature = inspect.signature(function)

        @functools.wraps(function)
        def wrapped(*args: Any, **kwargs: Any):
            bound = signature.bind_partial(*args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            analysis_unit_id = (
                str(values["analysis_unit_id"])
                if values.get("analysis_unit_id")
                else None
            )
            raw_iteration = values.get("iteration")
            if raw_iteration is None:
                raw_iteration = values.get("analysis_iteration")
            journal = ExternalToolJournal(
                output_root=values.get("output_root", "data/processed"),
                analysis_id=str(values.get("analysis_id") or ""),
                tool_name=tool_name,
                analysis_unit_id=analysis_unit_id,
                unit_type=_unit_type_from_id(analysis_unit_id),
                iteration=(int(raw_iteration) if raw_iteration is not None else None),
            )
            journal.start(inputs={key: values.get(key) for key in input_fields if key in values})
            try:
                result = function(*args, **kwargs)
                artifacts = list((artifact_resolver or _default_artifacts)(result))
                for artifact in artifacts:
                    journal.artifact(
                        artifact.path,
                        kind=artifact.kind,
                        status=artifact.status,
                        metadata=artifact.metadata,
                        analysis_unit_id=artifact.analysis_unit_id,
                        unit_type=artifact.unit_type,
                        iteration=artifact.iteration,
                    )
                payload_status = result.get("status") if isinstance(result, Mapping) else "success"
                run_status = _run_status(payload_status)
                error = None
                if run_status == "failed" and isinstance(result, Mapping):
                    error = str(result.get("error") or result.get("message") or "Tool reported failure")
                journal.finish(run_status, error=error)
                return result
            except Exception as exc:
                try:
                    failure_artifact = getattr(exc, "tool_output_file", None)
                    if failure_artifact:
                        journal.artifact(failure_artifact, status="failed")
                    journal.finish("failed", error=f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
                raise

        return wrapped

    return decorate


def _cli_options(argv: Sequence[str]) -> dict[str, Any]:
    options: dict[str, Any] = {}
    index = 0
    while index < len(argv):
        token = str(argv[index])
        if not token.startswith("--"):
            options.setdefault("_command", token)
            index += 1
            continue
        key, separator, inline_value = token[2:].partition("=")
        key = key.replace("-", "_")
        if separator:
            options[key] = inline_value
        elif index + 1 < len(argv) and not str(argv[index + 1]).startswith("--"):
            options[key] = argv[index + 1]
            index += 1
        else:
            options[key] = True
        index += 1
    return options


def _artifact_failure(artifact: JournalArtifact) -> str | None:
    if artifact.status not in {"failed", "error"}:
        return None
    try:
        payload = json.loads(Path(artifact.path).read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(payload, Mapping):
        return None
    return str(payload.get("error") or payload.get("message") or "") or None


def journaled_cli(
    tool_name: str,
    *,
    artifact_resolver: Callable[[Mapping[str, Any], Any], Sequence[JournalArtifact]],
    unit_type: str | None = None,
    input_fields: Sequence[str] = (),
):
    """Decorate a CLI entry point while preserving its argv and integer result."""

    def decorate(function: Callable[..., Any]):
        @functools.wraps(function)
        def wrapped(argv: Sequence[str] | None = None):
            raw_argv = list(sys.argv[1:] if argv is None else argv)
            options = _cli_options(raw_argv)
            analysis_id = str(options.get("analysis_id") or "")
            if not analysis_id:
                return function(argv)
            analysis_unit_id = str(options.get("analysis_unit_id") or "") or None
            raw_iteration = options.get("analysis_iteration")
            if raw_iteration is None:
                raw_iteration = options.get("iteration")
            journal = ExternalToolJournal(
                output_root=options.get("output_root", "data/processed"),
                analysis_id=analysis_id,
                tool_name=tool_name,
                analysis_unit_id=analysis_unit_id,
                unit_type=unit_type or _unit_type_from_id(analysis_unit_id),
                iteration=int(raw_iteration) if raw_iteration is not None else None,
            )
            journal.start(inputs={key: options.get(key) for key in input_fields if key in options})
            try:
                result = function(argv)
                artifacts = list(artifact_resolver(options, result))
                error: str | None = None
                for artifact in artifacts:
                    journal.artifact(
                        artifact.path,
                        kind=artifact.kind,
                        status=artifact.status,
                        metadata=artifact.metadata,
                        analysis_unit_id=artifact.analysis_unit_id,
                        unit_type=artifact.unit_type,
                        iteration=artifact.iteration,
                    )
                    error = error or _artifact_failure(artifact)
                status = "failed" if isinstance(result, int) and result != 0 else "success"
                journal.finish(status, error=error or (f"Tool exited with status code {result}" if status == "failed" else None))
                return result
            except BaseException as exc:
                try:
                    journal.finish("failed", error=f"{type(exc).__name__}: {exc}")
                except Exception:
                    pass
                raise

        return wrapped

    return decorate
