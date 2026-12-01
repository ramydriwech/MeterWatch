from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class AnalysisInput:
    raw_json_path: str | Path | None = None

    def validate(self) -> None:
        if self.raw_json_path is None or not str(self.raw_json_path).strip():
            raise ValueError("Provide raw_json_path: the meter export to analyse.")

    @property
    def mode(self) -> str:
        return "json"


@dataclass(frozen=True)
class NormalizedInput:
    source_path: Path
    normalized_path: Path
    identifier: str
    identifier_kind: str
    meter_type: str
    product: str
    renamed: bool
    technical_input_id: str | None = None
    meter_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "source_path": str(self.source_path),
            "normalized_path": str(self.normalized_path),
            "identifier": self.identifier,
            "identifier_kind": self.identifier_kind,
            "meter_type": self.meter_type,
            "product": self.product,
            "renamed": self.renamed,
            "technical_input_id": self.technical_input_id,
            "meter_id": self.meter_id,
        }


@dataclass(frozen=True)
class OrchestratorOptions:
    knowledge_base_root: str | Path = "sample_data/knowledge_base"
    jira_data_dir: str | Path = "sample_data/jira"
    dl_preprocessing_artifacts: str | Path = "models/demo/dl_preprocessing"
    dl_embeddings_file: str | Path | None = None
    dl_model_path: str | Path = "models/demo/dl_detection/best_lstm_transformer.pt"
    # Fixed DL decision threshold. None: use the calibrated ``decision_threshold``
    # of the model manifest, else the 95th percentile of the analysed meter's scores.
    dl_threshold: float | None = None
    dl_device: str = "auto"
    llm_backend: str = "ollama"
    rag_model: str | None = None
    fusion_model: str | None = None
    knowledge_planner_backend: str = "rules"
    knowledge_planner_model: str | None = None
    ollama_host: str = "http://localhost:11434"
    max_phase2_rounds: int = 3
    max_tool_retries: int = 0
    command_timeout_seconds: int = 900
    max_log_units: int | None = None
    max_non_log_units: int | None = None
    max_non_log_blocks: int | None = None
    log_unit_ids: tuple[str, ...] = ()
    non_log_unit_ids: tuple[str, ...] = ()
    # "<block name>:<chunk index>", e.g. "Load Profile With Period 3:5": stable across runs, unlike unit ids.
    non_log_chunks: tuple[str, ...] = ()
    dl_preprocess_all_logs: bool = False
    log_unit_selection: str = "first"
    overwrite_artifacts: bool = False
    verify_state_immutability: bool = True
    knowledge_embedding_backend: str = "ollama"
    knowledge_embedding_model: str = "nomic-embed-text:v1.5"
    knowledge_embedding_host: str = "http://localhost:11434"
    knowledge_embedding_timeout: float = 600.0
    skip_kb_faiss_load_check: bool = False
    goal: str = "Detect technical errors and violations in smart-meter data."

    def __post_init__(self) -> None:
        if self.dl_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("dl_device must be auto, cpu or cuda")
        if self.llm_backend not in {"ollama", "groq"}:
            raise ValueError("llm_backend must be ollama or groq")
        if self.knowledge_planner_backend not in {"rules", "ollama", "groq"}:
            raise ValueError("knowledge_planner_backend must be rules, ollama or groq")
        if self.log_unit_selection not in {"first", "dl_top"}:
            raise ValueError("log_unit_selection must be first or dl_top")
        if not 0 <= self.max_phase2_rounds <= 3:
            raise ValueError("max_phase2_rounds must be between 0 and 3")
        if self.max_tool_retries < 0:
            raise ValueError("max_tool_retries must be >= 0")
        if self.command_timeout_seconds <= 0:
            raise ValueError("command_timeout_seconds must be > 0")
        for name, value in (
            ("max_log_units", self.max_log_units),
            ("max_non_log_units", self.max_non_log_units),
            ("max_non_log_blocks", self.max_non_log_blocks),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.max_non_log_units is not None and self.max_non_log_blocks is not None:
            raise ValueError("max_non_log_units and max_non_log_blocks are mutually exclusive")
        object.__setattr__(self, "log_unit_ids", tuple(self.log_unit_ids or ()))
        object.__setattr__(self, "non_log_unit_ids", tuple(self.non_log_unit_ids or ()))
        object.__setattr__(self, "non_log_chunks", tuple(self.non_log_chunks or ()))

    @classmethod
    def from_value(
        cls, value: "OrchestratorOptions | Mapping[str, Any] | None"
    ) -> "OrchestratorOptions":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError("options must be OrchestratorOptions, a mapping or None")

    def public_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for key, value in list(payload.items()):
            if isinstance(value, Path):
                payload[key] = str(value)
        return payload


@dataclass(frozen=True)
class ToolArtifact:
    operation: str
    payload: dict[str, Any] = field(default_factory=dict)
    output_ref: Path | None = None


@dataclass
class RunTrace:
    steps: list[dict[str, Any]] = field(default_factory=list)
    unit_results: list[dict[str, Any]] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def step(self, name: str, status: str, **details: Any) -> None:
        self.steps.append({"step": name, "status": status, **details})

    def error(
        self,
        *,
        source: str,
        message: str,
        fatal: bool,
        unit_type: str | None = None,
        unit_id: str | None = None,
        iteration: int | None = None,
    ) -> None:
        self.errors.append(
            {
                "source": source,
                "message": message,
                "fatal": fatal,
                "unit_type": unit_type,
                "unit_id": unit_id,
                "iteration": iteration,
            }
        )
