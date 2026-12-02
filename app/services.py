"""Back-end services used by the app: LLM settings, knowledge base, assistant and live runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

from .data import ROOT, SAMPLE_DIR

KB_ROOT = SAMPLE_DIR / "knowledge_base"
JIRA_DIR = SAMPLE_DIR / "jira"
PRODUCT = "volta"
EMBEDDING_BACKEND = "sentence-transformers"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
WORK_ROOT = Path(os.environ.get("MW_WORK_DIR", Path(tempfile.gettempdir()) / "meterwatch"))
GROQ_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "qwen/qwen3.8-27b")


@dataclass(frozen=True)
class LLMSettings:
    backend: str | None  # "groq", "ollama" or None (no LLM available)
    model: str | None
    api_key: str | None = None
    host: str = "http://localhost:11434"

    @property
    def available(self) -> bool:
        return self.backend is not None

    @property
    def label(self) -> str:
        if self.backend == "groq":
            return f"Groq · {self.model}"
        if self.backend == "ollama":
            return f"Ollama (local) · {self.model}"
        return "No LLM configured"


def _secret(name: str) -> str | None:
    try:
        value = st.secrets.get(name)
    except Exception:
        value = None
    return str(value) if value else os.environ.get(name) or None


@st.cache_data(ttl=60, show_spinner=False)
def ollama_models(host: str = "http://localhost:11434") -> list[str]:
    try:
        response = httpx.get(f"{host}/api/tags", timeout=1.5)
        return [model["name"] for model in response.json().get("models", [])]
    except Exception:
        return []


def owner_groq_key() -> str | None:
    return _secret("GROQ_API_KEY")


def resolve_llm(user_key: str | None, preferred_model: str | None) -> LLMSettings:
    """A user key wins, then the app owner's key, then a local Ollama server."""
    key = (user_key or "").strip() or owner_groq_key()
    if key:
        return LLMSettings("groq", preferred_model or _secret("MW_GROQ_MODEL") or GROQ_MODELS[0], key)
    models = ollama_models()
    if models:
        model = "qwen3:4b-instruct" if "qwen3:4b-instruct" in models else models[0]
        return LLMSettings("ollama", model)
    return LLMSettings(None, None)


# ---------------------------------------------------------------- knowledge base

@st.cache_resource(show_spinner="Indexing the knowledge base (first run only)…")
def ensure_knowledge_base() -> dict[str, Any]:
    from meterwatch.knowledge.kb.build import build_rebuild_knowledge_base
    from meterwatch.knowledge.kb.status import check_knowledge_base_status

    status = check_knowledge_base_status(knowledge_base_root=KB_ROOT, products=[PRODUCT], verify_faiss=False)
    if status["products"][PRODUCT].get("ready"):
        return status
    return build_rebuild_knowledge_base(
        knowledge_base_root=KB_ROOT, products=[PRODUCT], mode="build",
        embedding_backend=EMBEDDING_BACKEND, embedding_model=EMBEDDING_MODEL,
    )


def retrieve(question: str, *, top_k: int = 5) -> dict[str, list[dict[str, Any]]]:
    from meterwatch.knowledge.search_faiss.tool import search_faiss
    from meterwatch.knowledge.search_jira.tool import search_jira

    ensure_knowledge_base()
    out = WORK_ROOT / "assistant"
    run_id = f"assistant_{uuid.uuid4().hex[:8]}"
    docs = search_faiss(
        analysis_id=run_id, product=PRODUCT, query=question, search_mode="hybrid",
        knowledge_base_root=KB_ROOT, output_root=out, top_k=top_k, overwrite=True,
    )
    tickets = search_jira(
        analysis_id=run_id, query=question, jira_data_dir=JIRA_DIR, output_root=out,
        search_mode="text", top_k=3, overwrite=True,
    )
    return {"spec": docs.get("results") or [], "jira": tickets.get("results") or []}


ASSISTANT_SYSTEM = (
    "You are MeterWatch, an assistant for smart-meter support engineers. Answer ONLY from the "
    "numbered sources. Cite them inline as [S1], [S2]... If the sources do not contain the answer, "
    "say that it is not in the knowledge base. Be concise and technical; use short bullet points "
    "when listing steps or events."
)


def _source_line(index: int, item: dict[str, Any]) -> str:
    kind = item.get("source_type") or "doc"
    ref = item.get("issue_key") or item.get("ref_id") or item.get("chunk_id") or ""
    content = " ".join(str(item.get("content") or "").split())[:900]
    return f"[S{index}] ({kind} {ref}) {content}"


def answer(question: str, sources: dict[str, list[dict[str, Any]]], llm: LLMSettings) -> str:
    from meterwatch.llm import chat

    items = [*sources["spec"], *sources["jira"]]
    context = "\n\n".join(_source_line(i + 1, item) for i, item in enumerate(items))
    return chat(
        backend=llm.backend or "ollama", model=llm.model, api_key=llm.api_key, host=llm.host,
        system_prompt=ASSISTANT_SYSTEM, user_prompt=f"SOURCES:\n{context}\n\nQUESTION: {question}",
        temperature=0.1, max_tokens=600, json_mode=False, timeout=120,
    )


# ------------------------------------------------------------------- live runs

@dataclass
class LiveRun:
    analysis_id: str
    output_root: Path
    process: subprocess.Popen
    log_path: Path

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.analysis_id

    def finished(self) -> bool:
        return self.process.poll() is not None

    def progress(self) -> list[dict[str, Any]]:
        path = self.run_dir / "shared_memory" / "tool_runs.jsonl"
        if not path.is_file():
            return []
        rows = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def state(self) -> dict[str, Any]:
        path = self.run_dir / "shared_memory" / "analysis_state.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        except (json.JSONDecodeError, OSError):  # written while we read it
            return {}

    def result(self) -> dict[str, Any] | None:
        if not self.finished():
            return None
        text = self.log_path.read_text(encoding="utf-8", errors="replace")
        start = text.find("{\n")
        try:
            return json.loads(text[start:]) if start >= 0 else None
        except json.JSONDecodeError:
            return {"status": "failed", "error": text[-2000:]}


def start_live_run(input_json: Path, llm: LLMSettings | None, *, max_log_units: int, max_non_log_units: int = 0,
                   non_log_chunks: list[str] | None = None) -> LiveRun:
    """Run the orchestrator in a subprocess. With no LLM and no unit for the agents (0 / 0) it only
    scores every log sequence with the DL model: a few seconds, no API key needed."""
    ensure_knowledge_base()
    llm = llm or LLMSettings(None, None)
    analysis_id = f"{'live' if llm.available else 'scan'}_{uuid.uuid4().hex[:10]}"
    output_root = WORK_ROOT / "runs"
    output_root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUTF8"] = "1"
    if llm.backend == "groq":
        env["GROQ_API_KEY"] = llm.api_key or ""
        env["MW_GROQ_MODEL"] = llm.model or GROQ_MODELS[0]
    command = [
        sys.executable, "-m", "meterwatch.orchestration", "run",
        "--input-json", str(input_json), "--analysis-id", analysis_id, "--output-root", str(output_root),
        "--knowledge-base-root", str(KB_ROOT), "--jira-data-dir", str(JIRA_DIR),
        "--dl-preprocessing-artifacts", str(ROOT / "models/demo/dl_preprocessing"),
        "--dl-model", str(ROOT / "models/demo/dl_detection/best_lstm_transformer.pt"), "--dl-device", "cpu",
        "--llm-backend", llm.backend or "ollama", "--knowledge-planner-backend", "rules",
        "--knowledge-embedding-backend", EMBEDDING_BACKEND, "--knowledge-embedding-model", EMBEDDING_MODEL,
        "--max-log-units", str(max_log_units), "--max-non-log-units", str(max_non_log_units),
        "--log-unit-selection", "dl_top", "--dl-preprocess-all-logs", "--max-phase2-rounds", "1",
        "--overwrite-artifacts", "--command-timeout", "600",
    ]
    for chunk in non_log_chunks or []:
        command += ["--non-log-chunk", chunk]
    if llm.backend == "ollama" and llm.model:
        command += ["--rag-model", llm.model, "--fusion-model", llm.model, "--ollama-host", llm.host]
    log_path = output_root / f"{analysis_id}.log"
    handle = log_path.open("w", encoding="utf-8")
    process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
    return LiveRun(analysis_id, output_root, process, log_path)


def run_dl_scan(input_json: Path, timeout: float = 300) -> LiveRun:
    """DL triage of every log sequence (blocking)."""
    run = start_live_run(input_json, None, max_log_units=0, max_non_log_units=0)
    try:
        run.process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        run.process.kill()
    return run
