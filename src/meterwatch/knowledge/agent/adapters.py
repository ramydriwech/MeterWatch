from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class KnowledgeAgentAdapters:
    get_state: Callable[..., Any]
    update_state: Callable[..., Any]
    register_tool_output: Callable[..., Any]
    state_path: Callable[..., Any]
    start_tool_run: Callable[..., Any]
    complete_tool_run: Callable[..., Any]
    search_faiss: Callable[..., dict[str, Any]]
    search_jira: Callable[..., dict[str, Any]]
    expand_evidence_context: Callable[..., dict[str, Any]]
    rerank_evidence: Callable[..., dict[str, Any]]


def load_default_adapters() -> KnowledgeAgentAdapters:
    from meterwatch.memory.analysis_state.store import load_state_for_analysis, state_path
    from meterwatch.knowledge.expand_context.tool import expand_evidence_context
    from meterwatch.knowledge.rerank.tool import rerank_evidence
    from meterwatch.knowledge.search_faiss.tool import search_faiss
    from meterwatch.knowledge.search_jira.tool import search_jira

    def get_analysis_state(*, analysis_id: str, output_root: str):
        return load_state_for_analysis(output_root, analysis_id)

    def disabled_shared_memory_write(*args, **kwargs):
        return {}

    return KnowledgeAgentAdapters(
        get_state=get_analysis_state,
        update_state=disabled_shared_memory_write,
        register_tool_output=disabled_shared_memory_write,
        state_path=state_path,
        start_tool_run=disabled_shared_memory_write,
        complete_tool_run=disabled_shared_memory_write,
        search_faiss=search_faiss,
        search_jira=search_jira,
        expand_evidence_context=expand_evidence_context,
        rerank_evidence=rerank_evidence,
    )
