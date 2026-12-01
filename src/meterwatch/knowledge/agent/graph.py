from __future__ import annotations

from typing import Any, TypedDict

from .runtime import KnowledgeAgentRuntime


class KnowledgeGraphState(TypedDict, total=False):
    analysis_id: str
    analysis_unit_id: str
    analysis_iteration: int
    question: str
    goal: str
    run_id: str
    tool_run_id: str
    iteration: int
    max_iterations: int
    force_sources: list[str]
    plans: list[dict[str, Any]]
    current_plan: dict[str, Any]
    raw_evidence: list[dict[str, Any]]
    expanded_evidence: list[dict[str, Any]]
    reranked_evidence: list[dict[str, Any]]
    final_grade: dict[str, Any]
    previous_grade: dict[str, Any]
    evidence_sufficient: bool
    tool_outputs: list[dict[str, Any]]
    agent_result: dict[str, Any]
    output_file: str
    error: str
    warnings: list[str]
    rescue_count: int
    semantic_memory: dict[str, Any]
    evidence_history: list[dict[str, Any]]
    accepted_evidence: list[dict[str, Any]]
    clarification_required: bool


def build_knowledge_agent_graph(runtime: KnowledgeAgentRuntime):
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as exc:
        raise RuntimeError(
            "LangGraph is not installed. Install requirements/knowledge_agent.txt "
            "or run with engine='loop'."
        ) from exc

    graph = StateGraph(KnowledgeGraphState)
    graph.add_node("plan_retrieval", runtime.plan_node)
    graph.add_node("retrieve", runtime.retrieve_node)
    graph.add_node("expand_context", runtime.expand_node)
    graph.add_node("rerank", runtime.rerank_node)
    graph.add_node("grade_evidence", runtime.grade_node)
    graph.add_node("finish", runtime.finish)

    graph.add_edge(START, "plan_retrieval")
    graph.add_edge("plan_retrieval", "retrieve")
    graph.add_edge("retrieve", "expand_context")
    graph.add_edge("expand_context", "rerank")
    graph.add_edge("rerank", "grade_evidence")
    graph.add_conditional_edges(
        "grade_evidence",
        lambda state: "retry" if runtime.should_continue(state) else "finish",
        {"retry": "plan_retrieval", "finish": "finish"},
    )
    graph.add_edge("finish", END)
    return graph.compile()
