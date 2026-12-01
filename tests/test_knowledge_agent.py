from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

from meterwatch.knowledge.agent.tool import main as knowledge_agent_main, run_knowledge_agent
from meterwatch.knowledge.agent.adapters import KnowledgeAgentAdapters
from meterwatch.knowledge.agent.grader import grade_evidence
from meterwatch.knowledge.agent.models import KnowledgeAgentConfig, RetrievalPlan, RetrievalStep
from meterwatch.knowledge.agent.planner import (
    DEFAULT_OLLAMA_PLANNER_MODEL,
    OllamaPlanner,
    RuleBasedPlanner,
    GroqPlanner,
)
from meterwatch.knowledge.agent.planner_guardrails import apply_plan_guardrails, sanitize_metadata_filters
from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import register_log_units, register_tool_output
from meterwatch.memory.analysis_state.store import load_state_for_analysis
from tests.shared_memory_snapshot import assert_external_journals_updated, seed_shared_memory, snapshot_shared_memory


def deep_merge(base: Any, patch: Any) -> Any:
    if isinstance(base, dict) and isinstance(patch, dict):
        out = deepcopy(base)
        for key, value in patch.items():
            out[key] = deep_merge(out.get(key), value)
        return out
    return deepcopy(patch)


class FakeEnvironment:
    def __init__(self, root: Path, *, rerank_rounds: list[list[dict[str, Any]]] | None = None):
        self.root = root
        self.state = {
            "analysis_id": "run_001",
            "request": {
                "product": "volta",
                "meter_ids": ["MTR1030712345671"],
                "meter_type": "MX100",
                "user_goal": "Explain the anomaly",
            },
            "orchestrator": {},
            "retrieval": {"active_question": None, "plans": [], "iteration": 0},
            "knowledge_agent": {
                "status": "idle", "iteration": 0, "max_iterations": 3,
                "notes": [], "selected_paths": [],
            },
            "detections": {"dl": {"candidates": []}, "rag": {"candidates": []}},
            "artifacts": [], "tool_runs": [], "events": [], "extensions": {},
        }
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.rerank_rounds = rerank_rounds or [[
            {
                "rank": 1, "source_type": "spec", "ref_id": "spec-1",
                "content": "Power failure event after restart is required by the specification.",
                "rerank_score": 0.82, "score": 0.82, "content_kind": "expanded_content",
            },
            {
                "rank": 2, "source_type": "jira", "ref_id": "METERVOLTA-42",
                "content": "Known issue: power failure event missing after restart on MX100.",
                "rerank_score": 0.76, "score": 0.76, "content_kind": "expanded_content",
            },
            {
                "rank": 3, "source_type": "event", "ref_id": "event-3",
                "content": "The event log records power restoration and restart sequences.",
                "rerank_score": 0.62, "score": 0.62, "content_kind": "content",
            },
        ]]
        self.rerank_index = 0

    def _write(self, path: str | Path, payload: dict[str, Any]) -> dict[str, Any]:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if "output_file" not in payload and "output_path" not in payload:
            payload["output_file"] = str(p)
        p.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    def get_state(self, **kwargs):
        return deepcopy(self.state)

    def update_state(self, *, patch, **kwargs):
        self.calls.append(("shared_memory_update", {"patch": deepcopy(patch)}))
        self.state = deep_merge(self.state, patch)
        return deepcopy(self.state)

    def register_tool_output(self, *, tool_name, output_json, **kwargs):
        self.calls.append(("register", {"tool_name": tool_name, "output_json": str(output_json)}))
        return deepcopy(self.state)

    def state_path(self, output_root, analysis_id):
        return self.root / analysis_id / "shared_memory" / "analysis_state.json"

    def start_tool_run(self, **kwargs):
        self.calls.append(("start_tool_run", dict(kwargs)))
        return deepcopy(self.state), "run_fake"

    def complete_tool_run(self, **kwargs):
        self.calls.append(("complete", dict(kwargs)))
        return deepcopy(self.state)

    def search_faiss(self, **kwargs):
        self.calls.append(("Search_FAISS", dict(kwargs)))
        results = [
            {"rank": 1, "source_type": "spec", "ref_id": "spec-1", "content": "power failure restart event specification", "score": 0.6},
            {"rank": 2, "source_type": "event", "ref_id": "event-3", "content": "event log restart sequence", "score": 0.5},
        ]
        return self._write(kwargs["output_file"], {
            "status": "success", "tool": "Search_FAISS", "analysis_id": kwargs["analysis_id"],
            "query": kwargs["query"], "search_mode": kwargs["search_mode"], "results": results,
            "output_file": str(kwargs["output_file"]),
        })

    def search_jira(self, **kwargs):
        self.calls.append(("Search_Jira", dict(kwargs)))
        results = [
            {"rank": 1, "source_type": "jira", "ref_id": "METERVOLTA-42", "issue_key": "METERVOLTA-42", "content": "known power failure issue after restart", "score": 0.55},
        ]
        return self._write(kwargs["output_file"], {
            "status": "success", "tool": "Search_Jira", "analysis_id": kwargs["analysis_id"],
            "query": kwargs["query"], "search_mode": kwargs["search_mode"], "results": results,
            "output_file": str(kwargs["output_file"]),
        })

    def expand(self, **kwargs):
        self.calls.append(("Expand_Evidence_Context", dict(kwargs)))
        items = []
        for row in kwargs["evidence"]:
            items.append({
                "source_type": row.get("source_type"), "ref_id": row.get("ref_id"),
                "expanded_content": f"Expanded context: {row.get('content', '')}",
                "content_kind": "expanded_content", "context_document_count": 2,
            })
        return self._write(kwargs["output_path"], {
            "status": "success", "tool": "Expand_Evidence_Context", "analysis_id": kwargs["analysis_id"],
            "items": items, "output_path": str(kwargs["output_path"]),
        })

    def rerank(self, **kwargs):
        self.calls.append(("Rerank_Evidence", dict(kwargs)))
        index = min(self.rerank_index, len(self.rerank_rounds) - 1)
        results = deepcopy(self.rerank_rounds[index])
        self.rerank_index += 1
        return self._write(kwargs["output_file"], {
            "status": "success", "tool": "Rerank_Evidence", "analysis_id": kwargs["analysis_id"],
            "query": kwargs["query"], "effective_mode": kwargs["rerank_mode"], "results": results,
            "output_file": str(kwargs["output_file"]),
        })

    def adapters(self) -> KnowledgeAgentAdapters:
        return KnowledgeAgentAdapters(
            get_state=self.get_state,
            update_state=self.update_state,
            register_tool_output=self.register_tool_output,
            state_path=self.state_path,
            start_tool_run=self.start_tool_run,
            complete_tool_run=self.complete_tool_run,
            search_faiss=self.search_faiss,
            search_jira=self.search_jira,
            expand_evidence_context=self.expand,
            rerank_evidence=self.rerank,
        )


class KnowledgeAgentTests(unittest.TestCase):
    def test_rule_planner_conceptual_routes_hybrid_and_jira(self):
        planner = RuleBasedPlanner()
        plan = planner.create_plan(
            {"iteration": 1, "question": "Why is the power failure event missing?", "goal": "Find evidence", "product": "volta", "meter_type": "MX100", "meter_ids": [], "technical_terms": []},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertTrue(any(step.tool == "Search_FAISS" and step.mode == "hybrid" for step in plan.steps))
        self.assertTrue(any(step.tool == "Search_Jira" and step.mode == "text" for step in plan.steps))

    def test_rule_planner_technical_adds_exact(self):
        planner = RuleBasedPlanner()
        plan = planner.create_plan(
            {"iteration": 1, "question": "Explain FW_VERIFICATION_FAILED", "goal": "Find evidence", "product": "volta", "meter_type": "MX100", "meter_ids": [], "technical_terms": ["FW_VERIFICATION_FAILED"]},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertTrue(any(step.tool == "Search_FAISS" and step.mode == "exact" for step in plan.steps))

    def test_force_source_jira(self):
        plan = RuleBasedPlanner().create_plan(
            {"iteration": 1, "question": "power failure", "goal": "Find", "product": "volta", "meter_type": None, "meter_ids": [], "technical_terms": []},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
            force_sources=["jira"],
        )
        self.assertTrue(plan.steps)
        self.assertTrue(all(step.tool == "Search_Jira" for step in plan.steps))

    def test_grader_sufficient(self):
        config = KnowledgeAgentConfig(min_evidence=2, min_source_types=1, min_best_score=0.1, min_query_coverage=0.3, min_grade_score=0.4)
        grade = grade_evidence(
            query="power failure event restart",
            results=[
                {"source_type": "spec", "content": "power failure event after restart", "score": 0.8, "content_kind": "expanded_content"},
                {"source_type": "jira", "content": "restart missing power failure event", "score": 0.7},
            ],
            config=config,
        )
        self.assertTrue(grade.sufficient)

    def test_end_to_end_loop(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            initial_state = deepcopy(env.state)
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Why is the power failure event missing after restart?",
                output_root=td,
                knowledge_base_root=str(Path(td) / "kb"),
                jira_data_dir=str(Path(td) / "jira"),
                engine="loop",
                adapters=env.adapters(),
                max_iterations=2,
                min_evidence=2,
                min_query_coverage=0.2,
                min_grade_score=0.35,
            )
            self.assertEqual(result["status"], "success")
            self.assertTrue(result["evidence_sufficient"])
            names = [name for name, _ in env.calls]
            self.assertIn("Search_FAISS", names)
            self.assertIn("Search_Jira", names)
            self.assertIn("Expand_Evidence_Context", names)
            self.assertIn("Rerank_Evidence", names)
            self.assertTrue(Path(result["output_file"]).is_file())
            self.assertEqual(env.state, initial_state)
            self.assertTrue({"shared_memory_update", "register", "start_tool_run", "complete"}.isdisjoint(names))
            for name, call in env.calls:
                if name in {"Search_FAISS", "Search_Jira", "Rerank_Evidence"}:
                    self.assertTrue(Path(call["output_file"]).is_file())
                elif name == "Expand_Evidence_Context":
                    self.assertTrue(Path(call["output_path"]).is_file())

    def test_reads_unit_question_and_goal_without_mutating_shared_memory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "knowledge_read_only"
            _, state_file = create_analysis_state(
                analysis_id=analysis_id,
                output_root=root,
                product="VOLTA",
                meter_id="M1",
                meter_type="MX100",
                user_goal="fallback goal",
            )
            log_units = root / "analysis_units.jsonl"
            log_units.write_text(json.dumps({
                "schema_version": "1.0",
                "analysis_id": analysis_id,
                "analysis_unit_id": "seq_00000",
                "sequence_index": 0,
                "start_event_index": 0,
                "end_event_index": 1,
                "event_indices": [0, 1],
                "window_size": 2,
                "stride": 1,
            }) + "\n", encoding="utf-8")
            register_log_units(state_path=state_file, log_units_jsonl=log_units, event_count=2)
            query_artifact = root / "query.json"
            query_artifact.write_text(json.dumps({
                "schema_version": "2.0",
                "status": "success",
                "tool": "Sequence_Query_Builder",
                "analysis_id": analysis_id,
                "analysis_unit_id": "seq_00000",
                "iteration": 1,
                "mode": "independent",
                "question": "Why is the power failure event missing after restart?",
                "goal": "Find grounded specification and Jira evidence.",
            }), encoding="utf-8")
            register_tool_output(
                state_path=state_file,
                tool_name="Sequence_Query_Builder",
                output_json=query_artifact,
                analysis_unit_id="seq_00000",
                unit_type="log",
                iteration=1,
            )

            env = FakeEnvironment(root)
            adapters = env.adapters()
            adapters.get_state = lambda **kwargs: load_state_for_analysis(
                kwargs["output_root"], kwargs["analysis_id"]
            )

            def unexpected_write(*args, **kwargs):
                raise AssertionError("Knowledge_Agent attempted a Shared Memory write")

            adapters.update_state = unexpected_write
            adapters.register_tool_output = unexpected_write
            adapters.start_tool_run = unexpected_write
            adapters.complete_tool_run = unexpected_write
            before = snapshot_shared_memory(root, analysis_id)
            result = run_knowledge_agent(
                analysis_id=analysis_id,
                analysis_unit_id="seq_00000",
                output_root=root,
                engine="loop",
                adapters=adapters,
                max_iterations=1,
                min_evidence=2,
                min_query_coverage=0.2,
                min_grade_score=0.35,
            )

            self.assertEqual(result["question"], "Why is the power failure event missing after restart?")
            self.assertEqual(result["goal"], "Find grounded specification and Jira evidence.")
            self.assertTrue(Path(result["output_file"]).is_file())
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, analysis_id)
            )

    def test_failure_appends_run_event_and_error_journals_without_mutating_state(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            env = FakeEnvironment(root)
            adapters = env.adapters()

            def retrieval_failure(**kwargs):
                raise RuntimeError("synthetic retrieval failure")

            adapters.search_faiss = retrieval_failure
            before = seed_shared_memory(root, "run_001")
            with self.assertRaisesRegex(RuntimeError, "synthetic retrieval failure"):
                run_knowledge_agent(
                    analysis_id="run_001",
                    question="Why is the power failure event missing?",
                    output_root=root,
                    engine="loop",
                    adapters=adapters,
                    max_iterations=1,
                )
            names = [name for name, _ in env.calls]
            self.assertTrue({"shared_memory_update", "register", "start_tool_run", "complete"}.isdisjoint(names))
            assert_external_journals_updated(
                self,
                before,
                snapshot_shared_memory(root, "run_001"),
                artifact=False,
                error=True,
            )

    def test_retries_after_insufficient_grade(self):
        with tempfile.TemporaryDirectory() as td:
            rounds = [
                [{"rank": 1, "source_type": "spec", "ref_id": "x", "content": "irrelevant", "score": 0.01}],
                [
                    {"rank": 1, "source_type": "spec", "ref_id": "a", "content": "power failure event after restart", "score": 0.9, "content_kind": "expanded_content"},
                    {"rank": 2, "source_type": "jira", "ref_id": "b", "content": "known restart power failure event issue", "score": 0.8},
                    {"rank": 3, "source_type": "event", "ref_id": "c", "content": "event restart sequence", "score": 0.7},
                ],
            ]
            env = FakeEnvironment(Path(td), rerank_rounds=rounds)
            result = run_knowledge_agent(
                analysis_id="run_001", question="power failure event after restart",
                output_root=td, engine="loop", adapters=env.adapters(), max_iterations=2,
                min_evidence=2, min_query_coverage=0.2, min_grade_score=0.35,
            )
            self.assertEqual(result["iterations"], 2)
            self.assertTrue(result["evidence_sufficient"])
            self.assertEqual(len(result["plans"]), 2)

    def test_stops_partial_at_max_iterations(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td), rerank_rounds=[[{"rank": 1, "source_type": "spec", "ref_id": "x", "content": "irrelevant", "score": 0.01}]])
            result = run_knowledge_agent(
                analysis_id="run_001", question="power failure event after restart",
                output_root=td, engine="loop", adapters=env.adapters(), max_iterations=2,
                min_evidence=3, min_query_coverage=0.8, min_grade_score=0.8,
            )
            self.assertEqual(result["status"], "partial")
            self.assertFalse(result["evidence_sufficient"])
            self.assertEqual(result["iterations"], 2)

    def test_ollama_planner_with_injected_client(self):
        def client(payload):
            return {"message": {"content": json.dumps({
                "strategy": "specialized",
                "steps": [
                    {"tool": "Search_FAISS", "query": "clock rollback", "mode": "hybrid", "top_k": 5, "reason": "spec"},
                    {"tool": "Search_Jira", "query": "clock rollback", "mode": "text", "top_k": 5, "reason": "history"},
                ],
            })}}
        planner = OllamaPlanner(model="fake", client=client)
        plan = planner.create_plan(
            {"iteration": 1, "question": "clock rollback", "goal": "Find", "product": "volta"},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertEqual(plan.planner_backend, "ollama")
        self.assertEqual(len(plan.steps), 2)


    def test_ollama_default_model_and_structured_output_schema(self):
        captured = {}

        def client(payload):
            captured.update(payload)
            return {"message": {"content": json.dumps({
                "strategy": "default_local_model",
                "steps": [
                    {
                        "tool": "Search_FAISS",
                        "query": "power failure restart",
                        "mode": "hybrid",
                        "top_k": 5,
                        "metadata_filters": {},
                        "reason": "retrieve product evidence",
                    }
                ],
                "notes": [],
            })}}

        planner = OllamaPlanner(client=client)
        plan = planner.create_plan(
            {"iteration": 1, "question": "power failure restart", "goal": "Find"},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertEqual(planner.model, DEFAULT_OLLAMA_PLANNER_MODEL)
        self.assertEqual(captured["model"], "qwen3:4b-instruct")
        self.assertIsInstance(captured["format"], dict)
        self.assertEqual(plan.planner_backend, "ollama")

    def test_groq_planner_with_injected_client(self):
        captured = {}

        def client(request):
            captured.update(request)
            return {"text": json.dumps({
                "strategy": "sc_specialized",
                "steps": [
                    {
                        "tool": "Search_FAISS",
                        "query": "clock rollback",
                        "mode": "hybrid",
                        "top_k": 5,
                        "metadata_filters": {},
                        "reason": "product knowledge",
                    },
                    {
                        "tool": "Search_Jira",
                        "query": "clock rollback",
                        "mode": "text",
                        "top_k": 5,
                        "metadata_filters": {},
                        "reason": "historical incidents",
                    },
                ],
                "notes": [],
            })}

        planner = GroqPlanner(
            model="llama-3.1-8b-instant",
            client=client,
        )
        plan = planner.create_plan(
            {"iteration": 1, "question": "clock rollback", "goal": "Find"},
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertEqual(plan.planner_backend, "groq")
        self.assertEqual(captured["model"], "llama-3.1-8b-instant")
        self.assertEqual(len(plan.steps), 2)

    def test_groq_fallback_to_rules(self):
        def failing_client(request):
            raise RuntimeError("server unavailable")

        planner = GroqPlanner(
            model="llama-3.1-8b-instant",
            client=failing_client,
            fallback=RuleBasedPlanner(),
        )
        plan = planner.create_plan(
            {
                "iteration": 1,
                "question": "power failure after restart",
                "goal": "Find",
                "product": "volta",
                "technical_terms": [],
            },
            faiss_top_k=8, jira_top_k=8, expand_top_n=6, rerank_top_k=5,
        )
        self.assertEqual(plan.planner_backend, "groq_fallback_rules")
        self.assertTrue(any("fallback" in note for note in plan.notes))

    def test_runtime_selects_groq_planner(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            planner = GroqPlanner(
                model="fake-groq-model",
                client=lambda request: {"text": json.dumps({
                    "strategy": "sc",
                    "steps": [
                        {
                            "tool": "Search_Jira",
                            "query": "power failure",
                            "mode": "text",
                            "top_k": 5,
                            "metadata_filters": {},
                            "reason": "history",
                        }
                    ],
                    "notes": [],
                })},
            )
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="power failure",
                output_root=td,
                engine="loop",
                adapters=env.adapters(),
                planner=planner,
                planner_backend="groq",
                planner_model="fake-groq-model",
                min_evidence=1,
                min_query_coverage=0.0,
                min_grade_score=0.0,
            )
            self.assertEqual(result["planner_backend"], "groq")
            self.assertIn("groq", result["effective_planner_backends"])

    def test_jira_semantic_failure_falls_back_to_text(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))

            def semantic_then_text(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                if kwargs.get("search_mode") == "semantic":
                    raise ValueError("embedding dimension mismatch")
                results = [{
                    "rank": 1, "source_type": "jira", "ref_id": "METERVOLTA-42",
                    "issue_key": "METERVOLTA-42", "content": "known power failure issue",
                    "score": 0.55,
                }]
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira",
                    "analysis_id": kwargs["analysis_id"], "query": kwargs["query"],
                    "search_mode": kwargs["search_mode"], "results": results,
                    "output_file": str(kwargs["output_file"]),
                })

            adapters = env.adapters()
            adapters.search_jira = semantic_then_text
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "semantic_jira",
                    "steps": [{
                        "tool": "Search_Jira", "query": "power failure",
                        "mode": "semantic", "top_k": 5,
                        "metadata_filters": {}, "reason": "history",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001", question="power failure",
                output_root=td, engine="loop", adapters=adapters, planner=planner,
                planner_backend="ollama", planner_model="fake", max_iterations=1,
                min_evidence=1, min_query_coverage=0.0, min_grade_score=0.0,
            )
            jira_modes = [
                call[1].get("search_mode") for call in env.calls if call[0] == "Search_Jira"
            ]
            self.assertEqual(jira_modes, ["semantic", "text"])
            self.assertTrue(any("text fallback" in warning for warning in result["warnings"]))


    def test_guardrail_replaces_faiss_exact_for_natural_question(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1, goal="Find evidence",
            question="Why is the power failure event missing after restart?",
            strategy="bad_llm", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_FAISS",
                query="Why is the power failure event missing after restart?",
                mode="exact", top_k=5,
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {"question": plan.question, "goal": plan.goal, "iteration": 1},
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].mode, "hybrid")
        self.assertTrue(any("no precise technical identifier" in x for x in guarded.guardrail_actions))

    def test_guardrail_keeps_exact_and_reduces_to_identifier(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1, goal="Find evidence",
            question="Explain FW_VERIFICATION_FAILED after restart",
            strategy="llm", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_FAISS",
                query="Explain FW_VERIFICATION_FAILED after restart",
                mode="exact", top_k=5,
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {"question": plan.question, "goal": plan.goal, "iteration": 1},
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].mode, "exact")
        self.assertEqual(guarded.steps[0].query, "FW_VERIFICATION_FAILED")

    def test_guardrail_replaces_jira_exact_for_natural_question(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1, goal="Find incidents",
            question="Why is the power failure event missing after restart?",
            strategy="bad_llm", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira",
                query="Why is the power failure event missing after restart?",
                mode="exact", top_k=5,
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {"question": plan.question, "goal": plan.goal, "iteration": 1},
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].mode, "text")

    def test_guardrail_injects_faiss_and_jira_from_goal(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1,
            goal="Find product rules/specifications and similar historical Jira incidents",
            question="Why is the power failure event missing after restart?",
            strategy="incomplete_llm", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira", query="power failure restart",
                mode="text", top_k=5,
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question, "goal": plan.goal, "iteration": 1,
                "product": "volta", "meter_type": "MX100",
            },
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(set(guarded.required_sources), {"faiss", "jira"})
        self.assertTrue(any(step.tool == "Search_FAISS" for step in guarded.steps))
        self.assertTrue(any(step.tool == "Search_Jira" for step in guarded.steps))

    def test_grader_requires_goal_sources(self):
        config = KnowledgeAgentConfig(
            min_evidence=1, min_source_types=1, min_best_score=0.0,
            min_query_coverage=0.0, min_grade_score=0.0,
        )
        grade = grade_evidence(
            query="power failure event",
            results=[{"source_type": "jira", "content": "power failure event", "score": 0.8}],
            config=config,
            required_sources=["faiss", "jira"],
        )
        self.assertFalse(grade.sufficient)
        self.assertEqual(grade.missing_required_sources, ["faiss"])

    def test_ollama_zero_result_executes_rules_rescue(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()

            def empty_semantic_jira(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                results = [] if kwargs.get("search_mode") == "semantic" else [{
                    "rank": 1, "source_type": "jira", "ref_id": "METERVOLTA-42",
                    "content": "known power failure event issue", "score": 0.7,
                }]
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira",
                    "analysis_id": kwargs["analysis_id"], "results": results,
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_jira = empty_semantic_jira
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "bad_zero",
                    "steps": [{
                        "tool": "Search_Jira", "query": "power failure after restart",
                        "mode": "semantic", "top_k": 5,
                        "metadata_filters": {}, "reason": "history",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001", question="power failure event after restart",
                goal="Find evidence", output_root=td, engine="loop",
                adapters=adapters, planner=planner, planner_backend="ollama",
                planner_model="fake", max_iterations=1,
                min_evidence=1, min_query_coverage=0.0, min_grade_score=0.0,
            )
            self.assertGreaterEqual(result["rescue_count"], 1)
            self.assertIn("ollama_zero_result_rescue_rules", result["effective_planner_backends"])
            self.assertTrue(any("zero evidence" in warning for warning in result["warnings"]))
            self.assertTrue(result["selected_evidence"])

    def test_ollama_missing_required_source_executes_source_rescue(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()
            faiss_calls = {"count": 0}

            def faiss_empty_then_success(**kwargs):
                env.calls.append(("Search_FAISS", dict(kwargs)))
                faiss_calls["count"] += 1
                results = [] if faiss_calls["count"] == 1 else [{
                    "rank": 1, "source_type": "spec", "ref_id": "spec-1",
                    "content": "specification requires the power failure event", "score": 0.8,
                }]
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_FAISS",
                    "analysis_id": kwargs["analysis_id"], "results": results,
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_faiss = faiss_empty_then_success
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "jira_only",
                    "steps": [{
                        "tool": "Search_Jira", "query": "power failure after restart",
                        "mode": "text", "top_k": 5,
                        "metadata_filters": {}, "reason": "history",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Why is the power failure event missing after restart?",
                goal="Find product rules/specifications and similar historical Jira incidents",
                output_root=td, engine="loop", adapters=adapters,
                planner=planner, planner_backend="ollama", planner_model="fake",
                max_iterations=1, min_evidence=2, min_query_coverage=0.0,
                min_best_score=0.0, min_grade_score=0.0,
                unfiltered_retry_on_zero=False,
            )
            self.assertGreaterEqual(faiss_calls["count"], 2)
            self.assertIn("ollama_missing_source_rescue_rules", result["effective_planner_backends"])
            self.assertEqual(result["final_grade"]["missing_required_sources"], [])


    def test_metadata_guardrail_removes_unsupported_filters(self):
        jira_filters, jira_actions = sanitize_metadata_filters(
            "Search_Jira",
            {
                "product": "volta",
                "meter_type": "MX100",
                "analysis_id": "local_e2e",
                "event": "power failure",
                "action": "missing after restart",
                "context": "restart",
                "issue": "event not logged",
                "issue_key": "starts_with('VOLTA-')",
                "priority": "starts_with('High')",
            },
        )
        self.assertEqual(jira_filters, {"product": "volta", "meter_type": "MX100"})
        self.assertTrue(any("analysis_id" in action for action in jira_actions))
        self.assertTrue(any("ambiguous" in action for action in jira_actions))
        self.assertTrue(any("invalid" in action for action in jira_actions))

        faiss_filters, faiss_actions = sanitize_metadata_filters(
            "Search_FAISS",
            {
                "product": "volta",
                "meter_type": "MX100",
                "analysis_id": "local_e2e",
                "field": "error_code",
                "value": "FW_VERIFICATION_FAILED",
            },
        )
        self.assertEqual(faiss_filters, {"meter_type": "MX100"})
        self.assertTrue(any("product" in action for action in faiss_actions))

    def test_exact_jira_issue_key_clears_all_filters(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1,
            goal="Find this exact Jira incident",
            question="Explain METERVOLTA-5465",
            strategy="llm", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira", query="METERVOLTA-5465",
                mode="exact", top_k=1,
                metadata_filters={
                    "product": "volta", "meter_type": "MX100",
                    "analysis_id": "local_e2e",
                },
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {"question": plan.question, "goal": plan.goal, "iteration": 1},
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].metadata_filters, {})
        self.assertTrue(any("exact issue-key" in action for action in guarded.guardrail_actions))

    def test_guardrail_does_not_repeat_same_failed_filtered_request(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=2,
            goal="Find historical incidents",
            question="Why is the power failure event missing after restart?",
            strategy="repeat", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira",
                query="power failure event missing after restart",
                mode="text", top_k=8,
                metadata_filters={"product": "volta", "meter_type": "MX100"},
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question, "goal": plan.goal, "iteration": 2,
                "previous_attempts": [{
                    "tool": "Search_Jira",
                    "query": "power failure event missing after restart",
                    "mode": "text",
                    "metadata_filters": {"product": "volta", "meter_type": "MX100"},
                    "result_count": 0,
                }],
            },
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].metadata_filters, {})
        self.assertTrue(any("same zero-result request" in action for action in guarded.guardrail_actions))


    def test_successful_unfiltered_retry_marks_filter_keys_as_restrictive(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=2,
            goal="Find historical incidents",
            question="power failure event after restart",
            strategy="adapt", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira",
                query="similar power failure incidents",
                mode="text", top_k=8,
                metadata_filters={"product": "volta", "meter_type": "MX100"},
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question, "goal": plan.goal, "iteration": 2,
                "previous_attempts": [{
                    "tool": "Search_Jira",
                    "query": "power failure event missing after restart",
                    "mode": "text",
                    "metadata_filters": {},
                    "original_metadata_filters": {"product": "volta", "meter_type": "MX100"},
                    "result_count": 4,
                    "retry_type": "filtered_zero_retry_unfiltered",
                }],
            },
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].metadata_filters, {})
        self.assertTrue(any("proven restrictive" in action for action in guarded.guardrail_actions))

    def test_unfiltered_retry_succeeds_without_rule_rescues(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()

            def jira_zero_when_filtered(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                results = [] if kwargs.get("metadata_filters") else [{
                    "rank": 1, "source_type": "jira", "ref_id": "METERVOLTA-5465",
                    "issue_key": "METERVOLTA-5465",
                    "content": "power failure event log record is missing after restart",
                    "score": 0.9,
                }]
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira",
                    "analysis_id": kwargs["analysis_id"], "results": results,
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_jira = jira_zero_when_filtered
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "filtered",
                    "steps": [{
                        "tool": "Search_Jira",
                        "query": "power failure event missing after restart",
                        "mode": "text", "top_k": 8,
                        "metadata_filters": {"product": "volta", "meter_type": "MX100"},
                        "reason": "history",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Why is the power failure event missing after restart?",
                goal="Find historical Jira incidents",
                output_root=td, engine="loop", adapters=adapters,
                planner=planner, planner_backend="ollama", planner_model="fake",
                max_iterations=1, min_evidence=1, min_query_coverage=0.0,
                min_best_score=0.0, min_grade_score=0.0,
                zero_result_rescue_to_rules=False,
                missing_source_rescue_to_rules=False,
            )
            self.assertEqual(result["status"], "success")
            self.assertEqual(result["rescue_count"], 0)
            retries = [
                row for row in result["tool_outputs"]
                if row.get("retry_type") == "filtered_zero_retry_unfiltered"
            ]
            self.assertEqual(len(retries), 1)
            self.assertEqual(retries[0]["result_count"], 1)
            self.assertTrue(any("retried without filters" in warning for warning in result["warnings"]))

    def test_exact_issue_key_works_without_rescues_or_unfiltered_retry(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()

            def exact_jira_requires_empty_filters(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                results = []
                if kwargs.get("query") == "METERVOLTA-5465" and not kwargs.get("metadata_filters"):
                    results = [{
                        "rank": 1, "source_type": "jira", "ref_id": "METERVOLTA-5465",
                        "issue_key": "METERVOLTA-5465",
                        "content": "No records are found under the power failure event log.",
                        "score": 1.0,
                    }]
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira",
                    "analysis_id": kwargs["analysis_id"], "results": results,
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_jira = exact_jira_requires_empty_filters
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "exact",
                    "steps": [{
                        "tool": "Search_Jira", "query": "METERVOLTA-5465",
                        "mode": "exact", "top_k": 1,
                        "metadata_filters": {
                            "product": "volta", "meter_type": "MX100",
                            "analysis_id": "local_e2e",
                        },
                        "reason": "exact issue",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001", question="Explain METERVOLTA-5465",
                goal="Find this exact Jira incident", output_root=td,
                engine="loop", adapters=adapters, planner=planner,
                planner_backend="ollama", planner_model="fake",
                max_iterations=1, min_evidence=1, min_query_coverage=0.0,
                min_best_score=0.0, min_grade_score=0.0,
                zero_result_rescue_to_rules=False,
                missing_source_rescue_to_rules=False,
                unfiltered_retry_on_zero=False,
            )
            self.assertEqual(result["status"], "success")
            jira_calls = [kwargs for name, kwargs in env.calls if name == "Search_Jira"]
            self.assertEqual(jira_calls[0]["metadata_filters"], {})
            self.assertEqual(result["rescue_count"], 0)

    def test_disabling_unfiltered_retry_preserves_zero_result(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()

            def always_empty_jira(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira",
                    "analysis_id": kwargs["analysis_id"], "results": [],
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_jira = always_empty_jira
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "filtered",
                    "steps": [{
                        "tool": "Search_Jira", "query": "power failure restart",
                        "mode": "text", "top_k": 8,
                        "metadata_filters": {"product": "volta"},
                        "reason": "history",
                    }],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001", question="power failure restart",
                goal="Find Jira incidents", output_root=td, engine="loop",
                adapters=adapters, planner=planner, planner_backend="ollama",
                planner_model="fake", max_iterations=1,
                zero_result_rescue_to_rules=False,
                missing_source_rescue_to_rules=False,
                unfiltered_retry_on_zero=False,
            )
            self.assertEqual(result["status"], "partial")
            self.assertFalse(any(row.get("retry_type") for row in result["tool_outputs"]))

    def test_missing_question_fails(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            env.state["request"]["user_goal"] = None
            with self.assertRaises(ValueError):
                run_knowledge_agent(
                    analysis_id="run_001", output_root=td, engine="loop", adapters=env.adapters()
                )

    def test_module_and_script_help(self):
        module = subprocess.run(
            [sys.executable, "-m", "meterwatch.knowledge.agent.tool", "--help"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(module.returncode, 0, module.stderr)
        direct = subprocess.run(
            [sys.executable, "-m", "meterwatch.knowledge.agent", "--help"],
            cwd=ROOT, capture_output=True, text=True,
        )
        self.assertEqual(direct.returncode, 0, direct.stderr)

    def test_cli_escapes_unicode_for_legacy_windows_console(self):
        output_bytes = io.BytesIO()
        windows_console = io.TextIOWrapper(output_bytes, encoding="cp1252", errors="strict")
        try:
            with mock.patch(
                "meterwatch.knowledge.agent.tool.run_knowledge_agent",
                return_value={"status": "success", "text": "phase φ"},
            ), contextlib.redirect_stdout(windows_console):
                exit_code = knowledge_agent_main(["run", "--analysis-id", "run_001"])
            windows_console.flush()
            self.assertEqual(exit_code, 0)
            self.assertIn(b"\\u03c6", output_bytes.getvalue())
        finally:
            windows_console.detach()


if __name__ == "__main__":
    unittest.main()
