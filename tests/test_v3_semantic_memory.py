from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from meterwatch.knowledge.agent.tool import run_knowledge_agent
from meterwatch.knowledge.agent.grader import grade_evidence
from meterwatch.knowledge.agent.models import KnowledgeAgentConfig, RetrievalPlan, RetrievalStep
from meterwatch.knowledge.agent.planner_guardrails import apply_plan_guardrails
from meterwatch.knowledge.agent.request_analysis import analyze_request
from meterwatch.knowledge.agent.runtime import _postprocess_evidence
from meterwatch.knowledge.agent.semantic_memory import initial_semantic_memory, update_semantic_memory

from tests.test_knowledge_agent import FakeEnvironment


class SemanticMemoryV3Tests(unittest.TestCase):
    def setUp(self):
        self.state = {"request": {"product": "volta", "meter_type": "MX100"}}

    def test_ambiguous_event_request_requires_clarification(self):
        profile = analyze_request(
            question="Why was the event not generated?",
            goal="Find the possible product rule and historical explanations",
            state=self.state,
        )
        self.assertTrue(profile["clarification_required"])
        self.assertIn("event_id_or_name", profile["clarification_fields"])

    def test_multi_part_request_requires_both_sources(self):
        profile = analyze_request(
            question=(
                "What should normally happen after a four-minute power down, what happened in "
                "METERVOLTA-5465, and which other Jira issues report the same behavior?"
            ),
            goal="Compare expected product behavior, the exact incident, and similar historical cases",
            state=self.state,
        )
        self.assertEqual(set(profile["required_sources"]), {"faiss", "jira"})
        self.assertEqual(
            {row["id"] for row in profile["subgoals"]},
            {"exact_issue", "product_behavior", "similar_incidents"},
        )

    def test_ungrounded_metadata_values_are_removed(self):
        plan = RetrievalPlan(
            plan_id="p",
            iteration=1,
            goal="Retrieve expected behavior",
            question="What should happen after a four-minute power down on MX100?",
            strategy="x",
            planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s",
                tool="Search_FAISS",
                query="power down behavior",
                mode="semantic",
                top_k=8,
                metadata_filters={
                    "meter_type": "MX100",
                    "event_code": "POWER_DOWN_4MIN",
                    "event_name": "Power Down Recovery",
                    "spec_file": "MX100-POWER-EVENTS-SPEC.pdf",
                },
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question,
                "goal": plan.goal,
                "product": "volta",
                "meter_type": "MX100",
                "semantic_memory": {},
            },
            faiss_top_k=8,
            jira_top_k=8,
        )
        filters = guarded.steps[0].metadata_filters
        self.assertEqual(filters, {"meter_type": "MX100"})
        self.assertTrue(any("ungrounded" in action for action in guarded.guardrail_actions))

    def test_issue_key_integrity_and_tool_routing(self):
        plan = RetrievalPlan(
            plan_id="p",
            iteration=1,
            goal="Verify the candidate key",
            question="Could this be something like METERVOLTA-1234?",
            strategy="x",
            planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_FAISS", query="METERVOLTA-123", mode="exact",
                top_k=8, metadata_filters={"issue_key": "METERVOLTA-1234"},
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question,
                "goal": plan.goal,
                "product": "volta",
                "meter_type": "MX100",
                "semantic_memory": {
                    "source_issue_key": "METERVOLTA-1234",
                    "subgoals": [{"id": "historical_incidents", "source": "jira", "required": True, "status": "pending"}],
                },
            },
            faiss_top_k=8,
            jira_top_k=8,
        )
        step = guarded.steps[0]
        self.assertEqual((step.tool, step.mode, step.query), ("Search_Jira", "exact", "METERVOLTA-1234"))
        self.assertEqual(step.metadata_filters, {})

    def test_similarity_search_is_not_pinned_to_source_issue(self):
        plan = RetrievalPlan(
            plan_id="p",
            iteration=1,
            goal="Find similar incidents",
            question="Find incidents similar to METERVOLTA-5465, excluding it",
            strategy="x",
            planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_Jira", query="missing power failure log",
                mode="text", top_k=8,
                metadata_filters={"issue_key": "METERVOLTA-5465", "meter_type": "MX100"},
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question,
                "goal": plan.goal,
                "product": "volta",
                "meter_type": "MX100",
                "semantic_memory": {
                    "source_issue_key": "METERVOLTA-5465",
                    "subgoals": [{"id": "similar_incidents", "source": "jira", "required": True, "status": "pending"}],
                },
            },
            faiss_top_k=8,
            jira_top_k=8,
        )
        self.assertNotIn("issue_key", guarded.steps[0].metadata_filters)

    def test_semantic_memory_extracts_ticket_symptoms_and_product_conflict(self):
        memory = initial_semantic_memory(
            question="Explain METERVOLTA-5465 using NORDA product documentation",
            goal="Find the issue and related NORDA specifications",
            state=self.state,
        )
        row = {
            "source_type": "jira",
            "ref_id": "METERVOLTA-5465",
            "content": (
                "[METERVOLTA-5465] [VOLTA][MX100]: No record under power failure event log\n"
                "Expected: events 1 and 2 and duration are added\n"
                "Result: events 1 and 2 are displayed OK; no record is added under Power Failure Event Log KO"
            ),
            "metadata": {"products": ["VOLTA"], "meter_types": ["MX100"]},
            "rerank_score": 0.8,
        }
        memory = update_semantic_memory(memory, evidence=[row], iteration=1)
        self.assertEqual(memory["source_ticket"]["issue_key"], "METERVOLTA-5465")
        self.assertTrue(memory["symptoms"])
        self.assertTrue(memory["product_context"]["conflict"])

    def test_exact_identifier_not_found_is_a_critical_gap(self):
        memory = initial_semantic_memory(
            question="What does POWER_FAILURE_XYZ_ERROR mean on an MX100 meter?",
            goal="Find its exact definition and related incidents",
            state=self.state,
        )
        memory = update_semantic_memory(
            memory,
            tool_outputs=[{
                "tool": "Search_FAISS", "query": "POWER_FAILURE_XYZ_ERROR",
                "mode": "exact", "result_count": 0,
            }],
            evidence=[{
                "source_type": "event", "ref_id": "1", "content": "Power down event", "rerank_score": 0.8,
            }],
            iteration=1,
        )
        grade = grade_evidence(
            query="What does POWER_FAILURE_XYZ_ERROR mean on an MX100 meter?",
            results=[{"source_type": "event", "content": "Power down event", "rerank_score": 0.8}],
            config=KnowledgeAgentConfig(min_evidence=1, min_query_coverage=0.0, min_grade_score=0.0),
            required_sources=["faiss"],
            semantic_memory=memory,
        )
        self.assertFalse(grade.sufficient)
        self.assertTrue(any("exact technical identifier" in gap.lower() for gap in grade.critical_gaps))

    def test_distinct_similar_incident_completes_subgoal(self):
        memory = initial_semantic_memory(
            question="Find incidents similar to METERVOLTA-5465, excluding METERVOLTA-5465 itself",
            goal="Find other Jira incidents with the same symptoms",
            state=self.state,
        )
        source = {
            "source_type": "jira", "ref_id": "METERVOLTA-5465", "rerank_score": 0.9,
            "content": "No record is added under Power Failure Event Log; events 1 and 2 are displayed.",
            "metadata": {"products": ["VOLTA"], "meter_types": ["MX100"]},
        }
        similar = {
            "source_type": "jira", "ref_id": "METERVOLTA-3621", "rerank_score": 0.8,
            "content": "No entries in power failure event log and long power failure counter is not incremented.",
        }
        memory = update_semantic_memory(memory, evidence=[source, similar], iteration=1)
        status = {row["id"]: row["status"] for row in memory["subgoals"]}
        self.assertEqual(status["similar_incidents"], "completed")

    def test_source_issue_is_excluded_for_similarity_only_output(self):
        memory = initial_semantic_memory(
            question="Find incidents similar to METERVOLTA-5465, excluding METERVOLTA-5465 itself",
            goal="Find other Jira incidents with the same symptoms",
            state=self.state,
        )
        memory = update_semantic_memory(memory, evidence=[{
            "source_type": "jira", "ref_id": "METERVOLTA-5465",
            "content": "No record is added under Power Failure Event Log.",
            "metadata": {"products": ["VOLTA"]},
        }])
        rows = _postprocess_evidence([
            {"source_type": "jira", "ref_id": "METERVOLTA-5465", "content": "No record is added under Power Failure Event Log", "rerank_score": 0.9},
            {"source_type": "jira", "ref_id": "METERVOLTA-3621", "content": "No entries in power failure event log", "rerank_score": 0.8},
        ], memory, top_k=8)
        self.assertNotIn("METERVOLTA-5465", {row["ref_id"] for row in rows})

    def test_end_to_end_output_contains_semantic_memory(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Why is the power failure event missing after restart?",
                output_root=td,
                engine="loop",
                adapters=env.adapters(),
                max_iterations=2,
                min_evidence=2,
                min_query_coverage=0.1,
                min_grade_score=0.2,
            )
            self.assertIn("semantic_memory", result)
            self.assertGreaterEqual(result["evidence_history_count"], 1)
            self.assertIn("planner_summary", result["semantic_memory"])

    def test_numeric_event_code_is_canonicalized_to_event_id(self):
        plan = RetrievalPlan(
            plan_id="p", iteration=1, goal="Find exact definition",
            question="What is event 51 on MX100?", strategy="x", planner_backend="ollama",
            steps=[RetrievalStep(
                step_id="s", tool="Search_FAISS", query="event 51", mode="exact",
                top_k=8, metadata_filters={"event_code": "51", "meter_type": "MX100"},
            )],
        )
        guarded = apply_plan_guardrails(
            plan,
            {
                "question": plan.question, "goal": plan.goal, "product": "volta",
                "meter_type": "MX100", "technical_terms": ["event 51"],
                "semantic_memory": {"subgoals": [{"id": "exact_definition", "source": "faiss", "required": True, "status": "pending"}]},
            },
            faiss_top_k=8, jira_top_k=8,
        )
        self.assertEqual(guarded.steps[0].metadata_filters["event_id"], 51)
        self.assertNotIn("event_code", guarded.steps[0].metadata_filters)

    def test_ambiguous_request_defers_all_retrieval(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Why was the event not generated?",
                goal="Find the possible product rule and historical explanations",
                output_root=td,
                engine="loop",
                adapters=env.adapters(),
                max_iterations=3,
                overwrite_agent_output=True,
            )
            self.assertEqual(result["status"], "partial")
            self.assertTrue(result["clarification_required"])
            self.assertEqual(result["final_grade"]["next_action"], "request_clarification")
            self.assertFalse(any(name.startswith("Search_") for name, _ in env.calls))


if __name__ == "__main__":
    unittest.main()
