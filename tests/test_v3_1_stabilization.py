from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from meterwatch.knowledge.agent.tool import run_knowledge_agent
from meterwatch.knowledge.agent.models import RetrievalPlan, RetrievalStep
from meterwatch.knowledge.agent.request_analysis import analyze_request
from meterwatch.knowledge.agent.runtime import (
    _prune_plan_with_semantic_memory,
    _restore_expanded_context,
)
from meterwatch.knowledge.agent.semantic_memory import (
    initial_semantic_memory,
    symptom_similarity,
    update_semantic_memory,
)
from tests.test_knowledge_agent import FakeEnvironment


class StabilizationV31Tests(unittest.TestCase):
    def setUp(self):
        self.state = {"request": {"product": "volta", "meter_type": "MX100"}}

    def test_prefixed_ambiguous_question_is_detected_from_explicit_request(self):
        profile = analyze_request(
            question="Question: Why was the event not generated?",
            goal="Find related incidents",
            state=self.state,
        )
        self.assertTrue(profile["clarification_required"])
        self.assertEqual(profile["required_sources"], [])
        self.assertEqual(profile["subgoals"], [])
        self.assertEqual(profile["products_mentioned"], [])
        self.assertIsNone(profile["meter_type"])
        self.assertEqual(profile["product_provenance"], "state_context")
        self.assertEqual(profile["meter_type_provenance"], "state_context")

    def test_ambiguity_preflight_is_independent_of_rescue_flags(self):
        outputs = []
        for rescues in (True, False):
            with tempfile.TemporaryDirectory() as td:
                env = FakeEnvironment(Path(td))
                result = run_knowledge_agent(
                    analysis_id="run_001",
                    question="Question: Why was the event not generated?",
                    goal="Find similar historical incidents",
                    output_root=td,
                    engine="loop",
                    adapters=env.adapters(),
                    max_iterations=3,
                    zero_result_rescue_to_rules=rescues,
                    missing_source_rescue_to_rules=rescues,
                    overwrite_agent_output=True,
                )
                outputs.append(result)
                self.assertEqual(result["status"], "partial")
                self.assertTrue(result["clarification_required"])
                self.assertEqual(result["final_grade"]["next_action"], "request_clarification")
                self.assertEqual(result["final_grade"]["required_sources"], [])
                self.assertEqual(result["final_grade"]["missing_required_sources"], [])
                self.assertEqual(result["tool_outputs"], [])
                self.assertFalse(any(name.startswith("Search_") for name, _ in env.calls))
        self.assertEqual(outputs[0]["final_grade"]["gaps"], outputs[1]["final_grade"]["gaps"])

    def test_query_symptoms_drive_similarity_without_source_ticket(self):
        memory = initial_semantic_memory(
            question="Why is the power failure event missing after restart?",
            goal="Find product rules and similar historical incidents",
            state=self.state,
        )
        incident = {
            "source_type": "jira",
            "ref_id": "METERVOLTA-3621",
            "content": (
                "Number of long power failure is not incrementing. Turn Off the meter, wait 40 sec, "
                "Turn On the meter. No entries in power failure event log."
            ),
            "semantic_relevance": 0.41,
            "metadata": {"products": ["VOLTA"], "meter_types": ["MX100"]},
        }
        self.assertGreaterEqual(symptom_similarity(memory["symptoms"], incident), 0.22)
        memory = update_semantic_memory(memory, evidence=[incident], iteration=1)
        statuses = {row["id"]: row for row in memory["subgoals"]}
        self.assertEqual(statuses["similar_incidents"]["status"], "completed")
        self.assertIn("METERVOLTA-3621", statuses["similar_incidents"]["evidence_refs"])
        self.assertIn("METERVOLTA-3621", memory["accepted_evidence_refs"])
        self.assertTrue(memory["confirmed_facts"])

    def test_irrelevant_faiss_event_does_not_complete_product_subgoal(self):
        memory = initial_semantic_memory(
            question="Why is the power failure event missing after restart?",
            goal="Find product rules and similar historical incidents",
            state=self.state,
        )
        rows = [
            {
                "source_type": "event",
                "ref_id": "2",
                "content": "Power Up after complete power down; power failure resume rules.",
                "semantic_relevance": 0.35,
            },
            {
                "source_type": "event",
                "ref_id": "141",
                "content": "Modem initialization failure after modem restart.",
                "semantic_relevance": 0.38,
            },
        ]
        memory = update_semantic_memory(memory, evidence=rows, iteration=1)
        status = {row["id"]: row for row in memory["subgoals"]}["product_behavior"]
        self.assertEqual(status["status"], "completed")
        self.assertIn("2", status["evidence_refs"])
        self.assertNotIn("141", status["evidence_refs"])

    def test_completed_source_and_successful_duplicates_are_pruned(self):
        plan = RetrievalPlan(
            plan_id="p2",
            iteration=2,
            goal="Find product rules and similar historical incidents",
            question="Why is the power failure event missing after restart?",
            strategy="repeat",
            planner_backend="ollama",
            steps=[
                RetrievalStep(
                    step_id="f",
                    tool="Search_FAISS",
                    query="product rules for power failure event behavior after restart",
                    mode="hybrid",
                    top_k=8,
                    metadata_filters={},
                ),
                RetrievalStep(
                    step_id="j",
                    tool="Search_Jira",
                    query="historical incidents where power failure event is missing after restart",
                    mode="text",
                    top_k=8,
                    metadata_filters={"meter_type": "MX100"},
                ),
            ],
            required_sources=["faiss", "jira"],
        )
        memory = {
            "subgoals": [
                {"id": "product_behavior", "source": "faiss", "required": True, "status": "completed"},
                {"id": "similar_incidents", "source": "jira", "required": True, "status": "pending"},
            ],
            "symptoms": ["power failure event missing after restart", "no entry in power failure event log"],
            "request_analysis": {"effective_meter_type": "MX100"},
            "attempts_summary": [
                {
                    "tool": "Search_Jira",
                    "query": "historical incidents where power failure event is missing after restart",
                    "mode": "text",
                    "metadata_filters": {"meter_type": "MX100"},
                    "result_count": 8,
                }
            ],
        }
        pruned = _prune_plan_with_semantic_memory(plan, memory)
        self.assertTrue(pruned.steps)
        self.assertTrue(all(step.tool == "Search_Jira" for step in pruned.steps))
        self.assertNotEqual(pruned.steps[0].query, plan.steps[1].query)
        self.assertEqual(pruned.required_sources, ["jira"])

    def test_expanded_context_is_restored_after_lean_rerank_output(self):
        candidates = [{
            "source_type": "jira",
            "ref_id": "METERVOLTA-3621",
            "content": "short",
            "expanded_content": "Expanded context: no entries in power failure event log.",
            "content_kind": "expanded_content",
            "context_document_count": 1,
        }]
        rows = [{
            "source_type": "jira",
            "ref_id": "METERVOLTA-3621",
            "content": "short",
            "rerank_score": 0.8,
        }]
        restored = _restore_expanded_context(rows, candidates)
        self.assertEqual(restored[0]["content_kind"], "expanded_content")
        self.assertIn("no entries", restored[0]["expanded_content"])
        self.assertEqual(restored[0]["context_document_count"], 1)


if __name__ == "__main__":
    unittest.main()
