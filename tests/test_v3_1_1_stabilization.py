from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.knowledge.agent.tool import run_knowledge_agent
from meterwatch.knowledge.agent.grader import grade_evidence
from meterwatch.knowledge.agent.models import KnowledgeAgentConfig, RetrievalPlan, RetrievalStep
from meterwatch.knowledge.agent.planner import OllamaPlanner
from meterwatch.knowledge.agent.request_analysis import analyze_request
from meterwatch.knowledge.agent.runtime import (
    _postprocess_evidence,
    _prune_plan_with_semantic_memory,
    _restore_expanded_context,
)
from meterwatch.knowledge.agent.semantic_memory import (
    initial_semantic_memory,
    symptom_match_details,
    update_semantic_memory,
)
from tests.test_knowledge_agent import FakeEnvironment


SOURCE_5465 = {
    "source_type": "jira",
    "ref_id": "METERVOLTA-5465",
    "issue_key": "METERVOLTA-5465",
    "content": (
        "[METERVOLTA-5465] No record are found under power failure event log. "
        "Do power down during 4 min. Power on meter. Event 1 and 2 are displayed, "
        "but no record is added under Power Failure Event Log."
    ),
    "score": 1.0,
    "metadata": {"products": ["VOLTA"], "meter_types": ["MX100", "MX300"]},
}

SIMILAR_3621 = {
    "source_type": "jira",
    "ref_id": "METERVOLTA-3621",
    "issue_key": "METERVOLTA-3621",
    "content": (
        "Number of long power failure is not incrementing. Turn Off the meter, wait 40 sec, "
        "Turn On the meter. No entries in power failure event log."
    ),
    "score": 0.12,
    "metadata": {"products": ["VOLTA"], "meter_types": ["MX100"]},
}

WATCHDOG_4986 = {
    "source_type": "jira",
    "ref_id": "METERVOLTA-4986",
    "issue_key": "METERVOLTA-4986",
    "content": (
        "Watchdog Alarm and Neutral Current Exceedance observed on endurance wall. "
        "A watchdog alarm triggered a power curve spike and neutral current exceed event."
    ),
    "score": 0.6,
    "metadata": {"products": ["VOLTA"], "meter_types": ["MX100", "MX300"]},
}

DOC_4279 = {
    "source_type": "jira",
    "ref_id": "METERVOLTA-4279",
    "issue_key": "METERVOLTA-4279",
    "content": "Update Certification mode object on data model DM 0.14.",
    "score": 0.55,
    "metadata": {"products": ["VOLTA"], "meter_types": ["MX100", "MX300"]},
}


class StabilizationV311Tests(unittest.TestCase):
    def setUp(self):
        self.state = {"request": {"product": "volta", "meter_type": "MX100"}}

    def _source_memory(self, *, multi_part: bool = False):
        question = (
            "What should normally happen after a four-minute power down, what happened in "
            "METERVOLTA-5465, and which other Jira issues report the same behavior?"
            if multi_part
            else "Find incidents similar to METERVOLTA-5465, excluding METERVOLTA-5465 itself"
        )
        goal = (
            "Compare expected product behavior, the exact incident, and similar historical cases"
            if multi_part
            else "Find other Jira incidents with the same symptoms"
        )
        memory = initial_semantic_memory(question=question, goal=goal, state=self.state)
        return update_semantic_memory(
            memory,
            tool_outputs=[{
                "tool": "Search_Jira", "query": "METERVOLTA-5465", "mode": "exact", "result_count": 1,
            }],
            evidence=[SOURCE_5465],
            iteration=1,
            classify_evidence=False,
            evaluate_subgoals=False,
        )

    def test_exact_not_found_instruction_creates_only_exact_subgoal(self):
        profile = analyze_request(
            question="Explain Jira issue METERVOLTA-999999",
            goal=(
                "Verify whether this exact Jira issue exists and retrieve its details; when it does not "
                "exist, report it as not found without treating unrelated incidents as the requested issue"
            ),
            state=self.state,
        )
        self.assertTrue(profile["exact_issue_lookup_only"])
        self.assertFalse(profile["allow_semantic_broadening"])
        self.assertFalse(profile["asks_historical_incidents"])
        self.assertEqual([row["id"] for row in profile["subgoals"]], ["exact_issue"])

    def test_exact_issue_not_found_does_not_trigger_rescue(self):
        with tempfile.TemporaryDirectory() as td:
            env = FakeEnvironment(Path(td))
            adapters = env.adapters()

            def empty_jira(**kwargs):
                env.calls.append(("Search_Jira", dict(kwargs)))
                return env._write(kwargs["output_file"], {
                    "status": "success", "tool": "Search_Jira", "results": [],
                    "output_file": str(kwargs["output_file"]),
                })

            adapters.search_jira = empty_jira
            planner = OllamaPlanner(
                model="fake",
                client=lambda payload: {"message": {"content": json.dumps({
                    "strategy": "exact_then_broad",
                    "steps": [
                        {"tool": "Search_Jira", "query": "METERVOLTA-999999", "mode": "exact", "top_k": 1, "metadata_filters": {}, "reason": "exact"},
                        {"tool": "Search_Jira", "query": "related incidents", "mode": "text", "top_k": 8, "metadata_filters": {}, "reason": "broad"},
                    ],
                    "notes": [],
                })}},
            )
            result = run_knowledge_agent(
                analysis_id="run_001",
                question="Explain Jira issue METERVOLTA-999999",
                goal=(
                    "Verify whether this exact Jira issue exists; when it does not exist, report it as not "
                    "found without treating unrelated incidents as the requested issue"
                ),
                output_root=td,
                engine="loop",
                adapters=adapters,
                planner=planner,
                planner_backend="ollama",
                planner_model="fake",
                max_iterations=3,
                zero_result_rescue_to_rules=True,
                missing_source_rescue_to_rules=True,
                unfiltered_retry_on_zero=True,
                min_evidence=1,
                min_query_coverage=0.0,
                min_best_score=0.0,
                min_grade_score=0.0,
            )
            jira_calls = [kwargs for name, kwargs in env.calls if name == "Search_Jira"]
            self.assertEqual(len(jira_calls), 1)
            self.assertEqual(jira_calls[0]["query"], "METERVOLTA-999999")
            self.assertEqual(jira_calls[0]["search_mode"], "exact")
            self.assertEqual(result["rescue_count"], 0)
            self.assertEqual(result["status"], "partial")
            self.assertEqual(result["final_grade"]["next_action"], "report_not_found")

    def test_source_ticket_is_retrieved_before_similar_search(self):
        memory = initial_semantic_memory(
            question="Find incidents similar to METERVOLTA-5465, excluding METERVOLTA-5465 itself",
            goal="Find other Jira incidents with the same symptoms",
            state=self.state,
        )
        plan = RetrievalPlan(
            plan_id="p1", iteration=1, goal="similar", question="similar",
            strategy="llm", planner_backend="ollama",
            steps=[
                RetrievalStep(step_id="a", tool="Search_Jira", query="METERVOLTA-5465", mode="exact", top_k=1, metadata_filters={}),
                RetrievalStep(step_id="b", tool="Search_Jira", query="incidents similar to METERVOLTA-5465", mode="semantic", top_k=8, metadata_filters={"issue_key": "METERVOLTA-5465"}),
            ],
        )
        pruned = _prune_plan_with_semantic_memory(plan, memory)
        self.assertEqual(len(pruned.steps), 1)
        self.assertEqual(pruned.steps[0].query, "METERVOLTA-5465")
        self.assertEqual(pruned.steps[0].mode, "exact")

    def test_power_failure_log_similarity_prioritizes_3621(self):
        memory = self._source_memory()
        rows = _postprocess_evidence(
            [WATCHDOG_4986, DOC_4279, SIMILAR_3621], memory, top_k=8
        )
        jira_refs = [row["ref_id"] for row in rows if row.get("source_type") == "jira"]
        self.assertEqual(jira_refs, ["METERVOLTA-3621"])
        self.assertTrue(rows[0]["validated_symptom_match"])
        self.assertEqual(rows[0]["evidence_role"], "similar_incident")

    def test_watchdog_and_documentation_tickets_are_not_similar(self):
        memory = self._source_memory()
        watchdog = symptom_match_details(memory["symptoms"], WATCHDOG_4986, min_core_dimensions=2)
        documentation = symptom_match_details(memory["symptoms"], DOC_4279, min_core_dimensions=2)
        self.assertFalse(watchdog["validated"])
        self.assertFalse(documentation["validated"])
        self.assertLess(watchdog["score"], symptom_match_details(memory["symptoms"], SIMILAR_3621)["score"])

    def test_source_ticket_is_excluded_from_similar_results(self):
        memory = self._source_memory()
        rows = _postprocess_evidence([SOURCE_5465, SIMILAR_3621], memory, top_k=8)
        refs = [row["ref_id"] for row in rows]
        self.assertNotIn("METERVOLTA-5465", refs)
        self.assertIn("METERVOLTA-3621", refs)

    def test_accepted_and_rejected_refs_are_disjoint(self):
        memory = initial_semantic_memory(
            question="Why is the power failure event missing after restart?",
            goal="Find similar historical incidents",
            state=self.state,
        )
        memory = update_semantic_memory(memory, evidence=[{
            "source_type": "jira", "ref_id": "X-1", "content": "power failure event missing", "semantic_relevance": 0.8,
        }])
        memory = update_semantic_memory(memory, evidence=[{
            "source_type": "jira", "ref_id": "X-1", "content": "unrelated", "semantic_relevance": 0.01, "evidence_rejected": True,
        }])
        self.assertTrue(set(memory["accepted_evidence_refs"]).isdisjoint(memory["rejected_evidence_refs"]))
        self.assertIn("X-1", memory["rejected_evidence_refs"])

    def test_expanded_content_survives_even_when_reranker_marks_content(self):
        candidates = [{
            "source_type": "jira", "ref_id": "METERVOLTA-3621", "content": "short",
            "expanded_content": "Expanded context with no entries in power failure event log.",
            "content_kind": "expanded_content", "context_document_count": 2,
        }]
        lean = [{
            "source_type": "jira", "ref_id": "METERVOLTA-3621", "content": "short",
            "content_kind": "content", "rerank_score": 0.7,
        }]
        restored = _restore_expanded_context(lean, candidates)
        self.assertEqual(restored[0]["content_kind"], "expanded_content")
        self.assertIn("no entries", restored[0]["expanded_content"])
        self.assertEqual(restored[0]["context_document_count"], 2)

    def test_multi_part_grader_rejects_unvalidated_similarity_subgoal(self):
        config = KnowledgeAgentConfig(
            min_evidence=1, min_source_types=1, min_best_score=0.0,
            min_query_coverage=0.0, min_grade_score=0.0,
        )
        memory = {
            "clarification_required": False,
            "product_context": {"conflict": False},
            "request_analysis": {"required_sources": ["faiss", "jira"]},
            "subgoals": [
                {"id": "exact_issue", "source": "jira", "required": True, "status": "completed", "evidence_refs": ["METERVOLTA-5465"]},
                {"id": "product_behavior", "source": "faiss", "required": True, "status": "completed", "evidence_refs": ["2"]},
                {"id": "similar_incidents", "source": "jira", "required": True, "status": "completed", "validated": False, "evidence_refs": ["METERVOLTA-4986"]},
            ],
        }
        grade = grade_evidence(
            query="power failure event log after four-minute power down",
            results=[
                {"source_type": "jira", "ref_id": "METERVOLTA-5465", "content": "power failure event log missing", "semantic_relevance": 0.9},
                {"source_type": "event", "ref_id": "2", "content": "power down and power up rules", "semantic_relevance": 0.8},
            ],
            config=config,
            required_sources=["faiss", "jira"],
            semantic_memory=memory,
        )
        self.assertFalse(grade.sufficient)
        self.assertIn("No distinct Jira incident with the same main symptoms was found.", grade.critical_gaps)

    def test_validated_similarity_completes_subgoal_with_structured_metadata(self):
        memory = self._source_memory()
        processed = _postprocess_evidence([SIMILAR_3621, WATCHDOG_4986], memory, top_k=8)
        memory = update_semantic_memory(memory, evidence=processed, iteration=2)
        subgoal = next(row for row in memory["subgoals"] if row["id"] == "similar_incidents")
        self.assertEqual(subgoal["status"], "completed")
        self.assertTrue(subgoal["validated"])
        self.assertEqual(subgoal["evidence_refs"], ["METERVOLTA-3621"])
        self.assertEqual(subgoal["validation_method"], "structured_symptom_signature")


if __name__ == "__main__":
    unittest.main()
