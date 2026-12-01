from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state, get_analysis_state, update_analysis_state
from meterwatch.memory.analysis_state.integration import (
    complete_tool_run,
    register_log_units,
    register_non_log_units,
    register_tool_output,
    start_tool_run,
)
from meterwatch.memory.analysis_state.store import state_path
from meterwatch.knowledge.agent.tool import run_knowledge_agent
from meterwatch.knowledge.agent.adapters import KnowledgeAgentAdapters
from meterwatch.knowledge.agent.planner import RuleBasedPlanner
from tests.test_knowledge_agent import FakeEnvironment
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class SharedMemoryV3AdapterTests(unittest.TestCase):
    def _real_adapters(self, root: Path) -> tuple[KnowledgeAgentAdapters, FakeEnvironment]:
        fake = FakeEnvironment(root)
        adapters = KnowledgeAgentAdapters(
            get_state=get_analysis_state,
            update_state=update_analysis_state,
            register_tool_output=register_tool_output,
            state_path=state_path,
            start_tool_run=start_tool_run,
            complete_tool_run=complete_tool_run,
            search_faiss=fake.search_faiss,
            search_jira=fake.search_jira,
            expand_evidence_context=fake.expand,
            rerank_evidence=fake.rerank,
        )
        return adapters, fake

    def _init(self, root: Path, analysis_id: str = "ka_v3_test") -> Path:
        create_analysis_state(
            analysis_id=analysis_id,
            output_root=root,
            product="volta",
            meter_id="MTR1030712345671",
            meter_type="MX100",
            user_goal="Validate Knowledge Agent Shared Memory v3 routing",
            overwrite=True,
        )
        return state_path(root, analysis_id)

    def _register_log(self, root: Path, analysis_id: str, unit_id: str = "seq_00000") -> None:
        path = root / "log_units.jsonl"
        row = {
            "analysis_id": analysis_id,
            "analysis_unit_id": unit_id,
            "sequence_index": 0,
            "start_event_index": 0,
            "end_event_index": 19,
            "event_indices": list(range(20)),
            "window_size": 20,
            "stride": 5,
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        register_log_units(state_path=state_path(root, analysis_id), log_units_jsonl=path)

    def _register_non_log(self, root: Path, analysis_id: str, unit_id: str = "aux_test_0000") -> None:
        path = root / "non_log_units.jsonl"
        row = {
            "analysis_id": analysis_id,
            "analysis_unit_id": unit_id,
            "block_name": "Load_Profile_With_Period_1",
            "chunk": {
                "file_name": "Load_Profile_With_Period_1.json",
                "chunk_index": 0,
                "start_row": 0,
                "end_row_exclusive": 20,
            },
        }
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        register_non_log_units(state_path=state_path(root, analysis_id), non_log_units_jsonl=path)

    def _register_query_builder_output(self, root: Path, analysis_id: str, unit_id: str) -> tuple[str, str]:
        question = "Why is the power failure event missing after restart?"
        goal = "Find product rules and similar historical incidents"
        output = root / analysis_id / "rag" / "reanalysis" / f"query_{unit_id}_independent.json"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps({
            "status": "success",
            "tool": "Sequence_Query_Builder",
            "analysis_id": analysis_id,
            "analysis_unit_id": unit_id,
            "iteration": 1,
            "question": question,
            "goal": goal,
        }), encoding="utf-8")
        register_tool_output(
            state_path=state_path(root, analysis_id),
            tool_name="Sequence_Query_Builder",
            output_json=output,
            analysis_unit_id=unit_id,
            iteration=1,
            phase="phase1",
        )
        return question, goal

    def test_log_unit_reads_query_builder_artifact_without_shared_memory_writes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "ka_v3_log"
            self._init(root, analysis_id)
            self._register_log(root, analysis_id)
            question, goal = self._register_query_builder_output(root, analysis_id, "seq_00000")
            adapters, _ = self._real_adapters(root)
            before = snapshot_shared_memory(root, analysis_id)

            result = run_knowledge_agent(
                analysis_id=analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=1,
                analysis_phase="phase1",
                output_root=root,
                engine="loop",
                adapters=adapters,
                planner=RuleBasedPlanner(),
                max_iterations=1,
                min_evidence=2,
                min_query_coverage=0.2,
                min_grade_score=0.35,
                overwrite_agent_output=True,
            )
            self.assertEqual(result["question"], question)
            self.assertEqual(result["goal"], goal)
            self.assertTrue(Path(result["output_file"]).is_file())
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, analysis_id)
            )

    def test_non_log_unit_output_does_not_mutate_shared_memory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "ka_v3_aux"
            self._init(root, analysis_id)
            self._register_non_log(root, analysis_id)
            adapters, _ = self._real_adapters(root)
            before = snapshot_shared_memory(root, analysis_id)

            result = run_knowledge_agent(
                analysis_id=analysis_id,
                analysis_unit_id="aux_test_0000",
                analysis_iteration=1,
                analysis_phase="phase1",
                question="What documented semantics apply to LP1 Status values in this load-profile block?",
                goal="Retrieve product rules and historical evidence relevant to LP status interpretation",
                output_root=root,
                engine="loop",
                adapters=adapters,
                planner=RuleBasedPlanner(),
                max_iterations=1,
                min_evidence=2,
                min_query_coverage=0.1,
                min_grade_score=0.2,
                overwrite_agent_output=True,
            )
            self.assertEqual(result["analysis_unit_id"], "aux_test_0000")
            self.assertTrue(Path(result["output_file"]).is_file())
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, analysis_id)
            )

    def test_guided_iteration_two_output_does_not_create_shared_iteration(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "ka_v3_i2"
            self._init(root, analysis_id)
            self._register_log(root, analysis_id)
            adapters, _ = self._real_adapters(root)
            before = snapshot_shared_memory(root, analysis_id)

            result = run_knowledge_agent(
                analysis_id=analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=2,
                analysis_phase="guided_reanalysis",
                question="Find additional product evidence for this event sequence",
                goal="Extend evidence for guided reanalysis",
                output_root=root,
                engine="loop",
                adapters=adapters,
                planner=RuleBasedPlanner(),
                max_iterations=1,
                min_evidence=2,
                min_query_coverage=0.1,
                min_grade_score=0.2,
                overwrite_agent_output=True,
            )
            self.assertEqual(result["iteration"], 2)
            self.assertEqual(result["phase"], "guided_reanalysis")
            self.assertTrue(Path(result["output_file"]).is_file())
            assert_external_journals_updated(
                self, before, snapshot_shared_memory(root, analysis_id)
            )

    def test_unknown_v3_unit_is_rejected_before_retrieval(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            analysis_id = "ka_v3_missing"
            self._init(root, analysis_id)
            adapters, fake = self._real_adapters(root)
            before = snapshot_shared_memory(root, analysis_id)
            with self.assertRaises(KeyError):
                run_knowledge_agent(
                    analysis_id=analysis_id,
                    analysis_unit_id="seq_missing",
                    question="Find evidence",
                    goal="Find evidence",
                    output_root=root,
                    engine="loop",
                    adapters=adapters,
                    planner=RuleBasedPlanner(),
                    max_iterations=1,
                )
            self.assertFalse(any(name.startswith("Search_") for name, _ in fake.calls))
            assert_external_journals_updated(
                self,
                before,
                snapshot_shared_memory(root, analysis_id),
                artifact=False,
                error=True,
            )


if __name__ == "__main__":
    unittest.main()
