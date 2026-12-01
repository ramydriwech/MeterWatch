from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import (
    register_log_units,
    register_non_log_units,
)
from meterwatch.memory.analysis_state.store import JOURNAL_FILENAMES
from meterwatch.fusion.tool import BASELINE_MODEL, run_fusion
from meterwatch.fusion.memory import FusionLocalStore
from meterwatch.fusion.models import (
    FusionConfig,
    FusionInputRefs,
    FusionLLMDecision,
    FusionMemoryIteration,
    FusionMemoryState,
)
from meterwatch.fusion.runtime import (
    ConfiguredFusionLLMClient,
    build_user_prompt,
    compact_fusion_inputs,
    decide_with_llm,
    expected_assessment,
    resolve_fusion_inputs,
)
from meterwatch.memory.adapter import SharedMemoryAdapter


class StaticClient:
    def __init__(self, responses: list[object]):
        self.responses = list(responses)
        self.calls: list[dict[str, str]] = []

    def generate(self, *, system_prompt: str, user_prompt: str):
        self.calls.append({"system": system_prompt, "user": user_prompt})
        if not self.responses:
            raise RuntimeError("No mocked Fusion response remains")
        value = self.responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        return value


def _compact(
    *,
    dl: str,
    rag: str,
    knowledge: bool,
    dl_confidence: float | None = None,
    rag_confidence: float | None = None,
    detector_candidates: int = 0,
) -> dict:
    judge_verdict = {
        "anomaly": "anomaly_detected",
        "non_anomaly": "no_anomaly",
        "indeterminate": "needs_review",
    }[rag]
    return {
        "dl": {
            "verdict": dl,
            "confidence": dl_confidence,
            "event_indices": list(range(20)),
            "note": "reconstruction_error is not a probability",
        },
        "rag": {
            "query_builder": {"question": "What happened?", "goal": "Resolve the sequence."},
            "knowledge_agent": {
                "sufficient": knowledge,
                "critical_gaps": [] if knowledge else ["Missing product rule"],
            },
            "detector": {"candidate_count": detector_candidates, "detections": []},
            "llm_as_judge": {"verdict": judge_verdict, "confidence": rag_confidence},
        },
    }


def _assessment(
    *,
    dl: str,
    rag: str,
    knowledge: bool,
    fusion_confidence: float,
    dl_confidence: float | None = None,
    rag_confidence: float | None = None,
) -> dict:
    agreement = "agreement" if dl == rag and dl != "indeterminate" else (
        "disagreement" if "indeterminate" not in {dl, rag} else "indeterminate"
    )
    return {
        "dl_verdict": dl,
        "rag_verdict": rag,
        "agreement": agreement,
        "knowledge_sufficient": knowledge,
        "dl_confidence": dl_confidence,
        "rag_confidence": rag_confidence,
        "fusion_confidence": fusion_confidence,
    }


def _recommendation(action: str) -> dict:
    if action == "guided_knowledge_retrieval":
        return {
            "goal": "Resolve the missing product rule.",
            "question": "Which documented rule resolves the sequence?",
            "knowledge_gaps": ["Missing product rule"],
            "focus_evidence": ["ref"],
            "reason": "Knowledge is explicitly insufficient.",
        }
    if action == "guided_hybrid_detection":
        return {
            "conflict": "Detector and judge disagree.",
            "facts_to_reconsider": ["Recheck the documented transition."],
            "evidence_refs": ["ref"],
            "detector_guidance": "Re-evaluate the candidate against the cited transition rule.",
            "reason": "Knowledge is sufficient but evidence use is inconsistent.",
        }
    if action == "guided_dl_reanalysis":
        return {
            "reason": "The unresolved signal is close to the window boundary.",
            "focus_event_indices": [18, 19],
            "need_context_before": False,
            "need_context_after": True,
            "context_before_events": 0,
            "context_after_events": 5,
            "context_reason": "Following events may change temporal interpretation.",
        }
    raise AssertionError(action)


def _action_response(
    *,
    dl: str,
    rag: str,
    knowledge: bool,
    action: str,
    triggers: list[str],
    fusion_confidence: float = 0.55,
    dl_confidence: float | None = None,
    rag_confidence: float | None = None,
) -> dict:
    return {
        "assessment": _assessment(
            dl=dl,
            rag=rag,
            knowledge=knowledge,
            fusion_confidence=fusion_confidence,
            dl_confidence=dl_confidence,
            rag_confidence=rag_confidence,
        ),
        "phase2": {
            "required": True,
            "trigger_reasons": triggers,
            "required_action": action,
            "recommendation": _recommendation(action),
        },
        "final_result": None,
        "reason_summary": "One targeted semantic reanalysis can reduce uncertainty.",
        "evidence_refs": ["ref"],
    }


def _final_response(
    *,
    dl: str,
    rag: str,
    knowledge: bool,
    label: str,
    confidence: float,
    evidence_ref: str = "ref",
    dl_confidence: float | None = None,
    rag_confidence: float | None = None,
    final_result_source: str = "fusion_agent",
) -> dict:
    reason = "The supplied branch results and evidence support the final label."
    return {
        "assessment": _assessment(
            dl=dl,
            rag=rag,
            knowledge=knowledge,
            fusion_confidence=confidence,
            dl_confidence=dl_confidence,
            rag_confidence=rag_confidence,
        ),
        "phase2": {
            "required": False,
            "trigger_reasons": [],
            "required_action": None,
            "recommendation": None,
        },
        "final_result": {
            "label": label,
            "confidence": confidence,
            "final_result_source": final_result_source,
            "reason_summary": reason,
            "evidence_refs": [evidence_ref],
        },
        "reason_summary": reason,
        "evidence_refs": [evidence_ref],
    }


class FusionAgentDecisionTests(unittest.TestCase):
    def test_configured_client_disables_ollama_thinking_for_strict_json(self) -> None:
        client = ConfiguredFusionLLMClient(
            backend="ollama",
            model="qwen3:8b",
            host="http://localhost:11434",
            fallback_models=[],
            timeout=30,
            num_predict=256,
            temperature=0.0,
        )
        with patch(
            "meterwatch.fusion.runtime.generate_with_fallback",
            return_value=("{}", "qwen3:8b", []),
        ) as mocked_generate:
            client.generate(system_prompt="system", user_prompt="user")
        self.assertIs(mocked_generate.call_args.kwargs["think"], False)

    def test_configured_client_uses_validation_fallback_on_third_call(self) -> None:
        client = ConfiguredFusionLLMClient(
            backend="ollama",
            model="qwen3:8b",
            host="http://localhost:11434",
            fallback_models=[BASELINE_MODEL],
            timeout=30,
            num_predict=256,
            temperature=0.0,
        )
        with patch(
            "meterwatch.fusion.runtime.generate_with_fallback",
            return_value=("{}", "qwen3:8b", []),
        ) as mocked_generate:
            client.generate(system_prompt="system", user_prompt="attempt 1")
            client.generate(system_prompt="system", user_prompt="attempt 2")
            client.generate(system_prompt="system", user_prompt="attempt 3")
        model_orders = [call.kwargs["models"] for call in mocked_generate.call_args_list]
        self.assertEqual(model_orders[0], ["qwen3:8b", BASELINE_MODEL])
        self.assertEqual(model_orders[1], ["qwen3:8b", BASELINE_MODEL])
        self.assertEqual(model_orders[2], [BASELINE_MODEL, "qwen3:8b"])

    def test_prompt_contains_phase_aware_concrete_json_example(self) -> None:
        compact = _compact(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            dl_confidence=0.0,
            rag_confidence=0.65,
        )
        phase1 = json.loads(build_user_prompt(
            compact_inputs=compact,
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=0,
            config=FusionConfig(),
        ))
        phase1_example = phase1["response_example"]
        self.assertTrue(phase1_example["phase2"]["required"])
        self.assertEqual(
            phase1_example["phase2"]["required_action"],
            "guided_dl_reanalysis",
        )
        self.assertIsNone(phase1_example["final_result"])
        self.assertEqual(phase1_example["assessment"]["fusion_confidence"], 0.0)

        exhausted = json.loads(build_user_prompt(
            compact_inputs=compact,
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=3,
            config=FusionConfig(),
        ))["response_example"]
        self.assertFalse(exhausted["phase2"]["required"])
        self.assertEqual(exhausted["phase2"]["trigger_reasons"], [])
        self.assertIsNone(exhausted["phase2"]["required_action"])
        self.assertEqual(exhausted["final_result"]["label"], "anomaly")
        self.assertEqual(exhausted["final_result"]["confidence"], 0.65)
        self.assertEqual(exhausted["final_result"]["final_result_source"], "rag")

    def test_zero_dl_uses_reliable_rag_only_after_phase2_budget(self) -> None:
        compact = _compact(
            dl="anomaly", rag="anomaly", knowledge=True,
            dl_confidence=0.0, rag_confidence=0.82,
        )
        phase1 = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.82,
            dl_confidence=0.0, rag_confidence=0.82,
            final_result_source="rag",
        )
        decision, runtime, errors = self._decide(phase1, compact, phase2_iteration=0)
        self.assertTrue(decision.phase2.required)
        self.assertIsNone(decision.final_result)
        self.assertTrue(runtime.fallback_used)
        self.assertEqual(len(errors), 3)

        exhausted, runtime, errors = self._decide(
            _final_response(
                dl="anomaly", rag="anomaly", knowledge=True,
                label="anomaly", confidence=0.82,
                dl_confidence=0.0, rag_confidence=0.82,
                final_result_source="rag",
            ),
            compact,
            phase2_iteration=3,
        )
        self.assertEqual(exhausted.final_result.label, "anomaly")
        self.assertEqual(exhausted.final_result.confidence, 0.82)
        self.assertEqual(exhausted.final_result.final_result_source, "rag")
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])

    def test_zero_rag_uses_reliable_dl_after_phase2_budget(self) -> None:
        decision, runtime, errors = self._decide(
            _final_response(
                dl="non_anomaly", rag="non_anomaly", knowledge=True,
                label="non_anomaly", confidence=0.78,
                dl_confidence=0.78, rag_confidence=0.0,
                final_result_source="dl",
            ),
            _compact(
                dl="non_anomaly", rag="non_anomaly", knowledge=True,
                dl_confidence=0.78, rag_confidence=0.0,
            ),
            phase2_iteration=3,
        )
        self.assertEqual(decision.final_result.label, "non_anomaly")
        self.assertEqual(decision.final_result.confidence, 0.78)
        self.assertEqual(decision.final_result.final_result_source, "dl")
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])

    def test_exhausted_needs_review_is_replaced_when_rag_is_reliable(self) -> None:
        invalid = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="needs_review", confidence=0.0,
            dl_confidence=0.0, rag_confidence=0.75,
        )
        client = StaticClient([json.dumps(invalid)] * 3)
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=client,
            backend="ollama",
            model="mock",
            compact_inputs=_compact(
                dl="anomaly", rag="anomaly", knowledge=True,
                dl_confidence=0.0, rag_confidence=0.75,
            ),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=3,
            config=FusionConfig(),
        )
        self.assertEqual(decision.final_result.label, "anomaly")
        self.assertEqual(decision.final_result.confidence, 0.75)
        self.assertEqual(decision.final_result.final_result_source, "rag")
        self.assertTrue(runtime.fallback_used)
        self.assertEqual(len(errors), 3)

    def test_two_weak_branches_still_require_needs_review(self) -> None:
        prompt = json.loads(build_user_prompt(
            compact_inputs=_compact(
                dl="non_anomaly", rag="non_anomaly", knowledge=True,
                dl_confidence=0.45, rag_confidence=0.0,
            ),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=3,
            config=FusionConfig(),
        ))
        final = prompt["response_example"]["final_result"]
        self.assertEqual(final["label"], "needs_review")
        self.assertEqual(final["final_result_source"], "fusion_agent")

    def test_runtime_materializes_immutable_assessment_fields(self) -> None:
        compact = _compact(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            dl_confidence=0.8,
            rag_confidence=0.9,
        )
        response = _final_response(
            dl="non_anomaly",
            rag="non_anomaly",
            knowledge=False,
            label="anomaly",
            confidence=0.8,
            dl_confidence=0.1,
            rag_confidence=0.2,
        )
        decision, runtime, errors = self._decide(response, compact)
        self.assertEqual(decision.assessment.dl_verdict, "anomaly")
        self.assertEqual(decision.assessment.rag_verdict, "anomaly")
        self.assertTrue(decision.assessment.knowledge_sufficient)
        self.assertEqual(decision.assessment.dl_confidence, 0.8)
        self.assertEqual(decision.assessment.rag_confidence, 0.9)
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])

    def test_rag_confidence_comes_from_judge_not_hybrid_candidate(self) -> None:
        compact = compact_fusion_inputs({
            "dl": {
                "decision": {"is_anomaly": True, "confidence": 0.4},
                "score": {"reconstruction_error": 0.6},
            },
            "query_builder": {},
            "knowledge_agent": {"evidence_sufficient": True},
            "detector": {"detections": [{"candidate": {"confidence": 0.95}}]},
            "llm_as_judge": {"verdict": "anomaly_detected", "confidence": 0.7},
        })
        candidate = compact["rag"]["detector"]["detections"][0]
        self.assertEqual(candidate["candidate_confidence"], 0.95)
        self.assertNotIn("confidence", candidate)
        self.assertEqual(compact["rag"]["llm_as_judge"]["confidence"], 0.7)
        self.assertEqual(expected_assessment(compact)["rag_confidence"], 0.7)

    def test_compact_keeps_up_to_twenty_rag_candidates(self) -> None:
        detector_rows = [
            {"candidate": {
                "candidate_id": f"candidate-{index}",
                "title": f"Candidate {index}",
                "issue_type": "transition",
                "explanation": "Candidate explanation",
                "confidence": 0.7,
            }}
            for index in range(22)
        ]
        judged_rows = [
            {
                "candidate_id": f"candidate-{index}",
                "verdict": "true_positive",
                "judge_confidence": 0.8,
            }
            for index in range(22)
        ]
        compact = compact_fusion_inputs({
            "dl": {"decision": {"is_anomaly": True, "confidence": 0.8}},
            "query_builder": {},
            "knowledge_agent": {"evidence_sufficient": True},
            "detector": {"detections": detector_rows},
            "llm_as_judge": {
                "verdict": "anomaly_detected",
                "confidence": 0.8,
                "judged_detections": judged_rows,
            },
        })
        self.assertEqual(compact["rag"]["detector"]["candidate_count"], 22)
        self.assertEqual(len(compact["rag"]["detector"]["detections"]), 20)
        self.assertEqual(len(compact["rag"]["llm_as_judge"]["judged_detections"]), 20)

    def test_final_anomaly_materializes_multiple_rag_candidates(self) -> None:
        compact = compact_fusion_inputs({
            "dl": {
                "decision": {"is_anomaly": True, "confidence": 0.75},
                "score": {"reconstruction_error": 0.8},
            },
            "query_builder": {},
            "knowledge_agent": {"evidence_sufficient": True},
            "detector": {"detections": [
                {"candidate": {
                    "candidate_id": "candidate-1",
                    "issue_type": "transition",
                    "title": "Invalid transition",
                    "explanation": "The sequence violates the transition rule.",
                    "confidence": 0.72,
                    "span": {"start_row": 3, "end_row": 5},
                    "evidence": [{"source": "rule", "ref_id": "RULE-1"}],
                }},
                {"candidate": {
                    "candidate_id": "candidate-2",
                    "issue_type": "temporal_anomaly",
                    "title": "Unexpected temporal gap",
                    "explanation": "The event timing is inconsistent.",
                    "confidence": 0.68,
                    "event_id": 41,
                    "evidence": [{"source": "meter", "ref_id": "row-7"}],
                }},
                {"candidate": {
                    "candidate_id": "candidate-3",
                    "issue_type": "benign",
                    "title": "Rejected candidate",
                    "explanation": "Judge rejects this candidate.",
                    "confidence": 0.66,
                }},
            ]},
            "llm_as_judge": {
                "verdict": "anomaly_detected",
                "confidence": 0.80,
                "judged_detections": [
                    {
                        "candidate_id": "candidate-1",
                        "verdict": "true_positive",
                        "judge_confidence": 0.80,
                    },
                    {
                        "candidate_id": "candidate-2",
                        "verdict": "true_positive",
                        "judge_confidence": 0.76,
                    },
                    {
                        "candidate_id": "candidate-3",
                        "verdict": "false_positive",
                        "judge_confidence": 0.70,
                    },
                ],
            },
        })
        response = _final_response(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            label="anomaly",
            confidence=0.75,
            dl_confidence=0.75,
            rag_confidence=0.80,
        )
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=StaticClient([json.dumps(response)]),
            backend="ollama",
            model="mock",
            compact_inputs=compact,
            allowed_evidence_refs=[
                "ref",
                "candidate-1",
                "rule:RULE-1",
                "candidate-2",
                "meter:row-7",
            ],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=0,
            config=FusionConfig(),
        )
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])
        candidates = decision.final_result.anomaly_candidates
        self.assertEqual([row.candidate_id for row in candidates], ["candidate-1", "candidate-2"])
        self.assertEqual(candidates[0].title, "Invalid transition")
        self.assertEqual(candidates[0].evidence_refs, ["candidate-1", "rule:RULE-1"])
        self.assertEqual(candidates[1].judge_confidence, 0.76)

    def test_zero_confidence_without_candidates_is_marked_as_abstained(self) -> None:
        compact = compact_fusion_inputs({
            "dl": {"decision": {"is_anomaly": False, "confidence": 0.8}},
            "query_builder": {},
            "knowledge_agent": {"evidence_sufficient": True},
            "detector": {"detections": []},
            "llm_as_judge": {
                "verdict": "no_anomaly",
                "confidence": 0.0,
                "summary": {"input_detection_count": 0, "llm_calls_skipped": True},
            },
        })
        self.assertEqual(compact["dl"]["confidence_status"], "informative")
        self.assertEqual(compact["rag"]["llm_as_judge"]["confidence_status"], "abstained")

    def _decide(self, response: dict, compact: dict, phase2_iteration: int = 0):
        client = StaticClient([json.dumps(response)])
        return decide_with_llm(
            system_prompt="test system prompt",
            client=client,
            backend="ollama",
            model="mock-model",
            compact_inputs=compact,
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=phase2_iteration,
            config=FusionConfig(),
        )

    def test_cases_a_and_b_finalize_grounded_agreement(self) -> None:
        cases = [
            ("case_a", "anomaly", "anomaly", "anomaly"),
            ("case_b", "non_anomaly", "non_anomaly", "non_anomaly"),
        ]
        for name, dl, rag, label in cases:
            with self.subTest(name=name):
                response = _final_response(
                    dl=dl,
                    rag=rag,
                    knowledge=True,
                    label=label,
                    confidence=0.90,
                    rag_confidence=0.90,
                )
                decision, runtime, errors = self._decide(
                    response,
                    _compact(
                        dl=dl,
                        rag=rag,
                        knowledge=True,
                        rag_confidence=0.90,
                    ),
                )
                self.assertFalse(decision.phase2.required)
                self.assertEqual(decision.final_result.label, label)
                self.assertFalse(runtime.fallback_used)
                self.assertEqual(errors, [])

    def test_cases_c_d_e_f_and_h_choose_one_normalized_action(self) -> None:
        cases = [
            (
                "case_c",
                _compact(dl="anomaly", rag="non_anomaly", knowledge=True, rag_confidence=0.90),
                _action_response(
                    dl="anomaly", rag="non_anomaly", knowledge=True,
                    action="guided_hybrid_detection",
                    triggers=["critical_dl_rag_disagreement"], rag_confidence=0.90,
                ),
                "guided_hybrid_detection",
            ),
            (
                "case_d",
                _compact(dl="anomaly", rag="anomaly", knowledge=False),
                _action_response(
                    dl="anomaly", rag="anomaly", knowledge=False,
                    action="guided_knowledge_retrieval",
                    triggers=["insufficient_knowledge"],
                ),
                "guided_knowledge_retrieval",
            ),
            (
                "case_e",
                _compact(
                    dl="non_anomaly", rag="non_anomaly", knowledge=True,
                    detector_candidates=1,
                ),
                _action_response(
                    dl="non_anomaly", rag="non_anomaly", knowledge=True,
                    action="guided_hybrid_detection",
                    triggers=["rag_internal_conflict"],
                ),
                "guided_hybrid_detection",
            ),
            (
                "case_f",
                _compact(dl="anomaly", rag="non_anomaly", knowledge=True),
                _action_response(
                    dl="anomaly", rag="non_anomaly", knowledge=True,
                    action="guided_dl_reanalysis",
                    triggers=["dl_uncertainty"],
                ),
                "guided_dl_reanalysis",
            ),
            (
                "case_h",
                _compact(
                    dl="anomaly", rag="anomaly", knowledge=True,
                    dl_confidence=0.20, rag_confidence=0.20,
                ),
                _action_response(
                    dl="anomaly", rag="anomaly", knowledge=True,
                    action="guided_dl_reanalysis",
                    triggers=["low_fusion_confidence", "dl_uncertainty"],
                    fusion_confidence=0.20,
                    dl_confidence=0.20, rag_confidence=0.20,
                ),
                "guided_dl_reanalysis",
            ),
        ]
        for name, compact, response, expected_action in cases:
            with self.subTest(name=name):
                decision, _, _ = self._decide(response, compact)
                self.assertTrue(decision.phase2.required)
                self.assertEqual(decision.phase2.required_action, expected_action)
                self.assertIsInstance(decision.phase2.recommendation, dict)

    def test_case_g_budget_exhaustion_falls_back_to_needs_review(self) -> None:
        response = _action_response(
            dl="anomaly",
            rag="non_anomaly",
            knowledge=True,
            action="guided_hybrid_detection",
            triggers=["critical_dl_rag_disagreement"],
        )
        client = StaticClient([json.dumps(response)] * 3)
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=client,
            backend="ollama",
            model="mock",
            compact_inputs=_compact(dl="anomaly", rag="non_anomaly", knowledge=True),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=3,
            config=FusionConfig(),
        )
        self.assertFalse(decision.phase2.required)
        self.assertEqual(decision.final_result.label, "needs_review")
        self.assertTrue(runtime.fallback_used)
        self.assertEqual(len(errors), 3)

    def test_phase1_resolvable_uncertainty_requests_phase2_instead_of_needs_review(self) -> None:
        premature = _final_response(
            dl="anomaly",
            rag="non_anomaly",
            knowledge=True,
            label="needs_review",
            confidence=0.40,
        )
        client = StaticClient([json.dumps(premature)] * 3)
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=client,
            backend="ollama",
            model="mock",
            compact_inputs=_compact(dl="anomaly", rag="non_anomaly", knowledge=True),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=0,
            config=FusionConfig(),
        )
        self.assertTrue(decision.phase2.required)
        self.assertEqual(decision.phase2.required_action, "guided_hybrid_detection")
        self.assertIsNone(decision.final_result)
        self.assertTrue(runtime.fallback_used)
        self.assertEqual(len(errors), 3)
        self.assertTrue(all("needs_review is only allowed" in row["message"] for row in errors))

    def test_persistent_uncertainty_allows_needs_review_after_phase2_budget(self) -> None:
        exhausted = _final_response(
            dl="anomaly",
            rag="non_anomaly",
            knowledge=True,
            label="needs_review",
            confidence=0.35,
        )
        decision, runtime, errors = self._decide(
            exhausted,
            _compact(dl="anomaly", rag="non_anomaly", knowledge=True),
            phase2_iteration=3,
        )
        self.assertFalse(decision.phase2.required)
        self.assertEqual(decision.final_result.label, "needs_review")
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])

    def test_high_confidence_final_decision_still_skips_phase2(self) -> None:
        direct = _final_response(
            dl="non_anomaly",
            rag="non_anomaly",
            knowledge=True,
            label="non_anomaly",
            confidence=0.92,
            dl_confidence=0.94,
            rag_confidence=0.93,
        )
        decision, runtime, errors = self._decide(
            direct,
            _compact(
                dl="non_anomaly",
                rag="non_anomaly",
                knowledge=True,
                dl_confidence=0.94,
                rag_confidence=0.93,
            ),
        )
        self.assertFalse(decision.phase2.required)
        self.assertEqual(decision.final_result.label, "non_anomaly")
        self.assertFalse(runtime.fallback_used)
        self.assertEqual(errors, [])

    def test_fusion_confidence_above_branch_ceiling_is_rejected(self) -> None:
        overconfident = _final_response(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            label="anomaly",
            confidence=0.90,
            dl_confidence=0.70,
            rag_confidence=0.80,
        )
        client = StaticClient([json.dumps(overconfident)] * 3)
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=client,
            backend="ollama",
            model="mock",
            compact_inputs=_compact(
                dl="anomaly", rag="anomaly", knowledge=True,
                dl_confidence=0.70, rag_confidence=0.80,
            ),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=0,
            config=FusionConfig(),
        )
        self.assertTrue(decision.phase2.required)
        self.assertIsNone(decision.final_result)
        self.assertTrue(runtime.fallback_used)
        self.assertTrue(all("confidence ceiling" in row["message"] for row in errors))

    def test_invalid_json_is_retried_then_validated(self) -> None:
        valid = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.88,
        )
        client = StaticClient(["not json", json.dumps(valid)])
        decision, runtime, errors = decide_with_llm(
            system_prompt="test",
            client=client,
            backend="ollama",
            model="mock",
            compact_inputs=_compact(dl="anomaly", rag="anomaly", knowledge=True),
            allowed_evidence_refs=["ref"],
            memory=FusionMemoryState(analysis_id="analysis", analysis_unit_id="seq_00000"),
            phase2_iteration=0,
            config=FusionConfig(),
        )
        self.assertEqual(decision.final_result.label, "anomaly")
        self.assertEqual(runtime.retry_count, 1)
        self.assertEqual(len(errors), 1)

    def test_unknown_action_and_final_label_are_rejected(self) -> None:
        bad_action = _action_response(
            dl="anomaly", rag="non_anomaly", knowledge=True,
            action="guided_hybrid_detection",
            triggers=["critical_dl_rag_disagreement"],
        )
        bad_action["phase2"]["required_action"] = "rerun_everything"
        with self.assertRaises(ValidationError):
            FusionLLMDecision.model_validate(bad_action)

        multiple_actions = _action_response(
            dl="anomaly", rag="non_anomaly", knowledge=True,
            action="guided_hybrid_detection",
            triggers=["critical_dl_rag_disagreement"],
        )
        multiple_actions["phase2"]["required_actions"] = [
            "guided_hybrid_detection",
            "guided_knowledge_retrieval",
        ]
        with self.assertRaises(ValidationError):
            FusionLLMDecision.model_validate(multiple_actions)

        bad_label = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.9,
        )
        bad_label["final_result"]["label"] = "maybe"
        with self.assertRaises(ValidationError):
            FusionLLMDecision.model_validate(bad_label)

    def test_phase2_iteration_four_is_rejected_by_local_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store = FusionLocalStore(
                fusion_memory_root=temporary,
                analysis_id="analysis",
                analysis_unit_id="seq_00000",
            )
            memory = store.load()
            refs = FusionInputRefs(
                dl="dl.json",
                query_builder="query.json",
                knowledge_agent="knowledge.json",
                detector="detector.json",
                llm_as_judge="judge.json",
            )
            memory.phase2.iterations = [
                FusionMemoryIteration(
                    phase2_iteration=index,
                    analysis_iteration=index + 1,
                    trigger_reasons=["low_fusion_confidence"],
                    required_action="guided_dl_reanalysis",
                    recommendation=_recommendation("guided_dl_reanalysis"),
                    input_refs=refs,
                    output_ref=f"fusion_{index}.json",
                    reason_summary="More context is required.",
                )
                for index in range(4)
            ]
            memory.phase2.current_iteration = 3
            memory.status = "awaiting_action"
            store.state_file.write_text(
                json.dumps(memory.model_dump(mode="json")), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "exceeds the maximum"):
                store.prepare_call(
                    analysis_iteration=5,
                    backend="ollama",
                    model="mock",
                )


class FusionAgentIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.workspace = Path(self.temporary.name)
        self.output_root = self.workspace / "processed"
        self.memory_root = self.workspace / "fusion_memory"
        self.analysis_id = "fusion_integration"
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.output_root,
            product="volta",
            meter_id="M1",
            meter_type="MX100",
        )
        self.adapter = SharedMemoryAdapter(self.output_root)
        self._seed_log_and_phase1()

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _json(self, name: str, payload: dict) -> Path:
        path = self.workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return path

    def _seed_log_and_phase1(self) -> None:
        unit_file = self.workspace / "analysis_units.jsonl"
        unit_file.write_text(json.dumps({
            "schema_version": "1.0",
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "sequence_index": 0,
            "start_event_index": 0,
            "end_event_index": 19,
            "event_indices": list(range(20)),
            "window_size": 20,
            "stride": 5,
        }) + "\n", encoding="utf-8")
        register_log_units(
            state_path=self.state_file,
            log_units_jsonl=unit_file,
            journal_event=False,
        )
        self.paths = {
            "dl": self._json("inputs/dl.json", {
                "status": "success", "tool": "DL_Detection",
                "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
                "iteration": 1, "event_indices": list(range(20)),
                "score": {"reconstruction_error": 0.8, "score_kind": "reconstruction_mse"},
                "decision": {"is_anomaly": True, "threshold": 0.5, "threshold_mode": "fixed"},
            }),
            "query_builder": self._json("inputs/query.json", {
                "status": "success", "tool": "Sequence_Query_Builder",
                "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
                "iteration": 1, "question": "Is the transition anomalous?",
                "goal": "Resolve the transition.", "context_facts": {"event_ids": [40, 41]},
            }),
            "knowledge_agent": self._json("inputs/knowledge.json", {
                "status": "success", "tool": "Knowledge_Agent",
                "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
                "iteration": 1, "evidence_sufficient": True,
                "final_grade": {"sufficient": True, "score": 0.9, "critical_gaps": []},
                "evidence": [{"source": "rule", "ref_id": "RULE-1", "content": "Transition rule"}],
            }),
            "detector": self._json("inputs/detector.json", {
                "status": "success", "tool": "Hybrid_Detector",
                "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
                "iteration": 1,
                "detections": [{"candidate": {
                    "candidate_id": "candidate-1", "issue_type": "transition",
                    "title": "Invalid transition", "explanation": "Rule mismatch",
                    "confidence": 0.9,
                    "evidence": [{"source": "rule", "ref_id": "RULE-1", "quote": "Transition rule"}],
                }}],
                "summary": {"candidate_count": 1},
            }),
            "llm_as_judge": self._json("inputs/judge.json", {
                "status": "success", "tool": "LLM_as_a_Judge",
                "analysis_id": self.analysis_id, "analysis_unit_id": "seq_00000",
                "iteration": 1, "verdict": "anomaly_detected", "confidence": 0.9,
                "summary": {"tp_count": 1, "fp_count": 0},
            }),
        }
        tool_names = {
            "dl": "DL_Detection",
            "query_builder": "Sequence_Query_Builder",
            "knowledge_agent": "Knowledge_Agent",
            "detector": "Hybrid_Detector",
            "llm_as_judge": "LLM_as_a_Judge",
        }
        for name, path in self.paths.items():
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name=tool_names[name],
                output_ref=path,
                status="success",
                analysis_unit_id="seq_00000",
                unit_type="log",
                iteration=1,
                phase="phase1",
            )

    def _journal_snapshot(self) -> dict[str, bytes]:
        return {
            name: (self.state_file.parent / name).read_bytes()
            for name in JOURNAL_FILENAMES.values()
        }

    def _register_stage(self, name: str, iteration: int, *, status: str = "success") -> Path:
        tool_names = {
            "dl": "DL_Detection",
            "query_builder": "Sequence_Query_Builder",
            "knowledge_agent": "Knowledge_Agent",
            "detector": "Hybrid_Detector",
            "llm_as_judge": "LLM_as_a_Judge",
        }
        payload = {
            "status": status,
            "tool": tool_names[name],
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": iteration,
        }
        if name == "dl":
            payload.update({
                "event_indices": list(range(20)),
                "score": {"reconstruction_error": 0.7, "score_kind": "reconstruction_mse"},
                "decision": {"is_anomaly": True, "threshold": 0.5, "threshold_mode": "fixed"},
            })
        elif name == "query_builder":
            payload.update({"question": f"Question {iteration}", "goal": f"Goal {iteration}"})
        elif name == "knowledge_agent":
            payload.update({
                "evidence_sufficient": True,
                "final_grade": {"sufficient": True, "critical_gaps": []},
                "evidence": [],
            })
        elif name == "detector":
            payload.update({"detections": [], "summary": {"candidate_count": 0}})
        else:
            payload.update({"verdict": "no_anomaly", "confidence": 0.8})
        path = self._json(f"partial/i{iteration}_{name}_{status}.json", payload)
        self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name=tool_names[name],
            output_ref=path,
            status=status,
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=iteration,
            phase="phase1" if iteration == 1 else "guided_reanalysis",
        )
        return path

    def _effective_iterations(self, analysis_iteration: int) -> dict[str, int]:
        resolved = resolve_fusion_inputs(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=analysis_iteration,
            output_root=self.output_root,
            config=FusionConfig(),
        )
        effective = resolved.effective_inputs
        return {
            "dl": effective.dl.iteration,
            "query_builder": effective.rag.query_builder.iteration,
            "knowledge_agent": effective.rag.knowledge_agent.iteration,
            "detector": effective.rag.detector.iteration,
            "llm_as_judge": effective.rag.llm_as_judge.iteration,
        }

    def test_e1_complete_iteration_uses_all_iteration_one_inputs(self) -> None:
        self.assertEqual(self._effective_iterations(1), {
            "dl": 1, "query_builder": 1, "knowledge_agent": 1,
            "detector": 1, "llm_as_judge": 1,
        })

    def test_e2_detector_and_judge_only_use_effective_phase1_baseline(self) -> None:
        self._register_stage("detector", 2)
        self._register_stage("llm_as_judge", 2)
        self.assertEqual(self._effective_iterations(2), {
            "dl": 1, "query_builder": 1, "knowledge_agent": 1,
            "detector": 2, "llm_as_judge": 2,
        })

    def test_e3_knowledge_detector_judge_partial_iteration(self) -> None:
        for name in ("knowledge_agent", "detector", "llm_as_judge"):
            self._register_stage(name, 2)
        self.assertEqual(self._effective_iterations(2), {
            "dl": 1, "query_builder": 1, "knowledge_agent": 2,
            "detector": 2, "llm_as_judge": 2,
        })

    def test_e4_dl_only_partial_iteration(self) -> None:
        self._register_stage("dl", 2)
        self.assertEqual(self._effective_iterations(2), {
            "dl": 2, "query_builder": 1, "knowledge_agent": 1,
            "detector": 1, "llm_as_judge": 1,
        })

    def test_e5_latest_valid_stage_skips_failed_and_missing_current_stages(self) -> None:
        self._register_stage("detector", 2)
        self._register_stage("llm_as_judge", 2)
        self._register_stage("detector", 3)
        self._register_stage("llm_as_judge", 3)
        self._register_stage("knowledge_agent", 3, status="failed")
        self.assertEqual(self._effective_iterations(3), {
            "dl": 1, "query_builder": 1, "knowledge_agent": 1,
            "detector": 3, "llm_as_judge": 3,
        })

    def test_global_and_phase2_iteration_mapping_and_safe_limit(self) -> None:
        with self.assertRaisesRegex(ValueError, "analysis_iteration must be 1"):
            run_fusion(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=2,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="mock",
                llm_client=StaticClient([]),
            )

        detector_ref = str(self.paths["detector"].resolve())
        action = _action_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            action="guided_hybrid_detection", triggers=["rag_internal_conflict"],
            rag_confidence=0.9,
        )
        action["evidence_refs"] = [detector_ref]
        action["phase2"]["recommendation"]["evidence_refs"] = [detector_ref]
        observed = []
        for analysis_iteration in (1, 2, 3):
            result = run_fusion(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=analysis_iteration,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="mock",
                llm_client=StaticClient([json.dumps(action)]),
            )
            observed.append(result.phase2_iteration)
            self.assertTrue(result.phase2_required)
        final = run_fusion(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=4,
            output_root=self.output_root,
            fusion_memory_root=self.memory_root,
            model="mock",
            llm_client=StaticClient([json.dumps(action)] * 3),
        )
        observed.append(final.phase2_iteration)
        self.assertEqual(observed, [0, 1, 2, 3])
        self.assertFalse(final.phase2_required)
        self.assertEqual(final.final_result.label, "needs_review")
        with self.assertRaisesRegex(ValueError, "between 1 and 4"):
            run_fusion(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=5,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="mock",
                llm_client=StaticClient([]),
            )

    def test_fusion_local_memory_and_adapter_are_decoupled(self) -> None:
        state_before = self.state_file.read_bytes()
        journals_before = self._journal_snapshot()
        evidence_ref = str(self.paths["llm_as_judge"].resolve())
        response = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.91,
            evidence_ref=evidence_ref, rag_confidence=0.9,
        )
        result = run_fusion(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=1,
            output_root=self.output_root,
            fusion_memory_root=self.memory_root,
            model="mock",
            llm_client=StaticClient([json.dumps(response)]),
        )

        self.assertEqual(self.state_file.read_bytes(), state_before)
        self.assertEqual(self._journal_snapshot(), journals_before)
        self.assertFalse(result.phase2_required)
        self.assertEqual(result.final_result.label, "anomaly")
        artifact = json.loads(Path(result.output_ref).read_text(encoding="utf-8"))
        self.assertEqual(artifact["effective_inputs"]["dl"]["iteration"], 1)
        self.assertEqual(artifact["effective_inputs"]["rag"]["detector"]["iteration"], 1)

        local = self.memory_root / self.analysis_id / "seq_00000"
        for filename in (
            "analysis_state_seq.json",
            "artifacts_index.jsonl",
            "tool_runs.jsonl",
            "events.jsonl",
            "errors.jsonl",
        ):
            self.assertTrue((local / filename).is_file(), filename)
        memory = FusionMemoryState.model_validate_json(
            (local / "analysis_state_seq.json").read_text(encoding="utf-8")
        )
        self.assertEqual(memory.status, "completed")
        self.assertEqual(len(memory.phase2.iterations), 1)
        self.assertEqual(memory.phase2.iterations[0].effective_inputs.dl.iteration, 1)
        self.assertEqual(len((local / "tool_runs.jsonl").read_text().splitlines()), 2)
        self.assertEqual(len((local / "artifacts_index.jsonl").read_text().splitlines()), 1)
        self.assertEqual((local / "errors.jsonl").read_text(), "")

        state = self.adapter.register_tool_result(
            analysis_id=self.analysis_id,
            tool_name="Fusion_Agent",
            output_ref=result.output_ref,
            status="success",
            analysis_unit_id="seq_00000",
            unit_type="log",
            iteration=1,
            phase="phase1",
        )
        self.assertNotEqual(self.state_file.read_bytes(), state_before)
        self.assertEqual(self._journal_snapshot(), journals_before)
        row = state.logs["seq_00000"].iterations[0]
        self.assertEqual(row.fusion.status, "completed")
        self.assertEqual(row.fusion.fusion_status, "final")
        self.assertIsNone(row.fusion.requested_action)
        self.assertEqual(state.logs["seq_00000"].status, "completed")
        self.assertEqual(state.logs["seq_00000"].final_result.summary["label"], "anomaly")
        self.assertEqual(
            state.logs["seq_00000"].final_result.summary["evidence_refs"],
            [evidence_ref],
        )
        anomaly_candidates = state.logs["seq_00000"].final_result.summary["anomaly_candidates"]
        self.assertEqual(len(anomaly_candidates), 1)
        self.assertEqual(anomaly_candidates[0]["candidate_id"], "candidate-1")
        self.assertEqual(anomaly_candidates[0]["title"], "Invalid transition")

    def test_invalid_llm_response_is_preserved_as_local_diagnostic_artifact(self) -> None:
        evidence_ref = str(self.paths["llm_as_judge"].resolve())
        response = _final_response(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            label="anomaly",
            confidence=0.90,
            evidence_ref=evidence_ref,
            rag_confidence=0.90,
        )
        result = run_fusion(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=1,
            output_root=self.output_root,
            fusion_memory_root=self.memory_root,
            model="mock",
            llm_client=StaticClient([
                '{"assessment":',
                json.dumps(response),
            ]),
        )
        self.assertFalse(result.runtime.fallback_used)
        self.assertEqual(result.runtime.retry_count, 1)

        local = self.memory_root / self.analysis_id / "seq_00000"
        diagnostic = local / "diagnostics" / "invalid_llm_response_i1_a1.json"
        self.assertTrue(diagnostic.is_file())
        diagnostic_payload = json.loads(diagnostic.read_text(encoding="utf-8"))
        self.assertEqual(diagnostic_payload["raw_response"], '{"assessment":')
        self.assertEqual(diagnostic_payload["attempt"], 1)
        self.assertFalse(diagnostic_payload["raw_response_truncated"])

        artifacts = [
            json.loads(line)
            for line in (local / "artifacts_index.jsonl").read_text().splitlines()
        ]
        self.assertEqual(
            [row["kind"] for row in artifacts],
            ["fusion_result", "invalid_llm_response"],
        )
        error = json.loads((local / "errors.jsonl").read_text().splitlines()[0])
        self.assertEqual(error["details"]["diagnostic_ref"], str(diagnostic.resolve()))

    def test_default_runtime_uses_baseline_fallback_and_larger_generation_budget(self) -> None:
        evidence_ref = str(self.paths["llm_as_judge"].resolve())
        response = _final_response(
            dl="anomaly",
            rag="anomaly",
            knowledge=True,
            label="anomaly",
            confidence=0.90,
            evidence_ref=evidence_ref,
            rag_confidence=0.90,
        )
        fake_client = StaticClient([json.dumps(response)])
        with patch(
            "meterwatch.fusion.tool.ConfiguredFusionLLMClient",
            return_value=fake_client,
        ) as client_factory:
            run_fusion(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=1,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="qwen3:8b",
            )
        kwargs = client_factory.call_args.kwargs
        self.assertEqual(kwargs["fallback_models"], [BASELINE_MODEL])
        self.assertEqual(kwargs["timeout"], 450.0)
        self.assertEqual(kwargs["num_predict"], 1000)

    def test_second_call_preserves_history_and_final_call_is_rejected(self) -> None:
        action = _action_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            action="guided_hybrid_detection",
            triggers=["rag_internal_conflict"], rag_confidence=0.9,
        )
        action["evidence_refs"] = [str(self.paths["detector"].resolve())]
        action["phase2"]["recommendation"]["evidence_refs"] = [
            str(self.paths["detector"].resolve())
        ]
        first = run_fusion(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=1,
            output_root=self.output_root,
            fusion_memory_root=self.memory_root,
            model="mock",
            llm_client=StaticClient([json.dumps(action)]),
        )
        self.assertTrue(first.phase2_required)
        self.assertEqual(first.phase2_iteration, 0)

        evidence_ref = str(self.paths["llm_as_judge"].resolve())
        final = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.90,
            evidence_ref=evidence_ref, rag_confidence=0.9,
        )
        second = run_fusion(
            analysis_id=self.analysis_id,
            analysis_unit_id="seq_00000",
            analysis_iteration=2,
            output_root=self.output_root,
            fusion_memory_root=self.memory_root,
            model="mock",
            llm_client=StaticClient([json.dumps(final)]),
        )
        self.assertEqual(second.phase2_iteration, 1)
        memory_path = (
            self.memory_root / self.analysis_id / "seq_00000" / "analysis_state_seq.json"
        )
        memory = FusionMemoryState.model_validate_json(memory_path.read_text(encoding="utf-8"))
        self.assertEqual([row.phase2_iteration for row in memory.phase2.iterations], [0, 1])
        self.assertEqual(memory.phase2.iterations[0].required_action, "guided_hybrid_detection")
        self.assertEqual(memory.final_result.label, "anomaly")

        with self.assertRaisesRegex(RuntimeError, "already final"):
            run_fusion(
                analysis_id=self.analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=3,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="mock",
                llm_client=StaticClient([]),
            )

    def test_missing_inputs_are_journaled_locally_without_global_mutation(self) -> None:
        analysis_id = "fusion_missing"
        _, state_file = create_analysis_state(
            analysis_id=analysis_id,
            output_root=self.output_root,
            product="volta",
            meter_id="M2",
            meter_type="MX100",
        )
        unit = self.workspace / "missing_units.jsonl"
        unit.write_text(json.dumps({
            "schema_version": "1.0", "analysis_id": analysis_id,
            "analysis_unit_id": "seq_00000", "sequence_index": 0,
            "start_event_index": 0, "end_event_index": 19,
            "event_indices": list(range(20)), "window_size": 20, "stride": 5,
        }) + "\n", encoding="utf-8")
        register_log_units(state_path=state_file, log_units_jsonl=unit, journal_event=False)
        before = state_file.read_bytes()
        with self.assertRaisesRegex(ValueError, "missing"):
            run_fusion(
                analysis_id=analysis_id,
                analysis_unit_id="seq_00000",
                analysis_iteration=1,
                output_root=self.output_root,
                fusion_memory_root=self.memory_root,
                model="mock",
                llm_client=StaticClient([]),
            )
        self.assertEqual(state_file.read_bytes(), before)
        local = self.memory_root / analysis_id / "seq_00000"
        self.assertEqual(len((local / "errors.jsonl").read_text().splitlines()), 1)
        self.assertEqual(len((local / "tool_runs.jsonl").read_text().splitlines()), 2)

    def test_adapter_rejects_unknown_fusion_action_label_and_non_log(self) -> None:
        state_before = self.state_file.read_bytes()
        invalid_action = _action_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            action="guided_hybrid_detection", triggers=["rag_internal_conflict"],
        )
        invalid_action.update({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 1,
            "phase2_iteration": 0,
            "requested_action": "rerun_everything",
        })
        invalid_action["phase2"]["required_action"] = "rerun_everything"
        path = self._json("invalid/action.json", invalid_action)
        with self.assertRaisesRegex(ValueError, "supported required_action"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="Fusion_Agent",
                output_ref=path,
                status="success",
                analysis_unit_id="seq_00000",
            )
        self.assertEqual(self.state_file.read_bytes(), state_before)

        invalid_label = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.9,
        )
        invalid_label.update({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "seq_00000",
            "iteration": 1,
            "phase2_iteration": 0,
            "requested_action": None,
        })
        invalid_label["final_result"]["label"] = "maybe"
        path = self._json("invalid/label.json", invalid_label)
        with self.assertRaisesRegex(ValueError, "final label"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="Fusion_Agent",
                output_ref=path,
                status="success",
                analysis_unit_id="seq_00000",
            )

        non_log_file = self.workspace / "non_logs.jsonl"
        non_log_file.write_text(json.dumps({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_test_0000",
            "block_name": "aux",
            "chunk": {"chunk_index": 0, "start_row": 0, "end_row_exclusive": 1},
        }) + "\n", encoding="utf-8")
        register_non_log_units(
            state_path=self.state_file,
            non_log_units_jsonl=non_log_file,
            journal_event=False,
        )
        valid_aux = _final_response(
            dl="anomaly", rag="anomaly", knowledge=True,
            label="anomaly", confidence=0.9,
        )
        valid_aux.update({
            "analysis_id": self.analysis_id,
            "analysis_unit_id": "aux_test_0000",
            "iteration": 1,
            "phase2_iteration": 0,
            "requested_action": None,
        })
        path = self._json("invalid/aux_payload.json", valid_aux)
        with self.assertRaisesRegex(ValueError, "requires unit_type"):
            self.adapter.register_tool_result(
                analysis_id=self.analysis_id,
                tool_name="Fusion_Agent",
                output_ref=path,
                status="success",
                analysis_unit_id="aux_test_0000",
                unit_type="non_log",
            )


if __name__ == "__main__":
    unittest.main()
