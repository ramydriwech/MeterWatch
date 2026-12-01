from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.contracts import (
    AnalysisContext, AnalysisUnit, CanonicalManifest, CanonicalizationInfo,
    MeterInfo, SourceInfo,
)
from meterwatch.knowledge.query_builder.tool import build_one, run_independent, validate_output
from meterwatch.knowledge.query_builder import (
    DEFAULT_OLLAMA_MODEL, GuidedReanalysisGuidance, build_query_request,
    create_llm_client, iter_jsonl, validate_guidance_semantics,
)


class FakeLLM:
    backend = "ollama"
    model = "fake-qwen"
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []
    def generate(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self.outputs:
            raise RuntimeError("No fake output left")
        item = self.outputs.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _fixture(root: Path, analysis_id: str = "analysis_001"):
    shared = root / analysis_id / "shared"
    rag = root / analysis_id / "rag"
    aux = rag / "auxiliary"
    shared.mkdir(parents=True, exist_ok=True)
    aux.mkdir(parents=True, exist_ok=True)

    manifest = CanonicalManifest(
        schema_version="1.0",
        analysis_id=analysis_id,
        source=SourceInfo(raw_file="meter.json"),
        meter=MeterInfo(meter_id="MTR_TEST", meter_type="MX100", product="VOLTA"),
        canonicalization=CanonicalizationInfo(event_count=30),
    )
    (shared / "canonical_manifest.json").write_text(
        json.dumps(manifest.model_dump(mode="json")), encoding="utf-8"
    )

    units, views = [], []
    for seq_idx, start in enumerate([0, 5, 10]):
        core = list(range(start, start + 20))
        before = list(range(max(0, start - 5), start))
        after = list(range(start + 20, min(30, start + 25)))
        unit = AnalysisUnit(
            schema_version="1.0", analysis_id=analysis_id,
            analysis_unit_id=f"seq_{seq_idx:05d}", sequence_index=seq_idx,
            start_event_index=core[0], end_event_index=core[-1],
            event_indices=core, window_size=20, stride=5,
            context=AnalysisContext(before_event_indices=before, after_event_indices=after),
        )
        units.append(unit)

        events = []
        for idx in core:
            ts = "2024-01-01T09:00:00" if idx == 8 else f"2024-01-01T10:{idx % 60:02d}:00"
            events.append({
                "event_index": idx, "event_uid": f"evt_{idx:05d}",
                "log_type": "Standard Event Log", "event_timestamp": ts,
                "event_id": 21 if idx % 5 == 0 else 200,
                "event_name": "Power failure grid" if idx % 5 == 0 else "E-meter configuration locally modified",
                "source_position": idx,
            })
        core_text = "\n".join(
            f"[event_index={e['event_index']}] timestamp={e['event_timestamp']} | log_type={e['log_type']} | event_id={e['event_id']} | event_name={e['event_name']}"
            for e in events
        )
        views.append({
            "schema_version": "1.0", "analysis_id": analysis_id,
            "analysis_unit_id": unit.analysis_unit_id, "sequence_index": seq_idx,
            "core": {"start_event_index": core[0], "end_event_index": core[-1], "event_indices": core, "events": events},
            "context": {"before_event_indices": before, "before_events": [], "after_event_indices": after, "after_events": []},
            "representations": {"core_text": core_text, "context_before_text": "", "context_after_text": "", "combined_text": core_text},
            "observed_terms": {
                "event_ids": [21, 200],
                "event_names": ["Power failure grid", "E-meter configuration locally modified"],
                "log_types": ["Standard Event Log"],
                "repeated_event_ids": {"21": 4, "200": 16},
                "repeated_event_names": {"Power failure grid": 4, "E-meter configuration locally modified": 16},
            },
        })

    with (shared / "analysis_units.jsonl").open("w", encoding="utf-8") as fh:
        for unit in units:
            fh.write(json.dumps(unit.model_dump(mode="json")) + "\n")
    with (rag / "sequence_views.jsonl").open("w", encoding="utf-8") as fh:
        for view in views:
            fh.write(json.dumps(view) + "\n")
    (aux / "catalog.json").write_text(json.dumps({
        "schema_version": "1.0", "analysis_id": analysis_id, "block_count": 2,
        "blocks": [
            {"path": "App Fw Version", "kind": "scalar", "latest_value": "04.22", "artifact_path": None},
            {"path": "Breaker mode", "kind": "scalar", "latest_value": 5, "artifact_path": None},
        ],
    }), encoding="utf-8")
    return manifest, units, views


GOOD = json.dumps({
    "question": (
        "For product VOLTA and meter type MX100, what product-defined event semantics, repetition rules, "
        "and timing or ordering guarantees apply to event 21 (Power failure grid) and event 200 "
        "(E-meter configuration locally modified)?"
    ),
    "goal": "Obtain the product-specific information needed to interpret the occurrence, repetition, and timing of the explicitly named events."
})


class TestSequenceQueryBuilderV24(unittest.TestCase):
    def test_default_ollama_model(self):
        client = create_llm_client(llm_backend="ollama", llm_model=None)
        self.assertEqual(client.model, DEFAULT_OLLAMA_MODEL)
        self.assertEqual(client.backend, "ollama")

    def test_unknown_backend_is_rejected(self):
        with self.assertRaises(ValueError):
            create_llm_client(llm_backend="unknown", llm_model=None)

    def test_groq_client_maps_ollama_tags_to_groq_model(self):
        client = create_llm_client(llm_backend="groq", llm_model="qwen3:4b-instruct")
        self.assertEqual(client.backend, "groq")
        self.assertNotIn(":", client.model)

    def test_independent_llm_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            request = build_query_request(manifest=manifest, view=views[0], client=FakeLLM([GOOD]))
            self.assertEqual(request.schema_version, "2.0")
            self.assertEqual(request.question, json.loads(GOOD)["question"])
            self.assertNotIn("retrieval_hints", request.model_dump())
            self.assertEqual(request.query_generation.llm_backend, "ollama")

    def test_prompt_states_knowledge_agent_has_no_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([GOOD])
            build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertIn("WILL NOT receive the event sequence", client.calls[0][0])
            self.assertIn("only see question and goal", client.calls[0][1])

    def test_deictic_output_repaired(self):
        bad = json.dumps({
            "question": "For VOLTA MX100, what does this sequence mean for event 21 (Power failure grid)?",
            "goal": "Understand this sequence."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)
            self.assertIn("rejected by deterministic guardrails", client.calls[1][1])

    def test_retrieval_strategy_output_repaired(self):
        bad = json.dumps({
            "question": "For VOLTA MX100 event 21 (Power failure grid), search Jira and retrieve exact definitions.",
            "goal": "Find similar incidents in Jira."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)

    def test_anomaly_judgement_output_repaired(self):
        bad = json.dumps({
            "question": "For VOLTA MX100, is event 21 (Power failure grid) anomalous?",
            "goal": "Determine whether the sequence is abnormal."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)

    def test_deterministic_fallback_is_default(self):
        bad = json.dumps({"question": "What does this sequence mean?", "goal": "Understand it."})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, bad])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertTrue(req.query_generation.fallback_used)
            self.assertEqual(req.query_generation.attempts, 2)
            self.assertIn("product-defined logging rules", req.question)

    def test_llm_call_errors_also_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            client = FakeLLM([RuntimeError("timeout"), RuntimeError("service unavailable")])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertTrue(req.query_generation.fallback_used)
            self.assertEqual(req.query_generation.attempts, 2)

    def test_explicit_debug_opt_out_can_still_raise(self):
        bad = json.dumps({"question": "What does this sequence mean?", "goal": "Understand it."})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, bad])
            with self.assertRaises(RuntimeError):
                build_query_request(
                    manifest=manifest, view=views[0], client=client,
                    allow_deterministic_fallback=False,
                )

    def test_optional_fallback(self):
        bad = json.dumps({"question": "What does this sequence mean?", "goal": "Understand it."})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad])
            req = build_query_request(
                manifest=manifest, view=views[0], client=client,
                max_attempts=1, allow_deterministic_fallback=True,
            )
            self.assertTrue(req.query_generation.fallback_used)
            self.assertNotIn("Jira", req.question)

    def test_validation_or_violation_goal_is_repaired(self):
        bad = json.dumps({
            "question": "For product VOLTA and meter type MX100, what is the expected order for event 21 (Power failure grid)?",
            "goal": "Verify whether the recorded order violates the expected operational sequence."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)
            self.assertFalse(req.query_generation.fallback_used)

    def test_prompt_forbids_relationship_from_window_membership(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([GOOD])
            build_query_request(manifest=manifest, view=views[0], client=client)
            system_prompt = client.calls[0][0]
            self.assertIn("same analysis window", system_prompt)
            self.assertIn("INFORMATION NEED", system_prompt)

    def test_batch_continues_after_one_sequence_falls_back(self):
        bad = json.dumps({"question": "What does this sequence mean?", "goal": "Understand it."})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, units, _ = _fixture(root)
            report = run_independent(
                analysis_id="analysis_001",
                client=FakeLLM([bad, bad, GOOD, GOOD]),
                output_root=root,
            )
            self.assertEqual(report["request_count"], len(units))
            self.assertEqual(report["fallback_count"], 1)
            self.assertEqual(report["fallback_analysis_unit_ids"], ["seq_00000"])
            self.assertEqual(report["llm_generated_count"], 2)

    def test_guided_reanalysis_uses_gap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([GOOD])
            guidance = GuidedReanalysisGuidance(
                schema_version="1.0", analysis_unit_id="seq_00000",
                reason="Existing evidence does not explain the event relationship.",
                information_needed=["Clarify the expected relationship between event 21 and local configuration modification."],
                focus_terms=["event 21", "Power failure grid"],
            )
            req = build_query_request(
                manifest=manifest, view=views[0], client=client,
                mode="guided_reanalysis", iteration=2, guidance=guidance,
            )
            self.assertEqual(req.mode, "guided_reanalysis")
            self.assertIn("fusion_knowledge_gap", client.calls[0][1])

    def test_guidance_retrieval_strategy_rejected(self):
        guidance = GuidedReanalysisGuidance(
            schema_version="1.0", analysis_unit_id="seq_00000",
            reason="Search Jira for more evidence.",
            information_needed=["Expected event behavior."], focus_terms=[],
        )
        self.assertTrue(validate_guidance_semantics(guidance))

    def test_guidance_raw_dl_field_rejected(self):
        with self.assertRaises(Exception):
            GuidedReanalysisGuidance.model_validate({
                "schema_version": "1.0", "analysis_unit_id": "seq_00000",
                "reason": "Need more evidence.", "information_needed": ["Expected behavior."],
                "focus_terms": [], "reconstruction_error": 0.9,
            })

    def test_run_one_request_per_unit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _, units, _ = _fixture(root)
            report = run_independent(
                analysis_id="analysis_001", client=FakeLLM([GOOD, GOOD, GOOD]), output_root=root
            )
            self.assertEqual(report["request_count"], len(units))
            self.assertEqual(len(list(iter_jsonl(root / "analysis_001" / "rag" / "query_requests.jsonl"))), 3)

    def test_limit_for_smoke_test(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _fixture(root)
            report = run_independent(
                analysis_id="analysis_001", client=FakeLLM([GOOD]), output_root=root, limit=1
            )
            self.assertEqual(report["request_count"], 1)
            self.assertTrue(report["limited_run"])

    def test_validate_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _fixture(root)
            run_independent(
                analysis_id="analysis_001", client=FakeLLM([GOOD, GOOD, GOOD]), output_root=root
            )
            result = validate_output(analysis_id="analysis_001", output_root=root)
            self.assertEqual(result["status"], "valid")
            self.assertEqual(result["output"]["request_count"], 3)

    def test_build_one_guided_writes_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _fixture(root)
            guidance_path = root / "guidance.json"
            guidance_path.write_text(json.dumps({
                "schema_version": "1.0", "analysis_unit_id": "seq_00001",
                "reason": "Expected relationship remains unclear.",
                "information_needed": ["Clarify the expected relationship between event 21 and local configuration modification."],
                "focus_terms": ["event 21", "Power failure grid"],
            }), encoding="utf-8")
            payload, path = build_one(
                analysis_id="analysis_001", analysis_unit_id="seq_00001",
                client=FakeLLM([GOOD]), output_root=root,
                mode="guided_reanalysis", iteration=2,
                guidance_json=guidance_path, write_output=True,
            )
            self.assertEqual(payload["schema_version"], "2.0")
            self.assertTrue(path.is_file())

    def test_assumed_relationship_is_repaired(self):
        bad = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what is the defined semantic relationship and "
                "operational sequence between event 21 (Power failure grid) and event 200 "
                "(E-meter configuration locally modified), including repetition and ordering guarantees?"
            ),
            "goal": "Identify the intended sequence and dependency between the two events."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)
            self.assertIn("assume a semantic relationship", client.calls[1][1])

    def test_neutral_relationship_existence_is_allowed(self):
        neutral = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                "repeated occurrences represent, whether log-entry order is guaranteed to be chronological, "
                "and whether a documented relationship exists between the two events and, if so, what it is?"
            ),
            "goal": "Obtain the product-specific information needed to interpret the events, their repetitions, timing, and any documented relationship."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([neutral])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertFalse(req.query_generation.fallback_used)

    def test_assumed_ordering_rule_is_repaired(self):
        bad = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics and repetition rules "
                "apply to event 21 (Power failure grid) and event 200 (E-meter configuration locally modified), "
                "and what is their expected timestamp ordering and valid sequence?"
            ),
            "goal": "Understand the expected operational sequence for the two events."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 2)
            self.assertIn("assume an ordering rule", client.calls[1][1])

    def test_required_repetition_aspect_cannot_be_ignored(self):
        bad = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), and whether "
                "log-entry order is guaranteed to be chronological?"
            ),
            "goal": "Obtain the product-specific information needed to interpret the named events and their timing."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertIn("repeated occurrences", req.question)

    def test_required_order_aspect_cannot_be_ignored(self):
        bad = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                "repeated occurrences represent?"
            ),
            "goal": "Obtain the product-specific information needed to interpret the named events and their repetitions."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertIn("whether log-entry order is guaranteed to be chronological", req.question)

    def test_shared_timestamp_aspect_is_required_when_observed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            view = copy.deepcopy(views[0])
            view["core"]["events"][1]["event_timestamp"] = view["core"]["events"][0]["event_timestamp"]
            view["representations"]["core_text"] = "\n".join(
                f"[event_index={e['event_index']}] timestamp={e['event_timestamp']} | log_type={e['log_type']} | event_id={e['event_id']} | event_name={e['event_name']}"
                for e in view["core"]["events"]
            )
            bad = json.dumps({
                "question": (
                    "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                    "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                    "repeated occurrences represent and whether log-entry order is guaranteed to be chronological?"
                ),
                "goal": "Obtain the product-specific information needed to interpret the events, repetitions, and timing."
            })
            good_shared = json.dumps({
                "question": (
                    "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                    "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                    "repeated occurrences represent, how shared timestamps should be interpreted, and whether "
                    "log-entry order is guaranteed to be chronological?"
                ),
                "goal": "Obtain the product-specific information needed to interpret the events, repetitions, shared timestamps, and log ordering."
            })
            client = FakeLLM([bad, good_shared])
            req = build_query_request(manifest=manifest, view=view, client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertIn("shared timestamps", req.question)

    def test_multi_log_group_cannot_be_silently_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            view = copy.deepcopy(views[0])
            for event in view["core"]["events"]:
                if event["event_id"] == 200:
                    event["log_type"] = "Configuration Log"
            view["observed_terms"]["log_types"] = ["Standard Event Log", "Configuration Log"]
            view["representations"]["core_text"] = "\n".join(
                f"[event_index={e['event_index']}] timestamp={e['event_timestamp']} | log_type={e['log_type']} | event_id={e['event_id']} | event_name={e['event_name']}"
                for e in view["core"]["events"]
            )
            bad = json.dumps({
                "question": (
                    "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                    "(Power failure grid), including what repeated occurrences represent and whether log-entry order "
                    "is guaranteed to be chronological?"
                ),
                "goal": "Obtain the product-specific information needed to interpret event 21, its repetitions, and timing."
            })
            client = FakeLLM([bad, GOOD])
            req = build_query_request(manifest=manifest, view=view, client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertIn("Standard Event Log", req.question)
            self.assertIn("Configuration Log", req.question)

    def test_prompt_includes_deterministic_required_information_aspects(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([GOOD])
            build_query_request(manifest=manifest, view=views[0], client=client)
            user_prompt = client.calls[0][1]
            self.assertIn('"required_information_aspects"', user_prompt)
            self.assertIn('"event_semantics"', user_prompt)
            self.assertIn('"repetition_semantics"', user_prompt)
            self.assertIn('"log_order_timestamp_semantics"', user_prompt)


    def test_goal_guarantee_wording_is_neutralized_without_second_llm_call(self):
        first_pass = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                "repeated occurrences represent and whether log-entry order is guaranteed to be chronological?"
            ),
            "goal": "Obtain the event semantics and the guaranteed chronological ordering of log entries."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([first_pass])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertFalse(req.query_generation.fallback_used)
            self.assertIn("whether chronological log-entry order is guaranteed", req.goal)
            self.assertNotIn("the guaranteed chronological ordering", req.goal)

    def test_missing_required_aspect_is_completed_without_second_llm_call(self):
        first_pass = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), including what "
                "repeated occurrences represent?"
            ),
            "goal": "Obtain the product-specific information needed to interpret the named events and their repetitions."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root); client = FakeLLM([first_pass])
            req = build_query_request(manifest=manifest, view=views[0], client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertFalse(req.query_generation.fallback_used)
            self.assertIn("whether log-entry order is guaranteed to be chronological", req.question)

    def test_heterogeneous_fallback_preserves_all_event_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            view = copy.deepcopy(views[0])
            fraud = [
                (40, "Terminal cover removed"),
                (44, "Meter cover removed"),
                (197, "Modem cover removed"),
                (45, "Meter cover closed"),
                (198, "Modem cover closed"),
                (41, "Terminal cover closed"),
                (91, "Current reversal"),
            ]
            for idx, event in enumerate(view["core"]["events"]):
                if idx < len(fraud):
                    event["event_id"], event["event_name"] = fraud[idx]
                    event["log_type"] = "Fraud Event Log"
                else:
                    event["event_id"] = 96 if idx % 2 == 0 else 98
                    event["event_name"] = (
                        "Disconnector passive activity calendar programmed"
                        if event["event_id"] == 96 else
                        "Load Mgmt passive activity calendar programmed"
                    )
                    event["log_type"] = "Disconnector Control Log"
            all_pairs = fraud + [
                (96, "Disconnector passive activity calendar programmed"),
                (98, "Load Mgmt passive activity calendar programmed"),
            ]
            view["observed_terms"]["event_ids"] = [event_id for event_id, _ in all_pairs]
            view["observed_terms"]["event_names"] = [name for _, name in all_pairs]
            view["observed_terms"]["log_types"] = ["Fraud Event Log", "Disconnector Control Log"]
            view["observed_terms"]["repeated_event_ids"] = {"96": 6, "98": 7}
            view["observed_terms"]["repeated_event_names"] = {
                "Disconnector passive activity calendar programmed": 6,
                "Load Mgmt passive activity calendar programmed": 7,
            }
            view["representations"]["core_text"] = "\n".join(
                f"[event_index={e['event_index']}] timestamp={e['event_timestamp']} | log_type={e['log_type']} | event_id={e['event_id']} | event_name={e['event_name']}"
                for e in view["core"]["events"]
            )
            client = FakeLLM([RuntimeError("timeout"), RuntimeError("timeout")])
            req = build_query_request(manifest=manifest, view=view, client=client)
            self.assertTrue(req.query_generation.fallback_used)
            for event_id, _ in all_pairs:
                self.assertRegex(req.question, rf"\b{event_id}\b")
            self.assertIn("Fraud Event Log", req.question)
            self.assertIn("Disconnector Control Log", req.question)


    def test_documented_relationship_goal_is_neutralized_without_second_llm_call(self):
        first_pass = json.dumps({
            "question": (
                "For product VOLTA and meter type MX100, what documented event semantics apply to event 21 "
                "(Power failure grid) and event 200 (E-meter configuration locally modified), including what repeated "
                "occurrences represent and whether log-entry order is guaranteed to be chronological?"
            ),
            "goal": "Obtain the documented relationship between the Standard Event Log and Configuration Log."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); manifest, _, views = _fixture(root)
            view = copy.deepcopy(views[0])
            for event in view["core"]["events"]:
                if event["event_id"] == 200:
                    event["log_type"] = "Configuration Log"
            view["observed_terms"]["log_types"] = ["Standard Event Log", "Configuration Log"]
            view["representations"]["core_text"] = "\n".join(
                f"[event_index={e['event_index']}] timestamp={e['event_timestamp']} | log_type={e['log_type']} | event_id={e['event_id']} | event_name={e['event_name']}"
                for e in view["core"]["events"]
            )
            client = FakeLLM([first_pass])
            req = build_query_request(manifest=manifest, view=view, client=client)
            self.assertEqual(req.query_generation.attempts, 1)
            self.assertIn("whether any documented relationship exists", req.goal)
            self.assertNotIn("the documented relationship between", req.goal)

    def test_run_report_records_retry_reasons_without_changing_request_schema(self):
        bad = json.dumps({
            "question": "For VOLTA MX100, what does this sequence mean for event 21 (Power failure grid)?",
            "goal": "Understand this sequence."
        })
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); _fixture(root)
            client = FakeLLM([bad, GOOD, GOOD, GOOD])
            report = run_independent(
                analysis_id="analysis_001", client=client, output_root=root, overwrite=True
            )
            self.assertEqual(report["retry_count"], 1)
            self.assertEqual(report["retried_sequence_count"], 1)
            self.assertEqual(report["retried_analysis_unit_ids"], ["seq_00000"])
            reasons = report["retry_reasons_by_analysis_unit"]["seq_00000"]
            self.assertEqual(reasons[0]["after_attempt"], 1)
            self.assertTrue(any("deictic" in err.lower() for err in reasons[0]["errors"]))
            rows = list(iter_jsonl(root / "analysis_001" / "rag" / "query_requests.jsonl"))
            self.assertNotIn("retry_reasons", rows[0]["query_generation"])


if __name__ == "__main__":
    unittest.main()
