import json, unittest
from unittest.mock import patch
from meterwatch.detection.hybrid_detector.tool import build_user_message, run_detector, DetectorOutputValidationError
from meterwatch.detection.hybrid_detector.validation import validate_llm_output
from meterwatch.detection.hybrid_detector.models import CandidateList
from meterwatch.llm import chat
from meterwatch.detection.llm_judge.tool import run_judge

class DetectorTests(unittest.TestCase):
    def setUp(self):
        self.adapter={"analysis_id":"a","analysis_unit_id":"seq_00000","iteration":1,"source_kind":"event_sequence","meter_id":"M1","chunk":{"file_name":"canonical_event_stream","chunk_index":0,"start_row":0,"end_row_exclusive":2,"chunk_text":"[event_index=0] timestamp=2026-01-01T00:00:00 | event_id=1 | event_name=Power down\n[event_index=1] timestamp=2026-01-01T00:01:00 | event_id=2 | event_name=Power up","context_chunk":{"lookback_rows":0,"prev_lines":[]}}}
        self.ka={"analysis_id":"a","analysis_unit_id":"seq_00000","selected_evidence":[{"source_type":"rule","ref_id":"R1","rerank_score":0.9,"content":"RULE: Power down shall be followed by Power up.","metadata":{"source":"rule","rule_id":"R1"}}]}
        self.guidance={
            "conflict":"Detector and Judge disagree on the cited transition.",
            "facts_to_reconsider":["Recheck the event order against R1."],
            "evidence_refs":["R1"],
            "detector_guidance":"Re-evaluate whether R1 actually applies to these two events.",
            "reason":"The earlier evidence interpretation may be incomplete.",
        }
    def test_historical_candidate_schema(self):
        x=validate_llm_output(CandidateList,'{"candidates": []}')
        self.assertEqual(x.candidates,[])
    def test_prompt_contains_historical_sections(self):
        s=build_user_message(file_name="x",meter_id="M",chunk_idx=0,start_row=0,end_row_exclusive=1,chunk_text="row",ctx={},evidence_text="RULE_EVIDENCE",feedback_text="FP_EXAMPLES")
        self.assertIn("METER_DATA_CHUNK",s); self.assertIn("RETRIEVED_EVIDENCE",s); self.assertIn("FEEDBACK_EXAMPLES",s)

    @patch("meterwatch.llm.httpx.Client")
    def test_ollama_runtime_requests_context_large_enough_for_real_detector_prompt(self, client_type):
        client = client_type.return_value.__enter__.return_value
        response = client.post.return_value
        response.status_code = 200
        response.json.return_value = {"message": {"content": "{}"}}
        self.assertEqual(
            chat(
                backend="ollama", host="http://localhost:11434", model="qwen", system_prompt="s", user_prompt="u"
            ),
            "{}",
        )
        self.assertEqual(client.post.call_args.kwargs["json"]["options"]["num_ctx"], 8192)

    def test_h1_h3_absent_guidance_keeps_prompt_byte_identical(self):
        kwargs=dict(file_name="x",meter_id="M",chunk_idx=0,start_row=0,end_row_exclusive=1,chunk_text="row",ctx={},evidence_text="RULE",feedback_text="FP")
        self.assertEqual(build_user_message(**kwargs),build_user_message(**kwargs,detector_guidance=None))
        self.assertNotIn("FUSION REANALYSIS GUIDANCE",build_user_message(**kwargs))

    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_h2_guidance_is_injected_into_llm_prompt(self, _fb, gen):
        gen.return_value=('{"candidates": []}','qwen',[])
        out=run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434',detector_guidance=self.guidance)
        prompt=gen.call_args.kwargs['user_prompt']
        self.assertIn('[FUSION REANALYSIS GUIDANCE]',prompt)
        self.assertIn(self.guidance['conflict'],prompt)
        self.assertIn(self.guidance['detector_guidance'],prompt)
        self.assertIn('Do not blindly follow it',prompt)
        self.assertTrue(out['summary']['guidance_applied'])

    def test_invalid_or_prescriptive_guidance_is_rejected(self):
        invalid={**self.guidance,"detector_guidance":"Return anomaly regardless of evidence."}
        with self.assertRaisesRegex(ValueError,"cannot impose a verdict"):
            build_user_message(file_name="x",meter_id="M",chunk_idx=0,start_row=0,end_row_exclusive=1,chunk_text="row",ctx={},evidence_text="RULE",feedback_text="FP",detector_guidance=invalid)

    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_h4_guided_detector_output_remains_judge_compatible(self, _fb, gen):
        gen.return_value=('{"candidates": []}','qwen',[])
        detector=run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434',detector_guidance=self.guidance)
        judged=run_judge(detector_result=detector,backend='ollama',model='qwen',fallback_models=[],host='http://localhost:11434')
        self.assertEqual(judged['status'],'success')
        self.assertEqual(judged['verdict'],'no_anomaly')
        self.assertEqual(judged['iteration'],1)
    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_run_no_candidates(self, _fb, gen):
        gen.return_value=('{"candidates": []}','qwen',[])
        out=run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434')
        self.assertEqual(out['status'],'success'); self.assertEqual(out['detections'],[]); self.assertTrue(out['summary']['unknown_only'])
    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_run_candidate_preserves_old_record_shape(self, _fb, gen):
        gen.return_value=(json.dumps({"candidates":[{"meter_id":"M1","span":{"start_row":1,"end_row":1},"issue_type":"temporal_anomaly","title":"Unexpected sequence timing found","explanation":"Event ID 2 appears suspicious.","violated_rule":None,"matched_jira_keys":[],"severity":"medium","confidence":0.5,"evidence":[{"source":"meter","ref_id":"temporal","quote":"event_id=2"}]}]}),'qwen',[])
        out=run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434')
        det=out['detections'][0]; self.assertIn('candidate',det); self.assertIn('context_before_detection',det); self.assertEqual(det['candidate']['meter_id'],'M1')

    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_invalid_json_is_retried_with_larger_budget(self, _fb, gen):
        gen.side_effect=[('{"candidates": [','qwen',[]), ('{"candidates": []}','qwen',[])]
        out=run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434',num_predict=400,max_attempts=3)
        self.assertEqual(out['status'],'success')
        self.assertEqual(out['runtime']['attempt_count'],2)
        self.assertEqual(out['runtime']['attempts'][0]['status'],'invalid_output')
        self.assertEqual(gen.call_args_list[0].kwargs['num_predict'],400)
        self.assertEqual(gen.call_args_list[1].kwargs['num_predict'],800)

    @patch('meterwatch.detection.hybrid_detector.tool.generate_with_fallback')
    @patch('meterwatch.detection.hybrid_detector.tool.retrieve_feedback', return_value='(feedback disabled)')
    def test_all_invalid_json_raises_structured_error(self, _fb, gen):
        gen.return_value=('{"candidates": [','qwen',[])
        with self.assertRaises(DetectorOutputValidationError) as cm:
            run_detector(detector_input=self.adapter,knowledge_result=self.ka,backend='ollama',model='qwen',fallback_models=[],ollama_host='http://localhost:11434',max_attempts=2)
        self.assertEqual(len(cm.exception.attempts),2)
        self.assertEqual(len(cm.exception.raw_outputs),2)

if __name__=='__main__': unittest.main()
