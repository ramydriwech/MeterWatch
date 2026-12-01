import unittest
from unittest.mock import patch
from meterwatch.detection.llm_judge.tool import aggregate_judge_confidence, flatten_detection, parse_llm_json_strict, validate_grounding, judge_detection, run_judge

class JudgeTests(unittest.TestCase):
    def test_flatten_interface_matches_historical_flat_fields(self):
        flat=flatten_detection({'candidate':{'title':'Bad event','span':{'start_row':1,'end_row':1}},'meter_id':'M'})
        self.assertEqual(flat['candidate.title'],'Bad event'); self.assertEqual(flat['candidate.span.start_row'],1)
    def test_strict_schema(self):
        self.assertIsNone(parse_llm_json_strict('{"verdict":"false_positive","reason_of_verdict":"clear benign context","evidence":["x"],"severity":"low"}'))
        self.assertIsNone(parse_llm_json_strict('{"verdict":"needs_review","reason_of_verdict":"there is insufficient context","evidence":["x"]}'))
        self.assertIsNotNone(parse_llm_json_strict('{"verdict":"needs_review","confidence":0.2,"reason_of_verdict":"there is insufficient context","evidence":["x"]}'))
    def test_exact_grounding(self):
        p={'verdict':'needs_review','confidence':0.2,'reason_of_verdict':'There is insufficient evidence.','evidence':['candidate.title: A']}
        self.assertTrue(validate_grounding(p,'- candidate.title: A'))
        p['evidence']=['invented']; self.assertFalse(validate_grounding(p,'- candidate.title: A'))
    @patch('meterwatch.detection.llm_judge.tool.generate_with_fallback')
    def test_retry_then_success(self, gen):
        gen.side_effect=[('bad','m',[]),('{"verdict":"true_positive","confidence":0.9,"reason_of_verdict":"The quoted event is clearly anomalous.","evidence":["- candidate.title: Bad event"],"severity":"medium"}','m',[])]
        out=judge_detection(detection_text='- candidate.title: Bad event',backend='ollama',host='x',models=['m'],max_attempts=4)
        self.assertEqual(out['verdict'],'true_positive'); self.assertEqual(out['judge_status'],'ok_after_retry_2')
        self.assertEqual(out['confidence'],0.65)
    @patch('meterwatch.detection.llm_judge.tool.generate_with_fallback')
    def test_fallback_is_needs_review(self, gen):
        gen.return_value=('not json','m',[])
        out=judge_detection(detection_text='- candidate.title: Bad event',backend='ollama',host='x',models=['m'],max_attempts=2)
        self.assertEqual(out['verdict'],'needs_review'); self.assertEqual(out['judge_status'],'fallback_needs_review')
        self.assertEqual(out['confidence'],0.0)
    def test_no_detection_skips_llm(self):
        out=run_judge(detector_result={'analysis_id':'a','analysis_unit_id':'s','iteration':1,'detections':[]},backend='ollama',model='m',fallback_models=[],host='x')
        self.assertEqual(out['verdict'],'no_anomaly'); self.assertTrue(out['summary']['llm_calls_skipped'])
        self.assertEqual(out['confidence'],0.0)
    def test_global_confidence_aggregation_matches_verdict_semantics(self):
        self.assertEqual(aggregate_judge_confidence([{'judge_confidence':0.7},{'judge_confidence':0.9}],[],[]),0.9)
        self.assertEqual(aggregate_judge_confidence([],[{'judge_confidence':0.8},{'judge_confidence':0.6}],[]),0.6)
        self.assertEqual(aggregate_judge_confidence([],[],[{'judge_confidence':0.4}]),0.0)

if __name__=='__main__': unittest.main()
