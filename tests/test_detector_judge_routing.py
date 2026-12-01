from __future__ import annotations
import json, tempfile, unittest
from pathlib import Path
from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import register_log_units, register_tool_output

class DetectorJudgeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.t=tempfile.TemporaryDirectory(); self.root=Path(self.t.name)/'processed'; self.aid='a'
        _,self.state_path=create_analysis_state(analysis_id=self.aid,output_root=self.root,product='volta',meter_ids=['M1'],meter_type='MX100',user_goal='x')
        units=Path(self.t.name)/'units.jsonl'; units.write_text(json.dumps({'schema_version':'1.0','analysis_id':self.aid,'analysis_unit_id':'seq_00000','sequence_index':0,'start_event_index':0,'end_event_index':19,'event_indices':list(range(20)),'window_size':20,'stride':5,'context':{'before_event_indices':[],'after_event_indices':[]}})+'\n')
        register_log_units(state_path=self.state_path,log_units_jsonl=units,event_count=20)
    def tearDown(self): self.t.cleanup()
    def write(self,name,payload):
        p=Path(self.t.name)/name; p.write_text(json.dumps(payload)); return p
    def test_detector_routes_to_new_stage(self):
        p=self.write('det.json',{'status':'success','analysis_id':self.aid,'analysis_unit_id':'seq_00000','iteration':1,'tool':'Hybrid_Detector','summary':{'candidate_count':1}})
        s=register_tool_output(state_path=self.state_path,tool_name='Hybrid_Detector',output_json=p,analysis_unit_id='seq_00000',iteration=1)
        row=s.logs['seq_00000'].iterations[0]
        self.assertEqual(row.rag.detector.status,'completed'); self.assertTrue(row.rag.detector.output_ref.endswith('det.json'))
        self.assertEqual(row.rag.llm_as_judge.status,'pending')
    def test_judge_routes_to_current_llm_as_judge_stage(self):
        p=self.write('judge.json',{'status':'success','analysis_id':self.aid,'analysis_unit_id':'seq_00000','iteration':1,'tool':'LLM_as_a_Judge','verdict':'needs_review','summary':{'tp_count':0,'needs_review_count':1}})
        s=register_tool_output(state_path=self.state_path,tool_name='LLM_as_a_Judge',output_json=p,analysis_unit_id='seq_00000',iteration=1)
        row=s.logs['seq_00000'].iterations[0]
        self.assertEqual(row.rag.llm_as_judge.status,'completed')
        self.assertTrue(row.rag.llm_as_judge.output_ref.endswith('judge.json'))
        self.assertEqual(row.rag.llm_as_judge.verdict,'needs_review')
if __name__=='__main__': unittest.main()
