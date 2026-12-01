from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.memory.analysis_state.tool import create_analysis_state
from meterwatch.memory.analysis_state.integration import register_log_units, register_non_log_units, register_tool_output
from meterwatch.detection.llm_judge_aux.tool import main
from meterwatch.detection.llm_judge_aux.shared_memory import resolve_detector_output
from tests.shared_memory_snapshot import assert_external_journals_updated, snapshot_shared_memory


class JudgeAuxSharedMemoryV3Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / 'processed'
        self.analysis_id = 'judge_aux_v3_test'
        _, self.state_file = create_analysis_state(
            analysis_id=self.analysis_id,
            output_root=self.root,
            product='VOLTA',
            meter_id='M1',
            meter_type='MX100',
            user_goal='test',
        )

        log_units = Path(self.tmp.name) / 'analysis_units.jsonl'
        log_units.write_text(json.dumps({
            'schema_version':'1.0','analysis_id':self.analysis_id,
            'analysis_unit_id':'seq_00000','sequence_index':0,
            'start_event_index':0,'end_event_index':19,'event_indices':list(range(20)),
            'window_size':20,'stride':5,
        })+'\n', encoding='utf-8')
        register_log_units(state_path=self.state_file, log_units_jsonl=log_units, event_count=20)

        non_log_units = Path(self.tmp.name) / 'aux_units.jsonl'
        non_log_units.write_text(json.dumps({
            'schema_version':'1.0','status':'success','tool':'Auxiliary_Detector_Adapter',
            'analysis_id':self.analysis_id,'analysis_unit_id':'aux_abc_0000','iteration':1,
            'source_kind':'auxiliary_non_log','block_name':'Load_Profile','question':'Q','goal':'G',
            'chunk':{'file_name':'aux.json','chunk_index':0,'start_row':0,'end_row_exclusive':20,'chunk_text':'Clock=x','context_chunk':{},'is_toon':False},
            'source_refs':{'input_path':'aux.json'},
        })+'\n', encoding='utf-8')
        register_non_log_units(state_path=self.state_file, non_log_units_jsonl=non_log_units)

        self.detector = Path(self.tmp.name) / 'hybrid_detector_i1.json'
        self.detector.write_text(json.dumps({
            'schema_version':'1.0','status':'success','tool':'Hybrid_Detector','tool_version':'1.0.2',
            'analysis_id':self.analysis_id,'analysis_unit_id':'aux_abc_0000','iteration':1,
            'source_kind':'auxiliary_non_log','detections':[],
            'summary':{'candidate_count':0,'unknown_only':True},
        }), encoding='utf-8')
        register_tool_output(
            state_path=self.state_file, tool_name='Hybrid_Detector', output_json=self.detector,
            analysis_unit_id='aux_abc_0000', unit_type='non_log', iteration=1,
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_resolve_detector_output_reads_from_non_logs(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        resolved = resolve_detector_output(
            analysis_id=self.analysis_id, analysis_unit_id='aux_abc_0000', iteration=1,
            output_root=self.root,
        )
        self.assertEqual(resolved, self.detector.resolve())
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))

    def test_main_writes_judge_artifact_without_mutating_shared_memory(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        rc = main([
            'run', '--analysis-id', self.analysis_id,
            '--analysis-unit-id', 'aux_abc_0000',
            '--output-root', str(self.root),
        ])
        self.assertEqual(rc, 0)
        out = self.root / self.analysis_id / 'rag' / 'judge' / 'aux_abc_0000' / 'llm_judge_i1.json'
        payload = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual(payload['verdict'], 'no_anomaly')
        self.assertTrue(payload['summary']['llm_calls_skipped'])
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id)
        )

    def test_aux_judge_still_reads_non_logs_only(self) -> None:
        before = snapshot_shared_memory(self.root, self.analysis_id)
        with self.assertRaises(KeyError):
            resolve_detector_output(
                analysis_id=self.analysis_id, analysis_unit_id='seq_00000',
                iteration=1, output_root=self.root,
            )
        self.assertEqual(before, snapshot_shared_memory(self.root, self.analysis_id))

    def test_iteration_two_explicit_input_does_not_mutate_shared_memory(self) -> None:
        detector_i2 = Path(self.tmp.name) / 'hybrid_detector_i2.json'
        detector_i2.write_text(json.dumps({
            'schema_version':'1.0','status':'success','tool':'Hybrid_Detector','tool_version':'1.0.2',
            'analysis_id':self.analysis_id,'analysis_unit_id':'aux_abc_0000','iteration':2,
            'source_kind':'auxiliary_non_log','detections':[],
            'summary':{'candidate_count':0,'unknown_only':True},
        }), encoding='utf-8')
        before = snapshot_shared_memory(self.root, self.analysis_id)
        rc = main([
            'run', '--analysis-id', self.analysis_id,
            '--analysis-unit-id', 'aux_abc_0000', '--analysis-iteration', '2',
            '--output-root', str(self.root), '--detector-output', str(detector_i2),
        ])
        self.assertEqual(rc, 0)
        out = self.root / self.analysis_id / 'rag' / 'judge' / 'aux_abc_0000' / 'llm_judge_i2.json'
        self.assertTrue(out.is_file())
        assert_external_journals_updated(
            self, before, snapshot_shared_memory(self.root, self.analysis_id)
        )


if __name__ == '__main__':
    unittest.main()
