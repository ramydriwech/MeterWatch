from __future__ import annotations

import argparse
import json
import math
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Mapping, Union

from meterwatch.detection.llm_judge.runtime import generate_with_fallback
from meterwatch.detection.llm_judge.shared_memory import read_json, resolve_detector_output
from meterwatch.memory.analysis_state.external_journal import JournalArtifact, journaled_cli

TOOL_NAME='LLM_as_a_Judge'; TOOL_VERSION='1.0.1'
JUDGE_CONFIDENCE_METHOD='judge_epistemic_v1'
from meterwatch.paths import PROMPTS_DIR
PROMPTS=PROMPTS_DIR/'llm_as_a_judge'
SYSTEM_PROMPT=(PROMPTS/'judge_system_prompt.md').read_text(encoding='utf-8').strip()
USER_TEMPLATE=(PROMPTS/'judge_user_prompt.md').read_text(encoding='utf-8').strip()
FIX_TEMPLATE=(PROMPTS/'judge_fix_prompt.md').read_text(encoding='utf-8').strip()

EXACT_REMOVE_KEYS={"chunk.start_row","chunk.end_row_exclusive","context_chunk.lookback_rows","retrieved_docs","llm_dt_s","candidate.span.start_row","candidate.span.end_row","candidate.confidence","candidate.evidence[0].source","candidate.evidence[0].ref_id","match_score"}
REMOVE_PATTERNS=[re.compile(r'^context_before_detection\[\d+\]\.row$')]
ALLOWED_VERDICTS={'true_positive','false_positive','needs_review'}; ALLOWED_SEVERITIES={'critical','medium','low'}


def flatten_json(prefix: str, obj: Any, out: dict[str,Any]) -> None:
    if isinstance(obj,dict):
        for k,v in obj.items(): flatten_json(f'{prefix}.{k}' if prefix else str(k),v,out)
    elif isinstance(obj,list):
        for i,item in enumerate(obj): flatten_json(f'{prefix}[{i}]',item,out)
    else: out[prefix]=obj

def flatten_detection(det: Mapping[str,Any]) -> dict[str,Any]:
    out={}; flatten_json('',dict(det),out); return out

def should_remove_key(key: str) -> bool: return key in EXACT_REMOVE_KEYS or any(p.match(key) for p in REMOVE_PATTERNS)
def prune_detection(det: dict[str,Any]) -> dict[str,Any]: return {k:v for k,v in det.items() if not should_remove_key(k)}
def natural_sort_key(s: str) -> list[Union[str,int]]:
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r'(\d+)',s)]
def ordered_keys(d: dict[str,Any]) -> list[str]: return sorted(d.keys(),key=natural_sort_key)
def value_to_text(value: Any,max_len: int=1000) -> str:
    text=value.strip() if isinstance(value,str) else json.dumps(value,ensure_ascii=False)
    return text if len(text)<=max_len else text[:max_len-3]+'...'

def detection_to_text(det: dict[str,Any]) -> str:
    lines=['DETECTION SUMMARY']; used=set(); priority=['meter_id','file_name','timestamp','event_timestamp','error_timestamp','candidate.issue_type','candidate.title','candidate.explanation','candidate.violated_rule','candidate.matched_jira_keys']
    for key in priority:
        if key in det: lines.append(f'- {key}: {value_to_text(det[key])}'); used.add(key)
    meta_patterns=[re.compile(r'.*meter.*id.*',re.I),re.compile(r'.*file.*name.*',re.I),re.compile(r'.*(timestamp|time|date).*$',re.I)]
    for key in ordered_keys(det):
        if key not in used and any(p.match(key) for p in meta_patterns): lines.append(f'- {key}: {value_to_text(det[key])}'); used.add(key)
    for key in ordered_keys(det):
        if key not in used and key.startswith('candidate.'): lines.append(f'- {key}: {value_to_text(det[key])}'); used.add(key)
    status=[k for k in ordered_keys(det) if k not in used and (k.startswith('lp_status_raw') or k.startswith('lp_status_decoded'))]
    if status:
        lines+=['','STATUS EVIDENCE']
        for key in status: lines.append(f'- {key}: {value_to_text(det[key])}'); used.add(key)
    context=[k for k in ordered_keys(det) if k not in used and (re.match(r'^context_before_detection\[\d+\]\.text$',k) or k.startswith('context_prev_all'))]
    if context:
        lines+=['','CONTEXT']
        for key in context: lines.append(f'- {key}: {value_to_text(det[key],1500)}'); used.add(key)
    additional=[]
    for key in ordered_keys(det):
        if key in used or key in {'verdict','reason_of_verdict','judge_status','error_type','judge_error_detail'}: continue
        additional.append(f'- {key}: {value_to_text(det[key])}'); used.add(key)
    if additional: lines+=['','ADDITIONAL FIELDS',*additional]
    return '\n'.join(lines).strip()

def render(template: str, **values: Any) -> str: return template.format(**values)
def make_user_prompt(text: str) -> str: return render(USER_TEMPLATE,detection_text=text)
def make_fix_prompt(text: str,previous: str) -> str: return render(FIX_TEMPLATE,detection_text=text,previous_output=previous)
def extract_json_object(text: str) -> str:
    s=text.strip()
    if s.startswith('{') and s.endswith('}'): return s
    a=s.find('{'); b=s.rfind('}'); return s[a:b+1] if a!=-1 and b!=-1 and a<b else s

def parse_llm_json_strict(raw: str) -> dict[str,Any]|None:
    try: obj=json.loads(extract_json_object(raw))
    except Exception: return None
    if not isinstance(obj,dict): return None
    verdict=obj.get('verdict'); reason=obj.get('reason_of_verdict'); evidence=obj.get('evidence'); confidence=obj.get('confidence'); has_severity='severity' in obj; severity=obj.get('severity')
    if isinstance(severity,str): severity=severity.strip().lower()
    if verdict not in ALLOWED_VERDICTS: return None
    if isinstance(confidence,bool) or not isinstance(confidence,(int,float)): return None
    confidence=float(confidence)
    if not math.isfinite(confidence) or not 0.0<=confidence<=1.0: return None
    if verdict=='true_positive':
        if severity not in ALLOWED_SEVERITIES: return None
    elif has_severity: return None
    if not isinstance(reason,str) or not re.sub(r'\s+',' ',reason).strip(): return None
    if not isinstance(evidence,list) or not evidence: return None
    cleaned=[]
    for x in evidence:
        if not isinstance(x,str) or not x.strip(): return None
        cleaned.append(x.strip())
    result={'verdict':verdict,'confidence':confidence,'reason_of_verdict':re.sub(r'\s+',' ',reason).strip(),'evidence':cleaned}
    if verdict=='true_positive': result['severity']=severity
    return result

def validate_grounding(parsed: dict[str,Any], detection_text: str) -> bool:
    ev=parsed.get('evidence',[])
    if not isinstance(ev,list) or not ev: return False
    if any(not isinstance(x,str) or not x.strip() or x not in detection_text for x in ev): return False
    reason=parsed.get('reason_of_verdict',''); return isinstance(reason,str) and len(reason.strip())>=10

def confidence_cap(verdict: str, detection_text: str) -> float:
    """Apply a conservative confidence rubric without changing the Judge verdict."""
    if verdict == 'needs_review':
        return 0.49
    violated_rule = None
    for line in detection_text.splitlines():
        if line.strip().lower().startswith('- candidate.violated_rule:'):
            violated_rule = line.split(':',1)[1].strip().casefold()
            break
    if violated_rule in {None,'','null','none'}:
        return 0.65
    return 0.95

def pick_fallback_evidence(text: str,max_items: int=2,max_len: int=200) -> list[str]:
    lines=[x.strip() for x in text.splitlines() if x.strip()]; out=[]
    for line in lines:
        s=line[:max_len]
        if s and s not in out: out.append(s)
        if len(out)>=max_items: break
    if not out and text.strip(): out=[text.strip()[:max_len]]
    return out or ['']
def guaranteed_needs_review(detail: str,text: str) -> dict[str,Any]:
    return {'verdict':'needs_review','confidence':0.0,'confidence_method':JUDGE_CONFIDENCE_METHOD,'reason_of_verdict':'LLM did not return valid grounded JSON after retries; manual review is required. '+f'Detail: {detail}','evidence':pick_fallback_evidence(text),'judge_status':'fallback_needs_review','error_type':None,'judge_error_detail':detail}

def judge_detection(*, detection_text: str, backend: str, host: str, models: list[str], timeout: float=300, max_attempts: int=4, temperature: float=0.0, num_predict: int=300) -> dict[str,Any]:
    last_raw=None; last_detail=None; used_models=[]
    for attempt in range(1,max_attempts+1):
        prompt=make_user_prompt(detection_text) if last_raw is None else make_fix_prompt(detection_text,last_raw)
        try:
            raw,used,errors=generate_with_fallback(backend=backend,host=host,models=models,system_prompt=SYSTEM_PROMPT,user_prompt=prompt,timeout=timeout,temperature=temperature,num_predict=num_predict)
            last_raw=raw; used_models.append({'attempt':attempt,'model':used,'fallback_errors':errors})
        except Exception as exc:
            last_detail=f'LLM call failed on attempt {attempt}/{max_attempts}: {exc}'
            if attempt<max_attempts: continue
            return {**guaranteed_needs_review(last_detail,detection_text),'runtime_attempts':used_models}
        parsed=parse_llm_json_strict(raw)
        if parsed is None:
            last_detail=f'Attempt {attempt}/{max_attempts}: invalid JSON returned by model'
            if attempt<max_attempts: continue
            return {**guaranteed_needs_review(last_detail,detection_text),'runtime_attempts':used_models}
        if not validate_grounding(parsed,detection_text):
            last_detail=f'Attempt {attempt}/{max_attempts}: JSON parsed but grounding/schema validation failed'
            if attempt<max_attempts: continue
            return {**guaranteed_needs_review(last_detail,detection_text),'runtime_attempts':used_models}
        parsed['confidence']=min(float(parsed['confidence']),confidence_cap(str(parsed['verdict']),detection_text))
        return {**parsed,'confidence_method':JUDGE_CONFIDENCE_METHOD,'judge_status':'ok' if attempt==1 else f'ok_after_retry_{attempt}','error_type':None,'judge_error_detail':None,'runtime_attempts':used_models}
    return {**guaranteed_needs_review(last_detail or 'Unknown judge failure',detection_text),'runtime_attempts':used_models}

def process_detections(*, detections: list[dict[str,Any]], backend: str, host: str, models: list[str], timeout: float, max_attempts: int, temperature: float, num_predict: int) -> list[dict[str,Any]]:
    processed=[]
    for original in detections:
        flat=flatten_detection(original); pruned=prune_detection(flat); text=detection_to_text(pruned)
        judgment=judge_detection(detection_text=text,backend=backend,host=host,models=models,timeout=timeout,max_attempts=max_attempts,temperature=temperature,num_predict=num_predict)
        pruned['verdict']=judgment.get('verdict'); pruned['reason_of_verdict']=judgment.get('reason_of_verdict'); pruned['judge_status']=judgment.get('judge_status'); pruned['error_type']=judgment.get('error_type')
        pruned['judge_confidence']=float(judgment.get('confidence') or 0.0); pruned['judge_confidence_method']=str(judgment.get('confidence_method') or JUDGE_CONFIDENCE_METHOD)
        if judgment.get('judge_error_detail') is not None: pruned['judge_error_detail']=judgment['judge_error_detail']
        if judgment.get('evidence'): pruned['judge_evidence']=judgment['evidence']
        if judgment.get('verdict')=='true_positive' and judgment.get('severity'): pruned['severity']=judgment['severity']
        else: pruned.pop('severity',None)
        pruned['_judge_runtime_attempts']=judgment.get('runtime_attempts',[])
        processed.append(pruned)
    return processed

def split_judged(detections: list[dict[str,Any]]):
    tp=[]; fp=[]; nr=[]
    for d in detections:
        v=str(d.get('verdict') or '').strip().lower()
        if v=='true_positive': tp.append(d)
        elif v=='false_positive': x=deepcopy(d); x.pop('severity',None); fp.append(x)
        else: x=deepcopy(d); x.pop('severity',None); nr.append(x)
    return tp,fp,nr

def aggregate_judge_confidence(tp: list[dict[str,Any]], fp: list[dict[str,Any]], nr: list[dict[str,Any]]) -> float:
    if tp:
        return max(float(row.get('judge_confidence') or 0.0) for row in tp)
    if nr:
        return 0.0
    if fp:
        return min(float(row.get('judge_confidence') or 0.0) for row in fp)
    return 0.0

def run_judge(*, detector_result: Mapping[str,Any], backend: str, model: str, fallback_models: list[str], host: str, timeout: float=300, max_attempts: int=4, temperature: float=0.0, num_predict: int=300) -> dict[str,Any]:
    detections=[dict(x) for x in (detector_result.get('detections') or []) if isinstance(x,Mapping)]
    processed=process_detections(detections=detections,backend=backend,host=host,models=[model,*[m for m in fallback_models if m!=model]],timeout=timeout,max_attempts=max_attempts,temperature=temperature,num_predict=num_predict) if detections else []
    tp,fp,nr=split_judged(processed)
    if tp: verdict='anomaly_detected'
    elif nr: verdict='needs_review'
    else: verdict='no_anomaly'
    confidence=aggregate_judge_confidence(tp,fp,nr)
    return {'schema_version':'1.0','status':'success','tool':TOOL_NAME,'tool_version':TOOL_VERSION,'analysis_id':detector_result.get('analysis_id'),'analysis_unit_id':detector_result.get('analysis_unit_id'),'iteration':int(detector_result.get('iteration') or 1),'mode':'legacy_tp_fp_needs_review','verdict':verdict,'confidence':confidence,'confidence_method':JUDGE_CONFIDENCE_METHOD,'judged_detections':processed,'tp':tp,'fp':fp,'needs_review':nr,'summary':{'input_detection_count':len(detections),'tp_count':len(tp),'fp_count':len(fp),'needs_review_count':len(nr),'llm_calls_skipped':not bool(detections)}}

def output_path(root: str|Path,analysis_id: str,unit: str,iteration: int)->Path: return Path(root).expanduser().resolve()/analysis_id/'rag'/'judge'/unit/f'llm_judge_i{iteration}.json'
def _journal_artifacts(options: Mapping[str,Any], result: Any) -> list[JournalArtifact]:
    path=output_path(options.get('output_root','data/processed'),str(options['analysis_id']),str(options['analysis_unit_id']),int(options.get('analysis_iteration',1)))
    return [JournalArtifact(path=path,status='failed' if result else 'success')]
@journaled_cli(TOOL_NAME,artifact_resolver=_journal_artifacts,unit_type='log',input_fields=('analysis_id','analysis_unit_id','analysis_iteration','backend','model'))
def main(argv: list[str]|None=None)->int:
    ap=argparse.ArgumentParser(description='Historical LLM-as-a-Judge adapted to current detector outputs.'); sub=ap.add_subparsers(dest='cmd',required=True); p=sub.add_parser('run')
    p.add_argument('--analysis-id',required=True); p.add_argument('--analysis-unit-id',required=True); p.add_argument('--analysis-iteration',type=int,default=1); p.add_argument('--output-root',default='data/processed'); p.add_argument('--detector-output',default=None)
    p.add_argument('--backend',choices=["ollama","groq"],default='ollama'); p.add_argument('--model',default='qwen3:4b-instruct'); p.add_argument('--fallback-model',action='append',default=[]); p.add_argument('--ollama-host',default='http://localhost:11434'); p.add_argument('--timeout',type=float,default=300); p.add_argument('--max-attempts',type=int,default=4); p.add_argument('--temperature',type=float,default=0.0); p.add_argument('--num-predict',type=int,default=300); p.add_argument('--overwrite',action='store_true')
    a=ap.parse_args(argv); source=resolve_detector_output(analysis_id=a.analysis_id,analysis_unit_id=a.analysis_unit_id,iteration=a.analysis_iteration,output_root=a.output_root,explicit=a.detector_output); det=read_json(source)
    if str(det.get('analysis_id') or '') and str(det.get('analysis_id'))!=a.analysis_id: raise ValueError('Detector analysis_id mismatch')
    if str(det.get('analysis_unit_id') or '') and str(det.get('analysis_unit_id'))!=a.analysis_unit_id: raise ValueError('Detector analysis_unit_id mismatch')
    result=run_judge(detector_result=det,backend=a.backend,model=a.model,fallback_models=a.fallback_model,host=a.ollama_host,timeout=a.timeout,max_attempts=a.max_attempts,temperature=a.temperature,num_predict=a.num_predict); result['refs']={'detector_output_path':str(source)}
    out=output_path(a.output_root,a.analysis_id,a.analysis_unit_id,a.analysis_iteration)
    if out.exists() and not a.overwrite: raise FileExistsError(f'Output exists: {out}; pass --overwrite')
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(str(out)); return 0
if __name__=='__main__': raise SystemExit(main())
