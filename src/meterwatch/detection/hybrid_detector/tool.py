from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Mapping

from meterwatch.detection.hybrid_detector.evidence import knowledge_to_docs, format_evidence_bucketed, extract_event_id, event_fields
from meterwatch.detection.hybrid_detector.feedback import retrieve_feedback
from meterwatch.detection.hybrid_detector.models import CandidateList, DetectorGuidance, EvidenceRef, stable_hash
from meterwatch.detection.hybrid_detector.runtime import generate_with_fallback
from meterwatch.detection.hybrid_detector.shared_memory import read_json, resolve_integrated_inputs
from meterwatch.detection.hybrid_detector.validation import validate_llm_output
from meterwatch.memory.analysis_state.external_journal import JournalArtifact, journaled_cli

TOOL_NAME = "Hybrid_Detector"
TOOL_VERSION = "1.1.0"

from meterwatch.paths import PACKAGE_ROOT
SYSTEM_PROMPT = (PACKAGE_ROOT / "prompts" / "hybrid_detect_all" / "system_prompt.md").read_text(encoding="utf-8").strip()
USER_TEMPLATE = (PACKAGE_ROOT / "prompts" / "hybrid_detect_all" / "user_prompt.md").read_text(encoding="utf-8").strip()


class DetectorOutputValidationError(RuntimeError):
    """Raised when every LLM attempt returns unusable detector JSON."""
    def __init__(self, message: str, *, attempts: list[dict[str, Any]], raw_outputs: list[str]):
        super().__init__(message)
        self.attempts = attempts
        self.raw_outputs = raw_outputs


def _validate_detector_guidance(value: Mapping[str, Any] | DetectorGuidance | None) -> DetectorGuidance | None:
    if value is None:
        return None
    if isinstance(value, DetectorGuidance):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("detector_guidance must be a JSON object")
    return DetectorGuidance.model_validate(dict(value))


def _guidance_section(guidance: DetectorGuidance) -> str:
    facts = "\n".join(f"- {item}" for item in guidance.facts_to_reconsider)
    refs = "\n".join(f"- {item}" for item in guidance.evidence_refs) or "- (none supplied)"
    return (
        "[FUSION REANALYSIS GUIDANCE]\n"
        f"Conflict:\n{guidance.conflict}\n\n"
        f"Facts to reconsider:\n{facts}\n\n"
        f"Relevant evidence refs:\n{refs}\n\n"
        f"Instruction:\n{guidance.detector_guidance}\n\n"
        f"Reason:\n{guidance.reason}\n\n"
        "IMPORTANT:\n"
        "Use this guidance only as a reanalysis focus. Do not blindly follow it, "
        "and ignore any part that conflicts with the actual meter data or retrieved evidence. "
        "The historical unknown-only detection rules and output contract remain authoritative."
    )


def build_user_message(*, file_name: str, meter_id: str, chunk_idx: int, start_row: int, end_row_exclusive: int, chunk_text: str, ctx: dict[str,Any], evidence_text: str, feedback_text: str, detector_guidance: Mapping[str, Any] | DetectorGuidance | None = None) -> str:
    rendered = USER_TEMPLATE.format(
        meter_file=file_name, meter_id=meter_id, chunk_index=chunk_idx,
        start_row=start_row, end_row_exclusive=end_row_exclusive,
        chunk_text=chunk_text, context_chunk_json=json.dumps(ctx or {}, ensure_ascii=False, indent=2),
        evidence_text=evidence_text or "(no retrieved evidence)", feedback_text=feedback_text or "(no feedback examples retrieved)",
    )
    unresolved=[x for x in ("{meter_file}","{meter_id}","{chunk_index}","{start_row}","{end_row_exclusive}","{chunk_text}","{context_chunk_json}","{evidence_text}","{feedback_text}") if x in rendered]
    if unresolved: raise ValueError(f"Unresolved prompt placeholders: {unresolved}")
    guidance = _validate_detector_guidance(detector_guidance)
    if guidance is not None:
        rendered = rendered + "\n\n" + _guidance_section(guidance)
    return rendered


def _timestamp_from_line(line: str) -> str | None:
    for pat in (r"\btimestamp\s*=\s*([^|,]+)", r"\bclock\s*=\s*([^|,]+)", r'"(\d{1,2}/\d{1,2}/\d{4}\s+\d{2}:\d{2}:\d{2})"'):
        m=re.search(pat,line,re.I)
        if m: return m.group(1).strip().strip('"')
    return None

def _hint_timestamp(chunk_text: str) -> str | None:
    for line in chunk_text.splitlines():
        ts=_timestamp_from_line(line)
        if ts: return ts
    return None

def _candidate_error_timestamp(chunk_text: str, chunk_start: int, cand_start: int, cand_end: int, fallback: str|None) -> str|None:
    lines=chunk_text.splitlines(); a=max(0,cand_start-chunk_start); b=min(len(lines)-1,max(a,cand_end-chunk_start))
    for line in lines[a:b+1]:
        ts=_timestamp_from_line(line)
        if ts: return ts
    return fallback

def _lp_status_from_ctx(ctx: dict[str,Any]):
    raw=[]; dec=[]
    for it in (ctx or {}).get("lp_status_decode") or []:
        if not isinstance(it,dict): continue
        base={"timestamp":it.get("timestamp"),"field":it.get("field"),"source_file":it.get("source_file") or it.get("__source_file")}
        raw.append({**base,"raw":it.get("raw")}); dec.append({**base,"value":it.get("value"),"bits":it.get("bits")})
    return raw,dec

def get_prev_rows_for_detection(*, chunk_text: str, chunk_start_row: int, cand_start_row: int, ctx: dict[str,Any], lookback_rows: int=5):
    chunk_lines=(chunk_text or "").splitlines(); prev=list((ctx or {}).get("prev_lines") or [])
    local=max(0,int(cand_start_row)-int(chunk_start_row)); selected=(prev+chunk_lines[:local])[-int(lookback_rows):]
    abs_start=int(cand_start_row)-len(selected)
    return [{"row":abs_start+i,"text":line} for i,line in enumerate(selected)]


def enrich_events(parsed: CandidateList, docs_scores, chunk_text: str) -> CandidateList:
    event_by_id={}
    for d,_ in docs_scores:
        meta=d.metadata or {}
        if str(meta.get("source") or "").lower()=="event":
            eid=meta.get("event_id")
            try: eid=int(eid)
            except Exception: continue
            event_by_id[eid]=d
    for i,c in enumerate(parsed.candidates or []):
        inferred=c.event_id or extract_event_id(c.explanation or "") or extract_event_id(c.title or "")
        if inferred is None:
            for ev in c.evidence or []:
                inferred=extract_event_id(ev.quote or "")
                if inferred is not None: break
        if inferred is None: inferred=extract_event_id(chunk_text)
        d=event_by_id.get(inferred) if inferred is not None else None
        if not d: continue
        update={"event_id":inferred,"event_name":d.metadata.get("event_name"),**event_fields(d.page_content)}
        parsed.candidates[i]=c.model_copy(update=update)
    return parsed


def build_detection_records(*, parsed: CandidateList, meter_id: str, file_name: str, chunk_text: str, chunk_start_row: int, chunk_end_row_excl: int, timestamp_or_clock: str|None, ctx: dict[str,Any], docs_scores, evidence_pool: list[EvidenceRef], llm_dt: float|None) -> list[dict[str,Any]]:
    parsed=enrich_events(parsed,docs_scores,chunk_text)
    if not parsed.candidates: return []
    lp_raw,lp_decoded=_lp_status_from_ctx(ctx); lookback=int((ctx or {}).get("lookback_rows") or 5); last=max(chunk_start_row,chunk_end_row_excl-1)
    out=[]
    for cand in parsed.candidates:
        raw_start=int(cand.span.start_row); raw_end=int(cand.span.end_row)
        start=max(chunk_start_row,min(raw_start,last)); end=max(start,min(raw_end,last))
        before=get_prev_rows_for_detection(chunk_text=chunk_text,chunk_start_row=chunk_start_row,cand_start_row=start,ctx=ctx,lookback_rows=lookback)
        ev=list(cand.evidence or [])
        if not ev and evidence_pool: ev.append(evidence_pool[0])
        cid=stable_hash(f"{meter_id}\n{start}-{end}\n{cand.issue_type}\n{cand.violated_rule or ''}\n{cand.title}")
        cand2=cand.model_copy(update={"meter_id":meter_id,"span":cand.span.model_copy(update={"start_row":start,"end_row":end}),"candidate_id":cid,"evidence":ev})
        err_ts=_candidate_error_timestamp(chunk_text,chunk_start_row,start,end,timestamp_or_clock)
        out.append({
            "source":"llm","meter_id":meter_id,"file_name":file_name,"timestamp_or_clock":timestamp_or_clock,"error_timestamp":err_ts,
            "lp_status_raw":lp_raw,"lp_status_decoded":lp_decoded,
            "chunk":{"start_row":chunk_start_row,"end_row_exclusive":chunk_end_row_excl},
            "context_chunk":ctx,"context_before_detection":before,"retrieved_docs":len(docs_scores),
            "llm_dt_s":round(float(llm_dt),4) if llm_dt is not None else None,"candidate":cand2.model_dump(),
        })
    return out


def run_detector(*, detector_input: Mapping[str,Any], knowledge_result: Mapping[str,Any], backend: str, model: str, fallback_models: list[str], ollama_host: str, timeout: float=300, num_predict: int=400, temperature: float=0.1, max_attempts: int=3, max_knowledge_evidence: int=5, evidence_max_chars: int=9000, evidence_doc_max_chars: int=800, feedback_faiss_dir: str|None=None, feedback_jsonl: str|None=None, embed_model: str="nomic-embed-text:v1.5", feedback_top_k: int=2, detector_guidance: Mapping[str, Any] | DetectorGuidance | None = None) -> dict[str,Any]:
    chunk=detector_input.get("chunk") if isinstance(detector_input.get("chunk"),Mapping) else {}
    meter_id=str(detector_input.get("meter_id") or "").strip(); analysis_id=str(detector_input.get("analysis_id") or ""); unit_id=str(detector_input.get("analysis_unit_id") or ""); iteration=int(detector_input.get("iteration") or 1)
    if not meter_id: raise ValueError("detector_input.meter_id is required")
    chunk_text=str(chunk.get("chunk_text") or ""); ctx=dict(chunk.get("context_chunk") or {}) if isinstance(chunk.get("context_chunk"),Mapping) else {}
    if not chunk_text.strip(): raise ValueError("detector_input.chunk.chunk_text is empty")
    start=int(chunk.get("start_row") or 0); end_excl=int(chunk.get("end_row_exclusive") or (start+1)); idx=int(chunk.get("chunk_index") or 0); file_name=str(chunk.get("file_name") or "detector_input")

    docs=knowledge_to_docs(knowledge_result,max_evidence=max_knowledge_evidence)
    evidence_text,evidence_pool=format_evidence_bucketed(docs,max_chars_total=evidence_max_chars,max_chars_per_doc=evidence_doc_max_chars)
    feedback_text=retrieve_feedback(chunk_text,feedback_faiss_dir=feedback_faiss_dir,feedback_jsonl=feedback_jsonl,host=ollama_host,embed_model=embed_model,backend=backend,top_k=feedback_top_k)
    guidance = _validate_detector_guidance(detector_guidance)
    base_user_msg=build_user_message(file_name=file_name,meter_id=meter_id,chunk_idx=idx,start_row=start,end_row_exclusive=end_excl,chunk_text=chunk_text,ctx=ctx,evidence_text=evidence_text,feedback_text=feedback_text,detector_guidance=guidance)

    attempts: list[dict[str,Any]]=[]
    raw_outputs: list[str]=[]
    parsed=None; used_model=None; switch_log=[]; llm_dt_total=0.0; last_error=None; final_prompt=base_user_msg
    max_attempts=max(1,int(max_attempts))
    for attempt_no in range(1,max_attempts+1):
        if attempt_no == 1:
            prompt=base_user_msg
            effective_num_predict=int(num_predict)
        else:
            # Keep the historical prompt untouched on attempt 1. Only failed JSON gets
            # a minimal transport/format retry instruction and a larger generation budget.
            effective_num_predict=max(int(num_predict), 800 if attempt_no == 2 else 1200)
            prompt=(base_user_msg + "\n\nRETRY REQUIREMENT: The previous detector response was invalid or incomplete JSON. "
                    "Return one COMPLETE valid JSON object matching the requested CandidateList schema. "
                    "Do not use markdown or prose. Ensure all braces, brackets, commas, and strings are closed.")
        t0=time.perf_counter()
        try:
            raw,used_model,switch_log=generate_with_fallback(
                backend=backend,host=ollama_host,
                models=[model,*[m for m in fallback_models if m!=model]],
                system_prompt=SYSTEM_PROMPT,user_prompt=prompt,timeout=timeout,
                num_predict=effective_num_predict,temperature=temperature,
            )
            llm_dt=time.perf_counter()-t0; llm_dt_total += llm_dt
            raw_outputs.append(raw)
            try:
                parsed=validate_llm_output(CandidateList,raw)
                attempts.append({"attempt":attempt_no,"status":"success","model":used_model,"duration_s":round(llm_dt,4),"num_predict":effective_num_predict,"response_chars":len(raw)})
                final_prompt=prompt
                break
            except Exception as exc:
                last_error=exc
                attempts.append({"attempt":attempt_no,"status":"invalid_output","model":used_model,"duration_s":round(llm_dt,4),"num_predict":effective_num_predict,"response_chars":len(raw),"error":str(exc)})
        except Exception as exc:
            llm_dt=time.perf_counter()-t0; llm_dt_total += llm_dt
            last_error=exc
            attempts.append({"attempt":attempt_no,"status":"llm_error","model":used_model,"duration_s":round(llm_dt,4),"num_predict":effective_num_predict,"error":str(exc)})

    if parsed is None:
        raise DetectorOutputValidationError(
            f"Detector LLM output remained invalid after {max_attempts} attempt(s): {last_error}",
            attempts=attempts, raw_outputs=raw_outputs,
        )

    timestamp=_hint_timestamp(chunk_text)
    detections=build_detection_records(parsed=parsed,meter_id=meter_id,file_name=file_name,chunk_text=chunk_text,chunk_start_row=start,chunk_end_row_excl=end_excl,timestamp_or_clock=timestamp,ctx=ctx,docs_scores=docs,evidence_pool=evidence_pool,llm_dt=llm_dt_total)
    return {
        "schema_version":"1.0","status":"success","tool":TOOL_NAME,"tool_version":TOOL_VERSION,
        "analysis_id":analysis_id,"analysis_unit_id":unit_id,"iteration":iteration,"mode":"legacy_unknown_only","source_kind":detector_input.get("source_kind"),
        "detections":detections,
        "summary":{"candidate_count":len(detections),"unknown_only":True,"knowledge_evidence_count":len(docs),"feedback_enabled":not feedback_text.startswith("(feedback disabled"),"guidance_applied":guidance is not None},
        "runtime":{"backend":backend,"model_used":used_model,"fallback_errors":switch_log,"llm_dt_s":round(llm_dt_total,4),"prompt_chars":len(final_prompt),"response_chars":len(raw_outputs[-1]) if raw_outputs else 0,"attempt_count":len(attempts),"attempts":attempts},
        "refs":{"detector_input_tool":detector_input.get("tool"),"knowledge_agent_run_id":knowledge_result.get("knowledge_agent_run_id") or knowledge_result.get("run_id")},
    }

def output_path(output_root: str|Path, analysis_id: str, unit_id: str, iteration: int) -> Path:
    return Path(output_root).expanduser().resolve()/analysis_id/"rag"/"detector"/unit_id/f"hybrid_detector_i{iteration}.json"


def _journal_artifacts(options: Mapping[str, Any], result: Any) -> list[JournalArtifact]:
    path = output_path(
        options.get("output_root", "data/processed"),
        str(options["analysis_id"]),
        str(options["analysis_unit_id"]),
        int(options.get("analysis_iteration", 1)),
    )
    return [JournalArtifact(path=path, status="failed" if result else "success")]


def _read_detector_guidance(path: str | Path | None) -> DetectorGuidance | None:
    if not path:
        return None
    source = Path(path).expanduser().resolve()
    payload = read_json(source)
    if isinstance(payload.get("phase2"), Mapping):
        phase2 = payload["phase2"]
        if phase2.get("required_action") != "guided_hybrid_detection":
            raise ValueError("Fusion output does not request guided_hybrid_detection")
        payload = phase2.get("recommendation")
    if not isinstance(payload, Mapping):
        raise ValueError("detector guidance file must contain a guidance object or Fusion output")
    return _validate_detector_guidance(payload)


@journaled_cli(
    TOOL_NAME,
    artifact_resolver=_journal_artifacts,
    unit_type="log",
    input_fields=("analysis_id", "analysis_unit_id", "analysis_iteration", "backend", "model", "detector_guidance_path"),
)
def main(argv: list[str]|None=None) -> int:
    ap=argparse.ArgumentParser(description="Historical unknown-only hybrid detector adapted to current sequence/Knowledge Agent interfaces.")
    sub=ap.add_subparsers(dest="cmd",required=True); p=sub.add_parser("run")
    p.add_argument("--analysis-id",required=True); p.add_argument("--analysis-unit-id",required=True); p.add_argument("--analysis-iteration",type=int,default=1); p.add_argument("--output-root",default="data/processed")
    p.add_argument("--detector-input",default=None); p.add_argument("--knowledge-output",default=None); p.add_argument("--detector-guidance-path",default=None)
    p.add_argument("--backend",choices=["ollama","groq"],default="ollama"); p.add_argument("--model",default="qwen3:4b-instruct"); p.add_argument("--fallback-model",action="append",default=[]); p.add_argument("--ollama-host",default="http://localhost:11434")
    p.add_argument("--timeout",type=float,default=300); p.add_argument("--num-predict",type=int,default=400); p.add_argument("--temperature",type=float,default=0.1); p.add_argument("--max-attempts",type=int,default=3)
    p.add_argument("--max-knowledge-evidence",type=int,default=5); p.add_argument("--evidence-max-chars",type=int,default=9000); p.add_argument("--evidence-doc-max-chars",type=int,default=800)
    p.add_argument("--feedback-faiss-dir",default=None); p.add_argument("--feedback-jsonl",default=None); p.add_argument("--embed-model",default="nomic-embed-text:v1.5"); p.add_argument("--feedback-top-k",type=int,default=2); p.add_argument("--overwrite",action="store_true")
    args=ap.parse_args(argv)
    adapter_path,ka_path=resolve_integrated_inputs(analysis_id=args.analysis_id,analysis_unit_id=args.analysis_unit_id,iteration=args.analysis_iteration,output_root=args.output_root,detector_input=args.detector_input,knowledge_output=args.knowledge_output)
    adapter=read_json(adapter_path); ka=read_json(ka_path); guidance=_read_detector_guidance(args.detector_guidance_path)
    for payload,name in ((adapter,"detector input"),(ka,"Knowledge Agent output")):
        aid=str(payload.get("analysis_id") or ""); uid=str(payload.get("analysis_unit_id") or "")
        if aid and aid!=args.analysis_id: raise ValueError(f"{name} analysis_id mismatch")
        if uid and uid!=args.analysis_unit_id: raise ValueError(f"{name} analysis_unit_id mismatch")
    out=output_path(args.output_root,args.analysis_id,args.analysis_unit_id,args.analysis_iteration)
    if out.exists() and not args.overwrite: raise FileExistsError(f"Output exists: {out}; pass --overwrite")
    try:
        result=run_detector(detector_input=adapter,knowledge_result=ka,backend=args.backend,model=args.model,fallback_models=args.fallback_model,ollama_host=args.ollama_host,timeout=args.timeout,num_predict=args.num_predict,temperature=args.temperature,max_attempts=args.max_attempts,max_knowledge_evidence=args.max_knowledge_evidence,evidence_max_chars=args.evidence_max_chars,evidence_doc_max_chars=args.evidence_doc_max_chars,feedback_faiss_dir=args.feedback_faiss_dir,feedback_jsonl=args.feedback_jsonl,embed_model=args.embed_model,feedback_top_k=args.feedback_top_k,detector_guidance=guidance)
        exit_code=0
    except DetectorOutputValidationError as exc:
        debug_dir=out.parent/"debug"; debug_dir.mkdir(parents=True,exist_ok=True)
        raw_paths=[]
        for idx,raw in enumerate(exc.raw_outputs,1):
            rp=debug_dir/f"hybrid_detector_i{args.analysis_iteration}_attempt{idx}_raw.txt"
            rp.write_text(raw,encoding="utf-8",errors="replace"); raw_paths.append(str(rp))
        result={
            "schema_version":"1.0","status":"failed","tool":TOOL_NAME,"tool_version":TOOL_VERSION,
            "analysis_id":args.analysis_id,"analysis_unit_id":args.analysis_unit_id,"iteration":args.analysis_iteration,
            "mode":"legacy_unknown_only","detections":[],
            "summary":{"candidate_count":0,"unknown_only":True,"failure_reason":"invalid_llm_output"},
            "runtime":{"backend":args.backend,"attempt_count":len(exc.attempts),"attempts":exc.attempts},
            "error":str(exc),
            "debug":{"raw_response_paths":raw_paths},
            "refs":{},
        }
        exit_code=2
    result.setdefault("refs",{}).update({"detector_input_path":str(adapter_path),"knowledge_output_path":str(ka_path),"detector_guidance_path":str(Path(args.detector_guidance_path).expanduser().resolve()) if args.detector_guidance_path else None})
    out.parent.mkdir(parents=True,exist_ok=True); out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(str(out)); return exit_code

if __name__=="__main__": raise SystemExit(main())
