from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import httpx


def _label(meta: dict[str,Any]) -> str:
    lab=str(meta.get("label") or "").strip().upper()
    return lab if lab in {"TP","FP","UNCERTAIN"} else "UNCERTAIN"

def format_feedback_examples(docs_scores, max_chars_total: int=2500, max_chars_per_example: int=450) -> str:
    buckets={"TP":[],"FP":[],"UNCERTAIN":[]}
    for d,s in docs_scores: buckets[_label(getattr(d,"metadata",{}) or {})].append((d,s))
    parts=[]; chars=0
    def one(x): return " ".join(str(x or "").split())
    for lab in ("FP","UNCERTAIN","TP"):
        if not buckets[lab]: continue
        h=f"{lab}_EXAMPLES:\n"
        if chars+len(h)>max_chars_total: break
        parts.append(h); chars+=len(h)
        for d,s in buckets[lab]:
            meta=getattr(d,"metadata",{}) or {}; body=one(getattr(d,"page_content","") or "")
            if len(body)>max_chars_per_example: body=body[:max_chars_per_example-1]+"…"
            block=f"- [score={float(s):.4f}] issue={one(meta.get('issue_key'))[:32]} meter={one(meta.get('meter_id'))[:64]}\n  summary={one(meta.get('summary'))[:180]}\n  text={body}\n"
            if chars+len(block)>max_chars_total: break
            parts.append(block); chars+=len(block)
        parts.append("\n"); chars+=1
    return "".join(parts).strip() or "(no feedback examples retrieved)"

class HTTPEmbeddings:
    def __init__(self, host: str, model: str, timeout: float=300): self.host=host.rstrip('/'); self.model=model; self.timeout=timeout
    def embed_query(self,text: str): return self._embed(text)
    def embed_documents(self,texts): return [self._embed(x) for x in texts]
    def _embed(self,text: str):
        with httpx.Client(timeout=self.timeout) as c:
            r=c.post(self.host+"/api/embed",json={"model":self.model,"input":text})
            if r.status_code < 400:
                p=r.json(); vec=(p.get("embeddings") or [[]])[0]
                if vec: return vec
            r=c.post(self.host+"/api/embeddings",json={"model":self.model,"prompt":text}); r.raise_for_status(); p=r.json(); vec=p.get("embedding")
            if not vec: raise RuntimeError("Empty embedding")
            return vec

def retrieve_feedback(chunk_text: str, *, feedback_faiss_dir: str|None, feedback_jsonl: str|None, host: str, embed_model: str, backend: str='ollama', top_k: int=2, overfetch_factor: int=4, max_chars_total: int=2500, max_chars_per_example: int=450) -> str:
    if feedback_jsonl:
        p=Path(feedback_jsonl).expanduser().resolve(); rows=[]
        if p.is_file():
            for raw in p.read_text(encoding='utf-8-sig').splitlines():
                if not raw.strip(): continue
                item=json.loads(raw)
                if isinstance(item,dict): rows.append(item)
        # Pre-exported examples are expected already selected; preserve FP/UNCERTAIN/TP ordering.
        class D:
            def __init__(self,x): self.page_content=str(x.get('text') or x.get('page_content') or x.get('summary') or ''); self.metadata=dict(x.get('metadata') or x)
        return format_feedback_examples([(D(x),float(x.get('score',0.0))) for x in rows[:top_k]],max_chars_total,max_chars_per_example)
    if not feedback_faiss_dir or top_k<=0: return "(feedback disabled)"
    root=Path(feedback_faiss_dir).expanduser().resolve()
    if not (root/"index.faiss").exists(): return "(feedback disabled)"
    try:
        from langchain_community.vectorstores import FAISS
        if backend=='groq':
            # Groq has no embeddings API: use the in-process sentence-transformers backend.
            from meterwatch.knowledge.kb.embeddings import SentenceTransformerEmbeddings
            emb=SentenceTransformerEmbeddings()
        else:
            emb=HTTPEmbeddings(host,embed_model)
        vs=FAISS.load_local(str(root),emb,allow_dangerous_deserialization=True)
        rows=vs.similarity_search_with_score(chunk_text,k=max(top_k,1)*max(overfetch_factor,1))[:max(top_k,1)]
        return format_feedback_examples(rows,max_chars_total,max_chars_per_example)
    except Exception as exc:
        return f"(feedback retrieval failed: {type(exc).__name__})"
