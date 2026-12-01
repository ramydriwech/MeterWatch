from __future__ import annotations
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping
from .models import EvidenceRef

@dataclass
class EvidenceDoc:
    page_content: str
    metadata: dict[str, Any]


def source_of(meta: Mapping[str, Any]) -> str:
    src = str(meta.get("source") or meta.get("source_type") or "spec").strip().lower()
    return src if src in {"spec","jira","rule","event"} else "spec"


def ref_id(src: str, meta: Mapping[str, Any]) -> str:
    if src == "jira": return str(meta.get("issue_key") or meta.get("key") or meta.get("ref_id") or "jira")
    if src == "rule": return str(meta.get("rule_id") or meta.get("ref_id") or "rule")
    if src == "event": return str(meta.get("event_id") or meta.get("event_ref") or meta.get("ref_id") or "event")
    return str(meta.get("chunk_id") or meta.get("spec_file") or meta.get("file") or meta.get("ref_id") or "spec")


def knowledge_to_docs(knowledge: Mapping[str, Any], max_evidence: int = 5) -> list[tuple[EvidenceDoc, float]]:
    rows = knowledge.get("selected_evidence") if isinstance(knowledge.get("selected_evidence"), list) else []
    out: list[tuple[EvidenceDoc,float]] = []
    for row in rows[:max(0, int(max_evidence))]:
        if not isinstance(row, Mapping): continue
        meta = dict(row.get("metadata") or {}) if isinstance(row.get("metadata"), Mapping) else {}
        src = str(row.get("source_type") or meta.get("source") or "spec").lower()
        meta.setdefault("source", src)
        meta.setdefault("ref_id", row.get("ref_id"))
        if src == "jira": meta.setdefault("issue_key", row.get("ref_id"))
        if src == "rule": meta.setdefault("rule_id", row.get("ref_id"))
        if src == "event":
            meta.setdefault("event_id", row.get("ref_id"))
            if isinstance(meta.get("event_id"), str) and str(meta["event_id"]).isdigit(): meta["event_id"] = int(meta["event_id"])
        content = str(row.get("content") or row.get("text") or "")
        score = row.get("rerank_score", row.get("score", 0.0))
        try: score_f = float(score)
        except Exception: score_f = 0.0
        out.append((EvidenceDoc(content, meta), score_f))
    return out


def format_evidence_bucketed(docs_scores: list[tuple[EvidenceDoc,float]], max_chars_total: int = 9000, max_chars_per_doc: int = 800) -> tuple[str,list[EvidenceRef]]:
    buckets = {"spec":[],"rule":[],"jira":[],"event":[]}
    for d,s in docs_scores: buckets[source_of(d.metadata)].append((d,s))
    parts: list[str] = []; pool: list[EvidenceRef] = []; chars=0
    for section,title in (("spec","SPEC_EVIDENCE"),("rule","RULE_EVIDENCE"),("jira","JIRA_EVIDENCE"),("event","EVENT_EVIDENCE")):
        if not buckets[section]: continue
        h=f"{title}:\n"
        if chars+len(h)>max_chars_total: break
        parts.append(h); chars+=len(h)
        for d,s in buckets[section]:
            meta=d.metadata; rid=ref_id(section,meta)
            if section=="jira": header=f"- [JIRA {rid} | score={s:.4f}]"
            elif section=="rule": header=f"- [RULE {rid}{(' '+str(meta.get('document_name'))) if meta.get('document_name') else ''} | score={s:.4f}]"
            elif section=="event": header=f"- [EVENT {meta.get('event_id')} {str(meta.get('event_name') or '').strip()} | score={s:.4f}]"
            else: header=f"- [SPEC {Path(str(meta.get('spec_file') or meta.get('file') or 'spec')).name} | ref={rid} | score={s:.4f}]"
            c=d.page_content.strip()
            if len(c)>max_chars_per_doc: c=c[:max_chars_per_doc]+"\n…"
            block=f"{header}\n  {c.replace(chr(10), chr(10)+'  ')}\n"
            if chars+len(block)>max_chars_total: break
            parts.append(block); chars+=len(block)
            q=c.replace("\n"," ")
            if len(q)>250: q=q[:249]+"…"
            pool.append(EvidenceRef(source=section, ref_id=rid, quote=q))
        parts.append("\n"); chars+=1
    return ("".join(parts).strip() or "(no retrieved evidence)"), pool


def extract_event_id(text: str) -> int | None:
    if not text: return None
    m=re.search(r"event[_\s-]?id\D{0,10}(\d{1,4})",text.lower())
    if m: return int(m.group(1))
    m=re.search(r"(?<!\d)(\d{1,4})\s*:\s*[a-z]",text.lower())
    return int(m.group(1)) if m else None


def event_fields(text: str) -> dict[str,str|None]:
    def grab(label: str):
        m=re.search(rf"{label}:\s*\n(.*?)(\n[A-Z_]+:\s*\n|\Z)",text,flags=re.S)
        return m.group(1).strip() if m else None
    return {"event_description":grab("DESCRIPTION"),"trigger_possible_causes":grab("TRIGGER_POSSIBLE_CAUSES"),"impact_required_actions":grab("IMPACT_REQUIRED_ACTIONS")}
