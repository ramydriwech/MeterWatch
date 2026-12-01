from __future__ import annotations
import json, re
from typing import Any, Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", re.DOTALL)

def extract_json_candidate(text: str) -> str | None:
    if not text: return None
    s = text.lstrip("\ufeff").strip()
    m = _JSON_FENCE_RE.search(s)
    if m: return m.group(1).strip()
    if (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]")): return s
    return None

def parse_llm_json(text: str) -> Any:
    js = extract_json_candidate(text)
    if js is None: raise ValueError("No JSON found in LLM output")
    try: return json.loads(js)
    except json.JSONDecodeError as e: raise ValueError(f"Invalid JSON from LLM output: {e}") from e

def coerce_candidate_list_payload(payload: Any) -> Any:
    if not isinstance(payload, dict): return payload
    cands = payload.get("candidates")
    if not isinstance(cands, list): return payload
    for c in cands:
        if not isinstance(c, dict): continue
        c.setdefault("issue_type", "heuristic_anomaly")
        if not str(c.get("title") or "").strip():
            ev = c.get("evidence") or []
            quote = str(ev[0].get("quote") or "") if isinstance(ev, list) and ev and isinstance(ev[0], dict) else ""
            c["title"] = (quote.strip()[:80] + "…") if quote.strip() else "Suspicious meter pattern"
        if not str(c.get("explanation") or "").strip():
            c["explanation"] = "Suspicious pattern detected in meter data; review evidence and context."
    return payload

def validate_llm_output(model: Type[T], llm_text: str) -> T:
    payload = coerce_candidate_list_payload(parse_llm_json(llm_text))
    try: return model.model_validate(payload)
    except ValidationError as e: raise ValueError(f"LLM output failed schema validation: {e}") from e
