from __future__ import annotations

import json
import re
from .models import GeneratedQuestionGoal


def _strip_code_fence(text: str) -> str:
    value = text.strip()
    if value.startswith("```"):
        value = re.sub(r"^```(?:json)?\s*", "", value, flags=re.IGNORECASE)
        value = re.sub(r"\s*```$", "", value)
    return value.strip()


def _extract_json_object(text: str) -> str:
    value = _strip_code_fence(text)
    try:
        json.loads(value)
        return value
    except Exception:
        pass
    start = value.find("{")
    if start < 0:
        raise ValueError("LLM output contains no JSON object.")
    depth, in_string, escaped = 0, False, False
    for i in range(start, len(value)):
        ch = value[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return value[start:i + 1]
    raise ValueError("LLM output contains an incomplete JSON object.")


def parse_generated_question_goal(text: str) -> GeneratedQuestionGoal:
    obj_text = _extract_json_object(text)
    try:
        payload = json.loads(obj_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON from LLM: {exc}") from exc
    return GeneratedQuestionGoal.model_validate(payload)
