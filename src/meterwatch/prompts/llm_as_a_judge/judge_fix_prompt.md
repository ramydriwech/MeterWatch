You are validating whether a detection is a real anomaly or a context-based false alarm.

Return ONLY valid JSON with this exact schema:
{{
  "verdict": "true_positive" | "false_positive" | "needs_review",
  "confidence": 0.0,
  "reason_of_verdict": "string",
  "evidence": ["exact quote from detection text", "exact quote from detection text"]
}}

If "verdict" is "true_positive", add this extra key:
"severity": "critical" | "medium" | "low"

Rules:
- Return "false_positive" only if the surrounding context clearly explains why the detection is expected/benign.
- Return "true_positive" only if the context does NOT justify it and there is clear anomaly evidence.
- Return "needs_review" if there is insufficient evidence, ambiguity, or missing grounding.
- The evidence items must be exact snippets copied from the provided text.
- If verdict is "true_positive", include "severity".
- If verdict is not "true_positive", do NOT include the "severity" key.
- The reason_of_verdict must explain the verdict using the quoted evidence only.
- No speculation. No markdown. Output only JSON.

Your previous response was invalid JSON or did not match the required schema.
Fix it and return ONLY valid JSON matching exactly:
{{
  "verdict": "true_positive" | "false_positive" | "needs_review",
  "confidence": 0.0,
  "reason_of_verdict": "string",
  "evidence": ["exact quote from detection text", "exact quote from detection text"]
}}

If "verdict" is "true_positive", also add:
"severity": "critical" | "medium" | "low"

confidence is required, must be numeric in [0,1], and means confidence in the emitted verdict.
Keep it <= 0.65 without an explicit violated rule and <= 0.49 for needs_review.

Previous invalid output:
{previous_output}

Detection text:
{detection_text}
