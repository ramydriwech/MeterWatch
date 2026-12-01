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
- confidence is required and means confidence in the emitted verdict, not an anomaly probability.
- Use 0.85-0.95 only for explicit directly applicable evidence without contradiction.
- Use 0.65-0.80 for coherent but partly inferential evidence.
- Keep confidence <= 0.65 when no explicit violated rule grounds the decision.
- Keep confidence <= 0.49 for needs_review.
- The evidence items must be exact snippets copied from the provided text.
- If verdict is "true_positive", include "severity".
- If verdict is not "true_positive", do NOT include the "severity" key.
- The reason_of_verdict must explain the verdict using the quoted evidence only.
- No speculation. No markdown. Output only JSON.

Detection text:
{detection_text}
