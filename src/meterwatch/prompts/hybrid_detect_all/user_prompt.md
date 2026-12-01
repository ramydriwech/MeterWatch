METER_FILE: {meter_file}
METER_ID: {meter_id}
CHUNK_INDEX: {chunk_index}
CHUNK_ROWS: start_row={start_row}, end_row={end_row_exclusive} (exclusive)

METER_DATA_CHUNK:
{chunk_text}

CONTEXT_CHUNK (previous rows for context):
{context_chunk_json}

RETRIEVED_EVIDENCE:
{evidence_text}

FEEDBACK_EXAMPLES:
{feedback_text}

INSTRUCTIONS (READ CAREFULLY – UNKNOWN-ONLY):
- SCOPE OF THIS CALL
- Analyze ONLY the rows in METER_DATA_CHUNK, using CONTEXT_CHUNK for additional context.
- Use RETRIEVED_EVIDENCE as your ground truth for:
- client specifications and rules,
- existing Jira issues (known problems),
- event descriptions and LP status decoding.
- Use FEEDBACK_EXAMPLES as guidance on what humans previously labeled TP / FP / UNCERTAIN.

Your goal in THIS chunk:
→ Emit ONLY **unknown anomalies** that are well supported.
→ If in doubt, return no candidates: {{"candidates": []}}.

- KNOWN ISSUE SUPPRESSION (CRITICAL)
Before emitting anything, check RETRIEVED_EVIDENCE and FEEDBACK_EXAMPLES:
- If the current pattern is clearly similar to ANY Jira issue in RETRIEVED_EVIDENCE:
→ Treat it as a **known issue**.
→ DO NOT emit it.
→ Return: {{"candidates": []}}

- If the pattern is similar to any FP example in FEEDBACK_EXAMPLES:
→ DO NOT emit it.

- If similar to an UNCERTAIN example:
→ Prefer abstaining and return {{"candidates": []}} unless you have **very strong spec/rule evidence** that it is a real violation and unknown.

- WHEN YOU ARE ALLOWED TO EMIT A CANDIDATE (UNKNOWN ONLY)
You MAY emit a candidate ONLY if ALL of the following hold:
- No Jira issue in RETRIEVED_EVIDENCE matches or describes the pattern.
- The pattern is not similar to any FP example.
- The behavior is NOT permitted or is clearly suspicious based on:
- explicit client specifications / rules, and/or
- strong temporal or sequence inconsistency in the meter data.

Allowed categories (all must be UNKNOWN relative to Jira):
- Spec / rule violation (unknown):
- The meter behavior clearly contradicts a retrieved spec/rule.
- The same behavior is NOT present in Jira evidence as a known issue.
- Evidence MUST include at least one item with source="spec" or source="rule".

- Temporal anomaly (unknown):
- Observed behavior includes:
- timestamp rollback (time goes backwards),
- impossible or negative time delta,
- abnormal gaps/spikes in time compared with context,
- illegal event order over time.
- No matching Jira pattern.
- You may use evidence with source="meter" and a ref_id such as "temporal" or "heuristic".

- Structural / event-sequence anomaly (unknown):
- Impossible or inconsistent sequence of events, such as:
- duplicate events at same timestamp,
- missing or forbidden transitions,
- inconsistent state changes.
- No matching Jira pattern.
- Grounded in meter data and/or specs.

- Heuristic anomaly (unknown):
- Not directly covered by specs or Jira,
- But clearly illogical or invalid behavior based on domain knowledge,
- You are uncertain but it is still worth flagging as a **suspected unknown**.
- In this case:
- violated_rule = null
- matched_jira_keys = []
- confidence <= 0.55
- at least one evidence item:
- source="meter"
- ref_id="heuristic"

- EVENT AND LP STATUS HANDLING (IF PRESENT)
- If an Event ID appears in METER_DATA_CHUNK or CONTEXT_CHUNK:
- Set candidate.event_id to that integer.
- Mention the Event ID explicitly in the explanation.
- If EVENT_EVIDENCE is provided in RETRIEVED_EVIDENCE, use it to support your reasoning.
- Do NOT invent causes or impacts not supported by EVENT_EVIDENCE.

- If "lp_status_decode" appears in CONTEXT_CHUNK:
- Decode LP1/LP2/LP3 bits.
- Bits ERR, CIV, DNV, or Reserved bit 6 may be used as supporting evidence.
- They should NOT be the sole reason to emit an anomaly, unless explicitly backed by specs.

- REQUIRED FIELDS FOR EVERY EMITTED CANDIDATE
If you decide to report a candidate anomaly, you MUST:
- Set:
- meter_id = METER_ID
- span.start_row should be the first row in the file where the anomaly begins, if you can determine it confidently.
- span.end_row should be the last row in the file where the anomaly ends, if you can determine it confidently.
- If exact anomaly boundaries are unclear, you may use the chunk boundaries:
- span.start_row = start_row
- span.end_row = end_row_exclusive - 1
- Never invent row numbers outside the current chunk.

- Include these fields (mandatory):
- issue_type: string, snake_case (e.g., "temporal_anomaly", "spec_violation", "event_sequence")
- title: 3–12 words, short and specific
- explanation: 1–3 sentences explaining:
- why this is suspicious,
- why it appears UNKNOWN (not in Jira),
- which spec/temporal/sequence evidence supports it.
- violated_rule:
- null for purely heuristic/temporal anomalies,
- or an identifier/short name if a specific rule/spec is violated.
- matched_jira_keys:
- MUST be [] (empty list) for all emitted candidates, because you only emit unknown issues.
- severity: choose a qualitative level (e.g., "low", "medium", "high").
- confidence: numeric in [0,1]; keep <= 0.55 for heuristic/weakly supported anomalies.
- evidence: list of evidence objects with:
- source ∈ {{"spec","rule","meter","jira"}} (use "jira" only as a negative reference if needed, but still do NOT emit known issues)
- ref_id: short identifier (e.g., "spec_doc_12", "heuristic", "temporal_check")
- quote: short, ≤ 250 characters, directly supporting your reasoning.

- REQUIRED SPAN RULE
If you emit a candidate:
- span.start_row must be the first actual row in the file where the anomaly begins
- span.end_row must be the last actual row in the file where the anomaly ends
- Do NOT use the whole chunk unless the entire chunk is anomalous

- OUTPUT FORMAT (DO NOT CHANGE STRUCTURE)
Return a single JSON object with this shape:

{{
"candidates": [
{{
"meter_id": "<METER_ID>",
"span": {{"start_row": <start_row>, "end_row": <end_row>}},
"issue_type": "event_sequence",
"title": "Duplicate communication events at same timestamp",
"explanation": "Explain why this is suspicious using meter chunk, context, and why it appears UNKNOWN compared to Jira/specs.",
"violated_rule": null,
"matched_jira_keys": [],
"severity": "medium",
"confidence": 0.55,
"evidence": [{{"source":"meter","ref_id":"heuristic","quote":"..."}}]
}}
]
}}

- If there are NO valid unknown anomalies in this chunk, output:
{{"candidates": []}}