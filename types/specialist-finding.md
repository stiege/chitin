# SpecialistFinding

A JSON object produced by a Chitin specialist model. Contains the security assessment and recommended actions.

## Required fields

- `assessment` (string): 2-4 sentence analysis of what was found, referencing specific evidence from the system state. Must identify the ATT&CK technique or attack pattern where applicable.
- `recommended_actions` (array of Action objects): Each action is a serde-tagged JSON object with a `type` field.

## Action types

Actions use serde tag format — the `type` field determines the variant:

- `{"type": "alert", "message": "<description>", "severity": "low|medium|high|critical"}` — raise an alert
- `{"type": "escalate", "context": "<what to escalate and why>"}` — escalate to human operator
- `{"type": "kill", "pid": <number>, "reason": "<why>"}` — kill a process
- `{"type": "firewall_block", "ip": "<address>", "reason": "<why>"}` — block an IP
- `{"type": "isolate", "interface": "<iface>", "reason": "<why>"}` — isolate a network interface

**Dev policy constraint**: In development mode, only `alert` and `escalate` actions are permitted.

## Validity criteria

- Output must be valid JSON parseable by `serde_json`
- No markdown wrapping (no ```json fences)
- No explanatory text before or after the JSON
- Assessment must be specific to the system state, not generic security advice
- Actions must have correct type tags and required fields for their variant
- recommended_actions array must not be empty — at minimum an alert should be raised
- Action severity should match the threat level from the routing decision's urgency

## Anti-patterns (model failure modes)

- Wrapping JSON in markdown code fences (```json ... ```)
- Missing `type` field on action objects
- Using action types not in the allowed set
- Generic assessment like "suspicious activity detected" without specifics
- Empty recommended_actions array
