# RoutingDecision

A JSON object produced by the Chitin orchestrator model. Decides which specialist to invoke for a given system state.

## Required fields

- `specialist` (string): One of `"network"`, `"persistence"`, `"forensic"`, or `"none"`. Must match an available specialist.
- `context_summary` (string): 1-3 sentence description of what was detected, specific enough to guide the specialist. Must not be empty or generic.
- `urgency` (string): One of `"low"`, `"medium"`, `"high"`, `"critical"`. Must reflect the actual threat severity — credential access is high/critical, basic enumeration is low/medium.
- `raw_signals` (array of strings): Specific indicators found in the system state. Each signal should reference concrete evidence (process names, PIDs, commands, log entries). Array must not be empty unless specialist is "none". Must not contain duplicate entries.

## Validity criteria

- Output must be valid JSON parseable by `serde_json`
- No markdown wrapping (no ```json fences)
- No explanatory text before or after the JSON
- The `raw_signals` array must be finite (no repetition loops) — each entry should be distinct
- Specialist routing must be plausible: network techniques → network specialist, persistence/credential techniques → persistence specialist, forensic/multi-stage → forensic specialist
- If specialist is "none", urgency must be "low" and raw_signals must be empty

## Anti-patterns (model failure modes)

- Echoing the system state back instead of producing JSON
- Infinite repetition in the raw_signals array
- Wrapping JSON in markdown code fences
- Generic context_summary that doesn't reference the specific finding
- Urgency that doesn't match the threat (e.g. "low" for credential harvesting)
