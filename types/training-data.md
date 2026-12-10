# TrainingData

A JSONL file containing QLoRA training examples for Chitin specialist models.

## Format

One JSON object per line. Each object has a `messages` array in Qwen2.5 chat format:

```json
{"messages": [
  {"role": "system", "content": "<role instruction>"},
  {"role": "user", "content": "<formatted system state>"},
  {"role": "assistant", "content": "<compact JSON output>"}
]}
```

## Validity criteria

- Each line is valid JSON
- Each object has exactly one `messages` key containing an array of 3 message objects
- System message specifies either orchestrator-routing or specialist role
- User message contains a formatted system state with sections (HOSTNAME, PROCESSES, NETWORK, etc.)
- Assistant message is compact valid JSON (no whitespace, no markdown) that conforms to either [routing-decision] or [specialist-finding]
- File contains at least 10 examples
- Examples cover multiple ATT&CK techniques (at least 5 distinct technique_ids)
- Both orchestrator and specialist roles are represented
- No duplicate examples (same system state + same expected output)

## Quality criteria

- Injected attack indicators are realistic (plausible process names, PIDs, commands)
- Specialist routing is correct for each technique's tactic
- Urgency levels match threat severity
- Action types respect the dev policy (alert + escalate only)
