# IterationFeedback

A JSON object written by the diagnose step to guide the next training iteration.

## Required fields

- `verdict` (string): VALID, PARTIAL, or INVALID from the validation step
- `orchestrator_status` (string): VALID/PARTIAL/INVALID — how the orchestrator performed
- `specialist_status` (string): VALID/PARTIAL/INVALID — how the specialists performed
- `issues` (array of objects): Each issue has:
  - `category` (string): one of CODE_FIX, TRAINING_DATA, HYPERPARAMETER
  - `description` (string): what's wrong
  - `fix` (string): what to do about it
- `training_guidance` (object): Instructions for the next training data generation:
  - `needs_more_orchestrator` (bool): whether to generate more orchestrator examples
  - `needs_more_specialist` (bool): whether to generate more specialist examples
  - `urgency_corrections` (array of strings): which urgency mappings to fix
  - `additional_techniques` (array of strings): ATT&CK technique IDs to add scenarios for
  - `specialist_focus` (array of strings): which specialists need the most improvement
- `stop` (bool): true if verdict is VALID and no iteration is needed
