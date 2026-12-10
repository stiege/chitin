use crate::types::{RoutingDecision, SpecialistFinding, SystemState};

/// Build a prompt for the monolithic single-model ablation. No routing hint,
/// no specialist identity — the model sees the full system state and produces
/// a SpecialistFinding directly. Matches the format used by
/// training/build_monolithic_dataset.py so the prompt at inference mirrors
/// training examples.
pub fn build_monolithic_prompt(state: &SystemState) -> String {
    format!(
        r#"You are a security analyst. Analyse the system state and provide your assessment.

Respond ONLY with JSON matching this schema:
{{"assessment": "<detailed analysis>", "recommended_actions": [<action objects>]}}

Action types:
- {{"type": "alert", "message": "<msg>", "severity": "low|medium|high|critical"}}
- {{"type": "escalate", "context": "<what to escalate>"}}

=== SYSTEM STATE ===
Host: {hostname}
Time: {timestamp}

--- Processes ---
{processes}

--- Network ---
{network}

--- Recent Logins ---
{logins}

--- Crontabs ---
{crontabs}

--- Local Users ---
{users}

--- Authorized SSH Keys ---
{ssh_keys}

--- Recent Shell History ---
{bash_history}

--- Recent Logs ---
{logs}
"#,
        hostname = state.hostname,
        timestamp = state.timestamp,
        processes = state.processes,
        network = state.network,
        logins = state.logins,
        crontabs = state.crontabs,
        users = state.users,
        ssh_keys = state.ssh_keys,
        bash_history = state.bash_history,
        logs = state.recent_logs,
    )
}

/// Build a prompt for a specialist model, using the orchestrator's context summary
/// and the relevant raw signals from the system state.
pub fn build_specialist_prompt(
    state: &SystemState,
    routing: &RoutingDecision,
    specialist_description: &str,
) -> String {
    let relevant_sections = routing
        .raw_signals
        .iter()
        .map(|signal| match signal.as_str() {
            "processes" => format!("--- Processes ---\n{}", state.processes),
            "network" => format!("--- Network ---\n{}", state.network),
            "logins" => format!("--- Recent Logins ---\n{}", state.logins),
            "crontabs" => format!("--- Crontabs ---\n{}", state.crontabs),
            "users" => format!("--- Local Users ---\n{}", state.users),
            "ssh_keys" => format!("--- Authorized SSH Keys ---\n{}", state.ssh_keys),
            "bash_history" => format!("--- Recent Shell History ---\n{}", state.bash_history),
            "logs" => format!("--- Recent Logs ---\n{}", state.recent_logs),
            other => format!("--- {other} ---\n(not available)"),
        })
        .collect::<Vec<_>>()
        .join("\n\n");

    format!(
        r#"You are a specialist security analyst: {specialist_description}

The triage agent flagged this with urgency "{urgency:?}":
{context}

Analyse the relevant system data and report your findings.
Respond ONLY with a complete JSON object ending with }}. Keep assessment under 200 words.
{{"assessment": "<what you found>", "recommended_actions": [<action objects>]}}

Action types (use the most appropriate — policy will downgrade if needed):
- {{"type": "alert", "message": "<msg>", "severity": "low|medium|high|critical"}}
- {{"type": "escalate", "context": "<what to escalate>"}}
- {{"type": "kill", "pid": <pid>, "reason": "<why>"}}
- {{"type": "firewall_block", "ip": "<ip>", "reason": "<why>"}}
- {{"type": "isolate", "interface": "<iface>", "reason": "<why>"}}

If you find nothing actionable: {{"assessment": "<what you checked>", "recommended_actions": []}}

=== RELEVANT DATA ===
Host: {hostname}
Time: {timestamp}

{sections}
"#,
        specialist_description = specialist_description,
        urgency = routing.urgency,
        context = routing.context_summary,
        hostname = state.hostname,
        timestamp = state.timestamp,
        sections = relevant_sections,
    )
}

/// Parse a specialist's raw output into a SpecialistFinding.
pub fn parse_specialist_finding(raw: &str) -> Option<SpecialistFinding> {
    // Strip markdown code fences if present (model sometimes wraps JSON in ```json ... ```)
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    // Find first balanced JSON object via brace matching
    let start = cleaned.find('{')?;
    let mut depth = 0i32;
    for (i, c) in cleaned[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let end = start + i + 1;
                    return serde_json::from_str(&cleaned[start..end]).ok();
                }
            }
            _ => {}
        }
    }

    // Model sometimes truncates the final closing brace — try appending one
    if depth == 1 {
        let repaired = format!("{}}}", &cleaned[start..]);
        tracing::debug!("attempting JSON repair: appending missing closing brace");
        return serde_json::from_str(&repaired).ok();
    }

    None
}
