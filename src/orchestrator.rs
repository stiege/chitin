use crate::types::{RoutingDecision, SystemState};

/// Format the system state into a prompt for the orchestrator model.
pub fn build_routing_prompt(state: &SystemState, specialists: &[(&str, &str)]) -> String {
    let specialist_list: String = specialists
        .iter()
        .map(|(name, desc)| format!("- {name}: {desc}"))
        .collect::<Vec<_>>()
        .join("\n");

    format!(
        r#"You are a security triage agent. Analyse the system state and decide which specialist to invoke.

Available specialists:
{specialist_list}

Respond ONLY with JSON matching this schema:
{{"specialist": "<name>", "context_summary": "<brief description for the specialist>", "urgency": "low|medium|high|critical", "raw_signals": ["<which sections are relevant>"]}}

If nothing is suspicious, respond: {{"specialist": "none", "context_summary": "no anomalies detected", "urgency": "low", "raw_signals": []}}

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

/// Parse the orchestrator's raw output into a RoutingDecision.
pub fn parse_routing_decision(raw: &str) -> Option<RoutingDecision> {
    // Try to find the first complete JSON object using brace matching.
    // The model may emit repetitive arrays that never close, so rfind('}')
    // doesn't work — we need to find the first balanced { ... }.
    let start = raw.find('{')?;
    let mut depth = 0i32;
    for (i, c) in raw[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    let end = start + i + 1;
                    return serde_json::from_str(&raw[start..end]).ok();
                }
            }
            _ => {}
        }
    }
    // No balanced JSON found — try to salvage by truncating the raw_signals array.
    // Find the last complete string in the array and close it.
    if let Some(signals_start) = raw.find("\"raw_signals\"") {
        if let Some(bracket) = raw[signals_start..].find('[') {
            let arr_start = signals_start + bracket;
            // Find the last complete quoted string before we run out
            let mut last_good = arr_start;
            let mut in_string = false;
            for (i, c) in raw[arr_start..].char_indices() {
                match c {
                    '"' => in_string = !in_string,
                    ',' if !in_string => last_good = arr_start + i,
                    ']' if !in_string => {
                        last_good = arr_start + i;
                        break;
                    }
                    _ => {}
                }
            }
            // Truncate at last comma, close the array and object
            let truncated = format!("{}]}}",  &raw[start..last_good]);
            return serde_json::from_str(&truncated).ok();
        }
    }
    None
}

