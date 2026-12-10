use crate::config::Policy;
use crate::types::{Action, InferenceMetrics, Urgency};

/// Apply policy to an action.
///
/// - If output metrics are unreliable (high entropy, parse failure): return None — drop entirely.
/// - If the action is in allowed_actions: return it unchanged.
/// - Otherwise: downgrade to an Alert describing what the model wanted to do.
///   This ensures operators always see the full intent even in restricted deployments.
pub fn apply_policy(action: &Action, metrics: &InferenceMetrics, policy: &Policy) -> Option<Action> {
    // High-entropy outputs are not trusted for action execution.
    if metrics.output_entropy > policy.max_action_entropy {
        tracing::warn!(
            entropy = metrics.output_entropy,
            threshold = policy.max_action_entropy,
            "action dropped: output entropy too high"
        );
        return None;
    }

    // Failed parses that somehow produced an action should not execute.
    if !metrics.parse_success {
        tracing::warn!("action dropped: output did not parse cleanly");
        return None;
    }

    let action_type = match action {
        Action::Kill { .. } => "kill",
        Action::FirewallBlock { .. } => "firewall_block",
        Action::Alert { .. } => "alert",
        Action::Escalate { .. } => "escalate",
        Action::Isolate { .. } => "isolate",
    };

    if policy.allowed_actions.contains(&action_type.to_string()) {
        return Some(action.clone());
    }

    // Action not permitted — downgrade to an alert so the intent is visible.
    let message = match action {
        Action::Kill { pid, reason } =>
            format!("POLICY BLOCK: would kill pid={pid} ({reason}) — not in allowed_actions"),
        Action::FirewallBlock { ip, reason } =>
            format!("POLICY BLOCK: would block ip={ip} ({reason}) — not in allowed_actions"),
        Action::Isolate { interface, reason } =>
            format!("POLICY BLOCK: would isolate interface={interface} ({reason}) — not in allowed_actions"),
        // Alert and Escalate should always be in allowed_actions; downgrade gracefully anyway.
        Action::Alert { message, .. } =>
            format!("POLICY BLOCK: alert suppressed — {message}"),
        Action::Escalate { context } =>
            format!("POLICY BLOCK: escalation suppressed — {context}"),
    };

    tracing::warn!(action = action_type, %message, "action downgraded to alert by policy");
    Some(Action::Alert { message, severity: Urgency::High })
}
