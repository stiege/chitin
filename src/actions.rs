use crate::types::Action;

/// Execute a permitted action on the system.
pub fn execute(action: &Action) -> anyhow::Result<()> {
    match action {
        Action::Kill { pid, reason } => {
            tracing::info!(pid, reason = reason.as_str(), "killing process");
            // TODO: nix::sys::signal::kill(Pid::from_raw(*pid as i32), Signal::SIGTERM)
        }
        Action::FirewallBlock { ip, reason } => {
            tracing::info!(ip = ip.as_str(), reason = reason.as_str(), "blocking IP");
            // TODO: iptables -A INPUT -s {ip} -j DROP (or nftables equivalent)
        }
        Action::Alert { message, severity } => {
            tracing::warn!(severity = ?severity, "ALERT: {message}");
            // TODO: notify-send, write to alert log, or send to external system
        }
        Action::Escalate { context } => {
            tracing::warn!("ESCALATE: {context}");
            // TODO: signal the tactical tier (14B model) or strategic tier (Claude)
        }
        Action::Isolate { interface, reason } => {
            tracing::info!(
                interface = interface.as_str(),
                reason = reason.as_str(),
                "isolating network interface"
            );
            // TODO: ip link set {interface} down
        }
    }
    Ok(())
}
