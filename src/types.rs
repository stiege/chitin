use serde::{Deserialize, Serialize};

/// Raw system state gathered by the monitor.
///
/// The `users`, `ssh_keys`, and `bash_history` fields were added later; older
/// telemetry/eval JSON files predate them, so they default to empty strings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemState {
    pub timestamp: String,
    pub hostname: String,
    pub processes: String,
    pub network: String,
    pub logins: String,
    pub crontabs: String,
    pub recent_logs: String,
    #[serde(default)]
    pub users: String,
    #[serde(default)]
    pub ssh_keys: String,
    #[serde(default)]
    pub bash_history: String,
    /// Persistence and privilege surfaces: systemd units, init scripts,
    /// rc.local, shell profiles, PAM, ld.so.preload, sudoers, and
    /// setuid/setgid or executable files in temp dirs. Added Dec 2026 for
    /// AUGENBLICK training data; not yet rendered into runtime prompts.
    #[serde(default)]
    pub persistence: String,
    /// Recent process executions (last 60 s) from the exec tracer log at
    /// $CHITIN_EXEC_LOG, filtered to this pid namespace. Catches short-lived
    /// commands (whoami, id, cat /etc/shadow) that never appear in a ps
    /// snapshot. Added Dec 2026; not yet rendered into runtime prompts.
    #[serde(default)]
    pub execs: String,
    /// Package-manager transactions in the last 24 h and the packages among
    /// them that ship files on persistence surfaces (src/packages.rs). Lets
    /// the model see an upgrade alongside the PAM/systemd files it rewrote.
    /// Added Dec 2026; older captures are backfilled with
    /// `chitin backfill-packages`.
    #[serde(default)]
    pub packages: String,
}

/// Urgency level for routing decisions.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Urgency {
    Low,
    Medium,
    High,
    Critical,
}

/// Orchestrator output: which specialist to invoke.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub specialist: String,
    pub context_summary: String,
    pub urgency: Urgency,
    pub raw_signals: Vec<String>,
}

/// Specialist output: what it found and what to do.
/// Note: no self-reported confidence — LLMs can't calibrate their own certainty.
/// Confidence is measured externally by the Rust runtime (see InferenceMetrics).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpecialistFinding {
    pub assessment: String,
    pub recommended_actions: Vec<Action>,
}

/// An action the agent can propose.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Action {
    Kill { pid: u32, reason: String },
    FirewallBlock { ip: String, reason: String },
    Alert { message: String, severity: Urgency },
    Escalate { context: String },
    Isolate { interface: String, reason: String },
}

/// Externally measured confidence signals — computed by the Rust runtime, not self-reported by the model.
#[derive(Debug, Clone, Serialize)]
pub struct InferenceMetrics {
    /// Mean token logprob — lower (more negative) = less certain.
    pub mean_logprob: f32,
    /// Output entropy — high entropy = model was unsure which tokens to pick.
    pub output_entropy: f32,
    /// Did the raw output parse as valid JSON on the first attempt?
    pub parse_success: bool,
    /// Inference wall time in milliseconds.
    pub inference_ms: u64,
    /// Number of tokens generated.
    pub tokens_generated: u32,
}

/// A single telemetry record for one model invocation.
#[derive(Debug, Serialize)]
pub struct TelemetryRecord {
    pub timestamp: String,
    pub model: String,
    pub role: String,
    pub input_context: String,
    pub raw_output: String,
    pub parsed_output: Option<serde_json::Value>,
    pub metrics: InferenceMetrics,
}
