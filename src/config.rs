use serde::Deserialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Deserialize)]
pub struct Config {
    pub general: General,
    pub models: Models,
    pub policy: Policy,
    pub telemetry: Telemetry,
    #[serde(default)]
    pub specialists: HashMap<String, Specialist>,
}

#[derive(Debug, Deserialize)]
pub struct General {
    /// How often to gather system state and run inference (seconds).
    pub poll_interval_secs: u64,
    /// Hostname override (defaults to system hostname).
    pub hostname: Option<String>,
}

#[derive(Debug, Deserialize)]
pub struct Models {
    /// Directory containing .gguf model files.
    pub model_dir: PathBuf,
    /// Filename of the orchestrator model.
    pub orchestrator: String,
    /// Optional single-model ablation: if set, chitin skips the orchestrator
    /// and specialist split and runs one inference per cycle against this
    /// model, treating its output as a SpecialistFinding.
    #[serde(default)]
    pub monolithic: Option<String>,
    /// Number of context tokens to allocate.
    #[serde(default = "default_context_size")]
    pub context_size: u32,
    /// Number of threads for inference.
    #[serde(default = "default_threads")]
    pub threads: u32,
}

#[derive(Debug, Deserialize)]
pub struct Specialist {
    /// Model filename within model_dir.
    pub model: String,
    /// Human-readable description of this specialist's domain.
    pub description: String,
}

#[derive(Debug, Deserialize)]
pub struct Policy {
    /// Actions that are allowed. Others are logged but not executed.
    #[serde(default = "default_allowed_actions")]
    pub allowed_actions: Vec<String>,
    /// Maximum output entropy to execute an action (lower = more certain).
    /// Actions from high-entropy outputs are logged but not executed.
    #[serde(default = "default_max_entropy")]
    pub max_action_entropy: f32,
    /// Maximum actions per poll cycle.
    #[serde(default = "default_max_actions_per_cycle")]
    pub max_actions_per_cycle: u32,
}

#[derive(Debug, Deserialize)]
pub struct Telemetry {
    /// Log full model context in/out (training mode).
    #[serde(default)]
    pub debug_mode: bool,
    /// Path to write JSON Lines telemetry log.
    pub log_path: Option<PathBuf>,
}

fn default_context_size() -> u32 {
    4096
}

fn default_threads() -> u32 {
    4
}

fn default_allowed_actions() -> Vec<String> {
    vec!["alert".into(), "escalate".into()]
}

fn default_max_entropy() -> f32 {
    2.0
}

fn default_max_actions_per_cycle() -> u32 {
    3
}

impl Config {
    pub fn load(path: &Path) -> anyhow::Result<Self> {
        let content = std::fs::read_to_string(path)?;
        let config: Config = toml::from_str(&content)?;
        Ok(config)
    }
}
