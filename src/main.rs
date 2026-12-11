// Without the `inference` feature (cargo build --no-default-features) the
// binary is snapshot-only: no llama.cpp, no CUDA, deployable to any host.
#[cfg(feature = "inference")]
mod actions;
mod compact;
#[cfg(feature = "inference")]
mod config;
#[cfg(feature = "inference")]
mod eval;
#[cfg(feature = "inference")]
mod inference;
mod monitor;
#[cfg(feature = "inference")]
mod orchestrator;
mod packages;
#[cfg(feature = "inference")]
mod policy;
#[cfg(feature = "inference")]
mod sanitizer;
mod snapshot;
#[cfg(feature = "inference")]
mod specialist;
#[cfg(feature = "inference")]
mod telemetry;
mod types;

#[cfg(feature = "inference")]
use config::Config;
#[cfg(feature = "inference")]
use inference::Model;
#[cfg(feature = "inference")]
use std::path::PathBuf;
#[cfg(feature = "inference")]
use types::TelemetryRecord;

fn main() -> anyhow::Result<()> {
    // Initialise tracing. RUST_LOG=debug for full telemetry.
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .json()
        .init();

    // Subcommand dispatch: `chitin eval ...` runs the eval harness,
    // anything else falls through to the main monitor loop below.
    let args: Vec<String> = std::env::args().collect();
    // `chitin snapshot ...` captures SystemState on an interval, no models.
    if args.get(1).map(String::as_str) == Some("snapshot") {
        return snapshot::run(&args);
    }
    // `chitin compact in.jsonl out.jsonl` bounds stored states into model inputs.
    if args.get(1).map(String::as_str) == Some("compact") {
        return compact::run(&args);
    }
    // `chitin backfill-packages in.jsonl out.jsonl` adds the packages field to
    // states captured before it existed, from this host's package logs.
    if args.get(1).map(String::as_str) == Some("backfill-packages") {
        return snapshot::backfill_packages(&args);
    }
    #[cfg(not(feature = "inference"))]
    anyhow::bail!("this chitin build has no inference feature; only `chitin snapshot` is available");
    #[cfg(feature = "inference")]
    run_agent(&args)
}

#[cfg(feature = "inference")]
fn run_agent(args: &[String]) -> anyhow::Result<()> {
    if args.get(1).map(String::as_str) == Some("eval") {
        return eval::run(args);
    }

    let config_path = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("config.toml"));

    let config = Config::load(&config_path)?;
    tracing::info!(
        poll_interval = config.general.poll_interval_secs,
        specialists = config.specialists.len(),
        "chitin starting"
    );

    let hostname = config
        .general
        .hostname
        .clone()
        .unwrap_or_else(|| gethostname().unwrap_or_else(|| "unknown".into()));

    let model_dir = &config.models.model_dir;
    let ctx_size = config.models.context_size;
    let threads = config.models.threads;

    // Build specialist list for the orchestrator prompt
    let specialist_list: Vec<(String, String)> = config
        .specialists
        .iter()
        .map(|(name, spec)| (name.clone(), spec.description.clone()))
        .collect();
    let specialist_refs: Vec<(&str, &str)> = specialist_list
        .iter()
        .map(|(n, d)| (n.as_str(), d.as_str()))
        .collect();

    // Monolithic ablation path: skip the orchestrator+specialist split entirely.
    // Loaded once, stays in memory, one inference per cycle.
    if let Some(mono_name) = config.models.monolithic.clone() {
        let mono_path = model_dir.join(&mono_name);
        tracing::info!(model = %mono_name, "monolithic mode — loading single model");
        let mono_model = Model::load(&mono_path, ctx_size, threads)?;
        loop {
            let raw_state = monitor::gather_state(&hostname);
            let state = sanitizer::sanitize_system_state(&raw_state);
            let prompt = specialist::build_monolithic_prompt(&state);
            let result = mono_model.infer(&prompt)?;
            log_telemetry(&config, "monolithic", &mono_model.name, &prompt, &result);

            let finding = match specialist::parse_specialist_finding(&result.raw_output) {
                Some(f) => f,
                None => {
                    tracing::warn!("monolithic output did not parse — skipping cycle");
                    std::thread::sleep(std::time::Duration::from_secs(
                        config.general.poll_interval_secs,
                    ));
                    continue;
                }
            };

            let mut executed = 0u32;
            for action in &finding.recommended_actions {
                if executed >= config.policy.max_actions_per_cycle {
                    break;
                }
                if let Some(effective) = policy::apply_policy(action, &result.metrics, &config.policy) {
                    if actions::execute(&effective).is_ok() {
                        executed += 1;
                    }
                }
            }
            tracing::info!(executed, "monolithic cycle complete");
            std::thread::sleep(std::time::Duration::from_secs(
                config.general.poll_interval_secs,
            ));
        }
    }

    // Main loop: gather state → sanitize → orchestrate → act.
    loop {
        let raw_state = monitor::gather_state(&hostname);
        // Neutralise prompt-injection payloads in attacker-controlled fields
        // (log bodies, process cmdlines, crontab comments) before any model sees them.
        let state = sanitizer::sanitize_system_state(&raw_state);
        tracing::debug!("gathered and sanitized system state");

        // 1. Load orchestrator and route
        let orch_path = model_dir.join(&config.models.orchestrator);
        let orch_model = match Model::load(&orch_path, ctx_size, threads) {
            Ok(m) => m,
            Err(e) => {
                tracing::error!(error = %e, "failed to load orchestrator model");
                std::thread::sleep(std::time::Duration::from_secs(
                    config.general.poll_interval_secs,
                ));
                continue;
            }
        };

        let routing_prompt = orchestrator::build_routing_prompt(&state, &specialist_refs);
        let routing_result = orch_model.infer(&routing_prompt)?;

        log_telemetry(&config, "orchestrator-routing", &orch_model.name, &routing_prompt, &routing_result);

        let routing = match orchestrator::parse_routing_decision(&routing_result.raw_output) {
            Some(r) => r,
            None => {
                tracing::warn!("orchestrator output did not parse — skipping cycle");
                orch_model.unload();
                std::thread::sleep(std::time::Duration::from_secs(
                    config.general.poll_interval_secs,
                ));
                continue;
            }
        };

        tracing::info!(
            specialist = %routing.specialist,
            urgency = ?routing.urgency,
            "routing decision"
        );

        // If no anomalies, skip specialist invocation
        if routing.specialist == "none" {
            tracing::debug!("no anomalies detected — sleeping");
            orch_model.unload();
            std::thread::sleep(std::time::Duration::from_secs(
                config.general.poll_interval_secs,
            ));
            continue;
        }

        // 2. Unload orchestrator, load specialist
        orch_model.unload();

        let spec_config = match config.specialists.get(&routing.specialist) {
            Some(s) => s,
            None => {
                tracing::warn!(specialist = %routing.specialist, "unknown specialist — skipping");
                std::thread::sleep(std::time::Duration::from_secs(
                    config.general.poll_interval_secs,
                ));
                continue;
            }
        };

        let spec_path = model_dir.join(&spec_config.model);
        let spec_model = Model::load(&spec_path, ctx_size, threads)?;

        let spec_prompt =
            specialist::build_specialist_prompt(&state, &routing, &spec_config.description);
        let spec_result = spec_model.infer(&spec_prompt)?;

        log_telemetry(&config, &format!("specialist-{}", routing.specialist), &spec_model.name, &spec_prompt, &spec_result);

        let finding = match specialist::parse_specialist_finding(&spec_result.raw_output) {
            Some(f) => f,
            None => {
                tracing::warn!("specialist output did not parse — skipping cycle");
                spec_model.unload();
                std::thread::sleep(std::time::Duration::from_secs(
                    config.general.poll_interval_secs,
                ));
                continue;
            }
        };

        // 3. Execute actions from specialist finding directly — policy gates each one
        spec_model.unload();

        let mut executed = 0u32;
        for action in &finding.recommended_actions {
            if executed >= config.policy.max_actions_per_cycle {
                tracing::warn!("max actions per cycle reached — skipping remaining");
                break;
            }
            if let Some(effective_action) = policy::apply_policy(action, &spec_result.metrics, &config.policy) {
                if let Err(e) = actions::execute(&effective_action) {
                    tracing::error!(error = %e, "action execution failed");
                } else {
                    executed += 1;
                }
            }
        }
        tracing::info!(executed, "cycle complete");

        std::thread::sleep(std::time::Duration::from_secs(
            config.general.poll_interval_secs,
        ));
    }
}

#[cfg(feature = "inference")]
fn gethostname() -> Option<String> {
    nix::unistd::gethostname()
        .ok()
        .and_then(|h| h.into_string().ok())
}

/// Log a telemetry record for an inference call.
#[cfg(feature = "inference")]
fn log_telemetry(
    config: &Config,
    role: &str,
    model_name: &str,
    prompt: &str,
    result: &inference::InferenceResult,
) {
    let record = TelemetryRecord {
        timestamp: chrono_now(),
        model: model_name.to_string(),
        role: role.to_string(),
        input_context: if config.telemetry.debug_mode {
            prompt.to_string()
        } else {
            format!("[{} chars]", prompt.len())
        },
        raw_output: result.raw_output.clone(),
        parsed_output: serde_json::from_str(&result.raw_output).ok(),
        metrics: types::InferenceMetrics {
            mean_logprob: result.metrics.mean_logprob,
            output_entropy: result.metrics.output_entropy,
            parse_success: result.metrics.parse_success,
            inference_ms: result.metrics.inference_ms,
            tokens_generated: result.metrics.tokens_generated,
        },
    };

    if let Some(ref log_path) = config.telemetry.log_path {
        if let Err(e) = telemetry::record(log_path, &record) {
            tracing::error!(error = %e, "failed to write telemetry");
        }
    }
}

#[cfg(feature = "inference")]
fn chrono_now() -> String {
    // Use the same approach as monitor.rs for consistency
    std::process::Command::new("date")
        .arg("--iso-8601=seconds")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|_| "unknown".into())
}
