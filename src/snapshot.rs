//! `chitin snapshot` — monitor-only capture for training data generation.
//!
//! Runs `monitor::gather_state` on a fixed interval and appends each
//! `SystemState` as one JSON line. No models are loaded, so snapshots come
//! every `interval_ms` instead of once per inference cycle. The records are
//! exactly the state Chitin sees in deployment, which keeps training inputs
//! in-distribution.
//!
//! Usage: chitin snapshot <out.jsonl> <interval_ms> [hostname]
//!
//! Runs until killed. Each line is flushed as it is written, so a SIGTERM
//! loses at most the snapshot in progress.

use crate::monitor;
use anyhow::{bail, Context, Result};
use std::fs::OpenOptions;
use std::io::Write;
use std::time::{Duration, Instant};

pub fn run(args: &[String]) -> Result<()> {
    if args.len() < 4 {
        bail!("usage: chitin snapshot <out.jsonl> <interval_ms> [hostname]");
    }
    let out_path = &args[2];
    let interval_ms: u64 = args[3]
        .parse()
        .with_context(|| format!("interval_ms must be an integer, got {:?}", args[3]))?;
    let hostname = match args.get(4) {
        Some(h) => h.clone(),
        None => nix::unistd::gethostname()
            .context("gethostname failed; pass hostname explicitly")?
            .to_string_lossy()
            .into_owned(),
    };

    let mut out = OpenOptions::new()
        .create(true)
        .append(true)
        .open(out_path)
        .with_context(|| format!("cannot open {out_path}"))?;

    tracing::info!(out_path, interval_ms, hostname, "snapshot capture starting");
    let interval = Duration::from_millis(interval_ms);
    loop {
        let started = Instant::now();
        let state = monitor::gather_state(&hostname);
        let line = serde_json::to_string(&state).context("serialising SystemState")?;
        writeln!(out, "{line}").context("writing snapshot")?;
        out.flush().context("flushing snapshot")?;
        if let Some(rest) = interval.checked_sub(started.elapsed()) {
            std::thread::sleep(rest);
        }
    }
}
