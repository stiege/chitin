use crate::types::TelemetryRecord;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

/// Append a telemetry record as a JSON line to the log file.
pub fn record(path: &Path, record: &TelemetryRecord) -> anyhow::Result<()> {
    let json = serde_json::to_string(record)?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{json}")?;
    Ok(())
}
