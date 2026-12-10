//! Compact a `SystemState` into a bounded model input.
//!
//! Raw monitor sections are unbounded: a desktop host renders to ~47k tokens
//! (500 processes, 140 sockets) against ~1.2k for the Caldera lab targets.
//! Compaction removes what carries no evidence and caps what remains, so lab
//! and real hosts land in the same input range. It is applied offline to
//! stored states (`chitin compact`), never to the raw capture, so evidence
//! labelling still diffs raw lines.
//!
//! Rules, per section:
//! - whitespace runs squashed everywhere (column padding is most of `ss`)
//! - processes: PID and %MEM dropped; identical (user, command) lines merged
//!   with a count and their max %CPU; if still over budget, merged again by
//!   (user, executable); the oldest groups (lowest first PID) are dropped
//!   first, since new processes are the ones an attack adds
//! - network: pid/fd dropped from the process column; non-listening sockets
//!   merged by (proto, state, process, peer) with a count, which collapses
//!   ephemeral local ports
//! - logs: lines merged when equal after masking digits; newest kept
//! - crontabs: comments and blank lines dropped
//! - every section capped in lines, with an explicit "(… N more …)" marker

use crate::types::SystemState;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, BufWriter, Write};

// Budgets: a busy desktop (baelor, 500 processes, 47k tokens raw) compacts
// to ~5k tokens; lab states, already small, go from p50 1.2k to 0.9k.
const MAX_PROCESS_LINES: usize = 50;
const MAX_NETWORK_LINES: usize = 40;
const MAX_LOG_LINES: usize = 25;
const MAX_LOGIN_LINES: usize = 10;
const MAX_CRON_LINES: usize = 25;
const MAX_COMMAND_CHARS: usize = 120;

fn squash(line: &str) -> String {
    line.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        let t: String = s.chars().take(n).collect();
        format!("{t}…")
    }
}

/// Keep the last `max` lines (the newest), with a marker for what was dropped.
fn cap_tail(mut lines: Vec<String>, max: usize, what: &str) -> Vec<String> {
    if lines.len() > max {
        let dropped = lines.len() - max;
        lines.drain(..dropped);
        lines.insert(0, format!("(… {dropped} older {what} omitted)"));
    }
    lines
}

/// Keep the first `max` lines, with a marker for what was dropped.
fn cap_head(mut lines: Vec<String>, max: usize, what: &str) -> Vec<String> {
    if lines.len() > max {
        let dropped = lines.len() - max;
        lines.truncate(max);
        lines.push(format!("(… {dropped} more {what} omitted)"));
    }
    lines
}

struct Group {
    first: usize,
    count: usize,
    cpu: f32,
}

/// Merge items by key, preserving first-seen order.
fn group_by<K: std::hash::Hash + Eq + Clone>(items: &[(K, f32)]) -> Vec<(K, Group)> {
    let mut idx: HashMap<K, usize> = HashMap::new();
    let mut out: Vec<(K, Group)> = Vec::new();
    for (i, (k, cpu)) in items.iter().enumerate() {
        match idx.get(k) {
            Some(&j) => {
                out[j].1.count += 1;
                out[j].1.cpu = out[j].1.cpu.max(*cpu);
            }
            None => {
                idx.insert(k.clone(), out.len());
                out.push((k.clone(), Group { first: i, count: 1, cpu: *cpu }));
            }
        }
    }
    out
}

fn fmt_group(user: &str, cpu: f32, cmd: &str, count: usize) -> String {
    let n = if count > 1 { format!(" (x{count})") } else { String::new() };
    format!("{user} {cpu:.1} {cmd}{n}")
}

pub fn compact_processes(raw: &str) -> String {
    let mut rows: Vec<((String, String), f32)> = Vec::new();
    for line in raw.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        // header and placeholder lines: USER PID %CPU %MEM COMMAND...
        if f.len() < 5 || f[0] == "USER" || f[1].parse::<u32>().is_err() {
            continue;
        }
        let cpu: f32 = f[2].parse().unwrap_or(0.0);
        let cmd = truncate(&f[4..].join(" "), MAX_COMMAND_CHARS);
        rows.push(((f[0].to_string(), cmd), cpu));
    }
    if rows.is_empty() {
        return "(no notable processes)".into();
    }
    let groups = group_by(&rows);
    let mut lines: Vec<(usize, String)> = groups
        .iter()
        .map(|((u, c), g)| (g.first, fmt_group(u, g.cpu, c, g.count)))
        .collect();
    if lines.len() > MAX_PROCESS_LINES {
        // Second stage: merge by (user, executable).
        let by_exe: Vec<((String, String), f32)> = rows
            .iter()
            .map(|((u, c), cpu)| ((u.clone(), c.split(' ').next().unwrap_or("").to_string()), *cpu))
            .collect();
        let exe_groups = group_by(&by_exe);
        let full: HashMap<(String, String), String> = groups
            .iter()
            .map(|((u, c), _)| ((u.clone(), c.split(' ').next().unwrap_or("").to_string()), c.clone()))
            .collect();
        lines = exe_groups
            .iter()
            .map(|((u, exe), g)| {
                let shown = if g.count == 1 {
                    full.get(&(u.clone(), exe.clone())).cloned().unwrap_or_else(|| exe.clone())
                } else {
                    format!("{exe} [args vary]")
                };
                (g.first, fmt_group(u, g.cpu, &shown, g.count))
            })
            .collect();
    }
    lines.sort_by_key(|(first, _)| *first);
    let mut out = vec!["USER %CPU COMMAND".to_string()];
    out.extend(cap_tail(lines.into_iter().map(|(_, l)| l).collect(), MAX_PROCESS_LINES, "process groups"));
    out.join("\n")
}

/// `users:(("sshd",pid=1,fd=3),("sshd",pid=2,fd=3))` → `sshd`
fn process_names(col: &str) -> String {
    let mut names: Vec<&str> = col
        .split("((\"")
        .flat_map(|s| s.split("),(\""))
        .filter_map(|s| s.split('"').next())
        .filter(|s| !s.is_empty() && !s.starts_with("users:"))
        .collect();
    names.dedup();
    names.join(",")
}

pub fn compact_network(raw: &str) -> String {
    let mut listen: Vec<String> = Vec::new();
    let mut other: Vec<((String, String, String, String), f32)> = Vec::new();
    let mut header = None;
    for line in raw.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.first() == Some(&"Netid") {
            header = Some("Netid State Local Peer Process".to_string());
            continue;
        }
        if f.len() < 6 {
            if !line.trim().is_empty() {
                listen.push(squash(line));
            }
            continue;
        }
        let proc_ = f.get(6..).map(|p| process_names(&p.join(" "))).unwrap_or_default();
        if f[1] == "LISTEN" || f[1] == "UNCONN" {
            let l = squash(&format!("{} {} {} {} {}", f[0], f[1], f[4], f[5], proc_));
            if !listen.contains(&l) {
                listen.push(l);
            }
        } else {
            other.push(((f[0].to_string(), f[1].to_string(), proc_, f[5].to_string()), 0.0));
        }
    }
    let mut lines = listen;
    for ((netid, state, proc_, peer), g) in group_by(&other) {
        let n = if g.count > 1 { format!(" (x{})", g.count) } else { String::new() };
        lines.push(squash(&format!("{netid} {state} * {peer} {proc_}{n}")));
    }
    let mut out: Vec<String> = header.into_iter().collect();
    out.extend(cap_head(lines, MAX_NETWORK_LINES, "sockets"));
    out.join("\n")
}

fn mask_digits(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_digit = false;
    for c in s.chars() {
        if c.is_ascii_digit() {
            if !prev_digit {
                out.push('#');
            }
            prev_digit = true;
        } else {
            out.push(c);
            prev_digit = false;
        }
    }
    out
}

/// Logs arrive newest first. Merge lines equal after masking digits (the
/// first token, a timestamp, is ignored); keep the newest copy and a count.
pub fn compact_logs(raw: &str) -> String {
    let rows: Vec<(String, f32)> = raw
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| (mask_digits(l.split_once(' ').map(|(_, m)| m).unwrap_or(l)), 0.0))
        .collect();
    let originals: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let lines: Vec<String> = group_by(&rows)
        .into_iter()
        .map(|(_, g)| {
            let n = if g.count > 1 { format!(" (x{})", g.count) } else { String::new() };
            format!("{}{n}", truncate(&squash(originals[g.first]), MAX_COMMAND_CHARS))
        })
        .collect();
    cap_head(lines, MAX_LOG_LINES, "log lines").join("\n")
}

fn compact_crontabs(raw: &str) -> String {
    let lines: Vec<String> = raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(squash)
        .collect();
    cap_head(lines, MAX_CRON_LINES, "crontab lines").join("\n")
}

fn compact_lines(raw: &str, max: usize, what: &str) -> String {
    let lines: Vec<String> = raw.lines().filter(|l| !l.trim().is_empty()).map(squash).collect();
    cap_head(lines, max, what).join("\n")
}

pub fn compact_state(s: &SystemState) -> SystemState {
    SystemState {
        processes: compact_processes(&s.processes),
        network: compact_network(&s.network),
        logins: compact_lines(&s.logins, MAX_LOGIN_LINES, "logins"),
        crontabs: compact_crontabs(&s.crontabs),
        recent_logs: compact_logs(&s.recent_logs),
        users: compact_lines(&s.users, 40, "users"),
        ssh_keys: compact_lines(&s.ssh_keys, 40, "keys"),
        bash_history: compact_lines(&s.bash_history, 30, "history lines"),
        persistence: compact_lines(&s.persistence, 60, "persistence lines"),
        execs: compact_lines(&s.execs, 40, "execs"),
        ..s.clone()
    }
}

/// `chitin compact <in.jsonl> <out.jsonl>`: compact every state in a JSON
/// Lines file. A line is either a SystemState or an object holding one under
/// "state" (labelled AUGENBLICK snapshots); other fields pass through.
pub fn run(args: &[String]) -> Result<()> {
    if args.len() != 4 {
        anyhow::bail!("usage: chitin compact <in.jsonl> <out.jsonl>");
    }
    let input = std::fs::File::open(&args[2]).with_context(|| format!("cannot open {}", args[2]))?;
    let mut out = BufWriter::new(std::fs::File::create(&args[3]).with_context(|| format!("cannot create {}", args[3]))?);
    let mut n = 0usize;
    for (i, line) in BufReader::new(input).lines().enumerate() {
        let line = line?;
        let mut v: serde_json::Value = serde_json::from_str(&line).with_context(|| format!("line {}: invalid JSON", i + 1))?;
        let slot = if v.get("state").is_some() { &mut v["state"] } else { &mut v };
        let state: SystemState = serde_json::from_value(slot.take()).with_context(|| format!("line {}: not a SystemState", i + 1))?;
        *slot = serde_json::to_value(compact_state(&state))?;
        writeln!(out, "{}", serde_json::to_string(&v)?)?;
        n += 1;
    }
    out.flush()?;
    eprintln!("compacted {n} states → {}", args[3]);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_identical_processes_and_keeps_header() {
        let raw = "USER PID %CPU %MEM COMMAND\nroot 10 0.0 0.1 /usr/bin/foo -x\nroot 11 2.5 0.1 /usr/bin/foo -x\nbob 12 0.0 0.0 bash";
        let out = compact_processes(raw);
        assert_eq!(out, "USER %CPU COMMAND\nroot 2.5 /usr/bin/foo -x (x2)\nbob 0.0 bash");
    }

    #[test]
    fn collapses_ephemeral_ports_and_strips_pids() {
        let raw = "Netid State Recv-Q Send-Q Local Address:Port Peer Address:Port Process\n\
                   tcp ESTAB 0 0 10.0.0.2:40001 1.2.3.4:443 users:((\"curl\",pid=5,fd=3))\n\
                   tcp ESTAB 0 0 10.0.0.2:40002 1.2.3.4:443 users:((\"curl\",pid=6,fd=3))\n\
                   tcp LISTEN 0 128 0.0.0.0:22 0.0.0.0:* users:((\"sshd\",pid=1,fd=3))";
        let out = compact_network(raw);
        assert_eq!(out, "Netid State Local Peer Process\ntcp LISTEN 0.0.0.0:22 0.0.0.0:* sshd\ntcp ESTAB * 1.2.3.4:443 curl (x2)");
    }

    #[test]
    fn merges_logs_differing_only_in_digits() {
        let raw = "2026-01-01T00:00:02 host CRON[12]: session closed\n2026-01-01T00:00:01 host CRON[11]: session closed";
        assert_eq!(compact_logs(raw), "2026-01-01T00:00:02 host CRON[12]: session closed (x2)");
    }
}
