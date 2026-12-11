//! Package-manager transactions: what upgraded the host recently, and which of
//! those packages ship files on the surfaces the persistence section watches.
//!
//! An `apt` upgrade rewrites /etc/pam.d and systemd units; the persistence
//! section shows the rewrite, but the apt process is gone by the next snapshot
//! (baelor, 9 Dec 2026: PAM rewritten at 01:32:18, apt last seen at 01:32:15,
//! first state with the PAM lines at 01:33:15). This section keeps the
//! transaction visible for the same 24 h window as the persistence section, so
//! the model can see an upgrade alongside the files it changed.
//!
//! Sources: apt's /var/log/apt/history.log (local time) and pacman's
//! /var/log/pacman.log (UTC offset in each line). Only the current files are
//! read, not their rotations: apt rotates monthly, so for the first day after
//! a rotation the previous day's transactions are missing from this section.
//! dnf/yum hosts are not covered; the section says so when no log exists.

use std::collections::BTreeSet;
use std::io::{Read, Seek, SeekFrom, Write};
use std::process::{Command, Stdio};

pub const WINDOW_SECS: i64 = 24 * 3600;
const LIVE_TAIL_BYTES: u64 = 1024 * 1024;
const MAX_COMMAND: usize = 160;
const MAX_SURFACE_PKGS: usize = 12;

/// Path markers for the surfaces the persistence section watches, with the
/// tag shown for a package that ships a file under one of them.
const SURFACES: &[(&str, &str)] = &[
    ("/etc/pam.d/", "pam"),
    ("/usr/share/pam-configs/", "pam"),
    ("/security/pam_", "pam"),
    ("/sbin/pam-auth-update", "pam"),
    ("/etc/systemd/", "systemd"),
    ("/lib/systemd/system/", "systemd"),
    ("/etc/init.d/", "init"),
    ("/etc/cron", "cron"),
    ("/etc/sudoers", "sudoers"),
    ("/etc/profile.d/", "profile"),
    ("/etc/ld.so.conf.d/", "ld.so"),
    ("/etc/udev/rules.d/", "udev"),
    ("/lib/udev/rules.d/", "udev"),
    ("/etc/update-motd.d/", "motd"),
];

const TAG_PRIORITY: &[&str] = &["pam", "sudoers", "ld.so", "profile", "cron", "systemd", "init", "udev", "motd"];

#[derive(Debug, Clone)]
pub struct Change {
    pub action: String, // installed, upgraded, removed
    pub name: String,
    pub version: String, // "1.0" or "1.0 -> 1.1"
}

#[derive(Debug, Clone)]
pub struct Txn {
    pub manager: &'static str,
    pub start: String, // as written in the log, local or offset time
    pub end: String,
    pub end_epoch: i64,
    pub command: String,
    pub by: String,
    pub changes: Vec<Change>,
}

/// Every transaction in the host's package logs. `tail_bytes` limits how much
/// of each log is read (live capture); None reads whole files (backfill).
pub fn read_transactions(root: &str, tail_bytes: Option<u64>) -> Result<Vec<Txn>, String> {
    let mut txns = Vec::new();
    let mut found = false;
    if let Some(text) = read_tail(&format!("{root}/var/log/apt/history.log"), tail_bytes) {
        found = true;
        txns.extend(parse_apt(&text));
    }
    if let Some(text) = read_tail(&format!("{root}/var/log/pacman.log"), tail_bytes) {
        found = true;
        txns.extend(parse_pacman(&text));
    }
    if !found {
        return Err("no apt history.log or pacman.log on this host".into());
    }
    let stamps: Vec<String> = txns.iter().map(|t| t.end.clone()).collect();
    let epochs = to_epochs(&stamps)?;
    for (t, e) in txns.iter_mut().zip(epochs) {
        t.end_epoch = e;
    }
    txns.sort_by_key(|t| t.end_epoch);
    Ok(txns)
}

/// The `packages` field at time `now` (Unix seconds).
pub fn render(root: &str, txns: &[Txn], now: i64) -> String {
    let mut out = vec!["=== package manager transactions (24h) ===".to_string()];
    let recent: Vec<&Txn> = txns
        .iter()
        .filter(|t| t.end_epoch <= now && now - t.end_epoch <= WINDOW_SECS)
        .collect();
    if recent.is_empty() {
        out.push("(none)".into());
    }
    for t in recent {
        let cmd: String = t.command.chars().take(MAX_COMMAND).collect();
        let cmd = if t.command.chars().count() > MAX_COMMAND { format!("{cmd}...") } else { cmd };
        // One header line per transaction, counts included: the delta diffs
        // sections as sets of lines, so a separate counts line would repeat
        // across transactions and read as already known.
        let count = |a: &str| t.changes.iter().filter(|c| c.action == a).count();
        out.push(format!(
            "{} {} to {} by {}, {} upgraded, {} installed, {} removed: {}",
            t.manager,
            t.start,
            t.end,
            t.by,
            count("upgraded"),
            count("installed"),
            count("removed"),
            cmd
        ));
        // Auth surfaces first, so the cap never hides a PAM package behind
        // systemd ones; log order within a priority.
        let rank = |tags: &BTreeSet<&str>| {
            TAG_PRIORITY.iter().position(|p| tags.contains(p)).unwrap_or(TAG_PRIORITY.len())
        };
        let mut rows: Vec<(usize, String)> = t
            .changes
            .iter()
            .filter_map(|c| {
                let tags = surfaces(root, t.manager, c);
                if tags.is_empty() {
                    return None;
                }
                let r = rank(&tags);
                let tags: Vec<&str> = tags.into_iter().collect();
                Some((r, format!("    {} {} {} [{}]", c.action, c.name, c.version, tags.join(","))))
            })
            .collect();
        rows.sort_by_key(|(r, _)| *r);
        let more = rows.len().saturating_sub(MAX_SURFACE_PKGS);
        out.extend(rows.into_iter().take(MAX_SURFACE_PKGS).map(|(_, row)| row));
        if more > 0 {
            out.push(format!("    and {more} more packages with files on these surfaces"));
        }
    }
    out.join("\n")
}

pub fn gather(root: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    match read_transactions(root, Some(LIVE_TAIL_BYTES)) {
        Ok(txns) => render(root, &txns, now),
        Err(e) => format!("=== package manager transactions (24h) ===\n(unavailable: {e})"),
    }
}

fn read_tail(path: &str, tail_bytes: Option<u64>) -> Option<String> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut skip_partial = false;
    if let Some(n) = tail_bytes {
        if len > n {
            f.seek(SeekFrom::Start(len - n)).ok()?;
            skip_partial = true;
        }
    }
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).ok()?;
    let text = String::from_utf8_lossy(&buf).into_owned();
    Some(if skip_partial {
        text.split_once('\n').map(|(_, rest)| rest.to_string()).unwrap_or_default()
    } else {
        text
    })
}

/// apt history.log: blank-line separated stanzas of `Key: value`.
fn parse_apt(text: &str) -> Vec<Txn> {
    let mut txns = Vec::new();
    for stanza in text.split("\n\n") {
        let field = |k: &str| {
            stanza
                .lines()
                .find_map(|l| l.strip_prefix(k).map(|v| v.trim().to_string()))
        };
        let (Some(start), Some(end)) = (field("Start-Date:"), field("End-Date:")) else {
            continue; // stanza cut by the tail read, or apt still running
        };
        let mut changes = Vec::new();
        for (key, action) in [
            ("Install:", "installed"),
            ("Upgrade:", "upgraded"),
            ("Downgrade:", "downgraded"),
            ("Reinstall:", "reinstalled"),
            ("Remove:", "removed"),
            ("Purge:", "removed"),
        ] {
            if let Some(list) = field(key) {
                changes.extend(parse_apt_list(&list, action));
            }
        }
        txns.push(Txn {
            manager: "apt",
            start: squash(&start),
            end: squash(&end),
            end_epoch: 0,
            command: field("Commandline:").unwrap_or_else(|| "(no command line)".into()),
            by: field("Requested-By:")
                .map(|r| r.split(" (").next().unwrap_or(&r).to_string())
                .unwrap_or_else(|| "root".into()),
            changes,
        });
    }
    txns
}

/// `a:amd64 (1.0, automatic), b:amd64 (1.0, 1.1)` -> changes.
fn parse_apt_list(list: &str, action: &str) -> Vec<Change> {
    let mut out = Vec::new();
    for item in list.split("), ") {
        let Some((name, inner)) = item.split_once(" (") else { continue };
        let inner = inner.trim_end_matches(')');
        let parts: Vec<&str> = inner.split(", ").filter(|p| *p != "automatic").collect();
        let version = match (action, parts.as_slice()) {
            ("upgraded" | "downgraded", [old, new, ..]) => format!("{old} -> {new}"),
            (_, [v, ..]) => v.to_string(),
            _ => String::new(),
        };
        out.push(Change { action: action.into(), name: name.trim().to_string(), version });
    }
    out
}

/// pacman.log: a transaction runs from `[PACMAN] Running '<cmd>'` to
/// `[ALPM] transaction completed`; package lines sit between them.
fn parse_pacman(text: &str) -> Vec<Txn> {
    let mut txns = Vec::new();
    let mut cur: Option<Txn> = None;
    for line in text.lines() {
        let Some(rest) = line.strip_prefix('[') else { continue };
        let Some((stamp, rest)) = rest.split_once("] ") else { continue };
        if let Some(cmd) = rest.strip_prefix("[PACMAN] Running '") {
            cur = Some(Txn {
                manager: "pacman",
                start: stamp.to_string(),
                end: String::new(),
                end_epoch: 0,
                command: cmd.trim_end_matches('\'').to_string(),
                by: "root".into(),
                changes: Vec::new(),
            });
        } else if let Some(body) = rest.strip_prefix("[ALPM] ") {
            let Some(t) = cur.as_mut() else { continue };
            if body == "transaction completed" {
                t.end = stamp.to_string();
                if !t.changes.is_empty() {
                    txns.push(cur.take().unwrap());
                }
                cur = None;
                continue;
            }
            for action in ["installed", "upgraded", "downgraded", "reinstalled", "removed"] {
                if let Some(p) = body.strip_prefix(&format!("{action} ")) {
                    if let Some((name, ver)) = p.split_once(" (") {
                        t.changes.push(Change {
                            action: action.into(),
                            name: name.to_string(),
                            version: ver.trim_end_matches(')').to_string(),
                        });
                    }
                }
            }
        }
    }
    txns
}

fn squash(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Log timestamps to Unix seconds with one `date -f -` call, in the host's
/// local time zone (apt's history.log is local time; pacman's carries an offset).
pub fn to_epochs(stamps: &[String]) -> Result<Vec<i64>, String> {
    if stamps.is_empty() {
        return Ok(vec![]);
    }
    let mut child = Command::new("date")
        .args(["-f", "-", "+%s"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("date: {e}"))?;
    child
        .stdin
        .take()
        .unwrap()
        .write_all((stamps.join("\n") + "\n").as_bytes())
        .map_err(|e| format!("date stdin: {e}"))?;
    let out = child.wait_with_output().map_err(|e| format!("date: {e}"))?;
    if !out.status.success() {
        return Err(format!("date could not parse a log timestamp: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    let epochs: Vec<i64> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| l.trim().parse::<i64>())
        .collect::<Result<_, _>>()
        .map_err(|e| format!("date output: {e}"))?;
    if epochs.len() != stamps.len() {
        return Err(format!("date returned {} times for {} stamps", epochs.len(), stamps.len()));
    }
    Ok(epochs)
}

/// Surface tags for the files a package ships, from the package database.
fn surfaces(root: &str, manager: &str, c: &Change) -> BTreeSet<&'static str> {
    let files = match manager {
        "apt" => {
            let bare = c.name.split(':').next().unwrap_or(&c.name);
            [format!("{root}/var/lib/dpkg/info/{}.list", c.name), format!("{root}/var/lib/dpkg/info/{bare}.list")]
                .iter()
                .find_map(|p| std::fs::read_to_string(p).ok())
        }
        "pacman" => {
            let new = c.version.rsplit(" -> ").next().unwrap_or(&c.version);
            std::fs::read_to_string(format!("{root}/var/lib/pacman/local/{}-{new}/files", c.name))
                .ok()
                .map(|t| t.lines().map(|l| format!("/{l}")).collect::<Vec<_>>().join("\n"))
        }
        _ => None,
    };
    let mut tags = BTreeSet::new();
    for f in files.unwrap_or_default().lines() {
        for (marker, tag) in SURFACES {
            if f.contains(marker) {
                tags.insert(*tag);
            }
        }
    }
    tags
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn apt_stanza() {
        let t = parse_apt(
            "Start-Date: 2026-12-09  01:28:31\nCommandline: apt-get upgrade\nRequested-By: alice (1000)\n\
             Upgrade: libpam-runtime:amd64 (1.5.3-5ubuntu5.1, 1.5.3-5ubuntu5.4), zstd:amd64 (1.5.5, 1.5.6)\n\
             Install: foo:amd64 (2.0, automatic)\nEnd-Date: 2026-12-09  01:32:43\n\n\
             Start-Date: 2026-12-09  02:00:00\nCommandline: apt-get install bar\n",
        );
        assert_eq!(t.len(), 1, "unfinished stanza is skipped");
        assert_eq!(t[0].by, "alice");
        assert_eq!(t[0].start, "2026-12-09 01:28:31");
        assert_eq!(t[0].changes.len(), 3);
        assert_eq!(t[0].changes[0].version, "2.0", "Install: is read before Upgrade:");
        assert_eq!(t[0].changes[1].name, "libpam-runtime:amd64");
        assert_eq!(t[0].changes[1].version, "1.5.3-5ubuntu5.1 -> 1.5.3-5ubuntu5.4");
    }

    #[test]
    fn pacman_txn() {
        let t = parse_pacman(
            "[2026-12-06T03:07:25+0000] [PACMAN] Running '/usr/bin/pacman -Syu'\n\
             [2026-12-06T03:07:30+0000] [ALPM] transaction started\n\
             [2026-12-06T03:07:31+0000] [ALPM] upgraded pam (1.6.1-1 -> 1.7.0-1)\n\
             [2026-12-06T03:07:32+0000] [ALPM] transaction completed\n\
             [2026-12-06T03:08:00+0000] [PACMAN] Running '/usr/bin/pacman -Syuw'\n",
        );
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].end, "2026-12-06T03:07:32+0000");
        assert_eq!(t[0].changes[0].version, "1.6.1-1 -> 1.7.0-1");
    }
}
