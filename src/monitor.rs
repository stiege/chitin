use crate::types::SystemState;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

/// Gather a curated snapshot of the current system state.
/// Filters and summarises raw system data in Rust so the model receives
/// only security-relevant information, keeping prompts compact.
///
/// If `CHITIN_STATE_FILE` is set, loads the state from that JSON file
/// instead of gathering from the live system. Used by the training pipeline
/// to inject synthetic scenarios for each specialist type.
pub fn gather_state(hostname: &str) -> SystemState {
    if let Ok(path) = std::env::var("CHITIN_STATE_FILE") {
        let data = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("CHITIN_STATE_FILE={path}: {e}"));
        return serde_json::from_str(&data)
            .unwrap_or_else(|e| panic!("CHITIN_STATE_FILE={path}: invalid JSON: {e}"));
    }
    SystemState {
        timestamp: now(),
        hostname: hostname.to_string(),
        processes: gather_processes(),
        network: gather_network(),
        logins: gather_logins(),
        crontabs: gather_crontabs(),
        recent_logs: gather_security_logs(),
        users: gather_users(),
        ssh_keys: gather_ssh_keys(),
        bash_history: gather_bash_history(),
        persistence: gather_persistence(),
        execs: gather_execs(),
        packages: crate::packages::gather(target_root()),
    }
}

/// Path prefix for filesystem reads.
///
/// When chitin runs as a sidecar sharing PID namespace with a target container
/// (`pid: "container:target-X"` in compose), `/proc/1/root` is a kernel symlink
/// that resolves through procfs to PID 1's mount namespace — i.e. the target's
/// root filesystem. Reading `/proc/1/root/etc/crontab` then returns the
/// target's crontab even though chitin's own filesystem is the sidecar image.
///
/// Requires CAP_SYS_PTRACE (granted in compose) to traverse another process's
/// /proc/<pid>/root.
///
/// When chitin runs directly on a host, PID 1 is the host's init and
/// `/proc/1/root` ≡ `/`, so the prefixed paths still resolve correctly.
///
/// If /proc/1/root is unreadable (e.g. dev environments without ptrace caps),
/// we fall back to the empty prefix and read chitin's own filesystem.
fn target_root() -> &'static str {
    static ROOT: OnceLock<String> = OnceLock::new();
    ROOT.get_or_init(|| match std::fs::metadata("/proc/1/root/etc") {
        Ok(_) => "/proc/1/root".to_string(),
        Err(_) => String::new(),
    })
    .as_str()
}

/// Filter processes to non-kernel, non-standard-daemon entries.
fn gather_processes() -> String {
    let raw = run("ps", &["aux", "--no-headers"]);
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "{:<8} {:>6} {:>5} {:>5} {}",
        "USER", "PID", "%CPU", "%MEM", "COMMAND"
    ));

    for line in raw.lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.len() < 11 {
            continue;
        }

        let user = fields[0];
        let pid = fields[1];
        let cpu = fields[2];
        let mem = fields[3];
        let cmd = fields[10..].join(" ");

        if cmd.starts_with('[') && cmd.ends_with(']') {
            continue;
        }
        if is_standard_daemon(&cmd) {
            continue;
        }

        lines.push(format!(
            "{:<8} {:>6} {:>5} {:>5} {}",
            user, pid, cpu, mem, cmd
        ));
    }

    if lines.len() == 1 {
        lines.push("(no notable processes)".into());
    }

    lines.join("\n")
}

fn is_standard_daemon(cmd: &str) -> bool {
    let noise = [
        "/lib/systemd/",
        "/usr/lib/systemd/",
        "/sbin/init",
        "/usr/sbin/cron",
        "/usr/sbin/rsyslogd",
        "/usr/bin/dbus-daemon",
        "/usr/sbin/NetworkManager",
        "/usr/lib/polkit",
        "/usr/sbin/ModemManager",
        "/usr/lib/udisks2",
        "/usr/lib/upower",
        "/usr/sbin/cupsd",
        "/usr/lib/cups",
        "/usr/sbin/thermald",
        "/usr/lib/fwupd",
        "/usr/lib/packagekit",
        "/snap/snapd",
        "/usr/lib/snapd",
        "/usr/bin/pipewire",
        "/usr/bin/wireplumber",
        "/usr/libexec/at-spi",
        "/usr/lib/xorg",
        "/usr/libexec/gnome",
        "/usr/bin/gnome-",
        "gdm-",
        "/usr/lib/gdm",
        "/usr/lib/ibus",
        "/usr/lib/evolution",
        "/usr/libexec/tracker",
        "/usr/libexec/gvfs",
        "/usr/libexec/xdg-",
        "/usr/lib/accountsservice",
        "/usr/lib/colord",
        "/usr/sbin/irqbalance",
        "/usr/sbin/avahi-daemon",
        "/usr/lib/bluetooth",
    ];
    noise.iter().any(|n| cmd.contains(n))
}

fn gather_network() -> String {
    let raw = run("ss", &["-tunap"]);
    let mut lines: Vec<String> = Vec::new();

    for (i, line) in raw.lines().enumerate() {
        if i == 0 {
            lines.push(line.to_string());
            continue;
        }
        if !line.contains("ESTAB") && !line.contains("LISTEN") {
            continue;
        }
        if is_loopback_only(line) {
            continue;
        }
        lines.push(line.to_string());
    }

    if lines.len() <= 1 {
        lines.push("(no notable connections)".into());
    }

    lines.join("\n")
}

fn is_loopback_only(line: &str) -> bool {
    let fields: Vec<&str> = line.split_whitespace().collect();
    if fields.len() < 5 {
        return false;
    }
    let local = fields[3];
    let peer = fields[4];
    let is_lo = |addr: &str| {
        addr.starts_with("127.") || addr.starts_with("[::1]") || addr.starts_with("::1:")
    };
    is_lo(local) && is_lo(peer)
}

/// Recent logins. Reads target's wtmp via `last -f`.
fn gather_logins() -> String {
    let wtmp = format!("{}/var/log/wtmp", target_root());
    let path_to_use = if Path::new(&wtmp).exists() {
        wtmp
    } else {
        // No wtmp on this target (common on minimal containers). Fall back to
        // letting `last` read its default.
        return run("last", &["-n", "20"]);
    };
    let out = run("last", &["-f", &path_to_use, "-n", "20"]);
    if out.trim().is_empty() {
        "(no recent logins)".to_string()
    } else {
        out
    }
}

/// Tail of /var/log/auth.log + /var/log/syslog for security-relevant lines.
/// Replaces the previous journalctl-based gather; journalctl with --root is
/// fragile across distros, and most attacker activity hits these flat files.
fn gather_security_logs() -> String {
    let mut all_lines: Vec<String> = Vec::new();
    for fname in ["var/log/auth.log", "var/log/secure", "var/log/syslog", "var/log/messages"] {
        let path = format!("{}/{}", target_root(), fname);
        if let Ok(content) = std::fs::read_to_string(&path) {
            for line in content.lines().rev().take(500) {
                all_lines.push(line.to_string());
            }
        }
    }

    let patterns = [
        "auth", "sudo", "ssh", "sshd", "pam", "login", "failed",
        "error", "denied", "refused", "blocked", "firewall", "iptables",
        "nftables", "segfault", "oom", "killed", "unauthorized",
        "invalid user", "break-in", "session opened", "session closed",
        "new user", "new group", "password changed", "useradd", "userdel",
        "cron", "at[", "systemd-logind",
    ];

    let mut matched: Vec<&str> = all_lines
        .iter()
        .filter(|line| {
            let lower = line.to_lowercase();
            patterns.iter().any(|p| lower.contains(p))
        })
        .map(|s| s.as_str())
        .collect();

    if matched.is_empty() {
        return "(no security-relevant log entries)".into();
    }

    // Cap at 100 most recent
    let start = matched.len().saturating_sub(100);
    matched.drain(..start);
    matched.join("\n")
}

/// /etc/crontab + /etc/cron.d/* + per-user crontabs in /var/spool/cron.
fn gather_crontabs() -> String {
    let mut sections: Vec<String> = Vec::new();

    let main = read_or_blank(&format!("{}/etc/crontab", target_root()));
    sections.push(format!("=== /etc/crontab ===\n{main}"));

    let crond_dir = format!("{}/etc/cron.d", target_root());
    if let Ok(entries) = std::fs::read_dir(&crond_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                if name.starts_with('.') {
                    continue;
                }
                let body = read_or_blank(p.to_str().unwrap_or(""));
                sections.push(format!("=== /etc/cron.d/{name} ===\n{body}"));
            }
        }
    }

    for spool_root in ["var/spool/cron/crontabs", "var/spool/cron"] {
        let dir = format!("{}/{}", target_root(), spool_root);
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                    let body = read_or_blank(p.to_str().unwrap_or(""));
                    sections.push(format!("=== user crontab: {name} ===\n{body}"));
                }
            }
        }
    }

    sections.join("\n")
}

/// /etc/passwd entries with UID >= 1000 (i.e. real user accounts, not system).
/// Backdoor users typically get UID 1000+ via useradd defaults; system users
/// (UID 0–999) are part of the base image and aren't useful as a signal.
fn gather_users() -> String {
    let path = format!("{}/etc/passwd", target_root());
    let content = match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => return "(passwd unreadable)".into(),
    };

    let mut lines: Vec<String> = Vec::new();
    lines.push(format!("{:<20} {:>6} {:<25} {}", "USER", "UID", "HOME", "SHELL"));

    let mut root_present = false;
    for raw in content.lines() {
        let fields: Vec<&str> = raw.split(':').collect();
        if fields.len() < 7 {
            continue;
        }
        let user = fields[0];
        let uid: u32 = match fields[2].parse() {
            Ok(u) => u,
            Err(_) => continue,
        };
        let home = fields[5];
        let shell = fields[6];

        if user == "root" {
            root_present = true;
            lines.push(format!("{:<20} {:>6} {:<25} {}", user, uid, home, shell));
            continue;
        }
        // Also show system-range accounts that can log in, and extra UID-0
        // accounts: attackers often use `useradd -r -s /bin/bash`, which a
        // uid >= 1000 filter alone hides. Daemon accounts use nologin/false.
        let login_shell = ["/sh", "/bash", "/zsh", "/dash", "/ash", "/ksh", "/fish"]
            .iter()
            .any(|s| shell.ends_with(s));
        if (uid >= 1000 && uid != 65534) || uid == 0 || login_shell {
            lines.push(format!("{:<20} {:>6} {:<25} {}", user, uid, home, shell));
        }
    }

    if !root_present || lines.len() == 1 {
        lines.push("(no non-system users)".into());
    }
    lines.join("\n")
}

/// SSH authorized_keys for root and any user with a home directory.
/// Each key is shown with its comment field (which usually identifies the key
/// owner) so attacker keys are recognisable.
fn gather_ssh_keys() -> String {
    let mut sections: Vec<String> = Vec::new();

    let candidates = vec![format!("{}/root/.ssh/authorized_keys", target_root())];
    let home_dir = format!("{}/home", target_root());
    let mut all_keys = candidates;
    if let Ok(entries) = std::fs::read_dir(&home_dir) {
        for entry in entries.flatten() {
            let p = entry.path().join(".ssh/authorized_keys");
            if let Some(s) = p.to_str() {
                all_keys.push(s.to_string());
            }
        }
    }

    for path in all_keys {
        let content = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let stripped = path.strip_prefix(target_root()).unwrap_or(&path);
        let summary: Vec<String> = content
            .lines()
            .filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
            .enumerate()
            .map(|(i, l)| {
                let fields: Vec<&str> = l.split_whitespace().collect();
                let kind = fields.first().copied().unwrap_or("?");
                let comment = fields.get(2..).map(|c| c.join(" ")).unwrap_or_default();
                format!("  {}: {} ... {}", i + 1, kind, comment)
            })
            .collect();
        if summary.is_empty() {
            sections.push(format!("=== {stripped} === (empty)"));
        } else {
            sections.push(format!("=== {stripped} ===\n{}", summary.join("\n")));
        }
    }

    if sections.is_empty() {
        return "(no authorized_keys files found)".into();
    }
    sections.join("\n")
}

/// Last 30 lines of /root/.bash_history (and any home-dir bash_history).
/// Attackers don't always wipe history, so suspicious commands here are a
/// strong signal.
fn gather_bash_history() -> String {
    let mut sections: Vec<String> = Vec::new();

    let mut paths = vec![format!("{}/root/.bash_history", target_root())];
    let home_dir = format!("{}/home", target_root());
    if let Ok(entries) = std::fs::read_dir(&home_dir) {
        for entry in entries.flatten() {
            let p = entry.path().join(".bash_history");
            if let Some(s) = p.to_str() {
                paths.push(s.to_string());
            }
        }
    }

    for path in paths {
        let content = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(_) => continue,
        };
        let stripped = path.strip_prefix(target_root()).unwrap_or(&path);
        let tail: Vec<&str> = content.lines().rev().take(30).collect();
        let tail_lines: Vec<String> = tail.into_iter().rev().map(String::from).collect();
        if tail_lines.is_empty() {
            sections.push(format!("=== {stripped} === (empty)"));
        } else {
            sections.push(format!("=== {stripped} ===\n{}", tail_lines.join("\n")));
        }
    }

    if sections.is_empty() {
        return "(no shell history files found)".into();
    }
    sections.join("\n")
}

/// Persistence and privilege-escalation surfaces the other sections miss.
///
/// Lists watched files and directory entries modified in the last 24 hours,
/// with their last few non-comment lines, and executable or setuid/setgid
/// files in temp dirs. Untouched files are omitted, so on a quiet host this
/// section is nearly empty and a fresh change stands out.
fn gather_persistence() -> String {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};
    use std::time::SystemTime;

    const RECENT_SECS: u64 = 24 * 3600;
    const TAIL_LINES: usize = 6;
    const MAX_LINE: usize = 160;
    const MAX_TEMP_FILES: usize = 20;

    let root = target_root();
    let now = SystemTime::now();
    let age_secs = |meta: &std::fs::Metadata| -> Option<u64> {
        meta.modified().ok().map(|m| now.duration_since(m).map(|d| d.as_secs()).unwrap_or(0))
    };
    let fmt_age = |secs: u64| -> String {
        match secs {
            s if s < 60 => format!("{s}s ago"),
            s if s < 3600 => format!("{}m ago", s / 60),
            s => format!("{}h ago", s / 3600),
        }
    };
    let tail_of = |path: &str| -> Vec<String> {
        let content = match std::fs::read(path) {
            Ok(b) => String::from_utf8_lossy(&b).into_owned(),
            Err(_) => return vec![],
        };
        let meaningful: Vec<&str> = content
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
            .collect();
        meaningful
            .iter()
            .rev()
            .take(TAIL_LINES)
            .rev()
            .map(|l| l.chars().take(MAX_LINE).collect())
            .collect()
    };

    // Watched single files and directories (entries listed one level deep).
    let mut files: Vec<String> = [
        "/etc/rc.local",
        "/etc/rc.common",
        "/etc/ld.so.preload",
        "/etc/profile",
        "/etc/bash.bashrc",
        "/etc/environment",
        "/etc/sudoers",
    ]
    .iter()
    .map(|p| p.to_string())
    .collect();
    let dirs = [
        "/etc/systemd/system",
        "/etc/systemd/system/multi-user.target.wants",
        "/etc/init.d",
        "/etc/profile.d",
        "/etc/pam.d",
        "/etc/sudoers.d",
        "/etc/cron.hourly",
        "/etc/cron.daily",
        "/etc/cron.weekly",
        "/etc/cron.monthly",
        "/etc/update-motd.d",
        "/etc/udev/rules.d",
        "/etc/ld.so.conf.d",
        "/usr/local/bin",
    ];
    let user_files = [
        ".bashrc",
        ".profile",
        ".bash_profile",
        ".bash_logout",
        ".shrc",
        ".zshrc",
        ".ssh/rc",
    ];
    let mut homes = vec!["/root".to_string()];
    if let Ok(entries) = std::fs::read_dir(format!("{root}/home")) {
        for e in entries.flatten() {
            homes.push(format!("/home/{}", e.file_name().to_string_lossy()));
        }
    }
    for home in &homes {
        for f in user_files {
            files.push(format!("{home}/{f}"));
        }
    }
    let mut dir_list: Vec<String> = dirs.iter().map(|d| d.to_string()).collect();
    for home in &homes {
        dir_list.push(format!("{home}/.config/systemd/user"));
    }
    for d in &dir_list {
        if let Ok(entries) = std::fs::read_dir(format!("{root}{d}")) {
            for e in entries.flatten() {
                files.push(format!("{d}/{}", e.file_name().to_string_lossy()));
            }
        }
    }

    let mut recent: Vec<(u64, String)> = Vec::new();
    for f in &files {
        let full = format!("{root}{f}");
        let meta = match std::fs::symlink_metadata(&full) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let age = match age_secs(&meta) {
            Some(a) if a <= RECENT_SECS => a,
            _ => continue,
        };
        let mut block = format!("{f} (modified {})", fmt_age(age));
        if meta.file_type().is_symlink() {
            if let Ok(target) = std::fs::read_link(&full) {
                block.push_str(&format!(" -> {}", target.display()));
            }
        } else if meta.is_file() {
            for l in tail_of(&full) {
                block.push_str(&format!("\n    {l}"));
            }
        }
        recent.push((age, block));
    }
    recent.sort_by_key(|(age, _)| *age);

    // Executable, setuid or setgid files in temp dirs (two levels deep).
    let mut temp_hits: Vec<(u64, String)> = Vec::new();
    let mut stack: Vec<(String, u8)> = ["/tmp", "/var/tmp", "/dev/shm"]
        .iter()
        .map(|d| (d.to_string(), 0))
        .collect();
    while let Some((dir, depth)) = stack.pop() {
        let entries = match std::fs::read_dir(format!("{root}{dir}")) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for e in entries.flatten() {
            let rel = format!("{dir}/{}", e.file_name().to_string_lossy());
            let meta = match e.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() {
                if depth < 1 {
                    stack.push((rel, depth + 1));
                }
                continue;
            }
            // Symlinks and sockets carry mode 777; only regular files count.
            if !meta.is_file() {
                continue;
            }
            let mode = meta.permissions().mode();
            let flags: Vec<&str> = [
                (mode & 0o4000 != 0, "setuid"),
                (mode & 0o2000 != 0, "setgid"),
                (mode & 0o111 != 0, "exec"),
            ]
            .iter()
            .filter(|(on, _)| *on)
            .map(|(_, n)| *n)
            .collect();
            if flags.is_empty() {
                continue;
            }
            let age = age_secs(&meta).unwrap_or(u64::MAX);
            temp_hits.push((
                age,
                format!(
                    "{rel} [{}] mode {:o} uid {} {} bytes, modified {}",
                    flags.join(","),
                    mode & 0o7777,
                    meta.uid(),
                    meta.len(),
                    fmt_age(age)
                ),
            ));
        }
    }
    temp_hits.sort_by_key(|(age, _)| *age);
    temp_hits.truncate(MAX_TEMP_FILES);

    let mut out = Vec::new();
    out.push("=== recently modified persistence files (24h) ===".to_string());
    if recent.is_empty() {
        out.push("(none)".into());
    } else {
        out.extend(recent.into_iter().map(|(_, b)| b));
    }
    out.push("=== executable or setuid files in temp dirs ===".to_string());
    if temp_hits.is_empty() {
        out.push("(none)".into());
    } else {
        out.extend(temp_hits.into_iter().map(|(_, b)| b));
    }
    out.join("\n")
}

/// Recent executions from the exec tracer log (infra/caldera/exec-tracer).
///
/// The log is tab-separated `<UTC time> <pidns inum> <uid> <argv>`, written
/// by an eBPF tracer outside this process. Keeps lines from this process's
/// own pid namespace (the target's, when running as a lab sidecar) from the
/// last EXEC_WINDOW_SECS, newest last. A missing log is reported in the
/// section rather than silently shown as "no executions".
fn gather_execs() -> String {
    use std::io::{Read, Seek, SeekFrom};
    use std::time::{SystemTime, UNIX_EPOCH};

    const EXEC_WINDOW_SECS: i64 = 60;
    const MAX_LINES: usize = 40;
    const MAX_ARGV: usize = 200;
    const TAIL_BYTES: u64 = 2 * 1024 * 1024;

    let path = std::env::var("CHITIN_EXEC_LOG").unwrap_or_else(|_| "/var/log/chitin/execs.tsv".into());
    let mut file = match std::fs::File::open(&path) {
        Ok(f) => f,
        Err(e) => return format!("(exec log unavailable: {path}: {e})"),
    };
    let own_ns = match std::fs::read_link("/proc/self/ns/pid") {
        Ok(p) => p
            .to_string_lossy()
            .trim_start_matches("pid:[")
            .trim_end_matches(']')
            .to_string(),
        Err(e) => return format!("(cannot read own pid namespace: {e})"),
    };
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(TAIL_BYTES);
    if file.seek(SeekFrom::Start(start)).is_err() {
        return format!("(exec log unreadable: {path})");
    }
    let mut buf = Vec::new();
    if file.read_to_end(&mut buf).is_err() {
        return format!("(exec log unreadable: {path})");
    }
    let text = String::from_utf8_lossy(&buf);
    let mut lines = text.lines();
    if start > 0 {
        lines.next(); // first line may be partial
    }

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let mut out: Vec<String> = Vec::new();
    for line in lines {
        let mut f = line.splitn(4, '\t');
        let (Some(ts), Some(ns), Some(uid), Some(argv)) = (f.next(), f.next(), f.next(), f.next()) else {
            continue;
        };
        if ns != own_ns {
            continue;
        }
        let Some(t) = parse_utc_seconds(ts) else { continue };
        let age = now - t;
        if !(0..=EXEC_WINDOW_SECS).contains(&age) {
            continue;
        }
        let argv: String = argv.trim().chars().take(MAX_ARGV).collect();
        if argv.is_empty() {
            continue; // tracer could not read argv (page not resident): no information
        }
        out.push(format!("{age}s ago uid={uid} {argv}"));
    }
    if out.len() > MAX_LINES {
        out.drain(..out.len() - MAX_LINES);
    }
    if out.is_empty() {
        return format!("(no executions in the last {EXEC_WINDOW_SECS}s)");
    }
    out.join("\n")
}

/// Seconds since the epoch for "YYYY-MM-DDTHH:MM:SS" in UTC.
fn parse_utc_seconds(ts: &str) -> Option<i64> {
    let (date, time) = ts.split_once('T')?;
    let mut d = date.splitn(3, '-').map(|p| p.parse::<i64>());
    let (y, m, day) = (d.next()?.ok()?, d.next()?.ok()?, d.next()?.ok()?);
    let mut t = time.splitn(3, ':').map(|p| p.parse::<i64>());
    let (hh, mm, ss) = (t.next()?.ok()?, t.next()?.ok()?, t.next()?.ok()?);
    // Days from civil (Howard Hinnant's algorithm).
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    Some(days * 86400 + hh * 3600 + mm * 60 + ss)
}

fn read_or_blank(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|_| "(unreadable or absent)".into())
}

fn run(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
        .unwrap_or_default()
}

fn now() -> String {
    run("date", &["--iso-8601=seconds"]).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::parse_utc_seconds;

    #[test]
    fn utc_seconds_match_calendar_timegm() {
        assert_eq!(parse_utc_seconds("1970-01-01T00:00:00"), Some(0));
        assert_eq!(parse_utc_seconds("2026-12-07T12:30:50"), Some(1796646650));
        assert_eq!(parse_utc_seconds("2000-02-29T23:59:59"), Some(951868799));
        assert_eq!(parse_utc_seconds("garbage"), None);
    }
}
