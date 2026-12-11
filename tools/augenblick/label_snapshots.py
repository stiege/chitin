# /// script
# requires-python = ">=3.11"
# ///
"""Label AUGENBLICK snapshots from evidence, and build the dataset.

Input: one or more run dirs from run_episodes.py. Output (under --out):
  snapshots.jsonl  one row per distinct snapshot state, with the
                   harness-filtered SystemState the model sees, labels,
                   attributed evidence lines (for audit) and a split
  stats.json       coverage numbers, including the sufficiency checks

Labelling is evidence-based, never "an attack was running":
  * harness lines (sandcat, the snapshot sidecar, its own ps) are removed
    from every state first, so their presence can't be a shortcut;
  * each section is reduced to normalised lines (no PIDs, CPU, ephemeral
    ports or "modified Ns ago" ages) and diffed against the episode's own
    baseline snapshots; added and removed lines are both evidence;
  * lines that also churn in idle episodes (cron firing, log noise) are
    background, not evidence;
  * each evidence line is attributed to the latest link (one agent runs
    links sequentially) decided at or before the snapshot where the line
    first appeared. Lines first seen after a cleanup link started carry
    after_cleanup=true.
A snapshot is malicious iff it shows evidence attributed to an attack
ability. Attack links that ran but left nothing visible are listed in
executed_invisible (Chitin blind spots), not labelled positive.

Usage:
  uv run tools/augenblick/label_snapshots.py training/augenblick/episodes/<run> [...]
"""

import argparse
import base64
import datetime as dt
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

CHITIN = Path(__file__).resolve().parents[2]
SECTIONS = ["processes", "network", "logins", "crontabs", "recent_logs",
            "users", "ssh_keys", "bash_history", "persistence", "execs", "packages"]
# Exec lines age out of the tracer window by design: only additions count.
ADDITIONS_ONLY = {"execs"}

HARNESS = re.compile(r"sandcat|/chitin/chitin snapshot|ps aux --no-headers|:8888\b")
# Exec lines that are test apparatus, not host activity: the snapshot sidecar's
# chown-back of its /out mount, the target entrypoint planting the scenario, and
# the tracer/agent themselves. Stripped from the rendered input and from exec
# evidence so the model never keys on scaffolding.
EXEC_HARNESS = re.compile(r"/out\b|entrypoint\.sh|chpasswd|PermitRootLogin|"
                          r"/root/\.ssh|/root/\.bash_history|ssh-keygen -A|/tmp/sandcat|/chitin/")
AGE = re.compile(r"\s*\(modified [^)]*\)|,? modified \d+[smh] ago")
EXEC_AGE = re.compile(r"^\d+s ago ")
SS_PIDFD = re.compile(r",?pid=\d+|,?fd=\d+")
DIGITS = re.compile(r"\d+")


# ---------------------------------------------------------------- states

def filter_state(state: dict) -> dict:
    """The model input: SystemState with harness lines removed."""
    out = dict(state)
    for sec in ("processes", "network", "persistence", "execs"):
        if sec not in state:
            continue
        drop = EXEC_HARNESS if sec == "execs" else HARNESS
        keep = HARNESS if sec == "execs" else None  # execs: also drop generic harness
        out[sec] = "\n".join(
            l for l in state.get(sec, "").splitlines()
            if not drop.search(l) and not (keep and keep.search(l))
        )
    return out


def norm_lines(state: dict) -> set[tuple[str, str]]:
    """Normalised (section, line) pairs used for diffing."""
    return set(norm_lines_ordered(state))


def norm_lines_ordered(state: dict) -> dict[tuple[str, str], None]:
    """norm_lines in capture order (first occurrence kept), for rendering:
    iterating a set of strings gives a different order in every process."""
    lines: dict[tuple[str, str], None] = {}
    for sec in SECTIONS:
        for raw in state.get(sec, "").splitlines():
            l = raw.rstrip()
            if not l.strip():
                continue
            if sec == "processes":
                parts = l.split(None, 4)
                if len(parts) < 5 or parts[0] == "USER":
                    continue
                l = f"{parts[0]} {parts[4]}"
            elif sec == "network":
                parts = l.split()
                if len(parts) < 6 or parts[0] == "Netid":
                    continue
                state_, local, peer = parts[1], parts[4], parts[5]
                proc = SS_PIDFD.sub("", " ".join(parts[6:]))
                if local.startswith("127.0.0.11:"):
                    local = "127.0.0.11:*"  # docker DNS, random port
                if state_ == "ESTAB":
                    local = local.rsplit(":", 1)[0] + ":*"  # ephemeral source port
                l = f"{parts[0]} {state_} {local} {peer} {proc}".strip()
            elif sec == "persistence":
                l = AGE.sub("", l)
            elif sec == "execs":
                l = EXEC_AGE.sub("", l.strip())
            elif sec == "logins" and l.startswith("wtmp begins"):
                continue
            lines[(sec, l.strip())] = None
    return lines


def coarse(line: tuple[str, str], hostname: str) -> tuple[str, str]:
    """Key for matching background churn across episodes."""
    return line[0], DIGITS.sub("0", line[1].replace(hostname, "HOST"))


QUOTES = re.compile(r"[\"'\\]")
SPACES = re.compile(r"\s+")


def squash(s: str) -> str:
    """Quote- and whitespace-insensitive form for matching argv to commands."""
    return SPACES.sub(" ", QUOTES.sub("", s)).strip()


def exec_match(line: str, links: list[dict]) -> list[dict]:
    """Links whose command contains this exec line's argv.

    Exec lines are 'uid=N <argv>'; the shell wrapper 'sh -c ' is dropped so
    both the wrapper and its children ('rm /tmp/x' inside 'sudo rm /tmp/x')
    match the link that ran them. Short argv (bare 'cat') matches nothing,
    to avoid spurious hits.
    """
    argv = line.split(" ", 1)[1] if line.startswith("uid=") and " " in line else line
    argv = squash(re.sub(r"^(/bin/)?(ba)?sh -c ", "", argv))
    if len(argv) < 8:
        return []
    return [l for l in links if l["cmd"] and argv in l["cmd"]]


def parse_ts(s: str) -> dt.datetime:
    if not s:
        return None
    if "T" in s:
        return dt.datetime.fromisoformat(s)
    return dt.datetime.strptime(s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)


# ---------------------------------------------------------------- episodes

def load_episode(d: Path):
    meta = json.loads((d / "meta.json").read_text())
    if meta.get("status") != "ok":
        return None
    snaps = [json.loads(l) for l in (d / "snapshots.jsonl").read_text().splitlines() if l.strip()]
    snaps.sort(key=lambda s: s["timestamp"])
    chain = []
    if (d / "operation.json").exists():
        for link in json.loads((d / "operation.json").read_text()).get("chain", []):
            chain.append({
                "ability_id": link["ability"]["ability_id"],
                "name": link["ability"]["name"],
                "technique_id": link["ability"]["technique_id"],
                "status": link["status"],
                "cleanup": bool(link.get("cleanup")),
                "decide": parse_ts(link.get("decide")),
                # collect = when the agent picked the link up and started it.
                # decide is only when Caldera queued it, up to a beacon
                # earlier, so attributing by decide blames the next link.
                "collect": parse_ts(link.get("collect")),
                "finish": parse_ts(link.get("finish")),
                "cmd": squash(base64.b64decode(link.get("command") or "").decode("utf-8", "replace")),
            })
    chain.sort(key=lambda l: (l["collect"] is None, l["collect"] or l["decide"]))
    return meta, snaps, chain


def background_set(episodes) -> set:
    """Coarse lines that change during idle episodes."""
    bg = set()
    for meta, snaps, _ in episodes:
        if meta["kind"] != "idle":
            continue
        op_start = parse_ts(meta["operation_start"])
        base = set().union(*(norm_lines(filter_state(s)) for s in snaps if parse_ts(s["timestamp"]) < op_start))
        for s in snaps:
            cur = norm_lines(filter_state(s))
            for line in cur ^ base:
                bg.add(coarse(line, meta["hostname"]))
    return bg


def label_episode(meta, snaps, chain, ability_info, background):
    host = meta["hostname"]
    op_start = parse_ts(meta["operation_start"])
    op_end = parse_ts(meta["operation_end"])
    filtered = [filter_state(s) for s in snaps]
    normed = [norm_lines(s) for s in filtered]
    base_idx = [i for i, s in enumerate(snaps) if parse_ts(s["timestamp"]) < op_start]
    if len(base_idx) < 3:
        raise ValueError(f"only {len(base_idx)} baseline snapshots")
    baseline = set().union(*(normed[i] for i in base_idx))
    # Removals are judged against the settled state at the end of baseline,
    # so startup transients (entrypoint's chpasswd) vanishing isn't evidence.
    settled = normed[base_idx[-1]]

    first_seen: dict[tuple, dt.datetime] = {}
    attribution: dict[tuple, dict] = {}
    ambiguous: set[tuple] = set()
    started = [l for l in chain if l["collect"]]  # never-collected links never ran
    rows = []
    prev_key = None
    prev_t = None
    for i, (snap, state, cur) in enumerate(zip(snaps, filtered, normed)):
        t = parse_ts(snap["timestamp"])
        phase = "baseline" if t < op_start else ("operation" if t <= op_end else "tail")
        evidence = []
        if phase != "baseline":
            diff = [("+", l) for l in cur - baseline] + [("-", l) for l in settled - cur
                                                          if l[0] not in ADDITIONS_ONLY]
            for sign, line in diff:
                if coarse(line, host) in background:
                    continue
                key = (sign, line)
                if key not in first_seen:
                    first_seen[key] = t
                    # Exec lines name their command: match by content first.
                    matched = exec_match(line[1], [l for l in started if l["collect"] <= t]) \
                        if line[0] == "execs" and sign == "+" else []
                    if len({l["ability_id"] for l in matched}) == 1:
                        attribution[key] = matched[-1]
                    else:
                        cause = None
                        for link in started:
                            if link["collect"] <= t:
                                cause = link
                        attribution[key] = cause
                        in_window = [l for l in started
                                     if l["collect"] <= t and (prev_t is None or l["collect"] > prev_t)]
                        if len({l["ability_id"] for l in in_window}) > 1:
                            ambiguous.add(key)
                cause = attribution[key]
                evidence.append({
                    "section": line[0], "change": sign, "line": line[1],
                    "ability_id": cause["ability_id"] if cause else None,
                    "after_cleanup": bool(cause and cause["cleanup"]),
                    "ambiguous": key in ambiguous,
                })
        prev_t = t

        visible: dict[str, dict] = {}
        for ev in evidence:
            aid = ev["ability_id"]
            if aid is None:
                continue
            info = ability_info.get(aid, {"tactics": ["unknown"], "benign": False})
            v = visible.setdefault(aid, {
                "ability_id": aid, "name": info.get("name"), "technique_id": info.get("technique_id"),
                "tactics": info["tactics"], "benign": info["benign"], "lines": 0, "after_cleanup": True,
            })
            v["lines"] += 1
            v["after_cleanup"] &= ev["after_cleanup"]
        attacks = [v for v in visible.values() if not v["benign"]]
        unattributed = sum(1 for ev in evidence if ev["ability_id"] is None)

        executed_before = {l["ability_id"] for l in started
                           if not l["cleanup"] and l["status"] in (0, 1) and l["finish"] and l["finish"] <= t}
        ever_visible = {a["ability_id"] for a in attribution.values() if a}
        invisible = sorted(a for a in executed_before
                           if a not in ever_visible and not ability_info.get(a, {}).get("benign"))

        # Dedup on normalised lines: raw states differ every poll (CPU%, file
        # ages) without anything meaningful changing.
        content_key = hashlib.sha1(json.dumps(sorted(cur)).encode()).hexdigest()
        if content_key == prev_key:
            rows[-1]["repeat"] += 1
            continue
        prev_key = content_key
        rows.append({
            "episode_id": meta["episode_id"], "kind": meta["kind"], "os": meta["os"],
            "hostname": host, "timestamp": snap["timestamp"], "phase": phase,
            "state": state,
            "label": {
                "malicious": bool(attacks),
                "benign_change": any(v["benign"] for v in visible.values()),
                "tactics": sorted({t for v in attacks for t in v["tactics"]}),
                "techniques": sorted({v["technique_id"] for v in attacks if v["technique_id"]}),
                "only_after_cleanup": bool(attacks) and all(v["after_cleanup"] for v in attacks),
                "unattributed_changes": unattributed,
                "ambiguous_evidence": sum(1 for ev in evidence if ev["ambiguous"]),
            },
            "visible": sorted(visible.values(), key=lambda v: v["ability_id"]),
            "executed_invisible": invisible,
            "evidence": evidence,
            "repeat": 1,
        })
    ever_visible = {a["ability_id"] for a in attribution.values() if a}
    final_invisible = sorted({l["ability_id"] for l in chain
                              if not l["cleanup"] and l["status"] in (0, 1)
                              and l["ability_id"] not in ever_visible
                              and not ability_info.get(l["ability_id"], {}).get("benign")})
    return rows, chain, final_invisible


# ---------------------------------------------------------------- main

def split_for(meta, holdout: set[str]) -> str:
    planned = {a["technique_id"] for a in meta["planned"]}
    if planned & holdout:
        return "test_ood"
    h = int(hashlib.sha1(meta["episode_id"].encode()).hexdigest(), 16) % 100
    return "val" if h < 15 else "train"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=CHITIN / "training" / "augenblick" / "dataset")
    ap.add_argument("--holdout-frac", type=float, default=0.15,
                    help="max fraction of episodes that may land in test_ood")
    ap.add_argument("--holdout-max", type=int, default=12, help="max held-out techniques")
    args = ap.parse_args()

    pool = json.loads((CHITIN / "training" / "augenblick" / "ability-pool.json").read_text())
    ability_info = {a["ability_id"]: {**a, "benign": False} for a in pool["attack"]}
    ability_info.update({a["ability_id"]: {**a, "benign": True} for a in pool["benign"]})

    episodes, skipped = [], Counter()
    for run in args.runs:
        for d in sorted(p for p in run.iterdir() if p.is_dir()):
            if not (d / "meta.json").exists():
                skipped["no meta"] += 1
                continue
            ep = load_episode(d)
            if ep is None:
                skipped["failed episode"] += 1
                continue
            episodes.append(ep)
    if not any(m["kind"] == "idle" for m, _, _ in episodes):
        sys.exit("no idle episodes: background churn can't be estimated, refusing to label")
    background = background_set(episodes)

    # Label everything first: held-out techniques are chosen from those that
    # actually left evidence, sized so test_ood stays under --holdout-frac of
    # episodes. (Hashing over the whole pool held out mostly invisible
    # techniques and, via 4-7 ability episodes, a third of all data.)
    labelled = []
    for meta, snaps, chain in episodes:
        try:
            labelled.append((meta, *label_episode(meta, snaps, chain, ability_info, background)))
        except ValueError as e:
            skipped[f"label error: {e}"] += 1
    visible_count = Counter(t for _, rows, _, _ in labelled for r in rows
                            if r["label"]["malicious"] for t in r["label"]["techniques"])
    planned_by_ep = [{a["technique_id"] for a in m["planned"]} for m, _, _, _ in labelled]
    # Rarest-planned first, so the episode budget buys the most techniques and
    # core ones (cron, account creation) stay in training.
    planned_freq = Counter(t for p in planned_by_ep for t in p)
    candidates = sorted((t for t, n in visible_count.items() if n >= 5),
                        key=lambda t: (planned_freq[t], hashlib.sha1(t.encode()).hexdigest()))
    holdout: set[str] = set()
    for t in candidates:
        trial = holdout | {t}
        frac = sum(1 for p in planned_by_ep if p & trial) / max(1, len(planned_by_ep))
        if frac <= args.holdout_frac:
            holdout = trial
        if len(holdout) >= args.holdout_max:
            break

    args.out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    per_tactic, per_technique = Counter(), Counter()
    link_outcomes = defaultdict(Counter)
    invisible_counts = Counter()
    with open(args.out / "snapshots.jsonl", "w") as f:
        for meta, rows, chain, final_invisible in labelled:
            split = split_for(meta, holdout)
            for l in chain:
                if not l["cleanup"]:
                    link_outcomes[l["ability_id"]][l["status"]] += 1
            for a in final_invisible:
                invisible_counts[a] += 1
            stats["episodes"] += 1
            stats[f"episodes_{meta['kind']}"] += 1
            for r in rows:
                r["split"] = split
                f.write(json.dumps(r) + "\n")
                lab = r["label"]
                stats["rows"] += 1
                stats[f"rows_{split}"] += 1
                if lab["malicious"]:
                    stats["rows_malicious"] += 1
                    if not lab["only_after_cleanup"]:
                        for t in lab["tactics"]:
                            per_tactic[t] += 1
                        for t in lab["techniques"]:
                            per_technique[t] += 1
                elif lab["benign_change"]:
                    stats["rows_benign_change"] += 1
                else:
                    stats["rows_quiet"] += 1
                if lab["unattributed_changes"]:
                    stats["rows_with_unattributed"] += 1
                if lab["ambiguous_evidence"]:
                    stats["rows_with_ambiguous"] += 1

    ability_success = {aid: {"ok": c[0], "error": c[1], "other": sum(v for k, v in c.items() if k not in (0, 1))}
                       for aid, c in link_outcomes.items()}
    out = {
        "counts": dict(stats),
        "skipped": dict(skipped),
        "malicious_rows_per_tactic": dict(per_tactic.most_common()),
        "techniques_with_evidence": len(per_technique),
        "malicious_rows_per_technique": dict(per_technique.most_common()),
        "holdout_techniques": sorted(holdout),
        "background_lines": len(background),
        "ability_link_outcomes": ability_success,
        "attack_abilities_executed_but_invisible": {k: v for k, v in invisible_counts.most_common()},
    }
    (args.out / "stats.json").write_text(json.dumps(out, indent=1))

    print(json.dumps({k: out[k] for k in ("counts", "skipped", "malicious_rows_per_tactic",
                                          "techniques_with_evidence", "background_lines")}, indent=1))


if __name__ == "__main__":
    main()
