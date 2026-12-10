# /// script
# requires-python = ">=3.11"
# dependencies = ["requests"]
# ///
"""Build the AUGENBLICK ability pool from the running Caldera server.

Writes training/augenblick/ability-pool.json with two lists:
  attack: Linux `sh` abilities safe to run on baelor's shared kernel, each
          with every ATT&CK tactic its technique belongs to (atomic files
          multi-tactic techniques under "multiple", which loses that).
  benign: the repo's benign admin abilities (tactic "benign").

Exclusions are listed with reasons in EXCLUDE_* below. Nothing is excluded
for being "too malicious": the lab network is internal, and the point is to
see real techniques. Abilities that fail at run time are dropped by the
labeller (only successful links count), not here.

With --outcomes (a stats.json from label_snapshots.py), each attack ability
gets a sampling weight from what actually happened in earlier episodes:
  0    tried >= 2 times, never succeeded (missing tools, no network)
  0.3  succeeds but never leaves anything Chitin can see (still useful as
       realistic "attack ran, nothing visible" negatives)
  1    otherwise, including abilities not tried yet
Several stats files can be given; their counts are summed.

Usage: uv run tools/augenblick/build_ability_pool.py [--outcomes stats.json ...]
"""

import argparse

import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import requests

CALDERA = "http://localhost:8888"
KEY = {"KEY": "chitin-red-api-key"}
OUT = Path(__file__).resolve().parents[2] / "training" / "augenblick" / "ability-pool.json"
ATTACK_JSON = "/usr/src/app/plugins/atomic/data/atomic-red-team/atomic_red_team/enterprise-attack.json"

# Techniques that can hurt the host or the run, whatever the container limits.
EXCLUDE_TECHNIQUES = {
    "T1529": "system shutdown/reboot",
    "T1499": "endpoint denial of service (fork bombs, resource exhaustion)",
    "T1496": "resource hijacking (miners pin CPU)",
    "T1561": "disk wipe",
    "T1547.006": "kernel module load (shared kernel)",
    "T1014": "rootkit (kernel)",
}
# Name patterns: other platforms, interactive tools that hang, and stockpile
# abilities that spawn extra Caldera agents (they break per-episode groups).
EXCLUDE_NAME = re.compile(
    r"freebsd|macos|darwin|esxi|windows|"
    r"54ndc47|manx|ragdoll|deadman|weak executable files",
    re.I,
)
# Commands that block on a terminal, or need Caldera facts the atomic
# planner will not have (unfilled #{...} placeholders).
EXCLUDE_COMMAND = re.compile(r"\b(vim|vi|nano|ee|less|more|top)\s|#\{", re.I)


def technique_tactics() -> dict[str, list[str]]:
    raw = subprocess.run(
        ["docker", "exec", "caldera", "cat", ATTACK_JSON],
        check=True, capture_output=True,
    ).stdout
    mapping: dict[str, set[str]] = defaultdict(set)
    for obj in json.loads(raw)["objects"]:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        tid = next(
            (r["external_id"] for r in obj.get("external_references", [])
             if r.get("source_name") == "mitre-attack"),
            None,
        )
        if tid:
            for phase in obj.get("kill_chain_phases", []):
                if phase.get("kill_chain_name") == "mitre-attack":
                    mapping[tid].add(phase["phase_name"])
    return {k: sorted(v) for k, v in mapping.items()}


def outcome_weights(stats_files: list[Path], downweight_invisible: bool) -> tuple[dict[str, float], dict[str, dict]]:
    ok, err, invisible = Counter(), Counter(), Counter()
    for f in stats_files:
        s = json.loads(f.read_text())
        for aid, o in s["ability_link_outcomes"].items():
            ok[aid] += o["ok"]
            err[aid] += o["error"] + o["other"]
        for aid, n in s["attack_abilities_executed_but_invisible"].items():
            invisible[aid] += n
    weights, observed = {}, {}
    for aid in set(ok) | set(err):
        tries = ok[aid] + err[aid]
        observed[aid] = {"ok": ok[aid], "failed": err[aid], "ran_invisible": invisible[aid]}
        if tries >= 2 and ok[aid] == 0:
            weights[aid] = 0.0
        elif downweight_invisible and ok[aid] and invisible[aid] >= ok[aid] + err[aid]:
            weights[aid] = 0.3
        else:
            weights[aid] = 1.0
    return weights, observed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outcomes", type=Path, nargs="*", default=[])
    ap.add_argument("--keep-invisible", action="store_true",
                    help="don't down-weight abilities that never left snapshot evidence: use for "
                         "exec-traced runs, where the tracer shows what snapshots missed")
    args = ap.parse_args()
    weights, observed = (outcome_weights(args.outcomes, not args.keep_invisible)
                         if args.outcomes else ({}, {}))

    resp = requests.post(f"{CALDERA}/api/rest", headers=KEY, json={"index": "abilities"}, timeout=60)
    resp.raise_for_status()
    abilities = resp.json()
    tactics_of = technique_tactics()

    attack, benign = [], []
    excluded: Counter[str] = Counter()
    for a in abilities:
        sh = next((e for e in a.get("executors", [])
                   if e.get("platform") == "linux" and e.get("name") == "sh"), None)
        if sh is None:
            continue
        command = sh.get("command") or ""
        entry = {
            "ability_id": a["ability_id"],
            "name": a["name"],
            "technique_id": a["technique_id"],
            "technique_name": a.get("technique_name", ""),
            "command": command,
        }
        if a["tactic"] == "benign":
            entry["tactics"] = ["benign"]
            benign.append(entry)
            continue
        base_tid = a["technique_id"].split(".")[0]
        if a["technique_id"] in EXCLUDE_TECHNIQUES or base_tid in EXCLUDE_TECHNIQUES:
            excluded["technique"] += 1
            continue
        if EXCLUDE_NAME.search(a["name"]):
            excluded["name"] += 1
            continue
        if EXCLUDE_COMMAND.search(command):
            excluded["command"] += 1
            continue
        tactics = tactics_of.get(a["technique_id"]) or tactics_of.get(base_tid)
        if not tactics:
            # Caldera's own label is the only source left; say so in the pool.
            tactics = [a["tactic"]]
            entry["tactics_source"] = "caldera"
        entry["tactics"] = tactics
        entry["weight"] = weights.get(a["ability_id"], 1.0)
        if a["ability_id"] in observed:
            entry["observed"] = observed[a["ability_id"]]
        attack.append(entry)

    if not benign:
        sys.exit("no benign abilities loaded: is infra/caldera/abilities/chitin-benign mounted?")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"attack": attack, "benign": benign}, indent=1))

    per_tactic = Counter(t for e in attack if e["weight"] > 0 for t in e["tactics"])
    print(f"attack abilities: {len(attack)}  benign: {len(benign)}  excluded: {dict(excluded)}")
    if weights:
        w = Counter(e["weight"] for e in attack)
        print(f"weights from outcomes: {dict(w)}  (tried: {sum(1 for e in attack if 'observed' in e)})")
    print(f"distinct techniques: {len({e['technique_id'] for e in attack})}")
    for t, n in per_tactic.most_common():
        print(f"  {t:24s}{n}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
