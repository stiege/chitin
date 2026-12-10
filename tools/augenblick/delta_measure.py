# /// script
# requires-python = ">=3.11"
# dependencies = ["transformers>=4.45"]
# ///
"""Measure delta inputs on real-host captures: what is new against the host's own normal.

Real hosts render to 3.6k (archlinux) to 5.7k (baelor) tokens even after
`chitin compact`, against a lab training p95 of 1680, and v1c scores every
archlinux state ~0.8 malicious. The proposed input instead shows only what
changed against the host's own baseline, which is also how evidence labels
are defined (label_snapshots.py diffs each episode against its own baseline).

Baseline, per section, on normalised lines (label_snapshots.norm_lines, then
digits masked as in its coarse()):
  pinned    crontabs, users, ssh_keys, persistence: the set seen during the
            warm-up window. Never absorbs: every later addition or removal is
            shown for as long as it lasts, so a planted cron job can't age
            into normal.
  rolling   processes, network, logins, recent_logs, bash_history, execs:
            a line is known once it was first seen >= --absorb-hours ago.
            Only additions are shown (removals here are routine churn).

Delta input: the novel lines per section in full, plus one summary line per
section ("312 known lines unchanged"). No model is run; this measures size
and which lines stay "new" in normal use (the false-positive candidates).

Writes training/augenblick/realhost/<host>.delta.json and prints it.

Usage:
  uv run tools/augenblick/delta_measure.py --host archlinux
  uv run tools/augenblick/delta_measure.py --host baelor --warmup-hours 12 --absorb-hours 6
"""

import argparse
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from label_snapshots import DIGITS, filter_state, norm_lines  # noqa: E402

CHITIN = Path(__file__).resolve().parents[2]
REALHOST = CHITIN / "training" / "augenblick" / "realhost"
PINNED = ["crontabs", "users", "ssh_keys", "persistence"]
ROLLING = ["processes", "network", "logins", "recent_logs", "bash_history", "execs"]


def ts(s: str) -> dt.datetime:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def key(line: str, hostname: str) -> str:
    return DIGITS.sub("0", line.replace(hostname, "HOST"))


def render_delta(state: dict, novel: dict, removed: dict, known: Counter) -> str:
    out = [f"Host: {state['hostname']}", f"Time: {state['timestamp']}", ""]
    for sec in PINNED + ROLLING:
        add, rem = novel.get(sec, []), removed.get(sec, [])
        out.append(f"--- {sec} ---")
        out.append(f"({known[sec]} known lines unchanged)")
        out += [f"+ {l}" for l in add] + [f"- {l}" for l in rem]
        out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="reads realhost/<host>.jsonl (raw capture)")
    ap.add_argument("--warmup-hours", type=float, default=12)
    ap.add_argument("--absorb-hours", type=float, default=6)
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--examples", type=int, default=3, help="delta renders saved for inspection")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    first_seen: dict[tuple[str, str], dt.datetime] = {}
    pinned_base: dict[str, dict[str, str]] = defaultdict(dict)  # sec -> key -> line
    t0 = None
    rows, still_new = [], Counter()
    examples = []
    for raw in open(REALHOST / f"{args.host}.jsonl"):
        state = filter_state(json.loads(raw))
        now = ts(state["timestamp"])
        t0 = t0 or now
        host = state["hostname"]
        cur: dict[str, dict[str, str]] = defaultdict(dict)
        for sec, line in norm_lines(state):
            cur[sec][key(line, host)] = line
        warm = (now - t0).total_seconds() < args.warmup_hours * 3600
        novel, removed, known = defaultdict(list), defaultdict(list), Counter()
        for sec in PINNED + ROLLING:
            for k, line in cur[sec].items():
                fs = first_seen.setdefault((sec, k), now)
                if sec in PINNED:
                    if warm:
                        pinned_base[sec][k] = line
                    if k in pinned_base[sec]:
                        known[sec] += 1
                    else:
                        novel[sec].append(line)
                elif (now - fs).total_seconds() >= args.absorb_hours * 3600 or warm:
                    known[sec] += 1
                else:
                    novel[sec].append(line)
            if sec in PINNED and not warm:
                removed[sec] = [l for k, l in pinned_base[sec].items() if k not in cur[sec]]
        if warm:
            continue
        text = render_delta(state, novel, removed, known)
        n_tok = len(tok.encode(text))
        n_novel = {s: len(v) + len(removed.get(s, [])) for s, v in novel.items() if v or removed.get(s)}
        for sec, lines in novel.items():
            for l in lines:
                still_new[(sec, l[:160])] += 1
        rows.append({"timestamp": state["timestamp"], "tokens": n_tok, "novel": n_novel})
        if len(examples) < args.examples and sum(n_novel.values()) > 0:
            examples.append(text)

    if not rows:
        raise SystemExit("capture shorter than the warm-up window")
    toks = np.array([r["tokens"] for r in rows])
    per_sec = defaultdict(list)
    for r in rows:
        for sec in PINNED + ROLLING:
            per_sec[sec].append(r["novel"].get(sec, 0))
    summary = {
        "host": args.host, "warmup_hours": args.warmup_hours, "absorb_hours": args.absorb_hours,
        "states_after_warmup": len(rows),
        "tokens": {"p50": int(np.median(toks)), "p95": int(np.percentile(toks, 95)), "max": int(toks.max()),
                   "lab_train_p95": 1680},
        "novel_lines_per_state": {s: {"mean": round(float(np.mean(v)), 1), "max": int(max(v))}
                                  for s, v in per_sec.items()},
        "states_with_pinned_change": int(sum(any(r["novel"].get(s) for s in PINNED) for r in rows)),
        # Lines that stay "new" in many states: what a model would see over and
        # over on a quiet host. The false-positive candidates.
        "most_persistent_novel": [{"section": s, "line": l, "states": n}
                                  for (s, l), n in still_new.most_common(25)],
    }
    out = REALHOST / f"{args.host}.delta.json"
    out.write_text(json.dumps(summary, indent=1))
    (REALHOST / f"{args.host}.delta-examples.txt").write_text("\n\n=========\n\n".join(examples))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
