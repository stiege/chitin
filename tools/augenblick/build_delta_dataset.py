# /// script
# requires-python = ">=3.11"
# ///
"""Build an AUGENBLICK dataset whose inputs are delta renders (delta.py).

Reads a labelled dataset (snapshots.jsonl + questions.jsonl from
label_snapshots.py / build_questions.py) and writes a new dataset dir with
the same snapshot ids, splits and question targets, but:

  * inputs are DeltaTracker renders: each episode's baseline-phase snapshots
    are the learning window; later lines are never absorbed (episodes last
    minutes, and the real-host absorb window is hours)
  * no execs section (real hosts run no exec tracer), and attack snapshots
    whose only visible evidence was in execs, or was a removed process
    (removals in rolling sections are not rendered), are dropped with all
    their questions: the attack ran but nothing of it is in the input
  * with --neutralise, attack-tool names (Atomic Red Team paths, ATT&CK ids,
    "evil", "caldera") are rewritten to neutral ones in every split
  * with --realhost-negatives HOST..., real-host captures (realhost/<host>.jsonl,
    no attacks) are rendered exactly as score_realhost.py --delta does and
    added to train as benign: the lab has almost no benign novelty (backups,
    transcodes, new TLS peers), and v2 flagged most of it. Distinct deltas
    only (the Time line ignored), evenly thinned to --realhost-max per host.
    Hosts named here are seen in training: score a different host for the
    held-out false-positive rate.

Usage:
  uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset \
      --out training/augenblick/dataset-delta --neutralise
  uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset \
      --out training/augenblick/dataset-delta-rh --neutralise --realhost-negatives archlinux
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from build_questions import NONE_TACTIC, SPECIALISTS, TACTICS, WORDINGS  # noqa: E402
from delta import PINNED, WINDOWED, DeltaTracker, neutralise, parse_ts  # noqa: E402

REALHOST = Path(__file__).resolve().parents[2] / "training" / "augenblick" / "realhost"
HOLDOUT_WORDING = 3  # build_questions.py default: never used in train


def realhost_negatives(host: str, warmup_h: float, absorb_h: float, cap: int) -> list[tuple[str, str]]:
    """(snapshot_id, delta text) for distinct post-warm-up deltas of one capture."""
    tracker = DeltaTracker(absorb_seconds=absorb_h * 3600)
    t0, seen, out = None, set(), []
    for raw in open(REALHOST / f"{host}.jsonl"):
        s = json.loads(raw)
        now = parse_ts(s["timestamp"])
        t0 = t0 or now
        warm = (now - t0).total_seconds() < warmup_h * 3600
        text, _ = tracker.step(s, learning=warm)
        if warm:
            continue
        body = "\n".join(l for l in text.split("\n") if not l.startswith("Time: "))
        if body in seen:
            continue
        seen.add(body)
        out.append((hashlib.sha1(f"realhost|{host}|{s['timestamp']}".encode()).hexdigest()[:16], text))
    if len(out) > cap:
        step = len(out) / cap
        out = [out[int(i * step)] for i in range(cap)]
    return out


def benign_questions(sid: str, rng: random.Random, tactic_negatives: int) -> list[dict]:
    """The questions build_questions.py emits for a train snapshot with no malicious activity."""
    def w(key):
        return rng.choice([i for i in range(len(WORDINGS[key])) if i != HOLDOUT_WORDING])
    base = {"snapshot_id": sid, "split": "train", "repeat": 0}
    qs = []
    i = w("malicious")
    qs.append({**base, "primitive": "noul", "question_key": "malicious", "wording": i,
               "question": WORDINGS["malicious"][i], "target": 0.0})
    for t in rng.sample(list(TACTICS), k=tactic_negatives):
        i = w("tactic_present")
        qs.append({**base, "primitive": "noul", "question_key": f"tactic_present:{t}", "wording": i,
                   "question": WORDINGS["tactic_present"][i].format(tactic=TACTICS[t]), "target": 0.0})
    choice_tactics = [TACTICS[t] for t in TACTICS] + [NONE_TACTIC]
    i = w("primary_tactic")
    qs.append({**base, "primitive": "choice", "question_key": "primary_tactic", "wording": i,
               "question": WORDINGS["primary_tactic"][i], "target": [0.0] * len(TACTICS) + [1.0],
               "options": choice_tactics})
    i = w("specialist")
    qs.append({**base, "primitive": "choice", "question_key": "specialist", "wording": i,
               "question": WORDINGS["specialist"][i], "target": [1.0] + [0.0] * (len(SPECIALISTS) - 1),
               "options": SPECIALISTS})
    return qs


def visible(evidence: list[dict]) -> bool:
    """Is any evidence line rendered in the delta input?"""
    return any(e["section"] != "execs" and
               (e["change"] == "+" or (e["section"] in PINNED and e["section"] not in WINDOWED))
               for e in evidence)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--neutralise", action="store_true")
    ap.add_argument("--realhost-negatives", nargs="*", default=[], metavar="HOST")
    ap.add_argument("--realhost-max", type=int, default=600, help="benign deltas per host")
    ap.add_argument("--realhost-repeat", type=int, default=8,
                    help="question sets per real-host delta: a host gives few distinct deltas "
                         "(archlinux: 77) against ~8k lab train snapshots")
    ap.add_argument("--warmup-hours", type=float, default=12)
    ap.add_argument("--absorb-hours", type=float, default=6)
    ap.add_argument("--tactic-negatives", type=int, default=2)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    episodes = defaultdict(list)
    for line in open(args.src / "snapshots.jsonl"):
        r = json.loads(line)
        episodes[r["episode_id"]].append(r)

    args.out.mkdir(parents=True, exist_ok=True)
    keep, stats = set(), Counter()
    with open(args.out / "inputs.jsonl", "w") as fin:
        for eid, rows in episodes.items():
            rows.sort(key=lambda r: r["timestamp"])
            tracker = DeltaTracker(absorb_seconds=float("inf"))
            for r in rows:
                text, _ = tracker.step(r["state"], learning=r["phase"] == "baseline")
                sid = hashlib.sha1(f"{r['episode_id']}|{r['timestamp']}".encode()).hexdigest()[:16]
                if r["label"]["malicious"] and not visible(r["evidence"]):
                    stats[f"dropped_invisible_{r['split']}"] += 1
                    continue
                if args.neutralise:
                    text = neutralise(text)
                fin.write(json.dumps({"snapshot_id": sid, "split": r["split"], "input": text}) + "\n")
                keep.add(sid)
                stats[f"kept_{r['split']}_{'malicious' if r['label']['malicious'] else 'benign'}"] += 1
        extra_q = []
        for host in args.realhost_negatives:
            negs = realhost_negatives(host, args.warmup_hours, args.absorb_hours, args.realhost_max)
            for sid, text in negs:
                if args.neutralise:
                    text = neutralise(text)
                fin.write(json.dumps({"snapshot_id": sid, "split": "train", "input": text}) + "\n")
                for _ in range(args.realhost_repeat):  # fresh wordings and tactic negatives each time
                    extra_q += benign_questions(sid, rng, args.tactic_negatives)
            stats[f"realhost_train_benign_{host}"] = len(negs)

    n_q = 0
    with open(args.out / "questions.jsonl", "w") as fq:
        for line in open(args.src / "questions.jsonl"):
            if json.loads(line)["snapshot_id"] in keep:
                fq.write(line)
                n_q += 1
        for q in extra_q:
            fq.write(json.dumps(q) + "\n")
            n_q += 1
    stats["questions"] = n_q
    summary = {"src": str(args.src), "neutralise": args.neutralise,
               "realhost_negatives": args.realhost_negatives, **dict(sorted(stats.items()))}
    (args.out / "stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
