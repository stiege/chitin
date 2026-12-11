# /// script
# requires-python = ">=3.11"
# ///
"""Build an AUGENBLICK dataset with host briefings (briefing.py) from a delta dataset.

Every source row is kept unchanged (no briefing), so the model still works on
a host nobody has briefed. On top, briefed variants:

  benign sources (lab benign states, real-host negatives)
    matched        routine activity injected; the briefing explains it      target 0
    unexplained    same activity; no briefing, or one about other things    --unexplained-target
    strict         same activity; a strict briefing says it's out of
                   character for this host                                  --strict-target
    disguised      an attack dressed as the activity (reverse shell inside
                   the agent's shell wrapper, pam_exec among upgraded PAM
                   files, curl|sh cron beside the backup job); the briefing
                   explains the routine activity                            target 1
    unevidenced    (activities whose capture records evidence: package
                   upgrades) the briefing explains the activity, but the
                   evidence is missing: PAM files rewritten with no package
                   transaction, or one with no PAM package in it; a share
                   (--unevidenced-share) of that activity's matched rows     --unexplained-target
    quiet          no injection; any briefing                               target 0
  malicious sources
    attack         the lab attack unchanged, under a briefing (sometimes
                   with the briefed activity injected beside it)            original targets

So the briefing moves p in both directions: it explains specific routine
behaviour (sensitivity down for that, and only that) and a strict one marks
routine-looking behaviour as out of character (sensitivity up). Disguised
attacks keep it from becoming a free pass.

The targets for unexplained and strict are a choice, not ground truth: they
say how much an unexplained or out-of-character change should alert. Both are
CLI parameters, and the default unexplained target is above the watch
threshold (0.9) so an unbriefed host still escalates them.

Splits follow the source rows. Train and val use the activities outside
briefing.HELD_OUT; test_ood (held-out ATT&CK techniques) also gets the
held-out activities, to see whether the model reads the briefing or memorises
the activities. Synthetic rows get only the malicious question (target as
above): one random trained wording in train, all four in val/test. inputs.jsonl
records variant and activity for per-variant evaluation.

Usage:
  uv run tools/augenblick/build_briefing_dataset.py --src training/augenblick/dataset-delta-rh \
      --out training/augenblick/dataset-brief
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from briefing import ACTIVITIES, HELD_OUT, compose, inject, with_briefing  # noqa: E402
from build_delta_dataset import HOLDOUT_WORDING, benign_questions  # noqa: E402
from build_questions import WORDINGS  # noqa: E402
from delta import neutralise  # noqa: E402

BENIGN_MIX = {"matched": 0.35, "unexplained": 0.2, "strict": 0.1, "disguised": 0.2, "quiet": 0.15}


def malicious_questions(sid: str, split: str, target: float, rng: random.Random, n_train: int) -> list[dict]:
    base = {"snapshot_id": sid, "split": split, "repeat": 0, "primitive": "noul", "question_key": "malicious"}
    if split == "train":
        ws = [rng.choice([i for i in range(len(WORDINGS["malicious"])) if i != HOLDOUT_WORDING]) for _ in range(n_train)]
    else:
        ws = range(len(WORDINGS["malicious"]))
    return [{**base, "wording": i, "question": WORDINGS["malicious"][i], "target": target} for i in ws]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variants", type=int, default=2, help="briefed variants per benign source row")
    ap.add_argument("--attack-briefed", type=float, default=0.6, help="share of malicious rows given a briefed copy")
    ap.add_argument("--unexplained-target", type=float, default=0.92)
    ap.add_argument("--strict-target", type=float, default=0.97)
    ap.add_argument("--unevidenced-share", type=float, default=0.4,
                    help="share of matched rows, for activities with evidence, that drop the evidence")
    ap.add_argument("--synthetic-questions", type=int, default=2, help="malicious wordings per synthetic train row")
    ap.add_argument("--tactic-negatives", type=int, default=2)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    labels: dict[str, float] = {}
    rows_by_sid: dict[str, list[str]] = defaultdict(list)
    for line in open(args.src / "questions.jsonl"):
        q = json.loads(line)
        rows_by_sid[q["snapshot_id"]].append(line)
        if q["question_key"] == "malicious":
            labels[q["snapshot_id"]] = float(q["target"])

    args.out.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    new_q: list[dict] = []
    with open(args.out / "inputs.jsonl", "w") as fin, open(args.out / "questions.jsonl", "w") as fq:
        for line in open(args.src / "inputs.jsonl"):
            src = json.loads(line)
            sid, split, text = src["snapshot_id"], src["split"], src["input"]
            fin.write(line)
            for qline in rows_by_sid[sid]:
                fq.write(qline)
            if sid not in labels:
                continue
            acts = [a for n, a in ACTIVITIES.items() if split == "test_ood" or n not in HELD_OUT]

            def emit(variant, act, briefing, body, target=None, copy_from=None, k=0):
                nsid = hashlib.sha1(f"brief|{sid}|{variant}|{k}".encode()).hexdigest()[:16]
                fin.write(json.dumps({"snapshot_id": nsid, "split": split, "variant": variant,
                                      "activity": act.name if act else None,
                                      "input": neutralise(with_briefing(body, briefing))}) + "\n")
                if copy_from:
                    for qline in rows_by_sid[copy_from]:
                        q = json.loads(qline)
                        fq.write(json.dumps({**q, "snapshot_id": nsid}) + "\n")
                elif target == 0.0 and split == "train":
                    new_q.extend(benign_questions(nsid, rng, args.tactic_negatives))
                else:
                    new_q.extend(malicious_questions(nsid, split, target, rng, args.synthetic_questions))
                stats[f"{split}_{variant}"] += 1

            if labels[sid] > 0.5:
                if rng.random() < args.attack_briefed:
                    explained = [(a, a.params(rng)) for a in rng.sample(acts, k=rng.randint(1, 2))]
                    body = text
                    if rng.random() < 0.5:
                        a, p = explained[0]
                        body = inject(text, a.lines(p, rng))
                    emit("attack", None, compose(rng, explained), body, copy_from=sid)
                continue

            for k in range(args.variants):
                variant = rng.choices(list(BENIGN_MIX), weights=list(BENIGN_MIX.values()))[0]
                act = rng.choice(acts)
                p = act.params(rng)
                others = [(a, a.params(rng)) for a in rng.sample([a for a in acts if a is not act], k=rng.randint(0, 2))]
                if variant == "matched" and act.unevidenced and rng.random() < args.unevidenced_share:
                    emit("unevidenced", act, compose(rng, [(act, p)] + others), inject(text, act.unevidenced(p, rng)),
                         args.unexplained_target, k=k)
                elif variant == "matched":
                    emit(variant, act, compose(rng, [(act, p)] + others), inject(text, act.lines(p, rng)), 0.0, k=k)
                elif variant == "unexplained":
                    briefing = compose(rng, others) if others and rng.random() < 0.6 else None
                    emit(variant, act, briefing, inject(text, act.lines(p, rng)), args.unexplained_target, k=k)
                elif variant == "strict":
                    emit(variant, act, compose(rng, [], strict=True), inject(text, act.lines(p, rng)),
                         args.strict_target, k=k)
                elif variant == "disguised":
                    body = inject(text, act.lines(p, rng)) if not act.disguise_complete and rng.random() < 0.5 else text
                    emit(variant, act, compose(rng, [(act, p)] + others), inject(body, act.disguise(p, rng)), 1.0, k=k)
                else:
                    strict = rng.random() < 0.3
                    emit(variant, None, compose(rng, [] if strict else [(act, p)] + others, strict=strict), text, 0.0, k=k)

        for q in new_q:
            fq.write(json.dumps(q) + "\n")
    stats["synthetic_questions"] = len(new_q)
    summary = {"src": str(args.src), "unexplained_target": args.unexplained_target,
               "strict_target": args.strict_target, "held_out_activities": sorted(HELD_OUT),
               **dict(sorted(stats.items()))}
    (args.out / "stats.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
