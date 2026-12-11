# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13", "scikit-learn"]
# ///
"""Per-variant assessment of a model on a briefing dataset (build_briefing_dataset.py).

For val and test_ood snapshots, p = mean p(malicious) over the 4 wordings with
the model's fitted temperature (as watch.py scores). Reported per split and
variant (original = the unbriefed source rows):

  n, mean target, mean p, share flagged at --threshold

and the comparisons that say whether the briefing is used the right way:

  original_auroc        malicious vs benign, no briefing: must not regress
  attack_vs_benign      briefed attacks vs matched + quiet: briefing is no free pass
  disguised_vs_matched  attack dressed as the briefed activity vs the activity itself
  unexplained_vs_matched  same activity, explained or not: does the briefing move p
  strict_vs_matched     out of character vs explained
  unevidenced_vs_matched  briefed activity with its evidence missing (a PAM
                        rewrite and no package transaction) vs with it

test_ood also holds the held-out activity (containers), reported separately as
<variant>:containers. Package upgrades are also reported on their own, as
<variant>:package_upgrade (their rows still count in the overall variants).

Usage:
  uv run tools/augenblick/eval_briefing.py --name v3drh-qwen2.5-3b --dataset training/augenblick/dataset-brief --device mps
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from briefing import HELD_OUT  # noqa: E402

PER_ACTIVITY = {"package_upgrade"}
from build_questions import WORDINGS  # noqa: E402
from eval_scorer import LogprobScorer, softmax  # noqa: E402

CHITIN = Path(__file__).resolve().parents[2]
AUG = CHITIN / "training" / "augenblick"


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), pos + neg))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="eval name: adapter and temperature")
    ap.add_argument("--dataset", type=Path, default=AUG / "dataset-brief")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--per-group", type=int, default=150, help="snapshots per split x variant (0 = all)")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--out", type=Path, help="default probe/<name>.brief-eval.json")
    args = ap.parse_args()

    ev = json.loads((AUG / "eval" / f"{args.name}.json").read_text())
    temp = ev["temperatures"]["noul"]
    target = {}
    for line in open(args.dataset / "questions.jsonl"):
        q = json.loads(line)
        if q["question_key"] == "malicious" and q["split"] in ("val", "test_ood"):
            target[q["snapshot_id"]] = float(q["target"])
    groups = defaultdict(list)
    for line in open(args.dataset / "inputs.jsonl"):
        r = json.loads(line)
        if r["snapshot_id"] not in target:
            continue
        v = r.get("variant") or "original"
        if r.get("activity") in HELD_OUT:
            v += ":" + r["activity"]
        groups[(r["split"], v)].append((r["snapshot_id"], r["input"]))
        if r.get("activity") in PER_ACTIVITY:  # also scored on its own
            groups[(r["split"], f"{v}:{r['activity']}")].append((r["snapshot_id"], r["input"]))
    rng = random.Random(args.seed)
    for k, rows in groups.items():
        if args.per_group and len(rows) > args.per_group:
            groups[k] = rng.sample(rows, args.per_group)

    scorer = LogprobScorer(args.model, args.batch_size, str(CHITIN / ev["adapter"]), args.device)
    qs = [{"primitive": "noul", "question": w, "question_key": "malicious"} for w in WORDINGS["malicious"]]
    keys = sorted(groups)
    flat = [(k, sid, text) for k in keys for sid, text in groups[k]]
    logits = scorer.logits([(text, q) for _, _, text in flat for q in qs])
    n = len(qs)
    p = defaultdict(list)  # (split, variant) -> [(p, target)]
    for i, (k, sid, _) in enumerate(flat):
        pm = float(np.mean([softmax(z, temp)[1] for z in logits[i * n:(i + 1) * n]]))
        p[k].append((pm, target[sid]))

    res = {"name": args.name, "dataset": str(args.dataset), "threshold": args.threshold, "variants": {}, "compare": {}}
    for split in ("val", "test_ood"):
        res["variants"][split] = {}
        for (s, v), rows in sorted(p.items()):
            if s != split:
                continue
            ps = np.array([x for x, _ in rows])
            res["variants"][split][v] = {"n": len(rows), "target_mean": round(float(np.mean([t for _, t in rows])), 3),
                                         "p_mean": round(float(ps.mean()), 3),
                                         "flagged": round(float((ps >= args.threshold).mean()), 3)}

        def ps(v, label=None):
            return [x for x, t in p.get((split, v), []) if label is None or (t > 0.5) == label]
        cmp = {
            "original_auroc": auroc(ps("original", True), ps("original", False)),
            "attack_vs_benign": auroc(ps("attack"), ps("matched") + ps("quiet")),
            "disguised_vs_matched": auroc(ps("disguised"), ps("matched")),
            "unexplained_vs_matched": auroc(ps("unexplained"), ps("matched")),
            "strict_vs_matched": auroc(ps("strict"), ps("matched")),
        }
        cmp["unevidenced_vs_matched"] = auroc(ps("unevidenced"), ps("matched"))
        for a in sorted(PER_ACTIVITY):
            cmp[f"disguised_vs_matched:{a}"] = auroc(ps(f"disguised:{a}"), ps(f"matched:{a}"))
            cmp[f"unevidenced_vs_matched:{a}"] = auroc(ps(f"unevidenced:{a}"), ps(f"matched:{a}"))
        if split == "test_ood":
            for a in sorted(HELD_OUT):
                cmp[f"disguised_vs_matched:{a}"] = auroc(ps(f"disguised:{a}"), ps(f"matched:{a}"))
                cmp[f"unexplained_vs_matched:{a}"] = auroc(ps(f"unexplained:{a}"), ps(f"matched:{a}"))
        res["compare"][split] = {k: (round(v, 3) if v is not None else None) for k, v in cmp.items()}

    out = args.out or AUG / "probe" / f"{args.name}.brief-eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
