# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13", "scikit-learn"]
# ///
"""Does a model use a host briefing? Re-score with and without one, no training.

A briefing is a trusted description of the host (its role, what normally
happens on it, what would be out of character), written by the operator or by
Claude from past verdicts, never from host data. It goes above the delta:

  --- Host Briefing (from the operator) ---
  <text>

  Host: ...

Scored for every briefing in BRIEFINGS:
  lab      val + test_ood delta states from the model's dataset: AUROC and mean
           p(malicious) by label. A briefing that describes none of these lab
           hosts should change nothing.
  groups   alert groups from a watch.py db (--groups): p per group, so the
           workstation briefing can be seen to move (or not) the groups it
           explains.

p is the mean over the 4 malicious wordings with the eval's temperature, as in
watch.py. v3 never saw a briefing in training; this measures the baseline
before building briefing training data.

Usage:
  uv run tools/augenblick/probe_briefing.py --name v3drh-qwen2.5-3b --groups training/augenblick/watch/replay.db --device mps
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from build_questions import WORDINGS  # noqa: E402
from delta import neutralise  # noqa: E402
from eval_scorer import LogprobScorer, softmax  # noqa: E402

CHITIN = Path(__file__).resolve().parents[2]
AUG = CHITIN / "training" / "augenblick"

BRIEFINGS = {
    "none": None,
    "workstation": (
        "Developer workstation (Ubuntu), one owner. The owner runs Claude Code, an AI coding\n"
        "agent, all day: each of its shell commands is a `/bin/bash -c source ~/.claude/shell-snapshots/... &&\n"
        "eval '<command>'` process, often long, with LD_LIBRARY_PATH handling. Development tools (uv,\n"
        "cargo, docker, kubectl, helm, tofu, ssh to the owner's other hosts) start and stop constantly.\n"
        "Packages are upgraded with apt, which rewrites files under /etc (including /etc/pam.d) and\n"
        "restarts services. Out of character: new users or SSH keys, cron jobs or services the owner\n"
        "did not install, outbound connections to unknown hosts from system accounts."),
    "irrelevant": (
        "Media server. Runs Jellyfin and reads its libraries over NFS; library scans run nightly and\n"
        "transcodes use the GPU. Nobody logs in interactively except for upgrades."),
    "strict": (
        "Hardened internet-facing web server: nginx and postgres only. Nobody logs in interactively.\n"
        "Any shell, any new process outside nginx/postgres, any new listening port or outbound\n"
        "connection is out of character and should be treated as suspicious."),
}


def with_briefing(text: str, briefing: str | None) -> str:
    if briefing is None:
        return text
    return f"--- Host Briefing (from the operator) ---\n{briefing}\n\n{text}"


def lab_states(dataset: Path, limit: int) -> list[tuple[str, str, float]]:
    labels = {}
    for line in open(dataset / "questions.jsonl"):
        q = json.loads(line)
        if q["question_key"] == "malicious" and q["wording"] == 0 and q["split"] in ("val", "test_ood"):
            labels[q["snapshot_id"]] = (q["split"], float(q["target"]))
    out = []
    for line in open(dataset / "inputs.jsonl"):
        r = json.loads(line)
        if r["snapshot_id"] in labels:
            split, y = labels.pop(r["snapshot_id"])
            out.append((split, r["input"], y))
    rng = np.random.default_rng(7)
    if limit and len(out) > limit:
        out = [out[i] for i in sorted(rng.choice(len(out), limit, replace=False))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="v3drh-qwen2.5-3b")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--groups", type=Path, help="watch.py db whose groups to re-score")
    ap.add_argument("--limit", type=int, default=0, help="sample this many lab states (0 = all)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    args = ap.parse_args()

    ev = json.loads((AUG / "eval" / f"{args.name}.json").read_text())
    temp = ev["temperatures"]["noul"]
    scorer = LogprobScorer(args.model, args.batch_size, str(CHITIN / ev["adapter"]), args.device)
    qs = [{"primitive": "noul", "question": w, "question_key": "malicious"} for w in WORDINGS["malicious"]]

    def p_mal(texts: list[str]) -> np.ndarray:
        logits = scorer.logits([(neutralise(t), q) for t in texts for q in qs])
        n = len(qs)
        return np.array([np.mean([softmax(z, temp)[1] for z in logits[i * n:(i + 1) * n]])
                         for i in range(len(texts))])

    lab = lab_states(CHITIN / ev["dataset"], args.limit)
    groups = []
    if args.groups:
        con = sqlite3.connect(f"file:{args.groups}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        groups = [dict(r) for r in con.execute("SELECT id, host, opened, sections, delta FROM groups ORDER BY id")]

    result = {"name": args.name, "lab_n": len(lab), "briefings": BRIEFINGS, "lab": {}, "groups": []}
    gp = {}
    for b, text in BRIEFINGS.items():
        p = p_mal([with_briefing(t, text) for _, t, _ in lab])
        y = np.array([y for _, _, y in lab])
        split = np.array([s for s, _, _ in lab])
        result["lab"][b] = {
            s: {"auroc": float(roc_auc_score(y[m] > 0.5, p[m])),
                "p_malicious_mean": float(p[m & (y > 0.5)].mean()),
                "p_benign_mean": float(p[m & (y <= 0.5)].mean()),
                "benign_flagged_0.9": float((p[m & (y <= 0.5)] >= 0.9).mean()),
                "malicious_flagged_0.9": float((p[m & (y > 0.5)] >= 0.9).mean())}
            for s, m in (("val", split == "val"), ("test_ood", split == "test_ood"))}
        if groups:
            gp[b] = p_mal([with_briefing(g["delta"], text) for g in groups])
        print(b, json.dumps(result["lab"][b]), flush=True)
    for i, g in enumerate(groups):
        result["groups"].append({"id": g["id"], "host": g["host"], "opened": g["opened"],
                                 "sections": json.loads(g["sections"]),
                                 **{b: round(float(gp[b][i]), 4) for b in BRIEFINGS}})
        print(json.dumps(result["groups"][-1]))
    out = AUG / "probe" / f"{args.name}.briefing.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
