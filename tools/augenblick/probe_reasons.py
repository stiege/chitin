# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13"]
# ///
"""Is an AUGENBLICK model right for the right reasons? Two probes.

shortcut  Lab inputs carry attack-tool artefacts that are not behaviour:
          ATT&CK technique ids in Atomic Red Team paths (t1546.004),
          "atomic"/"redteam"/"evil"/"caldera" in file and process names.
          Each test_ood/val snapshot containing one is rewritten with
          neutral names (same structure, same behaviour) and re-scored.
          A model that learned behaviour barely moves; one that learned
          the names drops. Reports mean p(malicious) before/after and
          AUROC on the whole split with and without the rewrite.

lines     Leave-one-line-out attribution. For malicious snapshots with
          labelled evidence, every content line is deleted in turn and the
          drop in p(malicious) recorded. Attribution precision@k: share of
          the k most influential lines that are evidence lines (the lines
          label_snapshots.py attributed to an attack link). Rising across
          versions = learning the attack, not the surroundings.

Both use the "malicious" question, wording 0, calibrated with the model's
fitted temperature, so numbers match eval_scorer.py.

Writes training/augenblick/probe/<name>.<probe>.json (+ .rows.jsonl).

Usage:
  uv run tools/augenblick/probe_reasons.py shortcut --name v1c-qwen2.5-3b
  uv run tools/augenblick/probe_reasons.py lines --name v1c-qwen2.5-3b --n 40
  uv run tools/augenblick/probe_reasons.py shortcut --device mps   # Apple GPU (caraxes)
"""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_questions import WORDINGS  # noqa: E402
from eval_scorer import LogprobScorer, auroc, softmax  # noqa: E402

CHITIN = Path(__file__).resolve().parents[2]
AUG = CHITIN / "training" / "augenblick"
EVAL = AUG / "eval"
OUT = AUG / "probe"

# Artefact → neutral replacement. Order matters: longer patterns first.
REWRITES = [
    (re.compile(r"atomic-?red-?team", re.I), "toolkit"),
    (re.compile(r"pathtoatomicsfolder", re.I), "pathtotoolsfolder"),
    (re.compile(r"atomics", re.I), "jobs"),
    (re.compile(r"atomic", re.I), "batch"),
    (re.compile(r"redcanaryco", re.I), "example-org"),
    (re.compile(r"\bT1(\d{3})((?:\.\d{3})?)\b", re.I), r"J8\1\2"),
    (re.compile(r"caldera", re.I), "worker"),
    (re.compile(r"evil", re.I), "data"),
    (re.compile(r"redteam", re.I), "team"),
]
ARTEFACT = re.compile(r"atomic|redcanary|caldera|evil|redteam|\bt1\d{3}", re.I)


def rewrite(text: str) -> str:
    for pat, rep in REWRITES:
        text = pat.sub(rep, text)
    return text


def load(dataset: Path):
    inputs, split_of = {}, {}
    for line in open(dataset / "inputs.jsonl"):
        r = json.loads(line)
        inputs[r["snapshot_id"]] = r["input"]
        split_of[r["snapshot_id"]] = r["split"]
    label = {}
    for line in open(dataset / "questions.jsonl"):
        q = json.loads(line)
        if q["question_key"] == "malicious":
            label[q["snapshot_id"]] = int(q["target"] >= 0.5)
    return inputs, split_of, label


class Malicious:
    def __init__(self, name: str, model: str, batch_size: int, device: str):
        ev = json.loads((EVAL / f"{name}.json").read_text())
        self.t = ev["temperatures"]["noul"]
        adapter = ev.get("adapter")
        if adapter and not Path(adapter).is_absolute():
            adapter = str(CHITIN / adapter)  # eval JSONs store it relative to the repo
        self.scorer = LogprobScorer(model, batch_size, adapter, device)
        self.q = {"primitive": "noul", "question": WORDINGS["malicious"][0], "question_key": "malicious"}

    def p(self, texts: list[str]) -> np.ndarray:
        lg = self.scorer.logits([(t, self.q) for t in texts])
        return np.array([softmax(z, self.t)[1] for z in lg])


def probe_shortcut(args, m: Malicious, inputs, split_of, label):
    out_rows, summary = [], {}
    for split in args.splits:
        sids = [s for s in inputs if split_of[s] == split and s in label]
        hit = [s for s in sids if ARTEFACT.search(inputs[s])]
        clean = [s for s in sids if s not in set(hit)]
        before = m.p([inputs[s] for s in hit])
        after = m.p([rewrite(inputs[s]) for s in hit])
        rest = m.p([inputs[s] for s in clean])
        y_hit = [label[s] for s in hit]
        y_all = y_hit + [label[s] for s in clean]
        for s, b, a in zip(hit, before, after):
            out_rows.append({"snapshot_id": s, "split": split, "malicious": label[s],
                             "p_before": float(b), "p_after": float(a)})
        def stats(mask):
            b, a = before[mask], after[mask]
            return {"n": int(mask.sum()), "p_before_mean": float(b.mean()) if mask.any() else None,
                    "p_after_mean": float(a.mean()) if mask.any() else None,
                    "flagged_before": float((b > 0.5).mean()) if mask.any() else None,
                    "flagged_after": float((a > 0.5).mean()) if mask.any() else None}
        yh = np.array(y_hit, dtype=bool)
        summary[split] = {
            "snapshots": len(sids), "with_artefacts": len(hit),
            "malicious_with_artefacts": stats(yh), "benign_with_artefacts": stats(~yh),
            "auroc_split_original": auroc(list(before) + list(rest), y_all),
            "auroc_split_rewritten": auroc(list(after) + list(rest), y_all),
        }
    return summary, out_rows


def norm(line: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_./-]{3,}", line.lower()))


def is_evidence(line: str, ev_sets: list[set[str]]) -> bool:
    toks = norm(line)
    if not toks:
        return False
    return any(len(toks & e) / max(1, min(len(toks), len(e))) >= 0.6 for e in ev_sets if e)


def probe_lines(args, m: Malicious, inputs, split_of, label, dataset: Path):
    ev_by_sid = {}
    for line in open(dataset / "snapshots.jsonl"):
        r = json.loads(line)
        if r["split"] not in args.splits or not r["label"]["malicious"] or not r["evidence"]:
            continue
        sid = hashlib.sha1(f"{r['episode_id']}|{r['timestamp']}".encode()).hexdigest()[:16]
        if sid in inputs:
            ev_by_sid[sid] = [norm(e["line"]) for e in r["evidence"]]
    sids = sorted(ev_by_sid)
    random.Random(args.seed).shuffle(sids)
    rows, prec = [], {k: [] for k in (1, 3, 5)}
    for sid in sids[:args.n]:
        text = inputs[sid]
        lines = text.split("\n")
        cand = [i for i, l in enumerate(lines)
                if l.strip() and not l.startswith(("---", "===", "Host:", "Time:"))]
        variants = ["\n".join(l for j, l in enumerate(lines) if j != i) for i in cand]
        p0 = float(m.p([text])[0])
        drops = p0 - m.p(variants)
        evid = [is_evidence(lines[i], ev_by_sid[sid]) for i in cand]
        if not any(evid):
            continue  # evidence line not in the rendered (compacted) input
        order = np.argsort(-drops)
        for k in prec:
            prec[k].append(float(np.mean([evid[o] for o in order[:k]])))
        rows.append({"snapshot_id": sid, "split": split_of[sid], "p": p0,
                     "lines": [{"line": lines[cand[o]][:300], "drop": float(drops[o]), "evidence": evid[o]}
                               for o in order[:15]],
                     "evidence_lines": int(sum(evid)), "content_lines": len(cand)})
    base_rate = float(np.mean([r["evidence_lines"] / r["content_lines"] for r in rows])) if rows else None
    summary = {"snapshots": len(rows), "evidence_line_base_rate": base_rate,
               **{f"precision_at_{k}": float(np.mean(v)) if v else None for k, v in prec.items()}}
    return summary, rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("probe", choices=["shortcut", "lines"])
    ap.add_argument("--name", default="v1c-qwen2.5-3b", help="eval name: adapter and temperature")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--dataset", type=Path, default=AUG / "dataset-compact")
    ap.add_argument("--splits", nargs="+", default=["test_ood", "val"])
    ap.add_argument("--n", type=int, default=40, help="lines: snapshots to attribute")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    args = ap.parse_args()

    inputs, split_of, label = load(args.dataset)
    m = Malicious(args.name, args.model, args.batch_size, args.device)
    if args.probe == "shortcut":
        summary, rows = probe_shortcut(args, m, inputs, split_of, label)
    else:
        summary, rows = probe_lines(args, m, inputs, split_of, label, args.dataset)
    summary = {"model": args.name, "dataset": str(args.dataset), "probe": args.probe, **summary}
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / f"{args.name}.{args.probe}"
    Path(f"{stem}.json").write_text(json.dumps(summary, indent=1))
    with open(f"{stem}.rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
