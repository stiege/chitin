# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13"]
# ///
"""Score AUGENBLICK questions and measure accuracy and calibration.

One harness for every scorer, so v0, trained versions and Jev are compared
on identical questions and metrics. A scorer maps (input, question, options)
to a probability distribution over the options (noul: [p_false, p_true]).

Scorers:
  logprob  v0, no training: an instruct model reads input + question once
           and the next-token logits of the option labels are the
           distribution (noul: "True"/"False"; choice: letters A..P).

Procedure:
  1. temperature per primitive fitted on a train sample (minimum
     cross-entropy against the soft targets; v0 uses train for nothing else)
  2. evaluate on val (in-distribution) and test_ood (held-out techniques)
  3. paraphrase consistency: all wordings of "malicious" for a val subset
  4. latency at batch 1

Writes training/augenblick/eval/<name>.json (metrics) and
<name>.predictions.jsonl (raw and calibrated distributions per question).

Usage:
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct --name v0-qwen2.5-3b
"""

import argparse
import json
import math
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHITIN = Path(__file__).resolve().parents[2]
DATASET = CHITIN / "training" / "augenblick" / "dataset"
OUT = CHITIN / "training" / "augenblick" / "eval"
sys.path.insert(0, str(Path(__file__).parent))
from build_questions import WORDINGS  # noqa: E402

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
SYSTEM = ("You are a security analyst. You are shown a snapshot of a Linux host's state "
          "and asked one question about it. Answer only with the requested token.")


class LogprobScorer:
    def __init__(self, model_id: str, batch_size: int, adapter: str | None = None, device: str = "cuda"):
        available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
        if not available.get(device):
            raise SystemExit(f"device {device!r} is not available here ({available})")
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size = batch_size
        self.noul_ids = [self._single_token("False"), self._single_token("True")]
        self.letter_ids = [self._single_token(c) for c in LETTERS]

    def _single_token(self, text: str) -> int:
        ids = self.tok.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"option label {text!r} is {len(ids)} tokens for this tokenizer; "
                             "the logprob scorer needs single-token labels")
        return ids[0]

    def prompt(self, inp: str, q: dict) -> str:
        if q["primitive"] == "noul":
            user = f"{inp}\nStatement: {q['question']}\nIs this statement true? Answer True or False."
        else:
            opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(q["options"]))
            user = (f"{inp}\nQuestion: {q['question']}\nOptions:\n{opts}\n"
                    "Answer with the letter of the best option.")
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def logits(self, items: list[tuple[str, dict]]) -> list[np.ndarray]:
        """Option logits (unnormalised) per question."""
        out: list[np.ndarray] = []
        for i in range(0, len(items), self.batch_size):
            chunk = items[i:i + self.batch_size]
            enc = self.tok([self.prompt(inp, q) for inp, q in chunk],
                           return_tensors="pt", padding=True).to(self.device)
            # Only the final position's logits are needed; computing the full
            # vocab projection for every position OOMs on 2k-token inputs.
            last = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            for row, (_, q) in zip(last, chunk):
                ids = self.noul_ids if q["primitive"] == "noul" else self.letter_ids[:len(q["options"])]
                out.append(row[ids].cpu().numpy())
        return out


# ------------------------------------------------------------------ metrics

def softmax(z: np.ndarray, t: float) -> np.ndarray:
    z = z / t
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def target_dist(q: dict) -> np.ndarray:
    if q["primitive"] == "noul":
        return np.array([1 - q["target"], q["target"]])
    return np.array(q["target"])


def cross_entropy(p: np.ndarray, y: np.ndarray) -> float:
    return float(-(y * np.log(np.clip(p, 1e-12, 1))).sum())


def fit_temperature(logits: list[np.ndarray], qs: list[dict]) -> float:
    grid = np.exp(np.linspace(math.log(0.05), math.log(20), 200))
    losses = [np.mean([cross_entropy(softmax(z, t), target_dist(q)) for z, q in zip(logits, qs)])
              for t in grid]
    return float(grid[int(np.argmin(losses))])


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return None
    ranks = np.argsort(np.argsort(np.array(pos + neg))) + 1
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def ece(conf: list[float], correct: list[int], bins: int = 10) -> float:
    conf, correct = np.array(conf), np.array(correct)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi) if b else (conf >= lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def ece_classwise(probs: list[np.ndarray], ys: list[np.ndarray], bins: int = 10) -> float:
    """Calibration against soft targets: every option probability is binned
    and compared with the mean target mass of the options in that bin. The
    top-pick ECE assumes one right answer; with several tactics present the
    honest top probability is below 1 even when the pick is right."""
    p = np.concatenate(probs)
    y = np.concatenate(ys)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (p > lo) & (p <= hi) if b else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(probs: list[np.ndarray], qs: list[dict]) -> dict:
    groups = defaultdict(list)
    for p, q in zip(probs, qs):
        key = q["question_key"].split(":")[0]
        groups[key].append((p, q))
    out = {}
    for key, items in sorted(groups.items()):
        ps = [p for p, _ in items]
        ys = [target_dist(q) for _, q in items]
        m = {"n": len(items),
             "cross_entropy": float(np.mean([cross_entropy(p, y) for p, y in zip(ps, ys)])),
             "brier": float(np.mean([((p - y) ** 2).sum() for p, y in zip(ps, ys)]))}
        if items[0][1]["primitive"] == "noul":
            p_true = [float(p[1]) for p in ps]
            lab = [int(y[1] >= 0.5) for y in ys]
            m["accuracy"] = float(np.mean([(pt >= 0.5) == l for pt, l in zip(p_true, lab)]))
            m["auroc"] = auroc(p_true, lab)
            m["ece"] = ece([max(pt, 1 - pt) for pt in p_true],
                           [int((pt >= 0.5) == l) for pt, l in zip(p_true, lab)])
            m["base_rate"] = float(np.mean(lab))
        else:
            top = [int(np.argmax(p)) for p in ps]
            correct = [int(y[t] > 0) for t, y in zip(top, ys)]
            m["accuracy"] = float(np.mean(correct))
            m["ece"] = ece([float(p.max()) for p in ps], correct)
            m["ece_classwise"] = ece_classwise(ps, ys)
        out[key] = m
    return out


# ------------------------------------------------------------------ main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", help="LoRA adapter dir (v1); omit for zero-shot v0")
    ap.add_argument("--dataset", type=Path, default=DATASET,
                    help="dataset dir (dataset-compact = inputs bounded by `chitin compact`)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--calib", type=int, default=1500, help="train questions for temperature fitting")
    ap.add_argument("--val", type=int, default=4000, help="val questions (0 = all)")
    ap.add_argument("--test", type=int, default=0, help="test_ood questions (0 = all)")
    ap.add_argument("--paraphrase", type=int, default=200, help="val snapshots for consistency")
    ap.add_argument("--latency", type=int, default=50)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--rescore", action="store_true",
                    help="recompute metrics from <name>.predictions.jsonl without the model")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.rescore:
        res_path = OUT / f"{args.name}.json"
        results = json.loads(res_path.read_text())
        rows = defaultdict(list)
        for line in open(OUT / f"{args.name}.predictions.jsonl"):
            r = json.loads(line)
            q = {"question_key": r["question_key"], "target": r["target"],
                 "primitive": "choice" if isinstance(r["target"], list) else "noul"}
            rows[r["split"]].append((np.array(r["calibrated"]), q))
        for split, items in rows.items():
            results[split]["calibrated"] = metrics([p for p, _ in items], [q for _, q in items])
        res_path.write_text(json.dumps(results, indent=1))
        print(json.dumps({s: {k: {m: round(v, 3) for m, v in d.items() if m.startswith("ece")}
                              for k, d in results[s]["calibrated"].items()} for s in rows}, indent=1))
        return

    inputs = {}
    dataset = args.dataset
    with open(dataset / "inputs.jsonl") as f:
        for line in f:
            r = json.loads(line)
            inputs[r["snapshot_id"]] = r["input"]
    by_split = defaultdict(list)
    with open(dataset / "questions.jsonl") as f:
        for line in f:
            q = json.loads(line)
            by_split[q["split"]].append(q)

    calib = rng.sample(by_split["train"], min(args.calib, len(by_split["train"])))
    val = by_split["val"] if not args.val else rng.sample(by_split["val"], min(args.val, len(by_split["val"])))
    test = by_split["test_ood"] if not args.test else rng.sample(by_split["test_ood"], min(args.test, len(by_split["test_ood"])))

    scorer = LogprobScorer(args.model, args.batch_size, args.adapter)
    t0 = time.time()

    def run(qs):
        return scorer.logits([(inputs[q["snapshot_id"]], q) for q in qs])

    calib_logits = run(calib)
    temps = {}
    for prim in ("noul", "choice"):
        idx = [i for i, q in enumerate(calib) if q["primitive"] == prim]
        temps[prim] = fit_temperature([calib_logits[i] for i in idx], [calib[i] for i in idx])

    results = {"model": args.model, "adapter": args.adapter, "dataset": str(dataset), "name": args.name, "scorer": "logprob", "temperatures": temps,
               "sizes": {"calib": len(calib), "val": len(val), "test_ood": len(test)}}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{args.name}.predictions.jsonl", "w") as pf:
        for split, qs in (("val", val), ("test_ood", test)):
            lg = run(qs)
            raw = [softmax(z, 1.0) for z in lg]
            cal = [softmax(z, temps[q["primitive"]]) for z, q in zip(lg, qs)]
            results[split] = {"raw": metrics(raw, qs), "calibrated": metrics(cal, qs)}
            for q, z, p in zip(qs, lg, cal):
                pf.write(json.dumps({"snapshot_id": q["snapshot_id"], "split": split,
                                     "question_key": q["question_key"], "wording": q["wording"],
                                     "target": q["target"], "logits": z.tolist(),
                                     "calibrated": p.tolist()}) + "\n")

    # Paraphrase consistency: every wording of "malicious" on the same snapshots.
    snaps = rng.sample(sorted({q["snapshot_id"] for q in by_split["val"]}), args.paraphrase)
    para = [{"primitive": "noul", "question": w, "question_key": "malicious"}
            for w in WORDINGS["malicious"]]
    spreads = []
    for sid in snaps:
        lg = scorer.logits([(inputs[sid], q) for q in para])
        p_true = [float(softmax(z, temps["noul"])[1]) for z in lg]
        spreads.append((statistics.pstdev(p_true), max(p_true) - min(p_true)))
    results["paraphrase_malicious"] = {
        "snapshots": len(snaps), "wordings": len(para),
        "mean_std": float(np.mean([s for s, _ in spreads])),
        "mean_range": float(np.mean([r for _, r in spreads]))}

    # Latency at batch 1.
    bs, scorer.batch_size = scorer.batch_size, 1
    lat = []
    for q in rng.sample(val, args.latency):
        torch.cuda.synchronize()
        s = time.perf_counter()
        scorer.logits([(inputs[q["snapshot_id"]], q)])
        torch.cuda.synchronize()
        lat.append((time.perf_counter() - s) * 1000)
    scorer.batch_size = bs
    lat.sort()
    results["latency_ms_batch1"] = {"p50": lat[len(lat) // 2], "p95": lat[int(len(lat) * 0.95)]}
    results["wall_seconds"] = round(time.time() - t0)

    (OUT / f"{args.name}.json").write_text(json.dumps(results, indent=1))
    summary = {split: {k: {m: (round(v, 3) if isinstance(v, float) else v)
                           for m, v in d.items() if m in ("accuracy", "auroc", "brier", "ece", "base_rate")}
                       for k, d in results[split]["calibrated"].items()}
               for split in ("val", "test_ood")}
    print(json.dumps({"temperatures": temps, **summary,
                      "paraphrase_malicious": results["paraphrase_malicious"],
                      "latency_ms_batch1": results["latency_ms_batch1"]}, indent=1))


if __name__ == "__main__":
    main()
