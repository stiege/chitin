# /// script
# requires-python = ">=3.11"
# dependencies = ["torch", "transformers>=4.45", "accelerate", "numpy", "peft>=0.13"]
# ///
"""Score real-host Chitin captures with an AUGENBLICK model: the false-positive check.

Inputs are `chitin snapshot` JSON lines from real machines in normal use
(`chitin snapshot <file> 60000` under systemd on each host, then copied here).
No attack runs on these hosts, so every state is benign by construction and
any `malicious` probability above a threshold is a false positive.

Each state is rendered exactly as in training (build_questions.render) and asked:
  malicious      all 4 wordings (wording 3 was never trained on); mean p reported
  specialist     where the model would route it
Temperatures come from the model's eval JSON (fitted on the lab train split).

Distribution shift is reported, not hidden:
  - real hosts run no exec tracer, so the execs section reads "(exec log
    unavailable ...)"; with --drop-unavailable-execs the section is omitted,
    matching the training states captured before the tracer existed
  - prompt length: real hosts have far more processes than the lab targets;
    states over --max-tokens are skipped and counted in the summary

Writes training/augenblick/realhost/<host>.<name>.scores.jsonl and a summary JSON.

Usage:
  uv run tools/augenblick/score_realhost.py --host archlinux --name v1c-qwen2.5-3b --compact --drop-unavailable-execs
"""

import argparse
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from build_questions import WORDINGS, render  # noqa: E402
from eval_scorer import LogprobScorer, softmax  # noqa: E402

CHITIN = Path(__file__).resolve().parents[2]
REALHOST = CHITIN / "training" / "augenblick" / "realhost"
EVAL = CHITIN / "training" / "augenblick" / "eval"
CHITIN_BIN = CHITIN / "target" / "snapshot" / "release" / "chitin"


def specialist_question() -> dict:
    # Options must match training exactly: take them from the dataset.
    with open(CHITIN / "training" / "augenblick" / "dataset" / "questions.jsonl") as f:
        for line in f:
            q = json.loads(line)
            if q["question_key"] == "specialist":
                return {"primitive": "choice", "question": WORDINGS["specialist"][3],
                        "question_key": "specialist", "options": q["options"]}
    raise SystemExit("no specialist question in the dataset")


def score_delta(args, temps: dict, adapter: str | None, src: Path) -> None:
    from delta import DeltaTracker, neutralise, parse_ts

    tracker = DeltaTracker(absorb_seconds=args.absorb_hours * 3600)
    t0, texts, meta = None, [], []
    for i, raw in enumerate(open(src)):
        s = json.loads(raw)
        now = parse_ts(s["timestamp"])
        t0 = t0 or now
        warm = (now - t0).total_seconds() < args.warmup_hours * 3600
        text, counts = tracker.step(s, learning=warm)  # every state updates the tracker
        if warm or i % args.every:
            continue
        texts.append(neutralise(text))
        meta.append({"timestamp": s["timestamp"], "novel": counts})
    if not texts:
        raise SystemExit("capture shorter than the warm-up window")

    scorer = LogprobScorer(args.model, args.batch_size, adapter, args.device)
    lengths = [len(scorer.tok.encode(t)) for t in texts]
    mal_qs = [{"primitive": "noul", "question": w, "question_key": "malicious"} for w in WORDINGS["malicious"]]
    logits = scorer.logits([(t, q) for t in texts for q in mal_qs])
    per = len(mal_qs)
    rows, pm = [], []
    for j, m in enumerate(meta):
        p = [float(softmax(z, temps["noul"])[1]) for z in logits[j * per:(j + 1) * per]]
        pm.append(float(np.mean(p)))
        rows.append({**m, "tokens": lengths[j], "p_malicious": p, "p_malicious_mean": pm[-1]})
    stem = REALHOST / f"{args.host}.{args.name}.delta"
    with open(f"{stem}.scores.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    pm = np.array(pm)
    top = sorted(range(len(rows)), key=lambda j: -pm[j])[:10]
    summary = {
        "host": args.host, "model": args.name, "render": "delta",
        "warmup_hours": args.warmup_hours, "absorb_hours": args.absorb_hours,
        "states_scored": len(rows),
        "tokens": {"p50": int(np.median(lengths)), "p95": int(np.percentile(lengths, 95)), "max": max(lengths)},
        "false_positive_rate": {t: float((pm > t).mean()) for t in (0.5, 0.8, 0.9, 0.99)},
        "p_malicious_mean": {"p50": float(np.median(pm)), "p95": float(np.percentile(pm, 95)), "max": float(pm.max())},
        "top": [{"timestamp": rows[j]["timestamp"], "p": round(float(pm[j]), 3), "novel": rows[j]["novel"]}
                for j in top],
    }
    Path(f"{stem}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="reads realhost/<host>.jsonl")
    ap.add_argument("--name", default="v1c-qwen2.5-3b", help="eval name: adapter run and temperatures")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--every", type=int, default=1, help="score every Nth state")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--drop-unavailable-execs", action="store_true")
    ap.add_argument("--compact", action="store_true",
                    help="run `chitin compact` first; required for models trained on dataset-compact (v1c)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--delta", action="store_true",
                    help="render as delta.py inputs (for models trained on dataset-delta); "
                         "states inside --warmup-hours are the learning window and not scored")
    ap.add_argument("--warmup-hours", type=float, default=12)
    ap.add_argument("--absorb-hours", type=float, default=6)
    ap.add_argument("--device", choices=["cuda", "mps"], default="cuda")
    args = ap.parse_args()

    ev = json.loads((EVAL / f"{args.name}.json").read_text())
    temps = ev["temperatures"]
    adapter = ev.get("adapter")
    src = REALHOST / f"{args.host}.jsonl"
    if args.delta:
        if args.compact or args.drop_unavailable_execs:
            raise SystemExit("--delta renders from the raw capture: no --compact / --drop-unavailable-execs")
        score_delta(args, temps, adapter, src)
        return
    if args.compact:
        # Same compaction the model's training inputs went through (src/compact.rs).
        compacted = REALHOST / f"{args.host}.compact.jsonl"
        subprocess.run([str(CHITIN_BIN), "compact", str(src), str(compacted)], check=True)
        src = compacted
    states = [json.loads(l) for l in open(src)][::args.every]
    if not states:
        raise SystemExit("no states")

    execs_dropped = 0
    for s in states:
        if args.drop_unavailable_execs and s.get("execs", "").startswith("(exec log unavailable"):
            del s["execs"]
            execs_dropped += 1

    scorer = LogprobScorer(args.model, args.batch_size, adapter, args.device)
    texts = [render(s) for s in states]
    lengths = [len(scorer.tok.encode(t)) for t in texts]
    keep = [i for i, n in enumerate(lengths) if n <= args.max_tokens]
    if not keep:
        raise SystemExit(f"every state exceeds --max-tokens {args.max_tokens} "
                         f"(p50 {int(np.median(lengths))}, max {max(lengths)}); "
                         "the lab states the model was trained on are p95 1680")

    mal_qs = [{"primitive": "noul", "question": w, "question_key": "malicious"} for w in WORDINGS["malicious"]]
    spec_q = specialist_question()
    items = [(texts[i], q) for i in keep for q in mal_qs + [spec_q]]
    logits = scorer.logits(items)
    per = len(mal_qs) + 1

    out_rows, p_mean, routes = [], [], Counter()
    for j, i in enumerate(keep):
        block = logits[j * per:(j + 1) * per]
        p = [float(softmax(z, temps["noul"])[1]) for z in block[:-1]]
        spec = softmax(block[-1], temps["choice"])
        route = spec_q["options"][int(np.argmax(spec))]
        routes[route] += 1
        p_mean.append(float(np.mean(p)))
        out_rows.append({"timestamp": states[i]["timestamp"], "tokens": lengths[i],
                         "p_malicious": p, "p_malicious_mean": p_mean[-1],
                         "specialist": route, "specialist_p": spec.tolist()})

    stem = REALHOST / f"{args.host}.{args.name}"
    with open(f"{stem}.scores.jsonl", "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    pm = np.array(p_mean)
    summary = {
        "host": args.host, "model": args.name, "states_scored": len(keep),
        "states_skipped_too_long": len(states) - len(keep), "max_tokens": args.max_tokens,
        "execs_section_dropped": execs_dropped,
        "tokens": {"p50": int(np.median(lengths)), "p95": int(np.percentile(lengths, 95)), "max": max(lengths),
                   "lab_train_p95": 1680},
        "false_positive_rate": {t: float((pm > t).mean()) for t in (0.5, 0.8, 0.9, 0.99)},
        "p_malicious_mean": {"p50": float(np.median(pm)), "p95": float(np.percentile(pm, 95)), "max": float(pm.max())},
        "specialist_routes": dict(routes),
        "top": sorted(({"timestamp": r["timestamp"], "p": round(r["p_malicious_mean"], 3)} for r in out_rows),
                      key=lambda r: -r["p"])[:10],
    }
    Path(f"{stem}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
