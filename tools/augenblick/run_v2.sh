#!/usr/bin/env bash
# AUGENBLICK v2: delta inputs (delta.py), no execs, attack-tool names neutralised.
# v1c flagged every archlinux state (~0.8) and could not score baelor at all:
# real hosts render to 3.6k-5.7k tokens against a lab p95 of 1680. Delta
# inputs bring both lab and real hosts to ~150-400 tokens.
#   1. build training/augenblick/dataset-delta from the labelled dataset
#   2. train the LoRA (same recipe as v1c: 16k examples, rank 16)
#   3. eval on val / test_ood (held-out techniques)
#   4. score both real hosts with --delta (12 h warm-up, 6 h absorb)
# Idempotent: re-running resumes training and skips finished steps. Launch detached:
#   setsid nohup tools/augenblick/run_v2.sh >> training/augenblick/logs/v2-delta.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
NAME=v2d-qwen2.5-3b
DATASET=training/augenblick/dataset-delta
RUN=training/augenblick/runs/$NAME
echo "=== start $(date -Is) pid $$"
if [[ ! -f $DATASET/stats.json ]]; then
  uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset --out "$DATASET" --neutralise
fi
uv run tools/augenblick/train_lora.py --run "$RUN" --examples 16000 --dataset "$DATASET"
if [[ ! -f training/augenblick/eval/$NAME.json ]]; then
  echo "=== eval $(date -Is)"
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct \
    --adapter "$RUN/adapter" --name "$NAME" --dataset "$DATASET"
fi
for h in archlinux baelor; do
  if [[ ! -f training/augenblick/realhost/$h.$NAME.delta.summary.json ]]; then
    echo "=== score $h $(date -Is)"
    uv run tools/augenblick/score_realhost.py --host "$h" --name "$NAME" --delta --every 5
  fi
done
echo "=== finished $(date -Is)"
