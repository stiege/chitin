#!/usr/bin/env bash
# AUGENBLICK v1: train the LoRA, then evaluate it with the v0 harness.
#   run_v1.sh            raw inputs        (training/augenblick/dataset)
#   run_v1.sh compact    bounded inputs    (dataset-compact, from `chitin compact`)
# Idempotent: re-running resumes training from the last checkpoint and
# skips the eval if its result already exists. Launch detached:
#   setsid nohup tools/augenblick/run_v1.sh [compact] >> training/augenblick/logs/v1[-compact].log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1
case "${1:-raw}" in
  raw)     NAME=v1-qwen2.5-3b;         DATASET=training/augenblick/dataset ;;
  compact) NAME=v1c-qwen2.5-3b;        DATASET=training/augenblick/dataset-compact ;;
  *) echo "variant: raw | compact" >&2; exit 1 ;;
esac
RUN=training/augenblick/runs/$NAME
echo "=== start $(date -Is) pid $$ variant ${1:-raw}"
# ~28 s per optimiser step (16 examples) on baelor: 16k examples ≈ 8 h.
uv run tools/augenblick/train_lora.py --run "$RUN" --examples 16000 --dataset "$DATASET"
if [[ ! -f training/augenblick/eval/$NAME.json ]]; then
  echo "=== eval $(date -Is)"
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct \
    --adapter "$RUN/adapter" --name "$NAME" --dataset "$DATASET"
fi
echo "=== finished $(date -Is)"
