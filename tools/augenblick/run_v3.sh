#!/usr/bin/env bash
# AUGENBLICK v3: v2 (delta inputs, no execs, names neutralised) plus two fixes
# from v2's real-host scoring (archlinux flagged 64% at 0.5):
#   - persistence is a 24 h window: entries ageing out are no longer rendered as
#     removals (delta.WINDOWED); chitin's own unit showed as 10 removed lines
#   - archlinux's benign deltas (backups, transcodes, new TLS peers) added to
#     train as negatives (build_delta_dataset --realhost-negatives)
# archlinux is now seen in training; baelor is the held-out real host.
#   setsid nohup tools/augenblick/run_v3.sh >> training/augenblick/logs/v3-delta-rh.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
NAME=v3drh-qwen2.5-3b
DATASET=training/augenblick/dataset-delta-rh
RUN=training/augenblick/runs/$NAME
echo "=== start $(date -Is) pid $$"
if [[ ! -f $DATASET/stats.json ]]; then
  uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset --out "$DATASET" \
    --neutralise --realhost-negatives archlinux
fi
uv run tools/augenblick/train_lora.py --run "$RUN" --examples 16000 --dataset "$DATASET"
if [[ ! -f training/augenblick/eval/$NAME.json ]]; then
  echo "=== eval $(date -Is)"
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct \
    --adapter "$RUN/adapter" --name "$NAME" --dataset "$DATASET"
fi
for h in baelor archlinux; do
  if [[ ! -f training/augenblick/realhost/$h.$NAME.delta.summary.json ]]; then
    echo "=== score $h $(date -Is)"
    uv run tools/augenblick/score_realhost.py --host "$h" --name "$NAME" --delta --every 5
  fi
done
echo "=== finished $(date -Is)"
