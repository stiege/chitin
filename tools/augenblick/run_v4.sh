#!/usr/bin/env bash
# AUGENBLICK v4: v3 plus host briefings (briefing.py, build_briefing_dataset.py).
# Same recipe as v3, 20k examples (the briefed variants add five kinds of row).
# Assessment:
#   eval_scorer     standard metrics + temperatures on dataset-brief
#   eval_briefing   per variant (matched / unexplained / strict / disguised /
#                   quiet / attack / original), containers held out in test_ood
#   watch replays   the held-out baelor capture, live-style grouping, without
#                   and with config/briefings/workstation.example.txt
#   setsid nohup tools/augenblick/run_v4.sh >> training/augenblick/logs/v4-brief.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
NAME=v4brief-qwen2.5-3b
DATASET=training/augenblick/dataset-brief
RUN=training/augenblick/runs/$NAME
W=training/augenblick/watch
echo "=== start $(date -Is) pid $$"
if [[ ! -f $DATASET/stats.json ]]; then
  uv run tools/augenblick/build_briefing_dataset.py --src training/augenblick/dataset-delta-rh --out "$DATASET"
fi
uv run tools/augenblick/train_lora.py --run "$RUN" --examples 20000 --dataset "$DATASET"
if [[ ! -f training/augenblick/eval/$NAME.json ]]; then
  echo "=== eval $(date -Is)"
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct \
    --adapter "$RUN/adapter" --name "$NAME" --dataset "$DATASET"
fi
if [[ ! -f training/augenblick/probe/$NAME.brief-eval.json ]]; then
  echo "=== eval_briefing $(date -Is)"
  uv run tools/augenblick/eval_briefing.py --name "$NAME" --dataset "$DATASET"
fi
if [[ ! -f $W/replay-$NAME-none.db ]]; then
  echo "=== replay baelor, no briefing $(date -Is)"
  uv run tools/augenblick/watch.py --name "$NAME" --db "$W/replay-$NAME-none.db" \
    --replay baelor=training/augenblick/realhost/baelor.jsonl
fi
if [[ ! -f $W/replay-$NAME-brief.db ]]; then
  echo "=== replay baelor, briefed $(date -Is)"
  uv run tools/augenblick/watch.py --name "$NAME" --db "$W/replay-$NAME-brief.db" \
    --briefing baelor=config/briefings/workstation.example.txt \
    --replay baelor=training/augenblick/realhost/baelor.jsonl
fi
echo "=== finished $(date -Is)"
