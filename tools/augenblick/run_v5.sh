#!/usr/bin/env bash
# AUGENBLICK v5: v4 plus package-manager context.
#   capture   src/packages.rs: package transactions in the last 24 h, with the
#             packages that ship files on persistence surfaces, tagged; older
#             captures backfilled with `chitin backfill-packages`
#   delta     a Package Manager section with persistence's 24 h window; every
#             section rendered in capture order (was set order, which Python
#             randomises per process)
#   briefing  package upgrades as real ones look (full PAM stacks, a matching
#             transaction), plus "unevidenced": the briefing explains upgrades
#             but the PAM rewrite has no PAM package behind it
# v4 flagged baelor's apt PAM rewrite at p 0.97 with a briefing that explains
# upgrades: apt had exited before the first state that showed the rewrite.
# Assessment as v4, plus v4 on the v5 dataset and on the backfilled baelor
# capture (controls: how much is the new input alone, how much the training).
#   setsid nohup tools/augenblick/run_v5.sh >> training/augenblick/logs/v5-pkg.log 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$0")/../.."
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1
NAME=v5pkg-qwen2.5-3b
DELTA=training/augenblick/dataset-delta-pkg
DATASET=training/augenblick/dataset-brief-pkg
RUN=training/augenblick/runs/$NAME
W=training/augenblick/watch
BAELOR=training/augenblick/realhost/baelor.jsonl  # backfilled with packages
echo "=== start $(date -Is) pid $$"
if ! grep -q '"packages"' <(head -c 2000000 "$BAELOR" | head -n 1); then
  echo "$BAELOR has no packages field: run chitin backfill-packages first" >&2
  exit 1
fi
if [[ ! -f $DELTA/stats.json ]]; then
  echo "=== delta dataset $(date -Is)"
  uv run tools/augenblick/build_delta_dataset.py --src training/augenblick/dataset --out "$DELTA" \
    --neutralise --realhost-negatives archlinux
fi
if [[ ! -f $DATASET/stats.json ]]; then
  echo "=== briefing dataset $(date -Is)"
  uv run tools/augenblick/build_briefing_dataset.py --src "$DELTA" --out "$DATASET"
fi
uv run tools/augenblick/train_lora.py --run "$RUN" --examples 20000 --dataset "$DATASET"
if [[ ! -f training/augenblick/eval/$NAME.json ]]; then
  echo "=== eval $(date -Is)"
  uv run tools/augenblick/eval_scorer.py --model Qwen/Qwen2.5-3B-Instruct \
    --adapter "$RUN/adapter" --name "$NAME" --dataset "$DATASET"
fi
for n in "$NAME" v4brief-qwen2.5-3b; do
  out=training/augenblick/probe/$n.brief-eval-pkg.json
  if [[ ! -f $out ]]; then
    echo "=== eval_briefing $n $(date -Is)"
    uv run tools/augenblick/eval_briefing.py --name "$n" --dataset "$DATASET" --out "$out"
  fi
done
for n in "$NAME" v4brief-qwen2.5-3b; do
  for b in none brief; do
    db=$W/replay-pkg-$n-$b.db
    [[ -f $db ]] && continue
    [[ $n != "$NAME" && $b == none ]] && continue  # v4 unbriefed: not needed
    echo "=== replay baelor $n $b $(date -Is)"
    extra=()
    [[ $b == brief ]] && extra=(--briefing baelor=config/briefings/workstation.example.txt)
    uv run tools/augenblick/watch.py --name "$n" --db "$db" "${extra[@]}" --replay baelor="$BAELOR"
  done
done
echo "=== finished $(date -Is)"
