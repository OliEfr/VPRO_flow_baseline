#!/bin/bash
# === Cancel a 2-frame policy run once its 80k checkpoint is fully written ===
# Created 2026-07-21 for the STOP PROTOCOL: train 100k / eval 60k + 80k / scancel at 80k.
# NOT an sbatch script — run it on the LOGIN NODE, detached, in its OWN process:
#     setsid nohup bash cancel_at_80k.sh <jobid> > cancel_<jobid>.log 2>&1 &
#
# WHY A WATCHER AT ALL: STEPS must stay 100000 (setting it to 80000 silently rescales the cosine —
# see the STOP PROTOCOL block in the policy scripts), so the run has to be stopped externally.
#
# LESSONS ENCODED (both cost real time on 2026-07-16):
#  - LIVENESS VIA sacct, NEVER "squeue printed nothing". `squeue -j <id>` returns empty BOTH for a
#    finished job AND for a transient ssh/squeue hiccup; treating empty as "finished" abandoned a
#    healthy run. Unreachable/unparsable => UNKNOWN => keep waiting. Require N_TERMINAL consecutive
#    terminal reads before giving up.
#  - OWN PROCESS, not folded into an eval driver — otherwise the kill waits behind a ~1.5 h eval.
#  - FAIL SAFE: when a check is ambiguous, keep waiting rather than cancel or exit.
# The checkpoint is only considered landed when model.safetensors AND train_config.json both exist
# (the dir appears before the write completes; cancelling mid-write would corrupt the checkpoint).
set -uo pipefail

JOBID=${1:?usage: cancel_at_80k.sh <jobid>}
CKPT_STEP=${CKPT_STEP:-080000}
POLL=${POLL:-120}
N_TERMINAL=3

SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
TRAIN_ROOT=$SCRATCH/runs_lerobot/outputs/train

echo "WATCH job=$JOBID ckpt=$CKPT_STEP poll=${POLL}s -> scancel when the checkpoint is complete"
terminal_seen=0

while true; do
  # --- has the checkpoint landed (and finished writing)? ---
  ckpt=$(ls -d "$TRAIN_ROOT"/*/"${JOBID}"_*/checkpoints/"$CKPT_STEP"/pretrained_model 2>/dev/null | head -1)
  if [ -n "$ckpt" ] && [ -f "$ckpt/model.safetensors" ] && [ -f "$ckpt/train_config.json" ]; then
    echo "CKPT_COMPLETE $ckpt ($(date -u +%FT%TZ))"
    sleep 60   # settle: let the trainer finish any sibling writes before the kill
    scancel "$JOBID" && echo "SCANCEL_SENT $JOBID $(date -u +%FT%TZ)"
    echo "NEXT: verify 'grep -c Auto-scaling' == 0 in the job stderr, then eval 60k + 80k on st-07."
    exit 0
  fi

  # --- still alive? sacct only; empty/unreachable => UNKNOWN => keep waiting ---
  state=$(sacct -j "$JOBID" -n -X -o State 2>/dev/null | head -1 | tr -d ' ')
  case "$state" in
    RUNNING|PENDING|REQUEUED|RESIZING|SUSPENDED)
      terminal_seen=0 ;;
    "")
      echo "STATE_UNKNOWN (sacct empty/unreachable) — keeping watch, NOT concluding anything" ;;
    *)
      terminal_seen=$((terminal_seen + 1))
      echo "STATE_TERMINAL=$state ($terminal_seen/$N_TERMINAL consecutive)"
      if [ "$terminal_seen" -ge "$N_TERMINAL" ]; then
        echo "JOB_ENDED_WITHOUT_CKPT state=$state — job is gone but $CKPT_STEP never completed."
        echo "Investigate before evaluating anything. No scancel sent."
        exit 1
      fi ;;
  esac
  sleep "$POLL"
done
