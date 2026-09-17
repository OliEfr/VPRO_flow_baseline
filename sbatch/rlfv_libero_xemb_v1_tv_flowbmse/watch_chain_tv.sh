#!/bin/bash
# === rlfv_libero_xemb_v1_sv — single-shot chain health digest (Oliver, 2026-09-02) ===
# Read-only, login-node safe, always exits 0 (a watcher that dies is silence, and silence looks
# like health). Keyed on JobID only — every stage renames itself via scontrol at runtime.
#     bash watch_chain_sv.sh <jobid> [jobid...]       or   JOBS="..." bash watch_chain_sv.sh
# Derived from Oliver's watch_chain_dualnoaug.sh / health_check_chain.sh (LIBERO-plus n2).
set -uo pipefail
JOBS=${JOBS:-$*}
[ -n "${JOBS// /}" ] || { echo "usage: $0 <jobid> [jobid...]"; exit 0; }
L=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm
echo "TV_WATCH $(date -u +%FT%TZ) host=$(hostname)"
n_terminal=0; n_bad=0
for J in $JOBS; do
  line=$(sacct -j "$J" -X -n -o JobName%40,State%22,Elapsed,Timelimit,AllocTRES%50 --parsable2 2>/dev/null | head -1)
  if [ -z "$line" ]; then echo "[$J] UNKNOWN — sacct returned nothing (NOT 'done'; cluster/accounting unreachable?)"; continue; fi
  IFS='|' read -r jname jstate jelap jlimit jtres <<<"$line"
  extra=""
  case "$jstate" in
    COMPLETED*) n_terminal=$((n_terminal+1));;
    FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*|PREEMPTED*|DEADLINE*|BOOT_FAIL*)
      n_terminal=$((n_terminal+1)); n_bad=$((n_bad+1))
      extra="   <<< NOT COMPLETED — dependents will strand (DependencyNeverSatisfied): scancel them, then resubmit (clean LAM rerun, never resume)";;
    PENDING*) extra="   reason=$(squeue -j "$J" -h -o '%R' 2>/dev/null)";;
    RUNNING*)
      rss=$(sstat -j "${J}.batch" -n -o MaxRSS --parsable2 2>/dev/null | tr -d 'K' | head -1)
      memmb=$(sed -n 's/.*mem=\([0-9]*\)M.*/\1/p' <<<"$jtres")
      [ -n "${rss:-}" ] && [ "${rss:-0}" != 0 ] && extra="   RAM=$(awk -v r="$rss" -v c="${memmb:-0}" 'BEGIN{printf "%.0f/%.0f GiB", r/1048576, c/1024}')";;
  esac
  echo "[$J] $jname  state=$jstate  elapsed=$jelap/$jlimit$extra"
  # both streams: banners/GATE lines are stdout, lerobot step lines are stderr
  out=$(ls "$L/${J}_"*.out 2>/dev/null | head -1); err=$(ls "$L/${J}_"*.err 2>/dev/null | head -1)
  if [ -n "$err$out" ]; then
    grep -hE "GATE_OK|GATE_FAIL|LATENT_SHAPE_|HF_STUB_|MIX_LINT_|DATASET_STUB_MISSING|LABEL_DONE_OK|POLICY_DONE_OK|PROBE_DONE_OK|Unknown POLICY_ID" $out $err 2>/dev/null | tail -3 | sed 's/^/     /'
    step=$(grep -h 'step:' $err 2>/dev/null | tail -1 | cut -c1-140); [ -n "$step" ] && echo "     STEP $step"
    bad=$(grep -hciE 'Traceback|CUDA out of memory|oom-kill|Killed process|loss:nan' $err $out 2>/dev/null | paste -sd+ | bc 2>/dev/null)
    [ "${bad:-0}" != 0 ] && echo "     !!! $bad error lines (Traceback/OOM/nan) in logs"
    newest=$(ls -t $err $out 2>/dev/null | head -1)
    [ -n "$newest" ] && echo "     LOG_MTIME $(date -u -r "$newest" +%FT%TZ) ($(( ($(date +%s) - $(stat -c %Y "$newest")) / 60 )) min ago)"
  fi
done
echo "checkpoints:"; for d in /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/*/*lam1o5_flowbmse*/checkpoints; do [ -d "$d" ] && echo "  $d: $(ls "$d" | tr '\n' ' ')"; done
[ "$n_bad" -gt 0 ] && echo "CHAIN_BROKEN ($n_bad job(s) not COMPLETED)"
set -- $JOBS; [ "$n_terminal" -eq $# ] && echo "ALL_TERMINAL"
echo "TV_WATCH_DONE"; exit 0
