#!/usr/bin/env bash
# LIBERO-plus run13 (flow bounded-MSE) chain health watcher. READ-ONLY: never submits, never
# cancels, never writes to the cluster.
#
# Durable on purpose. A session-local Monitor dies with its session, but this chain is ~35 h of
# cluster time across 8 stages. This script is the logic; the cron entry is only a trigger, and
# it is equally safe to run by hand.
#
#   bash run13_watch.sh          # append a health report to the log
#   VERBOSE=1 bash run13_watch.sh
#
# ⚠ FIVE TRAPS THIS SCRIPT EXISTS TO AVOID, every one of them hit for real on this project:
#   1. $SCRATCH and $USER are EMPTY in a non-interactive ssh, so every path here is LITERAL.
#      Relying on $SCRATCH once made a present 25 GB pool look missing.
#   2. `sinfo` is permission-denied for this account, so it can never be the liveness probe --
#      a watcher built on it reported SLURM_DOWN forever and never fired. Use `scontrol ping`.
#   3. sacct's JobName column is RIGHT-ALIGNED and the training scripts override -J at runtime
#      via `scontrol update JobName`, so a `^`-anchored or exact-match name filter finds nothing.
#      Match on a substring, never anchored, and WITHOUT the lpn2_/lpxemb_ prefix, which the
#      rename swaps. (Five separate incidents; the fifth was this script's own NAMES list.)
#   4. squeue's %.8u TRUNCATES the username; never identify ownership from a truncated column.
#   5. "No jobs found" is AMBIGUOUS -- it means finished, never started, or died. The report
#      below always says which, by looking at terminal markers rather than at emptiness.
#
# WHAT IT DOES NOT DO: submit anything. Stages 2 and 4 each produce a constant the next stage
# pins (flow_norm_scale / manifest md5 / lambda), and pinning is what detects a rebuilt artifact
# replacing a calibrated one. Automating those handoffs would make the checks vacuous, so this
# script instead prints exactly what a human or agent must do next, and the numbers to do it with.

set -uo pipefail

H=alogin2.bsc.es
R=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCR=/gpfs/scratch/ehpc637/oliver_hausdorfer
B=$R/sbatch/libero_plus_xemb_v1_n2_flowbmse
SLOG=$SCR/runs_lerobot/outputs/slurm
SHARDS=$SCR/datasets/flow_raft/libero_plus_xemb_v1_frontview_dt5_32
TWIN=$SCR/cache/huggingface/lerobot/libero_plus_xemb_v1_flowraft32
VERBOSE=${VERBOSE:-0}

# Every job name this chain can present, in stage order. Substring matches (trap 3).
# Minimal DISTINCTIVE substrings, deliberately without the lpn2_/lpxemb_ prefix. Every stage
# carries an lpn2_* name while PENDING and is renamed to lpxemb_* at runtime by
# `scontrol update JobName`, so a prefixed pattern matches only one half of each job's life.
# Caught 2026-09-04: the list held lpxemb_run13_flowbmse and lpxemb_lam_flowbmse, which
# would have missed the policy and teacher jobs while they were queued. Trap 3 again, in a
# new costume -- the fifth instance of this class on this project.
NAMES="flow_precompute flow_verify flow_assemble flowbmse_calib lam_flowbmse label_flowbmse probe_flowbmse run13_flowbmse"

say() { echo "[$(date -u +%FT%TZ)] $*"; }
# -n is load-bearing, not tidiness: ssh reads stdin by default, so an rssh inside a
# `... | while read id` loop SWALLOWS the remaining job ids and the loop reports only the first
# one. That is a check that silently under-reports rather than failing, which is the worst kind.
# Measured 2026-09-04: the stage-markers section printed 1 of 4 jobs before this was added.
rssh() { ssh -n -o BatchMode=yes -o ConnectTimeout=25 "$H" "$@" 2>/dev/null; }

echo "================================================================"
say "run13 watch start"

# ---------- 1. can we reach the login node at all? ----------
if ! rssh true; then
  say "STATUS=UNREACHABLE  $H did not answer -- nothing to conclude this tick"
  exit 0
fi

# ---------- 2. is the scheduler alive? (trap 2) ----------
PING=$(rssh 'scontrol ping | head -2')
case "$PING" in
  *UP*) : ;;
  *) say "STATUS=SLURM_DOWN  $(echo "$PING" | tr '\n' ' ')"; exit 0 ;;
esac

# ---------- 3. our queue ----------
Q=$(rssh 'squeue -u $USER -o "%i|%T|%M|%L|%j|%R" -h')
MINE=""
for n in $NAMES; do
  M=$(echo "$Q" | grep -F "$n" || true)
  [ -n "$M" ] && MINE="$MINE$M"$'\n'
done
MINE=$(echo "$MINE" | grep -v '^$' || true)

# ---------- 4. today's and yesterday's accounting (trap 3: substring, unanchored) ----------
SINCE=$(date -u -d 'yesterday' +%F 2>/dev/null || date -u +%F)
A=$(rssh "sacct -u \$USER --starttime $SINCE --format=JobID,JobName%42,State,Elapsed,ExitCode -n -X")
HIST=""
for n in $NAMES; do
  M=$(echo "$A" | grep -F "$n" || true)
  [ -n "$M" ] && HIST="$HIST$M"$'\n'
done
HIST=$(echo "$HIST" | grep -v '^$' || true)

if [ -n "$MINE" ]; then
  say "STATUS=LIVE"
  echo "$MINE" | while IFS='|' read -r id st el lft nm rsn; do
    printf '    %s  %-11s elapsed %-9s left %-9s %s %s\n' "$id" "$st" "$el" "$lft" "$nm" "$rsn"
  done
else
  # trap 5: emptiness is ambiguous -- say which kind.
  if [ -z "$HIST" ]; then
    say "STATUS=NOTHING_SEEN  no run13 job in the queue and none since $SINCE."
    say "  This is NOT proof of failure: sacct only reaches back to $SINCE. Check runs.md for the"
    say "  last recorded job id before concluding anything."
  else
    LAST=$(echo "$HIST" | tail -1)
    say "STATUS=IDLE  nothing queued; most recent run13 job: $LAST"
  fi
fi

# ---------- 5. per-stage terminal markers, from the logs rather than from job state ----------
# A job can exit 0 having skipped its own work, so the terminal MARKER is the evidence, not the
# COMPLETED state. Each stage prints exactly one.
if [ -n "$HIST" ]; then
  echo "  --- stage markers ---"
  echo "$HIST" | awk 'NF{print $1}' | while read -r id; do
    OUT=$(rssh "grep -hoE 'PRECOMPUTE_ALL_OK|PRECOMPUTE_SAMPLE_DONE|STAGE2_DONE_OK|STAGE3_DONE_OK|CALIB_DONE_OK|LAM_DONE_OK|LABEL_DONE_OK|PROBE_DONE_OK|GATE_OK|GATE_FAIL|POLICY_DONE_OK|_FAIL[A-Z_]*|CANCELLED|Traceback' $SLOG/${id}_*.out $SLOG/${id}_*.err 2>/dev/null | sort -u | tr '\n' ' '")
    NM=$(echo "$HIST" | grep -F "$id " | awk '{print $2}' | head -1)
    printf '    %s %-28s %s\n' "$id" "${NM:-?}" "${OUT:-(no marker yet)}"
  done
fi

# ---------- 6. artifact progress, so a running stage 1/3 is legible ----------
NSH=$(rssh "ls $SHARDS 2>/dev/null | grep -c '^ep_[0-9]\{6\}\.npy$'")
NSH=${NSH:-0}
say "artifact: $NSH/48103 flow shards$( [ "$NSH" = "48103" ] && echo '  (complete)')"
if rssh "test -f $TWIN/meta/info.json"; then
  NTD=$(rssh "ls $TWIN/data/*/*.parquet 2>/dev/null | wc -l")
  HASMAN=$(rssh "test -f $TWIN/flow_manifest.json && echo yes || echo no")
  say "twin pool: present, ${NTD:-0}/15 data files, flow_manifest=$HASMAN"
else
  say "twin pool: not built yet"
fi

# ---------- 7. THE HANDOFF: what a human/agent must do next, with the numbers ----------
echo "  --- next action ---"
S2=$(echo "$HIST" | grep -F 'flow_verify' | awk '{print $1}' | tail -1)
if [ -n "$S2" ]; then
  NUM=$(rssh "grep -hE 'FLOW_NORM_SCALE|MANIFEST_MD5|MAG_PERCENTILES' $SLOG/${S2}_*.out $SLOG/${S2}_*.err 2>/dev/null | sort -u")
  [ -n "$NUM" ] && echo "$NUM" | sed 's/^/    /'
fi
HAVE_CAL=$(rssh "test -f $B/CALIB_LAMBDA_COMMIT.txt && cat $B/CALIB_LAMBDA_COMMIT.txt || echo none")
CFG_SCALE=$(rssh "python3 -c \"import json;print(json.load(open('$B/libero_plus_lam_flowbmse_train_config.json'))['policy']['flow_norm_scale'])\" 2>/dev/null || echo none")
say "  config flow_norm_scale=$CFG_SCALE   CALIB_LAMBDA_COMMIT=$(echo "$HAVE_CAL" | tr -d '[:space:]')"
if [ "$NSH" != "48103" ]; then
  say "  WAIT: stage 1 still producing shards."
elif ! rssh "test -f $SHARDS/manifest.json"; then
  say "  DO: stage 2 (02_verify_shards.sh) -- shards complete, no manifest yet."
elif ! rssh "test -f $TWIN/flow_manifest.json"; then
  say "  DO: stage 3 (03_assemble_pool.sh) -- manifest exists, twin not finished."
elif [ "$(echo "$HAVE_CAL" | tr -d '[:space:]')" = "none" ]; then
  say "  DO: regenerate the config with stage 2's FLOW_NORM_SCALE, then stage 4:"
  say "      python make_flowbmse_bundle_lp.py --flow-norm-scale <value>"
  say "      EXPECT_FLOW_NORM_SCALE=<value> sbatch 04_calibrate_lambda.sh"
  say "      (a config scale of $CFG_SCALE that equals 2.196179 is the 22-EPISODE SAMPLE, not the"
  say "       manifest -- regenerate it, the MimicGen equivalent was 7.5% off)"
elif [ -z "$(echo "$HIST" | grep -F 'lpxemb_lam_flowbmse' || true)" ]; then
  say "  DO: submit the tail chain:"
  say "      FLOW_NORM_SCALE=<v> MANIFEST_MD5=<m> LAMBDA=$(echo "$HAVE_CAL" | tr -d '[:space:]') bash submit_rest.sh"
else
  say "  WAIT: teacher/export/probe/policy chain is submitted; watch the markers above."
fi

[ "$VERBOSE" = "1" ] && { echo "  --- raw sacct ---"; echo "$A" | sed 's/^/    /'; }
say "run13 watch end"
