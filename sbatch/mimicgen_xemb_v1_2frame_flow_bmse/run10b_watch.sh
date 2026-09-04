#!/usr/bin/env bash
# run10b (bmse) health watcher + submit gate.  Read-only UNLESS --submit is passed.
#
# Usage:
#   bash run10b_watch.sh            # health report only, never submits
#   bash run10b_watch.sh --submit   # additionally submit stage 1 if, and only if, it is safe
#
# Durable on purpose: CronCreate jobs are session-only, but a 53 GPU-h chain outlives any
# session. This script is the logic; the cron is only a trigger. It is also safe to run by hand
# or from a system crontab.
#
# ⚠ Two traps this script exists to avoid, both hit for real on 2026-09-02:
#   - $SCRATCH is EMPTY in a non-interactive ssh, so every path here is literal. Relying on it
#     made a present 25 GB pool look missing.
#   - squeue's %.8u TRUNCATES the username; never identify ownership from a truncated column.
set -uo pipefail

H=alogin2.bsc.es
R=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCR=/gpfs/scratch/ehpc637/oliver_hausdorfer
B=$R/sbatch/mimicgen_xemb_v1_2frame_flow_bmse
SLOG=$SCR/runs_lerobot/outputs/slurm
SUBMIT=0
[ "${1:-}" = "--submit" ] && SUBMIT=1

say() { echo "[$(date -u +%FT%TZ)] $*"; }

# ---------- 1. can we reach the login node at all? ----------
if ! ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" true 2>/dev/null; then
  say "STATUS=UNREACHABLE  login node $H did not answer — nothing to do this tick"
  exit 0
fi

# ---------- 2. is the slurm controller up? ----------
# ⚠ DO NOT probe with `sinfo`. On this cluster node-info queries are DENIED for our account
# ("slurm_load_node: Access/permission denied") whether the controller is up or not, so an
# sinfo-based probe reports SLURM_DOWN forever and this watcher would never submit. That is
# exactly what happened on 2026-09-02: the first version used sinfo and matched /slurm_load/,
# which conflated three distinct states -- controller absent, query denied, controller fine.
# `scontrol ping` is the authoritative liveness check; squeue succeeding is the practical one.
# ***A liveness probe must test the thing you need, and must not treat "denied" as "absent".***
PING=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" 'scontrol ping 2>&1 | head -2' 2>/dev/null)
if ! echo "$PING" | grep -q "Slurmctld(primary).*is UP"; then
  say "STATUS=SLURM_DOWN  controller not answering scontrol ping"
  say "  detail: $(echo "$PING" | head -1)"
  exit 0
fi
say "STATUS=SLURM_UP  $(echo "$PING" | head -1)"

# ---------- 3. our jobs (full username, never a truncated column) ----------
Q=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" \
  'squeue -u $(whoami) -h -o "%i|%j|%T|%M|%L|%R" 2>/dev/null' 2>/dev/null)
if [ -z "$Q" ]; then
  say "JOBS=none queued or running"
else
  say "JOBS:"
  echo "$Q" | while IFS='|' read -r id name state elapsed left reason; do
    printf '    %-10s %-28s %-10s elapsed=%-10s left=%-10s %s\n' \
      "$id" "$name" "$state" "$elapsed" "$left" "$reason"
  done
fi

# ---------- 4. health of RUNNING jobs: are their logs still moving? ----------
RUNNING=$(echo "$Q" | awk -F'|' '$3=="RUNNING"{print $1"|"$2}')
if [ -n "$RUNNING" ]; then
  echo "$RUNNING" | while IFS='|' read -r id name; do
    INFO=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" "
      f=\$(ls -t $SLOG/${id}_*.out $SLOG/${id}_*.err 2>/dev/null | head -1)
      if [ -z \"\$f\" ]; then echo 'NOLOG'; else
        age=\$(( \$(date +%s) - \$(stat -c %Y \"\$f\") ))
        echo \"AGE=\$age\"
        grep -oE 'FLOW_DIAG step=[0-9]+ [^\\\"]*' \"\$f\" 2>/dev/null | tail -1
        grep -oE 'grdn:[0-9.]+|latent_std[= ][0-9.]+|smpl:[0-9KM.]+' \"\$f\" 2>/dev/null | tail -3 | tr '\n' ' '
        grep -ciE 'traceback|CUDA out of memory|srun: error|NCCL.*error|Killed' \"\$f\" 2>/dev/null \
          | sed 's/^/ERRHITS=/'
      fi" 2>/dev/null)
    AGE=$(echo "$INFO" | grep -oE 'AGE=[0-9]+' | cut -d= -f2)
    ERR=$(echo "$INFO" | grep -oE 'ERRHITS=[0-9]+' | cut -d= -f2)
    say "  HEALTH $id ($name):"
    [ -n "${AGE:-}" ] && say "    log last written ${AGE}s ago$([ "${AGE:-0}" -gt 3600 ] && echo '  ⚠ STALLED >1h — investigate')"
    echo "$INFO" | grep -E 'FLOW_DIAG|grdn:|smpl:' | sed 's/^/      /'
    [ "${ERR:-0}" != "0" ] && say "    ⚠ ${ERR} error signature(s) in the log — READ IT"
    echo "$INFO" | grep -q NOLOG && say "    ⚠ no slurm log found yet"
  done
fi

# ---------- 5. the submit gate ----------
# Every run10b stage name, not just the first two. The gate reported TEACHER_DONE while graft and
# policy were queued because this list stopped at the teacher -- the same lifecycle blindness as
# the sacct name filter, in a different place. Enumerate ALL stages or the gate lies again.
ALREADY=$(echo "$Q" | grep -c 'mgxemb_bmse_calib\|mgxemb_lam_bmse\|mgxemb_graft2fbmse\|mgxemb_policy2fbmse\|mgxemb_label2fbmse\|mgxemb_probe2fbmse' || true)
HAVE_LAMBDA=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" \
  "[ -f $B/CALIB_LAMBDA_COMMIT.txt ] && cat $B/CALIB_LAMBDA_COMMIT.txt || echo NONE" 2>/dev/null)

# Has the teacher ALREADY finished? Without this the gate falls back to CALIBRATED once the
# teacher leaves the queue and cheerfully tells you to submit a teacher that already ran.
# A gate that is only correct for part of the lifecycle starts lying at the handover.
# ⚠ MUST be a PREFIX match, not `sacct --name=mgxemb_lam_bmse`. The launcher sets RUN_NAME, which
# OVERRIDES the #SBATCH -J, so the real job name is
#   mgxemb_lam_bmse_70k_lambda7.382417e-02_seed1000
# An exact --name filter silently matches nothing, TEACHER_DONE stays 0, and the gate falls back
# to CALIBRATED telling you to re-submit a teacher that already completed -- the exact failure
# this check was added to prevent, reintroduced by the check itself.
# ***A lifecycle check keyed on a name must key on the name the SCHEDULER sees, not the one the
# script declares.***
TEACHER_DONE=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" \
  'sacct -n -X -S now-7days --format=JobName%60,State 2>/dev/null | grep "mgxemb_lam_bmse" | grep -c COMPLETED' \
  2>/dev/null | tr -d '[:space:]')
TEACHER_DONE=${TEACHER_DONE:-0}

if [ "$ALREADY" -gt 0 ]; then
  say "GATE=ALREADY_QUEUED  run10b stage 1/2 is already in the queue — not submitting"
elif [ "$TEACHER_DONE" != "0" ]; then
  say "GATE=TEACHER_DONE  the 70k teacher has COMPLETED ($TEACHER_DONE run/s); lambda was $HAVE_LAMBDA"
  say "  NEXT: export @070000, then the probe. THE PRE-REGISTERED GATE IS AT THE PROBE:"
  say "    run10-mg gave MLP +0.0578 / ridge -0.0187. A well-shaped objective should make the"
  say "    latent MORE linearly readable, so if RIDGE moves UP the diagnosis is confirmed;"
  say "    if ridge falls again, STOP before graft/policy and save the remaining ~45 GPU-h."
  say "  Also read flow_loss vs flow_loss_zero across the run (it sat AT the floor at 2k)."
elif [ "$HAVE_LAMBDA" != "NONE" ]; then
  say "GATE=CALIBRATED  lambda receipt exists: $HAVE_LAMBDA"
  say "  NEXT IS A HUMAN DECISION: submit the 70k teacher with"
  say "    sbatch --export=ALL,LAMBDA=\$(cat CALIB_LAMBDA_COMMIT.txt) train_lam_flow.sh"
  say "  (read lambda FROM THE RECEIPT, never retyped — that is what the 0.33x-3x band guards)"
elif [ "$SUBMIT" = "1" ]; then
  say "GATE=SUBMITTING stage 1 (lambda calibration, ~1-2 GPU-h)"
  OUT=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" \
    "cd $B && sbatch calibrate_lambda_flow.sh" 2>&1)
  say "  sbatch: $OUT"
else
  say "GATE=READY  slurm is up and nothing is queued; re-run with --submit to launch stage 1"
fi
