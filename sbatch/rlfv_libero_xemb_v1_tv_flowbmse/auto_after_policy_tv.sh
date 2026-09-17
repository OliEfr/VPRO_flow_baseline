#!/bin/bash
# Post-policy automation for the SV chain (Oliver, 2026-09-02): when the policy job is COMPLETED
# (3 consecutive sacct reads; empty read = UNKNOWN, keep waiting) -> register it in the worker ->
# submit the 40 rollouts (lock-guarded, idempotent) -> when 40 eval_info.json exist -> aggregate.
# TEACHER-VARIANT copy 2026-09-04. Usage: setsid nohup bash auto_after_policy_tv.sh <TEACHER> <POLICY_FULL_JOB> > auto_after_policy_tv_<T>.out 2>&1 &
set -uo pipefail
T=${1:?teacher}; J=${2:?policy job id}
SB=/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse; cd "$SB"
EVAL=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/eval_split
PY=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2/bin/python
ok=0
while :; do
  st=$(sacct -j "$J" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')
  case "$st" in
    COMPLETED) ok=$((ok+1)); [ $ok -ge 3 ] && break;;
    FAILED|CANCELLED*|TIMEOUT|OUT_OF_MEMORY|NODE_FAIL|PREEMPTED) echo "$(date -u +%FT%TZ) POLICY_$st — stopping"; exit 1;;
    *) ok=0;;
  esac
  sleep 300
done
echo "$(date -u +%FT%TZ) policy $J COMPLETED x3"
grep -q "^  ${J})" rollout_worker_tv.sh || $PY register_tv_policy.py "$T" "$J" || exit 1
TEACHER=$T POLICY_ID=$J bash submit_rollout_tv.sh
while :; do
  n=$(find "$EVAL" -path "*_${J}_*" -name eval_info.json 2>/dev/null | wc -l)
  # jobs are renamed at runtime (rollout_<POLICY>_<suite>_t<k>_sqsh); use full-width %j, not the truncated default
  q=$(squeue -u "$(whoami)" -h -o "%j" 2>/dev/null | grep -c "^ms_${J}_"); qa=$(squeue -u "$(whoami)" -h -o "%j" 2>/dev/null | grep -c "^rollout_rlfvxemb_sqsh$")
  echo "$(date -u +%FT%TZ) eval_info=$n/40 rollout jobs queued/running=$((q+qa))"
  [ "$n" -ge 40 ] && break
  [ "$n" -lt 40 ] && [ $((q+qa)) -eq 0 ] && { sleep 600; n2=$(find "$EVAL" -path "*_${J}_*" -name eval_info.json 2>/dev/null | wc -l); [ "$n2" -ge 40 ] && break; echo "ROLLOUTS_INCOMPLETE $n2/40 with nothing queued — inspect slurm logs"; exit 1; }
  sleep 600
done
python3 aggregate_tv.py --partial | tee -a aggregate_tv.out
echo "TV_PIPELINE_DONE $T $J $(date -u +%FT%TZ)"
