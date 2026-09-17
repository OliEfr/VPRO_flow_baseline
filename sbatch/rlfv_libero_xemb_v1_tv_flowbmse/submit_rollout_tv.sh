#!/bin/bash
# LIBERO 40-task rollout wave for one TEACHER-VARIANT policy (rlfv_libero_xemb_v1_tv, Oliver 2026-09-04).
# Same settings as the lam1o5 waves: EP100 / BS25 / async / osmesa / render5 / ckpt070000 / n_action_steps=10, worker-default
# rlfv3 image, eval seed 1000 (lerobot default; matches the existing SV/DV seed-1000 evals). Usage:
#   TEACHER=lam1o5_flowbmse POLICY_ID=<policy job> bash submit_rollout_tv.sh      (SEED=1001 to add a seed)
set -euo pipefail
: "${TEACHER:?}"; : "${POLICY_ID:?Set POLICY_ID to the trained policy job id (registered in the worker)}"
SCRIPT_DIR=/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse
WORKER=$SCRIPT_DIR/rollout_worker_tv.sh
LOG=$SCRIPT_DIR/submit_rollout_tv_$(date +%Y%m%d).log
CKPT_STEP=${CKPT_STEP:-070000}
SEED=${SEED:-1000}
N_ACTION_STEPS=10
MAX_QUEUED=300
POLICY_SHORT=withvideo_${TEACHER}_policy5
test -x "$WORKER"
grep -q "^  ${POLICY_ID})" "$WORKER" || { echo "POLICY_ID $POLICY_ID not registered in worker; run register_tv_policy.py first" >&2; exit 2; }
mkdir "$SCRIPT_DIR/.rollout_submit_${POLICY_ID}_c${CKPT_STEP}_s${SEED}.lock" 2>/dev/null || { echo "rollouts for $POLICY_ID c$CKPT_STEP s$SEED already submitted (lock exists)"; exit 0; }
while [ "$(squeue -u "$(whoami)" -h | wc -l)" -gt "$MAX_QUEUED" ]; do sleep 300; done
RUN_GROUP=$(date +%F)_tv_rollout_sqsh_${POLICY_ID}_rlfvxemb_${POLICY_SHORT}_nact${N_ACTION_STEPS}_ep100_bs25_async_osmesa_render5_ckpt${CKPT_STEP}_seed${SEED}
echo "RUN_GROUP=$RUN_GROUP" | tee -a "$LOG"
for SUITE in libero_object libero_spatial libero_goal libero_10; do
  for TASK_ID in 0 1 2 3 4 5 6 7 8 9; do
    job=$(sbatch --parsable \
      --export=ALL,POLICY_ID=$POLICY_ID,SUITE=$SUITE,TASK_ID=$TASK_ID,RUN_GROUP=$RUN_GROUP,CKPT_STEP=$CKPT_STEP,SEED=$SEED,N_ACTION_STEPS=$N_ACTION_STEPS,EPISODES_PER_TASK=100,EVAL_BATCH_SIZE=25,EVAL_USE_ASYNC_ENVS=true,MAX_EPISODES_RENDERED=5 \
      "$WORKER")
    printf '%s %s:t%s job=%s\n' "$POLICY_SHORT" "$SUITE" "$TASK_ID" "$job" >> "$LOG"
  done
done
echo "submitted 40 tasks for $POLICY_SHORT ($POLICY_ID, ckpt $CKPT_STEP, seed $SEED) -> $LOG"
echo "TV_ROLLOUTS_SUBMITTED $TEACHER $POLICY_ID"
