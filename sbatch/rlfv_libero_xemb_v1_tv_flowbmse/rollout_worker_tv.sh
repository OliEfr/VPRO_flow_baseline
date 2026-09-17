#!/bin/bash
# === OLIVER COPY 2026-09-02 (rlfv_libero_xemb_v1_sv) — derived from Felix's rollout_rlfvxemb_policy_task_ep100_bs25_render5_sqsh_20260629.sh by
# derive_sv_scripts.py. READ side = Felix's tree (envs/code/dataset/images, read-only);
# WRITE side = Oliver's project/scratch. Recipe unchanged. ===
# Single-task LIBERO rollout for rlfv_libero_xemb_v1 policies using the validated
# rlfv3/rlfv4 LIBERO SquashFS runtime. EP100, BS25, async envs, render5, image+wrist,
# n_action_steps=50.
# TEACHER-VARIANT copy 2026-09-04 (rollout_worker_tv.sh, from rollout_worker_ms.sh): adds SEED (--seed), the DV felixcopy registry entry,
# and ckpt/seed in run names. Usage: POLICY_ID=<job> SUITE=libero_object TASK_ID=0 CKPT_STEP=070000 SEED=1001 sbatch ...
# POLICY_ID registry below (exit 2 on unknown); SUITE in {libero_object,libero_spatial,libero_goal,libero_10}; TASK_ID=0..9.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 04:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J rollout_rlfvxemb_sqsh
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail

: "${POLICY_ID:?Set POLICY_ID (see registry in this script)}"
: "${SUITE:?Set SUITE, e.g. libero_spatial}"
: "${TASK_ID:?Set TASK_ID, e.g. 0}"

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2   # READ-ONLY: code, image, LIBERO_multiView, runtime_patches, libero_config
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH_ROOT=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_ROOT=$FELIX_ROOT/code
LEROBOT_CODE_DIR=$CODE_ROOT/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_ROOT/lerobot_policy_latent_smolvla_ea4d50d_20260626
LAM_CODE_DIR=$CODE_ROOT/lerobot_policy_lam_plain_c6014f8_20260626
LIBERO_CODE_DIR=$CODE_ROOT/LIBERO_multiView
RUNTIME_PATCH_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/runs_root/runs_lerobot/sbatch/rlfv_libero_xemb_v1/runtime_patches   # Felix's mj_fullM sitecustomize (readable)
IMAGE=${IMAGE:-$FELIX_ROOT/rlfv3_libero_rootprefix_xz_containerish_20260629.sqsh}   # worker default, same as the lam1o5/t47 waves
SLURM_LOG_DIR=$SCRATCH_ROOT/runs_lerobot/outputs/slurm

CKPT_STEP=${CKPT_STEP:?Set CKPT_STEP, e.g. 070000}
SEED=${SEED:?Set SEED, e.g. 1001 (lerobot default is 1000)}
case "$POLICY_ID" in
  # --- POLICY_ID registry (Oliver, rlfv_libero_xemb_v1_tv). register_tv_policy.py appends blocks above the marker. ---
  45408565)
    POLICY_SHORT=withvideo_lam1o5_side_policy5
    RUN_DIR=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/2026-09-04/45408565_rlfvxemb_lam1o5_side_policy5_latent_smolvla_state_never_full_1gpu_withvideo_lam1o5_side_h5_legacy_lr2e4_70k_lamseed1003
    ;;
  45468971)
    POLICY_SHORT=withvideo_lam1o5_flowbmse_policy5
    RUN_DIR=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/2026-09-06/45468971_rlfvxemb_lam1o5_flowbmse_policy5_latent_smolvla_state_never_full_1gpu_withvideo_lam1o5_flowbmse_h5_legacy_lr2e4_70k_lamseed1003
    ;;
  # __TV_REGISTRY_MARKER__
  45351537)
    POLICY_SHORT=withvideo_lam1o5_sv_policy5
    RUN_DIR=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/2026-09-03/45351537_rlfvxemb_lam1o5_sv_policy5_latent_smolvla_state_never_full_1gpu_withvideo_lam1o5_sv_h5_legacy_lr2e4_70k_lamseed1003
    ;;
  44161096)
    # DV reference (Felix's t71 withvideo policy). Weights are 0600 in Felix's tree -> evaluated from the
    # md5-verified copy made via tum205310 on 2026-09-04 (MD5_expected.txt / MD5_copy.txt in RUN_DIR).
    POLICY_SHORT=withvideo_lam1o5_dv_policy5_felixcopy
    RUN_DIR=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/2026-08-04_felixcopy/44161096_rlfvxemb_lam1_policy5_latent_smolvla_state_never_full_1gpu_withvideo_lam1o5_lib90t71_h5_legacy_lr2e4_70k_felixcopy
    ;;
  *)
    echo "Unknown POLICY_ID=$POLICY_ID" >&2
    exit 2
    ;;
esac

CHECKPOINT_PATH=$RUN_DIR/checkpoints/$CKPT_STEP/pretrained_model
test -r "$CHECKPOINT_PATH/model.safetensors" || { echo "CKPT_UNREADABLE $CHECKPOINT_PATH" >&2; exit 3; }
RUN_GROUP=${RUN_GROUP:-2026-06-29_rollout_sqsh_${POLICY_ID}_rlfvxemb_${POLICY_SHORT}_nact50_ep100_bs25_async_osmesa_render5_ckpt100000}
EPISODES_PER_TASK=${EPISODES_PER_TASK:-100}
EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-25}
EVAL_USE_ASYNC_ENVS=${EVAL_USE_ASYNC_ENVS:-true}
MAX_EPISODES_RENDERED=${MAX_EPISODES_RENDERED:-5}
N_ACTION_STEPS=${N_ACTION_STEPS:-50}
RUN_NAME=rollout_${POLICY_ID}_${POLICY_SHORT}_nact${N_ACTION_STEPS}_ckpt${CKPT_STEP}_seed${SEED}_${SUITE}_t${TASK_ID}_sqsh_render5
OUTPUT_ROOT=$SCRATCH_ROOT/runs_lerobot/outputs/eval_split/$RUN_GROUP/${SLURM_JOB_ID}_${RUN_NAME}
TASK_IDS=[$TASK_ID]

CAMERA_NAME="agentview_image,robot0_eye_in_hand_image"
RENAME_MAP='{"observation.images.image2": "observation.images.wrist_image"}'

test -f "$IMAGE"
test -d "$CHECKPOINT_PATH"
test -f "$CHECKPOINT_PATH/model.safetensors"
test -f "$CHECKPOINT_PATH/config.json"
test -d "$LEROBOT_CODE_DIR/src"
test -d "$POLICY_CODE_DIR/src"
test -d "$LAM_CODE_DIR/src"
test -f "$LIBERO_CODE_DIR/libero/__init__.py"
test -f "$RUNTIME_PATCH_DIR/sitecustomize.py"

module load ffmpeg/7.0.1-gcc
module load singularity/3.11.5

JOB_TMP=${JOB_TMP:-$SCRATCH_ROOT/tmp/rlfvxemb_sqsh_${SLURM_JOB_ID}}
HOME_DIR=$JOB_TMP/home
HF_DATASETS_CACHE=$SCRATCH_ROOT/cache/huggingface/datasets/$SLURM_JOB_ID
mkdir -p \
  "$SLURM_LOG_DIR" \
  "$OUTPUT_ROOT" \
  "$HF_DATASETS_CACHE" \
  "$HOME_DIR" \
  "$JOB_TMP/xdg" \
  "$JOB_TMP/matplotlib" \
  "$JOB_TMP/numba"

PYTHONPATH_VALUE="$RUNTIME_PATCH_DIR:$LIBERO_CODE_DIR:$LEROBOT_CODE_DIR/src:$POLICY_CODE_DIR/src:$LAM_CODE_DIR/src"
LD_VALUE="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:/.singularity.d/libs:/lib:/lib64"

SINGULARITY_EXEC=(
  singularity exec --nv
  -B /lib64:/lib64,/gpfs:/gpfs,/apps:/apps
  --env PYTHONPATH="$PYTHONPATH_VALUE"
  --env LD_LIBRARY_PATH="$LD_VALUE"
  --env PATH="$PATH"
  --env HOME="$HOME_DIR"
  --env XDG_CACHE_HOME="$JOB_TMP/xdg"
  --env MPLCONFIGDIR="$JOB_TMP/matplotlib"
  --env NUMBA_CACHE_DIR="$JOB_TMP/numba"
  --env HF_HOME="$SCRATCH_ROOT/cache/huggingface"
  --env HF_HUB_CACHE="$SCRATCH_ROOT/cache/huggingface/hub"
  --env HF_LEROBOT_HOME="$SCRATCH_ROOT/cache/huggingface/lerobot"
  --env HF_DATASETS_CACHE="$HF_DATASETS_CACHE"
  --env LIBERO_CONFIG_PATH="$FELIX_ROOT/runs_root/cache/libero_config"
  --env MUJOCO_GL=osmesa
  --env TMPDIR="$JOB_TMP"
  --env TORCH_HOME="$SCRATCH_ROOT/cache/torch"
  --env HF_HUB_OFFLINE=1
  --env HF_DATASETS_OFFLINE=1
  --env TRANSFORMERS_OFFLINE=1
  --env PYTHONUNBUFFERED=1
  --env PYTHONNOUSERSITE=1
)

scontrol update JobId="$SLURM_JOB_ID" JobName="ms_${POLICY_ID}_c${CKPT_STEP}_s${SEED}_${SUITE}_t${TASK_ID}" >/dev/null 2>&1 || true

echo "$CHECKPOINT_PATH" > "$OUTPUT_ROOT/checkpoint_path.txt"
printf '%s\n' "$POLICY_ID" > "$OUTPUT_ROOT/policy_id.txt"
printf '%s\n' "$POLICY_SHORT" > "$OUTPUT_ROOT/policy_short.txt"
printf '%s\n' "$SUITE" > "$OUTPUT_ROOT/suite.txt"
printf '%s\n' "$TASK_ID" > "$OUTPUT_ROOT/task_id.txt"
printf '%s\n' "$EPISODES_PER_TASK" > "$OUTPUT_ROOT/n_episodes.txt"
printf '%s\n' "$EVAL_BATCH_SIZE" > "$OUTPUT_ROOT/eval_batch_size.txt"
printf '%s\n' "$EVAL_USE_ASYNC_ENVS" > "$OUTPUT_ROOT/eval_use_async_envs.txt"
printf '%s\n' "$N_ACTION_STEPS" > "$OUTPUT_ROOT/n_action_steps.txt"
printf '%s\n' "$SEED" > "$OUTPUT_ROOT/seed.txt"
printf '%s\n' "$CKPT_STEP" > "$OUTPUT_ROOT/ckpt_step.txt"
printf '%s\n' "$CAMERA_NAME" > "$OUTPUT_ROOT/camera_name.txt"
printf '%s\n' "$RUN_GROUP" > "$OUTPUT_ROOT/run_group.txt"
printf '%s\n' "$IMAGE" > "$OUTPUT_ROOT/sqsh_image.txt"
printf '%s\n' "$PYTHONPATH_VALUE" > "$OUTPUT_ROOT/pythonpath.txt"
printf '%s\n' "$LD_VALUE" > "$OUTPUT_ROOT/ld_library_path.txt"
printf '%s\n' "$JOB_TMP" > "$OUTPUT_ROOT/job_tmp.txt"
printf '%s\n' "$RUNTIME_PATCH_DIR/sitecustomize.py" > "$OUTPUT_ROOT/sitecustomize_patch.txt"

echo "START $(date -u +%FT%TZ) host=$(hostname) policy=$POLICY_ID ckpt=$CKPT_STEP seed=$SEED suite=$SUITE task=$TASK_ID image=$IMAGE"

"${SINGULARITY_EXEC[@]}" "$IMAGE" /bin/python - <<'PY'
import os
import libero
from libero.libero import get_libero_path

print("LIBERO_IMPORT_OK", libero.__file__, get_libero_path("datasets"))
print("MUJOCO_GL", os.environ.get("MUJOCO_GL"))
PY

"${SINGULARITY_EXEC[@]}" "$IMAGE" /bin/python "$LEROBOT_CODE_DIR/src/lerobot/scripts/lerobot_eval.py" \
  --policy.path="$CHECKPOINT_PATH" \
  --policy.n_action_steps="$N_ACTION_STEPS" \
  --seed="$SEED" \
  --env.type=libero \
  --env.task="$SUITE" \
  --env.task_ids="$TASK_IDS" \
  --env.max_parallel_tasks=1 \
  --env.camera_name="$CAMERA_NAME" \
  --eval.n_episodes="$EPISODES_PER_TASK" \
  --eval.batch_size="$EVAL_BATCH_SIZE" \
  --eval.use_async_envs="$EVAL_USE_ASYNC_ENVS" \
  --max_episodes_rendered="$MAX_EPISODES_RENDERED" \
  --rename_map="$RENAME_MAP" \
  --output_dir="$OUTPUT_ROOT"

echo "DONE $(date -u +%FT%TZ) output=$OUTPUT_ROOT"
