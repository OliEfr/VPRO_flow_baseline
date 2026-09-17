#!/bin/bash
# === TEACHER-VARIANT COPY 2026-09-04 (rlfv_libero_xemb_v1_tv) — derived from the SV chain script of the same
# name by derive_tv_scripts.py, then cloned verbatim into rlfv_libero_xemb_v1_tv_flowbmse by
# derive_tv_downstream.py (run14-lib). TEACHER = lam1o5_flowbmse. Recipe unchanged. ===
# === OLIVER COPY 2026-09-02 (rlfv_libero_xemb_v1_sv) — derived from Felix's train_latent_smolvla_rlfv2_1gpu_20260708.sh by
# derive_sv_scripts.py. READ side = Felix's tree (envs/code/dataset/images, read-only);
# WRITE side = Oliver's project/scratch. Recipe unchanged. ===
# DRAFT (2026-06-26) — NOT yet validated. Downstream latent SmolVLA policy for
# rlfv_libero_xemb_v1 on the rlfv2 (0.5.2) stack. Config-as-code: the model/policy
# definition lives in the checked-in JSON (--config_path, like the LAM); only the
# per-run wiring (labeled dataset + mix) and runtime (steps/output/...) are CLI overrides.
#
# Config:  latent_smolvla_rlfv_xemb_v1_policy_config_v052.json
#   (derived verbatim from the validated rlfv2 dk1 latent_smolvla train_config.json,
#    jobs 42524294/95; DK1 embodiment specifics removed — use_relative_actions=false,
#    LIBERO image+wrist video keys; input/output_features auto-derived from the dataset.)
#
# Matrix:  lamN->policyM, with existing validated arms lam1×policy1, lam1×policy5,
# lam5×policy5 and generated policy10/policy20 arms.
# Usage:   LAM=lam1 POLICY=policy10 STATE_COND=never RUN_MODE=smoke sbatch train_latent_smolvla_rlfv2_1gpu_20260708.sh
#
# Data wiring (resolved): labels the POOLED allemb (label_export_lam_rlfv2_20260626.sh),
# and trains on the POOLED policy mix rlfv_libero_xemb_v1__<POLICY>__<LAM>.pooled.yaml
# (all sources -> the one labeled allemb export; franka=action+latent, iiwa/kinova3=latent-only).
# 1-GPU variant prepared 2026-07-08 for larger policy budgets. It defaults to
# BATCH=64 so the effective batch matches the historical 4-GPU x batch16 runs.
# Keep the standard LIBERO policy loader rule: 20 dataloader workers per GPU.
# Gate the full run behind RUN_MODE=smoke (200 steps).
# Open choice: latent_teacher_force (delay 0 / decay 50000 here) vs the prior LIBERO standard.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J rlfvxemb_tv_policy_1gpu
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
: "${LAM:?Set LAM to lam1o5_flowbmse}"
: "${POLICY:?Set POLICY to policy1, policy5, policy10, or policy20}"
STATE_COND=${STATE_COND:-never}
RUN_MODE=${RUN_MODE:-full}
LR=${LR:-1e-4}
# ALWAYS use the legacy mixer (project rule 2026-07-20); override only for explicit mixer experiments.
MIX_IMPL=${MIX_IMPL:-legacy}
SCHED_DECAY=${SCHED_DECAY:-99900}
LAM_JOB_OVERRIDE=${LAM_JOB_OVERRIDE:-}
MIX_PATH_OVERRIDE=${MIX_PATH_OVERRIDE:-}
DATASET_REPO_ID_OVERRIDE=${DATASET_REPO_ID_OVERRIDE:-}
RUN_NAME_SUFFIX=${RUN_NAME_SUFFIX:-}
TRAIN_SEED=${TRAIN_SEED:-1000}
BATCH=${BATCH:-64}
WORKERS=${WORKERS:-20}
case "$RUN_MODE" in smoke) STEPS=200; SAVE_FREQ=200;; full) STEPS=${STEPS:-100000}; SAVE_FREQ=${SAVE_FREQ:-20000};; *) echo "bad RUN_MODE=$RUN_MODE"; exit 1;; esac
case "$LAM" in
  lam1o5_flowbmse) : "${LAM_JOB_OVERRIDE:?Set LAM_JOB_OVERRIDE for $LAM}"; LAM_JOB=$LAM_JOB_OVERRIDE;;
  *) echo "bad LAM=$LAM"; exit 1;;
esac
if [[ -n "$LAM_JOB_OVERRIDE" ]]; then
  LAM_JOB=$LAM_JOB_OVERRIDE
fi

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2   # READ-ONLY: envs, code, dataset, images
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH_ROOT=/gpfs/scratch/ehpc637/oliver_hausdorfer
ENV_DIR=$FELIX_ROOT/envs/rlfv2
CODE_DIR=$FELIX_ROOT/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_latent_smolvla_ea4d50d_20260626
SCRIPT_DIR=/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse
SLURM_LOG_DIR=$SCRATCH_ROOT/runs_lerobot/outputs/slurm
RUN_DATE=$(date +%F)

CONFIG_PATH=$SCRIPT_DIR/latent_smolvla_rlfv_xemb_v1_policy_config_v052.json
# pooled policy mix (synced from rlfv-experiments/libero/mixes); all sources -> pooled labeled export
MIX_PATH=$SCRIPT_DIR/rlfv_libero_xemb_v1__${POLICY}__${LAM}.pooled.yaml
# pooled latent-labeled dataset for this LAM (from label_export_lam_rlfv2_20260626.sh)
DATASET_REPO_ID=oliver_hausdoerfer/libero_allemb_fourcam_fullfail_${LAM}_${LAM_JOB}_ckpt070000_idx0_labeled
if [[ -n "$MIX_PATH_OVERRIDE" ]]; then
  MIX_PATH=$MIX_PATH_OVERRIDE
fi
if [[ -n "$DATASET_REPO_ID_OVERRIDE" ]]; then
  DATASET_REPO_ID=$DATASET_REPO_ID_OVERRIDE
fi

RUN_NAME=rlfvxemb_${LAM}_${POLICY}_latent_smolvla_state_${STATE_COND}_${RUN_MODE}_1gpu
if [[ -n "$RUN_NAME_SUFFIX" ]]; then
  RUN_NAME=${RUN_NAME}_${RUN_NAME_SUFFIX}
fi
OUTPUT_DIR=$SCRATCH_ROOT/runs_lerobot/outputs/train/$RUN_DATE/${SLURM_JOB_ID}_${RUN_NAME}
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

test -d "$LEROBOT_CODE_DIR/src"; test -d "$POLICY_CODE_DIR/src"; test -f "$CONFIG_PATH"; test -f "$MIX_PATH"
# --- pre-flight (Oliver rule, st07-cluster-workflow): the loader reads root:, repo_id is a label;
#     a repo_id-only repoint silently trains on the OLD dataset. Abort unless every source agrees. ---
"$ENV_DIR/bin/python" - "$MIX_PATH" "$DATASET_REPO_ID" <<'PYEOF'
import os, sys, yaml
mix = yaml.safe_load(open(sys.argv[1])); ds = sys.argv[2]
roots = set()
for s in mix["sources"]:
    r, rid = s["root"], s["repo_id"]
    assert os.path.basename(r) == os.path.basename(rid), f"MIX_LINT_FAIL {s['name']}: root {r} vs repo_id {rid}"
    assert os.path.isfile(f"{r}/meta/info.json"), f"MIX_LINT_FAIL {s['name']}: root missing {r}"
    assert "felix_minzenmay2" not in r, f"MIX_LINT_FAIL {s['name']}: still points at Felix: {r}"
    roots.add(r)
assert len(roots) == 1 and os.path.basename(next(iter(roots))) == os.path.basename(ds), f"MIX_LINT_FAIL roots {roots} vs dataset {ds}"
print("MIX_LINT_OK", len(mix["sources"]), "sources ->", next(iter(roots)))
PYEOF

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$LEROBOT_CODE_DIR/src:$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH_ROOT/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH_ROOT/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH_ROOT/cache/huggingface/datasets/$SLURM_JOB_ID"
export LIBERO_CONFIG_PATH="$FELIX_ROOT/runs_root/cache/libero_config"
export MUJOCO_GL=osmesa
export TORCH_HOME="$SCRATCH_ROOT/cache/torch"
export TMPDIR="$SCRATCH_ROOT/tmp"
export WANDB_CACHE_DIR="$SCRATCH_ROOT/cache/wandb_cache"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export NCCL_DEBUG=WARN
mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
test -f "$HF_LEROBOT_HOME/$DATASET_REPO_ID/meta/info.json" || { echo "DATASET_STUB_MISSING $HF_LEROBOT_HOME/$DATASET_REPO_ID" >&2; exit 3; }
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true

echo "POLICY $RUN_NAME  config=$CONFIG_PATH  ds=$DATASET_REPO_ID  mix=$MIX_PATH batch=$BATCH workers=$WORKERS effective_batch=$BATCH"

"$ENV_DIR/bin/accelerate" launch \
  --num_processes 1 \
  --main_process_port "$MASTER_PORT" \
  --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" \
  --dataset.repo_id="$DATASET_REPO_ID" \
  --dataset.mix_path="$MIX_PATH" \
  --dataset.mix_implementation="$MIX_IMPL" \
  --policy.state_conditioning="$STATE_COND" \
  --policy.optimizer_lr="$LR" \
  --policy.scheduler_decay_steps="$SCHED_DECAY" \
  --job_name="$RUN_NAME" \
  --output_dir="$OUTPUT_DIR" \
  --seed="$TRAIN_SEED" \
  --steps="$STEPS" \
  --save_freq="$SAVE_FREQ" \
  --batch_size="$BATCH" \
  --num_workers="$WORKERS" \
  --env_eval_freq=0 \
  --log_freq=50 \
  --wandb.enable=true \
  --wandb.mode=offline \
  --wandb.disable_artifact=true

echo "POLICY_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
