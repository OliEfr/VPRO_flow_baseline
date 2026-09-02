#!/bin/bash
# === MimicGen flow baseline (run10-mg) — latent SmolVLA policy on the flow teacher's labels ===
# Usage:  sbatch train_policy_2f_flow.sh
#         then, on TWO login nodes:  setsid nohup bash cancel_at_80k.sh <jobid> > cancel_<jobid>.log 2>&1 &
#
# Byte-identical to arm A's policy stage except the mix's labeled-pool stem (lamsingle -> lamflow).
# Same config file, same 2 GPU x bs40 = eff 80, same LEGACY mixer, same full fine-tune, same
# schedule. That is the whole point: if this arm differs from arm A anywhere but the latents it
# reads, the flow lever is no longer isolated.
#
# ### STOP PROTOCOL: TRAIN 100k, STOP AT 80k. ###
# STEPS stays 100000 because lerobot SILENTLY rescales the cosine when steps < decay_steps, with
# no opt-out, and train_config.json still shows the requested value -- so setting STEPS=80000
# would produce a different LR curve while looking identical on paper. The run is stopped
# externally by cancel_at_80k.sh once ckpt 080000 is fully written. `CANCELLED` IS SUCCESS here;
# a naive monitor reads it as failure.
# Run the watcher on TWO login nodes: on 2026-08-17 alogin1 went down mid-run and took the
# watcher with it; undetected, the policy would have run to 100k leaving no arm-A-comparable
# 80k checkpoint.
#
# VERIFY AT RUNTIME: 0 `Auto-scaling` lines in the log, `"steps": 100000` in each checkpoint's
# train_config.json, and a final `step:80K ... epch:2.16` matching arm A exactly.
#
# COST: arm A 14:43:25 / 29.45 GPU-h. Nothing about this arm changes the policy stage (the latent
# is the same [1,8] float32 shape from the same rows), so 1.0x is the expectation -- but the
# villa-X arm predicted 1.0x for this stage on LIBERO-plus and measured 1.11x, and reference+10%
# would have TIMEOUT'd it. -t 24:00:00 covers the un-cancelled case with margin.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 24:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --gres=gpu:2
#SBATCH -J mgxemb_policy2fbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN=run10
RUN_MODE=full
STEPS=100000; SAVE_FREQ=20000; SCHED_DECAY=99900; TF_DECAY=70000
EXPECT_LATENT_KEY=latent_labels.continuous_vector_latents
EXPECT_LATENT_DIM=8

SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
LR=$SCRATCH/cache/huggingface/lerobot
LAB=$SCRATCH/runs_lerobot/latent_labels
MIX=mix_run_flow.yaml
DS_REPO=oliver/mimicgen_allemb_default_lamfbmse_2f_labeled
DS_ROOT=$LAB/mimicgen_allemb_default_lamfbmse_2f_labeled
MODE=multitask

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_latent_smolvla_ea4d50d_20260626
# ⚠ THIS LINE WAS HARDCODED TO run10-mg's BUNDLE (`..._flow_zo`) in the copy this bundle was
# cloned from. Because MIX_PATH=$SCRIPT_DIR/$MIX, leaving it would have made run10b's policy
# train on run10-mg's `lamflow` labels -- a silent cross-arm blend that every guard downstream
# would have called OK. Caught by the rename audit, not by review.
# ***A hardcoded sibling path is a lever, and cloning a bundle inherits it.***
SCRIPT_DIR=$WD/sbatch/mimicgen_xemb_v1_2frame_flow_bmse
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
# Arm A's own policy config, unmodified and unforked: the only per-arm input is the mix.
CONFIG_PATH=$WD/sbatch/mimicgen_xemb_v1_2frame/latent_smolvla_mimicgen_policy_config.json
MIX_PATH=$SCRIPT_DIR/$MIX
# `_bmse_` so this arm's output dirs, checkpoints and eval result names cannot collide with
# run10-mg's `_flow_` ones.
RUN_NAME=mgxemb_${RUN}_bmse_2f_fullft_${MODE}_${RUN_MODE}
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

test -d "$LEROBOT_CODE_DIR/src"; test -d "$POLICY_CODE_DIR/src"; test -f "$CONFIG_PATH"; test -f "$MIX_PATH"
test -f "$DS_ROOT/meta/info.json"

# --- GUARD: mix lint. The loader reads root; a repo_id-only repoint silently trains on the wrong
# --- dataset (burned 42813604). And a single leftover _lamsingle_/_lamdino_ stem would train this
# --- arm partly on another arm's latents and produce a silent blend.
"$ENV_DIR/bin/python" - "$MIX_PATH" <<'PYEOF'
import os, sys, yaml
mix = yaml.safe_load(open(sys.argv[1]))
bad = [(s.get("name"), s["repo_id"], s.get("root"))
       for s in mix["sources"]
       if os.path.basename(s["repo_id"]) != os.path.basename(s.get("root") or "")]
if bad:
    for name, rid, root in bad:
        print(f"MIX_LINT_FAIL source={name}: repo_id={rid} root={root}", file=sys.stderr)
    sys.exit(1)
stale = [s.get("name") for s in mix["sources"] if "lamfbmse_2f_labeled" not in s["repo_id"]]
assert not stale, f"MIX_LINT_FAIL sources not pointing at the flow pool: {stale}"
assert len(mix["sources"]) == 6, f"MIX_LINT_FAIL expected 6 sources, got {len(mix['sources'])}"
print(f"MIX_LINT_OK: {len(mix['sources'])} sources, repo_id/root consistent, all on the flow pool")
PYEOF

# --- GUARD: mix EQUIVALENCE to arm A's. Weights and episode lists must be byte-identical once the
# --- stem is masked; only the labeled pool may differ. A silently reweighted mix would make this
# --- arm's number incomparable in a way no downstream check could see.
"$ENV_DIR/bin/python" - "$MIX_PATH" "$WD/sbatch/mimicgen_xemb_v1_2frame/mix_run3_single.yaml" <<'PYEOF'
import pathlib, sys
mine = pathlib.Path(sys.argv[1]).read_text().replace("_lamfbmse_2f_labeled", "_STEM_")
ref_path = pathlib.Path(sys.argv[2])
if not ref_path.exists():
    sys.exit(f"MIX_EQUIVALENCE_FAIL arm A's mix not found at {ref_path}")
ref = ref_path.read_text().replace("_lamsingle_2f_labeled", "_STEM_")
mine_l = [l for l in mine.splitlines() if not l.startswith("_note")]
ref_l = [l for l in ref.splitlines() if not l.startswith("_note")]
assert mine_l == ref_l, (
    "MIX_EQUIVALENCE_FAIL this mix differs from arm A's beyond the labeled stem "
    f"({sum(a != b for a, b in zip(mine_l, ref_l))} differing lines)")
print("MIX_EQUIVALENCE_OK weights and episode lists byte-identical to arm A's mix_run3_single.yaml")
PYEOF

# --- GUARDS on the config: the arm's identity, not just its shapes. ---
"$ENV_DIR/bin/python" - "$CONFIG_PATH" "$DS_ROOT" "$EXPECT_LATENT_KEY" "$EXPECT_LATENT_DIM" <<'PYEOF'
import json, pathlib, sys
cfg = json.loads(pathlib.Path(sys.argv[1]).read_text())
root = pathlib.Path(sys.argv[2])
expect_key, expect = sys.argv[3], int(sys.argv[4])
pol = cfg["policy"]

dim = pol.get("max_latent_dim")
assert dim == expect, f"LATENT_DIM_CHECK_FAIL max_latent_dim={dim}, expected {expect}"
print(f"LATENT_DIM_CHECK_OK max_latent_dim {dim}")

key = pol.get("latent_label_key")
assert key == expect_key, f"LATENT_KEY_CHECK_FAIL config latent_label_key is {key!r}, expected {expect_key!r}"
print(f"LATENT_KEY_CHECK_OK training on {key}")

info = json.loads((root / "meta" / "info.json").read_text())
shape = info["features"][key]["shape"]
assert list(shape) == [1, expect], f"SHAPE_CHECK_FAIL {key} shape {shape}, expected [1, {expect}]"
print(f"SHAPE_CHECK_OK {key} shape {shape}")

if bool(pol.get("normalize_latent_targets", False)) and str(
        pol.get("latent_normalization_source", "latent")) == "latent":
    stats = json.loads((root / "meta" / "stats.json").read_text())
    assert key in stats, f"LATENT_STATS_CHECK_FAIL no stats for {key!r} in meta/stats.json"
    std = stats[key]["std"]
    while isinstance(std, list) and std and isinstance(std[0], list):
        std = std[0]
    assert len(std) == expect, f"LATENT_STATS_CHECK_FAIL std has {len(std)} dims != {expect}"
    assert min(std) > 0.0, f"LATENT_STATS_CHECK_FAIL a std entry is 0 -> divide-by-eps: {min(std)}"
    print(f"LATENT_STATS_CHECK_OK {expect}-dim stats present, min std {min(std):.4f}")
PYEOF

# --- GUARD: schedule sanity. steps must be >= scheduler_decay_steps, else lerobot SILENTLY
# --- rescales the cosine and this stops being step-for-step comparable to arm A.
"$ENV_DIR/bin/python" - "$STEPS" "$SCHED_DECAY" "$TF_DECAY" <<'PYEOF'
import sys
steps, decay, tf = (int(x) for x in sys.argv[1:4])
assert steps >= decay, (
    f"SCHED_CHECK_FAIL steps={steps} < scheduler_decay_steps={decay}. lerobot would rescale the "
    "cosine silently and train_config.json would still show the requested value.")
assert tf < steps, f"SCHED_CHECK_FAIL latent_teacher_force_decay_steps={tf} >= steps={steps}"
print(f"SCHED_CHECK_OK steps={steps} decay={decay} tf_decay={tf} (cancel at 80k by the watcher)")
PYEOF

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$LEROBOT_CODE_DIR/src:$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export MUJOCO_GL=osmesa
export TORCH_HOME="$SCRATCH/cache/torch"
export TMPDIR="$SCRATCH/tmp"
export WANDB_CACHE_DIR="$SCRATCH/cache/wandb_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline PYTHONUNBUFFERED=1 NCCL_DEBUG=WARN
mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true
echo "POLICY $RUN_NAME mode=$MODE FULL-FT no-compile ds=$DS_REPO mix=$MIX_PATH (LEGACY, 100k, 2 GPU x bs40 = eff80, lr=1e-4, sched_decay=$SCHED_DECAY, tf_decay=$TF_DECAY, latent_conditioning=predicted, 8-d latent from the FLOW-SUPERVISED teacher)"

"$ENV_DIR/bin/accelerate" launch --multi_gpu --num_processes 2 --main_process_port "$MASTER_PORT" --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" \
  --dataset.repo_id="$DS_REPO" --dataset.root="$DS_ROOT" --dataset.mix_path="$MIX_PATH" \
  --dataset.mix_implementation=legacy \
  --policy.training_mode="$MODE" --policy.state_conditioning=never \
  --policy.freeze_vision_encoder=false --policy.train_expert_only=false \
  --policy.scheduler_decay_steps="$SCHED_DECAY" \
  --policy.latent_teacher_force_decay_steps="$TF_DECAY" \
  --job_name="$RUN_NAME" --output_dir="$OUTPUT_DIR" \
  --seed=1000 --steps="$STEPS" --save_freq="$SAVE_FREQ" --batch_size=40 --num_workers=20 \
  --env_eval_freq=0 --log_freq=50 \
  --wandb.enable=true --wandb.mode=offline --wandb.disable_artifact=true
echo "POLICY_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
