#!/bin/bash
# === MimicGen flow baseline (run10-mg) — LAMBDA CALIBRATION for the flow loss (2k steps) ===
#
# Purpose: pick flow_decoder_weight for the real teacher. Runs the exact training recipe for
# 2,000 steps with the gradient diagnostic on, then reports the lambda that equalizes the two
# objectives at the shared latent.
#
# ### WHY WE CALIBRATE AT ALL, WHEN LAOF DOES NOT. ###
#   Read from their source (github.com/XizoB/LAOF @ 29c8d97, stage1_idm_flowdecoder.py:69-72):
#       loss = wm_loss + vq_loss + fm_loss
#   There is NO weight on the flow term anywhere in that repo — not a config key, not a
#   multiplier, not a schedule. Grepped for all of them. Their paper's "L = L_recon + L_flow" is
#   literally what runs, 1.0/1.0.
#   That is defensible for THEM because both terms are MSE over identically-shaped (B,3,64,64)
#   tensors in the same [-0.5, 0.5] space (tfrecord_data_loader.py:47-48 normalizes obs and flow
#   identically). Their de-facto weight is hidden in the DATA instead: a per-environment sigma
#   clip (sample_datasets_with_opticalflow_sam_masknums.py:694-701, 0.004..0.02 — a 5x hand-tuned
#   spread) and a LangSAM mask that zeroes the background, making the flow target mostly constant
#   and its loss naturally much smaller than the reconstruction's.
#   We deliberately kept neither of those knobs (no per-env clipping, no SAM masking — MimicGen's
#   agentview is static and distractor-free). So our two terms are NOT commensurate by
#   construction, and copying "1.0" would not reproduce their balance, it would just pick an
#   arbitrary one. Calibrating is the faithful translation of their design, not a departure.
#
# WHY GRADIENT NORM, NOT LOSS MAGNITUDE. The two terms have different curvature and output scale,
#   so equal loss values do not mean equal influence. Reconstruction and flow reach the encoder
#   ONLY through the difference latent (both decoders read a DETACHED first-frame context), so the
#   ratio of their gradient norms AT THAT LATENT is exactly their relative pull on the IDM.
#   lambda_balanced = |g_recon| / |g_flow|.
#
# READ THE TRAJECTORY, NOT ONE STEP. lambda_balanced moves as the head fits: at step 0 the flow
#   decoder is random, so g_flow is large and lambda_balanced small. Report the median over the
#   last quarter. The CLAM arms measured a ~159x sample-to-sample spread on the analogous ratio,
#   so treat the output as an ORDER OF MAGNITUDE, one significant figure.
#
# THIS ARM COMMITS suggested/10, NOT suggested. On LIBERO-plus, grounding at ~balanced LOST 10.81
#   points; at balanced/10 it came back to a null. The MimicGen CLAM sibling used balanced/10 and
#   tied. So the number to carry into train_lam_flow.sh is CALIB_LAMBDA_COMMIT.
#
# NOTHING CARRIES ACROSS SETUPS. MimicGen's balanced beta was 14x LIBERO-plus's for the CLAM arm.
#   A calibrated constant belongs to a (benchmark, target, architecture) triple. This is a
#   different target again — re-measuring is the whole point of this job.
#
# The diagnostic costs two extra partial backwards per step, so it is OFF for the real teacher.
#
# Usage:  sbatch calibrate_lambda_flow.sh
#         sbatch --export=ALL,STEPS=4000 calibrate_lambda_flow.sh
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J mgxemb_bmse_calib
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN_SET=mimicgen_xemb_v1_2frame_flow_bmse
SEED=1000
STEPS=${STEPS:-2000}
LAMBDA=${LAMBDA:-0.5}         # measurement is lambda-independent; < 1 so LAMBDA_CHECK semantics match
NPROC=4
BATCH=32                      # PER RANK -> effective 128, same as the real teacher
WORKERS=${WORKERS:-20}
CACHE_SIZE=${CACHE_SIZE:-20}
EXPECT_EPISODES=9750
EXPECT_ODI="[0, 5]"
EXPECT_CAMERA=observation.images.frontview
EXPECT_FLOW_KEY=flow_labels.raft_dt5
EXPECT_FLOW_NORM_SCALE=1.650974

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/${FLOW_CODE_STEM:-lerobot_policy_lam_plain_flow_3da8dc0_20260902}
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/mimicgen_lam_flow_train_config.json
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
RUN_NAME=mgxemb_flow_calib_$((STEPS/1000))k
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

test -d "$LEROBOT_CODE_DIR/src"; test -d "$POLICY_CODE_DIR/src"; test -f "$CONFIG_PATH"

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export WANDB_CACHE_DIR="$SCRATCH/cache/wandb_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
echo "CALIBRATE $RUN_NAME (${NPROC}x${BATCH}=$((NPROC * BATCH)) eff, ${STEPS} steps) -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

# --- GUARDS (same constants as the teacher; a lambda measured against the wrong window, camera
# --- or target scale is a number for a different arm) ---
python - "$CONFIG_PATH" "$POLICY_CODE_DIR" "$EXPECT_EPISODES" "$EXPECT_ODI" "$EXPECT_CAMERA" \
         "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" "$LAMBDA" <<'PYEOF'
import json, sys
from pathlib import Path
import lerobot_policy_lam_plain as pkg
from lerobot_policy_lam_plain.configuration_lam import LAMConfig

cfg_path, code_dir, exp_eps, exp_odi, exp_cam, exp_flow_key, exp_scale, lam = sys.argv[1:9]

loaded = Path(pkg.__file__).resolve()
expected_root = Path(code_dir).resolve()
assert str(loaded).startswith(str(expected_root)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}, expected under {expected_root}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

raw = json.load(open(cfg_path))
# See train_lam_flow.sh: flow_decoder_weight is never committed to the config JSON, and
# __post_init__ rejects weight<=0 while the gate is on -- so constructing from the JSON alone
# raises before a single check prints, silently disarming this whole block. Inject the lambda
# this job will run with. (Here it is only a placeholder: the gradient-norm RATIO the
# calibration measures is lambda-independent by construction.)
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
policy_kwargs["flow_decoder_weight"] = float(lam)
cfg = LAMConfig(**policy_kwargs)

odi = cfg.observation_delta_indices
assert odi == json.loads(exp_odi), f"WINDOW_CHECK_FAIL got {odi}"
print(f"WINDOW_CHECK_OK observation_delta_indices={odi}")

cams = [exp_cam]
assert cfg.camera_keys == cams, f"CAMERA_CHECK_FAIL {cfg.camera_keys} != {cams}"
assert raw["dataset"]["video_keys_to_load"] == cams, "CAMERA_CHECK_FAIL video_keys_to_load"
assert cfg.dual_view_augmentation is False, "CAMERA_CHECK_FAIL dual_view_aug should be off"
print(f"CAMERA_CHECK_OK single view: {cams}")

eps = raw["dataset"]["episodes"]
assert len(eps) == int(exp_eps), f"BUDGET_CHECK_FAIL {len(eps)} != {exp_eps}"
assert eps == sorted(set(eps)), "BUDGET_CHECK_FAIL episodes not sorted/unique"
print(f"BUDGET_CHECK_OK {len(eps)} teacher episodes")

assert cfg.use_flow_decoder is True, "FLOW_CHECK_FAIL use_flow_decoder is off"
assert cfg.flow_label_key == exp_flow_key, f"FLOW_CHECK_FAIL flow_label_key={cfg.flow_label_key!r}"
assert f"{cfg.flow_norm_scale:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_CHECK_FAIL flow_norm_scale={cfg.flow_norm_scale} != {exp_scale} -- calibrating against "
    f"a different target scale hands the teacher a lambda for a different objective")
# run10b: calibrating under the WRONG shape would hand the teacher a lambda for a different
# objective -- the same failure mode the flow_norm_scale assert above exists to prevent, and a
# worse one here because the gradient scales of smooth_l1 and bounded_mse are unrelated.
assert getattr(cfg, "flow_loss_shape", "smooth_l1") == "bounded_mse", (
    f"SHAPE_CHECK_FAIL flow_loss_shape={getattr(cfg, 'flow_loss_shape', '<absent>')!r}, expected "
    f"'bounded_mse'. A lambda calibrated under a different shape is not transferable.")
assert abs(float(getattr(cfg, "flow_clip_px", 0.0)) - 3.62) < 1e-9, (
    f"SHAPE_CHECK_FAIL flow_clip_px={getattr(cfg, 'flow_clip_px', '<absent>')!r}, expected 3.62")
print(f"FLOW_CHECK_OK key={cfg.flow_label_key} norm_scale={cfg.flow_norm_scale:.6f} "
      f"shape={cfg.flow_loss_shape} clip_px={float(cfg.flow_clip_px)} "
      f"(config diagnostics={cfg.flow_diagnostics}; this job also forces them on via CLI)")
PYEOF

"$ENV_DIR/bin/accelerate" launch --multi_gpu --num_processes "$NPROC" --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --policy.flow_diagnostics=true \
  --policy.flow_decoder_weight="$LAMBDA" \
  --job_name="$RUN_NAME" --output_dir="$OUTPUT_DIR" \
  --seed="$SEED" --steps="$STEPS" --batch_size="$BATCH" --num_workers="$WORKERS" \
  --save_checkpoint=false --log_freq=50 \
  --wandb.enable=false

# --- report ---
# lerobot logs to STDERR (banners go to stdout), so the diagnostic lines land in the .err file.
# Grep both rather than assume.
echo "CALIB_REPORT reading FLOW_DIAG lines for job $SLURM_JOB_ID"
python - "$SLURM_LOG_DIR" "$SLURM_JOB_ID" "$SCRIPT_DIR/CALIB_LAMBDA_COMMIT.txt" <<'PYEOF'
import glob, pathlib, re, statistics, sys
log_dir, job = sys.argv[1], sys.argv[2]
lines = []
for path in glob.glob(f"{log_dir}/{job}_*.out") + glob.glob(f"{log_dir}/{job}_*.err"):
    with open(path, errors="replace") as fh:
        lines += [ln for ln in fh if "FLOW_DIAG" in ln]
pat = re.compile(r"step=(\d+) g_recon=(\S+) g_flow=(\S+) lambda_balanced=(\S+) flow_loss=(\S+)")
rows = [tuple(m.groups()) for ln in lines if (m := pat.search(ln))]
if not rows:
    print("CALIB_FAIL no FLOW_DIAG lines found -- was flow_diagnostics actually on?")
    raise SystemExit(1)
rows.sort(key=lambda r: int(r[0]))
steps = [int(r[0]) for r in rows]
floss = [float(r[4]) for r in rows]

print(f"CALIB_REPORT {len(rows)} samples, steps {steps[0]}..{steps[-1]}")
cut = max(1, len(rows) // 4)
tail = rows[-cut:]
tail_lambda = sorted(float(r[3]) for r in tail)
med = statistics.median(tail_lambda)
print(f"CALIB_REPORT lambda_balanced over the last {len(tail)} samples "
      f"(steps {tail[0][0]}..{tail[-1][0]}): median {med:.4e}, "
      f"p25 {tail_lambda[len(tail_lambda) // 4]:.4e}, p75 {tail_lambda[3 * len(tail_lambda) // 4]:.4e}")
print(f"CALIB_REPORT flow_loss first {floss[0]:.4f} -> last {floss[-1]:.4f} "
      f"(compare against flow_loss_zero = predict-no-motion, the real floor; flow_loss_baseline "
      f"is the in-sample batch mean and is NOT a floor. g_cos gives the sign of the interaction.)")
print(f"CALIB_LAMBDA_SUGGESTED {med:.4e}")
print(f"CALIB_LAMBDA_COMMIT {med / 10:.4e}  (= balanced/10, the CLAM-arm precedent)")
# Written to a FILE, not just the slurm log: the lambda is otherwise retyped by hand into the
# teacher's --export, where a single slipped digit (5.2e-05 -> 5.2e-04) trains the whole arm at
# 10x the intended weight and every downstream guard still prints OK.
pathlib.Path(sys.argv[3]).write_text(f"{med / 10:.6e}\n")
print(f"CALIB_LAMBDA_WRITTEN {sys.argv[3]}")
print("CALIB_NOTE LAOF itself uses no weight (1.0/1.0); their balance lives in a SAM mask and a "
      "per-env sigma clip we deliberately do not use. See this script's header.")
PYEOF
echo "CALIB_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
