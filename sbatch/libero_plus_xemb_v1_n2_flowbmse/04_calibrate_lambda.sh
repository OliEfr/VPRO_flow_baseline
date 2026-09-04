#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 01:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J lpn2_flowbmse_calib
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === LIBERO-plus run13 — STAGE 4: LAMBDA CALIBRATION for the bounded-MSE flow loss (2k steps) ===
#
# Runs the exact stage-5 recipe for 2,000 steps with the gradient diagnostic on, and reports the
# weight that equalizes the two objectives AT THE SHARED LATENT.
#
# WHY THIS CANNOT BE INHERITED FROM run10b. Three reasons, any one of which is sufficient:
#   1. Different benchmark. MimicGen's balanced beta was 14x LIBERO-plus's on the CLAM arm --
#      a calibrated constant belongs to a (benchmark, target, architecture) triple.
#   2. Different flow statistics. This pool's flow RMS and tail differ from MimicGen's
#      (p99 16.65 vs 11.73 px, job 45408363), so the clipped target's scale differs too.
#   3. Different reconstruction scale. L_recon here is over LIBERO-plus frontview pixels, not
#      MimicGen frontside pixels.
#   There is deliberately NO CALIB_LAMBDA_COMMIT.txt in this bundle, so stage 5's LAMBDA_CHECK
#   fails closed until this job writes one.
#
# WHY LAOF NEEDS NO SUCH WEIGHT, and why calibrating is the faithful translation rather than a
# departure: their LIBERO stack computes BOTH losses in one frozen-DINOv2 feature space (paper
# §4.1/§4.3), so 1.0/1.0 is commensurate by construction. Ours is pixel reconstruction plus a
# raw-flow head -- two genuinely incommensurate spaces. Copying "1.0" would not reproduce their
# balance, it would pick an arbitrary one.
#   (Their PROCGEN code hides a de-facto weight in the DATA instead -- a per-env sigma clip and a
#   LangSAM mask that zeroes the background. We keep neither: the mask is a measured no-op
#   wherever flow is already ~0, and the clip is our flow_clip_px.)
#
# WHY GRADIENT NORM, NOT LOSS MAGNITUDE. Equal loss values do not mean equal influence. Both
# decoders read a DETACHED first-frame context, so reconstruction and flow reach the encoder ONLY
# through the difference latent; the ratio of their gradient norms there IS their relative pull:
#     lambda_balanced = |dL_recon/dz| / |dL_flow/dz|            (g_flow is UNWEIGHTED, so the
#                                                                measurement is lambda-independent)
#
# READ THE TRAJECTORY, NOT ONE STEP. lambda_balanced moves as the head fits: at step 0 the flow
# decoder is random, g_flow is large and the ratio small. The report takes the median over the
# last quarter and treats it as ONE significant figure -- the CLAM arms measured a ~159x
# sample-to-sample spread on the analogous ratio.
#
# WHAT GETS COMMITTED IS suggested/10, not suggested. On LIBERO-plus specifically, grounding at
# ~balanced LOST 10.81 points; at balanced/10 it returned to a null. The MimicGen CLAM sibling
# used balanced/10 and tied, and run10b committed balanced/10. Same rule here, so run13 and
# run10b differ in benchmark rather than in calibration policy.
#
# The diagnostic costs two extra partial backwards per step, so it stays ON here (the config sets
# flow_diagnostics=true and stage 5 asserts it) but is cheap relative to the value of being able
# to tell "the objective never reached the latent" from "it reached it and bought nothing".
#
# PREREQUISITES: stages 1-3 complete (the flow twin exists) and the generated config in place
# (make_flowbmse_bundle_lp.py --flow-norm-scale <stage 2's value>).
#
# Usage:  sbatch 04_calibrate_lambda.sh
#         sbatch --export=ALL,STEPS=4000 04_calibrate_lambda.sh

set -euo pipefail
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
VIEW=flowbmse
CAM_MODE=single
SEED=1000
STEPS=${STEPS:-2000}
LAMBDA=${LAMBDA:-0.5}         # measurement is lambda-independent; < 1 so LAMBDA_CHECK semantics match
NPROC=4
BATCH=32                      # PER RANK -> effective 128, same as the real teacher
WORKERS=${WORKERS:-20}
CACHE_SIZE=${CACHE_SIZE:-20}

EXPECT_EPISODES=31188
EXPECT_ODI="[0, 5]"
EXPECT_CAMERA=observation.images.frontview_image
EXPECT_FLOW_KEY=flow_labels.raft_dt5
EXPECT_CLIP_PX=3.62
EXPECT_FLOW_NORM_SCALE=${EXPECT_FLOW_NORM_SCALE:-FILL_ME_FROM_STAGE2}

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/libero_plus_lam_${VIEW}_train_config.json
FLOW_POOL_ROOT=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1_flowraft32
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
RUN_NAME=lpxemb_${VIEW}_calib_$((STEPS/1000))k
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

if [ "$EXPECT_FLOW_NORM_SCALE" = "FILL_ME_FROM_STAGE2" ]; then
  echo "SENTINEL_FAIL EXPECT_FLOW_NORM_SCALE is still a sentinel -- run 02_verify_shards.sh and"
  echo "  paste its FLOW_NORM_SCALE (or export it). Calibrating against unverified flow bytes"
  echo "  would produce a lambda that belongs to no artifact."
  exit 1
fi

test -d "$LEROBOT_CODE_DIR/src"; test -d "$POLICY_CODE_DIR/src"; test -f "$CONFIG_PATH"

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
echo "CALIB $RUN_NAME ($NPROC x $BATCH, $STEPS steps, nominal lambda=$LAMBDA) -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

# --- GUARDS (the subset that is meaningful before the real run) -------------------------------
python - "$CONFIG_PATH" "$CAM_MODE" "$EXPECT_EPISODES" "$EXPECT_ODI" "$POLICY_CODE_DIR" \
         "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" "$EXPECT_CLIP_PX" "$EXPECT_CAMERA" \
         "$FLOW_POOL_ROOT" "$LAMBDA" <<'PYEOF'
import json, sys
from pathlib import Path
(cfg_path, cam_mode, exp_eps, exp_odi, code_dir, exp_flow_key, exp_scale, exp_clip, exp_cam,
 flow_pool, lam) = sys.argv[1:12]

from lerobot_policy_lam_plain.configuration_lam import LAMConfig
raw = json.load(open(cfg_path))
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
# Lambda is CLI-only by design, but LAMConfig.__post_init__ REQUIRES flow_decoder_weight > 0
# whenever the flow gate is on -- inject the nominal value or construction raises here.
assert "flow_decoder_weight" not in raw["policy"], (
    "CONFIG_FAIL flow_decoder_weight must not be committed to the config JSON")
policy_kwargs["flow_decoder_weight"] = float(lam)
cfg = LAMConfig(**policy_kwargs)

import lerobot_policy_lam_plain as pkg
loaded, expected = Path(pkg.__file__).resolve().parent, Path(code_dir).resolve()
assert str(loaded).startswith(str(expected)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

assert cfg.observation_delta_indices == json.loads(exp_odi), (
    f"WINDOW_CHECK_FAIL {cfg.observation_delta_indices}")
print(f"WINDOW_CHECK_OK {cfg.observation_delta_indices}")

assert cfg.camera_keys == [exp_cam], f"CAMERA_CHECK_FAIL {cfg.camera_keys}"
assert raw["dataset"]["video_keys_to_load"] == [exp_cam], "CAMERA_CHECK_FAIL video_keys_to_load"
assert cfg.dual_view_augmentation is False, "CAMERA_CHECK_FAIL dual_view_aug"
print(f"CAMERA_CHECK_OK {exp_cam}")

eps = raw["dataset"]["episodes"]
assert len(eps) == int(exp_eps) and eps == sorted(set(eps)), f"BUDGET_CHECK_FAIL {len(eps)}"
print(f"BUDGET_CHECK_OK {len(eps)} teacher episodes")

# The calibration must measure the SAME objective the teacher will run, or its lambda belongs to
# a different loss. bounded_mse's gradient scale is unrelated to smooth_l1's.
assert cfg.use_flow_decoder is True, "FLOW_CHECK_FAIL gate off"
assert cfg.flow_label_key == exp_flow_key, f"FLOW_CHECK_FAIL {cfg.flow_label_key!r}"
assert cfg.flow_decoder_conditioning == "latent_only", (
    f"FLOW_CHECK_FAIL conditioning={cfg.flow_decoder_conditioning!r} -- calibrating with the "
    "frame in scope measures a head that barely uses z, and the resulting lambda is meaningless "
    "for the latent_only run")
assert cfg.flow_diagnostics is True, "FLOW_CHECK_FAIL diagnostics off -- nothing to read"
assert f"{cfg.flow_norm_scale:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_CHECK_FAIL flow_norm_scale={cfg.flow_norm_scale} != {exp_scale}")
assert raw["policy"].get("flow_loss_shape") == "bounded_mse", (
    f"SHAPE_CHECK_FAIL flow_loss_shape={raw['policy'].get('flow_loss_shape')!r}")
assert abs(float(raw["policy"].get("flow_clip_px", 0)) - float(exp_clip)) < 1e-9, (
    f"SHAPE_CHECK_FAIL flow_clip_px={raw['policy'].get('flow_clip_px')!r} != {exp_clip}")
print(f"FLOW_CHECK_OK key={cfg.flow_label_key} norm_scale={cfg.flow_norm_scale:.6f} "
      f"conditioning={cfg.flow_decoder_conditioning}")
print(f"SHAPE_CHECK_OK bounded_mse clip={float(raw['policy']['flow_clip_px'])} px")

pool = Path(flow_pool)
info = json.loads((pool / "meta/info.json").read_text())
assert exp_flow_key in info["features"], f"POOL_FAIL {exp_flow_key} missing from {pool}"
assert raw["dataset"]["root"] == str(pool), (
    f"POOL_FAIL config trains on {raw['dataset']['root']}, not the flow pool {pool}")
print(f"POOL_CHECK_OK {pool.name} carries {exp_flow_key}")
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

# --- report -----------------------------------------------------------------------------------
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
print(f"CALIB_LAMBDA_COMMIT {med / 10:.4e}  (= balanced/10, the LIBERO-plus + run10b precedent)")
# Written to a FILE, not just the slurm log: lambda is otherwise retyped by hand into stage 5's
# --export, where one slipped digit trains the whole arm at 10x weight with every guard OK.
pathlib.Path(sys.argv[3]).write_text(f"{med / 10:.6e}\n")
print(f"CALIB_LAMBDA_WRITTEN {sys.argv[3]}")
print("CALIB_NOTE LAOF itself uses no weight (1.0/1.0) because both its losses live in one frozen "
      "DINOv2 feature space. Ours do not. See this script's header.")
PYEOF
echo "CALIB_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
