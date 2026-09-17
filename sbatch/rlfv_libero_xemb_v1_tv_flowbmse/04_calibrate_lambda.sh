#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 01:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J libtv_flowbmse_calib
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === plain-LIBERO run14-lib — STAGE 4: LAMBDA CALIBRATION for the bounded-MSE flow loss ===
#
# Runs the exact stage-5 recipe for 2,000 steps with the gradient diagnostic on, and reports the
# weight that equalizes the two objectives AT THE SHARED LATENT.
#
# WHY THIS CANNOT BE INHERITED. The same rule has now produced 7.382417e-02 on MimicGen (run10b)
# and 8.007606e-03 on LIBERO-plus (run13) -- a 9.2x spread between two benchmarks under an
# IDENTICAL loss shape. Inheriting either would train this arm at roughly the wrong order of
# magnitude with every guard printing OK. Three independent reasons it must be re-measured:
#   1. Different benchmark. A calibrated constant belongs to a (benchmark, target, architecture)
#      triple; the CLAM arms measured 14x between these same two benchmarks.
#   2. Different flow statistics -- and here also a different CAMERA. This is the only one of the
#      three arms extracted from a SIDEVIEW, so the clipped target's scale is its own.
#   3. Different reconstruction scale: L_recon is over LIBERO sideview pixels.
# There is deliberately NO CALIB_LAMBDA_COMMIT.txt in this bundle, so stage 5's LAMBDA_CHECK
# fails closed until this job writes one.
#
# WHY LAOF NEEDS NO SUCH WEIGHT, and why calibrating is the faithful translation rather than a
# departure: their LIBERO stack computes BOTH losses in one frozen-DINOv2 feature space, so
# 1.0/1.0 is commensurate by construction. Ours is pixel reconstruction plus a raw-flow head --
# two genuinely incommensurate spaces. Copying "1.0" would not reproduce their balance, it would
# pick an arbitrary one. (Their PROCGEN code hides a de-facto weight in the DATA instead -- a
# per-env sigma clip and a LangSAM mask. We keep neither: the mask is a measured no-op wherever
# flow is already ~0, and the clip is our flow_clip_px.)
#
# WHY GRADIENT NORM, NOT LOSS MAGNITUDE. Equal loss values do not mean equal influence. Both
# decoders read a DETACHED first-frame context, so reconstruction and flow reach the encoder ONLY
# through the difference latent; the ratio of their gradient norms there IS their relative pull:
#     lambda_balanced = |dL_recon/dz| / |dL_flow/dz|     (g_flow is UNWEIGHTED, so the
#                                                         measurement is lambda-independent)
#
# READ THE TRAJECTORY, NOT ONE STEP. lambda_balanced moves as the head fits: at step 0 the flow
# decoder is random, g_flow is large and the ratio small. The report takes the median over the
# last quarter and treats it as ONE significant figure. ⚠ On run10-mg lambda_balanced fell ~24x
# across the window and kept drifting, so the realised flow share ran 0.15-0.25 rather than the
# nominal 0.10: a calibrated constant is a snapshot, and it is taken while the thing being
# measured is still moving.
#
# WHAT GETS COMMITTED IS suggested/10, not suggested -- the rule both siblings used, so the three
# arms differ in benchmark rather than in calibration policy.
#
# SEED IS 1003, not the 1000 the two sibling arms used. That is not drift: the reference teacher
# this baseline is compared against (45408556) is seed 1003, because the seed-1000 LIBERO
# single-view teacher COLLAPSED at the probe gate (45342722: R2 -0.069, std 0.220). Calibrating
# at a different seed from the run would measure a different trajectory.
#
# PREREQUISITES: stages 1-3 complete (the flow twin exists) and the generated config in place
# (make_flowbmse_bundle_lib.py --flow-norm-scale <stage 2's value>).
#
# Usage:  sbatch --export=ALL,EXPECT_FLOW_NORM_SCALE=<stage2> 04_calibrate_lambda.sh

set -euo pipefail
RUN_SET=rlfv_libero_xemb_v1_tv_flowbmse
TEACHER=lam1o5_flowbmse
SEED=${SEED:-1003}
STEPS=${STEPS:-2000}
LAMBDA=${LAMBDA:-0.5}         # measurement is lambda-independent; < 1 so LAMBDA_CHECK semantics match
NPROC=4
BATCH=32                      # PER RANK -> effective 128, same as the real teacher
WORKERS=${WORKERS:-20}

EXPECT_EPISODES=16825
EXPECT_ODI="[0, 5]"
EXPECT_CAMERA=observation.images.sideview_image
EXPECT_FLOW_KEY=flow_labels.raft_dt5
EXPECT_CLIP_PX=3.62
EXPECT_FLOW_NORM_SCALE=${EXPECT_FLOW_NORM_SCALE:-FILL_ME_FROM_STAGE2}

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2
ENV_DIR=$FELIX_ROOT/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$FELIX_ROOT/code/lerobot_fork_6ca5209c_20260626   # Felix's, as the reference arm uses
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/lam_plain_rlfv_xemb_v1_${TEACHER}_learned_train_config_v052.json
FLOW_POOL_ROOT=$SCRATCH/cache/huggingface/lerobot/libero_allemb_fourcam_fullfail_flowraft32
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
# ⚠ DIST_TIMEOUT: raise the process-group timeout above torch's 600 s NCCL default.
# WHY. lerobot_train.py builds the dataset on RANK 0 ONLY (`if is_main_process: ... 
# make_train_eval_datasets(cfg)`) and every other rank waits at the barrier immediately after.
# The flow twin carries ~19 GB more parquet than the reference pool, so rank 0's construction
# runs longer than 600 s and ranks 1-3 die with
#   "setting up NCCL communicator ... store->get('0') got error: wait timeout after 600000ms".
# That is what killed calibration job 45465918 AFTER all 9 guards had printed OK.
# The fork already supports this: `distributed_timeout_s` is a top-level TrainPipelineConfig
# field wired to InitProcessGroupKwargs(timeout=...), so no code is touched.
# ⚠ It is a LAUNCHER ARGUMENT, not a config key -- EQUIVALENCE is structurally blind to it, the
# same way it is blind to `steps`. It is comparability-NEUTRAL (it changes only how long a rank
# waits before erroring, never a weight or an LR), but it is stated here and in runs.md rather
# than left implicit, because an unnamed launcher argument is an unguarded lever.
DIST_TIMEOUT=${DIST_TIMEOUT:-5400}
RUN_NAME=rlfvxemb_${TEACHER}_calib_$((STEPS/1000))k
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

if [ "$EXPECT_FLOW_NORM_SCALE" = "FILL_ME_FROM_STAGE2" ]; then
  echo "SENTINEL_FAIL EXPECT_FLOW_NORM_SCALE is still a sentinel -- run 02_verify_shards.sh and"
  echo "  pass its FLOW_NORM_SCALE. Calibrating against unverified flow bytes would produce a"
  echo "  lambda that belongs to no artifact."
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
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
echo "CALIB $RUN_NAME ($NPROC x $BATCH, $STEPS steps, seed $SEED, nominal lambda=$LAMBDA) -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '->', lerobot.__file__, '| lam_plain ->', m.__file__)"

# --- GUARDS (the subset that is meaningful before the real run) --------------------------------
python - "$CONFIG_PATH" "$EXPECT_EPISODES" "$EXPECT_ODI" "$POLICY_CODE_DIR" \
         "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" "$EXPECT_CLIP_PX" "$EXPECT_CAMERA" \
         "$FLOW_POOL_ROOT" "$LAMBDA" <<'PYEOF'
import json, sys
from pathlib import Path
(cfg_path, exp_eps, exp_odi, code_dir, exp_flow_key, exp_scale, exp_clip, exp_cam,
 flow_pool, lam) = sys.argv[1:11]

from lerobot_policy_lam_plain.configuration_lam import LAMConfig
raw = json.load(open(cfg_path))
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
# Lambda is CLI-only by design, but LAMConfig.__post_init__ REQUIRES flow_decoder_weight > 0
# whenever the flow gate is on -- inject the nominal value or construction raises here, before a
# single guard has printed. That exact trap made ~40 assertions dead code on run10-mg and
# reappeared on the LIBERO-plus port.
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
  --distributed_timeout_s="$DIST_TIMEOUT" \
  --save_checkpoint=false --log_freq=50 \
  --wandb.enable=false

# --- report --------------------------------------------------------------------------------------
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
print(f"CALIB_LAMBDA_COMMIT {med / 10:.4e}  (= balanced/10, the run10b + run13 precedent)")
print(f"CALIB_SIBLINGS run10b MimicGen 7.382417e-02, run13 LIBERO-plus 8.007606e-03 -- if this "
      f"value sits outside that range, say so in runs.md rather than quietly accepting it.")
# Written to a FILE, not just the slurm log: lambda is otherwise retyped by hand into stage 5's
# --export, where one slipped digit trains the whole arm at 10x weight with every guard OK.
pathlib.Path(sys.argv[3]).write_text(f"{med / 10:.6e}\n")
print(f"CALIB_LAMBDA_WRITTEN {sys.argv[3]}")
PYEOF
echo "CALIB_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
