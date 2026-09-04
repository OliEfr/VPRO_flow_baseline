#!/bin/bash
# === MimicGen flow baseline run10b (bmse) — LAM teacher, SINGLE view, BOUNDED-MSE FLOW LOSS ===
#
# Stage 1 of the CORRECTED LAOF-style flow arm. This bundle is a byte-copy of
# mimicgen_xemb_v1_2frame_flow_zo (run10-mg) with the objective SHAPE changed and NOTHING else.
# run10-mg is not edited and stays exactly reproducible; this arm supersedes by ADDING.
#
# WHY THIS ARM EXISTS. run10-mg ran
#     L = L_recon + lambda * smooth_l1(d_flow(z), flow_{t->t+5} / flow_norm_scale)   [UNBOUNDED]
#   and came back with no measurable SR difference vs arm A (delta -0.026 @60k / -0.020 @80k;
#   pooled over two eval seeds at 80k, 95% CI [-0.055, +0.001], z -1.88). The 2026-09-02
#   adversarial investigation then found that it never priced LAOF's mechanism at all. A
#   five-variant knob ablation on IDENTICAL flow fields (400 eps / 114,975 frames,
#   episode-disjoint, each variant under its own objective) put the achievable nonlinear 8-d fit
#   of the target at:
#       raw + smooth_l1 (run10-mg)  46.8%      raw + MSE                  79.2%
#       clipped + smooth_l1         56.9%      clipped + MSE (THIS ARM)   77.0%
#       LAOF's HSV + MSE                                                  80.3%
#   So the LOSS carries almost the whole gap, and the HSV/hue rendering contributes nothing.
#   Mechanism: smooth_l1 saturates at +-1 above beta, so 68.5% of the gradient mass lands on the
#   89.6% of cells carrying <0.5 px -- the SIGN of sub-pixel RAFT/AV1 noise in a static scene
#   (LAOF's shape: 24%) -- and the static region's L1 penalty cancels 88.7% of everything an 8-d
#   code gains on the arm (theirs: 15.0%).
#
# WHAT THIS ARM RUNS.
#     L = L_recon + lambda * mse(tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px))
#   The target's MAGNITUDE is clipped with DIRECTION preserved (LAOF Eq. 3) and rescaled into
#   [-1, 1]; the head is tanh-bounded to match, as theirs is (tanh(.)/2 against [-0.5, 0.5]).
#   flow_norm_scale is NOT applied under bounded_mse -- the clip is the normalizer.
#   Everything else is arm A: same IDM, same 8-d continuous difference latent, same pixel FDM,
#   same 9,750 episodes, same schedule, same seed 1000. EQUIVALENCE asserts exactly 7 flow keys.
#
# WHY CLIPPED AND NOT PLAIN MSE, given plain MSE scores 2.2 pts higher: optimization, not fit.
#   This target reaches 70.4 px, so unclipped squared error puts ~1800 on single cells against a
#   global grad clip of 1.0 -- silently discarding any batch containing an outlier. Bounded is
#   also the faithful port. Why 3.62 px and not their LIBERO sigma=0.05 (18.1 px): our flow is
#   stride-5 and several times larger than their stride-1 flow, and at 18.1 px NOTHING in this
#   artifact clips (p99 = 11.8 px), which collapses this arm back into the unclipped variant.
#
# LAMBDA IS NOT INHERITED. The gradient scale of bounded_mse is unrelated to smooth_l1's, so
#   run10-mg's committed 1.5085e-03 is meaningless here. Stage 1 (calibrate_lambda_flow.sh) must
#   re-run from scratch; there is deliberately no CALIB_LAMBDA_COMMIT.txt in this bundle, so
#   LAMBDA_CHECK fails closed until this arm's own calibration writes one.
#
# WHERE WE STILL DIVERGE FROM LAOF (their repo has NO LICENSE, so nothing was copied):
#   1. Their LIBERO stack computes BOTH losses in frozen DINOv2 feature space, which is why they
#      need no loss weight at all. Ours is pixel reconstruction + a raw-flow head, i.e. two
#      incommensurate spaces, so lambda must be calibrated. Not closable without rebuilding the
#      LAM; it is the largest remaining divergence and it is not what this arm moves.
#   2. Latent is 8-d continuous; their LIBERO latent is 128-d continuous (a plain autoencoder --
#      they tried a VAE and rejected the KL prior). Only dimensionality differs, not type.
#   3. No LangSAM mask -- CORRECT, and now measured twice: Table 4's mask column is `-` for all
#      four LIBERO suites, AND under their transform zero motion and masked-out background are
#      the same -0.5 value, so masking is a no-op wherever flow was already ~0.
#   4. Stride 5, 32x32 target vs their stride 1, 64x64. Stride 5 is REQUIRED here, not a defect:
#      our IDM window is [0, 5], so flow t->t+5 is the matched motion quantity for this latent.
#
# PRE-REGISTERED FOR THIS ARM. run10-mg's embodiment hypothesis is REFUTED (arm A's latent is
#   already 0.4822 robot-decodable vs 0.4581 for the best rank-8 flow code, and what flow had to
#   add is 0.3885 -- LESS), and so is "8-d is too tight" (the linear oracle understates a
#   nonlinear head ~9x). The live prediction for run10b is the PROBE DIRECTION: run10-mg produced
#   MLP +0.0578 / ridge -0.0187, the signature of a latent made richer but more entangled. A
#   well-shaped objective should make the latent MORE linearly readable, so if the RIDGE probe
#   moves UP this time the loss-geometry diagnosis is confirmed; if it moves down again, the loss
#   was not the mechanism -- STOP BEFORE THE POLICY STAGE and do not spend the remaining ~45 GPU-h.
#
# POWER. Correctly computed for this design (10 FIXED combos x 50, stratified/paired, empirical
#   replicate RMS 0.0184): se(delta) ~ 0.020 at 500 rollouts and ~0.0135 at 1000. MDE at 80%
#   power is 0.056 / 0.038. LAOF's +4.2 pp would be 2.1 sigma at 500 rollouts. run10-mg's page
#   quoted 0.025 / 1.7 sigma from a naive pooled binomial; that was wrong and is corrected here.
#   Training-seed variance remains UNMEASURED -- one teacher per arm, everywhere.
#
# WATCH latent_std, NOT THE LOSS. Scalar loss is blind to collapse (LIBERO run10 attempt 1 sat at
#   a healthy 0.008 while latent_std fell 145x). Seed 1000 matches arm A and has collapsed twice
#   on this project; the rescue is 1003 and A SEED SWITCH IS A CONFOUND TO RECORD, NOT A FREE
#   RETRY. Also check flow_loss against **flow_loss_zero** around ckpt 20k -- the
#   predict-no-motion floor, computed under THIS arm's metric (MSE), as is flow_loss_baseline.
#   Under bounded_mse the optimal constant is the mean rather than the median, so predict-zero is
#   a hair loose, but the mean field measures within a few percent of zero on this artifact.
#   Do NOT gate on flow_loss_baseline: it is fitted in-sample and is not a floor.
# Usage:  sbatch --export=ALL,LAMBDA=<calibrated> train_lam_flow.sh
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
# 12h: arm A's teacher ran 4:28:35 and the flow decoder measured +22% per step locally, so
# ~5h30m expected. Walltime is the scheduling lever on this cluster (Slurm backfills only into
# gaps >= the REQUESTED time), so do not inherit a 36h ask. -t does not affect the model.
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J mgxemb_lam_bmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN_SET=mimicgen_xemb_v1_2frame_flow_bmse
VIEW=fbmse
SEED=${SEED:-1000}
# Seed 1000 has collapsed twice on this project and the rescue is 1003 -- but a seed switch is a
# confound to RECORD, not a free retry, and until now SEED_CHECK only printed it while STEPS (the
# other known confound) got a hard assert. Deliberate switch: SEED_OVERRIDE=<reason>.
if [ "$SEED" != "1000" ] && [ -z "${SEED_OVERRIDE:-}" ]; then
  echo "SEED_FAIL SEED=$SEED but arm A ran seed 1000; set SEED_OVERRIDE=<reason> if intended" >&2
  exit 1
fi
[ -n "${SEED_OVERRIDE:-}" ] && echo "SEED_OVERRIDE seed=$SEED reason: $SEED_OVERRIDE"
# 70000, NOT the 100000 this file's donor (libero_plus_xemb_v1_n2_clam7d/train_lam_clam7d.sh, and
# every other LIBERO-plus n2 teacher) uses. The comparator -- arm A's teacher 43611696 -- trained
# 70k and was exported @070000; the MimicGen family is a 70k family. Inheriting 100000 moves TWO
# levers besides flow: (a) 43% more gradient steps, and (b) a different LR at EVERY step, because
# lerobot auto-rescales the cosine to num_training_steps whenever steps < scheduler_decay_steps
# (200000 here) -- see lerobot/optim/schedulers.py. At step 70k a 70k run sits on the 1e-6 decay
# floor; a 100k run sits at 2.14e-5, ~21x higher. Both would flatter the flow arm for free.
# `steps` is a CLI argument and is NOT a key in train_config.json, so EQUIVALENCE -- which diffs
# raw["policy"] -- is STRUCTURALLY BLIND to it. That is why SCHEDULE_CHECK below asserts it
# separately, against the shell value the launcher actually passes.
STEPS=70000
SAVE_FREQ=10000
NPROC=4
BATCH=32                      # PER RANK -> effective 128, same as arm A
WORKERS=${WORKERS:-20}
CACHE_SIZE=${CACHE_SIZE:-20}
EXPECT_EPISODES=9750
EXPECT_ODI="[0, 5]"
EXPECT_CAMERA=observation.images.frontview
EXPECT_FLOW_KEY=flow_labels.raft_dt5
# Both values come from the artifact's own manifest.json, filled 2026-08-24 after the full
# precompute: flow_rms over all 3,119,561 valid rows, and the md5 of the manifest that records
# which flow bytes those are. They are asserted against the deployed pool at run time, so a pool
# rebuilt with different settings cannot silently train this arm.
# FLOW_CODE_STEM was filled at deployment on 2026-09-02: the snapshot is
# lerobot_policy_lam_plain_flow_3da8dc0_20260902 (3da8dc0 = the last commit touching src/).
# It HAD to be a new snapshot. run10-mg's deployed tree (..._flow_1a4978e_20260825) has no
# flow_loss_shape field at all, and a config key an older package has never heard of is silently
# ignored by getattr-tolerant construction -- so pointing this at run10-mg's tree would have run
# the SMOOTH_L1 objective while every log printed bounded_mse. SHAPE_CHECK therefore also asserts
# that the LOADED package has the field, closing that from both sides instead of trusting this
# default. SNAPSHOT_CHECK separately asserts the package really loaded from the named tree.
# Override with FLOW_CODE_STEM=... to point at a different tree.
EXPECT_FLOW_NORM_SCALE=1.650974
EXPECT_MANIFEST_MD5=ef7609764363541adc7fddb16fc35c79
EXPECT_POOL_EPISODES=10700
EXPECT_POOL_FRAMES=3173061
EXPECT_COMPARATOR_STEPS=70000   # arm A's teacher 43611696 (brain: mimicgen-2frame-lam-ablation-20260721)
RESUME_FROM=${RESUME_FROM:-}
# No default: an uncalibrated lambda is the one mistake this arm cannot absorb.
LAMBDA=${LAMBDA:?set LAMBDA from calibrate_lambda_flow.sh (CALIB_LAMBDA_COMMIT)}

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/${FLOW_CODE_STEM:-lerobot_policy_lam_plain_flow_3da8dc0_20260902}
SCRIPT_DIR=$WD/sbatch/$RUN_SET
# Stage 1 writes this; LAMBDA_CHECK compares the hand-copied LAMBDA against it (0.33x-3x band).
CALIB_LAMBDA_FILE=${CALIB_LAMBDA_FILE:-$SCRIPT_DIR/CALIB_LAMBDA_COMMIT.txt}
if [ -n "${LAMBDA_UNCALIBRATED:-}" ]; then
  echo "LAMBDA_UNCALIBRATED override in effect: $LAMBDA_UNCALIBRATED" >&2
  echo "LAMBDA_UNCALIBRATED lambda=$LAMBDA bypasses the calibration band -- reason: $LAMBDA_UNCALIBRATED"
  CALIB_LAMBDA_FILE=UNCALIBRATED
fi
CONFIG_PATH=$SCRIPT_DIR/mimicgen_lam_flow_train_config.json
FLOW_POOL_ROOT=$SCRATCH/cache/huggingface/lerobot/mimicgen_allemb_frontside_flowraft32
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
RUN_NAME=mgxemb_lam_bmse_$((STEPS/1000))k_lambda${LAMBDA}_seed${SEED}
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

RESUME_ARGS=""
if [ -n "$RESUME_FROM" ]; then
  test -d "$RESUME_FROM" || { echo "RESUME_FAIL no such checkpoint dir: $RESUME_FROM" >&2; exit 1; }
  CONFIG_PATH=$RESUME_FROM/pretrained_model/train_config.json
  test -f "$CONFIG_PATH" || { echo "RESUME_FAIL no train_config.json under $RESUME_FROM" >&2; exit 1; }
  OUTPUT_DIR=$(dirname "$(dirname "$RESUME_FROM")")
  RESUME_ARGS="--resume=true"
  echo "RESUME from $RESUME_FROM -> continuing $OUTPUT_DIR"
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
export WANDB_CACHE_DIR="$SCRATCH/cache/wandb_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
# The flow tree FIRST: it shares the package name lerobot_policy_lam_plain with the 0da75e5e
# snapshot, the CLAM and DINO snapshots, and an editable install inside rlfv2 — PYTHONPATH order
# is the only selector. SNAPSHOT_CHECK turns that from a hope into a verified fact.
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true
echo "TRAIN $RUN_NAME (${NPROC}x${BATCH}=$((NPROC * BATCH)) eff, ${WORKERS}w/rank, cache=$CACHE_SIZE, seed=$SEED, lambda=$LAMBDA) -> $OUTPUT_DIR"
echo "MEMORY_WATCH cap is 488.3 GiB (-c 80); the MimicGen CLAM teacher measured 113.8 GiB. Check sacct -j \$SLURM_JOB_ID -o MaxRSS after ~1 h."
echo "WATCH latent_std (collapse detector; the loss is blind) and flow_loss vs flow_loss_zero at ~20k; FLOW_DIAG g_cos tells you whether flow AGREED with reconstruction (+1), added an independent direction (~0), or fought it (<0)."
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

if [ -z "$RESUME_FROM" ]; then
python - "$CONFIG_PATH" "$POLICY_CODE_DIR" "$EXPECT_EPISODES" "$EXPECT_ODI" "$SEED" \
         "$LAMBDA" "$EXPECT_CAMERA" "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" \
         "$FLOW_POOL_ROOT" "$EXPECT_MANIFEST_MD5" "$EXPECT_POOL_EPISODES" "$EXPECT_POOL_FRAMES" \
         "$STEPS" "$EXPECT_COMPARATOR_STEPS" "$CALIB_LAMBDA_FILE" <<'PYEOF'
import hashlib, json, math, sys
from pathlib import Path
import lerobot_policy_lam_plain as pkg
from lerobot_policy_lam_plain.configuration_lam import LAMConfig

(cfg_path, code_dir, exp_eps, exp_odi, seed, lam, exp_cam, exp_flow_key,
 exp_scale, flow_pool, exp_manifest_md5, exp_pool_eps, exp_pool_frames,
 steps, exp_steps, calib_file) = sys.argv[1:17]

# --- SNAPSHOT_CHECK ---------------------------------------------------------------------
loaded = Path(pkg.__file__).resolve()
expected_root = Path(code_dir).resolve()
assert str(loaded).startswith(str(expected_root)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}, expected under {expected_root}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

raw = json.load(open(cfg_path))
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
# flow_decoder_weight is DELIBERATELY absent from the config JSON: the CLI is its only source, so
# dropping --policy.flow_decoder_weight fails closed at train time instead of silently training on
# a stale committed lambda. But LAMConfig.__post_init__ rejects weight<=0 while the gate is on, so
# constructing from the JSON alone raises ValueError and NOT ONE of the checks below ever prints.
# (That is exactly what happened: every assertion in this block was dead code. The launcher was
# fine -- draccus merges the CLI value before __post_init__ -- which is what hid it.) Inject the
# same lambda the launcher will pass, so the guard validates the REAL configuration.
assert "flow_decoder_weight" not in raw["policy"], (
    "CONFIG_FAIL flow_decoder_weight must not be committed to the config JSON -- the CLI is its "
    "only source (make_flow_bundle.py never writes it)")
policy_kwargs["flow_decoder_weight"] = float(lam)
cfg = LAMConfig(**policy_kwargs)

# --- WINDOW_CHECK -----------------------------------------------------------------------
odi = cfg.observation_delta_indices
assert odi == json.loads(exp_odi), f"WINDOW_CHECK_FAIL got {odi}"
print(f"WINDOW_CHECK_OK observation_delta_indices={odi}")

# --- CAMERA_CHECK: MimicGen keys have NO _image suffix. This exact literal, inherited from a
# --- LIBERO template, burned 5 h of queue time on the MimicGen CLAM arm.
cams = [exp_cam]
assert cfg.camera_keys == cams, f"CAMERA_CHECK_FAIL {cfg.camera_keys} != {cams}"
assert raw["dataset"]["video_keys_to_load"] == cams, "CAMERA_CHECK_FAIL video_keys_to_load"
assert cfg.dual_view_augmentation is False, "CAMERA_CHECK_FAIL dual_view_aug should be off"
print(f"CAMERA_CHECK_OK single view: {cams}")

# --- SCHEDULE_CHECK: `steps` is a CLI arg, not a config key, so EQUIVALENCE below is blind to
# --- it. Two arms trained for different step counts are not one-lever comparable, and with
# --- lerobot's cosine auto-rescale a step-count change silently changes the LR at every step.
assert int(steps) == int(exp_steps), (
    f"SCHEDULE_CHECK_FAIL steps={steps} != comparator {exp_steps} (arm A's teacher 43611696). "
    f"This is a SECOND moved lever: more gradient steps AND -- because lerobot rescales the "
    f"cosine to num_training_steps when steps < scheduler_decay_steps -- a different learning "
    f"rate at every step. Flow supervision would no longer be the only difference.")
_decay_cfg = cfg.scheduler_decay_steps
_decay_eff = min(int(steps), _decay_cfg)
_alpha = cfg.scheduler_decay_lr / cfg.optimizer_lr
_lr_end = cfg.optimizer_lr * ((1 - _alpha) * 0.5 * (1 + math.cos(math.pi * min(int(steps), _decay_eff) / _decay_eff)) + _alpha)
print(f"SCHEDULE_CHECK_OK steps={steps} (== arm A) | cosine decay {_decay_cfg} -> {_decay_eff} "
      f"(lerobot auto-rescale) | lr(peak)={cfg.optimizer_lr:.3e} lr(final)={_lr_end:.3e}")

# --- BUDGET_CHECK -----------------------------------------------------------------------
eps = raw["dataset"]["episodes"]
assert len(eps) == int(exp_eps), f"BUDGET_CHECK_FAIL {len(eps)} != {exp_eps}"
assert eps == sorted(set(eps)), "BUDGET_CHECK_FAIL episodes not sorted/unique"
print(f"BUDGET_CHECK_OK {len(eps)} teacher episodes (identical to arm A's list)")

# --- FLOW_CHECK: the arm's identity. A silent gate-off would train arm A again under a new name.
assert cfg.use_flow_decoder is True, "FLOW_CHECK_FAIL use_flow_decoder is off"
assert cfg.flow_label_key == exp_flow_key, f"FLOW_CHECK_FAIL flow_label_key={cfg.flow_label_key!r}"
assert f"{cfg.flow_norm_scale:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_CHECK_FAIL flow_norm_scale={cfg.flow_norm_scale} != {exp_scale} (from the manifest)")
# Diagnostics stay ON for the real run. Our d_flow reads the DETACHED first-frame context as
# well as z (divergence 1 in the header), so the flow head CAN fit a lot of the target from
# context alone and leave the 8-d latent almost untouched. If that happens the arm is arm A
# wearing a flow decoder, and a null SR result is indistinguishable from "the objective never
# reached the latent" -- after ~53 GPU-h. FLOW_DIAG's g_flow = |dL_flow/dz| is the only
# instrument that separates those two, and it is comparability-neutral: flow_diagnostics is
# inside the EQUIVALENCE allowed set, it writes no gradient into .grad (torch.autograd.grad
# returns, never accumulates), and it fires on rank 0 every 50 steps only.
assert cfg.flow_diagnostics is True, (
    "FLOW_CHECK_FAIL diagnostics are OFF -- then nothing measures whether the flow objective "
    "reaches the shared latent, and a null result cannot be told apart from a decoder that "
    "solved flow from the detached context alone")
assert cfg.flow_decoder_conditioning == "latent_only", (
    f"FLOW_CHECK_FAIL flow_decoder_conditioning={cfg.flow_decoder_conditioning!r} -- the arm's\n"
    "claim is a LAOF replication, and LAOF's released d_flow (FlowDecoder_WOX1) conditions on\n"
    "the latent ONLY. With the frame in scope the head solves most of the flow task off the\n"
    "image and the latent is bypassed. 'frame_plus_latent' is the calibration control, never the run.")
print(f"FLOW_CHECK_OK key={cfg.flow_label_key} norm_scale={cfg.flow_norm_scale:.6f} "
      f"conditioning={cfg.flow_decoder_conditioning} "
      f"diagnostics=on (FLOW_DIAG g_flow=|dL_flow/dz| every 50 steps; if it collapses toward 0 "
      f"the latent is not being supervised)")

# --- SHAPE_CHECK: this arm exists to move the loss shape, so assert it rather than trust it ----
# A package predating flow_loss_shape ignores the key silently (getattr-tolerant construction),
# which would run smooth_l1 while every log said bounded_mse. SNAPSHOT_CHECK covers "which tree",
# this covers "does that tree actually honour the key".
_shape = raw["policy"].get("flow_loss_shape")
_clip = raw["policy"].get("flow_clip_px")
assert _shape == "bounded_mse", (
    f"SHAPE_CHECK_FAIL flow_loss_shape={_shape!r}, expected 'bounded_mse'. This is run10b's whole "
    f"moved lever; for the smooth_l1 arm use the mimicgen_xemb_v1_2frame_flow_zo bundle instead.")
assert _clip is not None and abs(float(_clip) - 3.62) < 1e-9, (
    f"SHAPE_CHECK_FAIL flow_clip_px={_clip!r}, expected 3.62 px (LAOF's PROCGEN sigma=0.01 at our "
    f"256-px diagonal, and the constant the 2026-09-02 knob ablation measured). Their LIBERO "
    f"sigma=0.05 would be 18.1 px, above this artifact's p99 of 11.8 px, so nothing would clip.")
import importlib
_cfgmod = importlib.import_module("lerobot_policy_lam_plain.configuration_lam")
assert "flow_loss_shape" in _cfgmod.LAMConfig.__dataclass_fields__, (
    "SHAPE_CHECK_FAIL the DEPLOYED package has no flow_loss_shape field, so it would ignore the "
    "key and silently train smooth_l1. Deploy the run10b snapshot before submitting.")
print(f"SHAPE_CHECK_OK flow_loss_shape={_shape} flow_clip_px={float(_clip)} "
      f"(and the deployed package honours the field)")

# --- LAMBDA_CHECK: fail closed on LAOF's implicit 1.0. Their unweighted sum is calibrated to
# --- THEIR target scales (masked, mostly-black, [-0.5,0.5] images); ours is raw (u,v)/RMS.
lam_f = float(lam)
assert lam_f > 0, f"LAMBDA_CHECK_FAIL lambda={lam_f}"
assert lam_f < 1.0, (f"LAMBDA_CHECK_FAIL lambda={lam_f} -- LAOF's code carries no weight at all "
                     f"(1.0/1.0) against a differently-normalized target; at 1.0 here flow would "
                     f"swamp reconstruction. Use CALIB_LAMBDA_COMMIT.")
# A hand-copied number needs a second opinion. Stage 1 writes CALIB_LAMBDA_COMMIT.txt; a slipped
# digit (5.2e-05 -> 5.2e-04) otherwise trains the arm at 10x weight with every guard printing OK.
calib_p = Path(calib_file)
if calib_file == "UNCALIBRATED":
    print(f"LAMBDA_CHECK_OK lambda={lam_f} (CALIBRATION BAND BYPASSED via LAMBDA_UNCALIBRATED -- "
          "this run is off-protocol and must be recorded as such)")
elif not calib_p.is_file():
    raise SystemExit(
        f"LAMBDA_CHECK_FAIL no calibration receipt at {calib_file}. Run calibrate_lambda_flow.sh "
        "first (it writes the file), or -- for a DELIBERATE off-calibration run -- export "
        "LAMBDA_UNCALIBRATED=<reason> so the deviation is recorded in the job log.")
else:
    calib = float(calib_p.read_text().strip())
    ratio = lam_f / calib if calib > 0 else float("inf")
    assert 1 / 3 <= ratio <= 3, (
        f"LAMBDA_CHECK_FAIL lambda={lam_f:.6e} is {ratio:.2f}x the calibrated "
        f"CALIB_LAMBDA_COMMIT={calib:.6e} (band 0.33x-3x). A transcription slip is far more "
        "likely than a deliberate 10x. Re-read the calibration CALIB_LAMBDA_COMMIT line, or export "
        "LAMBDA_UNCALIBRATED=<reason> if the deviation is intended.")
    print(f"LAMBDA_CHECK_OK lambda={lam_f} ({ratio:.2f}x the calibrated {calib:.6e}; absent from "
          f"the config JSON by design; injected as --policy.flow_decoder_weight)")

# --- FLOW_ARTIFACT_CHECK: the data half of the arm. Pool identity, feature schema, and the
# --- manifest md5 that pins WHICH flow bytes these are.
pool = Path(flow_pool)
info = json.loads((pool / "meta/info.json").read_text())
assert info["total_episodes"] == int(exp_pool_eps) and info["total_frames"] == int(exp_pool_frames), (
    f"FLOW_ARTIFACT_CHECK_FAIL pool is {info['total_episodes']}/{info['total_frames']}, "
    f"expected {exp_pool_eps}/{exp_pool_frames} -- a different pool voids comparability with arm A")
feats = info["features"]
assert exp_flow_key in feats, f"FLOW_ARTIFACT_CHECK_FAIL {exp_flow_key} missing from the pool"
assert list(feats[exp_flow_key]["shape"]) == [32, 32, 2], f"FLOW_ARTIFACT_CHECK_FAIL shape {feats[exp_flow_key]['shape']}"
assert feats[exp_flow_key]["dtype"] == "float16", f"FLOW_ARTIFACT_CHECK_FAIL dtype {feats[exp_flow_key]['dtype']}"
vkey = exp_flow_key + "_is_valid"
assert vkey in feats, f"FLOW_ARTIFACT_CHECK_FAIL {vkey} missing (the model tripwires on it)"
assert feats["observation.images.frontview"], "FLOW_ARTIFACT_CHECK_FAIL pool lost the frontview camera"
manifest = pool / "flow_manifest.json"
assert manifest.is_file(), f"FLOW_ARTIFACT_CHECK_FAIL no flow_manifest.json at {manifest}"
md5 = hashlib.md5(manifest.read_bytes()).hexdigest()
assert md5 == exp_manifest_md5, (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest md5 {md5} != {exp_manifest_md5} -- these are not the flow "
    f"bytes this arm was calibrated and verified against")
man = json.loads(manifest.read_text())
assert man["offset"] == 5 and man["target_hw"] == [32, 32] and man["camera_key"] == exp_cam, man
assert man["valid_rows"] == int(exp_pool_frames) - 5 * int(exp_pool_eps), (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest valid_rows {man['valid_rows']}")
assert f"{man['flow_norm_scale']:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_ARTIFACT_CHECK_FAIL config scale {exp_scale} != manifest {man['flow_norm_scale']}")
print(f"FLOW_ARTIFACT_CHECK_OK {pool.name}: {info['total_episodes']} eps / {info['total_frames']} fr, "
      f"{man['valid_rows']} valid pairs, {man['model']} iters={man['iters']}, manifest md5 {md5}")

print(f"SEED_CHECK config_seed={raw.get('seed')} (INERT) effective_seed={seed} (CLI wins)")

# --- EQUIVALENCE: every non-flow field must equal arm A's. The arm is only interpretable if
# --- flow supervision is the ONLY difference from the comparator.
ref_path = Path(cfg_path).parent / "arm_a_reference_train_config.json"
if not ref_path.exists():
    sys.exit(f"EQUIVALENCE_FAIL reference config not found at {ref_path} -- refusing to run an "
             f"arm whose comparability cannot be verified")
ref = json.load(open(ref_path))
allowed = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics",
           "flow_decoder_conditioning",
           # run10b: the objective SHAPE. Keep in sync with make_flow_bundle.py's
           # ALLOWED_POLICY_KEYS -- the generator asserts the same set from the other side.
           "flow_loss_shape", "flow_clip_px"}
diffs = {k for k in set(raw["policy"]) | set(ref["policy"])
         if raw["policy"].get(k) != ref["policy"].get(k)} - allowed
assert not diffs, f"EQUIVALENCE_FAIL policy differs from arm A beyond flow: {sorted(diffs)}"

# The dataset moves to the flow pool (that is the point), but the EPISODE LIST must not.
assert raw["dataset"]["episodes"] == ref["dataset"]["episodes"], "EQUIVALENCE_FAIL episode lists differ"
for k in ("video_backend", "video_keys_to_load"):
    assert raw["dataset"].get(k) == ref["dataset"].get(k), f"EQUIVALENCE_FAIL dataset.{k} differs"
assert raw.get("seed") == ref.get("seed"), "EQUIVALENCE_FAIL top-level seed differs"
print(f"EQUIVALENCE_OK identical to arm A's teacher config except the {len(allowed)} flow fields "
      f"and the pool path (episode list byte-identical)")
PYEOF
fi

# ============================ RESUME-PATH GUARDS ============================
# The block above is gated on a FRESH start, so a resume used to skip all of it -- while
# --policy.flow_decoder_weight below stays live, letting draccus merge a DIFFERENT lambda over
# the checkpoint's committed one. The resulting 70k checkpoint records only the last lambda and
# the two-regime history is unrecoverable. A resume cannot re-check arm-A equivalence (it has no
# fresh config), but it MUST re-check the arm's identity and that lambda did not move.
if [ -n "$RESUME_FROM" ]; then
python - "$RESUME_FROM/pretrained_model/train_config.json" "$POLICY_CODE_DIR" "$LAMBDA" \
         "$EXPECT_FLOW_KEY" "$FLOW_POOL_ROOT" "$EXPECT_MANIFEST_MD5" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
import lerobot_policy_lam_plain as pkg

cfg_path, code_dir, lam, exp_flow_key, flow_pool, exp_manifest_md5 = sys.argv[1:7]
raw = json.loads(Path(cfg_path).read_text())
pol = raw["policy"]

pkg_dir = str(Path(pkg.__file__).resolve().parent.parent)
assert pkg_dir == str(Path(code_dir).resolve()), (
    f"RESUME_SNAPSHOT_FAIL package resolves to {pkg_dir}, not the pinned {code_dir}")
print(f"RESUME_SNAPSHOT_CHECK_OK {pkg.__file__}")

assert pol.get("use_flow_decoder") is True, "RESUME_FLOW_FAIL checkpoint has the flow gate OFF"
assert pol.get("flow_label_key") == exp_flow_key, (
    f"RESUME_FLOW_FAIL flow_label_key={pol.get('flow_label_key')!r}")
assert pol.get("flow_decoder_conditioning") == "latent_only", (
    f"RESUME_FLOW_FAIL flow_decoder_conditioning={pol.get('flow_decoder_conditioning')!r} -- the "
    "checkpoint was trained with a different flow head than this script would continue with")

# THE resume bug: lambda is a CLI arg, so it silently overrides what the checkpoint was trained at.
ckpt_lam = pol.get("flow_decoder_weight")
assert ckpt_lam is not None, "RESUME_LAMBDA_FAIL checkpoint config carries no flow_decoder_weight"
assert abs(float(lam) - float(ckpt_lam)) <= 1e-12 * max(1.0, abs(float(ckpt_lam))), (
    f"RESUME_LAMBDA_FAIL LAMBDA={float(lam):.6e} != the checkpoint's committed "
    f"flow_decoder_weight={float(ckpt_lam):.6e}. Resuming at a different weight produces a "
    "two-regime training history that no downstream artifact records. Pass the original lambda.")
print(f"RESUME_LAMBDA_CHECK_OK lambda={float(ckpt_lam):.6e} unchanged across the resume")

man = Path(flow_pool) / "flow_manifest.json"
assert man.is_file(), f"RESUME_ARTIFACT_FAIL no flow_manifest.json under {flow_pool}"
got = hashlib.md5(man.read_bytes()).hexdigest()
assert got == exp_manifest_md5, (
    f"RESUME_ARTIFACT_FAIL manifest md5 {got} != pinned {exp_manifest_md5} -- the flow pool "
    "changed under a run that is being continued")
print(f"RESUME_ARTIFACT_CHECK_OK manifest md5 {got}")
print("RESUME_GUARDS_OK")
PYEOF
fi


"$ENV_DIR/bin/accelerate" launch --multi_gpu --num_processes "$NPROC" --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" $RESUME_ARGS \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --policy.flow_decoder_weight="$LAMBDA" \
  --job_name="$RUN_NAME" --output_dir="$OUTPUT_DIR" \
  --seed="$SEED" --steps="$STEPS" --batch_size="$BATCH" --num_workers="$WORKERS" \
  --save_checkpoint=true --save_freq="$SAVE_FREQ" --log_freq=50 \
  --wandb.enable=true --wandb.mode=offline --wandb.disable_artifact=true
echo "LAM_DONE_OK $RUN_NAME seed=$SEED lambda=$LAMBDA $(date -u +%FT%TZ)"
