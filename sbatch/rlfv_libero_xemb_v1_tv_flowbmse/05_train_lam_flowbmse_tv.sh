#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J libtv_lam_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === plain-LIBERO run14-lib — STAGE 5: LAM teacher, SIDEVIEW, BOUNDED-MSE FLOW LOSS ===
#
#     L = L_recon + lambda * mse(tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px))
#
# THIS SCRIPT AND 06 ARE THE ONLY TWO STAGES THIS BASELINE REPLACES. Everything after the export
# -- probe, policy smoke, policy full, register, rollout, aggregate -- is the reference arm's own
# code, copied byte-identically except for the teacher name in its whitelist. That is what makes
# "flow supervision" the single moved lever against
#     lam1o5_side: LAM 45408556 -> export 45408559 -> probe 45408561 (R2 0.5259)
#                  -> policy 45408565 -> 53.52 / 58.06 / 35.38 (nact10, ckpt070000, seed 1000).
#
# EVERYTHING EXCEPT THE FLOW OBJECTIVE IS THAT TEACHER'S: same 16,825 episodes, same SIDEVIEW-only
# camera, same [0, 5] window, same 8-d continuous latent, same 70k schedule, same seed 1003.
# EQUIVALENCE asserts it field by field against the reference's own config, allowing exactly the
# 7 flow keys.
#
# WHAT MOVED AND WHAT DID NOT, relative to run13 (LIBERO-plus) and run10b (MimicGen):
#   moved:      the benchmark, and with it the pool, the CAMERA (sideview -- this is the only one
#               of the three arms not extracted from a frontview), the teacher schedule (70k here,
#               100k on LIBERO-plus, 70k on MimicGen), the episode budget (16,825), the SEED
#               (1003, see below), the flow artifact, and lambda (re-calibrated by stage 4).
#   NOT moved:  flow_loss_shape=bounded_mse, flow_clip_px=3.62, latent_only conditioning,
#               stride 5, the 32x32 grid, raft_large iters=12.
#
# ⚠ SEED 1003, NOT 1000 -- and this INVERTS a negative control both sibling arms carry.
#   run10b's dryrun_guards.sh lists "SEED=1003 (the collapse rescue, silently incomparable)" as a
#   control that MUST be rejected. On plain LIBERO the opposite is true: the reference teacher
#   45408556 is seed 1003, because the seed-1000 LIBERO single-view teacher COLLAPSED at the
#   probe gate (45342722: MLP R2 -0.069, latent std 0.220 against a 0.2 threshold) while its
#   training loss looked perfectly normal at 0.004. Running this arm at 1000 would be the
#   incomparable one here -- and might well collapse too.
#
# ⚠ SCHEDULE 70k, NOT 100k -- this also inverts run13's assert. The plain-LIBERO lam1o5 family is
#   a 70k family exported at ckpt070000; LIBERO-plus n2 is a 100k family. `steps` is a CLI
#   argument and NOT a key in train_config.json, so EQUIVALENCE is structurally blind to it --
#   that is exactly why SCHEDULE_CHECK exists as a separate guard. Getting it wrong moves two
#   levers at once: 43% more gradient steps AND a different LR at every step, because lerobot
#   rescales the cosine to num_training_steps.
#
# LAMBDA IS NOT INHERITED and is not in the config JSON. The same rule produced 7.382417e-02 on
# MimicGen and 8.007606e-03 on LIBERO-plus -- 9.2x apart under an identical loss shape. Stage 4
# measures it on THIS pool and writes CALIB_LAMBDA_COMMIT.txt; LAMBDA_CHECK fails closed without
# that receipt. The CLI is lambda's only source, so a dropped flag fails rather than training at
# a stale weight.
#
# TWO CONSTANTS MUST BE PASSED IN FROM STAGE 2: EXPECT_FLOW_NORM_SCALE and EXPECT_MANIFEST_MD5.
# They are deliberately not read from the manifest at run time -- pinning them is the whole
# point, since it is what detects a pool that changed under a calibrated arm.
#
# -t is 12 h, not the reference arm's 48 h. The reference LAM took 4:11:05 and the flow decoder
# cost +20-22% on both sibling benchmarks, so ~5:05 is expected and 12 h is ~2.4x headroom. A
# very long request invites Slurm to defer the job behind a pending reservation.
#
# Usage:
#   LAMBDA=<value> EXPECT_FLOW_NORM_SCALE=<s> EXPECT_MANIFEST_MD5=<m> sbatch 05_train_lam_flowbmse_tv.sh
#   ... RESUME_FROM=<abs path to checkpoints/NNNNNN> sbatch 05_train_lam_flowbmse_tv.sh

set -euo pipefail
RUN_SET=rlfv_libero_xemb_v1_tv_flowbmse
TEACHER=lam1o5_flowbmse
SEED=${SEED:-1003}
STEPS=${STEPS:-70000}
SAVE_FREQ=10000
NPROC=4             # GPUs; NPROC x BATCH is the effective batch
BATCH=32            # PER RANK -> 128 effective, as the reference teacher
WORKERS=${WORKERS:-20}           # PER RANK, as the reference teacher

# --- SMOKE=1: the SAME script, the SAME guards, 60 steps on 1 GPU -----------------------------
# Deliberately a MODE of this script rather than a separate smoke file. A duplicated guard block
# is exactly how "a guard that only runs where you never run it" happens; here the smoke executes
# the very assertions the real run will, so a green smoke is evidence about the real recipe.
# 60 steps, not 10: FLOW_DIAG fires every 50 steps on rank 0, so 60 is the cheapest run that
# produces the one line proving the flow gradient actually reaches the shared latent. That is the
# check no unit test can make -- on MimicGen the flow columns were silently dropped between the
# dataloader and the policy (lerobot batch_to_transition keeps a fixed allowlist), and only a
# real train step found it. A column the dataset returns is not a column the policy receives.
# Submit with: sbatch --qos=acc_debug -t 01:00:00 --gres=gpu:1 -c 20 --export=ALL,SMOKE=1,...
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = "1" ]; then
  STEPS=${SMOKE_STEPS:-60}; NPROC=1; BATCH=8; WORKERS=8
fi
EXPECT_EPISODES=16825
EXPECT_ODI="[0, 5]"
EXPECT_CAMERA=observation.images.sideview_image
RESUME_FROM=${RESUME_FROM:-}

# --- flow arm constants -------------------------------------------------------------------------
LAMBDA=${LAMBDA:?LAMBDA is required -- run 04_calibrate_lambda.sh and pass its CALIB_LAMBDA_COMMIT}
EXPECT_FLOW_KEY=flow_labels.raft_dt5
EXPECT_CLIP_PX=3.62
EXPECT_FLOW_NORM_SCALE=${EXPECT_FLOW_NORM_SCALE:-FILL_ME_FROM_STAGE2}
EXPECT_MANIFEST_MD5=${EXPECT_MANIFEST_MD5:-FILL_ME_FROM_STAGE2}
EXPECT_POOL_EPISODES=31658
EXPECT_POOL_FRAMES=4865513

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2
ENV_DIR=$FELIX_ROOT/envs/rlfv2                                      # reused read-only
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
# ⚠ FELIX'S fork, not Oliver's -- the reference teacher (train_lam_tv.sh) uses it and the two
# are NOT identical (Oliver's is pi05-patched; Felix's has an extra factory.py mixer guard).
# envs/rlfv2's editable lerobot resolves here anyway; asserted at run time below.
LEROBOT_CODE_DIR=$FELIX_ROOT/code/lerobot_fork_6ca5209c_20260626
# The run10b/run13 snapshot: the ONLY deployed tree with flow_loss_shape. An older flow snapshot
# accepts the key and ignores it (getattr-tolerant construction), i.e. trains smooth_l1 while
# every log line says bounded_mse. SNAPSHOT_CHECK + SHAPE_CHECK together close that off.
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/lam_plain_rlfv_xemb_v1_${TEACHER}_learned_train_config_v052.json
REF_CONFIG=$WD/sbatch/rlfv_libero_xemb_v1_tv/lam_plain_rlfv_xemb_v1_lam1o5_side_learned_train_config_v052.json
FLOW_POOL_ROOT=$SCRATCH/cache/huggingface/lerobot/libero_allemb_fourcam_fullfail_flowraft32
CALIB_FILE=${CALIB_FILE:-$SCRIPT_DIR/CALIB_LAMBDA_COMMIT.txt}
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

# ⚠ NAMING CONTRACT: 06's run-dir glob is */${LAM_JOB}_rlfvxemb_${TEACHER}_learned_70k*, and the
# untouched register/rollout/aggregate stages key off the same shape. Do not "tidy" this name.
RUN_NAME=rlfvxemb_${TEACHER}_learned_$((STEPS/1000))k
if [ "$SEED" != "1000" ]; then RUN_NAME=${RUN_NAME}_seed${SEED}; fi
# The smoke must never produce a run dir that stage 6's glob could mistake for the teacher.
if [ "$SMOKE" = "1" ]; then RUN_NAME=rlfvxemb_${TEACHER}_SMOKE_${STEPS}steps_seed${SEED}; fi
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

if [ "$EXPECT_FLOW_NORM_SCALE" = "FILL_ME_FROM_STAGE2" ] || [ "$EXPECT_MANIFEST_MD5" = "FILL_ME_FROM_STAGE2" ]; then
  echo "SENTINEL_FAIL EXPECT_FLOW_NORM_SCALE / EXPECT_MANIFEST_MD5 are still sentinels."
  echo "  Run 02_verify_shards.sh, read its FLOW_NORM_SCALE and MANIFEST_MD5 lines, and pass them"
  echo "  in. Refusing to train an arm whose flow bytes are not pinned: that is how a rebuilt"
  echo "  artifact silently replaces a calibrated one."
  exit 1
fi

# --- resume: keep writing into the ORIGINAL run dir, read the checkpoint's own config ---------
RESUME_ARGS=""
if [ -n "$RESUME_FROM" ]; then
  test -d "$RESUME_FROM" || { echo "RESUME_FAIL no such checkpoint dir: $RESUME_FROM" >&2; exit 1; }
  CONFIG_PATH=$RESUME_FROM/pretrained_model/train_config.json
  test -f "$CONFIG_PATH" || { echo "RESUME_FAIL no train_config.json under $RESUME_FROM" >&2; exit 1; }
  OUTPUT_DIR=$(dirname "$(dirname "$RESUME_FROM")")
  RESUME_ARGS="--resume=true"
  echo "RESUME from $RESUME_FROM -> continuing $OUTPUT_DIR"
  echo "⚠ the reference arm's rule is NEVER RESUME THE LAM (known resume KeyError) -- a clean"
  echo "  rerun is the documented recovery. You are off that path deliberately."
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
# ⚠ LEROBOT_VIDEO_DECODER_CACHE_SIZE is deliberately NOT set: the reference teacher does not set
# it either, so leaving the env default in place keeps the dataloader identical between the two
# arms. The LIBERO-plus flow arm sets 20, but its comparator does too. If MaxRSS becomes a
# problem, setting it is comparability-neutral -- but say so in runs.md.
# The flow tree FIRST: it shares the package name lerobot_policy_lam_plain with the frozen
# standard snapshot, the CLAM/DINO snapshots, and an editable install inside rlfv2 -- PYTHONPATH
# order is the only selector. SNAPSHOT_CHECK turns that from a hope into a fact.
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true
echo "TRAIN $RUN_NAME (${NPROC}x${BATCH}=$((NPROC * BATCH)) eff, ${WORKERS}w/rank, seed=$SEED, lambda=$LAMBDA) -> $OUTPUT_DIR"
echo "MEMORY_WATCH cap is 488.3 GiB (-c 80). The flow column cost +50% host RAM on LIBERO-plus"
echo "  (158 GiB vs 105). Check 'sacct -j \$SLURM_JOB_ID -o MaxRSS' after ~1 h."
echo "EXPECT ~5:05 wall (reference LAM 45408556 was 4:11:05; flow cost +20-22% on both siblings)."
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '->', lerobot.__file__, '| lam_plain ->', m.__file__)"

# --- FORK_CHECK: the dataloader must be the reference teacher's, not Oliver's pi05-patched copy
python - "$LEROBOT_CODE_DIR" <<'PYEOF'
import sys
from pathlib import Path
import lerobot
want = Path(sys.argv[1]).resolve()
got = Path(lerobot.__file__).resolve()
assert str(got).startswith(str(want)), (
    f"FORK_CHECK_FAIL lerobot resolved to {got}, not the reference arm's fork {want}. The two "
    f"6ca5209c copies on this cluster are NOT identical (Oliver's is pi05-patched and lacks "
    f"Felix's factory.py mixer guard), so training on the other one adds a second lever.")
print(f"FORK_CHECK_OK lerobot {lerobot.__version__} -> {got}")
PYEOF

# --- GUARDS -------------------------------------------------------------------------------------
if [ -z "$RESUME_FROM" ]; then
python - "$CONFIG_PATH" "$SEED" "$EXPECT_CAMERA" "$EXPECT_EPISODES" "$EXPECT_ODI" \
         "$POLICY_CODE_DIR" "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" "$EXPECT_CLIP_PX" \
         "$LAMBDA" "$CALIB_FILE" "$FLOW_POOL_ROOT" "$EXPECT_MANIFEST_MD5" \
         "$EXPECT_POOL_EPISODES" "$EXPECT_POOL_FRAMES" "$REF_CONFIG" "$STEPS" <<'PYEOF'
import hashlib, importlib, json, sys
from pathlib import Path

(cfg_path, seed, exp_cam, exp_eps, exp_odi, code_dir, exp_flow_key, exp_scale, exp_clip,
 lam, calib_file, flow_pool, exp_manifest_md5, exp_pool_eps, exp_pool_frames, ref_config,
 steps) = sys.argv[1:18]

from lerobot_policy_lam_plain.configuration_lam import LAMConfig
raw = json.load(open(cfg_path))
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
# Lambda is CLI-only by design so a dropped flag fails closed -- but LAMConfig.__post_init__
# REQUIRES flow_decoder_weight > 0 whenever the flow gate is on, so it must be injected here or
# this whole guard block dies on construction before checking anything. That exact trap made
# ~40 assertions dead code on run10-mg and reappeared on the LIBERO-plus port.
assert "flow_decoder_weight" not in raw["policy"], (
    "CONFIG_FAIL flow_decoder_weight must not be committed to the config JSON -- the CLI is its "
    "only source (make_flowbmse_bundle_lib.py never writes it)")
policy_kwargs["flow_decoder_weight"] = float(lam)
cfg = LAMConfig(**policy_kwargs)

# --- SNAPSHOT_CHECK -------------------------------------------------------------------------
import lerobot_policy_lam_plain as pkg
loaded, expected = Path(pkg.__file__).resolve().parent, Path(code_dir).resolve()
assert str(loaded).startswith(str(expected)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}, expected under {expected}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

# --- WINDOW_CHECK ---------------------------------------------------------------------------
odi = cfg.observation_delta_indices
assert odi == json.loads(exp_odi), f"WINDOW_CHECK_FAIL expected {exp_odi}, got {odi}"
print(f"WINDOW_CHECK_OK offsets={cfg.future_frame_offsets} -> observation_delta_indices={odi}")

# --- CAMERA_CHECK: SIDEVIEW. The single most portable-looking constant, and the wrong one on
# both sibling benchmarks. A stale LIBERO camera literal already cost the CLAM arm 5 h of queue.
assert cfg.camera_keys == [exp_cam], f"CAMERA_CHECK_FAIL {cfg.camera_keys} != [{exp_cam}]"
assert cfg.camera_key == exp_cam, f"CAMERA_CHECK_FAIL camera_key={cfg.camera_key}"
assert raw["dataset"]["video_keys_to_load"] == [exp_cam], "CAMERA_CHECK_FAIL video_keys_to_load"
assert cfg.dual_view_augmentation is False, (
    "CAMERA_CHECK_FAIL dual_view_augmentation must be False -- the precomputed flow was "
    "extracted from the RAW frames and would mismatch augmented views")
print(f"CAMERA_CHECK_OK single view: [{exp_cam}] dual_view_aug=False")

# --- SCHEDULE_CHECK ---------------------------------------------------------------------------
# The plain-LIBERO lam1o5 family is 70k, exported at ckpt070000. LIBERO-plus n2 is 100k. `steps`
# is a CLI arg and NOT a config key, so EQUIVALENCE below is structurally blind to it.
import os as _os
if _os.environ.get("SMOKE") == "1":
    print(f"SCHEDULE_CHECK_SMOKE steps={steps} -- the 70k assert is bypassed HERE AND HERE ONLY; "
          f"the real run re-runs this same block with SMOKE unset")
else:
    assert int(steps) == 70000, (
        f"SCHEDULE_CHECK_FAIL STEPS={steps} -- the plain-LIBERO lam1o5 family is 70k and the "
        f"reference teacher 45408556 trained 70k, exported at ckpt070000. 100k is the LIBERO-plus "
        f"constant and would move TWO levers: 43% more steps and a different LR at every step.")
assert raw["policy"].get("scheduler_decay_steps") == 200000, (
    "SCHEDULE_CHECK_FAIL scheduler_decay_steps must stay at the reference's 200000 -- lerobot "
    "rescales the cosine to STEPS, so changing it makes the same step index a different model")
print(f"SCHEDULE_CHECK_OK steps={steps} decay={raw['policy']['scheduler_decay_steps']} (as the reference)")

# --- BUDGET_CHECK -----------------------------------------------------------------------------
eps = raw["dataset"]["episodes"]
assert len(eps) == int(exp_eps), f"BUDGET_CHECK_FAIL {len(eps)} != {exp_eps}"
assert eps == sorted(set(eps)), "BUDGET_CHECK_FAIL episodes not sorted/unique"
print(f"BUDGET_CHECK_OK {len(eps)} teacher episodes (the reference arm's lam1 pooled subset)")

# --- FLOW_CHECK: the arm's identity. A silent gate-off would retrain the reference under a new name.
assert cfg.use_flow_decoder is True, "FLOW_CHECK_FAIL use_flow_decoder is off"
assert cfg.flow_label_key == exp_flow_key, f"FLOW_CHECK_FAIL flow_label_key={cfg.flow_label_key!r}"
assert f"{cfg.flow_norm_scale:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_CHECK_FAIL flow_norm_scale={cfg.flow_norm_scale} != {exp_scale} (from the manifest)")
assert cfg.flow_diagnostics is True, (
    "FLOW_CHECK_FAIL diagnostics are OFF -- then nothing measures whether the flow objective "
    "reaches the shared latent, and a null SR result cannot be told apart from an objective "
    "that never arrived. On run10b the in-run flow_loss-vs-floor signal was the ONLY instrument "
    "that tracked SR; both probes pointed the wrong way. It cannot be recovered after the run.")
assert cfg.flow_decoder_conditioning == "latent_only", (
    f"FLOW_CHECK_FAIL flow_decoder_conditioning={cfg.flow_decoder_conditioning!r} -- LAOF's "
    "released d_flow (FlowDecoder_WOX1) conditions on the latent ONLY. With the frame in scope "
    "the head solves most of the task off the image and the latent is bypassed. "
    "'frame_plus_latent' is the calibration control, never the run. ⚠ It is also the dataclass "
    "DEFAULT, so a config that merely omits the key silently runs the control.")
print(f"FLOW_CHECK_OK key={cfg.flow_label_key} norm_scale={cfg.flow_norm_scale:.6f} "
      f"conditioning={cfg.flow_decoder_conditioning} diagnostics=on")

# --- SHAPE_CHECK ------------------------------------------------------------------------------
_shape = raw["policy"].get("flow_loss_shape")
_clip = raw["policy"].get("flow_clip_px")
assert _shape == "bounded_mse", (
    f"SHAPE_CHECK_FAIL flow_loss_shape={_shape!r}, expected 'bounded_mse'. smooth_l1 on an "
    f"unbounded target is the objective run10-mg ran and the 2026-09-02 loss-geometry "
    f"investigation refuted (68.5% of its gradient fits the sign of sub-pixel noise); it scored "
    f"BELOW its no-flow comparator on MimicGen. ⚠ It is also the dataclass DEFAULT.")
assert _clip is not None and abs(float(_clip) - float(exp_clip)) < 1e-9, (
    f"SHAPE_CHECK_FAIL flow_clip_px={_clip!r}, expected {exp_clip} px -- identical to run10b's "
    f"and run13's, so this arm moves the benchmark and not the objective. Stage 1's "
    f"CLIP_VERDICT confirms it is load-bearing on this pool.")
_cfgmod = importlib.import_module("lerobot_policy_lam_plain.configuration_lam")
assert "flow_loss_shape" in _cfgmod.LAMConfig.__dataclass_fields__, (
    "SHAPE_CHECK_FAIL the DEPLOYED package has no flow_loss_shape field, so it would ignore the "
    "key and silently train smooth_l1. Deploy the 3da8dc0 snapshot before submitting.")
print(f"SHAPE_CHECK_OK flow_loss_shape={_shape} flow_clip_px={float(_clip)} "
      f"(and the deployed package honours the field)")

# --- LAMBDA_CHECK -----------------------------------------------------------------------------
lam_f = float(lam)
assert lam_f > 0, f"LAMBDA_CHECK_FAIL lambda={lam_f}"
assert lam_f < 1.0, (f"LAMBDA_CHECK_FAIL lambda={lam_f} -- LAOF's code carries no weight at all "
                     f"(1.0/1.0) because both its losses live in one frozen-DINOv2 feature space. "
                     f"Ours are pixel recon + a raw-flow head, so at 1.0 flow would swamp recon.")
calib_p = Path(calib_file)
if calib_file == "UNCALIBRATED":
    print(f"LAMBDA_CHECK_OK lambda={lam_f} (CALIBRATION BAND BYPASSED -- off-protocol, record it)")
elif not calib_p.is_file():
    raise SystemExit(
        f"LAMBDA_CHECK_FAIL no calibration receipt at {calib_file}. Run 04_calibrate_lambda.sh "
        "first (it writes the file), or -- for a DELIBERATE off-calibration run -- set "
        "CALIB_FILE=UNCALIBRATED so the deviation is recorded in the job log. The sibling arms' "
        "lambdas are NOT transferable: the same rule gave 7.38e-02 on MimicGen and 8.01e-03 on "
        "LIBERO-plus, 9.2x apart.")
else:
    calib = float(calib_p.read_text().strip())
    ratio = lam_f / calib if calib > 0 else float("inf")
    assert 1 / 3 <= ratio <= 3, (
        f"LAMBDA_CHECK_FAIL lambda={lam_f:.6e} is {ratio:.2f}x the calibrated {calib:.6e} "
        f"(band 0.33x-3x). A transcription slip is far more likely than a deliberate 10x.")
    print(f"LAMBDA_CHECK_OK lambda={lam_f} ({ratio:.2f}x the calibrated {calib:.6e}; absent from "
          f"the config JSON by design; injected as --policy.flow_decoder_weight)")

# --- FLOW_ARTIFACT_CHECK: the data half of the arm --------------------------------------------
pool = Path(flow_pool)
info = json.loads((pool / "meta/info.json").read_text())
assert info["total_episodes"] == int(exp_pool_eps) and info["total_frames"] == int(exp_pool_frames), (
    f"FLOW_ARTIFACT_CHECK_FAIL pool is {info['total_episodes']}/{info['total_frames']}, expected "
    f"{exp_pool_eps}/{exp_pool_frames} -- a different pool voids comparability with the reference")
feats = info["features"]
assert exp_flow_key in feats, f"FLOW_ARTIFACT_CHECK_FAIL {exp_flow_key} missing from the pool"
assert list(feats[exp_flow_key]["shape"]) == [32, 32, 2], f"FLOW_ARTIFACT_CHECK_FAIL shape {feats[exp_flow_key]['shape']}"
assert feats[exp_flow_key]["dtype"] == "float16", f"FLOW_ARTIFACT_CHECK_FAIL dtype {feats[exp_flow_key]['dtype']}"
vkey = exp_flow_key + "_is_valid"
assert vkey in feats, f"FLOW_ARTIFACT_CHECK_FAIL {vkey} missing (the model tripwires on it)"
assert exp_cam in feats, f"FLOW_ARTIFACT_CHECK_FAIL the twin lost {exp_cam}"
manifest = pool / "flow_manifest.json"
assert manifest.is_file(), f"FLOW_ARTIFACT_CHECK_FAIL no flow_manifest.json at {manifest}"
md5 = hashlib.md5(manifest.read_bytes()).hexdigest()
assert md5 == exp_manifest_md5, (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest md5 {md5} != {exp_manifest_md5} -- these are not the flow "
    f"bytes this arm was calibrated and verified against")
man = json.loads(manifest.read_text())
assert man["offset"] == 5 and man["target_hw"] == [32, 32], man
assert man["camera_key"] == exp_cam, f"FLOW_ARTIFACT_CHECK_FAIL manifest camera {man['camera_key']}"
assert man["valid_rows"] == int(exp_pool_frames) - 5 * int(exp_pool_eps), (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest valid_rows {man['valid_rows']}")
assert f"{man['flow_norm_scale']:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_ARTIFACT_CHECK_FAIL config scale {exp_scale} != manifest {man['flow_norm_scale']}")
print(f"FLOW_ARTIFACT_CHECK_OK {pool.name}: {info['total_episodes']} eps / {info['total_frames']} fr, "
      f"{man['valid_rows']} valid pairs, {man['model']} iters={man['iters']}, manifest md5 {md5}")

# --- SEED_CHECK: 1003 is REQUIRED here, inverting both siblings' negative control --------------
assert int(seed) == 1003, (
    f"SEED_CHECK_FAIL effective seed={seed}. The reference teacher 45408556 is seed 1003 (the "
    f"seed-1000 LIBERO single-view teacher collapsed at the probe gate: R2 -0.069, std 0.220). "
    f"Running this arm at 1000 would be the incomparable one -- and might collapse too.")
print(f"SEED_CHECK_OK config_seed={raw.get('seed')} (INERT) effective_seed={seed} (CLI wins), "
      f"matching the reference teacher 45408556")

# --- EQUIVALENCE: every non-flow field must equal the reference teacher's ----------------------
ref_path = Path(ref_config)
if not ref_path.exists():
    sys.exit(f"EQUIVALENCE_FAIL reference config not found at {ref_path} -- refusing to run an "
             f"arm whose comparability cannot be verified.")
ref = json.load(open(ref_path))
allowed = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics",
           "flow_decoder_conditioning", "flow_loss_shape", "flow_clip_px"}
diffs = {k for k in set(raw["policy"]) | set(ref["policy"])
         if raw["policy"].get(k) != ref["policy"].get(k)} - allowed
assert not diffs, f"EQUIVALENCE_FAIL policy differs from the reference beyond flow: {sorted(diffs)}"
# The dataset moves to the flow twin (that is the point), but the EPISODE LIST must not.
assert raw["dataset"]["episodes"] == ref["dataset"]["episodes"], "EQUIVALENCE_FAIL episode lists differ"
for k in ("video_backend", "video_keys_to_load"):
    assert raw["dataset"].get(k) == ref["dataset"].get(k), f"EQUIVALENCE_FAIL dataset.{k} differs"
assert raw.get("seed") == ref.get("seed"), "EQUIVALENCE_FAIL top-level seed field differs"
ds_moved = {k for k in set(raw["dataset"]) | set(ref["dataset"])
            if raw["dataset"].get(k) != ref["dataset"].get(k)}
assert ds_moved == {"repo_id", "root"}, f"EQUIVALENCE_FAIL dataset moved beyond the pool: {sorted(ds_moved)}"
print(f"EQUIVALENCE_OK identical to the reference teacher's config except the {len(allowed)} flow "
      f"fields and the pool path (episode list byte-identical)")
PYEOF
fi

# ============================ RESUME-PATH GUARDS ============================
if [ -n "$RESUME_FROM" ]; then
python - "$RESUME_FROM/pretrained_model/train_config.json" "$POLICY_CODE_DIR" "$LAMBDA" \
         "$EXPECT_FLOW_KEY" "$FLOW_POOL_ROOT" "$EXPECT_MANIFEST_MD5" "$EXPECT_CLIP_PX" <<'PYEOF'
import hashlib, json, sys
from pathlib import Path
cfg_path, code_dir, lam, exp_flow_key, flow_pool, exp_manifest_md5, exp_clip = sys.argv[1:8]

import lerobot_policy_lam_plain as pkg
loaded, expected = Path(pkg.__file__).resolve().parent, Path(code_dir).resolve()
assert str(loaded).startswith(str(expected)), f"RESUME_SNAPSHOT_FAIL {loaded} not under {expected}"
print(f"RESUME_SNAPSHOT_CHECK_OK {loaded}")

pol = json.load(open(cfg_path))["policy"]
assert pol.get("use_flow_decoder") is True, "RESUME_FLOW_FAIL checkpoint has the flow gate off"
assert pol.get("flow_label_key") == exp_flow_key, "RESUME_FLOW_FAIL flow_label_key moved"
assert pol.get("flow_loss_shape") == "bounded_mse", (
    f"RESUME_FLOW_FAIL checkpoint flow_loss_shape={pol.get('flow_loss_shape')!r}")
assert abs(float(pol.get("flow_clip_px", 0)) - float(exp_clip)) < 1e-9, "RESUME_FLOW_FAIL clip moved"
print(f"RESUME_FLOW_CHECK_OK shape={pol['flow_loss_shape']} clip={pol['flow_clip_px']}")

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

MULTI=--multi_gpu; SAVE=true; WB=true; LOGF=50
if [ "$SMOKE" = "1" ]; then MULTI=""; SAVE=false; WB=false; LOGF=1; fi
"$ENV_DIR/bin/accelerate" launch $MULTI --num_processes "$NPROC" --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" $RESUME_ARGS \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --policy.flow_decoder_weight="$LAMBDA" \
  --job_name="$RUN_NAME" --output_dir="$OUTPUT_DIR" \
  --seed="$SEED" --steps="$STEPS" --batch_size="$BATCH" --num_workers="$WORKERS" \
  --distributed_timeout_s="$DIST_TIMEOUT" \
  --save_checkpoint=$SAVE --save_freq="$SAVE_FREQ" --log_freq=$LOGF \
  --wandb.enable=$WB --wandb.mode=offline --wandb.disable_artifact=true

if [ "$SMOKE" = "1" ]; then
  # The smoke's whole purpose: prove the flow column survived dataloader -> processor -> policy
  # and that its gradient reached the SHARED LATENT. Ten steps would not show this; FLOW_DIAG is
  # the instrument and it fires at step 50.
  ERR=$(ls "$SLURM_LOG_DIR/${SLURM_JOB_ID}_"*.err 2>/dev/null | head -1)
  OUT=$(ls "$SLURM_LOG_DIR/${SLURM_JOB_ID}_"*.out 2>/dev/null | head -1)
  D=$(grep -h "FLOW_DIAG" $ERR $OUT 2>/dev/null | tail -1)
  if [ -z "$D" ]; then
    echo "SMOKE_FLOW_FAIL no FLOW_DIAG line in $STEPS steps -- diagnostics fire every 50 steps on"
    echo "  rank 0, so either flow_diagnostics is off or the run stopped early."
    exit 1
  fi
  echo "SMOKE_FLOW_DIAG $D"
  python "$SCRIPT_DIR/check_smoke_flow.py" "$D"
  echo "SMOKE_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
  exit 0
fi
echo "LAM_DONE_OK $RUN_NAME seed=$SEED lambda=$LAMBDA $(date -u +%FT%TZ)"
