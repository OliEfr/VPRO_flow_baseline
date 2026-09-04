#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 14:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J lpn2_lam_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === LIBERO-plus run13 — STAGE 5: LAM teacher, single view, BOUNDED-MSE FLOW LOSS ===
#
#     L = L_recon + lambda * mse(tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px))
#
# The LIBERO-plus sibling of MimicGen run10b. Everything except the flow objective is run3's
# (ours, single-view) teacher: same 31,188 episodes, same frontview camera, same [0, 5] window,
# same 8-d continuous latent, same 100k schedule, same seed 1000. EQUIVALENCE asserts that field
# by field against run3's own config, allowing exactly the 7 flow keys.
#
# WHY THIS ARM RUNS ON A SECOND BENCHMARK. run10b answered "does LAOF's loss shape matter?" on
# MimicGen: yes -- +0.0400 SR over run10-mg's smooth_l1 arm at both checkpoints (z +1.99/+1.94),
# and +0.014/+0.020 over the no-flow arm A (~1 sigma, not significant). That last margin is the
# open question: a ~1-sigma effect on one benchmark is a hint, not a result. LIBERO-plus is the
# benchmark where our latent lever is largest (+12.31 pp) and where LAOF's own paper reports its
# +4.2 pp, so it is the fairest place for motion supervision to show a real gain if it has one.
#
# WHAT MOVED AND WHAT DID NOT, relative to run10b:
#   moved:      the benchmark, and with it the pool, the camera key (LIBERO-plus suffixes it
#               with _image), the teacher schedule (100k here, 70k on MimicGen), the episode
#               budget (31,188 vs 9,750), the flow artifact, and lambda (re-calibrated: gradient
#               scales do not transfer -- MimicGen's balanced beta was 14x LIBERO-plus's on the
#               CLAM arm).
#   NOT moved:  flow_loss_shape=bounded_mse, flow_clip_px=3.62, latent_only conditioning,
#               stride 5, the 32x32 grid, raft_large iters=12. One lever, not two.
#
#   flow_clip_px stays 3.62 px even though this pool's flow tail is HEAVIER than MimicGen's
#   (p99 16.65 vs 11.73 px, job 45408363). LAOF's own LIBERO sigma=0.05 would be 18.1 px, which
#   sits just above this pool's p99 and would therefore clip ~nothing -- collapsing the arm into
#   the unclipped variant. Recorded as an open question in README.md, not silently resolved.
#
# LAMBDA IS NOT INHERITED and is not in the config JSON. Stage 4 measures it on THIS pool and
# writes CALIB_LAMBDA_COMMIT.txt; LAMBDA_CHECK below fails closed without that receipt. The CLI
# is lambda's only source, so a dropped flag fails rather than training at a stale weight.
#
# TWO CONSTANTS MUST BE PASTED IN FROM STAGE 2 before this can run: EXPECT_FLOW_NORM_SCALE and
# EXPECT_MANIFEST_MD5, both printed by 02_verify_shards.sh. They are deliberately not read from
# the manifest at run time -- pinning them is the whole point, since it is what detects a pool
# that changed under a calibrated arm.
#
# Usage:
#   LAMBDA=<value> sbatch 05_train_lam_flowbmse.sh
#   LAMBDA=<value> RESUME_FROM=<abs path to checkpoints/NNNNNN> sbatch 05_train_lam_flowbmse.sh
#
# -t is 14 h, not the 36 h the n2 reference uses: run3's teacher took 6:07:33 and the flow
# decoder cost +20% on MimicGen, so ~7.3 h is expected and 14 h is ~1.9x headroom. A 36 h
# request invites Slurm to defer the job behind a pending reservation (see the dino arm).

set -euo pipefail
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
VIEW=flowbmse       # names the config + run; NOT a camera selector (see CAM_MODE)
CAM_MODE=single     # frontview only, exactly like run3. Kept separate from VIEW because the
                    # camera guard keys off it: folding them would make VIEW=flowbmse silently
                    # take the two-camera branch and assert the wrong wiring.
SEED=1000
STEPS=100000
SAVE_FREQ=10000
NPROC=4             # GPUs; NPROC x BATCH is the effective batch
BATCH=32            # PER RANK
WORKERS=${WORKERS:-20}           # PER RANK
CACHE_SIZE=${CACHE_SIZE:-20}     # LEROBOT_VIDEO_DECODER_CACHE_SIZE. 20, not 100.
EXPECT_EPISODES=31188            # panda 400 + play 3,793 + iiwa 14,135 + kinova3 12,860
EXPECT_ODI="[0, 5]"              # 2-frame window; flow t->t+5 is the matched motion quantity
RESUME_FROM=${RESUME_FROM:-}

# --- flow arm constants ----------------------------------------------------------------------
LAMBDA=${LAMBDA:?LAMBDA is required -- run 04_calibrate_lambda.sh and pass its CALIB_LAMBDA_COMMIT}
EXPECT_FLOW_KEY=flow_labels.raft_dt5
EXPECT_CLIP_PX=3.62
# PASTE FROM STAGE 2 (02_verify_shards.sh prints both):
EXPECT_FLOW_NORM_SCALE=${EXPECT_FLOW_NORM_SCALE:-FILL_ME_FROM_STAGE2}
EXPECT_MANIFEST_MD5=${EXPECT_MANIFEST_MD5:-FILL_ME_FROM_STAGE2}
EXPECT_POOL_EPISODES=48103
EXPECT_POOL_FRAMES=7470370

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2          # reused read-only
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
# The run10b snapshot: the ONLY deployed tree with flow_loss_shape. An older flow snapshot
# accepts the key and ignores it (getattr-tolerant construction), i.e. trains smooth_l1 while
# every log line says bounded_mse. SNAPSHOT_CHECK + SHAPE_CHECK together close that off.
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/libero_plus_lam_${VIEW}_train_config.json
REF_CONFIG=$WD/sbatch/libero_plus_xemb_v1_n2/libero_plus_lam_single_train_config.json
FLOW_POOL_ROOT=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1_flowraft32
CALIB_FILE=${CALIB_FILE:-$SCRIPT_DIR/CALIB_LAMBDA_COMMIT.txt}
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
RUN_NAME=lpxemb_lam_${VIEW}_$((STEPS/1000))k_seed${SEED}
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

if [ "$EXPECT_FLOW_NORM_SCALE" = "FILL_ME_FROM_STAGE2" ] || [ "$EXPECT_MANIFEST_MD5" = "FILL_ME_FROM_STAGE2" ]; then
  echo "SENTINEL_FAIL EXPECT_FLOW_NORM_SCALE / EXPECT_MANIFEST_MD5 are still sentinels."
  echo "  Run 02_verify_shards.sh, read its FLOW_NORM_SCALE and MANIFEST_MD5 lines, and paste"
  echo "  them into this script (or export them). Refusing to train an arm whose flow bytes are"
  echo "  not pinned: that is how a rebuilt artifact silently replaces a calibrated one."
  exit 1
fi

# --- resume: keep writing into the ORIGINAL run dir, read the checkpoint's own config ---
RESUME_ARGS=""
if [ -n "$RESUME_FROM" ]; then
  test -d "$RESUME_FROM" || { echo "RESUME_FAIL no such checkpoint dir: $RESUME_FROM" >&2; exit 1; }
  CONFIG_PATH=$RESUME_FROM/pretrained_model/train_config.json
  test -f "$CONFIG_PATH" || { echo "RESUME_FAIL no train_config.json under $RESUME_FROM" >&2; exit 1; }
  OUTPUT_DIR=$(dirname "$(dirname "$RESUME_FROM")")
  RESUME_ARGS="--resume=true"
  echo "RESUME from $RESUME_FROM -> continuing $OUTPUT_DIR (workers=$WORKERS cache=$CACHE_SIZE)"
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
# The flow tree FIRST: it shares the package name lerobot_policy_lam_plain with the frozen
# standard snapshot, the CLAM and DINO snapshots, and an editable install inside rlfv2 --
# PYTHONPATH order is the only selector. SNAPSHOT_CHECK turns that from a hope into a fact.
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true
echo "TRAIN $RUN_NAME (${NPROC}x${BATCH}=$((NPROC * BATCH)) eff, ${WORKERS}w/rank, cache=$CACHE_SIZE, seed=$SEED, lambda=$LAMBDA) -> $OUTPUT_DIR"
echo "MEMORY_WATCH cap is 488.3 GiB (-c 80); run3's teacher measured 105.1 GiB. Check sacct -j \$SLURM_JOB_ID -o MaxRSS after ~1 h."
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

# --- GUARDS -----------------------------------------------------------------------------------
# Skipped on resume (the checkpoint's config is a different shape and the run was gated at
# submit time); the resume path re-checks the arm's identity separately below.
if [ -z "$RESUME_FROM" ]; then
python - "$CONFIG_PATH" "$SEED" "$CAM_MODE" "$EXPECT_EPISODES" "$EXPECT_ODI" \
         "$POLICY_CODE_DIR" "$EXPECT_FLOW_KEY" "$EXPECT_FLOW_NORM_SCALE" "$EXPECT_CLIP_PX" \
         "$LAMBDA" "$CALIB_FILE" "$FLOW_POOL_ROOT" "$EXPECT_MANIFEST_MD5" \
         "$EXPECT_POOL_EPISODES" "$EXPECT_POOL_FRAMES" "$REF_CONFIG" "$STEPS" <<'PYEOF'
import hashlib, importlib, json, sys
from pathlib import Path

(cfg_path, seed, cam_mode, exp_eps, exp_odi, code_dir, exp_flow_key, exp_scale, exp_clip,
 lam, calib_file, flow_pool, exp_manifest_md5, exp_pool_eps, exp_pool_frames, ref_config,
 steps) = sys.argv[1:18]

from lerobot_policy_lam_plain.configuration_lam import LAMConfig
raw = json.load(open(cfg_path))
policy_kwargs = {k: v for k, v in raw["policy"].items() if k in LAMConfig.__dataclass_fields__}
# Lambda is CLI-only by design so a dropped flag fails closed -- but LAMConfig.__post_init__
# REQUIRES flow_decoder_weight > 0 whenever the flow gate is on, so it must be injected here or
# the guard block dies on construction before checking anything.
assert "flow_decoder_weight" not in raw["policy"], (
    "CONFIG_FAIL flow_decoder_weight must not be committed to the config JSON -- the CLI is its "
    "only source (make_flowbmse_bundle_lp.py never writes it)")
policy_kwargs["flow_decoder_weight"] = float(lam)
cfg = LAMConfig(**policy_kwargs)

# --- SNAPSHOT_CHECK ---------------------------------------------------------------------------
import lerobot_policy_lam_plain as pkg
loaded, expected = Path(pkg.__file__).resolve().parent, Path(code_dir).resolve()
assert str(loaded).startswith(str(expected)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}, expected under {expected}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

# --- WINDOW_CHECK -----------------------------------------------------------------------------
odi = cfg.observation_delta_indices
assert odi == json.loads(exp_odi), f"WINDOW_CHECK_FAIL expected {exp_odi}, got {odi}"
print(f"WINDOW_CHECK_OK offsets={cfg.future_frame_offsets} -> observation_delta_indices={odi}")

# --- CAMERA_CHECK -----------------------------------------------------------------------------
cams = (["observation.images.frontview_image"] if cam_mode == "single" else
        ["observation.images.frontview_image", "observation.images.sideview_image"])
assert cfg.camera_keys == cams, f"CAMERA_CHECK_FAIL {cfg.camera_keys} != {cams}"
assert raw["dataset"]["video_keys_to_load"] == cams, "CAMERA_CHECK_FAIL video_keys_to_load"
assert cfg.dual_view_augmentation == (cam_mode == "multi"), "CAMERA_CHECK_FAIL dual_view_aug"
print(f"CAMERA_CHECK_OK {cam_mode} view: {cams} dual_view_aug={cfg.dual_view_augmentation}")

# --- SCHEDULE_CHECK ---------------------------------------------------------------------------
# LIBERO-plus teachers train 100k, MimicGen's flow arms 70k. Getting this wrong would compare
# run13 against run3 at different budgets, which is the confound the dino arm's 60k-vs-80k
# section warns about at length.
assert int(steps) == 100000, f"SCHEDULE_CHECK_FAIL STEPS={steps}, LIBERO-plus n2 teachers are 100k"
assert raw["policy"].get("scheduler_decay_steps") == 200000, (
    "SCHEDULE_CHECK_FAIL scheduler_decay_steps must stay at run3's 200000 -- lerobot rescales "
    "the cosine to STEPS, so changing it makes the same step index a different model")
print(f"SCHEDULE_CHECK_OK steps={steps} decay={raw['policy']['scheduler_decay_steps']} (as run3)")

# --- BUDGET_CHECK -----------------------------------------------------------------------------
eps = raw["dataset"]["episodes"]
assert len(eps) == int(exp_eps), f"BUDGET_CHECK_FAIL {len(eps)} != {exp_eps}"
assert eps == sorted(set(eps)), "BUDGET_CHECK_FAIL episodes not sorted/unique"
print(f"BUDGET_CHECK_OK {len(eps)} teacher episodes (panda 400 + play 3,793 + iiwa 14,135 + kinova3 12,860)")

# --- FLOW_CHECK: the arm's identity. A silent gate-off would train run3 again under a new name.
assert cfg.use_flow_decoder is True, "FLOW_CHECK_FAIL use_flow_decoder is off"
assert cfg.flow_label_key == exp_flow_key, f"FLOW_CHECK_FAIL flow_label_key={cfg.flow_label_key!r}"
assert f"{cfg.flow_norm_scale:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_CHECK_FAIL flow_norm_scale={cfg.flow_norm_scale} != {exp_scale} (from the manifest)")
assert cfg.flow_diagnostics is True, (
    "FLOW_CHECK_FAIL diagnostics are OFF -- then nothing measures whether the flow objective "
    "reaches the shared latent, and a null SR result cannot be told apart from an objective "
    "that never arrived. FLOW_DIAG's g_flow=|dL_flow/dz| is the only instrument for that, and "
    "it is comparability-neutral (it writes no gradient and fires on rank 0 every 50 steps).")
assert cfg.flow_decoder_conditioning == "latent_only", (
    f"FLOW_CHECK_FAIL flow_decoder_conditioning={cfg.flow_decoder_conditioning!r} -- LAOF's "
    "released d_flow (FlowDecoder_WOX1) conditions on the latent ONLY. With the frame in scope "
    "the head solves most of the task off the image and the latent is bypassed. "
    "'frame_plus_latent' is the calibration control, never the run.")
print(f"FLOW_CHECK_OK key={cfg.flow_label_key} norm_scale={cfg.flow_norm_scale:.6f} "
      f"conditioning={cfg.flow_decoder_conditioning} diagnostics=on")

# --- SHAPE_CHECK: the loss shape run10b established, carried unchanged to this benchmark ------
_shape = raw["policy"].get("flow_loss_shape")
_clip = raw["policy"].get("flow_clip_px")
assert _shape == "bounded_mse", (
    f"SHAPE_CHECK_FAIL flow_loss_shape={_shape!r}, expected 'bounded_mse'. smooth_l1 on an "
    f"unbounded target is the objective run10-mg ran and the 2026-09-02 investigation refuted "
    f"(68.5% of its gradient fits the sign of sub-pixel noise); there is no LIBERO-plus arm for it.")
assert _clip is not None and abs(float(_clip) - float(exp_clip)) < 1e-9, (
    f"SHAPE_CHECK_FAIL flow_clip_px={_clip!r}, expected {exp_clip} px (LAOF's PROCGEN sigma=0.01 "
    f"at our 256-px diagonal, identical to run10b's so this arm moves the benchmark and not the "
    f"objective). This pool's p99 is 16.65 px, so the clip is load-bearing.")
_cfgmod = importlib.import_module("lerobot_policy_lam_plain.configuration_lam")
assert "flow_loss_shape" in _cfgmod.LAMConfig.__dataclass_fields__, (
    "SHAPE_CHECK_FAIL the DEPLOYED package has no flow_loss_shape field, so it would ignore the "
    "key and silently train smooth_l1. Deploy the run10b snapshot before submitting.")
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
        "CALIB_FILE=UNCALIBRATED so the deviation is recorded in the job log. MimicGen's lambda "
        "is NOT transferable: the balanced ratio differed 14x between benchmarks on the CLAM arm.")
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
    f"{exp_pool_eps}/{exp_pool_frames} -- a different pool voids comparability with run3")
feats = info["features"]
assert exp_flow_key in feats, f"FLOW_ARTIFACT_CHECK_FAIL {exp_flow_key} missing from the pool"
assert list(feats[exp_flow_key]["shape"]) == [32, 32, 2], f"FLOW_ARTIFACT_CHECK_FAIL shape {feats[exp_flow_key]['shape']}"
assert feats[exp_flow_key]["dtype"] == "float16", f"FLOW_ARTIFACT_CHECK_FAIL dtype {feats[exp_flow_key]['dtype']}"
vkey = exp_flow_key + "_is_valid"
assert vkey in feats, f"FLOW_ARTIFACT_CHECK_FAIL {vkey} missing (the model tripwires on it)"
assert "observation.images.frontview_image" in feats, "FLOW_ARTIFACT_CHECK_FAIL pool lost the frontview camera"
manifest = pool / "flow_manifest.json"
assert manifest.is_file(), f"FLOW_ARTIFACT_CHECK_FAIL no flow_manifest.json at {manifest}"
md5 = hashlib.md5(manifest.read_bytes()).hexdigest()
assert md5 == exp_manifest_md5, (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest md5 {md5} != {exp_manifest_md5} -- these are not the flow "
    f"bytes this arm was calibrated and verified against")
man = json.loads(manifest.read_text())
assert man["offset"] == 5 and man["target_hw"] == [32, 32], man
assert man["camera_key"] == "observation.images.frontview_image", man["camera_key"]
assert man["valid_rows"] == int(exp_pool_frames) - 5 * int(exp_pool_eps), (
    f"FLOW_ARTIFACT_CHECK_FAIL manifest valid_rows {man['valid_rows']}")
assert f"{man['flow_norm_scale']:.6f}" == f"{float(exp_scale):.6f}", (
    f"FLOW_ARTIFACT_CHECK_FAIL config scale {exp_scale} != manifest {man['flow_norm_scale']}")
print(f"FLOW_ARTIFACT_CHECK_OK {pool.name}: {info['total_episodes']} eps / {info['total_frames']} fr, "
      f"{man['valid_rows']} valid pairs, {man['model']} iters={man['iters']}, manifest md5 {md5}")

print(f"SEED_CHECK config_seed={raw.get('seed')} (INERT) effective_seed={seed} (CLI wins)")

# --- EQUIVALENCE: every non-flow field must equal run3's --------------------------------------
ref_path = Path(ref_config)
if not ref_path.exists():
    sys.exit(f"EQUIVALENCE_FAIL reference config not found at {ref_path} -- refusing to run an "
             f"arm whose comparability cannot be verified. (The dino arm degrades this to a "
             f"warning; run13 does not, because a missing reference is exactly when a silent "
             f"divergence gets through.)")
ref = json.load(open(ref_path))
allowed = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics",
           "flow_decoder_conditioning", "flow_loss_shape", "flow_clip_px"}
diffs = {k for k in set(raw["policy"]) | set(ref["policy"])
         if raw["policy"].get(k) != ref["policy"].get(k)} - allowed
assert not diffs, f"EQUIVALENCE_FAIL policy differs from run3 beyond flow: {sorted(diffs)}"
# The dataset moves to the flow pool (that is the point), but the EPISODE LIST must not. The
# dino clone allows episodes to differ; run13 does not -- the arms are only comparable if the
# teacher sees the same episodes.
assert raw["dataset"]["episodes"] == ref["dataset"]["episodes"], "EQUIVALENCE_FAIL episode lists differ"
for k in ("video_backend", "video_keys_to_load"):
    assert raw["dataset"].get(k) == ref["dataset"].get(k), f"EQUIVALENCE_FAIL dataset.{k} differs"
assert raw.get("seed") == ref.get("seed"), "EQUIVALENCE_FAIL top-level seed differs"
# (lambda's absence from the JSON is already asserted above, before LAMConfig construction)
print(f"EQUIVALENCE_OK identical to run3's teacher config except the {len(allowed)} flow fields "
      f"and the pool path (episode list byte-identical)")
PYEOF
fi

# ============================ RESUME-PATH GUARDS ============================
# The block above is gated on a fresh start, but --policy.flow_decoder_weight below stays live,
# so draccus would happily merge a DIFFERENT lambda over the checkpoint's committed one and the
# two-regime history would be unrecoverable from any artifact. A resume cannot re-check run3
# equivalence (it has no fresh config), but it MUST re-check the arm's identity and lambda.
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
