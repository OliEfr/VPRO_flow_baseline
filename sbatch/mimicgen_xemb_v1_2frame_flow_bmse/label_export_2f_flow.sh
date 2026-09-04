#!/bin/bash
# === MimicGen flow baseline (run10-mg) — latent-label export ===
# Usage:  sbatch --export=ALL,LAM_JOB=<teacher jobid> label_export_2f_flow.sh
#         Preflight only (~2 min, no export):  sbatch --export=ALL,LAM_JOB=<id>,PREFLIGHT_ONLY=1 ...
#
# Exports the flow-trained teacher's latents over the frontside pool. Structurally identical to
# arm A's export and to the DINO/villa-X arms'; what is specific here:
#
#   ### THE EXPORT READS THE ORIGINAL POOL, NOT THE FLOW POOL. ###
#   The teacher TRAINS on mimicgen_allemb_frontside_flowraft32 (the same pool plus two flow
#   columns, videos byte-copied). The export needs only frames, and reading the original
#   mimicgen_allemb_frontside keeps this stage byte-comparable to arm A / DINO / villa-X: same
#   root, same row identity, same 3,119,561 valid rows. The flow columns are training-time
#   supervision and have no business downstream.
#
#   THE FLOW DECODER IS DEAD WEIGHT HERE, BY DESIGN. export_latent_labels() calls only
#   _encode_sequence + bottleneck; no decoder is ever forwarded (modeling_lam.py). The flow
#   modules exist in the checkpoint (they are learned parameters) but never run, and the exported
#   latent is [1, 8] float32 exactly like arm A's. NOTHING downstream of this stage knows the
#   teacher saw flow — that is what makes the arm a single-lever ablation.
#
#   NO RAFT ANYWHERE ON THE CLUSTER. The model never contains a flow network; targets were
#   precomputed on st-07. There is no preflight for pretrained weights because there are none.
#
#   SINGLE-OFFSET TEACHER -> --latent_sequence_index MUST BE OMITTED. With the flag, index 0
#   selects the code-token axis and writes shape [8] instead of [1, 8]. The config never fails;
#   only the on-disk shape shows it. SHAPE_CHECK below is the real guard.
#
#   RUNTIME ~2 h (arm A: 1:55:44; DINO: 2:43:04). Same rows, same resolution, and unlike DINO
#   there is no frozen backbone in the inference path, so arm A's number is the right anchor.
#   -t 06:00:00 is ~3x. ### DO NOT TRIM TOWARD THE POINT ESTIMATE ### — on the DINO arm, sizing
#   the export from the teacher's own measured ratio would have TIMEOUT'd the job.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 10:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J mgxemb_label2fbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
VIEW=fbmse
LAM_JOB=${LAM_JOB:?set LAM_JOB=<teacher jobid>}
# 070000, following the teacher's STEPS=70000 -- and arm A, whose labels were exported from
# 43611696 @070000. The 100000 here was inherited from the LIBERO-plus donor along with the
# teacher's STEPS; exporting from a different step than the comparator is a second lever.
CKPT=${CKPT:-70000}
# The stem carries no checkpoint marker, so exporting from the wrong step passes every downstream
# guard and survives only in label_manifest.json. Assert the comparator's step; override
# deliberately with CKPT_OVERRIDE=<reason>, which is echoed into the log.
if [ "$CKPT" != "70000" ] && [ -z "${CKPT_OVERRIDE:-}" ]; then
  echo "CKPT_FAIL CKPT=$CKPT but arm A exported @070000; set CKPT_OVERRIDE=<reason> if intended" >&2
  exit 1
fi
[ -n "${CKPT_OVERRIDE:-}" ] && echo "CKPT_OVERRIDE ckpt=$CKPT reason: $CKPT_OVERRIDE"
BATCH_SIZE=${BATCH_SIZE:-128}
WORKERS=${WORKERS:-8}
CACHE_SIZE=${CACHE_SIZE:-20}
PREFLIGHT_ONLY=${PREFLIGHT_ONLY:-0}
EXPECT_CAMERA=observation.images.frontview
# md5 of scripts/labeling/label_lerobot_dataset.py -- THE FILE THIS SCRIPT ACTUALLY RUNS, and
# the same bytes that produced arm A's, the DINO arm's and the CLAM arm's labels, so this
# export stays byte-comparable to the comparator. Verified against the deployed tree
# 2026-08-25 (both copies on the cluster agree; file unchanged since 2026-06-08).
# WAS 5d8d4c77806e5c9f7b7d4efc7f7b9070 -- that is the md5 of a DIFFERENT file, the oracle
# arm's label_ORACLE_dataset.py (brain: oracle-latent-baseline-arms). It was lifted here
# with the guard. The guard would have fired correctly and killed stage 3 AFTER the 5h30m
# teacher had already run. A guard is only as good as the constant in it.
EXPECT_LABELER_MD5=f3a4d7d7171dc701047e48b8cddb2afa
EXPECT_POOL_EPISODES=10700
EXPECT_POOL_FRAMES=3173061

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
LATENT_ACTIONS_DIR=$CODE_DIR/lerobot_latent_actions
POLICY_CODE_DIR=$CODE_DIR/${FLOW_CODE_STEM:-lerobot_policy_lam_plain_flow_3da8dc0_20260902}
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm

# Whole frontside pool, NO episode filter -- episode idx == pooled IDs so the grafted output
# stays row-aligned with the default pool (graft_labels.py asserts equal counts).
DATASET_REPO_ID=oliver/mimicgen_allemb_frontside
DATASET_ROOT=$SCRATCH/cache/huggingface/lerobot/mimicgen_allemb_frontside

TRAIN_ROOT=$SCRATCH/runs_lerobot/outputs/train
CHECKPOINT_PATH=$(ls -d "$TRAIN_ROOT"/*/"${LAM_JOB}"_*/checkpoints/$(printf %06d "$CKPT")/pretrained_model 2>/dev/null | head -1)
test -n "$CHECKPOINT_PATH" || { echo "CKPT_FAIL no checkpoint $CKPT for job $LAM_JOB under $TRAIN_ROOT" >&2; exit 1; }

OUTPUT_STEM=mimicgen_allemb_frontside_lam${VIEW}_2f_labeled
OUTPUT_DIR="$SCRATCH/runs_lerobot/latent_labels/$OUTPUT_STEM"
OUTPUT_REPO_ID="oliver/$OUTPUT_STEM"
VIDEO_KEYS='["observation.images.frontview"]'

case "$OUTPUT_STEM" in
  *lamfbmse_2f_labeled) ;;
  *) echo "REFUSING: OUTPUT_STEM '$OUTPUT_STEM' lacks the lamflow marker" >&2; exit 1;;
esac
if [ "$PREFLIGHT_ONLY" != "1" ] && [ -d "$OUTPUT_DIR" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "REFUSING: $OUTPUT_DIR exists and this arm's graft reads it. Pass FORCE=1 only after" >&2
  echo "  confirming no consumer survives." >&2
  exit 1
fi

test -d "$CHECKPOINT_PATH"; test -f "$CHECKPOINT_PATH/config.json"
test -f "$DATASET_ROOT/meta/info.json"
test -d "$LATENT_ACTIONS_DIR"; test -d "$POLICY_CODE_DIR/src"; test -d "$LEROBOT_CODE_DIR/src"

# --- LABELER_MD5_CHECK: lerobot_latent_actions is not a git checkout, so a re-mirror silently
# --- reverts fixes. Pin the tool that writes the labels.
LABELER=$LATENT_ACTIONS_DIR/scripts/labeling/label_lerobot_dataset.py
test -f "$LABELER"
GOT_MD5=$(md5sum "$LABELER" | awk '{print $1}')
[ "$GOT_MD5" = "$EXPECT_LABELER_MD5" ] || {
  echo "LABELER_MD5_CHECK_FAIL $GOT_MD5 != $EXPECT_LABELER_MD5 ($LABELER)" >&2; exit 1; }
echo "LABELER_MD5_CHECK_OK $GOT_MD5"

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export PYTHONPATH="$POLICY_CODE_DIR/src:$LEROBOT_CODE_DIR/src:$LATENT_ACTIONS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export TORCH_HOME="$SCRATCH/cache/torch"
export TMPDIR="$SCRATCH/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="label2fflow" >/dev/null 2>&1 || true

echo "LABEL(2f flow) frontside pool <- $CHECKPOINT_PATH -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

# --- FLOW_CKPT_CHECK: provenance is a claim, the tree is the fact. Read the arm's identity out
# --- of the checkpoint the export is about to load, not out of the job name.
python - "$CHECKPOINT_PATH" "$POLICY_CODE_DIR" "$EXPECT_CAMERA" <<'PYEOF'
import json, pathlib, sys
from pathlib import Path
import lerobot_policy_lam_plain as pkg

loaded = Path(pkg.__file__).resolve()
expected_root = Path(sys.argv[2]).resolve()
assert str(loaded).startswith(str(expected_root)), f"SNAPSHOT_CHECK_FAIL loaded {loaded}"
print(f"SNAPSHOT_CHECK_OK {loaded}")

cfg = json.loads((pathlib.Path(sys.argv[1]) / "config.json").read_text())
assert cfg["type"] == "lam_plain", f"FLOW_CKPT_CHECK_FAIL policy type {cfg['type']!r}"
assert cfg.get("use_flow_decoder") is True, (
    "FLOW_CKPT_CHECK_FAIL this checkpoint has use_flow_decoder=false -- it is arm A's teacher (or "
    "a gate-off run), not this arm's. Exporting it would produce a duplicate of arm A's labels "
    "under the flow stem.")
assert cfg.get("camera_key") == sys.argv[3], f"FLOW_CKPT_CHECK_FAIL camera_key={cfg.get('camera_key')!r}"
assert cfg.get("future_frame_offsets") in ([5], (5,)), f"FLOW_CKPT_CHECK_FAIL offsets {cfg.get('future_frame_offsets')}"
assert cfg.get("quant_dim") == 8 and cfg.get("code_seq_len") == 1, "FLOW_CKPT_CHECK_FAIL latent geometry"
print(f"FLOW_CKPT_CHECK_OK use_flow_decoder=True, flow_label_key={cfg.get('flow_label_key')}, "
      f"flow_norm_scale={cfg.get('flow_norm_scale')}, lambda={cfg.get('flow_decoder_weight')}, "
      f"camera={cfg.get('camera_key')}, latent=[{cfg.get('code_seq_len')}, {cfg.get('quant_dim')}]")
print("INDEX_FLAG_OK single offset -> --latent_sequence_index omitted")
PYEOF

if [ "$PREFLIGHT_ONLY" = "1" ]; then
  echo "PREFLIGHT_ONLY=1 set; stopping before the export."
  exit 0
fi

rm -rf "$OUTPUT_DIR"
python "$LABELER" \
  --policy.path="$CHECKPOINT_PATH" \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --policy.device=cuda \
  --dataset_repo_id="$DATASET_REPO_ID" --dataset_root="$DATASET_ROOT" \
  --output_dir="$OUTPUT_DIR" --output_repo_id="$OUTPUT_REPO_ID" \
  --feature_prefix=latent_labels \
  --batch_size="$BATCH_SIZE" --num_workers="$WORKERS" \
  --video_keys_to_load="$VIDEO_KEYS" \
  --force=true

# --- SHAPE/POOL_CHECK: the only trustworthy proof the export is what we think it is.
python - "$OUTPUT_DIR" "$EXPECT_POOL_EPISODES" "$EXPECT_POOL_FRAMES" <<'PYEOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
info = json.loads((root / "meta" / "info.json").read_text())
feats = info["features"]
lat = feats["latent_labels.continuous_vector_latents"]["shape"]
print(f"SHAPE_CHECK continuous={lat} valid={feats['latent_labels.valid']['shape']}")
assert list(lat) == [1, 8], f"SHAPE_CHECK_FAIL expected [1,8], got {lat} -- was --latent_sequence_index passed?"

eps, fr = info["total_episodes"], info["total_frames"]
assert (eps, fr) == (int(sys.argv[2]), int(sys.argv[3])), (
    f"POOL_CHECK_FAIL exported {eps} episodes / {fr} frames, expected {sys.argv[2]} / {sys.argv[3]}. "
    "A different pool voids the comparison against arm A and breaks the graft's row alignment.")

# The flow columns must NOT have travelled into the labeled root: the export reads the original
# pool, and their presence would mean it read the flow pool instead.
stray = [k for k in feats if k.startswith("flow_labels.")]
assert not stray, f"POOL_CHECK_FAIL labeled root carries flow columns {stray} -- the export read the FLOW pool"

for cam in ("frontview", "sideview"):
    assert f"observation.images.{cam}" in feats, f"POOL_CHECK_FAIL labeled root lost camera {cam}"
stats = json.loads((root / "meta" / "stats.json").read_text())
assert "latent_labels.continuous_vector_latents" in stats, "STATS_CHECK_FAIL no latent stats"
print(f"SHAPE_CHECK_OK [1,8], {eps} episodes / {fr} frames, both cameras, stats present, no flow columns")
PYEOF

echo "LABEL_DONE_OK flow 2f $(date -u +%FT%TZ)"
