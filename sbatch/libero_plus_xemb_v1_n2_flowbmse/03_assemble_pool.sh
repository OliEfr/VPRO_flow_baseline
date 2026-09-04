#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -J lpn2_flow_assemble
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === LIBERO-plus run13 — STAGE 3: assemble the flow-augmented pool twin, then verify it ===
#
# Builds libero_plus_xemb_v1_flowraft32: the source pool's columns plus
# flow_labels.raft_dt5 [32,32,2] float16 and flow_labels.raft_dt5_is_valid int8, with the
# videos HARDLINKED rather than copied. No GPU: this stage is pure I/O.
#
# WHAT IT COSTS, measured off the MimicGen twin's real files rather than estimated: the flow
# column runs ~4.27 kB/row after SNAPPY (the MimicGen twin's first data file is 1,828.6 MB for
# 428,195 rows), so 7,470,370 rows come to ~32 GB of new parquet. Hardlinking the 169,840 videos
# adds ~0 bytes, against ~87 GB if they were copied. Group scratch was 8.58/9.77 TB on
# 2026-09-04, so the whole artifact (30 GB shards + 32 GB twin) fits inside the headroom with
# room to spare -- but a byte-copied twin plus a later label export (88 GB) would not have been
# comfortable.
#   ⚠ The brain's mimicgen-flow-baseline page estimates "182 B/row ⇒ ~0.6 GB of parquet". That
#   figure is wrong by ~23x against the artifact that was actually built; it was measured on a
#   sub-dataset. The number above comes from the deployed twin.
#
# ORDER: this must run AFTER stage 2, because it copies stage 2's manifest.json into the twin as
# flow_manifest.json, which is where stage 5's FLOW_ARTIFACT_CHECK looks for it and md5s it.
#
# Usage:  sbatch 03_assemble_pool.sh
#         COPY_VIDEOS=1 sbatch 03_assemble_pool.sh    # byte-copy instead of hardlink (+87 GB)
# Resumable: a data file already written with the right row count and both flow columns is
# skipped, and existing hardlinks are left alone.

set -euo pipefail

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
SCRIPT_DIR=$WD/sbatch/$RUN_SET
LEROBOT_CODE_DIR=$WD/code/lerobot_fork_6ca5209c_20260626

POOL=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1
TWIN=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1_flowraft32
SHARDS=$SCRATCH/datasets/flow_raft/libero_plus_xemb_v1_frontview_dt5_32
ASSEMBLER=$SCRIPT_DIR/artifact/assemble_flow_pool_lp.py
VERIFIER=$SCRIPT_DIR/artifact/verify_flow_artifact_lp.py
ENCODING_TEST=$SCRIPT_DIR/artifact/test_flow_encoding.py
N_ROWS=${N_ROWS:-200}
VID_ARG=""
[ "${COPY_VIDEOS:-0}" = "1" ] && VID_ARG="--copy-videos"

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/${SLURM_JOB_ID:-assemble}"
export TMPDIR="$SCRATCH/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$LEROBOT_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_DATASETS_CACHE" "$TMPDIR"
test -f "$ASSEMBLER"; test -f "$VERIFIER"; test -d "$SHARDS"

echo "=== STAGE 3 assemble  job=${SLURM_JOB_ID:-none}  videos=${COPY_VIDEOS:-0} ==="
df -h "$SCRATCH" | tail -1 || true

# --- PRECONDITION: stage 2 wrote the manifest ------------------------------------------------
if [ ! -f "$SHARDS/manifest.json" ]; then
  echo "PRECONDITION_FAIL no $SHARDS/manifest.json -- run 02_verify_shards.sh first. Assembling"
  echo "  an unverified shard set would bake unchecked flow bytes into a 32 GB pool."
  exit 1
fi
echo "PRECONDITION_OK manifest present, md5 $(md5sum "$SHARDS/manifest.json" | awk '{print $1}')"

# --- the encoder is proven against lerobot's own writer BEFORE it writes 32 GB ----------------
# The MimicGen flow twin was written by the pinned fork's modify_features and has trained a real
# teacher, so its parquet column is ground truth for "correct". This asserts our encoder is
# arrow-equal to it, and that a transposed grid would be detectably different.
python "$ENCODING_TEST"

# --- assemble ---------------------------------------------------------------------------------
python "$ASSEMBLER" \
  --pool-root "$POOL" --shards-dir "$SHARDS" --out-dir "$TWIN" $VID_ARG

# --- the manifest travels with the pool, because that is where stage 5 looks for it -----------
cp "$SHARDS/manifest.json" "$TWIN/flow_manifest.json"
MMD5=$(md5sum "$TWIN/flow_manifest.json" | awk '{print $1}')
SMD5=$(md5sum "$SHARDS/manifest.json" | awk '{print $1}')
if [ "$MMD5" != "$SMD5" ]; then echo "MANIFEST_COPY_FAIL $MMD5 != $SMD5"; exit 1; fi
echo "MANIFEST_IN_POOL_OK md5 $MMD5"

# --- verify the assembled pool ----------------------------------------------------------------
python "$VERIFIER" \
  --pool-root "$POOL" --flow-pool "$TWIN" --shards-dir "$SHARDS" --check-pool --n-rows "$N_ROWS"

du -sh "$TWIN" 2>/dev/null || true
echo "EXPECT_MANIFEST_MD5=$MMD5   <- pin this in stages 4 and 5"
echo "STAGE3_DONE_OK $(date -u +%FT%TZ)"
