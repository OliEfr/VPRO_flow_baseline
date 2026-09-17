#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -J libtv_flow_assemble
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === plain-LIBERO run14-lib — STAGE 3: assemble the flow-augmented pool twin, then verify it ===
#
# Builds libero_allemb_fourcam_fullfail_flowraft32: the source pool's columns plus
# flow_labels.raft_dt5 [32,32,2] float16 and flow_labels.raft_dt5_is_valid int8, with the videos
# SYMLINKED rather than copied. No GPU: this stage is pure I/O.
#
# ⚠ SYMLINKS, NOT HARDLINKS -- and this is the one place the plain-LIBERO port genuinely differs
#   from its LIBERO-plus sibling. The source pool lives in Felix's tree on /gpfs/projects (fsid
#   ef0009700000008); the twin must live on /gpfs/scratch (ef0009600000002). Separate
#   filesystems, so os.link() raises EXDEV. The LP assembler catches that and silently falls back
#   to copying, which here would materialise 55 GB of duplicated video on a group scratch that is
#   90% full -- without anyone deciding to. assemble_flow_pool_lib.py makes the mode explicit and
#   refuses to fall back. Path.stat() follows symlinks, so the verifier's inode-first
#   VIDEOS_IDENTICAL check still passes and still proves the twin reads the very bytes the
#   reference teacher (45408556) trained on.
#     COPY_VIDEOS=1 is the fallback if symlinks ever misbehave under torchcodec (+55 GB).
#
# WHAT IT COSTS: the flow column runs ~4.15 kB/row after SNAPPY (measured on the LIBERO-plus
#   twin: ~31 GB of new parquet for 7,470,370 rows), so this pool's 4,865,513 rows come to
#   ~20 GB. Symlinking the 328 videos adds ~0 bytes.
#   ⚠ The brain's mimicgen-flow-baseline page estimates "182 B/row => ~0.6 GB of parquet". That
#   figure is wrong by ~23x against the artifacts actually built; it was measured on a
#   sub-dataset. Budget from the number above.
#
# ORDER: this must run AFTER stage 2, because it copies stage 2's manifest.json into the twin as
# flow_manifest.json, which is where stage 5's FLOW_ARTIFACT_CHECK looks for it and md5s it.
#
# Usage:  sbatch 03_assemble_pool.sh
#         COPY_VIDEOS=1 sbatch 03_assemble_pool.sh    # byte-copy instead of symlink (+55 GB)
# Resumable: a data file already written with the right row count and both flow columns is
# skipped, and existing links are left alone.

set -euo pipefail

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2
ENV_DIR=$FELIX_ROOT/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
RUN_SET=rlfv_libero_xemb_v1_tv_flowbmse
SCRIPT_DIR=$WD/sbatch/$RUN_SET
LEROBOT_CODE_DIR=$FELIX_ROOT/code/lerobot_fork_6ca5209c_20260626   # Felix's: see 02's header

export POOL=$FELIX_ROOT/runs_root/cache/huggingface/lerobot/libero_allemb_four_cam/full_with_failures
TWIN=$SCRATCH/cache/huggingface/lerobot/libero_allemb_fourcam_fullfail_flowraft32
SHARDS=$SCRATCH/datasets/flow_raft/libero_allemb_fourcam_fullfail_sideview_dt5_32
ASSEMBLER=$SCRIPT_DIR/artifact/assemble_flow_pool_lib.py
VERIFIER=$SCRIPT_DIR/artifact/verify_flow_artifact_lib.py
ENCODING_TEST=$SCRIPT_DIR/artifact/test_flow_encoding.py
N_ROWS=${N_ROWS:-200}
if [ "${COPY_VIDEOS:-0}" = "1" ]; then VID_ARG="--copy-videos"; else VID_ARG="--symlink-videos"; fi

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/${SLURM_JOB_ID:-assemble}"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$LEROBOT_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_DATASETS_CACHE" "$TMPDIR"
test -f "$ASSEMBLER"; test -f "$VERIFIER"; test -d "$SHARDS"

echo "=== STAGE 3 assemble  job=${SLURM_JOB_ID:-none}  videos=$VID_ARG ==="
df -h "$SCRATCH" | tail -1 || true

# --- PRECONDITION: stage 2 wrote the manifest -------------------------------------------------
if [ ! -f "$SHARDS/manifest.json" ]; then
  echo "PRECONDITION_FAIL no $SHARDS/manifest.json -- run 02_verify_shards.sh first. Assembling"
  echo "  an unverified shard set would bake unchecked flow bytes into a 20 GB pool."
  exit 1
fi
echo "PRECONDITION_OK manifest present, md5 $(md5sum "$SHARDS/manifest.json" | awk '{print $1}')"

# --- NULL_SCAN: is this pool's parquet null-free? ----------------------------------------------
# The LIBERO-plus pool carried Arrow NULLs (not NaN) in four episodes' state columns, and a
# pandas round-trip had already destroyed one label export there. Our assembler is zero-copy
# pyarrow and is correct either way, so this is a REPORT, not a gate -- but if this pool has
# nulls then the exported/probed row counts must be DERIVED rather than inherited from the
# frames - 5*episodes identity, exactly as run13 had to.
python - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq
pool = Path(os.environ["POOL"])
files = sorted((pool / "data").rglob("*.parquet"))
total_nulls, cols_with_nulls = 0, {}
for f in files:
    md = pq.ParquetFile(f).metadata
    for rg in range(md.num_row_groups):
        for c in range(md.num_columns):
            st = md.row_group(rg).column(c)
            n = st.statistics.null_count if st.statistics is not None else 0
            if n:
                name = md.schema.column(c).path_in_schema
                cols_with_nulls[name] = cols_with_nulls.get(name, 0) + n
                total_nulls += n
if total_nulls:
    print(f"NULL_SCAN_FOUND {total_nulls} nulls across {len(cols_with_nulls)} columns: "
          f"{sorted(cols_with_nulls.items())[:8]}")
    print("NULL_SCAN_NOTE the zero-copy assembler preserves these, but DERIVE the export/probe "
          "row counts instead of using frames - 5*episodes.")
else:
    print(f"NULL_SCAN_CLEAN 0 nulls over {len(files)} data files -- the "
          "frames - 5*episodes row identity holds and the untouched probe's exact-equality "
          "assert (4,707,223) is safe.")
PY

# --- the encoder is proven against lerobot's own writer BEFORE it writes 20 GB -----------------
# The MimicGen flow twin was written by the pinned fork's modify_features and has trained a real
# teacher, so its parquet column is ground truth for "correct". This asserts our encoder is
# arrow-equal to it, and that a transposed grid would be detectably different.
python "$ENCODING_TEST"

# --- assemble -----------------------------------------------------------------------------------
python "$ASSEMBLER" \
  --pool-root "$POOL" --shards-dir "$SHARDS" --out-dir "$TWIN" $VID_ARG

# --- the manifest travels with the pool, because that is where stage 5 looks for it ------------
cp "$SHARDS/manifest.json" "$TWIN/flow_manifest.json"
MMD5=$(md5sum "$TWIN/flow_manifest.json" | awk '{print $1}')
SMD5=$(md5sum "$SHARDS/manifest.json" | awk '{print $1}')
if [ "$MMD5" != "$SMD5" ]; then echo "MANIFEST_COPY_FAIL $MMD5 != $SMD5"; exit 1; fi
echo "MANIFEST_IN_POOL_OK md5 $MMD5"

# --- verify the assembled pool ------------------------------------------------------------------
python "$VERIFIER" \
  --pool-root "$POOL" --flow-pool "$TWIN" --shards-dir "$SHARDS" --check-pool --n-rows "$N_ROWS"

echo "TWIN_APPARENT_SIZE (du counts symlink TARGETS as 0, so this is the real new cost):"
du -sh --exclude=videos "$TWIN" 2>/dev/null || true
echo "EXPECT_MANIFEST_MD5=$MMD5   <- pin this in stages 4 and 5"
echo "STAGE3_DONE_OK $(date -u +%FT%TZ)"
