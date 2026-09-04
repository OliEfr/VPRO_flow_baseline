#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 03:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J lpn2_flow_verify
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === LIBERO-plus run13 — STAGE 2: verify the flow shards, write the manifest ===
#
# Fail-closed acceptance test for stage 1's output, and the ONLY place flow_norm_scale is
# derived. Two modes run here:
#
#   --check-shards  shard count == pool episodes; every shard's length == meta length; total and
#                   valid row identities hit EXACTLY (7,470,370 and 7,229,855); the last 5 rows
#                   of every episode are zero; magnitudes inside a plausibility band; and 20
#                   random episodes RECOMPUTED bit-exact. Then writes manifest.json, whose md5
#                   stage 5's FLOW_ARTIFACT_CHECK pins.
#   --decode-check  the driver's decode is bit-identical to what the LeRobot dataloader returns
#                   for the same (episode, t) and (episode, t+5). Frame misalignment is the one
#                   failure that yields a plausible artifact and a meaningless teacher, and it
#                   cannot be seen by inspecting either side alone.
#
# WHY THE DETERMINISM RE-RUN MATTERS HERE MORE THAN ON MIMICGEN: stage 1 shards this pool across
# 8 concurrent processes. Concurrency plus tmp-then-rename is safe by construction, but "safe by
# construction" is exactly the claim a bit-exact re-run is cheap enough to just check.
#
# The printed FLOW_NORM_SCALE goes into make_flowbmse_bundle_lp.py --flow-norm-scale. Do NOT
# take it from stage 1's 22-episode sample (2.196179): the MimicGen build measured a 7.5% error
# from a spot check that size (1.777 sampled vs 1.650974 true).
#
# Usage:  sbatch 02_verify_shards.sh

set -euo pipefail

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
SCRIPT_DIR=$WD/sbatch/$RUN_SET
LEROBOT_CODE_DIR=$WD/code/lerobot_fork_6ca5209c_20260626

POOL=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1
export SHARDS=$SCRATCH/datasets/flow_raft/libero_plus_xemb_v1_frontview_dt5_32
VERIFIER=$SCRIPT_DIR/artifact/verify_flow_artifact_lp.py
N_REDO=${N_REDO:-20}
N_DECODE_EPS=${N_DECODE_EPS:-5}

export EXPECT_EPISODES=48103
export EXPECT_FRAMES=7470370
export EXPECT_PAIRS=7229855

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/${SLURM_JOB_ID:-verify}"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
# The pinned fork, so --decode-check compares against the SAME dataloader the teacher will use.
# A different lerobot could decode differently and make an aligned artifact look misaligned (or
# the reverse), which is the one thing this check must not be ambiguous about.
export PYTHONPATH="$LEROBOT_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

mkdir -p "$HF_DATASETS_CACHE" "$TMPDIR"
test -f "$VERIFIER"
test -d "$SHARDS"

echo "=== STAGE 2 verify  job=${SLURM_JOB_ID:-none} ==="
python -c "import lerobot, sys; print('lerobot', lerobot.__version__, '->', lerobot.__file__)"

# --- PRECONDITION: stage 1 finished. A partial shard set would still pass some checks. -------
N=$(ls "$SHARDS" | grep -c '^ep_[0-9]\{6\}\.npy$' || true)
if [ "$N" != "$EXPECT_EPISODES" ]; then
  echo "PRECONDITION_FAIL $N shards, expected $EXPECT_EPISODES -- stage 1 is not complete"
  exit 1
fi
if ls "$SHARDS"/*.tmp.npy >/dev/null 2>&1; then
  echo "PRECONDITION_FAIL stray .tmp.npy -- a stage-1 shard died mid-write"; exit 1
fi
echo "PRECONDITION_OK $N shards present, no partial writes"

# The per-shard stats stage 1 wrote are informational; the authoritative numbers come from the
# full pass below. Print them anyway so a per-shard anomaly is visible next to the aggregate.
python - <<'PY'
import glob, json, os
fs = sorted(glob.glob(os.environ["SHARDS"] + "/_stats_shard*.json"))
if not fs:
    print("SHARD_STATS none found (fine: they are informational)")
for f in fs:
    s = json.load(open(f))
    p = s["mag_percentiles_px"]
    print("  %s: eps=%d rms=%.6f p50=%.4f p99=%.4f max=%.1f %.0fs"
          % (os.path.basename(f), s["episodes_done"], s["flow_rms_all_components"],
             p["p50"], p["p99"], p["max_sampled"], s["elapsed_s"]))
PY

# --- decode alignment first: it is the cheapest and the most consequential -------------------
python "$VERIFIER" --pool-root "$POOL" --decode-check --n-decode-eps "$N_DECODE_EPS"

# --- shards + manifest ------------------------------------------------------------------------
python "$VERIFIER" \
  --pool-root "$POOL" --shards-dir "$SHARDS" --check-shards \
  --n-redo "$N_REDO" --manifest-out "$SHARDS/manifest.json"

python - <<'PY'
import hashlib, json, os
p = os.environ["SHARDS"] + "/manifest.json"
m = json.load(open(p))
assert m["offset"] == 5 and m["target_hw"] == [32, 32], m
assert m["camera_key"] == "observation.images.frontview_image", m["camera_key"]
assert m["total_rows"] == int(os.environ["EXPECT_FRAMES"]), m["total_rows"]
assert m["valid_rows"] == int(os.environ["EXPECT_PAIRS"]), m["valid_rows"]
assert len(m["per_shard_md5"]) == int(os.environ["EXPECT_EPISODES"]), len(m["per_shard_md5"])
md5 = hashlib.md5(open(p, "rb").read()).hexdigest()
print("MANIFEST_MD5 %s   <- pin this as EXPECT_MANIFEST_MD5 in stages 4 and 5" % md5)
print("FLOW_NORM_SCALE %.6f   <- pass to make_flowbmse_bundle_lp.py --flow-norm-scale"
      % m["flow_norm_scale"])
print("MAG_PERCENTILES p50=%.4f p99=%.4f px  (clip 3.62 px is %s)"
      % (m["mag_p50_px"], m["mag_p99_px"],
         "load-bearing" if m["mag_p99_px"] >= 3.62 else "A NO-OP -- STOP AND RECONSIDER"))
print("VERIFY_SHARDS_OK")
PY
echo "STAGE2_DONE_OK $(date -u +%FT%TZ)"
