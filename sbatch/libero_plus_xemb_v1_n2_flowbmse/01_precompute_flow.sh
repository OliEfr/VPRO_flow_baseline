#!/bin/bash
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 06:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 80
#SBATCH --gres=gpu:4
#SBATCH -J lpn2_flow_precompute
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err
#
# === LIBERO-plus run13 (flow bounded-MSE) — STAGE 1: precompute RAFT optical flow ===
#
# Builds the per-episode fp16 flow shards for libero_plus_xemb_v1's frontview camera at the
# stride the LAM's IDM window already uses (t -> t+5). This is the ONLY genuinely new artifact
# the LIBERO-plus port of the flow arm needs; everything downstream is a re-parameterised clone
# of an arm that has already run.
#
# WHY THIS RUNS ON THE CLUSTER, unlike the MimicGen artifact which ran on st-07's 4090.
#   The MimicGen pool is local; libero_plus_xemb_v1 (88 GB, 87 GB of it video) lives only on MN5
#   scratch and st-07 has 96 GB free on a 95%-full disk. Shipping 23 GB of frontview video down
#   and 30 GB of shards back up is strictly worse than running RAFT next to the data. Verified
#   prerequisites on 2026-09-04 (login node alogin2):
#     torchvision 0.25.0+cu128 -> raft_large present;  torchcodec 0.10.0 decodes a real
#     libero_plus frontview mp4 (131 frames, 20 fps, 256x256 uint8) once ffmpeg/7.0.1-gcc is
#     module-loaded and $ENV_DIR/lib is on LD_LIBRARY_PATH. WITHOUT that module torchcodec dies
#     with "Could not load libtorchcodec_core4.so" -- that failure looks like a broken env, so
#     do not debug it as one.
#   RAFT weights are staged offline (compute nodes have no network): see WEIGHTS_CHECK.
#
# THE DRIVER IS A BYTE-IDENTICAL COPY of vpro_mimicgen_eval/conversion/precompute_raft_flow.py
#   (md5 ed0319db9f7ef19b57b47b22663803f3, asserted by PROVENANCE_CHECK). It is CLI-portable:
#   --pool-root / --out-dir / --camera-key are all a new dataset needs. Copying rather than
#   editing in place keeps the MimicGen artifact reproducible from an unmodified source, and the
#   md5 assert is what makes "copy" mean "same algorithm" rather than "probably the same".
#
# SAMPLE MODE (SAMPLE=1) runs 22 spread episodes on one GPU with --iters-compare and exits.
#   It exists to answer ONE design question before spending the full run: does this dataset's
#   flow-magnitude distribution justify flow_clip_px = 3.62 px? 3.62 is LAOF's PROCGEN
#   sigma=0.01 scaled by our 256-px diagonal, so it carries over on resolution grounds -- but if
#   this pool's p99 sits BELOW 3.62 then nothing clips and the arm silently degenerates into
#   plain unclipped MSE (the MimicGen bundle documents the mirror-image trap at sigma=0.05,
#   where 18.1 px clipped nothing). Read SAMPLE_MAGNITUDES before submitting the full run.
#
# MEASURED SAMPLE, job 45408363, 2026-09-04 (22 episodes spread across the pool):
#     p50 0.0371  p90 0.8290  p99 16.6548  max 31.42 px    sample flow RMS 2.196179
#     iters 12 vs 20: mean|delta| 0.0167 px, worst p99 0.3541 px  => 12 is 0.1% of the signal,
#       the same verdict the MimicGen build reached, re-derived on this pool rather than assumed.
#     CLIP_VERDICT_OK: p99 is 4.6x flow_clip_px, so the clip is load-bearing here.
#   LIBERO-plus's tail is HEAVIER than MimicGen's (p99 16.65 vs 11.73 px). LAOF's own LIBERO
#   sigma=0.05 (18.1 px) therefore sits just ABOVE this pool's p99 -- nearly the right scale,
#   but it would clip ~nothing and reproduce the unclipped variant. 3.62 px is kept so run13 and
#   run10b share one objective and the cross-benchmark comparison moves one lever, not two.
#
# PARALLELISM: 8 processes over 4 GPUs (2 per GPU). The driver's decode is single-threaded
#   torchcodec and serial with its own RAFT forward, so one process per GPU leaves the GPU idle
#   during decode; pairing them interleaves. The sample implies ~170-200 pairs/s per process
#   (slower per-core than st-07's 322 pairs/s on a 4090 -- this stage is decode-bound, not
#   GPU-bound), so 8 processes put the full 7.23 M pairs at ~1.4 h. -t is 6 h: 4x headroom,
#   because a TIMEOUT here is cheap (it resumes) but a re-queue is not.
#
# Usage:
#   SAMPLE=1 sbatch 01_precompute_flow.sh     # 22 episodes, ~2 min, prints percentiles
#   sbatch 01_precompute_flow.sh              # full pool, 8 procs over 4 GPUs
#   NPROC=4 sbatch 01_precompute_flow.sh      # one process per GPU
# Re-running is safe and resumes: shards are written tmp-then-rename and existing ones skipped,
# so a TIMEOUT costs only the episodes in flight.

set -euo pipefail

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
SCRIPT_DIR=$WD/sbatch/$RUN_SET

export POOL=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1
export OUT=$SCRATCH/datasets/flow_raft/libero_plus_xemb_v1_frontview_dt5_32
export CAM=observation.images.frontview_image
export DRIVER=$SCRIPT_DIR/artifact/precompute_raft_flow.py
# The deployed bounded-MSE model snapshot. Pinned here only to assert the flow grid this
# artifact is built for matches the grid the model compiles in; nothing is trained in this stage.
export SNAPSHOT=$WD/code/lerobot_policy_lam_plain_flow_3da8dc0_20260902

# --- constants, all re-derived for THIS pool (never inherited from MimicGen) -----------------
EXPECT_DRIVER_MD5=ed0319db9f7ef19b57b47b22663803f3
export EXPECT_RAFT_MD5=bc70622e4fb0fd2ccd1e23163318902f
export EXPECT_RAFT_PARAMS=5257536
export EXPECT_EPISODES=48103          # libero_plus_xemb_v1 meta/info.json, read 2026-09-04
export EXPECT_FRAMES=7470370          # same
export EXPECT_PAIRS=7229855           # frames - 5*episodes; the artifact's valid-row identity
export EXPECT_FPS=20
export EXPECT_HW=256

SAMPLE=${SAMPLE:-0}
export NPROC=${NPROC:-8}       # shard processes; NPROC/NGPU of them share each GPU
NGPU=${NGPU:-4}
ITERS=${ITERS:-12}
BATCH=${BATCH:-32}

# --- env ------------------------------------------------------------------------------------
module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1

test -f "$DRIVER"
mkdir -p "$OUT" "$TMPDIR"

echo "=== STAGE 1 precompute  job=${SLURM_JOB_ID:-none}  SAMPLE=$SAMPLE  NPROC=$NPROC ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

# --- PROVENANCE_CHECK -----------------------------------------------------------------------
GOT_MD5=$(md5sum "$DRIVER" | awk '{print $1}')
if [ "$GOT_MD5" != "$EXPECT_DRIVER_MD5" ]; then
  echo "PROVENANCE_FAIL driver md5 $GOT_MD5 != $EXPECT_DRIVER_MD5 (expected a byte-identical"
  echo "  copy of vpro_mimicgen_eval/conversion/precompute_raft_flow.py). If the algorithm was"
  echo "  deliberately changed, this arm is no longer comparable to run10b -- update the constant"
  echo "  AND say so in runs.md."
  exit 1
fi
echo "PROVENANCE_CHECK_OK driver md5 $GOT_MD5"

# --- WEIGHTS_CHECK + POOL_CHECK + CONST_CHECK ------------------------------------------------
python - <<'PY'
import hashlib, importlib.util, json, os, sys
from pathlib import Path

pool = Path(os.environ["POOL"]); cam = os.environ["CAM"]
exp = {k: int(os.environ["EXPECT_" + k]) for k in
       ("RAFT_PARAMS", "EPISODES", "FRAMES", "PAIRS", "FPS", "HW")}

# WEIGHTS_CHECK -- the compute nodes are offline, so a missing or partial .pth must fail HERE,
# not 90 minutes into the run.
w = Path(os.environ["TORCH_HOME"]) / "hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
assert w.exists(), f"WEIGHTS_FAIL {w} absent -- stage it (rsync from st-07 via transfer1.bsc.es)"
got = hashlib.md5(w.read_bytes()).hexdigest()
assert got == os.environ["EXPECT_RAFT_MD5"], f"WEIGHTS_FAIL md5 {got}"
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large
m = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2)
n = sum(p.numel() for p in m.parameters())
assert n == exp["RAFT_PARAMS"], f"WEIGHTS_FAIL params {n} != {exp['RAFT_PARAMS']}"
print(f"WEIGHTS_CHECK_OK raft_large C_T_SKHT_V2 params={n} offline md5={got}")

# POOL_CHECK
info = json.loads((pool / "meta/info.json").read_text())
assert info["codebase_version"] == "v3.0", f"POOL_FAIL codebase {info['codebase_version']}"
assert info["total_episodes"] == exp["EPISODES"], f"POOL_FAIL episodes {info['total_episodes']}"
assert info["total_frames"] == exp["FRAMES"], f"POOL_FAIL frames {info['total_frames']}"
assert int(info["fps"]) == exp["FPS"], f"POOL_FAIL fps {info['fps']}"
assert cam in info["features"], f"POOL_FAIL camera {cam} absent; have " + \
    str([k for k in info["features"] if k.startswith("observation.images")])
vi = info["features"][cam]["info"]
# The clip constant is tied to the frame diagonal, so the resolution it assumes is asserted.
assert vi["video.height"] == exp["HW"] and vi["video.width"] == exp["HW"], f"POOL_FAIL hw {vi}"
assert info["total_frames"] - 5 * info["total_episodes"] == exp["PAIRS"], "POOL_FAIL pair identity"
print(f"POOL_CHECK_OK v3.0 {info['total_episodes']} eps / {info['total_frames']} fr, "
      f"{cam} {exp['HW']}x{exp['HW']} {vi['video.codec']} @{exp['FPS']}fps, "
      f"valid pairs {exp['PAIRS']}")

# CONST_CHECK -- the driver's stride/grid are module constants, NOT CLI flags, and they must
# match (a) the LAM's IDM window and (b) the model package's compiled-in flow grid. A mismatch
# here yields a plausible artifact that trains the head against the wrong quantity.
spec = importlib.util.spec_from_file_location("pre", os.environ["DRIVER"])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
assert mod.OFFSET == 5, f"CONST_FAIL driver OFFSET={mod.OFFSET}, LAM window is [0, 5]"
assert tuple(mod.TARGET_HW) == (32, 32), f"CONST_FAIL driver TARGET_HW={mod.TARGET_HW}"
snap = os.environ["SNAPSHOT"]
sys.path.insert(0, snap + "/src")
import lerobot_policy_lam_plain.core_model as cm
assert str(Path(cm.__file__).resolve()).startswith(str(Path(snap).resolve())), \
    f"CONST_FAIL core_model resolved to {cm.__file__}, not the pinned snapshot {snap}"
assert tuple(cm.FLOW_TARGET_HW) == (32, 32), f"CONST_FAIL model FLOW_TARGET_HW={cm.FLOW_TARGET_HW}"
assert cm.FLOW_CHANNELS == 2, f"CONST_FAIL model FLOW_CHANNELS={cm.FLOW_CHANNELS}"
from lerobot_policy_lam_plain.configuration_lam import LAMConfig
assert "flow_loss_shape" in LAMConfig.__dataclass_fields__, \
    "CONST_FAIL the pinned snapshot has no flow_loss_shape -- it predates bounded_mse and would " \
    "silently run smooth_l1 while every log said otherwise"
print(f"CONST_CHECK_OK offset=5 grid=(32, 32) channels=2, snapshot {snap}")
PY

# --- the run ---------------------------------------------------------------------------------
if [ "$SAMPLE" = "1" ]; then
  # 22 episodes spread evenly across the index range -- the same sample size the MimicGen build
  # used for its iters=12-vs-20 decision, so the two numbers are directly comparable.
  EPS=$(python -c "n = $EXPECT_EPISODES
print(','.join(str(i * (n // 22)) for i in range(22)))")
  echo "SAMPLE episodes: $EPS"
  mkdir -p "$OUT/_sample"
  CUDA_VISIBLE_DEVICES=0 python "$DRIVER" \
    --pool-root "$POOL" --out-dir "$OUT/_sample" --camera-key "$CAM" \
    --device cuda --iters "$ITERS" --batch "$BATCH" --episodes "$EPS" \
    --iters-compare --stats-out "$OUT/_sample/stats_sample.json"
  python - <<'PY'
import json, os
s = json.load(open(os.environ["OUT"] + "/_sample/stats_sample.json"))
p = s["mag_percentiles_px"]
clip = 3.62
print("SAMPLE_MAGNITUDES p50=%.4f p90=%.4f p99=%.4f max=%.2f px  (flow_norm_scale sample %.6f)"
      % (p["p50"], p["p90"], p["p99"], p["max_sampled"], s["flow_rms_all_components"]))
ic = s.get("iters_compare", [])
if ic:
    md = sum(d["mean_abs_delta_px"] for d in ic) / len(ic)
    p99 = max(d["p99_abs_delta_px"] for d in ic)
    print("SAMPLE_ITERS_12_VS_20 mean|delta|=%.4f px  worst p99=%.4f px  (signal p99=%.2f px)"
          % (md, p99, p["p99"]))
print("SAMPLE_COST %d episodes in %.0f s (this includes the --iters-compare second pass, so it "
      "OVERSTATES the full run's per-episode cost by roughly 2x)"
      % (s["episodes_done"], s["elapsed_s"]))
# The clip verdict. Deliberately NOT an assert: 22 episodes is a spot check, and the MimicGen
# build recorded a 7.5% error on flow_norm_scale from a sample this size. It prints a verdict a
# human reads before stage 5 commits the constant.
if p["p99"] < clip:
    print("CLIP_VERDICT_CONCERN p99 %.2f px < flow_clip_px %.2f px -- at this clip almost NOTHING "
          "clips, so bounded_mse would collapse into plain unclipped MSE. Decide before stage 5."
          % (p["p99"], clip))
else:
    print("CLIP_VERDICT_OK p99 %.2f px >= flow_clip_px %.2f px -- the clip is load-bearing."
          % (p["p99"], clip))
print("SAMPLE_OK")
PY
  echo "PRECOMPUTE_SAMPLE_DONE"
  exit 0
fi

# Full run: NPROC contiguous, frame-balanced episode ranges, one per GPU. Contiguous (not
# strided) because the driver caches one VideoDecoder at a time and clears it on every new file
# -- an interleaved split would thrash the decoder on every episode.
mapfile -t RANGES < <(python - <<'PY'
import os
from pathlib import Path
import pyarrow.parquet as pq

pool = Path(os.environ["POOL"]); nproc = int(os.environ["NPROC"])
rows = []
for f in sorted((pool / "meta/episodes").rglob("*.parquet")):
    t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
    rows += list(zip(t["episode_index"], t["length"]))
rows.sort()
total = sum(l for _, l in rows)
target = total / nproc
out, acc, start = [], 0, rows[0][0]
for i, (ep, l) in enumerate(rows):
    acc += l
    last = i == len(rows) - 1
    if (acc >= target and len(out) < nproc - 1) or last:
        out.append((start, ep, acc))
        if not last:
            start, acc = rows[i + 1][0], 0
for a, b, n in out:
    print(f"{a}-{b} {n}")
PY
)
echo "FRAME_BALANCED_SPLIT (${#RANGES[@]} shards, 'first-last frames'):"
printf '  %s\n' "${RANGES[@]}"
if [ "${#RANGES[@]}" -ne "$NPROC" ]; then echo "SPLIT_FAIL got ${#RANGES[@]} ranges"; exit 1; fi

PIDS=()
i=0
for R in "${RANGES[@]}"; do
  RANGE=${R%% *}
  G=$((i % NGPU))
  echo "launch shard $i episodes $RANGE on GPU $G"
  CUDA_VISIBLE_DEVICES=$G python "$DRIVER" \
    --pool-root "$POOL" --out-dir "$OUT" --camera-key "$CAM" \
    --device cuda --iters "$ITERS" --batch "$BATCH" --episodes "$RANGE" \
    --stats-out "$OUT/_stats_shard$i.json" > "$OUT/_log_shard$i.txt" 2>&1 &
  PIDS+=($!)
  i=$((i + 1))
done

RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
for f in "$OUT"/_log_shard*.txt; do echo "--- tail $f ---"; tail -3 "$f"; done
if [ "$RC" != "0" ]; then echo "PRECOMPUTE_FAIL a shard exited non-zero (logs above)"; exit 1; fi

N=$(ls "$OUT" | grep -c '^ep_[0-9]\{6\}\.npy$' || true)
echo "shards written: $N (expect $EXPECT_EPISODES)"
if [ "$N" != "$EXPECT_EPISODES" ]; then
  echo "PRECOMPUTE_FAIL shard count $N != $EXPECT_EPISODES -- re-running resumes (existing shards"
  echo "  are skipped); a persistent shortfall means the split missed an episode range."
  exit 1
fi
if ls "$OUT"/*.tmp.npy >/dev/null 2>&1; then
  echo "PRECOMPUTE_FAIL stray .tmp.npy files -- a shard died mid-write"; exit 1
fi
echo "PRECOMPUTE_ALL_OK $N shards in $OUT"
