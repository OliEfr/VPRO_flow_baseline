#!/bin/bash
# === LIBERO-plus run13 — STAGE 7: LATENT PROBE GATE, bounded-MSE flow teacher ===
#
# Derived from the run7 (DINO) probe by derive_downstream_stages.py.
#
# ⚠ THIS IS A COLLAPSE DETECTOR, NOT A QUALITY GATE, and run13 is the arm that proves why.
# On MimicGen, run10b's ridge probe came in BELOW its comparator (0.2924 vs 0.3842) and its
# SR came in ABOVE it (+0.014/+0.020); run10-mg probed the HIGHEST MLP R2 of any arm and
# scored below the no-flow baseline. Probe R2 has now misranked working teachers on this
# benchmark four times (dual-view, CLAM, DINO, and both flow arms). So: R2 >= 0.30 and
# std >= 0.2 mean 'the latent did not collapse' and nothing more. Do NOT cancel the policy
# because this number is lower than run3's 0.5941 -- that comparator is printed below for
# the record, not as a threshold.
# Usage:  sbatch --export=ALL,LAM_JOB=<jobid>[,CKPT=030000][,GATE=1] probe_single.sh
#
# THIS IS THE GATE. Run it on ckpt030000 (GATE=1 export) BEFORE spending export or policy
# compute on a teacher. Latent collapse has hit this project three times (LIBERO lam5
# 42532998: std 0.081 / MLP R2 0.040; LIBERO allemb 42131938; MimicGen multi-view: 7
# unique 8-D vectors across 3.17M rows, R2 0.028 vs 0.504) and the TRAIN LOSS LOOKS
# NORMAL every time (~0.006 collapsed vs ~0.004 healthy). Only these numbers detect it.
#
# PASS CRITERIA (all three, from the established gate):
#     valid rows        >= 200,000        summary.json -> valid_frames
#     continuous std    >= 0.2            summary.json -> features.continuous.std
#     best MLP R2       >= 0.30           action_probe_r2_summary.csv
# Healthy references: LIBERO lam1 0.676, seed1003 rescue 0.746; MimicGen single 0.504;
# LP n2 single-view teacher 44001862 R2 0.594, std 1.837, valid 7,228,830.
# Probe noise floor is +/-0.011 — deltas under ~0.02 are noise.
#
# THE KEY PATHS ABOVE ARE LOAD-BEARING AND WERE WRONG UNTIL 2026-08-01. The script looked
# up summary["continuous"]["std"] and summary["valid_rows"]; neither key exists, both
# resolved to None, and both checks were then skipped by an `is not None` guard — so the
# gate silently tested R2 alone when it passed 44001862. The verdict there still stands
# (the real values, read back afterwards, clear both thresholds by orders of magnitude),
# but a missing key now FAILS the gate instead of disabling it.
#
# NB envs/rlfv, NOT rlfv2: the probe needs scipy+sklearn and rlfv2 has neither.
#
# NO LEROBOT_VIDEO_DECODER_CACHE_SIZE HERE, DELIBERATELY. Every other script in this
#   pipeline sets it, but analyze_latent_feature_distribution.py reads the exported
#   latent-label columns out of parquet and never opens a video (verified: zero
#   references to video/decode in that file). Adding the var would be dead config.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 01:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J lpn2_probe_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
VIEW=flowbmse
: "${LAM_JOB:?Set LAM_JOB to the train_lam_${VIEW}.sh job id}"
CKPT=${CKPT:-030000}
GATE=${GATE:-1}

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv      # NB rlfv, not rlfv2 (probe deps)
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
ANALYZE=$WD/code/lerobot_latent_actions/scripts/latent_analysis/analyze_latent_feature_distribution.py

if [ "$GATE" = "1" ]; then
  STEM=GATE_${RUN_SET}_${LAM_JOB}_ckpt${CKPT}_labeled
else
  STEM=${RUN_SET}_labeled
fi
DATASET_ROOT="$SCRATCH/runs_lerobot/latent_labels/$STEM"
OUTPUT_DIR="$SCRATCH/runs_lerobot/probe_analysis/${RUN_SET}_${VIEW}_${LAM_JOB}_ckpt${CKPT}"

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
test -f "$DATASET_ROOT/meta/info.json"; test -f "$ANALYZE"
rm -rf "$OUTPUT_DIR"

echo "PROBE $VIEW ckpt$CKPT <- $DATASET_ROOT"
python "$ANALYZE" --dataset-root="$DATASET_ROOT" --feature-prefix=latent_labels \
  --output-dir="$OUTPUT_DIR" --future-frames=5 --probe-max-samples=0 \
  --probe-model=both --probe-feature-sets=continuous --probe-split=episode \
  --ridge-alpha=1.0 --seed=42 --device=cuda

python - "$OUTPUT_DIR" "$VIEW" <<'PYEOF'
import csv, json, pathlib, sys
out = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader((out / "action_probe_r2_summary.csv").open()))
best = max(float(r["mean_r2"]) for r in rows if r["probe_model"] == "mlp")
for r in rows:
    if r["probe_model"] == "mlp":
        print(f"  mlp/{r['target']:20s} mean_r2={r['mean_r2']}")

summary = json.loads((out / "summary.json").read_text())
def dig(obj, *keys):
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
        else:
            return None
    return obj
std = dig(summary, "features", "continuous", "std")
valid = dig(summary, "valid_frames")
print(f"GATE {sys.argv[2]}: best_mlp_r2={best} std={std} valid_rows={valid}")

# All three criteria are MANDATORY. A key that cannot be found is a GATE FAILURE, not a
# skipped check -- see the header: the previous `is not None` guards turned a schema
# mismatch into a silent pass and left R2 as the only live criterion.
fail = []
if best < 0.30:
    fail.append(f"best MLP R2 {best:.4f} < 0.30")
if std is None:
    fail.append("summary.json has no features.continuous.std -- cannot verify latent std")
elif float(std) < 0.2:
    fail.append(f"latent std {float(std):.4f} < 0.2")
if valid is None:
    fail.append("summary.json has no valid_frames -- cannot verify row coverage")
elif int(valid) < 200_000:
    fail.append(f"valid rows {int(valid):,} < 200,000")
# --- VALID_ROW_CHECK: the arms must be scoring the SAME frames, or the comparison is void ---
# 7,469,325 rows exported (48,099 episodes; the pool's 7,470,370 minus the 1,045 frames of the 4
# corrupt kinova3 episodes) minus 5 per episode with no t+5 target = 7,228,830. Every arm on this
# dataset with future_frame_offsets [5] must land on exactly this number; run3 and run7 both did.
# run7's README calls the count mandatory but no run7 script asserts it -- a documented invariant
# that nothing enforces is a comment, so run13 enforces it.
EXPECT_VALID_ROWS = 7_228_830
if valid is not None and int(valid) != EXPECT_VALID_ROWS:
    fail.append(f"valid rows {int(valid):,} != {EXPECT_VALID_ROWS:,} exactly -- these are not the "
                f"same frames run3/run7 were scored on, so the probe comparison is void "
                f"(expected 7,469,325 exported rows - 5 x 48,099 episodes)")
if fail:
    raise SystemExit("GATE_FAIL: " + "; ".join(fail) +
                     " -- LATENT COLLAPSE. Do not export or train a policy on this "
                     "teacher; retrain the LAM with SEED=1003 and record the seed "
                     "confound in runs.md.")
print(f"GATE_OK teacher is healthy (run3 single-view teacher probed 0.5941 MLP for\n  reference; this is a comparator, NOT a threshold -- see the header)")
PYEOF

echo "PROBE_DONE_OK $VIEW ckpt$CKPT $(date -u +%FT%TZ)"
