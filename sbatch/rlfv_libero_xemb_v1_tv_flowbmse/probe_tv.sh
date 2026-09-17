#!/bin/bash
# === TEACHER-VARIANT COPY 2026-09-04 (rlfv_libero_xemb_v1_tv) — derived from the SV chain script of the same
# name by derive_tv_scripts.py, then cloned verbatim into rlfv_libero_xemb_v1_tv_flowbmse by
# derive_tv_downstream.py (run14-lib). TEACHER = lam1o5_flowbmse. Recipe unchanged. ===
# === OLIVER COPY 2026-09-02 (rlfv_libero_xemb_v1_sv) — derived from Felix's probe_libero_rlfv2_20260824.sh by
# derive_sv_scripts.py. READ side = Felix's tree (envs/code/dataset/images, read-only);
# WRITE side = Oliver's project/scratch. Recipe unchanged. ===
# === rlfv_libero_xemb_v1 — LATENT PROBE on a LIBERO label export (2026-08-24) ===
# Protocol-identical port of oliver_hausdoerfer/sbatch/libero_plus_xemb_v1_n2/probe_{single,multi}.sh
# (the chain behind the paper's Fig. 6 LIBERO-PLUS + MimicGen bands) to Felix's LIBERO
# exports: same analyze_latent_feature_distribution.py (md5 8c97d328... identical in both
# code copies), same flags, same env. Fills the LIBERO band of probing_<suite>.csv.
#
# Usage: sbatch --export=ALL,STEM=<latent_labels dir name>,OUTNAME=<probe_analysis dir name> probe_libero_rlfv2_20260824.sh
#
# PASS CRITERIA (Oli's gate, all three mandatory — missing keys FAIL, never skip):
#     valid rows        >= 200,000        summary.json -> valid_frames
#     continuous std    >= 0.2            summary.json -> features.continuous.std
#     best MLP R2       >= 0.30           action_probe_r2_summary.csv
# Healthy references: LIBERO lam1 (June local probes) pooled 70k MLP current 0.724;
# LP n2 single 44001862 R2 0.594. Probe noise floor ~+/-0.011.
#
# NB envs/rlfv, NOT rlfv2: the probe needs scipy+sklearn and rlfv2 has neither.
# No LEROBOT_VIDEO_DECODER_CACHE_SIZE: the probe reads exported parquet columns, never video.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J rlfvxemb_probe
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
: "${STEM:?Set STEM to the latent_labels directory name to probe}"
: "${OUTNAME:?Set OUTNAME to the probe_analysis output directory name}"

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2   # READ-ONLY
SCRATCH_ROOT=/gpfs/scratch/ehpc637/oliver_hausdorfer
ENV_DIR=$FELIX_ROOT/envs/rlfv      # NB rlfv, not rlfv2 (probe deps: scipy+sklearn)
ANALYZE=$FELIX_ROOT/code/lerobot_latent_actions/scripts/latent_analysis/analyze_latent_feature_distribution.py   # readable (md5 8c97d328… identical to Oliver's LP copy)
DATASET_ROOT="$SCRATCH_ROOT/runs_lerobot/latent_labels/$STEM"
OUTPUT_DIR="$SCRATCH_ROOT/runs_lerobot/probe_analysis/$OUTNAME"

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export TMPDIR="$SCRATCH_ROOT/tmp"
mkdir -p "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
test -f "$DATASET_ROOT/meta/info.json"; test -f "$ANALYZE"
rm -rf "$OUTPUT_DIR"
scontrol update JobId="$SLURM_JOB_ID" JobName="probe_${STEM:0:60}" >/dev/null 2>&1 || true

echo "PROBE $STEM -> $OUTPUT_DIR"
python "$ANALYZE" --dataset-root="$DATASET_ROOT" --feature-prefix=latent_labels \
  --output-dir="$OUTPUT_DIR" --future-frames=5 --probe-max-samples=0 \
  --probe-model=both --probe-feature-sets=continuous --probe-split=episode \
  --ridge-alpha=1.0 --seed=42 --device=cuda

python - "$OUTPUT_DIR" "$STEM" <<'PYEOF'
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
# skipped check (schema-mismatch lesson from the LP chain, fixed 2026-08-01).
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
if fail:
    raise SystemExit("GATE_FAIL: " + "; ".join(fail) +
                     " -- LATENT COLLAPSE. Do not train a policy on this teacher; "
                     "retrain the LAM with SEED=1003 and record the seed confound.")
print("GATE_OK teacher is healthy")
PYEOF

echo "PROBE_DONE_OK $STEM $(date -u +%FT%TZ)"
