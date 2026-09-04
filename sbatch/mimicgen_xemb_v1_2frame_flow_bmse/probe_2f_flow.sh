#!/bin/bash
# === MimicGen flow baseline (run10-mg) — latent->action probe ===
# Usage:  sbatch probe_2f_flow.sh
#
# Same probe settings as every previous one on this benchmark (ridge a=1 + MLP[512,256], episode
# split, continuous, future-frames 5, full data, seed 42) so the R2 is directly comparable.
#
# ### THIS IS A COLLAPSE GATE AND A DATAPOINT, NOT A TEACHER-SELECTION CRITERION. ###
# Unlike villa-X's frozen checkpoint, WE train this teacher, so a near-zero R2 means a training
# failure that must block ~30 GPU-h of policy — hence the real 0.30 gate. But probe R2 has now
# MISRANKED SR four times on this project (DINO probed +0.0172 here and scored -3.20 pp; +0.027
# on LIBERO-plus for -1.23 pp; our own dual-view teacher probed +0.047 above single-view and
# scored 1.98 BELOW). A higher R2 here is NOT a licence to predict a higher SR.
#
# NOT CIRCULAR, unlike the CLAM arms. No action ever touches this teacher — the flow target is
# derived from pixels alone. Optical flow does correlate with action, so this arm may well move
# the probe; that is an interesting reading, not a rigged one. SR remains the comparator.
#
# References, same pool and same probe settings (within-benchmark only; R2 is NOT comparable
# across benchmarks):
#   arm A, 2-frame single-view 43611696 @070000    mlp/current_action 0.4999   <-- THE reference
#   DINO run7-mg 44595591                          0.5171  (ridge went the other way, -0.0114,
#                                                   and SR followed the ridge: -3.20 pp)
#   CLAM run6-mg 44712992                          0.5514  (circular for that arm)
#   4-frame multi  42742099 @070000                0.561
#   collapsed (seed1000 multi)                     0.028
#
# NB envs/rlfv, NOT rlfv2: the probe needs scipy+sklearn. It never loads the LAM — it reads
#   exported latent columns out of parquet.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 01:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J mgxemb_probe2fbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
VIEW=fbmse
ARM_A_R2=0.4999
EXPECT_ROWS=3119561      # 3,173,061 frames - 5 x 10,700 episodes; deterministic, not folklore
GATE_MIN=${GATE_MIN:-0.30}

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv      # NB rlfv, not rlfv2 (probe deps)
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
ANALYZE=$WD/code/lerobot_latent_actions/scripts/latent_analysis/analyze_latent_feature_distribution.py
DATASET_ROOT="$SCRATCH/runs_lerobot/latent_labels/mimicgen_allemb_frontside_lam${VIEW}_2f_labeled"
OUT="$SCRATCH/runs_lerobot/probe_analysis/gate_2f_${VIEW}"

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$TMPDIR" "$SCRATCH/runs_lerobot/probe_analysis"
test -f "$DATASET_ROOT/meta/info.json"; test -f "$ANALYZE"

rm -rf "$OUT"
echo "PROBE(2f flow) -> $OUT  <- $DATASET_ROOT"
python "$ANALYZE" --dataset-root="$DATASET_ROOT" --feature-prefix=latent_labels \
  --output-dir="$OUT" --future-frames=5 --probe-max-samples=0 \
  --probe-model=both --probe-feature-sets=continuous --probe-split=episode \
  --ridge-alpha=1.0 --seed=42 --device=cuda

python - "$OUT" "$ARM_A_R2" "$EXPECT_ROWS" "$GATE_MIN" <<'PYEOF'
import csv, json, pathlib, sys

out = pathlib.Path(sys.argv[1])
arm_a, expect_rows, gate_min = float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])

rows = list(csv.DictReader((out / "action_probe_r2_summary.csv").open()))
summary = json.loads((out / "summary.json").read_text())

def dig(obj, *keys):
    for k in keys:
        if isinstance(obj, dict) and k in obj:
            obj = obj[k]
        else:
            return None
    return obj

# ### A KEY THAT CANNOT BE FOUND IS A GATE FAILURE, NOT A SKIPPED CHECK. ###
# These exact paths silently resolved to None until 2026-08-02 and disabled two of three checks.
std = dig(summary, "features", "continuous", "std")
valid = dig(summary, "valid_frames")
fail = []
if std is None:
    fail.append("summary.json has no features.continuous.std -- cannot verify latent spread")
if valid is None:
    fail.append("summary.json has no valid_frames -- cannot verify row coverage")

for r in rows:
    print(f"  {r['probe_model']}/{r['target']:20s} mean_r2={r['mean_r2']}")
best_mlp = max(float(r["mean_r2"]) for r in rows if r["probe_model"] == "mlp")
cur = next((x for x in rows if x["probe_model"] == "mlp" and x["target"] == "current_action"), None)
ridge = next((x for x in rows if x["probe_model"] == "ridge" and x["target"] == "current_action"), None)
mlp_cur = float(cur["mean_r2"]) if cur else None
ridge_cur = float(ridge["mean_r2"]) if ridge else None
print(f"RESULT best_mlp_r2={best_mlp:.4f} mlp/current_action={mlp_cur:.4f} "
      f"ridge/current_action={ridge_cur if ridge_cur is None else round(ridge_cur, 4)} "
      f"std={std} valid_rows={valid}")

n = int(rows[0]["n_train"]) + int(rows[0]["n_test"]) + int(rows[0]["n_val"])
print(f"VALID_ROW_CHECK n_train+n_test+n_val = {n:,} (expected {expect_rows:,})")
if n != expect_rows:
    fail.append(f"{n:,} rows != {expect_rows:,} -- comparison against arm A is VOID")
if std is not None and float(std) < 0.2:
    fail.append(f"latent std {std} < 0.2 -- collapsed teacher")
if best_mlp < gate_min:
    fail.append(f"best MLP R2 {best_mlp:.4f} < {gate_min} -- WE train this teacher, so this is a "
                "training failure (collapse / broken export), and it must block the policy spend")

print(f"\nvs arm A {arm_a:.4f}:  mlp/current_action {mlp_cur - arm_a:+.4f}")
if ridge_cur is not None:
    print("NOTE if MLP and ridge disagree in DIRECTION, that is a signal about the representation, "
          "not noise to average away (the DINO arm's advance warning; SR followed the ridge).")
print("NOTE probe R2 has misranked SR four times on this project. Collapse gate + datapoint only.")

if fail:
    raise SystemExit("\nGATE_FAIL: " + "; ".join(fail))
print("\nGATE_PASS -- export sound, teacher not collapsed. A HUMAN READS THIS NUMBER BEFORE THE "
      "POLICY STAGE; do not chain graft/policy to this job with afterok.")
PYEOF

echo "PROBE_DONE_OK flow 2f $(date -u +%FT%TZ)"
