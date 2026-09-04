#!/bin/bash
# === MimicGen flow baseline (run10-mg) — label graft ===
# Usage:  sbatch graft_2f_flow.sh
#
# Grafts the flow teacher's frontside latents onto the default pool = the policy's training input.
# MimicGen needs this stage and LIBERO-plus does not: the teacher labels the *frontside* pool
# (frontview/sideview), while the policy trains on the *default* pool (agentview/wrist).
# graft_labels.py copies the latent columns across row-for-row via native modify_features -- no
# video re-encode, no teacher in the loop.
#
# ### THIS SCRIPT `rm -rf`s ITS OUT_STEM. ### The `lamflow` marker is what keeps it away from the
# existing non-flow default pools -- among them mimicgen_allemb_default_lamsingle_2f_labeled (arm
# A 43630801's training input), _lamdino_ (run7-mg's), _lamclam_ (run6-mg's) and _lamvillax_
# (run8-mg's). Those are frozen inputs of PUBLISHED numbers; destroying one silently invalidates a
# table row that nothing would flag. The guard ENUMERATES the existing non-flow pools AT RUN TIME
# and refuses on a match, rather than trusting a hand-written list -- on the DINO arm the
# hand-written version was already stale the day it was written (it named four of six).
#
# COST: arm A's graft took 00:19:21. Pure data op, no model in the loop. -t 02:00:00 is ~6x.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH -J mgxemb_graft2fbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
VIEW=fbmse
GATE_MIN=${GATE_MIN:-0.30}

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
GRAFT_PY=$WD/sbatch/mimicgen_xemb_v1/graft_labels.py   # unchanged tool, reused from v1
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
LR=$SCRATCH/cache/huggingface/lerobot
LAB=$SCRATCH/runs_lerobot/latent_labels

LABELED_FS_STEM=mimicgen_allemb_frontside_lam${VIEW}_2f_labeled
OUT_STEM=mimicgen_allemb_default_lam${VIEW}_2f_labeled

test -f "$GRAFT_PY"
test -f "$LAB/$LABELED_FS_STEM/meta/info.json"

# --- DESTRUCTION GUARD: positively require the flow marker, and refuse outright on any stem that
# --- belongs to another arm. Two independent checks; the `rm -rf` below is irreversible.
case "$OUT_STEM" in
  *lamfbmse_2f_labeled) ;;
  *) echo "REFUSING: OUT_STEM '$OUT_STEM' lacks the lamflow marker"; exit 1 ;;
esac
protected_n=0
for existing in "$LAB"/mimicgen_allemb_default_*_labeled; do
  [ -e "$existing" ] || continue
  base=$(basename "$existing")
  case "$base" in *lamfbmse*) continue ;; esac
  protected_n=$((protected_n + 1))
  if [ "$OUT_STEM" = "$base" ]; then
    echo "REFUSING: OUT_STEM '$OUT_STEM' is an EXISTING non-flow arm's training input"; exit 1
  fi
done
echo "STEM_GUARD_OK out=$OUT_STEM ($protected_n existing non-flow pools untouched)"

# --- GATE: we train this teacher, so a low R2 is a training failure that must block the ~30
# --- GPU-h policy stage. Threshold 0.30 (the DINO-arm value), not villa-X's broken-export floor.
PROBE_CSV="$SCRATCH/runs_lerobot/probe_analysis/gate_2f_${VIEW}/action_probe_r2_summary.csv"
test -f "$PROBE_CSV" || {
  echo "GATE_FAIL no probe at $PROBE_CSV -- run probe_2f_flow.sh first." >&2; exit 1; }
GATE_R2=$("$ENV_DIR/bin/python" - "$PROBE_CSV" <<'PYEOF'
import csv, sys
with open(sys.argv[1]) as f:
    rows = list(csv.DictReader(f))
r = [x for x in rows if x["probe_model"] == "mlp" and x["target"] == "current_action"]
print(r[0]["mean_r2"] if r else "0.0")
PYEOF
)
echo "GATE mlp/current_action R2=$GATE_R2 (min $GATE_MIN; arm A reference 0.4999)"
awk -v r="$GATE_R2" -v m="$GATE_MIN" 'BEGIN{
  if (r+0 < m+0) { print "GATE_FAIL: teacher R2 below the collapse floor. Aborting graft+policy."; exit 1 }
  else { print "GATE_PASS (teacher not collapsed; the R2 LEVEL is a reported datapoint, never an SR forecast)" }
}'

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$LEROBOT_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_LEROBOT_HOME="$LR"
export TMPDIR="$SCRATCH/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$LAB"
rm -rf "$LAB/$OUT_STEM"

python "$GRAFT_PY" \
  --labeled_frontside_repo="oliver/$LABELED_FS_STEM" --labeled_frontside_root="$LAB/$LABELED_FS_STEM" \
  --default_repo="oliver/mimicgen_allemb_default" --default_root="$LR/mimicgen_allemb_default" \
  --out_repo="oliver/$OUT_STEM" --out_root="$LAB/$OUT_STEM"

"$ENV_DIR/bin/python" - "$LAB/$OUT_STEM" <<'PYEOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
info = json.loads((root / "meta" / "info.json").read_text())
stats = json.loads((root / "meta" / "stats.json").read_text())
key = "latent_labels.continuous_vector_latents"
shape = info["features"][key]["shape"]
assert list(shape) == [1, 8], f"GRAFT_CHECK_FAIL {key} shape {shape}, expected [1, 8]"
assert key in stats, (
    f"GRAFT_CHECK_FAIL no stats for {key}. The policy runs normalize_latent_targets=true and "
    "reads dataset_stats[latent_label_key]; without them it divides by eps.")
std = stats[key]["std"]
while isinstance(std, list) and std and isinstance(std[0], list):
    std = std[0]
assert len(std) == 8, f"GRAFT_CHECK_FAIL {key} std has {len(std)} dims != 8"
assert min(std) > 0.0, f"GRAFT_CHECK_FAIL a std entry is 0 -> divide-by-eps: {min(std)}"
# The grafted pool feeds the policy; flow columns have no business here (and the export should
# never have carried them). Assert their absence rather than assume it.
stray = [k for k in info["features"] if k.startswith("flow_labels.")]
assert not stray, f"GRAFT_CHECK_FAIL grafted pool carries flow columns {stray}"
print(f"GRAFT_CHECK_OK {key} shape [1, 8], 8-dim stats present, min std {min(std):.4f}, no flow columns")
PYEOF

echo "GRAFT_DONE_OK flow 2f $(date -u +%FT%TZ)"
