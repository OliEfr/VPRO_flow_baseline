#!/bin/bash
# Submit stages 5-8 as one afterok chain, once the artifact and lambda both exist.
#
# Stages 1-4 are NOT chained here, and that is deliberate: each of them produces a constant the
# next stage pins, so a human (or agent) reads the value and passes it forward. Specifically
#   stage 2 -> FLOW_NORM_SCALE, MANIFEST_MD5      (stages 4 and 5 pin both)
#   stage 4 -> CALIB_LAMBDA_COMMIT                (stage 5 pins it, within a 0.33x-3x band)
# Pinning rather than reading live is what detects a rebuilt artifact silently replacing a
# calibrated one, and the lambda band is what catches a slipped digit. Neither check survives
# being automated away, so the handoffs stay manual and only the long tail is chained.
#
# From here on nothing new is derived, so 5->6->7->8 chains cleanly and unattended:
#   5 teacher (~7 h, 4 GPU) -> 6 export (~5.5 h, 1 GPU) -> 7 probe (~5 min) -> 8 policy (~21 h, 2 GPU)
#
# ⚠ Stage 7 is a COLLAPSE detector, not a quality gate, so stage 8 is chained behind it on
# afterok rather than held for a human verdict. Probe R2 has misranked working teachers on this
# benchmark four times; on MimicGen run10b's ridge probe came in BELOW its comparator while its
# SR came in ABOVE. If stage 7 genuinely fails (std < 0.2, R2 < 0.30, or the row count is not
# exactly 7,228,830) it exits non-zero and afterok cancels stage 8 on its own.
#
# Usage:
#   FLOW_NORM_SCALE=<stage 2> MANIFEST_MD5=<stage 2> LAMBDA=<stage 4> bash submit_rest.sh
#   DRY=1 ... bash submit_rest.sh        # print the sbatch lines and exit

set -euo pipefail
: "${FLOW_NORM_SCALE:?set FLOW_NORM_SCALE from 02_verify_shards.sh}"
: "${MANIFEST_MD5:?set MANIFEST_MD5 from 02_verify_shards.sh}"
: "${LAMBDA:?set LAMBDA from 04_calibrate_lambda.sh (CALIB_LAMBDA_COMMIT)}"
CKPT=${CKPT:-100000}
DRY=${DRY:-0}

WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
B=$WD/sbatch/libero_plus_xemb_v1_n2_flowbmse
cd "$B"

# Fail before submitting rather than inside the first job.
for f in 05_train_lam_flowbmse.sh 06_label_export_flowbmse.sh 07_probe_flowbmse.sh \
         08_train_policy_run13.sh libero_plus_lam_flowbmse_train_config.json \
         mix_run13_flowbmse.yaml CALIB_LAMBDA_COMMIT.txt; do
  test -f "$B/$f" || { echo "PRECHECK_FAIL missing $f"; exit 1; }
done
CAL=$(tr -d '[:space:]' < "$B/CALIB_LAMBDA_COMMIT.txt")
python3 - "$LAMBDA" "$CAL" <<'PY'
import sys
lam, cal = float(sys.argv[1]), float(sys.argv[2])
r = lam / cal
assert 1 / 3 <= r <= 3, (
    f"PRECHECK_FAIL LAMBDA={lam:.6e} is {r:.2f}x the committed calibration {cal:.6e}; stage 5 "
    f"would reject it. Re-read stage 4's CALIB_LAMBDA_COMMIT line.")
print(f"PRECHECK_OK lambda {lam:.6e} = {r:.2f}x the committed {cal:.6e}")
PY
python3 - "$B/libero_plus_lam_flowbmse_train_config.json" "$FLOW_NORM_SCALE" <<'PY'
import json, sys
got = json.load(open(sys.argv[1]))["policy"]["flow_norm_scale"]
assert f"{float(got):.6f}" == f"{float(sys.argv[2]):.6f}", (
    f"PRECHECK_FAIL the config carries flow_norm_scale={got} but FLOW_NORM_SCALE={sys.argv[2]}. "
    f"Re-run make_flowbmse_bundle_lp.py --flow-norm-scale {sys.argv[2]} -- the config was almost "
    f"certainly generated from the 22-episode sample, not from stage 2's manifest.")
print(f"PRECHECK_OK config flow_norm_scale={got}")
PY

EXP="ALL,EXPECT_FLOW_NORM_SCALE=$FLOW_NORM_SCALE,EXPECT_MANIFEST_MD5=$MANIFEST_MD5,LAMBDA=$LAMBDA"
if [ "$DRY" = "1" ]; then
  echo "sbatch --export=$EXP 05_train_lam_flowbmse.sh"
  echo "sbatch --dependency=afterok:<J5> --export=ALL,LAM_JOB=<J5>,CKPT=$CKPT,GATE=0 06_label_export_flowbmse.sh"
  echo "sbatch --dependency=afterok:<J6> --export=ALL,LAM_JOB=<J5>,CKPT=$CKPT,GATE=0 07_probe_flowbmse.sh"
  echo "sbatch --dependency=afterok:<J7> 08_train_policy_run13.sh"
  exit 0
fi

J5=$(sbatch --parsable --export="$EXP" 05_train_lam_flowbmse.sh)
echo "stage5 teacher   = $J5"
J6=$(sbatch --parsable --dependency=afterok:"$J5" --kill-on-invalid-dep=yes \
     --export=ALL,LAM_JOB="$J5",CKPT="$CKPT",GATE=0 06_label_export_flowbmse.sh)
echo "stage6 export    = $J6  (LAM_JOB=$J5 ckpt=$CKPT)"
J7=$(sbatch --parsable --dependency=afterok:"$J6" --kill-on-invalid-dep=yes \
     --export=ALL,LAM_JOB="$J5",CKPT="$CKPT",GATE=0 07_probe_flowbmse.sh)
echo "stage7 probe     = $J7"
J8=$(sbatch --parsable --dependency=afterok:"$J7" --kill-on-invalid-dep=yes 08_train_policy_run13.sh)
echo "stage8 policy    = $J8"
echo "CHAIN_SUBMITTED $J5 -> $J6 -> $J7 -> $J8"
echo "record these in runs.md"
