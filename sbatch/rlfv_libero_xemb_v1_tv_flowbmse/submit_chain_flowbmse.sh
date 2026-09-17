#!/bin/bash
# === run14-lib — submit the whole chain after the artifact stages (Oliver, 2026-09-05) ===
#
#   smoke (acc_debug, 60 steps, wait COMPLETED, evidence-gated)
#     -> LAM 70k -> label export (afterok) -> probe GATE (afterok)
#     -> policy smoke (afterok) -> policy full 70k (afterok)
#
# Cloned in shape from the reference arm's submit_chain_tv.sh, with three additions the flow arm
# needs: the smoke is this arm's own 05 in SMOKE mode (same guards), the three pinned constants
# are required up front, and the smoke evidence grep also demands SMOKE_FLOW_OK.
#
# Every dependent carries --kill-on-invalid-dep=yes, so a probe GATE_FAIL reaps the policy jobs
# instead of stranding them as DependencyNeverSatisfied. That probe gate is the reference arm's
# deliberate deviation from Felix's chain and it is kept.
#   ⚠ The gate is a COLLAPSE detector (R2 >= 0.30, std >= 0.2), not a quality bar, and it must
#   not be read as one. Probe R2 has misranked teachers seven times on this project; on run10b
#   the pre-registered ridge rule said stop, the override was right, and SR came in +0.04 better
#   at both checkpoints. If this arm passes the gate, let it run.
#
# PREREQUISITES (stages 1-4, each read by a human before the next):
#   FLOW_NORM_SCALE, MANIFEST_MD5   from 02_verify_shards.sh
#   LAMBDA                          from 04_calibrate_lambda.sh (CALIB_LAMBDA_COMMIT.txt)
#   the generated teacher config    from make_flowbmse_bundle_lib.py
#
# Usage:
#   LAMBDA=<l> FLOW_NORM_SCALE=<s> MANIFEST_MD5=<m> bash submit_chain_flowbmse.sh
#   DRY=1 ... bash submit_chain_flowbmse.sh        # print the sbatch lines, submit nothing
#   SKIP_SMOKE=1 ...                               # only if a smoke already passed for this config
#
# NODE_FAIL / FAILED upstream: afterok dependents strand (reaping is NOT prompt) -> scancel them
# BY JOB ID (never `scancel -u`) and resubmit from the failed stage. Never resume the LAM.
set -euo pipefail
SB=/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse
SLURM=/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm
T=lam1o5_flowbmse
SEED=${SEED:-1003}
DRY=${DRY:-0}
SKIP_SMOKE=${SKIP_SMOKE:-0}
LOG=$SB/submit_chain_flowbmse_$(date +%Y%m%d_%H%M).log
cd "$SB"

: "${LAMBDA:?Set LAMBDA to the value in CALIB_LAMBDA_COMMIT.txt (stage 4)}"
: "${FLOW_NORM_SCALE:?Set FLOW_NORM_SCALE to stage 2's value}"
: "${MANIFEST_MD5:?Set MANIFEST_MD5 to stage 2's value}"

log() { echo "$*" | tee -a "$LOG"; }
sb() { if [ "$DRY" = 1 ]; then echo "DRY sbatch $*" >&2; echo 0; else sbatch --parsable "$@"; fi; }

wait_done() {  # JobID-keyed (every stage renames itself via scontrol); empty sacct => keep waiting
  local jid=$1 st
  while squeue -j "$jid" -h 2>/dev/null | grep -q .; do sleep 60; done
  sleep 10
  st=$(sacct -j "$jid" --format=State -n -X | awk '{print $1}')
  [ "$st" = "COMPLETED" ] || { log "ABORT: job $jid state=${st:-UNKNOWN}"; exit 1; }
  log "job $jid COMPLETED"
}

CFG=$SB/lam_plain_rlfv_xemb_v1_${T}_learned_train_config_v052.json
for f in 05_train_lam_flowbmse_tv.sh 06_label_export_flowbmse_tv.sh probe_tv.sh train_policy_tv.sh \
         make_tv_mixes.py check_smoke_flow.py CALIB_LAMBDA_COMMIT.txt \
         latent_smolvla_rlfv_xemb_v1_policy_config_v052.json "$CFG"; do
  test -e "$f" || { echo "missing $f" >&2; exit 1; }
done

# The band check that stage 5 will re-run, done HERE so a slipped digit costs a second, not a queue.
python3 - "$LAMBDA" "$SB/CALIB_LAMBDA_COMMIT.txt" "$CFG" "$FLOW_NORM_SCALE" <<'PYEOF'
import json, sys
lam, calib_p, cfg_p, scale = sys.argv[1:5]
calib = float(open(calib_p).read().strip())
r = float(lam) / calib
assert 1/3 <= r <= 3, f"PRECHECK_FAIL lambda {lam} is {r:.2f}x the calibrated {calib:.6e} (band 0.33-3)"
cfg = json.load(open(cfg_p))
assert f"{cfg['policy']['flow_norm_scale']:.6f}" == f"{float(scale):.6f}", (
    f"PRECHECK_FAIL config flow_norm_scale {cfg['policy']['flow_norm_scale']} != {scale}")
assert "flow_decoder_weight" not in cfg["policy"], "PRECHECK_FAIL lambda is in the config JSON"
assert cfg["policy"]["flow_loss_shape"] == "bounded_mse", "PRECHECK_FAIL loss shape"
assert cfg["policy"]["flow_decoder_conditioning"] == "latent_only", "PRECHECK_FAIL conditioning"
print(f"PRECHECK_OK lambda={lam} ({r:.2f}x calibrated), flow_norm_scale={scale}, bounded_mse, latent_only")
PYEOF

COMMON_FLOW=LAMBDA=$LAMBDA,EXPECT_FLOW_NORM_SCALE=$FLOW_NORM_SCALE,EXPECT_MANIFEST_MD5=$MANIFEST_MD5

# --- smoke: this arm's own stage 5, in SMOKE mode, on acc_debug -------------------------------
if [ "$SKIP_SMOKE" = 1 ]; then
  s=skipped; log "$T smoke=skipped (SKIP_SMOKE=1)"
else
  s=$(sb --qos=acc_debug -t 01:00:00 --gres=gpu:1 -c 20 \
        --export=ALL,SMOKE=1,SEED=$SEED,$COMMON_FLOW 05_train_lam_flowbmse_tv.sh)
  log "$T smoke=$s"
fi
if [ "$DRY" != 1 ] && [ "$SKIP_SMOKE" != 1 ]; then
  wait_done "$s"
  log "--- smoke evidence (offsets [5], sideview, dual_view_aug False, 16825 eps, flow reaching z):"
  ev=$(grep -ohE "future_frame_offsets.: \[[0-9, ]+\]|num_episodes=[0-9]+|camera_keys.: \[[^]]*\]|dual_view_augmentation.: [A-Za-z]+|SMOKE_FLOW_OK.*|FLOW_CHECK_OK.*|SHAPE_CHECK_OK.*|EQUIVALENCE_OK.*" "$SLURM/${s}_"* | sort -u)
  echo "$ev" | tee -a "$LOG"
  want="camera_keys': ['observation.images.sideview_image']"
  grep -qF "$want" <<<"$ev" \
    && grep -qF "dual_view_augmentation': False" <<<"$ev" \
    && grep -qF "future_frame_offsets': [5]" <<<"$ev" \
    && grep -qF "num_episodes=16825" <<<"$ev" \
    && grep -q  "SMOKE_FLOW_OK" <<<"$ev" \
    || { log "ABORT: smoke evidence incomplete (want: $want, aug False, offsets [5], 16825 eps, SMOKE_FLOW_OK)"; exit 1; }
  log "SMOKE_EVIDENCE_OK $T"
fi

full=$(sb --export=ALL,SEED=$SEED,$COMMON_FLOW 05_train_lam_flowbmse_tv.sh)
log "$T lam_full=$full seed=$SEED lambda=$LAMBDA"

exp=$(sb --kill-on-invalid-dep=yes --dependency=afterok:$full \
       --export=ALL,TEACHER=$T,LAM_JOB_OVERRIDE=$full 06_label_export_flowbmse_tv.sh)
log "$T export=$exp"

STEM=libero_allemb_fourcam_fullfail_${T}_${full}_ckpt070000_idx0_labeled
probe=$(sb --kill-on-invalid-dep=yes --dependency=afterok:$exp \
         --export=ALL,STEM=$STEM,OUTNAME=rlfv_libero_xemb_v1_${T}_${full}_ckpt070000 probe_tv.sh)
log "$T probe=$probe  (STEM=$STEM)"

# policy mix for THIS teacher job id (the export stem embeds it). Built at submit time on the
# login node, exactly as the reference chain does.
if [ "$DRY" != 1 ]; then
  /gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2/bin/python "$SB/make_tv_mixes.py" "$T" "$full" | tee -a "$LOG"
fi
MIX=$SB/rlfv_libero_xemb_v1__policy5__${T}.pooled.yaml
DSID=oliver_hausdoerfer/$STEM
COMMON=ALL,LAM=$T,POLICY=policy5,LAM_JOB_OVERRIDE=$full,STATE_COND=never,LR=2e-4,SCHED_DECAY=69900,MIX_IMPL=legacy,MIX_PATH_OVERRIDE=$MIX,DATASET_REPO_ID_OVERRIDE=$DSID
SFX=withvideo_${T}_h5_legacy_lr2e4_70k; [ "$SEED" != 1000 ] && SFX=${SFX}_lamseed${SEED}
psmoke=$(sb --kill-on-invalid-dep=yes --dependency=afterok:$probe \
          --export=$COMMON,RUN_MODE=smoke,RUN_NAME_SUFFIX=$SFX train_policy_tv.sh)
log "$T policy_smoke=$psmoke (afterok:probe $probe)"
pfull=$(sb --kill-on-invalid-dep=yes --dependency=afterok:$psmoke \
         --export=$COMMON,RUN_MODE=full,STEPS=70000,RUN_NAME_SUFFIX=$SFX train_policy_tv.sh)
log "$T policy_full=$pfull"

log "CHAIN_JOBS smoke=$s lam=$full export=$exp probe=$probe policy_smoke=$psmoke policy_full=$pfull"
log "watch: bash watch_chain_tv.sh $full $exp $probe $psmoke $pfull"
log "auto:  setsid nohup bash auto_after_policy_tv.sh $T $pfull > auto_after_policy_tv_${T}.out 2>&1 &"
log "FLOWBMSE_CHAIN_SUBMIT_DONE $T"
