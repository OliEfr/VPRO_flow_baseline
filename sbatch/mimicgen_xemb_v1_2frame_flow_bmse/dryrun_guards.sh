#!/usr/bin/env bash
# Execute this arm's GUARD blocks for real, with the expensive launcher stubbed out.
#
# WHY THIS EXISTS. On the MimicGen CLAM arm, job 44595105 burned 5 h of queue time to die in 97 s
# on a guard CONSTANT — a LIBERO camera key that survived into a derived script — after `bash -n`
# and every grep had passed. A guard is code, and untested code is untested whether or not it is
# an assertion. This arm is derived from BOTH families (villa-X's MimicGen chain and the LIBERO
# CLAM arm's guard style), so its constants come from two benchmarks: exactly the failure mode.
#
# TWO MODES:
#   local (default, on st-07)  — runs the checks that need only files in this repo: FILL_ME
#                                sentinels, bash -n, the config/mix equivalence to arm A, and the
#                                negative controls. Cluster-path checks are reported as SKIP.
#   cluster (LOCAL=0)          — after deploying the bundle, runs the full guard blocks on a login
#                                node with SLURM_JOB_ID/LAMBDA stubbed and the launcher echoed.
#
# Usage:
#   bash dryrun_guards.sh                 # on st-07, pre-deployment
#   LOCAL=0 bash dryrun_guards.sh         # on a login node, after deployment
set -uo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
LOCAL=${LOCAL:-1}
ARM_A_DIR=${ARM_A_DIR:-/home/admin_07/project_repos/vpro_mimicgen_eval/mimicgen_xemb_v1_2frame}
rc=0
ok()   { echo "  ==> OK   $*"; }
bad()  { echo "  ==> FAIL $*"; rc=1; }
skip() { echo "  ==> SKIP(cluster-only) $*"; }

echo "=============== syntax ==============="
for f in "$D"/*.sh; do
  if bash -n "$f"; then ok "bash -n $(basename "$f")"; else bad "bash -n $(basename "$f")"; fi
done
echo

# --- NEGATIVE CONTROL 1: an unfilled bundle must never reach the queue. ----------------------
# The FILL_ME sentinels are the deliberate tripwire between "scripts written" and "arm runnable".
echo "=============== FILL_ME sentinels (must be ABSENT before submission) ==============="
# NB exclude this script: it contains the sentinel string by construction (in the pattern and in
# the message below), so including it would report a permanent false positive.
sentinels=$(grep -l "FILL_ME_" "$D"/*.sh "$D"/*.json 2>/dev/null \
  | grep -v "/dryrun_guards.sh$" | xargs -r -n1 basename | tr '\n' ' ')
if [ -n "$sentinels" ]; then
  echo "  unfilled: $sentinels"
  echo "  ==> EXPECTED PRE-FILL STATE. This arm is NOT submittable until:"
  echo "      1. the flow artifact is built  -> flow_norm_scale + manifest md5"
  echo "      2. make_flow_bundle.py has run -> mimicgen_lam_flow_train_config.json"
  echo "      3. the snapshot is deployed    -> FLOW_CODE_STEM"
  echo "      4. calibrate_lambda_flow.sh    -> LAMBDA"
  SENTINELS_PRESENT=1
else
  ok "no FILL_ME sentinels remain"
  SENTINELS_PRESENT=0
fi
echo

echo "=============== config: exists and diffs arm A in exactly the flow keys ==============="
CFG="$D/mimicgen_lam_flow_train_config.json"
if [ ! -f "$ARM_A_DIR/mimicgen_lam_single_train_config.json" ]; then
  skip "arm A's source dir not present (ARM_A_DIR=$ARM_A_DIR) -- this check is st-07-only; on the
       cluster the same diff is enforced by train_lam_flow.sh's EQUIVALENCE guard against the
       arm_a_reference_train_config.json shipped inside the bundle"
elif [ ! -f "$CFG" ]; then
  echo "  ==> NOT GENERATED YET (run make_flow_bundle.py --flow-norm-scale <manifest value>)"
else
  python3 - "$CFG" "$ARM_A_DIR/mimicgen_lam_single_train_config.json" <<'PYEOF'
import json, sys
mine, ref = (json.load(open(p)) for p in sys.argv[1:3])
# ⚠ THIS LIST NOW LIVES IN THREE PLACES: make_flow_bundle.py (ALLOWED_POLICY_KEYS),
# train_lam_flow.sh (the EQUIVALENCE `allowed` set) and here -- TWICE. Adding run10b's two shape
# keys required editing all four sites, and missing this one is what made `config equivalence`
# fail while every other check said OK. A guard is only as good as the constant in it, and a
# constant copied four ways is four chances to be wrong. Worth de-duplicating into a single
# shipped JSON before the next arm clones this bundle.
allowed_pol = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics",
               "flow_decoder_conditioning", "flow_loss_shape", "flow_clip_px"}
allowed_ds = {"repo_id", "root"}
pol = {k for k in set(mine["policy"]) | set(ref["policy"]) if mine["policy"].get(k) != ref["policy"].get(k)}
ds = {k for k in set(mine["dataset"]) | set(ref["dataset"]) if mine["dataset"].get(k) != ref["dataset"].get(k)}
assert pol == allowed_pol, f"policy diff {sorted(pol)} != {sorted(allowed_pol)}"
assert ds == allowed_ds, f"dataset diff {sorted(ds)} != {sorted(allowed_ds)}"
assert mine["dataset"]["episodes"] == ref["dataset"]["episodes"], "episode lists differ"
assert mine.get("seed") == ref.get("seed"), "seed differs"
assert mine["policy"]["camera_keys"] == ["observation.images.frontview"], "camera key wrong"
print(f"  policy diff {sorted(pol)}; dataset diff {sorted(ds)}; "
      f"{len(mine['dataset']['episodes'])} episodes byte-identical")
PYEOF
  if [ $? -eq 0 ]; then ok "config differs from arm A in exactly the 9 permitted keys (7 flow + 2 dataset)"; else bad "config equivalence"; fi

  # NEGATIVE CONTROL 2: an 8th differing policy key must be rejected by the teacher's own logic.
  python3 - "$CFG" "$ARM_A_DIR/mimicgen_lam_single_train_config.json" <<'PYEOF'
import json, sys
mine, ref = (json.load(open(p)) for p in sys.argv[1:3])
mine["policy"]["optimizer_lr"] = 1.234e-4          # a plausible-looking silent recipe change
allowed = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics",
           "flow_decoder_conditioning", "flow_loss_shape", "flow_clip_px"}
diffs = {k for k in set(mine["policy"]) | set(ref["policy"])
         if mine["policy"].get(k) != ref["policy"].get(k)} - allowed
sys.exit(0 if diffs else 1)   # exit 0 == the guard WOULD have caught it
PYEOF
  if [ $? -eq 0 ]; then ok "NEGATIVE: an 8th differing policy key is caught by EQUIVALENCE"; else bad "NEGATIVE: EQUIVALENCE missed a stray key"; fi
fi
echo

echo "=============== mix: exists and equals arm A's apart from the stem ==============="
MIX="$D/mix_run_flow.yaml"
if [ ! -f "$ARM_A_DIR/mix_run3_single.yaml" ]; then
  skip "arm A's mix not present (ARM_A_DIR=$ARM_A_DIR) -- st-07-only; the cluster equivalent is
       train_policy_2f_flow.sh's MIX_EQUIVALENCE guard"
elif [ ! -f "$MIX" ]; then
  echo "  ==> NOT GENERATED YET (run make_flow_bundle.py)"
else
  python3 - "$MIX" "$ARM_A_DIR/mix_run3_single.yaml" <<'PYEOF'
import pathlib, sys, yaml
mine_txt = pathlib.Path(sys.argv[1]).read_text()
ref_txt = pathlib.Path(sys.argv[2]).read_text()
mix = yaml.safe_load(mine_txt)
assert len(mix["sources"]) == 6, f"expected 6 sources, got {len(mix['sources'])}"
stale = [s["name"] for s in mix["sources"] if "lamfbmse_2f_labeled" not in s["repo_id"]]
assert not stale, f"sources not on the flow pool: {stale}"
import os
bad = [s["name"] for s in mix["sources"]
       if os.path.basename(s["repo_id"]) != os.path.basename(s["root"])]
assert not bad, f"repo_id/root basename mismatch: {bad}"
a = [l for l in mine_txt.replace("_lamfbmse_2f_labeled", "_S_").splitlines() if not l.startswith("_note")]
b = [l for l in ref_txt.replace("_lamsingle_2f_labeled", "_S_").splitlines() if not l.startswith("_note")]
assert a == b, f"mix differs from arm A's beyond the stem ({sum(x != y for x, y in zip(a, b))} lines)"
print(f"  6 sources, all on the flow pool, weights+episodes byte-identical to arm A's mix")
PYEOF
  if [ $? -eq 0 ]; then ok "mix equivalence"; else bad "mix equivalence"; fi
fi
echo

echo "=============== model-side receipts (the control half of the arm) ==============="
# NB this needs an env with lerobot importable (st-07: mg-latent; cluster: rlfv2). A check that
# cannot run must say so — reporting "DRIFTED" when the interpreter simply lacks lerobot is the
# kind of false alarm that trains people to ignore guards.
REPO_ROOT="${REPO_ROOT:-$(cd "$D/../.." && pwd)}"   # override on the cluster: REPO_ROOT=$WD/code/<snapshot>
FP_PY=${FP_PY:-}
if [ -z "$FP_PY" ]; then
  for cand in /home/admin_07/miniconda3/envs/mg-latent/bin/python \
              /gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2/bin/python; do
    [ -x "$cand" ] && { FP_PY=$cand; break; }
  done
fi
if [ ! -f "$REPO_ROOT/tests/forward_fingerprint.py" ]; then
  skip "forward_fingerprint.py not found"
elif [ -z "$FP_PY" ] || ! "$FP_PY" -c "import lerobot" >/dev/null 2>&1; then
  skip "no interpreter with lerobot importable (set FP_PY=<python>); fingerprint NOT verified here"
else
  FP=$(cd "$REPO_ROOT" && PYTHONPATH="$REPO_ROOT/src" "$FP_PY" tests/forward_fingerprint.py 2>&1 | grep -E "loss=|n_params=")
  echo "$FP" | sed 's/^/  /'
  if echo "$FP" | grep -q "loss=6.261017322540e-01" && echo "$FP" | grep -q "n_params=99306"; then
    ok "gate-off fingerprint bit-identical to the frozen 0da75e5e tree"
  else
    bad "gate-off fingerprint DRIFTED — the control half of this arm is no longer arm A's code"
  fi
fi
echo

echo "=============== guard blocks: EXECUTED, not skipped ==============="
# WHY THIS NOW RUNS LOCALLY. This section used to SKIP whenever LOCAL=1 -- which is every run on
# st-07, the only machine where the bundle is ever checked before submission. So not one of the
# ~40 assertions inside train_lam_flow.sh / calibrate_lambda_flow.sh had EVER executed. And they
# were not merely unrun, they were DEAD: LAMConfig(**raw["policy"]) raised ValueError on the
# deliberately-absent flow_decoder_weight before the first check could print, so the CAMERA check
# -- the one whose stale LIBERO literal burned 5 h of queue on the CLAM arm -- could not have
# fired even on the cluster. `bash -n` passes on dead code. grep passes on dead code. Only
# running it finds this.
# Almost nothing in those blocks actually needs the cluster: the config and the reference are in
# this bundle, the package is in this repo, and the flow pool is on this workstation. So rewrite
# the cluster paths to their st-07 equivalents and stub the launcher. LOCAL=0 on a login node
# runs the SAME blocks against the deployed paths and is still required before submission.
DRY_LAMBDA=${DRY_LAMBDA:-5e-4}
CLUSTER_VARS='^(WD|SCRATCH|LEROBOT_CODE_DIR|POLICY_CODE_DIR|SCRIPT_DIR|FLOW_POOL_ROOT)='
GUARDS_RUNNABLE=1

if [ "$LOCAL" = "1" ]; then
  T=$(mktemp -d "${TMPDIR:-/tmp}/mgflow_dry.XXXXXX")
  LOCAL_LEROBOT=${LOCAL_LEROBOT:-/home/admin_07/project_repos/lerobot}
  LOCAL_FLOW_POOL=${LOCAL_FLOW_POOL:-/home/admin_07/project_repos/vpro_mimicgen_eval/datasets/lerobot_pooled/mimicgen_allemb_frontside_flowraft32}
  if [ -z "$FP_PY" ] || ! "$FP_PY" -c "import lerobot" >/dev/null 2>&1; then
    skip "no interpreter with lerobot (set FP_PY=<python>); guard blocks NOT executed"; GUARDS_RUNNABLE=0
  elif [ ! -d "$LOCAL_LEROBOT/src" ]; then
    skip "no local lerobot at $LOCAL_LEROBOT (set LOCAL_LEROBOT=); guard blocks NOT executed"; GUARDS_RUNNABLE=0
  elif [ ! -f "$LOCAL_FLOW_POOL/flow_manifest.json" ]; then
    skip "no local flow pool at $LOCAL_FLOW_POOL (set LOCAL_FLOW_POOL=); guard blocks NOT executed"; GUARDS_RUNNABLE=0
  else
    echo "  local mode: package=$REPO_ROOT  pool=$LOCAL_FLOW_POOL"
  fi
else
  T=/gpfs/scratch/ehpc637/oliver_hausdorfer/tmp/mgflow_dry
  mkdir -p "$T"
fi

GUARD_ENV=(SLURM_JOB_ID=999999)
[ "$LOCAL" = "1" ] && [ -n "$FP_PY" ] && GUARD_ENV+=(PATH="$(dirname "$FP_PY"):$PATH")

# Stub the launcher; locally, repoint the cluster paths. The guard bodies themselves are NEVER
# edited -- what runs here is the same code the scheduler will run.
localize() {
  local src="$D/$1" dst="$T/$1"
  sed -e 's|^"\$ENV_DIR/bin/accelerate" launch.*|echo GUARDS_REACHED_LAUNCHER; exit 0|' "$src" > "$dst"
  sed -i -e '/^  -m lerobot\.scripts\.lerobot_train/d' -e '/^  --config_path=/d' \
         -e '/^  --policy\./d' -e '/^  --job_name=/d' -e '/^  --seed=/d' \
         -e '/^  --save_checkpoint=/d' -e '/^  --wandb\./d' "$dst"
  if [ "$LOCAL" = "1" ]; then
    sed -i -e 's|^module load .*|: # module load (local dry run)|' \
           -e 's|^set +u; source .*|: # env activate (local dry run)|' \
           -e "s|^WD=/gpfs/.*|WD=$T/wd|" \
           -e "s|^SCRATCH=/gpfs/.*|SCRATCH=$T/scratch|" \
           -e "s|^LEROBOT_CODE_DIR=.*|LEROBOT_CODE_DIR=$LOCAL_LEROBOT|" \
           -e "s|^POLICY_CODE_DIR=.*|POLICY_CODE_DIR=$REPO_ROOT|" \
           -e "s|^SCRIPT_DIR=.*|SCRIPT_DIR=$D|" \
           -e "s|^FLOW_POOL_ROOT=.*|FLOW_POOL_ROOT=$LOCAL_FLOW_POOL|" "$dst"
    # A rename that makes one of those rules stop matching would send the run at /gpfs and fail
    # with a confusing error. Fail with a clear one instead.
    if grep -qE "$CLUSTER_VARS.*gpfs" "$dst"; then
      bad "localize(): a cluster path in $1 was not rewritten -- the sed rules have drifted"
    fi
  fi
  chmod +x "$dst"
}

run_guard() {   # run_guard <script> [extra env / env-options...]  -> log at $T/<script>.log
  local name=$1; shift
  ( env "$@" "${GUARD_ENV[@]}" bash "$T/$name" ) >"$T/${name}.log" 2>&1
}

neg() {         # neg <label> <script> <expected needle> [env...]
  local label=$1 script=$2 needle=$3; shift 3
  if run_guard "$script" "$@"; then
    bad "NEGATIVE $label was NOT rejected"; tail -3 "$T/${script}.log" | sed 's/^/    /'
  elif grep -q "$needle" "$T/${script}.log"; then
    ok "NEGATIVE $label rejected by $needle"
  else
    bad "NEGATIVE $label failed, but not via $needle"; tail -3 "$T/${script}.log" | sed 's/^/    /'
  fi
}

if [ "$GUARDS_RUNNABLE" = "1" ]; then
  # Stand-in for stage 1's CALIB_LAMBDA_COMMIT.txt so the positive path exercises the band.
  printf '%s\n' "$DRY_LAMBDA" > "$T/calib_lambda.txt"
  printf '%s\n' "$(python3 -c "print(float('$DRY_LAMBDA') * 10)")" > "$T/calib_lambda_10x.txt"
  for name in calibrate_lambda_flow.sh train_lam_flow.sh; do
    echo
    echo "--------------- $name ---------------"
    localize "$name"
    if [ "$name" = "train_lam_flow.sh" ]; then
      run_guard "$name" LAMBDA="$DRY_LAMBDA" CALIB_LAMBDA_FILE="$T/calib_lambda.txt"
    else
      run_guard "$name" -u LAMBDA          # exercise the script's own LAMBDA default
    fi
    st=$?
    grep -E "_OK |_CHECK_OK|GUARDS_REACHED_LAUNCHER|Error|error|FAIL" "$T/${name}.log" | sed 's/^/  /'
    if [ $st -eq 0 ] && grep -q GUARDS_REACHED_LAUNCHER "$T/${name}.log"; then
      ok "every guard in $name executed and passed"
    else
      bad "GUARDS_FAILED ($name)"; tail -15 "$T/${name}.log" | sed 's/^/    /'
    fi
  done
  echo

  # --- doctored bundles for the negative controls. Each moves exactly one thing. --------------
  mk_bad_cfg() {   # mk_bad_cfg <dir> <python-expr mutating cfg>
    mkdir -p "$T/$1"
    cp "$D/arm_a_reference_train_config.json" "$T/$1/"
    "$FP_PY" - "$D/mimicgen_lam_flow_train_config.json" "$T/$1/mimicgen_lam_flow_train_config.json" "$2" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1]))
exec(sys.argv[3])
json.dump(cfg, open(sys.argv[2], "w"), indent=4)
PY
    sed "s|^SCRIPT_DIR=.*|SCRIPT_DIR=$T/$1|" "$T/train_lam_flow.sh" > "$T/train_lam_flow_$1.sh"
  }

  echo "=============== NEGATIVE CONTROLS (the guards must reject these) ==============="
  neg "lambda=1.0 (LAOF's implicit unweighted sum)" train_lam_flow.sh LAMBDA_CHECK_FAIL LAMBDA=1.0
  neg "lambda unset" train_lam_flow.sh LAMBDA -u LAMBDA

  # The exact bug this section was blind to: a step count that does not match the comparator.
  sed 's|^STEPS=70000|STEPS=100000|' "$T/train_lam_flow.sh" > "$T/train_lam_flow_steps.sh"
  neg "STEPS=100000 (donor's value, not the comparator's)" train_lam_flow_steps.sh \
      SCHEDULE_CHECK_FAIL LAMBDA="$DRY_LAMBDA"

  # M3: a seed switch is a confound to record, not a free retry. STEPS had a hard assert; SEED did not.
  neg "SEED=1003 (the collapse rescue, silently incomparable to arm A)" train_lam_flow.sh \
      SEED_FAIL LAMBDA="$DRY_LAMBDA" SEED=1003 CALIB_LAMBDA_FILE="$T/calib_lambda.txt"

  mk_bad_cfg nodiag 'cfg["policy"]["flow_diagnostics"] = False'
  neg "flow_diagnostics off (no |dL_flow/dz| instrument)" train_lam_flow_nodiag.sh \
      FLOW_CHECK_FAIL LAMBDA="$DRY_LAMBDA"

  # The arm's scientific identity: LAOF's released d_flow reads the latent ONLY. Running the
  # frame-conditioned control by accident would still complete, still look green, and still be
  # reported as a LAOF replication -- exactly the class of silent-but-wrong this file exists for.
  # C1: a hand-copied lambda is the arm's least-guarded input. Both halves of the band matter --
  # a MISSING receipt must not silently pass, and a 10x slip must not silently run.
  neg "no calibration receipt" train_lam_flow.sh LAMBDA_CHECK_FAIL \
      LAMBDA="$DRY_LAMBDA" CALIB_LAMBDA_FILE="$T/does_not_exist.txt"
  neg "lambda 10x off the calibrated value" train_lam_flow.sh LAMBDA_CHECK_FAIL \
      LAMBDA="$DRY_LAMBDA" CALIB_LAMBDA_FILE="$T/calib_lambda_10x.txt"

  mk_bad_cfg ctxfrm 'cfg["policy"]["flow_decoder_conditioning"] = "frame_plus_latent"'
  neg "flow_decoder_conditioning=frame_plus_latent (the control, not LAOF)" train_lam_flow_ctxfrm.sh \
      FLOW_CHECK_FAIL LAMBDA="$DRY_LAMBDA"

  mk_bad_cfg cfglam 'cfg["policy"]["flow_decoder_weight"] = 0.001'
  neg "lambda committed into the config JSON" train_lam_flow_cfglam.sh \
      CONFIG_FAIL LAMBDA="$DRY_LAMBDA"

  # C2: run10b's MOVED LEVER. Cloning run10-mg's bundle and forgetting to move the shape gives a
  # bit-for-bit rerun of run10-mg under run10b's name -- ~53 GPU-h spent re-measuring a number we
  # already have, with every other guard green. Both halves of the lever get a control.
  mk_bad_cfg shapesl1 'cfg["policy"]["flow_loss_shape"] = "smooth_l1"; cfg["policy"]["flow_clip_px"] = 0.0'
  neg "flow_loss_shape=smooth_l1 (run10-mg's objective under run10b's name)" \
      train_lam_flow_shapesl1.sh SHAPE_CHECK_FAIL LAMBDA="$DRY_LAMBDA"
  mk_bad_cfg clipbad 'cfg["policy"]["flow_clip_px"] = 18.1'
  neg "flow_clip_px=18.1 (their LIBERO sigma; above this artifact's p99, so nothing clips)" \
      train_lam_flow_clipbad.sh SHAPE_CHECK_FAIL LAMBDA="$DRY_LAMBDA"
  echo
fi
if [ "$LOCAL" != "1" ]; then
  echo "=============== pinned constants vs the DEPLOYED tree ==============="
  # A GUARD IS ONLY AS GOOD AS THE CONSTANT IN IT. label_export_2f_flow.sh's LABELER_MD5 was
  # lifted from the ORACLE arm, where it pins a DIFFERENT file (label_oracle_dataset.py). The
  # guard itself was fine and would have fired correctly -- killing stage 3 AFTER the 5h30m
  # teacher had already run. Same shape as the LIBERO camera literal that cost 5 h on the CLAM
  # arm. Every pin that names a file on the cluster gets checked here, where it costs seconds.
  WDp=/gpfs/projects/ehpc637/oliver_hausdoerfer
  LAB_PY=$WDp/code/lerobot_latent_actions/scripts/labeling/label_lerobot_dataset.py
  want=$(grep -oE '^EXPECT_LABELER_MD5=[a-f0-9]+' "$D/label_export_2f_flow.sh" | cut -d= -f2)
  if [ ! -f "$LAB_PY" ]; then
    bad "labeler not found at $LAB_PY (stage 3 cannot run)"
  elif [ -z "$want" ]; then
    bad "label_export_2f_flow.sh has no EXPECT_LABELER_MD5 pin"
  else
    got=$(md5sum "$LAB_PY" | cut -d' ' -f1)
    if [ "$got" = "$want" ]; then
      ok "LABELER_MD5 pin matches the deployed labeler ($got)"
    else
      bad "LABELER_MD5 pin $want != deployed $got -- stage 3 would die AFTER the teacher"
    fi
  fi
  echo
fi
rm -rf "$T"

if [ "$SENTINELS_PRESENT" = "1" ]; then
  echo "DRYRUN_INCOMPLETE_BY_DESIGN — checks that could run passed (rc=$rc); FILL_ME sentinels remain."
  echo "  Re-run after filling them; only then may this arm be submitted."
  exit $rc
fi
if [ $rc -eq 0 ]; then echo "DRYRUN_ALL_GUARDS_PASSED"; else echo "DRYRUN_FAILED"; fi
exit $rc
