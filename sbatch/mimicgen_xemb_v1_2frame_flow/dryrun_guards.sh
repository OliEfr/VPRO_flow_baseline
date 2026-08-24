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
if [ ! -f "$CFG" ]; then
  echo "  ==> NOT GENERATED YET (run make_flow_bundle.py --flow-norm-scale <manifest value>)"
else
  python3 - "$CFG" "$ARM_A_DIR/mimicgen_lam_single_train_config.json" <<'PYEOF'
import json, sys
mine, ref = (json.load(open(p)) for p in sys.argv[1:3])
allowed_pol = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics"}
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
  if [ $? -eq 0 ]; then ok "config differs from arm A in exactly the 6 permitted keys"; else bad "config equivalence"; fi

  # NEGATIVE CONTROL 2: a 7th differing key must be rejected by the same logic the teacher runs.
  python3 - "$CFG" "$ARM_A_DIR/mimicgen_lam_single_train_config.json" <<'PYEOF'
import json, sys
mine, ref = (json.load(open(p)) for p in sys.argv[1:3])
mine["policy"]["optimizer_lr"] = 1.234e-4          # a plausible-looking silent recipe change
allowed = {"use_flow_decoder", "flow_label_key", "flow_norm_scale", "flow_diagnostics"}
diffs = {k for k in set(mine["policy"]) | set(ref["policy"])
         if mine["policy"].get(k) != ref["policy"].get(k)} - allowed
sys.exit(0 if diffs else 1)   # exit 0 == the guard WOULD have caught it
PYEOF
  if [ $? -eq 0 ]; then ok "NEGATIVE: a 7th differing policy key is caught by EQUIVALENCE"; else bad "NEGATIVE: EQUIVALENCE missed a stray key"; fi
fi
echo

echo "=============== mix: exists and equals arm A's apart from the stem ==============="
MIX="$D/mix_run_flow.yaml"
if [ ! -f "$MIX" ]; then
  echo "  ==> NOT GENERATED YET (run make_flow_bundle.py)"
else
  python3 - "$MIX" "$ARM_A_DIR/mix_run3_single.yaml" <<'PYEOF'
import pathlib, sys, yaml
mine_txt = pathlib.Path(sys.argv[1]).read_text()
ref_txt = pathlib.Path(sys.argv[2]).read_text()
mix = yaml.safe_load(mine_txt)
assert len(mix["sources"]) == 6, f"expected 6 sources, got {len(mix['sources'])}"
stale = [s["name"] for s in mix["sources"] if "lamflow_2f_labeled" not in s["repo_id"]]
assert not stale, f"sources not on the flow pool: {stale}"
import os
bad = [s["name"] for s in mix["sources"]
       if os.path.basename(s["repo_id"]) != os.path.basename(s["root"])]
assert not bad, f"repo_id/root basename mismatch: {bad}"
a = [l for l in mine_txt.replace("_lamflow_2f_labeled", "_S_").splitlines() if not l.startswith("_note")]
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
REPO_ROOT="$(cd "$D/../.." && pwd)"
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

if [ "$LOCAL" = "1" ]; then
  echo "=============== cluster guard blocks ==============="
  skip "SNAPSHOT/FLOW_ARTIFACT/LABELER_MD5/GATE blocks need \$WD and \$SCRATCH; re-run with LOCAL=0 on a login node"
  echo
else
  T=/gpfs/scratch/ehpc637/oliver_hausdorfer/tmp/mgflow_dry
  mkdir -p "$T"
  DRY_LAMBDA=${DRY_LAMBDA:-5e-4}
  for name in calibrate_lambda_flow.sh train_lam_flow.sh; do
    echo "=============== DRY RUN: $name ==============="
    sed -e 's|^"\$ENV_DIR/bin/accelerate" launch.*|echo GUARDS_REACHED_LAUNCHER; exit 0|' \
        "$D/$name" > "$T/$name"
    sed -i -e '/^  -m lerobot\.scripts\.lerobot_train/d' -e '/^  --config_path=/d' \
           -e '/^  --policy\./d' -e '/^  --job_name=/d' -e '/^  --seed=/d' \
           -e '/^  --save_checkpoint=/d' -e '/^  --wandb\./d' "$T/$name"
    chmod +x "$T/$name"
    SLURM_JOB_ID=999999 LAMBDA="$DRY_LAMBDA" bash "$T/$name" 2>&1 | sed 's/^/  /' | tail -30
    SLURM_JOB_ID=999999 LAMBDA="$DRY_LAMBDA" bash "$T/$name" >/dev/null 2>&1
    if [ $? -eq 0 ]; then ok "GUARDS_PASSED ($name)"; else bad "GUARDS_FAILED ($name)"; fi
    echo
  done

  # NEGATIVE CONTROL 3: LAMBDA=1.0 (LAOF's implicit weight against a different target scale).
  echo "=============== NEGATIVE: LAMBDA=1.0 must be rejected ==============="
  SLURM_JOB_ID=999999 LAMBDA=1.0 bash "$T/train_lam_flow.sh" >"$T/neg1.log" 2>&1
  if [ $? -ne 0 ] && grep -q LAMBDA_CHECK_FAIL "$T/neg1.log"; then
    ok "NEGATIVE lambda=1.0 rejected by LAMBDA_CHECK"
  else
    bad "NEGATIVE lambda=1.0 was NOT rejected"; tail -5 "$T/neg1.log" | sed 's/^/  /'
  fi
  echo

  # NEGATIVE CONTROL 4: LAMBDA unset must be rejected before anything else runs.
  echo "=============== NEGATIVE: LAMBDA unset must be rejected ==============="
  SLURM_JOB_ID=999999 bash "$T/train_lam_flow.sh" >"$T/neg2.log" 2>&1
  if [ $? -ne 0 ] && grep -qi "LAMBDA" "$T/neg2.log"; then
    ok "NEGATIVE unset lambda rejected"
  else
    bad "NEGATIVE unset lambda was NOT rejected"
  fi
  echo
  rm -rf "$T"
fi

if [ "$SENTINELS_PRESENT" = "1" ]; then
  echo "DRYRUN_INCOMPLETE_BY_DESIGN — checks that could run passed (rc=$rc); FILL_ME sentinels remain."
  echo "  Re-run after filling them; only then may this arm be submitted."
  exit $rc
fi
if [ $rc -eq 0 ]; then echo "DRYRUN_ALL_GUARDS_PASSED"; else echo "DRYRUN_FAILED"; fi
exit $rc
