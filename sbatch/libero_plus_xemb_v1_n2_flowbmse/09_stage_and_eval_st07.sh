#!/usr/bin/env bash
# === LIBERO-plus run13 — STAGE 9: stage a policy checkpoint to st-07 and evaluate it ===
#
# Runs on st-07, NOT the cluster: there is no LIBERO-plus simulator anywhere on /gpfs (no source,
# no perturbation bddl, no assets), and the proven cluster rollout machinery is unreadable from
# this account and pins robosuite 1.4.0 where LIBERO-plus needs 1.4.1. Rollouts are cheap, so
# local wins. See the libero-plus-eval-workflow brain page.
#
# Usage:
#   bash 09_stage_and_eval_st07.sh <POLICY_JOBID> <CKPT>            # e.g. 45412345 060000
#   MODE=full bash 09_stage_and_eval_st07.sh <POLICY_JOBID> <CKPT>  # 6,247-ep headline protocol
#   STAGE_ONLY=1 ...                                                # stage + verify, no rollouts
#
# THREE GUARDS, each for a failure that has actually happened on this project:
#
#   MD5_OK      every staged file byte-identical to MN5. A truncated safetensors gives a policy
#               that loads and acts badly, which is indistinguishable from a bad arm.
#   ARM_CHECK   the staged train_config.json must name run13's labeled root. Staging the wrong
#               arm's checkpoint under this arm's run name is the quiet way to publish a number
#               that belongs to another experiment -- the dino and lapaft arms both assert this.
#   DISTINCT_OK when both 60k and 80k are staged, their model.safetensors md5s must DIFFER. The
#               failure this exists for is a path glob resolving to the same checkpoint twice and
#               yielding a plausible second number for the "other" checkpoint.
#
# Sweep (1,942 eps) is for checkpoint selection; `full` (6,247 eps) is the headline. Best
# checkpoint has been non-monotone in every wave on this benchmark -- run7 was WORSE at 80k than
# 60k, run8's best was 60k, run11's was 80k -- so sweep both and do not assume.

set -euo pipefail

JOB="${1:?need the stage-8 policy jobid}"
CKPT="${2:?need a checkpoint step, zero-padded to 6 digits (e.g. 060000)}"
MODE="${MODE:-sweep}"
JOBS="${JOBS:-8}"
NACT="${NACT:-10}"
STAGE_ONLY="${STAGE_ONLY:-0}"

H=alogin2.bsc.es
SCR=/gpfs/scratch/ehpc637/oliver_hausdorfer
RUN_NAME=lp_run13_flowbmse_${JOB}_${CKPT}
LOCAL_CKPT_ROOT=/home/admin_07/project_repos/rlfv_latent_eval/checkpoints
DEST=$LOCAL_CKPT_ROOT/$RUN_NAME
LP_REPO=/home/admin_07/project_repos/rlfv_libero_plus
EXPECT_LABELED=libero_plus_xemb_v1_n2_flowbmse_labeled

echo "=== STAGE 9  job=$JOB ckpt=$CKPT mode=$MODE ==="

# --- locate the checkpoint on MN5 -------------------------------------------------------------
REMOTE=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" \
  "ls -d $SCR/runs_lerobot/outputs/train/*/${JOB}_lpxemb_run13_flowbmse_*/checkpoints/${CKPT}/pretrained_model 2>/dev/null" \
  | head -1)
if [ -z "$REMOTE" ]; then
  echo "LOCATE_FAIL no pretrained_model for job $JOB ckpt $CKPT on MN5."
  echo "  Looked under $SCR/runs_lerobot/outputs/train/*/${JOB}_lpxemb_run13_flowbmse_*/checkpoints/${CKPT}/"
  echo "  ⚠ The stage-8 job renames itself via scontrol, so the OUTPUT DIR (not the job name) is"
  echo "    what carries the id. Check 'ls .../outputs/train/*/${JOB}_*'."
  exit 1
fi
echo "REMOTE $REMOTE"

mkdir -p "$DEST"
rsync -a --info=stats2 "$H:$REMOTE/" "$DEST/" | tail -3

# --- MD5_OK -----------------------------------------------------------------------------------
REMOTE_MD5=$(ssh -o BatchMode=yes -o ConnectTimeout=25 "$H" "cd $REMOTE && md5sum * 2>/dev/null | sort -k2")
LOCAL_MD5=$(cd "$DEST" && md5sum * 2>/dev/null | sort -k2)
if [ "$REMOTE_MD5" != "$LOCAL_MD5" ]; then
  echo "MD5_FAIL staged files differ from MN5:"
  # temp files rather than process substitution: this script is also run from agent shells whose
  # sandbox refuses <(...)
  T=$(mktemp -d)
  printf '%s\n' "$REMOTE_MD5" > "$T/remote"
  printf '%s\n' "$LOCAL_MD5" > "$T/local"
  diff "$T/remote" "$T/local" || true
  rm -rf "$T"
  exit 1
fi
N_FILES=$(echo "$LOCAL_MD5" | wc -l)
echo "MD5_OK $N_FILES files byte-identical to MN5"

# --- ARM_CHECK --------------------------------------------------------------------------------
python3 - "$DEST" "$EXPECT_LABELED" <<'PY'
import json, sys
from pathlib import Path
d, expect = Path(sys.argv[1]), sys.argv[2]
p = d / "train_config.json"
if not p.exists():
    raise SystemExit(f"ARM_CHECK_FAIL no train_config.json in {d} -- cannot prove which arm this is")
raw = json.loads(p.read_text())
blob = json.dumps(raw)
assert expect in blob, (
    f"ARM_CHECK_FAIL {p} does not mention {expect}. This checkpoint belongs to a DIFFERENT arm; "
    f"evaluating it under the run13 name would attribute another experiment's number to this one.")
for wrong in ("_lamsingle_labeled", "_dino_labeled", "_clam", "_lapaft_labeled", "_villax"):
    assert wrong not in blob, f"ARM_CHECK_FAIL {p} mentions {wrong} -- wrong arm staged"
pol = raw.get("policy", {})
print(f"ARM_CHECK_OK reads {expect}; policy type={pol.get('type')} "
      f"latent_conditioning={pol.get('latent_conditioning')} "
      f"max_latent_dim={pol.get('max_latent_dim')}")
PY

# --- DISTINCT_OK ------------------------------------------------------------------------------
MINE=$(md5sum "$DEST/model.safetensors" | awk '{print $1}')
for other in "$LOCAL_CKPT_ROOT"/lp_run13_flowbmse_${JOB}_*; do
  [ "$other" = "$DEST" ] && continue
  [ -f "$other/model.safetensors" ] || continue
  OM=$(md5sum "$other/model.safetensors" | awk '{print $1}')
  if [ "$OM" = "$MINE" ]; then
    echo "DISTINCT_FAIL $(basename "$other") has the SAME model.safetensors md5 ($MINE) as $CKPT."
    echo "  A glob resolved to one checkpoint twice; the second number would be a duplicate."
    exit 1
  fi
  echo "DISTINCT_OK vs $(basename "$other"): $MINE != $OM"
done

if [ "$STAGE_ONLY" = "1" ]; then
  echo "STAGE_ONLY=1 -> stopping before rollouts. Staged at $DEST"
  exit 0
fi

# --- rollouts ---------------------------------------------------------------------------------
# The runner appends _${MODE} to RUN_NAME itself, so do not pass a mode suffix here.
cd "$LP_REPO"
bash eval/run_libero_plus_eval.sh "$DEST" "$MODE" "$RUN_NAME" "$JOBS" "$NACT"

RES=$LP_REPO/results/${RUN_NAME}_${MODE}
echo "=== result ==="
python3 - "$RES" <<'PY'
import json, sys
from pathlib import Path
r = Path(sys.argv[1])
s = r / "summary.json"
if not s.exists():
    raise SystemExit(f"RESULT_FAIL no summary.json under {r}")
d = json.loads(s.read_text())
miss = d.get("missing_shards", "unknown")
print(f"RESULT {r.name}")
print(f"  missing_shards: {miss}")
if miss not in ([], "unknown"):
    print("  ⚠ MISSING SHARDS -- the aggregate is over fewer episodes than the protocol; do not "
          "compare it to another arm's full sweep")
for k in ("success_rate", "sr", "overall", "total"):
    if k in d:
        print(f"  {k}: {d[k]}")
        break
per = d.get("per_dim") or d.get("by_dim") or {}
for k in sorted(per):
    print(f"    {k:12s} {per[k]}")
print("EVAL_DONE_OK")
PY
