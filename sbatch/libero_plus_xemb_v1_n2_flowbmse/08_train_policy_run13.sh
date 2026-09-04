#!/bin/bash
# === LIBERO-plus xemb_v1_n2 — POLICY run3 — OURS, SINGLE-VIEW TEACHER ===
# run2's N=2 action data (now also latent-supervised) + iiwa 14,135 and kinova3 12,860
# cross-embodiment episodes as LATENT-ONLY supervision, from the single-view (frontview)
# teacher. Cross-emb weights are count-proportional and sum to 1.0.
#
# RAN AS 44014455, 2026-07-31 -> 2026-08-01: 18:36:12, 80k steps, epch 2.68, loss 0.171,
#   grdn 0.700, updt_s 0.747, data_s 0.078, 194 smp/s, MaxRSS 185.1 GiB of 244.1 (75.8%).
#   The pre-launch projections further down are kept as the reasoning of record; where
#   they disagree with those numbers, the numbers win.
#
# REQUIRES label_export_single.sh to have finished AND probe_single.sh to have passed the
# collapse gate. Never train a policy on an ungated teacher.
#
# RECIPE = Felix's LIBERO latent_smolvla run: frozen SmolVLM backbone
#   (train_expert_only + freeze_vision_encoder, ~202M learnable), 1 GPU x batch 160 =
#   effective 160, LR 1e-4, 80k steps, warmup 100, teacher forcing 1.0 -> 0.2 over 50k,
#   latent_delta_indices [0,5,...,45], max_latent_dim 8, state_conditioning never.
#
# SIZED BY EPOCHS, 2026-07-28. 80,000 steps x eff 160 = 12.8M samples, putting the arms at
#   ceiling 4.23 / N-shot 17.7 / ours 2.63 epochs. The ours figure is the one that matters:
#   MimicGen 43344870 ran 2.69 and LIBERO 43582857 ran 2.40, so 2.63 sits inside both. The
#   earlier 4x16 x 100k gave the ours arms 1.31 — half of either precedent.
#
# 2 GPU x bs80 = eff 160, 20 workers/rank. Validated in smoke 43930622 (2026-07-28):
#   data_s 0.114 s = 14.7% of a 0.776 s step, FLAT over 800 steps; 207 smp/s -> ~17.1 h
#   for 80k. THAT SMOKE WAS RUN1'S MIX -- an ACTION-ONLY arm. This is a latent arm over
#   a 31,788-episode mix across 4 sources (run1: 19,239 over 2), so it touches more
#   distinct files and carries the latent head; run1 and run2 actually finished in
#   17:32 and 16:47. [[mimicgen-xemb-taskset2-runs-20260713]] recorded the same trap on
#   MimicGen -- a self-imposed 24 h wall on ours-single that needed ~27 h -- and its
#   lesson is literally 'use -t 36 h for latent arms'. Hence -t 36:00:00, not 30. Host RSS peaked 165.4 GiB of the 244.1 GiB that -c 40
#   grants (67.7%), with growth decaying 6.56 -> 1.28 GiB/min across consecutive 2-min
#   windows; extrapolated plateau ~175 GiB. That plateau is PROJECTED, not observed --
#   watch `sacct -j <id> -o MaxRSS` on this run.
#
# WHY NOT 1 GPU x bs160. Two earlier attempts died at -c 40, and both failures were
#   dataloader economics, not model economics:
#     40 workers, bs160  -> data_s 0.11, 153 smp/s, RSS 241.6 GiB  -> OOM-KILLED
#                           (43918316 at step ~4k, 43918317 at step ~300)
#     20 workers, bs160  -> data_s 1.5-1.7, 70.5 smp/s, RSS 70-102 GiB -> 50 h > wall
#     20 workers/rank x2 -> data_s 0.114, 207 smp/s, RSS 165.4 GiB  -> THIS
#   Two rules came out of it, and they are what make this config work:
#     - data_s tracks TOTAL workers, not workers per rank. 40 total gives ~0.11-0.12 s
#       whether that is 1 rank x 40 or 2 ranks x 20; 20 total gives 1.5-1.7 s. The
#       cliff is 14x, not 2x, so num_workers is a throughput knob, not spare capacity.
#       `data_s` is the RESIDUAL wait after prefetch -- a small value means the loader
#       is just keeping up, NOT that it has headroom to give away.
#     - per-worker RSS scales with the PER-RANK batch, so the same 40 workers cost
#       165 GiB at bs80/rank and 242 GiB at bs160.
#   Splitting the batch across 2 GPUs therefore fixes memory and throughput at once.
#
# LEROBOT_VIDEO_DECODER_CACHE_SIZE=20, NOT the default 100. Measured in sweep 43934959
#   (probe_loader.sh, run2's mix, this exact 2x bs80 topology), loader-only peak RSS:
#       cache 100 -> 142.1 GiB   loader 266.4 smp/s
#       cache  20 ->  83.7 GiB   loader 261.1 smp/s     <- 58.4 GiB (-41%) for free
#       cache   5 ->  84.0 GiB   loader 266.4 smp/s     <- floors here, no point going lower
#   Throughput is unchanged within noise, and all three sit far above the ~207 smp/s the
#   GPUs actually consume. ~84 GiB is the irreducible loader cost (worker processes,
#   per-worker dataset metadata, prefetch buffers); the decoder LRU is the rest.
#   Why it matters here and not on MimicGen: the pool is 169,840 separate mp4s (1 per
#   episode x 4 cameras), so every LRU entry is a distinct file. MimicGen's largest
#   dataset has 348 files total, below the cache size, so its LRU can never fill.
#   43931717 ran at cache 100 and plateaued at 223.0 GiB = 91% of cap.
#   !! DO NOT read the sweep as a plateau prediction. It ran 600 iterations (~4 min of
#   loading), so it RANKS configs; it does not forecast where a 17 h run settles. The
#   n2 baseline 43987527 ran at cache=20 (verified live via /proc/<pid>/environ) and was
#   still at 206.6 GiB inside an hour -- ~40 GiB above the projection made from the
#   sweep. Real-run saving from cache 100 -> 20 is on the order of ~16 GiB, not ~58.
#   WORKING ASSUMPTION: any 2 x bs80 / 40-worker job on this pool lands at 205-225 GiB.
#   -c 40 (244.1 GiB) works but leaves no headroom, and run3/run4 carry latent labels on
#   top of that -- plan for the top of the band or above, and check MaxRSS an hour in.
#   NEXT LEVER IS WORKERS, NOT THE CACHE: cache=5 measured 84.0 GiB vs cache=20's 83.7,
#   i.e. within noise, so lowering the cache further is a no-op. 30 total workers
#   (15/rank) is the untested middle of the 40->20 data_s cliff -- probe it, don't guess.
#
# RESUME: `sbatch --export=ALL,RESUME_FROM=<run_dir>/checkpoints/020000 train_policy_*.sh`
#   Continues into the ORIGINAL run dir so checkpoints keep accumulating in one place,
#   and reads the checkpoint's own train_config.json. num_workers and the decoder cache
#   are free to change on resume -- neither is part of the sampler state -- and lerobot
#   recomputes the data order from (seed, epoch). ALWAYS parse-check first, on the login
#   node: see probe_loader.py's PROBE_PARSE_ONLY.
#
# -c 40 IS THE FAIR CPU SHARE FOR 2 GPUs (the node is 80 cores / 4 GPUs = 20 per GPU),
#   and host RAM is 6250M per REQUESTED cpu -- so `-c` is the only way this project
#   requests memory; no --mem appears anywhere. The alternative, 1 GPU at -c 80, buys
#   488 GiB but holds a whole node's CPU while leaving 3 GPUs unschedulable: 3,712
#   billing-hours per arm against 1,520 here.
#
# SCHED_DECAY 79,900 < STEPS 80,000, so the cosine is NOT rescaled. Never let the decay
#   REACH the steps: lerobot silently recompresses the schedule (warmup included), still
#   records the requested value in train_config.json, and there is no opt-out — identical
#   configs would then hide different LR curves. The bundle config ships 99,900 for a 100k
#   run; this script overrides it on the CLI and SCHED_CHECK below refuses to launch if the
#   invariant breaks. Grep the log for `Auto-scaling` regardless.
# mix_implementation=legacy comes from the bundle config. The `current` mixer silently
#   drops the last chunk-1 (=49) frames of EVERY episode, so policies never see task
#   completion (~0.3 mean SR on MimicGen). Felix's LIBERO template shipped `current`;
#   build_splits.py overrides it and lint_bundle.py blocks a bundle that does not.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 30:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 40
#SBATCH --gres=gpu:2
#SBATCH -J lpn2_run13_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
ARM=run13_flowbmse
STEPS=80000
SAVE_FREQ=20000
SEED=1000
SCHED_DECAY=79900   # must stay < STEPS; see header
EXPECT_NSHOT=400    # N=2 x 200 tasks. MIX_LINT refuses to launch on any other budget.
NPROC=2             # GPUs; NPROC x BATCH is the effective batch
BATCH=80
WORKERS=20          # PER RANK -> 40 total; see header, both failure modes hinge on this
CACHE_SIZE=${CACHE_SIZE:-20}     # LEROBOT_VIDEO_DECODER_CACHE_SIZE; see header. 20, not 100.
RESUME_FROM=${RESUME_FROM:-}     # abs path to a checkpoints/NNNNNN dir; empty = fresh run

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2          # reused read-only
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_latent_smolvla_ea4d50d_20260626
SCRIPT_DIR=$WD/sbatch/$RUN_SET
CONFIG_PATH=$SCRIPT_DIR/latent_smolvla_libero_plus_policy_config.json
MIX_PATH=$SCRIPT_DIR/mix_run13_flowbmse.yaml
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm

DS_REPO=oliver/libero_plus_xemb_v1_n2_flowbmse_labeled
DS_ROOT=$SCRATCH/runs_lerobot/latent_labels/libero_plus_xemb_v1_n2_flowbmse_labeled

RUN_NAME=lpxemb_${ARM}_$((STEPS/1000))k
OUTPUT_DIR=$SCRATCH/runs_lerobot/outputs/train/$(date +%F)/${SLURM_JOB_ID}_${RUN_NAME}

# --- resume: keep writing into the ORIGINAL run dir, read the checkpoint's own config ---
RESUME_ARGS=""
if [ -n "$RESUME_FROM" ]; then
  test -d "$RESUME_FROM" || { echo "RESUME_FAIL no such checkpoint dir: $RESUME_FROM" >&2; exit 1; }
  CONFIG_PATH=$RESUME_FROM/pretrained_model/train_config.json
  test -f "$CONFIG_PATH" || { echo "RESUME_FAIL no train_config.json under $RESUME_FROM" >&2; exit 1; }
  OUTPUT_DIR=$(dirname "$(dirname "$RESUME_FROM")")
  RESUME_ARGS="--resume=true"
  echo "RESUME from $RESUME_FROM -> continuing $OUTPUT_DIR (cache=$CACHE_SIZE workers=$WORKERS)"
fi

test -d "$LEROBOT_CODE_DIR/src"; test -d "$POLICY_CODE_DIR/src"
test -f "$CONFIG_PATH"; test -f "$MIX_PATH"; test -f "$DS_ROOT/meta/info.json"

module load ffmpeg/7.0.1-gcc
set +u; source "$ENV_DIR/bin/activate"; set -u
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export TMPDIR="$SCRATCH/tmp"
export TORCH_HOME="$SCRATCH/cache/torch"
export WANDB_CACHE_DIR="$SCRATCH/cache/wandb_cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
export PYTHONPATH="$POLICY_CODE_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Two accelerate jobs on one node otherwise collide on port 29500 (EADDRINUSE).
MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))

mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="$RUN_NAME" >/dev/null 2>&1 || true
echo "TRAIN $RUN_NAME (${NPROC}x${BATCH}=$((NPROC * BATCH)) eff, ${WORKERS}w) mix=$(basename "$MIX_PATH") -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_latent_smolvla as m; print('lerobot', lerobot.__version__, '| latent_smolvla ->', m.__file__)"

# --- MIX_LINT: the loader reads `root:`, not `repo_id:`. A repo_id-only repoint trains
# --- on the old dataset AND its stats with zero errors — this burned job 42813604.
python - "$MIX_PATH" "$DS_ROOT" "1" "$EXPECT_NSHOT" <<'PYEOF'
import os, sys, yaml
mix = yaml.safe_load(open(sys.argv[1]))
ds_root, expect_latent = os.path.realpath(sys.argv[2]), sys.argv[3] == "1"
expect_nshot = int(sys.argv[4])
bad = [s["name"] for s in mix["sources"]
       if os.path.basename(s["repo_id"]) != os.path.basename(s.get("root") or "")]
assert not bad, f"MIX_LINT_FAIL repo_id/root basename mismatch in {bad}"
roots = {os.path.realpath(s["root"]) for s in mix["sources"]}
assert roots == {ds_root}, f"MIX_LINT_FAIL mix roots {roots} != --dataset.root {ds_root}"
has_latent = any(s["latent_supervision"] for s in mix["sources"])
assert has_latent == expect_latent, (
    f"MIX_LINT_FAIL latent_supervision={has_latent} but this arm expects {expect_latent}")
# N=2 IS THE PRODUCTION BUDGET. N=5 was a scaling test and no policy arm should use it
# again; this assert is what stops an n5 bundle being synced into the n2 SCRIPT_DIR
# unnoticed -- the mix YAML is the only place the budget is visible at launch.
nshot = {s["name"]: len(s["episodes"]) for s in mix["sources"]}
assert nshot.get("panda_nshot") == expect_nshot, (
    f"MIX_LINT_FAIL panda_nshot={nshot.get('panda_nshot')} but this arm is N=2 -> "
    f"{expect_nshot} episodes; wrong bundle synced?")
n_act = sum(len(s["episodes"]) for s in mix["sources"] if s["action_supervision"])
n_lat = sum(len(s["episodes"]) for s in mix["sources"] if s["latent_supervision"])
print(f"MIX_LINT_OK {len(mix['sources'])} sources, one root, "
      f"action-supervised {n_act} eps (panda {nshot['panda_nshot']} + play {nshot['play']}), "
      f"latent-supervised {n_lat} eps")
PYEOF

# --- SCHED_CHECK: lerobot rescales the cosine in silence when steps < decay -------
if [ "$SCHED_DECAY" -ge "$STEPS" ]; then
  echo "SCHED_CHECK_FAIL scheduler_decay_steps=$SCHED_DECAY >= steps=$STEPS;" \
       "lerobot would silently recompress the LR schedule" >&2
  exit 1
fi
EFF=$((NPROC * BATCH))
echo "SCHED_CHECK_OK steps=$STEPS decay=$SCHED_DECAY save_freq=$SAVE_FREQ" \
     "($NPROC GPU x bs$BATCH = eff $EFF, $((STEPS * EFF / 1000000)).$((STEPS * EFF / 1000 % 1000))M samples)"

MULTI=""; [ "$NPROC" -gt 1 ] && MULTI="--multi_gpu"
"$ENV_DIR/bin/accelerate" launch $MULTI --num_processes "$NPROC" \
  --main_process_port "$MASTER_PORT" --mixed_precision bf16 \
  -m lerobot.scripts.lerobot_train \
  --config_path="$CONFIG_PATH" $RESUME_ARGS \
  --dataset.repo_id="$DS_REPO" --dataset.root="$DS_ROOT" --dataset.mix_path="$MIX_PATH" \
  --dataset.mix_implementation=legacy \
  --policy.training_mode=multitask \
  --policy.latent_conditioning=predicted \
  --policy.state_conditioning=never \
  --policy.scheduler_decay_steps="$SCHED_DECAY" \
  --job_name="$RUN_NAME" --output_dir="$OUTPUT_DIR" \
  --seed="$SEED" --steps="$STEPS" --save_freq="$SAVE_FREQ" \
  --batch_size="$BATCH" --num_workers="$WORKERS" \
  --env_eval_freq=0 --log_freq=50 \
  --wandb.enable=true --wandb.mode=offline --wandb.disable_artifact=true
echo "POLICY_DONE_OK $RUN_NAME $(date -u +%FT%TZ)"
