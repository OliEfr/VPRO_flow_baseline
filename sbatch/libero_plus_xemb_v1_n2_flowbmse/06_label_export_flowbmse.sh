#!/bin/bash
# === LIBERO-plus run13 — STAGE 6: LATENT LABEL EXPORT, bounded-MSE flow teacher ===
#
# Derived from the run7 (DINO) export by derive_downstream_stages.py. Reads the ORIGINAL
# pool, not the flow twin: the export runs the encoder only, and reading the twin would
# drag its 32 GB flow column into the labeled root for no benefit.
# Usage:  sbatch --export=ALL,LAM_JOB=<jobid>[,CKPT=070000] label_export_single.sh
#         Gate run first:  --export=ALL,LAM_JOB=<jobid>,CKPT=030000,GATE=1
#
# 2-FRAME TEACHER (offsets [5]): the IDX derivation below MUST emit no flag. That is
#   what `len(offsets) == 1 -> print("")` does. Do not hardcode an index.
#
# Labels the WHOLE pool (no episode filter) so the labeled dataset's episode indices stay
# identical to pool indices. That identity is what lets runs 1/2 read the unlabeled pool
# and runs 3/4 read this root while sharing one episode-id space (the bundle's mixes).
# There is NO graft stage: LIBERO-plus ships all four cameras in one dataset, and
# add_features -> _copy_and_reindex_videos carries every meta.video_key across with a
# plain file copy, so the output keeps image/wrist_image for the policy AND the
# 1-mp4-per-episode packing.
#
# --latent_sequence_index IS THE SHARPEST TRAP IN THIS PIPELINE. It indexes the
# checkpoint's own future_frame_offsets, and a wrong value does not fail at config time —
# it dies at the first batch, or worse, silently exports the wrong tensor:
#     offsets [1,5,9]:  omitted -> [3,1,8] (nested, WRONG) | idx 0 -> [1,8] | idx 1 -> [1,8] OK
#     offsets [5]    :  omitted -> [1,8] OK                | idx 0 -> [8] WRONG | idx 1 -> IndexError
# So the flag is DERIVED from the checkpoint below, never hardcoded, and the on-disk
# shape is asserted afterwards. Assert the shape, not the flag.
#
# HOST MEMORY. This walks the ENTIRE 48,103-episode pool, which is 169,840 separate mp4
#   files, so lerobot's per-worker torchcodec decoder LRU applies here exactly as it does
#   in training -- every cache entry is a distinct file. At the default 100 entries that is
#   8 workers x 100 = 800 cached decoders, roughly 15 GiB of pure cache against the
#   122.1 GiB that `-c 20` grants (RAM = 6250 MB per requested CPU on ACC). CACHE_SIZE=20
#   takes it to ~160 entries / ~3 GiB. Cheap insurance on a 24 h job; two policy launches
#   were OOM-killed by this before it was understood.
#   Workers stay at 8: this job is export-bound, not loader-bound, and 8 workers is already
#   far under the 40-worker regime where the data_s cliff lives.
#   Check `sacct -j <id> -o MaxRSS` an hour in -- no log reports host RAM.
#
# WALL TIME -t 36:00:00, RAISED FROM 24. Video carry-over is `shutil.copy` per file
#   (fork dataset_tools.py:775), and this pool is 169,840 separate mp4s -- a
#   metadata-bound operation on GPFS with NO precedent here. The longest prior export
#   on this project was 12:52:58 (42764840) and those were PACKED datasets of a few
#   hundred files. The failure mode is expensive: this script `rm -rf`s OUTPUT_DIR
#   before writing, so hitting the wall loses the whole export AND leaves a partial
#   production stem that the refuse-guard below then blocks without FORCE=1.
#   Each export is also a full ~88 GB video copy -- gate + production x 2 views is
#   ~350 GB. Delete the GATE_* stems once the gate has passed.
#
# --episodes EXCLUDES THE FOUR CORRUPT KINOVA3 EPISODES (36094-36097). Export 44002297 died
#   after 3h14m with `RuntimeError: Could not infer dtype of NoneType`: those episodes carry
#   Arrow NULLs in observation.state / ee_state / joint_state / gripper_state, and
#   hf_transform_to_torch calls torch.tensor() on EVERY column of a fetched batch, not just
#   the one being read. The crash surfaced 5,073 rows early because 8 workers x
#   prefetch_factor=2 run that far ahead of the reported progress.
#   Filtering here does NOT renumber anything: `episodes` restricts only the dataloader
#   (label_lerobot_dataset.py:308), while the output is built from the unfiltered
#   source_dataset (:294, :427) and labels are scattered by ABSOLUTE index into an array
#   sized to the full pool (:324, :399). So all 48,103 episodes survive with pool indices
#   intact, and the corrupt four simply keep latent_labels.valid = 0 -- which every training
#   split already assumed, since lam_episodes.json and all four mixes subtract them.
#   It is passed via --config_path, NOT --episodes: the list is ~326 KB and Linux caps a
#   SINGLE argv entry at MAX_ARG_STRLEN = 128 KB (getconf ARG_MAX is the 6 MB total,
#   a different limit). `--episodes=$(cat ...)` dies with 'Argument list too long'.
#   Verified on the login node: --config_path composes with --policy.path overrides.
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 12:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J lpn2_label_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
RUN_SET=libero_plus_xemb_v1_n2_flowbmse
VIEW=flowbmse
: "${LAM_JOB:?Set LAM_JOB to the train_lam_${VIEW}.sh job id}"
CKPT=${CKPT:-100000}     # production = the final LAM checkpoint; STEPS=100000
GATE=${GATE:-0}
BATCH_SIZE=${BATCH_SIZE:-128}
CACHE_SIZE=${CACHE_SIZE:-20}     # LEROBOT_VIDEO_DECODER_CACHE_SIZE; see header. 20, not 100.
WORKERS=${WORKERS:-8}            # dataloader workers; see header before changing

ENV_DIR=/gpfs/projects/ehpc637/felix_minzenmay2/envs/rlfv2          # reused read-only
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH=/gpfs/scratch/ehpc637/oliver_hausdorfer
CODE_DIR=$WD/code
LEROBOT_CODE_DIR=$CODE_DIR/lerobot_fork_6ca5209c_20260626
LATENT_ACTIONS_DIR=$CODE_DIR/lerobot_latent_actions
POLICY_CODE_DIR=$CODE_DIR/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SLURM_LOG_DIR=$SCRATCH/runs_lerobot/outputs/slurm
EPISODES_JSON=$WD/sbatch/$RUN_SET/label_episodes.json   # pool minus CORRUPT_POOL_EPISODES

DATASET_REPO_ID=oliver/libero_plus_xemb_v1
DATASET_ROOT=$SCRATCH/cache/huggingface/lerobot/libero_plus_xemb_v1

matches=("$SCRATCH"/runs_lerobot/outputs/train/*/${LAM_JOB}_lpxemb_lam_${VIEW}_*)
RUN_DIR=${matches[0]}
CHECKPOINT_PATH="$RUN_DIR/checkpoints/$CKPT/pretrained_model"

# Gate runs write to a throwaway stem so they can never clobber the real labels that the
# policy mixes point at. The production stem is deterministic (no job id) because the
# bundle's mix YAMLs name it; provenance lives in export_manifest.json and runs.md.
if [ "$GATE" = "1" ]; then
  OUTPUT_STEM=GATE_${RUN_SET}_${LAM_JOB}_ckpt${CKPT}_labeled
else
  OUTPUT_STEM=${RUN_SET}_labeled
fi
OUTPUT_DIR="$SCRATCH/runs_lerobot/latent_labels/$OUTPUT_STEM"
OUTPUT_REPO_ID="oliver/$OUTPUT_STEM"

case "$OUTPUT_STEM" in
  *"${RUN_SET}"*) ;;
  *) echo "REFUSING: OUT_STEM lacks the run-set tag $RUN_SET" >&2; exit 1;;
esac
if [ "$GATE" != "1" ] && [ -d "$OUTPUT_DIR" ] && [ "${FORCE:-0}" != "1" ]; then
  echo "REFUSING: $OUTPUT_DIR exists and the bundle's mixes point at it. Re-exporting" >&2
  echo "  would rm -rf labels that queued/running policies read. Pass FORCE=1 only if" >&2
  echo "  you have confirmed no run-set consumer survives." >&2
  exit 1
fi

test -d "$CHECKPOINT_PATH"; test -f "$DATASET_ROOT/meta/info.json"
test -f "$EPISODES_JSON"; test -d "$LATENT_ACTIONS_DIR"; test -d "$POLICY_CODE_DIR/src"; test -d "$LEROBOT_CODE_DIR/src"

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$POLICY_CODE_DIR/src:$LEROBOT_CODE_DIR/src:$LATENT_ACTIONS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$SCRATCH/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH/cache/huggingface/lerobot"
export HF_DATASETS_CACHE="$SCRATCH/cache/huggingface/datasets/$SLURM_JOB_ID"
export TORCH_HOME="$SCRATCH/cache/torch"
export TMPDIR="$SCRATCH/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export LEROBOT_VIDEO_DECODER_CACHE_SIZE="$CACHE_SIZE"
mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
scontrol update JobId="$SLURM_JOB_ID" JobName="label_${VIEW}_ckpt${CKPT}" >/dev/null 2>&1 || true

VIDEO_KEYS='["observation.images.frontview_image"]'
echo "LABEL $VIEW ckpt=$CKPT gate=$GATE eps=$(python -c 'import json,sys;print(len(json.load(open(sys.argv[1]))))' "$EPISODES_JSON") <- $CHECKPOINT_PATH -> $OUTPUT_DIR"
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '| lam_plain ->', m.__file__)"

# --- FLOW_CKPT_CHECK: refuse a checkpoint from the wrong arm, before spending the export ---
# The export runs the IDM encoder only -- the flow decoder is never invoked and the ORIGINAL pool
# (no flow columns) is what gets read, exactly as run10b does on MimicGen. So this check is not
# about flow data being present; it is about identity. A LAM with use_flow_decoder=false is
# run3's teacher, and exporting it under the run13 stem would silently produce a duplicate of
# run3's labels that every downstream guard would wave through.
python - "$CHECKPOINT_PATH" <<'PYEOF'
import json, pathlib, sys
cfg = json.loads((pathlib.Path(sys.argv[1]) / "config.json").read_text())
assert cfg["type"] == "lam_plain", f"FLOW_CKPT_CHECK_FAIL policy type {cfg['type']!r}"
assert cfg.get("use_flow_decoder") is True, (
    "FLOW_CKPT_CHECK_FAIL this checkpoint has use_flow_decoder=false -- it is run3's teacher (or "
    "a gate-off run), not run13's. Exporting it under the flowbmse stem would produce a duplicate "
    "of run3's labels.")
assert cfg.get("flow_loss_shape") == "bounded_mse", (
    f"FLOW_CKPT_CHECK_FAIL flow_loss_shape={cfg.get('flow_loss_shape')!r} -- expected bounded_mse. "
    "A smooth_l1 checkpoint is the objective the 2026-09-02 investigation refuted; there is no "
    "LIBERO-plus arm for it.")
assert abs(float(cfg.get("flow_clip_px", 0)) - 3.62) < 1e-9, (
    f"FLOW_CKPT_CHECK_FAIL flow_clip_px={cfg.get('flow_clip_px')!r}, expected 3.62")
assert cfg.get("camera_key") == "observation.images.frontview_image", (
    f"FLOW_CKPT_CHECK_FAIL camera_key={cfg.get('camera_key')!r}")
assert cfg.get("future_frame_offsets") in ([5], (5,)), (
    f"FLOW_CKPT_CHECK_FAIL offsets {cfg.get('future_frame_offsets')}")
assert cfg.get("quant_dim") == 8 and cfg.get("code_seq_len") == 1, "FLOW_CKPT_CHECK_FAIL latent geometry"
print(f"FLOW_CKPT_CHECK_OK use_flow_decoder=True shape={cfg.get('flow_loss_shape')} "
      f"clip={cfg.get('flow_clip_px')} norm_scale={cfg.get('flow_norm_scale')} "
      f"lambda={cfg.get('flow_decoder_weight')} camera={cfg.get('camera_key')} "
      f"latent=[{cfg.get('code_seq_len')}, {cfg.get('quant_dim')}]")
PYEOF

# --- derive --latent_sequence_index from the checkpoint itself ---
IDX_FLAG=$(python - "$CHECKPOINT_PATH" <<'PYEOF'
import json, pathlib, sys
cfg = json.loads((pathlib.Path(sys.argv[1]) / "config.json").read_text())
offsets = cfg.get("future_frame_offsets")
assert offsets, f"checkpoint declares no future_frame_offsets: {offsets}"
if len(offsets) == 1:
    print("", end="")           # single-offset LAM: the flag MUST be omitted
else:
    assert 5 in offsets, f"horizon 5 not in offsets {offsets}"
    print(f"--latent_sequence_index={offsets.index(5)}", end="")
PYEOF
)
echo "OFFSET_CHECK derived flag: '${IDX_FLAG:-<omitted>}'"


# --- build the draccus config carrying the episode list (see header) -------------
EXPORT_CFG="$TMPDIR/label_export_${VIEW}_${SLURM_JOB_ID}.json"
python - "$EPISODES_JSON" "$EXPORT_CFG" "$DATASET_REPO_ID" "$DATASET_ROOT" "$VIDEO_KEYS" \
        "$BATCH_SIZE" "$WORKERS" <<'PYEOF'
import json, sys
eps = json.loads(open(sys.argv[1]).read())
cfg = {
    "dataset_repo_id": sys.argv[3],
    "dataset_root": sys.argv[4],
    "episodes": eps,
    "video_keys_to_load": json.loads(sys.argv[5]),
    "feature_prefix": "latent_labels",
    "batch_size": int(sys.argv[6]),
    "num_workers": int(sys.argv[7]),
    "force": True,
}
open(sys.argv[2], "w").write(json.dumps(cfg) + "\n")
print(f"EXPORT_CFG_OK {len(eps)} episodes -> {sys.argv[2]}")
PYEOF

rm -rf "$OUTPUT_DIR"
python "$LATENT_ACTIONS_DIR/scripts/labeling/label_lerobot_dataset.py" \
  --config_path="$EXPORT_CFG" \
  --policy.path="$CHECKPOINT_PATH" \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --output_dir="$OUTPUT_DIR" \
  --output_repo_id="$OUTPUT_REPO_ID" \
  ${IDX_FLAG:+$IDX_FLAG} \
  --force=true

# --- SHAPE_CHECK: the only trustworthy proof that the index was right ---
python - "$OUTPUT_DIR" <<'PYEOF'
import json, pathlib, sys
info = json.loads((pathlib.Path(sys.argv[1]) / "meta" / "info.json").read_text())
lat = info["features"]["latent_labels.continuous_vector_latents"]["shape"]
val = info["features"]["latent_labels.valid"]["shape"]
print(f"SHAPE_CHECK continuous_vector_latents={lat} valid={val}")
assert list(lat) == [1, 8], f"SHAPE_CHECK_FAIL expected [1,8], got {lat}"
assert info["total_episodes"] == 48103, f"SHAPE_CHECK_FAIL {info['total_episodes']} != 48103 episodes"
for cam in ("image", "wrist_image", "frontview_image", "sideview_image"):
    assert f"observation.images.{cam}" in info["features"], f"labeled root lost camera {cam}"
for k in info["features"]:
    assert not k.startswith("flow_labels."), (
        f"SHAPE_CHECK_FAIL {k} travelled into the labeled root -- the export must read the\n"
        "ORIGINAL pool, not the flow twin; a labeled root carrying the flow column is 32 GB\n"
        "larger than every other arm's and no longer structurally comparable.")
print("SHAPE_CHECK_OK [1,8], 48,103 episodes, all 4 cameras, no flow columns carried across")
PYEOF

echo "LABEL_DONE_OK $VIEW ckpt$CKPT $(date -u +%FT%TZ)"
