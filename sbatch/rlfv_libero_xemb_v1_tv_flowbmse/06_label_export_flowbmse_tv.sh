#!/bin/bash
# === plain-LIBERO run14-lib — STAGE 6: latent-label export for the flow teacher ===
#
# Derived from the reference arm's label_export_tv.sh (rlfv_libero_xemb_v1_tv), which is itself
# Oliver's copy of Felix's label_export_lam_sv_rlfv2_20260824.sh. Recipe unchanged. This and
# stage 5 are the ONLY two stages this baseline replaces; everything downstream is the reference
# arm's own code.
#
# FOUR DELTAS vs label_export_tv.sh, and nothing else:
#   1. TEACHER is lam1o5_flowbmse (sideview, idx0 -- same view and same index as lam1o5_side).
#   2. POLICY_CODE_DIR is the FLOW snapshot, not the learned 0da75e5e one. Required, not
#      cosmetic: the checkpoint's config.json carries the 7 flow keys, and only the flow package
#      has those dataclass fields. The non-flow snapshot would reject or silently drop them.
#      ⚠ This does NOT change what is exported. The export runs the IDM encoder only -- the flow
#      decoder is never invoked, and the ORIGINAL (non-flow) pool is what gets read, exactly as
#      run10b and run13 do. The flow head's 134.5 M params are decoder-side and are discarded
#      here, which is why everything after this stage stays byte-comparable to the reference.
#   3. A FLOW_CKPT_CHECK that refuses a checkpoint from the wrong arm before spending ~2h51m.
#   4. A LABELER_MD5 guard, and an assert that no flow_labels.* column travelled into the
#      labeled root. ⚠ The LABELER_MD5 lesson is a real one: on the MimicGen arm this constant
#      was inherited from a donor and pinned the WRONG FILE, which would have killed the stage
#      AFTER the teacher had already run.
#
# The export labels the WHOLE 31,658-episode pool (no episode filter) so the labeled dataset's
# episode indices stay equal to the allemb pooled IDs, which the policy mix's per-source episode
# lists rely on. That is inherited from the reference arm and must not change.
#
#SBATCH -A ehpc637
#SBATCH -q acc_ehpc
#SBATCH -t 48:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH -J libtv_label_flowbmse
#SBATCH -o /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.out
#SBATCH -e /gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/slurm/%j_%x.err

set -euo pipefail
: "${TEACHER:?Set TEACHER to lam1o5_flowbmse}"
CKPT=${CKPT:-070000}
LAM_JOB_OVERRIDE=${LAM_JOB_OVERRIDE:-}
RUN_DIR_OVERRIDE=${RUN_DIR_OVERRIDE:-}
OUTPUT_RUN_TAG=${OUTPUT_RUN_TAG:-}
case "$TEACHER" in
  # offsets [5] -> the +5 latent is sequence index 0 (matches the reference export 45408559,
  # stored shape [8]). VIDEO_KEYS must equal the teacher's camera_keys: a 1-view model must
  # never be fed another view.
  lam1o5_flowbmse) IDX=0; VIDEO_KEYS='["observation.images.sideview_image"]';;
  *) echo "bad TEACHER=$TEACHER" >&2; exit 2;;
esac
: "${LAM_JOB_OVERRIDE:?Set LAM_JOB_OVERRIDE to the stage-5 job id}"; LAM_JOB=$LAM_JOB_OVERRIDE

FELIX_ROOT=/gpfs/projects/ehpc637/felix_minzenmay2   # READ-ONLY: envs, code, dataset
WD=/gpfs/projects/ehpc637/oliver_hausdoerfer
SCRATCH_ROOT=/gpfs/scratch/ehpc637/oliver_hausdorfer
ENV_DIR=$FELIX_ROOT/envs/rlfv2
LEROBOT_CODE_DIR=$FELIX_ROOT/code/lerobot_fork_6ca5209c_20260626   # Felix's, as the reference arm
LATENT_ACTIONS_DIR=$WD/code/lerobot_latent_actions   # Felix's label_lerobot_dataset.py is 0600;
                                                     # Oliver's copy is md5-identical
EXPECT_LABELER_MD5=f3a4d7d7171dc701047e48b8cddb2afa
# ⚠ the FLOW snapshot -- see delta 2 in the header
POLICY_CODE_DIR=$WD/code/lerobot_policy_lam_plain_flow_3da8dc0_20260902
SLURM_LOG_DIR=$SCRATCH_ROOT/runs_lerobot/outputs/slurm

if [[ -n "$RUN_DIR_OVERRIDE" ]]; then
  RUN_DIR=$RUN_DIR_OVERRIDE
else
  matches=("$SCRATCH_ROOT"/runs_lerobot/outputs/train/*/${LAM_JOB}_rlfvxemb_${TEACHER}_learned_70k*)
  RUN_DIR=${matches[0]}
fi
CHECKPOINT_PATH="$RUN_DIR/checkpoints/$CKPT/pretrained_model"

DATASET_REPO_ID=libero_allemb_four_cam/full_with_failures
DATASET_ROOT="$FELIX_ROOT/runs_root/cache/huggingface/lerobot/$DATASET_REPO_ID"   # read-only pool
if [[ -z "$OUTPUT_RUN_TAG" ]]; then
  OUTPUT_RUN_TAG=${TEACHER}_${LAM_JOB}
fi
OUTPUT_STEM=libero_allemb_fourcam_fullfail_${OUTPUT_RUN_TAG}_ckpt${CKPT}_idx${IDX}_labeled
OUTPUT_DIR="$SCRATCH_ROOT/runs_lerobot/latent_labels/$OUTPUT_STEM"
OUTPUT_REPO_ID="oliver_hausdoerfer/$OUTPUT_STEM"

test -d "$CHECKPOINT_PATH"
test -f "$DATASET_ROOT/meta/info.json"
test -d "$LATENT_ACTIONS_DIR"; test -d "$POLICY_CODE_DIR/src"; test -d "$LEROBOT_CODE_DIR/src"

module load ffmpeg/7.0.1-gcc
export PATH="$ENV_DIR/bin:$PATH"
export PYTHONPATH="$POLICY_CODE_DIR/src:$LEROBOT_CODE_DIR/src:$LATENT_ACTIONS_DIR${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="/apps/ACC/GCC/15.2.0_nvptx-tools/lib64:$ENV_DIR/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="$SCRATCH_ROOT/cache/huggingface"
export HF_HUB_CACHE="$SCRATCH_ROOT/cache/huggingface/hub"
export HF_LEROBOT_HOME="$SCRATCH_ROOT/cache/huggingface/lerobot"   # writable: the labeler also
                                                                   # drops a stub under it
export HF_DATASETS_CACHE="$SCRATCH_ROOT/cache/huggingface/datasets/$SLURM_JOB_ID"
export TORCH_HOME="$SCRATCH_ROOT/cache/torch"
export TMPDIR="$SCRATCH_ROOT/tmp"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export PYTHONUNBUFFERED=1
mkdir -p "$SLURM_LOG_DIR" "$HF_DATASETS_CACHE" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
rm -rf "$OUTPUT_DIR"
scontrol update JobId="$SLURM_JOB_ID" JobName="label_${TEACHER}_ckpt${CKPT}" >/dev/null 2>&1 || true

echo "LABEL $TEACHER (pooled allemb)  ckpt=$CKPT  video_keys=$VIDEO_KEYS"
echo "  ckpt_path=$CHECKPOINT_PATH"
echo "  -> $OUTPUT_DIR"

# --- LABELER_MD5: a guard is only as good as the constant in it, and a constant inherited from
# a donor arm is a claim about a file you have not looked at.
GOT_LABELER=$(md5sum "$LATENT_ACTIONS_DIR/scripts/labeling/label_lerobot_dataset.py" | awk '{print $1}')
if [ "$GOT_LABELER" != "$EXPECT_LABELER_MD5" ]; then
  echo "LABELER_MD5_FAIL $GOT_LABELER != $EXPECT_LABELER_MD5 -- this is not the labeler the"
  echo "  reference export 45408559 ran, so the two exports would not be comparable."
  exit 1
fi
echo "LABELER_MD5_CHECK_OK $GOT_LABELER"

# --- FLOW_CKPT_CHECK: refuse a checkpoint from the wrong arm, before spending ~2h51m ----------
# Not about flow data being present -- the export reads the ORIGINAL pool and never invokes the
# flow decoder. It is about IDENTITY: a LAM with use_flow_decoder=false is the reference teacher,
# and exporting it under the flowbmse stem would silently produce a duplicate of the reference's
# labels that every downstream guard would wave through.
python - "$CHECKPOINT_PATH" "$VIDEO_KEYS" <<'PYEOF'
import json, pathlib, sys
cfg = json.loads((pathlib.Path(sys.argv[1]) / "config.json").read_text())
want = json.loads(sys.argv[2])
assert cfg["type"] == "lam_plain", f"FLOW_CKPT_CHECK_FAIL policy type {cfg['type']!r}"
assert cfg.get("use_flow_decoder") is True, (
    "FLOW_CKPT_CHECK_FAIL this checkpoint has use_flow_decoder=false -- it is the reference "
    "teacher (or a gate-off run), not run14-lib's. Exporting it under the flowbmse stem would "
    "produce a duplicate of the reference's labels.")
assert cfg.get("flow_loss_shape") == "bounded_mse", (
    f"FLOW_CKPT_CHECK_FAIL flow_loss_shape={cfg.get('flow_loss_shape')!r} -- expected bounded_mse.")
assert abs(float(cfg.get("flow_clip_px", 0)) - 3.62) < 1e-9, (
    f"FLOW_CKPT_CHECK_FAIL flow_clip_px={cfg.get('flow_clip_px')!r}, expected 3.62")
assert cfg.get("flow_decoder_conditioning") == "latent_only", (
    f"FLOW_CKPT_CHECK_FAIL conditioning={cfg.get('flow_decoder_conditioning')!r}")
assert cfg.get("future_frame_offsets") in ([5], (5,)), (
    f"FLOW_CKPT_CHECK_FAIL offsets {cfg.get('future_frame_offsets')}")
assert cfg.get("quant_dim") == 8 and cfg.get("code_seq_len") == 1, "FLOW_CKPT_CHECK_FAIL latent geometry"
# VIEW_KEYS_OK: the checkpoint's cameras must equal what we feed the export (the reference
# arm's own guard, kept verbatim in spirit).
assert cfg["camera_keys"] == want, f"VIEW_MISMATCH ckpt camera_keys={cfg['camera_keys']} vs export {want}"
print("VIEW_KEYS_OK", want, "dual_view_augmentation=", cfg.get("dual_view_augmentation"))
print(f"FLOW_CKPT_CHECK_OK use_flow_decoder=True shape={cfg.get('flow_loss_shape')} "
      f"clip={cfg.get('flow_clip_px')} norm_scale={cfg.get('flow_norm_scale')} "
      f"lambda={cfg.get('flow_decoder_weight')} camera={cfg.get('camera_key')} "
      f"latent=[{cfg.get('code_seq_len')}, {cfg.get('quant_dim')}]")
PYEOF
python -c "import lerobot, lerobot_policy_lam_plain as m; print('lerobot', lerobot.__version__, '->', lerobot.__file__, '| lam_plain ->', m.__file__)"

python "$LATENT_ACTIONS_DIR/scripts/labeling/label_lerobot_dataset.py" \
  --policy.path="$CHECKPOINT_PATH" \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --dataset_repo_id="$DATASET_REPO_ID" \
  --dataset_root="$DATASET_ROOT" \
  --output_dir="$OUTPUT_DIR" \
  --output_repo_id="$OUTPUT_REPO_ID" \
  --feature_prefix=latent_labels \
  --batch_size=64 \
  --num_workers=8 \
  --video_keys_to_load="$VIDEO_KEYS" \
  --latent_sequence_index=$IDX \
  --force=true

python - "$OUTPUT_DIR" <<'PYEOF'
import json, sys
info = json.load(open(f"{sys.argv[1]}/meta/info.json"))
shape = info["features"]["latent_labels.continuous_vector_latents"]["shape"]
assert shape == [8], f"LATENT_SHAPE_FAIL {shape} != [8] (reference export 45408559 is [8])"
assert info["total_episodes"] == 31658, info["total_episodes"]
# The flow columns live only in the TWIN pool the teacher trained on. If any reached the labeled
# root, the export read the wrong dataset and the policy stage would see a column the reference
# arm's policy never saw.
stray = [k for k in info["features"] if k.startswith("flow_labels.")]
assert not stray, f"FLOW_LEAK_FAIL flow columns in the labeled root: {stray}"
cams = sorted(k for k in info["features"] if k.startswith("observation.images."))
print("LATENT_SHAPE_OK", shape, "episodes", info["total_episodes"], "| no flow columns |", cams)
PYEOF
mkdir -p "$(dirname "$HF_LEROBOT_HOME/$OUTPUT_REPO_ID")" && ln -sfn "$OUTPUT_DIR" "$HF_LEROBOT_HOME/$OUTPUT_REPO_ID"   # policy --dataset.repo_id resolves via HF_LEROBOT_HOME
test -f "$HF_LEROBOT_HOME/$OUTPUT_REPO_ID/meta/info.json" && echo "HF_STUB_OK $HF_LEROBOT_HOME/$OUTPUT_REPO_ID" || echo "HF_STUB_MISSING $HF_LEROBOT_HOME/$OUTPUT_REPO_ID (policy --dataset.repo_id resolution will fail)"
echo "LABEL_DONE_OK $TEACHER $(date -u +%FT%TZ)"
