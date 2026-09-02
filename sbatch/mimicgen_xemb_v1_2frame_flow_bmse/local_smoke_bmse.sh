#!/usr/bin/env bash
# Production-WIDTH local smoke for run10b's bounded_mse path.
#
# Mirrors calibrate_lambda_flow.sh's own invocation, single-process on the st-07 4090, against
# the REAL flow pool. Production geometry (dim 1024 / depth 8 / 256^2) comes from the config and
# is the point: the unit tests exercise a dim-32 toy, so the tanh-bounded head and the learned
# query stream have never run at production width under this objective.
#
# ⚠ batch_size is REDUCED (4, not the production 32/rank) purely to fit one 24 GB card. Width,
# depth, resolution, the objective and the target are all production. lambda_balanced is a ratio
# of gradient norms at the latent, so it is not a function of the lambda passed in.
set -uo pipefail

W=/home/admin_07/project_repos/lerobot_policy_lam_plain_flow/.claude/worktrees/bounded-mse
B=$W/sbatch/mimicgen_xemb_v1_2frame_flow_bmse
ENVD=/home/admin_07/miniconda3/envs/mg-latent
POOL=/home/admin_07/project_repos/vpro_mimicgen_eval/datasets/lerobot_pooled/mimicgen_allemb_frontside_flowraft32
OUT=/home/admin_07/.claude/jobs/cc5612ba/tmp/bmse_smoke_out

# lerobot refuses an EXISTING output dir when resume is false, so remove it and do NOT recreate.
rm -rf "$OUT"
export PYTHONPATH="$W/src"
export TOKENIZERS_PARALLELISM=false

"$ENVD/bin/python" -m lerobot.scripts.lerobot_train \
  --config_path="$B/mimicgen_lam_flow_train_config.json" \
  --policy.discover_packages_path=lerobot_policy_lam_plain \
  --policy.flow_diagnostics=true \
  --policy.flow_decoder_weight=1.0e-03 \
  --dataset.root="$POOL" \
  --dataset.repo_id=local/mimicgen_allemb_frontside_flowraft32 \
  --job_name=bmse_local_smoke --output_dir="$OUT" \
  --seed=1000 --steps=60 --batch_size=4 --num_workers=4 \
  --save_checkpoint=false --log_freq=50 \
  --wandb.enable=false
echo "SMOKE_EXIT=$?"
