#!/usr/bin/env python3
"""Register a trained TV policy in rollout_worker_tv.sh. Usage: python register_tv_policy.py <TEACHER> <POLICY_FULL_JOB_ID>
Finds the run dir, asserts checkpoints/070000/pretrained_model/model.safetensors, inserts a case block above the marker.
Idempotent: refuses if the job id is already registered."""
import glob, os, re, shutil, sys
TV = "/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse"
W = f"{TV}/rollout_worker_tv.sh"
teacher, job = sys.argv[1], sys.argv[2]; assert teacher == "lam1o5_flowbmse", teacher; assert job.isdigit(), job
runs = glob.glob(f"/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/outputs/train/*/{job}_rlfvxemb_{teacher}_policy5_latent_smolvla_state_never_full_1gpu_withvideo_{teacher}_h5_legacy_lr2e4_70k*")
assert len(runs) == 1, runs
run_dir = runs[0]
assert os.path.isfile(f"{run_dir}/checkpoints/070000/pretrained_model/model.safetensors"), "ckpt 070000 missing"
text = open(W).read()
assert re.search(rf"^  {job}\)$", text, re.M) is None, "already registered"
marker = "  # __TV_REGISTRY_MARKER__\n"; assert text.count(marker) == 1
block = f"  {job})\n    POLICY_SHORT=withvideo_{teacher}_policy5\n    RUN_DIR={run_dir}\n    ;;\n"
shutil.copy2(W, f"{W}.bak_before_{job}")
open(W, "w").write(text.replace(marker, block + marker))
print(f"registered POLICY_ID={job} ({teacher}) -> {run_dir}\nREGISTER_OK")
