#!/usr/bin/env python3
"""Build the SV policy5 mix from Felix's verified t71 withvideo mix (2026-09-02).

Usage:  python make_tv_mixes.py <TEACHER> <LAM_FULL_JOB_ID>      (rlfv2 python: needs pyyaml)
FLOW-BASELINE copy 2026-09-05 (lam1o5_flowbmse, run14-lib). The mix is view- and
teacher-independent: it only repoints the 4 sources at whichever labeled export it is
given, which is why the flow arm needs no mix change of its own.

Derived from make_lam1o5_lib90t47_mixes.py. Base = rlfv_libero_xemb_v1__policy5__lam1o5_lib90t71.pooled.yaml
(the 3-embodiment dual-view "ours" mix behind policy 44161096). The ONLY changes: every source's
root: and repo_id: are repointed at Oliver's lam1o5_sv idx0 labeled export, and _note. Episode
lists, weights, supervision flags, mixed_source_block_size are asserted identical.
"""
import copy, hashlib, os, sys
import yaml

SB = "/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_sv"
TV = "/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv_flowbmse"
BASE = f"{SB}/felix_src_20260902/rlfv_libero_xemb_v1__policy5__lam1o5_lib90t71.pooled.yaml"
LABELS = "/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/latent_labels"
OLD_STEM = "libero_allemb_fourcam_fullfail_lam1o5_lib90t71_44161039_ckpt070000_idx0_labeled"

teacher, job = sys.argv[1], sys.argv[2]; assert teacher == "lam1o5_flowbmse", teacher; assert job.isdigit(), job
new_stem = f"libero_allemb_fourcam_fullfail_{teacher}_{job}_ckpt070000_idx0_labeled"

base = yaml.safe_load(open(BASE))
mix = copy.deepcopy(base)
for s in mix["sources"]:
    assert s["root"].endswith(OLD_STEM) and s["repo_id"] == f"felix_minzenmay2/{OLD_STEM}", s["name"]
    s["root"] = f"{LABELS}/{new_stem}"
    s["repo_id"] = f"oliver_hausdoerfer/{new_stem}"
mix["_note"] = (f"TEACHER-VARIANT arm 2026-09-04: derived from rlfv_libero_xemb_v1__policy5__lam1o5_lib90t71.pooled.yaml "
                f"(policy 44161096 reference) - all 4 sources repointed at the {teacher} teacher (job {job}, offsets [5], idx0) "
                f"labeled export under Oliver's scratch. Everything else identical.")

# assert: nothing but root/repo_id/_note changed
def strip(m):
    m = copy.deepcopy(m); m.pop("_note", None)
    for s in m["sources"]: s.pop("root"); s.pop("repo_id")
    return m
assert strip(base) == strip(mix), "unexpected diff beyond root/repo_id/_note"
assert [s["name"] for s in mix["sources"]] == ["franka_evaluated_budget", "franka_libero90_filtered", "iiwa_success", "kinova3_success"]
assert len({s["root"] for s in mix["sources"]}) == 1

out = f"{TV}/rlfv_libero_xemb_v1__policy5__{teacher}.pooled.yaml"
with open(out, "w") as f:
    yaml.safe_dump(mix, f, sort_keys=False, width=100)
print(f"wrote {os.path.basename(out)} -> {LABELS}/{new_stem}  sha256={hashlib.sha256(open(out,'rb').read()).hexdigest()[:16]}")
print("MIX_OK")
