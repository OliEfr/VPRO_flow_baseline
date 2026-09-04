"""Derive verify_flow_artifact_lp.py from the MimicGen verifier by explicit, asserted patches.

Fail-closed: every replacement must apply exactly once, so a silent no-op (the failure mode that
would leave a MimicGen constant in a LIBERO-plus verifier) is impossible. The diff this produces
is the audit trail -- run `diff` against the source to see the whole delta.
"""
import hashlib
import pathlib

SRC = pathlib.Path("/home/admin_07/project_repos/vpro_mimicgen_eval/conversion/verify_flow_artifact.py")
DST = pathlib.Path(
    "/home/admin_07/project_repos/lerobot_policy_lam_plain_flow/.claude/worktrees/bounded-mse"
    "/sbatch/libero_plus_xemb_v1_n2_flowbmse/artifact/verify_flow_artifact_lp.py"
)

text = SRC.read_text()
src_md5 = hashlib.md5(text.encode()).hexdigest()

PATCHES = [
    # --- 1. provenance header -----------------------------------------------------------------
    (
        'Run in env `mg-latent`.\n"""',
        '''Run in env `mg-latent`.

=== LIBERO-plus FORK (run13, 2026-09-04) =====================================================
Derived from vpro_mimicgen_eval/conversion/verify_flow_artifact.py (md5 __SRC_MD5__) by
sbatch/libero_plus_xemb_v1_n2_flowbmse/artifact/patch_verifier.py, which asserts every
replacement applies exactly once. The MimicGen original is NOT edited, so that artifact stays
reproducible from an unmodified source. Four deltas, and nothing else:

  1. CAM -> observation.images.frontview_image   (LIBERO-plus suffixes its camera keys; the
     MimicGen pool does not, and this is the constant a careless port gets wrong)
  2. the RAFT weights path honours $TORCH_HOME   (on the cluster $HOME has no torch cache; the
     weights are staged on scratch)
  3. --check-pool proves video identity by INODE first, md5 second (this pool's twin hardlinks
     its 169,840 videos instead of byte-copying them: 87 GB of video that md5 would read twice)
  4. cosmetic throwaway repo_ids

Everything else -- the row/valid-row identities, the tail-zero check, the magnitude band, the
bit-exact determinism re-run, the dataloader alignment check, the manifest schema -- is the
MimicGen logic unchanged, on purpose: the two artifacts must be verified the same way for the
two arms to be comparable.
"""''',
    ),
    # --- 2. the camera key --------------------------------------------------------------------
    (
        'CAM = "observation.images.frontview"',
        '# LIBERO-plus camera keys carry an _image suffix; MimicGen\'s do not.\n'
        'CAM = "observation.images.frontview_image"',
    ),
    # --- 3. TORCH_HOME-aware weights path -----------------------------------------------------
    (
        '        weights = Path.home() / ".cache/torch/hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"',
        '        # $TORCH_HOME on the cluster ($HOME there has no torch cache and the compute\n'
        '        # nodes are offline, so the weights are staged on scratch).\n'
        '        torch_home = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache/torch")))\n'
        '        weights = torch_home / "hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"',
    ),
    # --- 4. os import for the above -----------------------------------------------------------
    (
        "import argparse\nimport hashlib\nimport json\n",
        "import argparse\nimport hashlib\nimport json\nimport os\n",
    ),
    # --- 5. inode-first video identity --------------------------------------------------------
    (
        '''    for a, b in zip(src_vids, out_vids, strict=True):
        assert a.relative_to(pool_root) == b.relative_to(flow_pool)
        assert md5_file(a) == md5_file(b), f"VIDEO_MD5_FAIL {a.name}"
    print(f"VIDEOS_BYTE_IDENTICAL {len(src_vids)} files")''',
        '''    # The twin HARDLINKS its videos rather than byte-copying them, so identity is provable by
    # (device, inode) -- strictly stronger than an md5 match, and it does not read 174 GB. Any
    # file that is NOT a shared inode falls back to md5, so a mixed pool still gets checked.
    n_link = n_md5 = 0
    for a, b in zip(src_vids, out_vids, strict=True):
        assert a.relative_to(pool_root) == b.relative_to(flow_pool)
        sa, sb = a.stat(), b.stat()
        if (sa.st_dev, sa.st_ino) == (sb.st_dev, sb.st_ino):
            n_link += 1
            continue
        assert md5_file(a) == md5_file(b), f"VIDEO_MD5_FAIL {a.name}"
        n_md5 += 1
    print(f"VIDEOS_IDENTICAL {len(src_vids)} files ({n_link} shared inodes, {n_md5} md5-verified)")''',
    ),
    # --- 6. cosmetic repo_ids -----------------------------------------------------------------
    ('repo_id="local/frontside"', 'repo_id="local/libero_plus_xemb_v1"'),
    ('repo_id="local/flow_pool"', 'repo_id="local/libero_plus_flowraft32"'),
]

for old, new in PATCHES:
    n = text.count(old)
    assert n == 1, f"PATCH_FAIL {n} occurrences of:\n{old[:120]}"
    text = text.replace(old, new.replace("__SRC_MD5__", src_md5))

# No MimicGen *constant* may survive in the fork. ("mimicgen" as a word is expected -- the
# provenance header cites the source file by path.)
for banned in ('observation.images.frontview"', "10700", "3173061"):
    assert banned not in text, f"RESIDUE_FAIL {banned!r} still present"
assert text.count('CAM = "observation.images.frontview_image"') == 1, "CAM_FAIL not one definition"

DST.write_text(text)
print("source md5      ", src_md5)
print("wrote           ", DST)
print("fork md5        ", hashlib.md5(text.encode()).hexdigest())
print("PATCH_OK", len(PATCHES), "patches applied, each exactly once")
