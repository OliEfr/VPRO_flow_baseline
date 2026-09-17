"""Derive verify_flow_artifact_lib.py from the MimicGen verifier by explicit, asserted patches.

Same discipline, same source, same five deltas as the LIBERO-plus fork
(artifact/patch_verifier.py in sbatch/libero_plus_xemb_v1_n2_flowbmse) -- only the camera key
and the throwaway repo_ids differ. Fail-closed: every replacement must apply exactly once, so a
silent no-op (the failure mode that would leave a MimicGen or a LIBERO-plus constant in a plain
LIBERO verifier) is impossible.

Deriving from the SAME MimicGen source as the LIBERO-plus fork -- rather than from that fork --
is deliberate: it keeps the three verifiers siblings of one original instead of a chain of
copies, so `diff verify_flow_artifact_lp.py verify_flow_artifact_lib.py` is exactly the
benchmark delta and nothing else.
"""
import hashlib
import pathlib

SRC = pathlib.Path("/home/admin_07/project_repos/vpro_mimicgen_eval/conversion/verify_flow_artifact.py")
DST = pathlib.Path(__file__).with_name("verify_flow_artifact_lib.py")

text = SRC.read_text()
src_md5 = hashlib.md5(text.encode()).hexdigest()
assert src_md5 == "7c2748b0cebabdd088015641b30e9b0b", (
    f"SOURCE_FAIL {src_md5} -- the MimicGen verifier changed since the LIBERO-plus fork was cut; "
    f"re-read it before deriving a third fork from it")

PATCHES = [
    # --- 1. provenance header -----------------------------------------------------------------
    (
        'Run in env `mg-latent`.\n"""',
        '''Run in env `mg-latent`.

=== PLAIN-LIBERO FORK (run14-lib, 2026-09-05) ================================================
Derived from vpro_mimicgen_eval/conversion/verify_flow_artifact.py (md5 __SRC_MD5__) by
sbatch/rlfv_libero_xemb_v1_tv_flowbmse/artifact/patch_verifier_lib.py, which asserts every
replacement applies exactly once. The MimicGen original is NOT edited, so that artifact stays
reproducible from an unmodified source. Five deltas, and nothing else:

  1. CAM -> observation.images.sideview_image   (the reference arm this baseline is compared
     against, lam1o5_side / LAM 45408556, is SIDEVIEW-only. Both other benchmarks use a
     frontview key, so this is the constant a careless port gets wrong -- and a stale LIBERO
     camera literal has already cost this project 5 h of queue once.)
  2. the RAFT weights path honours $TORCH_HOME   (on the cluster $HOME has no torch cache; the
     weights are staged on scratch)
  3. --check-pool proves video identity by INODE first, md5 second. On this pool the twin
     SYMLINKS its videos: the source pool lives on /gpfs/projects (Felix's read-only tree) and
     the twin on /gpfs/scratch, which are separate filesystems, so the hardlinks the
     LIBERO-plus twin uses are impossible here. `Path.stat()` follows symlinks, so a symlinked
     video reports the source's (st_dev, st_ino) and this check passes unchanged -- it proves
     the twin reads the very bytes the reference teacher trained on.
  4. os import for (2)
  5. cosmetic throwaway repo_ids

Everything else -- the row/valid-row identities, the tail-zero check, the magnitude band, the
bit-exact determinism re-run, the dataloader alignment check, the manifest schema -- is the
MimicGen logic unchanged, on purpose: the three artifacts must be verified the same way for the
three arms to be comparable.
"""''',
    ),
    # --- 2. the camera key --------------------------------------------------------------------
    (
        'CAM = "observation.images.frontview"',
        '# The plain-LIBERO reference arm (lam1o5_side) is SIDEVIEW-only, and LIBERO camera keys\n'
        '# carry an _image suffix; the MimicGen pool has neither property.\n'
        'CAM = "observation.images.sideview_image"',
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
        '''    # The twin SYMLINKS its videos rather than byte-copying them (source on /gpfs/projects,
    # twin on /gpfs/scratch -- separate filesystems, so hardlinks are impossible), so identity
    # is provable by (device, inode): Path.stat() follows symlinks and reports the SOURCE's
    # inode. That is strictly stronger than an md5 match and it does not read 55 GB of video.
    # Any file that is NOT a shared inode -- e.g. a COPY_VIDEOS=1 twin -- falls back to md5, so
    # a mixed pool still gets checked.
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
    ('repo_id="local/frontside"', 'repo_id="local/libero_allemb_fourcam_fullfail"'),
    ('repo_id="local/flow_pool"', 'repo_id="local/libero_allemb_fourcam_flowraft32"'),
]

for old, new in PATCHES:
    n = text.count(old)
    assert n == 1, f"PATCH_FAIL {n} occurrences of:\n{old[:120]}"
    text = text.replace(old, new.replace("__SRC_MD5__", src_md5))

# No MimicGen *constant*, and no LIBERO-plus constant, may survive in the fork. ("mimicgen" as a
# word is expected -- the provenance header cites the source file by path.)
for banned in ('observation.images.frontview"', 'observation.images.frontview_image',
               "10700", "3173061", "48103", "7470370"):
    assert banned not in text, f"RESIDUE_FAIL {banned!r} still present"
assert text.count('CAM = "observation.images.sideview_image"') == 1, "CAM_FAIL not one definition"

DST.write_text(text)
print("source md5      ", src_md5)
print("wrote           ", DST)
print("fork md5        ", hashlib.md5(text.encode()).hexdigest())
print("PATCH_OK", len(PATCHES), "patches applied, each exactly once")
