"""Derive assemble_flow_pool_lib.py from the LIBERO-plus assembler by explicit, asserted patches.

Fail-closed: every replacement must apply exactly once. The LIBERO-plus original is NOT edited,
so run13's twin stays reproducible from an unmodified source.

WHY THIS FORK EXISTS AT ALL -- one delta, and it is forced by the filesystem layout:

  The LIBERO-plus twin HARDLINKS its videos. Here that is impossible. The source pool is
  /gpfs/projects/ehpc637/felix_minzenmay2/... (Felix's read-only tree, fsid ef0009700000008) and
  the twin must live on /gpfs/scratch/ehpc637/oliver_hausdorfer/... (fsid ef0009600000002).
  Separate filesystems: os.link() raises EXDEV.

  The LP assembler already CATCHES that OSError and silently falls back to shutil.copy. That is
  the right default for an unknown pool and the wrong one here: it would quietly materialise
  55 GB of duplicated video on a group scratch that is 90% full, and it would do so without
  anyone deciding to. So this fork makes the link mode EXPLICIT and adds symlinking.

  Symlinks are the right answer for this pool specifically:
    - 328 mp4 files (LIBERO-plus has 169,840), so there is no link-count concern;
    - Path.stat() follows symlinks, so the verifier's inode-first VIDEOS_IDENTICAL check passes
      unchanged and proves the twin reads the SAME BYTES the reference teacher (LAM 45408556)
      trained on -- which is the property that makes this a one-lever comparison;
    - the twin already depends on Felix's tree being present, because the reference arm trains
      and exports directly out of it. Symlinking adds no new dependency, only a visible one.

  COPY_VIDEOS=1 remains available as the fallback if symlinks ever misbehave under torchcodec.
"""
import hashlib
import pathlib

SRC = pathlib.Path(__file__).resolve().parents[2] / "libero_plus_xemb_v1_n2_flowbmse/artifact/assemble_flow_pool_lp.py"
DST = pathlib.Path(__file__).with_name("assemble_flow_pool_lib.py")

text = SRC.read_text()
src_md5 = hashlib.md5(text.encode()).hexdigest()

PATCHES = [
    # --- 1. provenance + the video-mode rationale in the module docstring ----------------------
    (
        """WHY THIS EXISTS INSTEAD OF conversion/make_flow_pool.py, which built the MimicGen twin.""",
        """=== PLAIN-LIBERO FORK (run14-lib, 2026-09-05) ================================================
Derived from sbatch/libero_plus_xemb_v1_n2_flowbmse/artifact/assemble_flow_pool_lp.py
(md5 __SRC_MD5__) by patch_assembler_lib.py. ONE delta: the video link mode is explicit and
symlinking is added, because the source pool (/gpfs/projects, Felix's read-only tree) and the
twin (/gpfs/scratch) are separate filesystems, so os.link() raises EXDEV. The LP script catches
that and falls back to copying -- correct as a generic default, but here it would silently
materialise 55 GB on a 90%-full scratch. See patch_assembler_lib.py's header for the full
reasoning. Everything else -- the pyarrow zero-copy column append, the schema, the stats pass,
the resume logic, every assert -- is unchanged, so the three twins are built the same way.

WHY THE LP SCRIPT EXISTS INSTEAD OF conversion/make_flow_pool.py, which built the MimicGen twin.""",
    ),
    # --- 2. the videos line in the layout block -----------------------------------------------
    (
        '    <out-dir>/videos/**.mp4       HARDLINKS to the source pool (no copy)',
        '    <out-dir>/videos/**.mp4       SYMLINKS to the source pool (no copy; cross-filesystem)',
    ),
    # --- 3. explicit link mode on the CLI -----------------------------------------------------
    (
        '    p.add_argument("--copy-videos", action="store_true", help="byte-copy instead of hardlinking")',
        '    p.add_argument("--copy-videos", action="store_true", help="byte-copy the videos")\n'
        '    p.add_argument("--symlink-videos", action="store_true",\n'
        '                   help="symlink the videos (required when source and twin are on different "\n'
        '                        "filesystems, which is the case for this pool)")',
    ),
    # --- 4. the link function itself ----------------------------------------------------------
    (
        '''def link_videos(pool_root: Path, out_dir: Path, copy: bool) -> tuple[int, int]:
    n_new = n_have = 0
    src_root = pool_root / "videos"
    for src in sorted(src_root.rglob("*.mp4")):
        dst = out_dir / "videos" / src.relative_to(src_root)
        if dst.exists():
            n_have += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if copy:
            shutil.copy(src, dst)
        else:
            try:
                os.link(src, dst)
            except OSError:  # different filesystem -- fall back rather than fail the run
                shutil.copy(src, dst)
        n_new += 1
    return n_new, n_have''',
        '''def link_videos(pool_root: Path, out_dir: Path, mode: str) -> tuple[int, int]:
    """mode in {"symlink", "hardlink", "copy"}. Unlike the LP original there is NO silent
    fallback: a mode that cannot be honoured raises. A twin whose videos were copied when the
    operator asked for links is not wrong, but it is 55 GB of scratch nobody chose to spend, and
    it turns the verifier's inode proof into a 55 GB md5 read."""
    assert mode in ("symlink", "hardlink", "copy"), f"BAD_MODE {mode}"
    n_new = n_have = 0
    src_root = pool_root / "videos"
    for src in sorted(src_root.rglob("*.mp4")):
        dst = out_dir / "videos" / src.relative_to(src_root)
        # is_symlink() as well as exists(): a BROKEN symlink reports exists() False but still
        # occupies the name, and os.symlink would then raise FileExistsError mid-run.
        if dst.exists() or dst.is_symlink():
            assert dst.exists(), f"BROKEN_LINK {dst} -> {os.readlink(dst)}"
            n_have += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if mode == "copy":
            shutil.copy(src, dst)
        elif mode == "hardlink":
            os.link(src, dst)
        else:
            # Absolute target: the twin is read through several different working directories
            # (train, export, verify), so a relative link would resolve differently in each.
            os.symlink(src.resolve(), dst)
        n_new += 1
    return n_new, n_have''',
    ),
    # --- 5. the call site + the printed mode --------------------------------------------------
    (
        '''        n_new, n_have = link_videos(args.pool_root, args.out_dir, args.copy_videos)
        mode = "copied" if args.copy_videos else "hardlinked"
        print(f"VIDEOS_OK {n_new} {mode}, {n_have} already present")''',
        '''        assert not (args.copy_videos and args.symlink_videos), \\
            "MODE_FAIL --copy-videos and --symlink-videos are mutually exclusive"
        mode = "copy" if args.copy_videos else ("symlink" if args.symlink_videos else "hardlink")
        n_new, n_have = link_videos(args.pool_root, args.out_dir, mode)
        print(f"VIDEOS_OK {n_new} {mode}ed, {n_have} already present")''',
    ),
    # --- 6. paragraph (a): the LP hardlink rationale, restated for THIS pool ------------------
    (
        """  (a) libero_plus_xemb_v1's 169,840 videos are already HARDLINKS into two other dataset trees
      (see the brain page libero-plus-datasets) -- `du` says 88 GB but the pool cost group
      scratch ~0.02 TB. Byte-copying them would materialise 87 GB of genuinely new data to
      duplicate files this twin does not modify. Hardlinking is what the source pool itself
      does, and it makes video identity provable by inode rather than by re-reading 174 GB.""",
        """  (a) videos should not be byte-copied. On THIS pool the source is 55 GB across 328 mp4
      files in Felix's read-only tree; the twin does not modify a single one of them, so a copy
      would duplicate 55 GB on a group scratch that is 90% full. Linking also makes video
      identity provable by (device, inode) instead of by re-reading 110 GB. Here the link must
      be a SYMLINK -- see the fork note above.""",
    ),
    # --- 7. paragraph (b): the pyarrow rationale, restated for THIS pool -----------------------
    (
        """  (b) `pd.read_parquet` -> `to_parquet` is not safe here. Episodes 36094-36097 carry Arrow
      NULLs in four state columns (not NaN -- NULL), which already destroyed one label export
      on this pool. pyarrow appends columns to the existing arrays zero-copy, so every original
      column, its nulls and its exact type survive untouched; pandas would re-infer them.""",
        """  (b) `pd.read_parquet` -> `to_parquet` is not safe in general. On the LIBERO-plus pool four
      episodes carried Arrow NULLs (not NaN -- NULL) in state columns, and a pandas round-trip
      had already destroyed one label export there. pyarrow appends columns to the existing
      arrays zero-copy, so every original column, its nulls and its exact type survive
      untouched; pandas would re-infer them. Whether THIS pool carries nulls is checked by
      stage 3 rather than assumed -- the zero-copy path is correct either way, and is kept so
      the three twins are built by the same code.""",
    ),
]

for old, new in PATCHES:
    n = text.count(old)
    assert n == 1, f"PATCH_FAIL {n} occurrences of:\n{old[:160]}"
    text = text.replace(old, new.replace("__SRC_MD5__", src_md5))

# No LIBERO-plus *constant* may survive. "libero_plus" as a word is expected and required --
# the provenance header names the source file by path, and paragraph (b) credits where the
# Arrow-NULL lesson was learned. It is the NUMBERS that would mislead.
for banned in ("169,840", "36094", "87 GB", "88 GB", "48103", "7470370"):
    assert banned not in text, f"RESIDUE_FAIL {banned!r} still present"
assert "libero_plus_xemb_v1_n2_flowbmse/artifact/assemble_flow_pool_lp.py" in text, \
    "PROVENANCE_FAIL the fork must name the file it was derived from"

DST.write_text(text)
print("source md5      ", src_md5)
print("wrote           ", DST)
print("fork md5        ", hashlib.md5(text.encode()).hexdigest())
print("PATCH_OK", len(PATCHES), "patches applied, each exactly once")
