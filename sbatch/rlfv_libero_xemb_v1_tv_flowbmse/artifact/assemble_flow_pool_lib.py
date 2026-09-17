"""Assemble the flow-augmented twin of a LeRobot v3.0 pool: source columns + 2 flow columns.

    <out-dir>/data/**.parquet     source row groups, byte-preserved columns + flow columns
    <out-dir>/videos/**.mp4       SYMLINKS to the source pool (no copy; cross-filesystem)
    <out-dir>/meta/              info.json (+2 features), stats.json (+2 entries),
                                 episodes/** and tasks.parquet verbatim

=== PLAIN-LIBERO FORK (run14-lib, 2026-09-05) ================================================
Derived from sbatch/libero_plus_xemb_v1_n2_flowbmse/artifact/assemble_flow_pool_lp.py
(md5 7e91d6e6422128c4930b6a35ca76243e) by patch_assembler_lib.py. ONE delta: the video link mode is explicit and
symlinking is added, because the source pool (/gpfs/projects, Felix's read-only tree) and the
twin (/gpfs/scratch) are separate filesystems, so os.link() raises EXDEV. The LP script catches
that and falls back to copying -- correct as a generic default, but here it would silently
materialise 55 GB on a 90%-full scratch. See patch_assembler_lib.py's header for the full
reasoning. Everything else -- the pyarrow zero-copy column append, the schema, the stats pass,
the resume logic, every assert -- is unchanged, so the three twins are built the same way.

WHY THE LP SCRIPT EXISTS INSTEAD OF conversion/make_flow_pool.py, which built the MimicGen twin.
  That script calls the pinned fork's `modify_features`, which (a) `shutil.copy`s every video
  and (b) round-trips each data file through pandas. Both are wrong for this pool:

  (a) videos should not be byte-copied. On THIS pool the source is 55 GB across 328 mp4
      files in Felix's read-only tree; the twin does not modify a single one of them, so a copy
      would duplicate 55 GB on a group scratch that is 90% full. Linking also makes video
      identity provable by (device, inode) instead of by re-reading 110 GB. Here the link must
      be a SYMLINK -- see the fork note above.

  (b) `pd.read_parquet` -> `to_parquet` is not safe in general. On the LIBERO-plus pool four
      episodes carried Arrow NULLs (not NaN -- NULL) in state columns, and a pandas round-trip
      had already destroyed one label export there. pyarrow appends columns to the existing
      arrays zero-copy, so every original column, its nulls and its exact type survive
      untouched; pandas would re-infer them. Whether THIS pool carries nulls is checked by
      stage 3 rather than assumed -- the zero-copy path is correct either way, and is kept so
      the three twins are built by the same code.

  Nothing in the MimicGen path is edited, so that artifact stays reproducible as built.

FIDELITY, and how it is checked. The output schema is matched to the MimicGen flow twin that
already trains: `flow_labels.raft_dt5` as list<element: list<element: list<element: halffloat>>>
[32, 32, 2], `flow_labels.raft_dt5_is_valid` as a SCALAR int8 (info.json says shape [1], the
parquet column is not a list -- that asymmetry is copied deliberately, not fixed). Source row
groups are preserved one-for-one, compression stays SNAPPY, and `meta/episodes/**` gains no
flow columns because the MimicGen twin has none either (measured, both pools: 157 columns each).
`verify_flow_artifact_lp.py --check-pool` is the acceptance test.

Resumable: a data file already written with the right row count and both flow columns is
skipped, so a TIMEOUT costs only the file in flight.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

OFFSET = 5
TARGET_HW = (32, 32)
FLOW_KEY = "flow_labels.raft_dt5"
VALID_KEY = "flow_labels.raft_dt5_is_valid"

# The exact nested type the MimicGen flow twin uses. Built with child fields named "element"
# because that is what lerobot's writer produces; a "item"-named child would still read but
# would not be schema-equal to the arm this one is compared against.
FLOW_TYPE = pa.list_(pa.field("element", pa.list_(pa.field("element", pa.list_(pa.field("element", pa.float16()))))))
EXPECT_FLOW_TYPE_STR = "list<element: list<element: list<element: halffloat>>>"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pool-root", type=Path, required=True)
    p.add_argument("--shards-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--copy-videos", action="store_true", help="byte-copy the videos")
    p.add_argument("--symlink-videos", action="store_true",
                   help="symlink the videos (required when source and twin are on different "
                        "filesystems, which is the case for this pool)")
    p.add_argument("--quantile-stride", type=int, default=997,
                   help="subsample stride for the stats.json quantiles (prime, to avoid aliasing "
                        "with the 32x32 grid); min/max/mean/std are exact regardless")
    p.add_argument("--force", action="store_true", help="overwrite an existing out-dir")
    p.add_argument("--smoke-row-groups", type=int, default=0,
                   help="DEBUG: process only the first N row groups of the first data file, and "
                        "relax the whole-pool preconditions. Exercises the real write path "
                        "against real shards while stage 1 is still running. Never produces a "
                        "usable pool -- it exits with SMOKE_OK, not ASSEMBLE_OK.")
    return p.parse_args()


def nested_flow_array(arr: np.ndarray) -> pa.Array:
    """[n, 32, 32, 2] float16 -> list<list<list<halffloat>>>, zero-copy over arr's buffer."""
    assert arr.dtype == np.float16 and arr.shape[1:] == (*TARGET_HW, 2), f"bad block {arr.shape} {arr.dtype}"
    arr = np.ascontiguousarray(arr)
    n = arr.shape[0]
    flat = pa.Array.from_buffers(pa.float16(), arr.size, [None, pa.py_buffer(arr)])
    # int32 offsets: the largest offset is n * 2048, so batches must stay under 2**31 / 2048
    # rows. Row-group-sized batches are ~3 orders of magnitude below that; asserted anyway.
    assert arr.size < 2**31, f"OFFSET_OVERFLOW block of {n} rows exceeds int32 list offsets"
    a = pa.ListArray.from_arrays(pa.array(np.arange(0, arr.size + 1, 2, dtype=np.int32)), flat)
    b = pa.ListArray.from_arrays(pa.array(np.arange(0, len(a) + 1, TARGET_HW[1], dtype=np.int32)), a)
    c = pa.ListArray.from_arrays(pa.array(np.arange(0, len(b) + 1, TARGET_HW[0], dtype=np.int32)), b)
    out = c.cast(FLOW_TYPE)
    assert len(out) == n
    return out


class ShardCache:
    """Episodes arrive in index order, so a tiny cache is enough; mmap keeps RSS flat."""

    def __init__(self, shards_dir: Path, keep: int = 4):
        self.dir, self.keep, self.d = shards_dir, keep, {}

    def get(self, ep: int) -> np.ndarray:
        if ep not in self.d:
            if len(self.d) >= self.keep:
                self.d.pop(next(iter(self.d)))
            self.d[ep] = np.load(self.dir / f"ep_{ep:06d}.npy", mmap_mode="r")
        return self.d[ep]


class Stats:
    """Streaming exact min/max/sum/sumsq per channel + a subsample for quantiles."""

    def __init__(self, stride: int):
        self.stride = stride
        self.n = 0
        self.lo = np.array([np.inf, np.inf], np.float64)
        self.hi = np.array([-np.inf, -np.inf], np.float64)
        self.s = np.zeros(2, np.float64)
        self.ss = np.zeros(2, np.float64)
        self.sample: list[np.ndarray] = []
        self.valid_n = 0

    def add(self, block: np.ndarray, valid: np.ndarray) -> None:
        f = block.reshape(-1, 2).astype(np.float32)
        self.n += block.shape[0]
        self.lo = np.minimum(self.lo, f.min(0))
        self.hi = np.maximum(self.hi, f.max(0))
        self.s += f.sum(0, dtype=np.float64)
        self.ss += (f.astype(np.float64) ** 2).sum(0)
        self.sample.append(f[:: self.stride].copy())
        self.valid_n += int(valid.sum())

    def entries(self) -> dict:
        cells = self.n * TARGET_HW[0] * TARGET_HW[1]
        mean = self.s / max(cells, 1)
        var = np.maximum(self.ss / max(cells, 1) - mean**2, 0.0)
        smp = np.concatenate(self.sample) if self.sample else np.zeros((1, 2), np.float32)
        q = {f"q{int(p):02d}": np.percentile(smp, p, axis=0).tolist() for p in (1, 10, 50, 90, 99)}
        flow = {
            "min": self.lo.tolist(), "max": self.hi.tolist(),
            "mean": mean.tolist(), "std": np.sqrt(var).tolist(),
            "count": [cells],
            **q,
        }
        # is_valid is a 0/1 scalar; its stats are exact and need no sample.
        p = self.valid_n / max(self.n, 1)
        valid = {
            "min": [0.0], "max": [1.0], "mean": [p], "std": [float(np.sqrt(p * (1 - p)))],
            "count": [self.n],
            "q01": [0.0 if p < 0.99 else 1.0], "q10": [0.0 if p < 0.90 else 1.0],
            "q50": [1.0 if p > 0.5 else 0.0], "q90": [1.0 if p > 0.10 else 0.0],
            "q99": [1.0 if p > 0.01 else 0.0],
        }
        return {FLOW_KEY: flow, VALID_KEY: valid}


def episode_lengths(pool_root: Path) -> dict[int, int]:
    lens: dict[int, int] = {}
    for f in sorted((pool_root / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
        for e, l in zip(t["episode_index"], t["length"], strict=True):
            lens[int(e)] = int(l)
    return lens


def link_videos(pool_root: Path, out_dir: Path, mode: str) -> tuple[int, int]:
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
    return n_new, n_have


def main() -> None:
    args = parse_args()
    t_start = time.time()
    info = json.loads((args.pool_root / "meta/info.json").read_text())
    lens = episode_lengths(args.pool_root)
    n_shards = len(list(args.shards_dir.glob("ep_*.npy")))
    if args.smoke_row_groups:
        print(f"*** SMOKE: first {args.smoke_row_groups} row groups of the first data file only. "
              f"{n_shards}/{info['total_episodes']} shards present. This does NOT build a usable "
              f"pool. ***")
    else:
        assert n_shards == len(lens) == info["total_episodes"], (
            f"PRECONDITION_FAIL shards={n_shards} meta={len(lens)} info={info['total_episodes']}"
        )
    assert FLOW_KEY not in info["features"], "PRECONDITION_FAIL source pool already has flow keys"
    if args.out_dir.exists() and not args.force:
        # Not fatal: this script resumes. But an out-dir from a DIFFERENT source would be, so
        # the identity of what is already there is checked below rather than assumed.
        print(f"RESUME out-dir exists: {args.out_dir}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # --- meta (stats.json comes last: it needs the data pass) ---------------------------------
    (args.out_dir / "meta").mkdir(exist_ok=True)
    out_info = dict(info)
    out_info["features"] = dict(info["features"])
    out_info["features"][FLOW_KEY] = {"dtype": "float16", "shape": list(TARGET_HW) + [2], "names": None}
    out_info["features"][VALID_KEY] = {"dtype": "int8", "shape": [1], "names": None}
    (args.out_dir / "meta/info.json").write_text(json.dumps(out_info, indent=4))
    for name in ("episodes", "tasks.parquet"):
        s, d = args.pool_root / "meta" / name, args.out_dir / "meta" / name
        if d.exists():
            pass
        elif s.is_dir():
            shutil.copytree(s, d)
        else:
            shutil.copy(s, d)
    print(f"META_OK features {len(info['features'])} -> {len(out_info['features'])}, "
          f"episodes/ and tasks.parquet copied verbatim")

    # --- videos -------------------------------------------------------------------------------
    if args.smoke_row_groups:
        print("VIDEOS_SKIPPED (smoke)")
        n_new = n_have = 0
    else:
        assert not (args.copy_videos and args.symlink_videos), \
            "MODE_FAIL --copy-videos and --symlink-videos are mutually exclusive"
        mode = "copy" if args.copy_videos else ("symlink" if args.symlink_videos else "hardlink")
        n_new, n_have = link_videos(args.pool_root, args.out_dir, mode)
        print(f"VIDEOS_OK {n_new} {mode}ed, {n_have} already present")

    # --- data ---------------------------------------------------------------------------------
    cache = ShardCache(args.shards_dir)
    stats = Stats(args.quantile_stride)
    src_files = sorted((args.pool_root / "data").rglob("*.parquet"))
    if args.smoke_row_groups:
        src_files = src_files[:1]
    total_rows = 0
    for k, src in enumerate(src_files):
        dst = args.out_dir / "data" / src.relative_to(args.pool_root / "data")
        dst.parent.mkdir(parents=True, exist_ok=True)
        pf = pq.ParquetFile(src)
        n_rows_src = pf.metadata.num_rows
        if dst.exists():
            done = pq.ParquetFile(dst)
            names = {f.name for f in done.schema_arrow}
            if done.metadata.num_rows == n_rows_src and {FLOW_KEY, VALID_KEY} <= names:
                # Already complete. Its rows still feed the stats, so they are recomputed from
                # the shards rather than trusted from a previous partial run.
                for i in range(done.metadata.num_row_groups):
                    t = done.read_row_group(i, columns=["episode_index", "frame_index"]).to_pydict()
                    ep_a = np.asarray(t["episode_index"]); fr_a = np.asarray(t["frame_index"])
                    blk = np.empty((len(ep_a), *TARGET_HW, 2), np.float16)
                    val = np.empty(len(ep_a), np.int8)
                    for ep in dict.fromkeys(ep_a.tolist()):
                        m = ep_a == ep
                        blk[m] = cache.get(int(ep))[fr_a[m]]
                        val[m] = (fr_a[m] < lens[int(ep)] - OFFSET).astype(np.int8)
                    stats.add(blk, val)
                total_rows += n_rows_src
                print(f"  [{k+1}/{len(src_files)}] {src.name} SKIP (already complete, "
                      f"{n_rows_src} rows)", flush=True)
                continue
            print(f"  [{k+1}/{len(src_files)}] {src.name} rewriting (incomplete output)")
            dst.unlink()

        writer = None
        tmp = dst.with_suffix(".parquet.tmp")
        rows_here = 0
        n_groups = pf.metadata.num_row_groups
        if args.smoke_row_groups:
            n_groups = min(n_groups, args.smoke_row_groups)
        for i in range(n_groups):
            tbl = pf.read_row_group(i)
            ep_a = tbl.column("episode_index").to_numpy()
            fr_a = tbl.column("frame_index").to_numpy()
            blk = np.empty((tbl.num_rows, *TARGET_HW, 2), np.float16)
            val = np.empty(tbl.num_rows, np.int8)
            for ep in dict.fromkeys(ep_a.tolist()):
                ep = int(ep)
                m = ep_a == ep
                fr = fr_a[m]
                L = lens[ep]
                # The one silent way to produce plausible garbage is a misaligned lookup, so the
                # frame indices are checked against the episode length rather than trusted.
                assert fr.min() >= 0 and fr.max() < L, f"FRAME_RANGE_FAIL ep{ep} {fr.min()}..{fr.max()} L={L}"
                sh = cache.get(ep)
                assert sh.shape == (L, *TARGET_HW, 2), f"SHARD_SHAPE_FAIL ep{ep} {sh.shape} L={L}"
                blk[m] = sh[fr]
                val[m] = (fr < L - OFFSET).astype(np.int8)
            out = tbl.append_column(pa.field(FLOW_KEY, FLOW_TYPE), nested_flow_array(blk))
            out = out.append_column(pa.field(VALID_KEY, pa.int8()), pa.array(val, type=pa.int8()))
            if writer is None:
                assert str(out.schema.field(FLOW_KEY).type) == EXPECT_FLOW_TYPE_STR, (
                    f"TYPE_FAIL {out.schema.field(FLOW_KEY).type} != {EXPECT_FLOW_TYPE_STR}"
                )
                writer = pq.ParquetWriter(tmp, out.schema, compression="snappy")
            writer.write_table(out)  # one source row group -> one output row group
            stats.add(blk, val)
            rows_here += tbl.num_rows
        assert writer is not None, f"EMPTY_FAIL {src}"
        writer.close()
        if not args.smoke_row_groups:
            assert rows_here == n_rows_src, f"ROWS_FAIL {src.name} {rows_here} != {n_rows_src}"
        tmp.rename(dst)
        total_rows += rows_here
        print(f"  [{k+1}/{len(src_files)}] {src.name} {rows_here} rows, "
              f"{pf.metadata.num_row_groups} row groups, {dst.stat().st_size/1e6:.0f} MB "
              f"({time.time()-t_start:.0f}s elapsed)", flush=True)

    if args.smoke_row_groups:
        # Round-trip what was just written against the shards -- the point of the smoke is the
        # LOOKUP, not the encoding (test_flow_encoding.py covers that).
        dst = args.out_dir / "data" / src_files[0].relative_to(args.pool_root / "data")
        t = pq.read_table(dst, columns=["episode_index", "frame_index", FLOW_KEY, VALID_KEY])
        ep_a = t.column("episode_index").to_numpy()
        fr_a = t.column("frame_index").to_numpy()
        got = np.asarray(t.column(FLOW_KEY).to_pylist(), dtype=np.float16)
        val = np.asarray(t.column(VALID_KEY).to_pylist(), dtype=np.int8)
        rng = np.random.default_rng(0)
        for j in rng.choice(len(ep_a), size=min(200, len(ep_a)), replace=False):
            ep, fr = int(ep_a[j]), int(fr_a[j])
            want = np.load(args.shards_dir / f"ep_{ep:06d}.npy", mmap_mode="r")[fr]
            assert np.array_equal(got[j], np.asarray(want)), f"SMOKE_ROW_FAIL ep{ep} t={fr}"
            assert val[j] == (1 if fr < lens[ep] - OFFSET else 0), f"SMOKE_VALID_FAIL ep{ep} t={fr}"
        print(f"SMOKE_ROWS_OK 200 random rows of {len(ep_a)} equal the shards; is_valid agrees")
        print(f"SMOKE_OK {total_rows} rows over {len(set(ep_a.tolist()))} episodes written and "
              f"read back. NOT a usable pool -- delete {args.out_dir}")
        return
    assert total_rows == info["total_frames"], f"TOTAL_ROWS_FAIL {total_rows} != {info['total_frames']}"

    # --- stats.json ---------------------------------------------------------------------------
    src_stats = json.loads((args.pool_root / "meta/stats.json").read_text())
    assert FLOW_KEY not in src_stats
    src_stats.update(stats.entries())
    (args.out_dir / "meta/stats.json").write_text(json.dumps(src_stats, indent=4))
    e = stats.entries()[FLOW_KEY]
    print(f"STATS_OK {FLOW_KEY} mean={[round(x, 5) for x in e['mean']]} "
          f"std={[round(x, 5) for x in e['std']]} min={[round(x, 2) for x in e['min']]} "
          f"max={[round(x, 2) for x in e['max']]} cells={e['count'][0]}")
    print(f"VALID_ROWS {stats.valid_n} (expect {info['total_frames'] - OFFSET * info['total_episodes']})")
    assert stats.valid_n == info["total_frames"] - OFFSET * info["total_episodes"], "VALID_ROWS_FAIL"
    print(f"ASSEMBLE_OK {total_rows} rows, {len(src_files)} data files, "
          f"{n_new + n_have} videos, {time.time()-t_start:.0f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
