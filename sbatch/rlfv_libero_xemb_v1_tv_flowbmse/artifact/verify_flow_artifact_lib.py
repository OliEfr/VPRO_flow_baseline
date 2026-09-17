"""Verification + manifest for the precomputed-flow artifact (fail-closed, run before use).

Three modes, all against the source pool's own metadata (never against notes):

  --check-shards   shard count == episodes; per-shard length == meta length; total rows and
                   valid-row identity (frames - OFFSET*episodes) hit EXACTLY; last-OFFSET rows
                   zero; magnitude plausibility band; N-episode bit-exact determinism re-run;
                   then writes manifest.json (weights sha256, versions, GPU, source identity,
                   counts, flow_norm_scale, per-shard md5s, driver git sha). The manifest md5
                   is what the cluster-side FLOW_ARTIFACT_CHECK pins.

  --decode-check   the driver's frame decoding is bit-identical to the LeRobot dataloader's
                   (frame-pair alignment is the one silent way to produce plausible garbage).

  --check-pool     the assembled flow pool: totals match source; every video file md5-equal
                   to source (byte-copy proof); N random (episode, frame) rows equal the shard
                   values; a dataloader round-trip with arm A's delta_timestamps returns the
                   flow keys and is_pad agrees with is_valid on episode boundaries.

Run in env `mg-latent`.

=== PLAIN-LIBERO FORK (run14-lib, 2026-09-05) ================================================
Derived from vpro_mimicgen_eval/conversion/verify_flow_artifact.py (md5 7c2748b0cebabdd088015641b30e9b0b) by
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
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

OFFSET = 5
TARGET_HW = (32, 32)
FLOW_KEY = "flow_labels.raft_dt5"
VALID_KEY = "flow_labels.raft_dt5_is_valid"
# The plain-LIBERO reference arm (lam1o5_side) is SIDEVIEW-only, and LIBERO camera keys
# carry an _image suffix; the MimicGen pool has neither property.
CAM = "observation.images.sideview_image"


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def episode_lengths(pool_root: Path) -> dict[int, int]:
    import pyarrow.parquet as pq

    lens: dict[int, int] = {}
    for f in sorted((pool_root / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=["episode_index", "length"]).to_pydict()
        for e, l in zip(t["episode_index"], t["length"], strict=True):
            lens[int(e)] = int(l)
    return lens


def check_shards(pool_root: Path, shards_dir: Path, n_redo: int, manifest_out: Path | None) -> None:
    lens = episode_lengths(pool_root)
    files = sorted(shards_dir.glob("ep_*.npy"))
    assert len(files) == len(lens), f"SHARD_COUNT_FAIL {len(files)} != {len(lens)}"

    total_rows = 0
    valid_rows = 0
    sum_sq = 0.0
    n_comp = 0
    mags = []
    per_shard_md5 = {}
    for f in files:
        ep = int(f.stem.split("_")[1])
        arr = np.load(f, mmap_mode="r")
        assert arr.shape == (lens[ep], *TARGET_HW, 2) and arr.dtype == np.float16, (
            f"SHAPE_FAIL ep{ep}: {arr.shape} {arr.dtype}"
        )
        tail = np.asarray(arr[lens[ep] - OFFSET :], dtype=np.float32)
        assert float(np.abs(tail).max()) == 0.0, f"TAIL_NOT_ZERO ep{ep}"
        head = np.asarray(arr[: lens[ep] - OFFSET], dtype=np.float32)
        total_rows += arr.shape[0]
        valid_rows += head.shape[0]
        sum_sq += float((head**2).sum())
        n_comp += head.size
        m = np.sqrt((head**2).sum(-1)).ravel()
        mags.append(m[:: max(1, m.size // 500)])
        per_shard_md5[f.name] = md5_file(f)

    expect_total = sum(lens.values())
    expect_valid = expect_total - OFFSET * len(lens)
    assert total_rows == expect_total, f"ROW_FAIL {total_rows} != {expect_total}"
    assert valid_rows == expect_valid, f"VALID_ROW_FAIL {valid_rows} != {expect_valid}"

    mags = np.concatenate(mags)
    p50, p99 = float(np.percentile(mags, 50)), float(np.percentile(mags, 99))
    assert 0.001 < p50 < 5.0 and 0.5 < p99 < 64.0, f"MAG_BAND_FAIL p50={p50} p99={p99}"
    flow_rms = float(np.sqrt(sum_sq / n_comp))
    print(f"SHARDS_OK files={len(files)} rows={total_rows} valid={valid_rows} "
          f"flow_rms={flow_rms:.6f} p50={p50:.4f} p99={p99:.4f}")

    # Determinism: recompute n_redo random episodes and require bit-equality.
    if n_redo > 0:
        sys.path.insert(0, str(Path(__file__).parent))
        import torch
        from precompute_raft_flow import (
            build_model,
            decode_episode_frames,
            flow_for_episode,
            load_episode_index,
            pool_flow,
        )
        from torchcodec.decoders import VideoDecoder

        info = json.loads((pool_root / "meta/info.json").read_text())
        rows = {r["episode_index"]: r for r in load_episode_index(pool_root, CAM)}
        rng = np.random.default_rng(0)
        redo = rng.choice(sorted(rows), size=n_redo, replace=False)
        model = build_model("raft_large", "cuda")
        for ep in redo:
            r = rows[int(ep)]
            vp = pool_root / info["video_path"].format(video_key=CAM, chunk_index=r["chunk"], file_index=r["file"])
            frames = decode_episode_frames(VideoDecoder(str(vp), device="cpu"), r["from_ts"], r["length"], float(info["fps"]))
            with torch.inference_mode():
                pooled = pool_flow(flow_for_episode(model, frames, iters=12, batch=32, device="cuda"))
            arr = np.zeros((r["length"], *TARGET_HW, 2), dtype=np.float16)
            arr[: pooled.shape[0]] = pooled.numpy()
            stored = np.load(shards_dir / f"ep_{int(ep):06d}.npy")
            assert np.array_equal(arr, stored), f"DETERMINISM_FAIL ep{ep}"
        print(f"DETERMINISM_OK {n_redo} episodes bit-exact")

    if manifest_out is not None:
        import torch
        import torchvision

        # $TORCH_HOME on the cluster ($HOME there has no torch cache and the compute
        # nodes are offline, so the weights are staged on scratch).
        torch_home = Path(os.environ.get("TORCH_HOME", str(Path.home() / ".cache/torch")))
        weights = torch_home / "hub/checkpoints/raft_large_C_T_SKHT_V2-ff5fadd5.pth"
        run_stats = shards_dir / "run_stats.json"
        driver = Path(__file__).parent / "precompute_raft_flow.py"
        try:
            sha = subprocess.run(
                ["git", "-C", str(driver.parent), "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True,
            ).stdout.strip()
        except Exception:  # noqa: BLE001
            sha = None
        manifest = {
            "artifact": "raft_dt5_flow_shards",
            "model": "raft_large",
            "weights_enum": "Raft_Large_Weights.C_T_SKHT_V2",
            "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest() if weights.exists() else None,
            "iters": 12,
            "offset": OFFSET,
            "target_hw": list(TARGET_HW),
            "camera_key": CAM,
            "source_pool_info_md5": md5_file(pool_root / "meta/info.json"),
            "total_rows": total_rows,
            "valid_rows": valid_rows,
            "flow_norm_scale": flow_rms,
            "mag_p50_px": p50,
            "mag_p99_px": p99,
            "versions": {
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            },
            "driver_git_sha": sha,
            "driver_md5": md5_file(driver),
            "run_stats": json.loads(run_stats.read_text()) if run_stats.exists() else None,
            "per_shard_md5": per_shard_md5,
        }
        manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        print(f"MANIFEST_WRITTEN {manifest_out} md5={md5_file(manifest_out)}")
        print(f"FLOW_NORM_SCALE {flow_rms:.6f}  <- commit this into the teacher config")


def decode_check(pool_root: Path, n_eps: int) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from precompute_raft_flow import decode_episode_frames, load_episode_index
    from torchcodec.decoders import VideoDecoder

    info = json.loads((pool_root / "meta/info.json").read_text())
    rows = load_episode_index(pool_root, CAM)
    ds = LeRobotDataset(repo_id="local/libero_allemb_fourcam_fullfail", root=pool_root, delta_timestamps={CAM: [0.0, OFFSET / info["fps"]]})
    starts = {}
    acc = 0
    for r in rows:
        starts[r["episode_index"]] = acc
        acc += r["length"]
    rng = np.random.default_rng(1)
    for r in [rows[int(i)] for i in rng.choice(len(rows), size=n_eps, replace=False)]:
        vp = pool_root / info["video_path"].format(video_key=CAM, chunk_index=r["chunk"], file_index=r["file"])
        mine = decode_episode_frames(VideoDecoder(str(vp), device="cpu"), r["from_ts"], r["length"], float(info["fps"]))
        for t in (0, r["length"] // 2, r["length"] - OFFSET - 1):
            item = ds[starts[r["episode_index"]] + t]
            assert int(item["episode_index"]) == r["episode_index"]
            lr = item[CAM]
            assert float((lr[0] - mine[t].float() / 255.0).abs().max()) == 0.0, f"DECODE_FAIL ep{r['episode_index']} t={t}"
            assert float((lr[1] - mine[t + OFFSET].float() / 255.0).abs().max()) == 0.0
    print(f"DECODE_ALIGNMENT_OK {n_eps} episodes bit-identical to the LeRobot dataloader")


def check_pool(pool_root: Path, flow_pool: Path, shards_dir: Path, n_rows: int) -> None:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_info = json.loads((pool_root / "meta/info.json").read_text())
    out_info = json.loads((flow_pool / "meta/info.json").read_text())
    for k in ("total_episodes", "total_frames", "fps"):
        assert src_info[k] == out_info[k], f"INFO_MISMATCH {k}: {src_info[k]} vs {out_info[k]}"
    assert FLOW_KEY in out_info["features"] and VALID_KEY in out_info["features"], "FLOW_FEATURES_MISSING"
    assert out_info["features"][FLOW_KEY]["dtype"] == "float16"
    assert list(out_info["features"][FLOW_KEY]["shape"]) == [32, 32, 2]

    src_vids = sorted((pool_root / "videos").rglob("*.mp4"))
    out_vids = sorted((flow_pool / "videos").rglob("*.mp4"))
    assert len(src_vids) == len(out_vids) and len(src_vids) > 0, "VIDEO_COUNT_MISMATCH"
    # The twin SYMLINKS its videos rather than byte-copying them (source on /gpfs/projects,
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
    print(f"VIDEOS_IDENTICAL {len(src_vids)} files ({n_link} shared inodes, {n_md5} md5-verified)")

    ds = LeRobotDataset(
        repo_id="local/libero_allemb_fourcam_flowraft32", root=flow_pool, delta_timestamps={CAM: [0.0, OFFSET / src_info["fps"]]}
    )
    eps = ds.meta.episodes
    lens = {int(e): int(l) for e, l in zip(eps["episode_index"], eps["length"], strict=True)}
    starts = {}
    acc = 0
    for e in sorted(lens):
        starts[e] = acc
        acc += lens[e]
    rng = np.random.default_rng(2)
    checked = 0
    shard_cache: dict[int, np.ndarray] = {}
    while checked < n_rows:
        ep = int(rng.choice(sorted(lens)))
        t = int(rng.integers(0, lens[ep]))
        item = ds[starts[ep] + t]
        assert int(item["episode_index"]) == ep and int(item["frame_index"]) == t
        if ep not in shard_cache:
            shard_cache.clear()
            shard_cache[ep] = np.load(shards_dir / f"ep_{ep:06d}.npy")
        expect = shard_cache[ep][t].astype(np.float32)
        got = item[FLOW_KEY]
        got = got.numpy() if torch.is_tensor(got) else np.asarray(got)
        assert np.array_equal(got.astype(np.float32), expect), f"ROW_VALUE_FAIL ep{ep} t={t}"
        want_valid = 1 if t < lens[ep] - OFFSET else 0
        assert int(item[VALID_KEY]) == want_valid, f"VALIDITY_FAIL ep{ep} t={t}"
        is_pad = item[f"{CAM}_is_pad"]
        assert bool(is_pad.any()) == (want_valid == 0), f"IS_PAD_DISAGREES ep{ep} t={t}"
        checked += 1
    print(f"POOL_ROWS_OK {checked} random rows equal shards; is_pad agrees with is_valid")
    print("CHECK_POOL_OK")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool-root", type=Path, required=True)
    p.add_argument("--shards-dir", type=Path, default=None)
    p.add_argument("--flow-pool", type=Path, default=None)
    p.add_argument("--check-shards", action="store_true")
    p.add_argument("--decode-check", action="store_true")
    p.add_argument("--check-pool", action="store_true")
    p.add_argument("--n-redo", type=int, default=20)
    p.add_argument("--n-decode-eps", type=int, default=5)
    p.add_argument("--n-rows", type=int, default=50)
    p.add_argument("--manifest-out", type=Path, default=None)
    args = p.parse_args()

    if args.decode_check:
        decode_check(args.pool_root, args.n_decode_eps)
    if args.check_shards:
        assert args.shards_dir is not None
        check_shards(args.pool_root, args.shards_dir, args.n_redo, args.manifest_out)
    if args.check_pool:
        assert args.flow_pool is not None and args.shards_dir is not None
        check_pool(args.pool_root, args.flow_pool, args.shards_dir, args.n_rows)


if __name__ == "__main__":
    main()
