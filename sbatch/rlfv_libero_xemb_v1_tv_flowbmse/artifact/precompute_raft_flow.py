"""Precompute RAFT optical flow (t -> t+OFFSET) for a LeRobot v3.0 pool, per-episode shards.

The flow-arm's data stage (LAOF-style baseline, arXiv 2511.16407; see the brain page
mimicgen-flow-baseline). For every valid frame pair (t, t+OFFSET) of one camera key, runs
torchvision RAFT at full resolution, average-pools the flow to TARGET_HW, and writes one
float16 .npy shard per episode:

    <out_dir>/ep_{episode_index:06d}.npy   shape [L, *TARGET_HW, 2]

Rows t >= L-OFFSET are zero-filled (no pair exists); values stay in source-resolution pixel
units (average pooling does not rescale u, v). Shards are written tmp-then-rename, so a
re-run resumes by skipping existing files.

Divergences from the LAOF reference implementation (github.com/XizoB/LAOF, no LICENSE file,
nothing copied): torchvision RAFT (C_T_SKHT_V2) instead of a princeton-vl clone with
raft-sintel.pth; input normalized to [-1, 1] (torchvision's convention; princeton-vl RAFT
takes 0-255); raw (u, v) stored instead of a SAM-masked HSV->RGB uint8 rendering; frame
stride OFFSET=5 instead of 1.

Runs on the eval workstation's RTX 4090 in env `mg-latent`. Deliberately imports only
pyarrow/torch/torchvision/torchcodec — not lerobot — so it cannot drift with fork pins;
frame alignment against the real dataloader is asserted separately by
verify_flow_artifact.py --decode-check.

Example (full run, see conversion/builds/build_mimicgen_allemb_frontside_flowraft32.sh):
    python conversion/precompute_raft_flow.py \
        --pool-root datasets/lerobot_pooled/mimicgen_allemb_frontside \
        --out-dir   datasets/flow_raft/mimicgen_allemb_frontside \
        --camera-key observation.images.frontview
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

OFFSET = 5
TARGET_HW = (32, 32)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pool-root", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--camera-key", default="observation.images.frontview")
    p.add_argument("--model", choices=["raft_large", "raft_small"], default="raft_large")
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--episodes", default="all", help="'all', 'a-b' (inclusive), or comma list")
    p.add_argument("--panels", type=int, default=0, help="dump N (frame, frame+5, flow) PNG panels")
    p.add_argument("--panels-dir", type=Path, default=None)
    p.add_argument("--iters-compare", action="store_true", help="also run --iters vs 20 and report deltas")
    p.add_argument("--stats-out", type=Path, default=None, help="write run stats JSON here")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_episode_index(pool_root: Path, camera_key: str) -> list[dict]:
    rows: list[dict] = []
    cols = [
        "episode_index",
        "length",
        f"videos/{camera_key}/chunk_index",
        f"videos/{camera_key}/file_index",
        f"videos/{camera_key}/from_timestamp",
    ]
    for f in sorted((pool_root / "meta/episodes").rglob("*.parquet")):
        t = pq.read_table(f, columns=cols)
        d = t.to_pydict()
        for i in range(t.num_rows):
            rows.append(
                {
                    "episode_index": int(d["episode_index"][i]),
                    "length": int(d["length"][i]),
                    "chunk": int(d[f"videos/{camera_key}/chunk_index"][i]),
                    "file": int(d[f"videos/{camera_key}/file_index"][i]),
                    "from_ts": float(d[f"videos/{camera_key}/from_timestamp"][i]),
                }
            )
    rows.sort(key=lambda r: r["episode_index"])
    return rows


def select_episodes(rows: list[dict], spec: str) -> list[dict]:
    if spec == "all":
        return rows
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        keep = set(range(int(a), int(b) + 1))
    else:
        keep = {int(x) for x in spec.split(",") if x.strip()}
    return [r for r in rows if r["episode_index"] in keep]


def build_model(name: str, device: str):
    if name == "raft_large":
        from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

        model = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2)
    else:
        from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

        model = raft_small(weights=Raft_Small_Weights.C_T_V2)
    return model.to(device).eval()


def decode_episode_frames(decoder, from_ts: float, length: int, fps: float) -> torch.Tensor:
    """uint8 [L, 3, H, W]. Queries frame midpoints (from_ts + (i+0.5)/fps): unambiguous under
    played-at semantics and equal to what the exact-boundary query the LeRobot loader issues
    returns (asserted by verify_flow_artifact.py --decode-check)."""
    ts = [from_ts + (i + 0.5) / fps for i in range(length)]
    frames = decoder.get_frames_played_at(seconds=ts)
    return frames.data  # uint8 [L, C, H, W]


@torch.inference_mode()
def flow_for_episode(model, frames_u8: torch.Tensor, *, iters: int, batch: int, device: str) -> torch.Tensor:
    """Full-resolution flow (t -> t+OFFSET) for all valid t. Returns float32 [L-OFFSET, 2, H, W]."""
    n_pairs = frames_u8.shape[0] - OFFSET
    if n_pairs <= 0:
        return torch.empty(0, 2, *frames_u8.shape[-2:])
    flows = []
    for s in range(0, n_pairs, batch):
        e = min(s + batch, n_pairs)
        a = frames_u8[s:e].to(device, non_blocking=True).float().div_(255.0).mul_(2.0).sub_(1.0)
        b = frames_u8[s + OFFSET : e + OFFSET].to(device, non_blocking=True).float().div_(255.0).mul_(2.0).sub_(1.0)
        with torch.autocast("cuda", dtype=torch.float16):
            preds = model(a, b, num_flow_updates=iters)
        flows.append(preds[-1].float().cpu())
    return torch.cat(flows, dim=0)


def pool_flow(flow_full: torch.Tensor) -> torch.Tensor:
    """[N, 2, H, W] -> [N, *TARGET_HW, 2] float16, values unchanged in scale."""
    h, w = flow_full.shape[-2:]
    kh, kw = h // TARGET_HW[0], w // TARGET_HW[1]
    pooled = F.avg_pool2d(flow_full, kernel_size=(kh, kw))
    return pooled.permute(0, 2, 3, 1).to(torch.float16)


def flow_to_rgb_panel(flow_uv: np.ndarray, max_norm: float) -> np.ndarray:
    """HSV rendering for the visual panels ONLY (the stored target is raw (u, v))."""
    import cv2

    u, v = flow_uv[..., 0], flow_uv[..., 1]
    ang = (np.arctan2(v, u) + np.pi) / (2 * np.pi)
    mag = np.sqrt(u**2 + v**2)
    sat = np.minimum(1.0, mag / max_norm)
    hsv = np.stack([ang * 179, sat * 255, sat * 255], axis=-1).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def main() -> None:
    args = parse_args()
    info = json.loads((args.pool_root / "meta/info.json").read_text())
    fps = float(info["fps"])
    video_tmpl = info["video_path"]
    rows = load_episode_index(args.pool_root, args.camera_key)
    total_eps, total_frames = len(rows), sum(r["length"] for r in rows)
    print(f"pool: {total_eps} episodes / {total_frames} frames (expect valid pairs {total_frames - OFFSET * total_eps})")
    todo = select_episodes(rows, args.episodes)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from torchcodec.decoders import VideoDecoder

    model = build_model(args.model, args.device)

    sum_sq = 0.0  # sum over u^2 + v^2 of all valid pooled cells
    n_comp = 0  # number of scalar components (2 per cell)
    mags_sample: list[np.ndarray] = []
    compare_stats = []
    panels_left = args.panels
    if args.panels and args.panels_dir:
        args.panels_dir.mkdir(parents=True, exist_ok=True)

    decoder_cache: dict[Path, object] = {}
    done = skipped = 0
    t0 = time.time()
    for r in todo:
        out_path = args.out_dir / f"ep_{r['episode_index']:06d}.npy"
        if out_path.exists():
            skipped += 1
            continue
        video_path = args.pool_root / video_tmpl.format(
            video_key=args.camera_key, chunk_index=r["chunk"], file_index=r["file"]
        )
        if video_path not in decoder_cache:
            decoder_cache.clear()  # one file at a time; episodes are sorted by index ~ file order
            decoder_cache[video_path] = VideoDecoder(str(video_path), device="cpu")
        frames = decode_episode_frames(decoder_cache[video_path], r["from_ts"], r["length"], fps)

        flow_full = flow_for_episode(model, frames, iters=args.iters, batch=args.batch, device=args.device)
        pooled = pool_flow(flow_full)

        if args.iters_compare:
            flow20 = flow_for_episode(model, frames, iters=20, batch=args.batch, device=args.device)
            d = (flow_full - flow20).abs()
            mag20 = torch.linalg.vector_norm(flow20, dim=1)
            d_sub = d.flatten()[:: max(1, d.numel() // 1_000_000)]  # torch.quantile caps at ~16M elems
            compare_stats.append(
                {
                    "episode": r["episode_index"],
                    "mean_abs_delta_px": float(d.mean()),
                    "p99_abs_delta_px": float(d_sub.quantile(0.99)),
                    "mean_mag_iters20_px": float(mag20.mean()),
                }
            )

        arr = np.zeros((r["length"], *TARGET_HW, 2), dtype=np.float16)
        arr[: pooled.shape[0]] = pooled.numpy()
        tmp = out_path.with_name(out_path.stem + ".tmp.npy")  # np.save appends .npy unless present
        np.save(tmp, arr)
        tmp.rename(out_path)

        valid = pooled.float()
        sum_sq += float((valid**2).sum())
        n_comp += valid.numel()
        mag = torch.linalg.vector_norm(valid, dim=-1).flatten()
        mags_sample.append(mag[:: max(1, mag.numel() // 2000)].numpy())

        if panels_left > 0 and args.panels_dir:
            import cv2

            mid = flow_full.shape[0] // 2
            fu = flow_full[mid].permute(1, 2, 0).numpy()
            ref = float(np.percentile(np.sqrt((fu**2).sum(-1)), 99)) + 1e-6
            panel = np.concatenate(
                [
                    frames[mid].permute(1, 2, 0).numpy(),
                    frames[mid + OFFSET].permute(1, 2, 0).numpy(),
                    flow_to_rgb_panel(fu, ref),
                ],
                axis=1,
            )
            cv2.imwrite(
                str(args.panels_dir / f"panel_ep{r['episode_index']:06d}.png"),
                cv2.cvtColor(panel, cv2.COLOR_RGB2BGR),
            )
            panels_left -= 1

        done += 1
        if done % 50 == 0:
            rate = sum(rr["length"] - OFFSET for rr in todo[: done + skipped]) / max(time.time() - t0, 1e-9)
            print(f"[{done+skipped}/{len(todo)}] ~{rate:.0f} pairs/s", flush=True)

    mags = np.concatenate(mags_sample) if mags_sample else np.zeros(1)
    stats = {
        "model": args.model,
        "iters": args.iters,
        "offset": OFFSET,
        "target_hw": list(TARGET_HW),
        "camera_key": args.camera_key,
        "episodes_done": done,
        "episodes_skipped_existing": skipped,
        "flow_rms_all_components": float(np.sqrt(sum_sq / max(n_comp, 1))),
        "mag_percentiles_px": {
            "p50": float(np.percentile(mags, 50)),
            "p90": float(np.percentile(mags, 90)),
            "p99": float(np.percentile(mags, 99)),
            "max_sampled": float(mags.max()),
        },
        "versions": {
            "torch": torch.__version__,
            "torchvision": __import__("torchvision").__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "iters_compare": compare_stats,
        "elapsed_s": time.time() - t0,
    }
    print(json.dumps({k: v for k, v in stats.items() if k != "iters_compare"}, indent=2))
    if compare_stats:
        print("ITERS_COMPARE", json.dumps(compare_stats))
    if args.stats_out:
        args.stats_out.parent.mkdir(parents=True, exist_ok=True)
        args.stats_out.write_text(json.dumps(stats, indent=2))
    print(f"PRECOMPUTE_DONE done={done} skipped={skipped}")


if __name__ == "__main__":
    main()
