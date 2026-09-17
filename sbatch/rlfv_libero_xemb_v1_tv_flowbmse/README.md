# run14-lib — LAOF flow baseline (bounded-MSE) on plain LIBERO

    L = L_recon + lambda * mse( tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px) / 3.62 )

The third-benchmark port of the LAOF motion-supervision baseline: our LAM plus a dedicated
optical-flow decoder that reads the latent **and nothing else** (LAOF's `FlowDecoder_WOX1`).
Ports [arXiv 2511.16407](https://arxiv.org/abs/2511.16407) (CVPR 2026).

## The comparison, and why it is one lever

| | LAM | export | probe | policy | rollouts total / non-holdout / holdout |
|---|---|---|---|---|---|
| **reference `lam1o5_side`** | 45408556 | 45408559 | 45408561 (R² 0.5259) | 45408565 | **53.52 / 58.06 / 35.38** |
| **this arm `lam1o5_flowbmse`** | 45468967 | 45468968 | 45468969 (R² 0.6130) | 45468971 | **58.98 / 62.03 / 46.75** |

nact10, ckpt070000, 40 tasks × 100 episodes, eval seed 1000, paired per-task SE ≈ 3.2 pp.

This arm replaces **exactly two stages** — the teacher (`05_…`) and the label export (`06_…`).
Everything downstream is the reference arm's own code, cloned by `derive_tv_downstream.py` with
per-file asserted replacement counts; the only deltas are the teacher-name whitelist and
constants naming this directory. `rollout_worker_tv.sh` is byte-identical.
`python3 derive_tv_downstream.py --check` re-proves that at any time.

The teacher config is generated from the reference's by `make_flowbmse_bundle_lib.py`, which
asserts the diff is exactly **7 flow keys + `dataset.{repo_id,root}`** — episode list
byte-identical. Stage 5's `EQUIVALENCE` guard re-checks it on the cluster at submit time.

## Sibling arms

| arm | benchmark | loss | teacher | result |
|---|---|---|---|---|
| run10-mg | MimicGen | smooth_l1 | 45069925 | 0.164 / 0.180 vs arm A 0.190 / 0.200 — **below** |
| run10b | MimicGen | **bounded_mse** | 45347502 | **0.204 / 0.220** — first flow arm to beat its comparator |
| run13 | LIBERO-plus | **bounded_mse** | 45415659 | probe 0.6836; policy 45418140 — SR pending |
| **run14-lib** | **plain LIBERO** | **bounded_mse** | 45468967 | **58.98 vs 53.52 = +5.45** (z +1.73); sign test 22W/17L/1T p=0.52 |

`bounded_mse` is the variant that exists on both other benchmarks and is the more faithful port
(LAOF's objective is MSE against a bounded target). The 2026-09-02 loss-geometry investigation
found the unbounded `smooth_l1` variant spends 68.5% of its gradient budget fitting the sign of
sub-pixel RAFT/AV1 noise, which is why it lost.

## Stages

Artifact stages 1–4 are **deliberately not chained**: each produces a constant the next *pins*.
Pinning rather than reading live is what detects a rebuilt artifact silently replacing a
calibrated one, and the 0.33×–3× lambda band is what catches a slipped digit.

| # | script | what it produces |
|---|---|---|
| 1a | `SAMPLE=1 01_precompute_flow.sh` | `CLIP_VERDICT`, magnitude percentiles, iters 12-vs-20 |
| 1b | `01_precompute_flow.sh` | 31,658 fp16 shards (~19 GB), 8 procs / 4 H100 |
| 2 | `02_verify_shards.sh` | `manifest.json` → **FLOW_NORM_SCALE**, **MANIFEST_MD5** |
| 3 | `03_assemble_pool.sh` | the flow twin pool (videos **symlinked**) |
| 4 | `04_calibrate_lambda.sh` | **CALIB_LAMBDA_COMMIT.txt** = median(λ_balanced, last quarter)/10 |
| 5–9 | `submit_chain_flowbmse.sh` | smoke → LAM 70k → export → probe gate → policy smoke → policy full |
| 10 | `auto_after_policy_tv.sh` | register → 40 rollouts → `aggregate_tv.py` |

Between 2 and 4: `make_flowbmse_bundle_lib.py --flow-norm-scale <stage 2's value>` (login node).

## What is LIBERO-specific here — the change list a fourth port would need

| constant | value | why it is not portable |
|---|---|---|
| camera | `observation.images.sideview_image` | the reference arm is **sideview**-only; both siblings use a frontview key, and LIBERO suffixes with `_image`. A stale LIBERO camera literal already cost this project 5 h of queue. |
| pool | `libero_allemb_four_cam/full_with_failures` in **Felix's read-only tree** | 31,658 eps / 4,865,513 frames / **4,707,223** valid pairs |
| teacher budget | 16,825 episodes | the reference's lam1 pooled subset |
| schedule | **70k**, ckpt070000 | LIBERO-plus is 100k. `steps` is a CLI arg, so `EQUIVALENCE` is blind to it — hence a separate `SCHEDULE_CHECK`. |
| seed | **1003** | ⚠ **inverts both siblings' negative control.** Seed 1000 collapsed on LIBERO single-view (45342722: R² −0.069, std 0.220) while its loss looked normal at 0.004, so the reference teacher is 1003. |
| λ | re-calibrated by stage 4 | 7.38e-02 (MimicGen) vs 8.01e-03 (LIBERO-plus) under an identical rule — 9.2× apart |
| `flow_norm_scale` | stage 2's manifest value | never a sample: MimicGen's 22-ep spot check was 7.5% off |
| videos in the twin | **symlinked** | source on `/gpfs/projects`, twin on `/gpfs/scratch` — separate filesystems, so the siblings' hardlinks raise EXDEV |
| lerobot fork | **Felix's** `6ca5209c` | ⚠ diverges from the LIBERO-plus arm, which uses Oliver's. The two are NOT identical (Oliver's is pi05-patched, Felix's has an extra `factory.py` mixer guard). The reference teacher runs Felix's, so this arm must too, or "flow" is not the only lever. Asserted by `FORK_CHECK`. |

Held constant across all three arms, on purpose: `flow_loss_shape=bounded_mse`, `flow_clip_px=3.62`,
`latent_only` conditioning, stride 5, the 32×32 grid, `raft_large` `iters=12`.

## Reading the result

- **Power.** Paired per-task SE ≈ 3.2 pp on 40 tasks, so only |Δ| ≳ 6.4 pp is a two-sigma effect.
  LAOF's own claimed +4.2 pp would land at ~1.3σ here. **An underpowered null is underpowered,
  not "no effect."**
- **The in-run signal is part of the result and cannot be recovered afterwards.** Read
  `flow_loss` against `flow_loss_zero` (its predict-no-motion floor) at ~2k/10k/30k/70k. Because
  the head is `latent_only` with no frame to read, beating that floor is *only* possible if `z`
  carries the motion — it is simultaneously proof the objective arrived and a live collapse
  detector (this trainer never emits `latent_std`). Siblings reached −94.5% and −95.6%.
- **Do not read probe R² as an SR forecast.** It has misranked teachers seven times on this
  project. On run10b the pre-registered ridge rule said stop, the override was right, and SR came
  in +0.04 better at both checkpoints. The gate here is collapse-only (R² ≥ 0.30, std ≥ 0.2).

## Open questions

- `flow_clip_px = 3.62` is held fixed so the cross-benchmark comparison moves one lever, but it
  was derived for a 256-px diagonal and never tuned per pool. Stage 1a's `CLIP_VERDICT` only
  confirms it is *load-bearing*, not that it is *right*.
- `flow_loss_zshuf` — the latent-permuted-across-batch control — was called blocking in the
  2026-08-25 audit and still does not exist on any arm. Until it does, "the latent provably
  carried the motion" rests on a floor with no shuffle control. It is recoverable offline against
  a checkpoint.
- Sideview is the *weak* view on this benchmark (53.52 vs frontview 62.65 and dual-view 62.38).
  Whether flow supervision behaves differently on a stronger view is untested.
