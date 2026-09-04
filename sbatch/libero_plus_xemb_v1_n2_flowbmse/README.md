# LIBERO-plus run13 — LAOF-style flow arm, bounded-MSE loss

The LIBERO-plus sibling of MimicGen **run10b**. Same objective, second benchmark:

```
L = L_recon + lambda * mse( tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px) )
```

Everything else is **run3** (ours, single-view): 31,188 teacher episodes, frontview only, `[0, 5]`
window, 8-d continuous latent, 100k steps, seed 1000, and the same 400-demo / 31,188-latent policy
mix. Stage 5's `EQUIVALENCE` asserts that field by field against run3's own config, allowing
exactly the 7 flow keys.

## Why this arm

run10b answered *"does LAOF's loss shape matter?"* on MimicGen: **yes** — +0.0400 SR over
run10-mg's `smooth_l1` arm at both checkpoints (z +1.99 / +1.94). But against the **no-flow**
comparator it was only +0.014 / +0.020, about 1σ. A ~1σ effect on one benchmark is a hint, not a
result.

LIBERO-plus is the right second benchmark for three reasons: it is where our latent lever is
largest (+12.31 pp over the matched no-video baseline), it is the benchmark family LAOF itself
reports on (+4.2 pp), and its five perturbation dimensions let a motion-supervision effect show up
as a *pattern* across dims rather than a single scalar.

⚠ **What this does and does not price.** Our two losses live in different spaces (pixel
reconstruction + a raw-flow head) where LAOF's LIBERO stack computes both in one frozen-DINOv2
feature space, which is why they need no loss weight and we must calibrate one. That divergence is
not closable without rebuilding the LAM and it is **not** what this arm moves. See the `laof` brain
page.

## One lever, not two

| | run10b (MimicGen) | run13 (this arm) |
|---|---|---|
| `flow_loss_shape` | `bounded_mse` | **same** |
| `flow_clip_px` | 3.62 | **same** |
| `flow_decoder_conditioning` | `latent_only` | **same** |
| stride / grid / model | 5 / 32×32 / raft_large iters=12 | **same** |
| benchmark | MimicGen frontside | LIBERO-plus frontview |
| camera key | `observation.images.frontview` | `...frontview_image` (**suffixed**) |
| teacher schedule | 70k | **100k** (LIBERO-plus n2 standard) |
| teacher episodes | 9,750 | **31,188** |
| λ | 7.382417e-02 | **re-calibrated** (stage 4) |
| flow artifact | 3.12 M pairs | **7.23 M pairs** |

## Measured on THIS pool, not inherited

Sample job `45408363` (22 episodes spread across the pool, `--iters-compare`):

| | LIBERO-plus | MimicGen |
|---|---|---|
| flow p50 | 0.0371 px | 0.057 px |
| p90 | 0.829 px | 0.49 px |
| **p99** | **16.65 px** | 11.73 px |
| max sampled | 31.42 px | 32.6 px |
| RMS (22-ep sample) | 2.196 | 1.651 (full artifact) |

- **`flow_clip_px = 3.62` is load-bearing here** — p99 is 4.6× the clip, so the tail genuinely
  clips and the arm does not degenerate into unclipped MSE.
- **`iters=12` re-justifies itself**: 12-vs-20 differs by mean 0.0167 px, worst p99 0.354 px,
  against a 16.65 px signal — 0.1%, the same verdict MimicGen reached.
- ⚠ **Do not commit `flow_norm_scale` from this sample.** MimicGen's 22-episode spot check gave
  1.777 against a true 1.650974 — 7.5% off. Stage 2 measures it over all 48,103 shards.

### The open question this arm deliberately does not answer

LIBERO-plus's flow tail is **heavier** than MimicGen's, so LAOF's own LIBERO σ=0.05 (18.1 px at our
diagonal) sits just *above* this pool's p99 — nearly the right scale, but it would clip ~nothing and
so reproduce the unclipped variant. We keep 3.62 px so run13 vs run10b moves the benchmark and not
the objective. **Whether 18.1 px would do better on this pool is untested**, and it is the cheapest
follow-up available (one teacher, no re-precompute), because the knob ablation put unclipped MSE
2.2 points *above* clipped on the intrinsic ceiling (79.2% vs 77.0%) while risking the
optimization blow-up that motivated clipping in the first place.

## Stages

| # | script | resources | measured / expected |
|---|---|---|---|
| 1 | `01_precompute_flow.sh` | 4 GPU, 8 procs, `-t 6h` | ~2.4 h, 33 GB of shards |
| 2 | `02_verify_shards.sh` | 1 GPU, `-t 3h` | writes `manifest.json`, prints `FLOW_NORM_SCALE` |
| 3 | `03_assemble_pool.sh` | CPU, `-t 6h` | ~32 GB twin, videos hardlinked |
| 4 | `04_calibrate_lambda.sh` | 4 GPU, `-t 1.5h` | writes `CALIB_LAMBDA_COMMIT.txt` |
| 5 | `05_train_lam_flowbmse.sh` | 4 GPU, `-t 14h` | ~7 h (run3 6:07:33, flow +20% on MimicGen) |
| 6 | `06_label_export_flowbmse.sh` | 1 GPU, `-t 12h` | ~5.5 h (run3 5:21:14) |
| 7 | `07_probe_flowbmse.sh` | 1 GPU, `-t 1h` | ~5 min |
| 8 | `08_train_policy_run13.sh` | 2 GPU, `-t 30h` | ~21 h (run3 18:36:12, run7 20:35:25) |
| 9 | eval on st-07 | — | 1,942-ep sweep @60k and @80k, ~2.3 h each |

**Order matters and is enforced, not documented:** stage 3 refuses to run without stage 2's
manifest; stages 4 and 5 refuse to run while `EXPECT_FLOW_NORM_SCALE` / `EXPECT_MANIFEST_MD5` are
still `FILL_ME_FROM_STAGE2` sentinels; stage 5's `LAMBDA_CHECK` refuses to run without stage 4's
receipt. **There is no `graft` stage** — that exists on MimicGen only because its teacher pool
(frontview/sideview) differs from its policy pool (agentview/wrist). LIBERO-plus's labeled root
carries all four cameras, so the policy reads it directly.

## Provenance — what was copied, what was written, what was NOT touched

| file | origin |
|---|---|
| `artifact/precompute_raft_flow.py` | **byte-identical** copy of `vpro_mimicgen_eval/conversion/precompute_raft_flow.py` (md5 `ed0319db9f7ef19b57b47b22663803f3`, asserted by stage 1's `PROVENANCE_CHECK`). CLI-portable; only `--pool-root/--out-dir/--camera-key` differ. |
| `artifact/verify_flow_artifact_lp.py` | derived from the MimicGen verifier by `artifact/patch_verifier.py`, 7 asserted patches (camera key, `$TORCH_HOME`, inode-first video identity, repo_ids). Source md5 `7c2748b0cebabdd088015641b30e9b0b`. |
| `artifact/assemble_flow_pool_lp.py` | **new.** Replaces `make_flow_pool.py` — see below. |
| `artifact/test_flow_encoding.py` | **new.** Proves the assembler's encoder is arrow-equal to lerobot's own writer. |
| `libero_plus_lam_flowbmse_train_config.json`, `mix_run13_flowbmse.yaml` | generated by `make_flowbmse_bundle_lp.py` from run3's, with asserted minimal deltas |
| `latent_smolvla_libero_plus_policy_config.json`, `label_episodes.json` | verbatim copies of run3's (md5 `2cc482cd…` / `b3a4b697…`) |
| `06`/`07`/`08` | derived from run7 (dino)'s by `derive_downstream_stages.py`, asserted patches + a residue sweep |
| model code | the **already-deployed** `code/lerobot_policy_lam_plain_flow_3da8dc0_20260902` snapshot — run10b's. `bounded_mse` is a config value in it, not a code path, so **no model code was written or changed for this arm.** |

**Verified untouched:** the MimicGen flow bundles (`..._flow_zo`, `..._flow_bmse`), the
`vpro_mimicgen_eval` conversion drivers, every `libero_plus_xemb_v1_n2*` sibling bundle, and the
source pool `libero_plus_xemb_v1`.

### Why `assemble_flow_pool_lp.py` instead of `make_flow_pool.py`

`make_flow_pool.py` calls the pinned fork's `modify_features`, which (a) `shutil.copy`s every video
and (b) round-trips each data file through pandas. Both are wrong for this pool:

- **(a)** libero_plus_xemb_v1's 169,840 videos are **already hardlinks** into two other dataset
  trees — `du` reports 88 GB but the pool cost group scratch ~0.02 TB. Copying would materialise
  ~87 GB to duplicate files the twin does not modify. Hardlinking is what the source pool itself
  does, and it makes video identity provable by **inode** rather than by re-reading 174 GB.
- **(b)** Episodes 36094–36097 carry Arrow **NULLs** (not NaN) in four state columns, which already
  destroyed one label export on this pool. pyarrow appends columns to the existing arrays
  zero-copy, so every original column, its nulls and its exact type survive; pandas would re-infer
  them.

Fidelity is matched to the MimicGen twin that already trains — `list<element: list<element:
list<element: halffloat>>>` [32,32,2], `_is_valid` as a **scalar** int8 (info.json says shape `[1]`;
the parquet column is not a list — that asymmetry is copied deliberately), SNAPPY, source row
groups preserved one-for-one, and `meta/episodes/**` gains no flow columns because the MimicGen
twin has none either (measured: 157 columns in both).

⚠ **The brain's `mimicgen-flow-baseline` page estimates "182 B/row ⇒ ~0.6 GB of parquet" for the
flow column. That is wrong by ~23× against the artifact that was actually built** — the deployed
MimicGen twin's first data file is 1,828.6 MB for 428,195 rows, i.e. ~4.27 kB/row after SNAPPY.
The 32 GB figure above comes from the deployed twin, not from that estimate.

## Traps specific to this arm

- **torchcodec fails to load in `rlfv2` unless `ffmpeg/7.0.1-gcc` is module-loaded and
  `$ENV_DIR/lib` is on `LD_LIBRARY_PATH`.** The error reads `Could not load
  libtorchcodec_core4.so` and looks like a broken environment. It is not. Every stage here does
  the module load; a hand-run python on a login node must too.
- **RAFT weights must be staged.** Compute nodes are offline. The 21 MB
  `raft_large_C_T_SKHT_V2-ff5fadd5.pth` lives at `$SCRATCH/cache/torch/hub/checkpoints/`
  (md5 `bc70622e4fb0fd2ccd1e23163318902f`, rsynced from st-07 via `transfer1.bsc.es` on
  2026-09-04, verified loading offline: 5,257,536 params). Stage 1's `WEIGHTS_CHECK` fails closed.
  ⚠ The MimicGen bundle's README says "no RAFT is needed on the cluster" — true there, because that
  precompute ran on st-07. It is **false for this arm**.
- **The camera key is suffixed.** `observation.images.frontview_image`, not MimicGen's
  `observation.images.frontview`. The MimicGen flow bundle's `CAMERA_CHECK` asserts the *unsuffixed*
  key, so a careless clone fails closed — but the *verifier's* `CAM` constant would have silently
  read the wrong camera, which is why `patch_verifier.py` asserts that replacement applies.
- **`VIEW=flowbmse` is not a camera selector.** `CAM_MODE=single` drives the camera guard. Folding
  them would make `VIEW` take the two-camera branch and assert the wrong wiring — the same split
  the dino arm had to introduce. `VIEW` also feeds stage 6's run-dir glob, so stage 5's and stage
  6's must agree.
- **The probe is a collapse detector, not a quality gate.** Probe R² has misranked working teachers
  on this benchmark four times (dual-view, CLAM, DINO, and both flow arms). run10b is the sharpest
  case: its ridge probe came in *below* its comparator and its SR came in *above*. Do not cancel
  stage 8 because stage 7's R² is under run3's 0.5941.
- **λ is not in the config JSON, by design.** The CLI is its only source, so a dropped flag fails
  instead of training at a stale weight. On resume it is re-checked against the checkpoint's own
  committed value, because `--policy.flow_decoder_weight` stays live across `--resume` and would
  otherwise silently create a two-regime training history.
- **`lint_bundle.py` does not cover this arm.** Its `MIX_FILES` list is hardcoded to run1–run4 and
  its LAM-config loop is `for view in ("single", "multi")`, so — exactly as for run7 — a cloned
  arm is guarded only by its own in-script `MIX_LINT` and `EQUIVALENCE`.

## Related

- `mimicgen-flow-baseline` (run10-mg + run10b), `laof`, `libero-plus-xemb-v1-runs`,
  `libero-plus-dino-baseline` (the clone template), `libero-plus-eval-workflow`,
  `lam-findings` (the two-probe rule and why R² is not SR).
