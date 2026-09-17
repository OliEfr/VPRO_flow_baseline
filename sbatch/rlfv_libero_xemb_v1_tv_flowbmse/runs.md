# run14-lib — job ledger (rlfv_libero_xemb_v1_tv_flowbmse)

`L = L_recon + lambda * mse(tanh(d_flow(z)), clip(flow_{t->t+5}, 3.62 px))`, sideview, offsets [5],
seed 1003, 70k. Comparator: `lam1o5_side` LAM 45408556 → policy 45408565 → **53.52 / 58.06 / 35.38**.
Recipe and rationale: `README.md`. sacct and the slurm logs are the truth; this file is the index.

## Derived constants

| constant | value | source |
|---|---|---|
| pool episodes / frames | 31,658 / 4,865,513 | `meta/info.json`, read 2026-09-05 |
| flow valid pairs | **4,707,223** | frames − 5×episodes; equals probe 45408561's `valid_rows` |
| camera | `observation.images.sideview_image` | the reference teacher's only view |
| teacher episodes | 16,825 | the reference config's episode list, byte-identical |
| RAFT weights md5 | `bc70622e4fb0fd2ccd1e23163318902f` | verified on cluster 2026-09-05 |
| driver md5 | `ed0319db9f7ef19b57b47b22663803f3` | byte-identical to the MimicGen/LIBERO-plus copy |
| `flow_clip_px` | 3.62 | held equal to run10b/run13 |
| `flow_norm_scale` | **1.923420** | stage 2, job 45464504 (full artifact, not the sample) |
| `EXPECT_MANIFEST_MD5` | **a2f99e747653c4120677abb5f6541530** | stage 2, job 45464504 |
| λ (`flow_decoder_weight`) | **7.921905e-03** | stage 4, job 45467501 (= balanced/10). Siblings 7.382417e-02 (MG), 8.007606e-03 (LP) |

## Jobs

| stage | job | state | notes |
|---|---|---|---|
| 1a sample (22 eps, `--iters-compare`) | 45461470 | **COMPLETED** 00:01:47 | 4/4 guards OK; `CLIP_VERDICT_OK`; see below |
| 1b full precompute | 45461760 | **COMPLETED** 01:13:45 | `PRECOMPUTE_ALL_OK` 31,658 shards, **19 GB**; 8 procs finished within a 4% spread (4175-4356 s) |
| 2 verify shards | 45464504 | **COMPLETED** 00:13:49 | `DECODE_ALIGNMENT_OK`, `SHARDS_OK` both identities exact, `DETERMINISM_OK` 20 eps bit-exact |
| 3 assemble twin | 45464914 | **COMPLETED** 00:30:50 | `ASSEMBLE_OK` + `CHECK_POOL_OK`; **328 videos symlinked, 328 shared inodes**; 19 GB real cost |
| 4 calibrate λ (attempt 1) | 45465918 | **FAILED** 00:11:36 | all 9 guards OK; died on the NCCL init barrier — see below |
| smoke 60 steps (1 GPU) | 45466761 | **COMPLETED** 00:13:33 | every guard OK; **`SMOKE_FLOW_OK`**; measured the dataset build at **710 s** |
| 4 calibrate λ (attempt 2) | 45467501 | **COMPLETED** 00:24:04 | `--distributed_timeout_s=5400` fixed it; **λ = 7.921905e-03** |
| 5 teacher 70k seed 1003 | 45468967 | **COMPLETED** 05:18:46 | 12 guards OK; loss 0.002 @70k; ckpts 010000-070000; **flow_loss −87.8% below floor** |
| 6 label export ckpt070000 idx0 | 45468968 | **COMPLETED** 02:48:57 | `LATENT_SHAPE_OK [8]`, 31,658 eps, **no flow columns**, `HF_STUB_OK` |
| 7 probe gate | 45468969 | **GATE_OK** 00:02:23 | MLP R² **0.6130**, ridge **0.3634**, std 0.9868, valid 4,707,223 |
| 8 policy smoke / full 70k | 45468970 / 45468971 | **COMPLETED** 00:04:53 / **12:35:47** | `MIX_LINT_OK`; 0 Auto-scaling; loss 0.229 @70k; ckpts 020000-070000 |
| 9 rollouts 40 × (suite, task) | group `2026-09-07_tv_rollout_sqsh_45468971_…` | **40/40 COMPLETED** | **58.98 / 62.03 / 46.75** |

## Log

- **2026-09-05** — bundle built and deployed. Artifact scripts derived from the LIBERO-plus arm by
  asserted-patch scripts (`patch_verifier_lib.py` 7 patches, `patch_assembler_lib.py` 7 patches);
  the RAFT driver is a byte-identical copy. Downstream cloned from the reference arm by
  `derive_tv_downstream.py` (9 derived + 1 verbatim; `rollout_worker_tv.sh` byte-identical);
  `diff -r` against `rlfv_libero_xemb_v1_tv` shows only the teacher whitelist and this
  directory's own paths. The reference arm was not modified.
- **2026-09-05** — two divergences from the LIBERO-plus sibling worth recording, both forced:
  (1) the twin's videos must be **symlinked**, because the source pool is on `/gpfs/projects` and
  the twin on `/gpfs/scratch` — different filesystems, so `os.link` raises EXDEV. The LP
  assembler catches that and silently falls back to copying, which here would have materialised
  55 GB on a 90%-full scratch without anyone deciding to; the fork makes the mode explicit and
  refuses to fall back. `Path.stat()` follows symlinks, so the verifier's inode proof is unchanged.
  (2) the **lerobot fork is Felix's, not Oliver's**. The LIBERO-plus arm uses Oliver's copy; the
  two are not identical (Oliver's is pi05-patched and lacks Felix's `factory.py` mixer guard) and
  the reference teacher runs Felix's. A new `FORK_CHECK` asserts it at run time.
- **2026-09-05** — the smoke is a **mode of stage 5**, not a separate script, so the smoke and the
  real run execute one guard block rather than two copies that can drift. It runs 60 steps (not
  10) because `FLOW_DIAG` fires at step 50, and that line is the only evidence that the flow
  column survived the dataloader → processor → policy path and that its gradient reaches the
  shared latent — the exact defect that a train smoke, and nothing else, found on MimicGen.

## Stage 1a — sample, job 45461470 (2026-09-05)

Guards: `PROVENANCE_CHECK_OK` (driver md5 `ed0319db…`), `WEIGHTS_CHECK_OK` (raft_large C_T_SKHT_V2,
5,257,536 params, offline), `POOL_CHECK_OK` (**v3.0, 31,658 eps / 4,865,513 fr, sideview 256×256 av1
@20fps, valid pairs 4,707,223**), `CONST_CHECK_OK` (offset 5, grid 32×32, 2 channels, snapshot
`…_flow_3da8dc0_20260902`).

| | p50 | p90 | p99 | max | sample RMS |
|---|---|---|---|---|---|
| **plain LIBERO, sideview** | 0.0403 | 0.2313 | **17.8203** | 34.27 | 1.962434 |
| LIBERO-plus, frontview (45408363) | 0.0371 | 0.8290 | 16.6548 | 31.42 | 2.196179 |
| MimicGen, frontside | 0.0577 | — | 12.106 | — | 1.650974 |

- **`CLIP_VERDICT_OK` — p99 is 4.9× `flow_clip_px` (17.82 vs 3.62 px), so the clip is load-bearing.**
  This pool has the HEAVIEST tail of the three arms. ⚠ LAOF's own LIBERO sigma=0.05 maps to 18.1 px,
  which sits just ABOVE this p99 and would therefore clip ~nothing — reproducing the unclipped
  variant that lost on MimicGen. Keeping 3.62 is both the one-lever choice and the correct one here.
- ⚠ **The sideview distribution is SPARSER than LIBERO-plus's frontview**: p90 is 0.231 px vs 0.829,
  a 3.6× difference, while p99 is slightly higher. Most cells are near-still with a heavy tail —
  more of the flow mass sits in fewer cells than on either sibling. Worth remembering when the
  lambda comes back from stage 4: this is a different target distribution, not just a different scale.
- `SAMPLE_ITERS_12_VS_20 mean|delta|=0.0159 px, worst p99=0.1962 px` against a 17.82 px signal
  ⇒ iters=12 re-derived on THIS pool rather than assumed, as both siblings did.
- ⚠ The sample RMS 1.962434 is **not** the constant to commit. Stage 2 derives `flow_norm_scale`
  from the full artifact; MimicGen's 22-episode spot check was 7.5% off its true value.

## Stage 2 — verify + manifest, job 45464504 (2026-09-05, 13:49)

```
DECODE_ALIGNMENT_OK 5 episodes bit-identical to the LeRobot dataloader
SHARDS_OK files=31658 rows=4865513 valid=4707223 flow_rms=1.923420 p50=0.0426 p99=16.2644
DETERMINISM_OK 20 episodes bit-exact
FLOW_NORM_SCALE 1.923420        MANIFEST_MD5 a2f99e747653c4120677abb5f6541530
```

- **Both row identities land exactly**: 4,865,513 total and **4,707,223 valid** — the latter is the
  same number the reference arm's probe (45408561) reported, so every downstream count is now
  confirmed rather than assumed, and stage 7's exact-equality assert is safe.
- ⚠ **The sample was 2.0% off on the scale and 9.6% off on p99** (RMS 1.962434 vs 1.923420;
  p99 17.82 vs 16.26 px). Small, but it is the reason the constant is taken from the full
  manifest: MimicGen's equivalent spot check was 7.5% off. The clip stays load-bearing either
  way (p99 is 4.5x flow_clip_px).
- `flow_norm_scale` per benchmark: **1.923420** (plain LIBERO, sideview) / 2.187028 (LIBERO-plus,
  frontview) / 1.650974 (MimicGen, frontside). Under `bounded_mse` the loss does not use it --
  the clip is the normalizer -- but it is asserted config-vs-manifest as the cheapest proof that
  the two came from the same build.

## Teacher config generated (2026-09-05)

`make_flowbmse_bundle_lib.py --flow-norm-scale 1.923420` on the login node:
policy keys **55 -> 62 (+7 flow keys, asserted)**, dataset `{repo_id, root}` moved to the twin,
**episode list byte-identical** to the reference's 16,825.

`preflight_config.py` against the deployed `…_flow_3da8dc0_20260902` snapshot: `PREFLIGHT_OK` --
the package honours `flow_loss_shape` + `flow_clip_px`, `CONSTRUCT_OK` with lambda injected, and
**6/6 negative controls raise** (lambda omitted, bounded_mse with clip 0, smooth_l1 with a live
clip, unknown shape, scale 0, bad conditioning name).

## Stage 3 — assemble the flow twin, job 45464914 (2026-09-05, 30:50)

```
NULL_SCAN_CLEAN 0 nulls over 8 data files
ENCODING_TEST_OK  (TYPE_OK / ROUNDTRIP_OK 4096 rows / ORIENTATION_OK / VALID_OK)
META_OK features 14 -> 16       VIDEOS_OK 328 symlinked, 0 already present
STATS_OK mean=[0.01286, 0.10064] std=[1.37522, 2.29278] min=[-93.75, -86.69] max=[93.38, 147.12]
VALID_ROWS 4707223 (expect 4707223)      ASSEMBLE_OK 4865513 rows, 8 data files, 1097s
VIDEOS_IDENTICAL 328 files (328 shared inodes, 0 md5-verified)
POOL_ROWS_OK 200 random rows equal shards; is_pad agrees with is_valid       CHECK_POOL_OK
```

- ⭐ **The symlink route works and keeps the inode proof.** `Path.stat()` follows symlinks, so all
  328 videos report the SOURCE's (st_dev, st_ino) and `VIDEOS_IDENTICAL` passes with zero md5
  reads -- i.e. the twin provably feeds the teacher the same bytes the reference teacher
  (45408556) trained on. Real new cost **19 GB**; a byte-copied twin would have been 55 GB more
  on a scratch already at 90%.
- ⭐ **`NULL_SCAN_CLEAN`: this pool is null-free**, unlike LIBERO-plus (4 corrupt kinova3 episodes
  that forced run13 to derive its row counts). So `frames - 5*episodes = 4,707,223` holds and
  stage 7's exact-equality assert needs no adjustment.
- ⚠ The flow target is **anisotropic**: the v-component's std is 2.29 against u's 1.38, and its
  max is 147 px against u's 93. Sideview vertical motion dominates. Nothing in the objective
  treats the two channels differently, so this is a property of the data, not a defect -- but it
  is worth remembering if the arm behaves unlike its frontview siblings.

## Stage 4 attempt 1 — FAILED on the distributed barrier, job 45465918 (2026-09-06)

**Not a config error. All nine guards printed OK first** (`SNAPSHOT`, `WINDOW`, `CAMERA`,
`BUDGET`, `FLOW`, `SHAPE`, `POOL`, and the config construction with λ injected). The failure is
infrastructural:

```
[rank1..3]: torch.distributed.DistBackendError: is setting up NCCL communicator and retrieving
  ncclUniqueId from [0] ... store->get('0') got error: wait timeout after 600000ms
  at lerobot_train.py:347  accelerator.wait_for_everyone()
```

**Root cause.** `lerobot_train.py:331-347` builds the dataset on **rank 0 only** and parks every
other rank on a barrier immediately afterwards:

```python
if is_main_process:
    logging.info("Creating dataset")
    dataset, eval_dataset = make_train_eval_datasets(cfg)
accelerator.wait_for_everyone()
```

The flow twin carries ~19 GB more parquet than the reference pool, so rank 0's construction ran
past torch's **600 s NCCL default** and ranks 1-3 gave up. The reference teacher (45408556) never
hit this because its pool has no flow column. ⚠ Neither sibling arm hit it either — LIBERO-plus's
twin is larger still, so this is about how long the build takes on THIS filesystem under THIS
contention (four other LIBERO baseline arms were hammering scratch), not a property of the size
alone. Treat it as a robustness bug, not a one-off.

**Fix, and it touches no code.** The fork already exposes `distributed_timeout_s` as a top-level
`TrainPipelineConfig` field wired to `InitProcessGroupKwargs(timeout=...)`
(`configs/train.py:104`, `scripts/lerobot_train.py:293-300`). Stages 4 and 5 now pass
`--distributed_timeout_s=$DIST_TIMEOUT` (default **5400**).

⚠ **It is a launcher argument, not a config key, so `EQUIVALENCE` is structurally blind to it** --
exactly like `steps`, and exactly the class of unguarded lever the MimicGen arm's `SCHEDULE_CHECK`
exists for. It is comparability-**neutral**: it changes only how long a rank waits before raising,
never a weight, an LR or a data order. Recorded here rather than left implicit.

⚠ Secondary finding: `acc_debug` is capped at **MaxSubmitJobsPU=1 / MaxJobsPU=1**, and the other
LIBERO baseline arms running in parallel were holding it. The smoke was therefore submitted to
`acc_ehpc` with the same 1-GPU shape (`-t 01:00:00 --gres=gpu:1 -c 20`) rather than waiting.

## Smoke — job 45466761 (2026-09-06, 13:33), and it earned its keep twice

Guards, all green: `FORK_CHECK_OK` (lerobot resolves to **Felix's** `6ca5209c`, the reference
teacher's fork), `SNAPSHOT_CHECK_OK` (the `3da8dc0` flow tree), `WINDOW_CHECK_OK [0, 5]`,
`CAMERA_CHECK_OK` sideview / aug False, `BUDGET_CHECK_OK` 16,825, `FLOW_CHECK_OK`,
`SHAPE_CHECK_OK` bounded_mse clip 3.62, `FLOW_ARTIFACT_CHECK_OK` (manifest md5 pinned),
`SEED_CHECK_OK` 1003, `EQUIVALENCE_OK`. `LAMBDA_CHECK_OK ... CALIBRATION BAND BYPASSED` —
the deliberate `CALIB_FILE=UNCALIBRATED` escape hatch, recorded as the guard intends.

⭐ **1. The flow objective provably reaches the shared latent.**
```
FLOW_DIAG step=50 g_recon=1.895613e-04 g_flow=3.182166e-04 lambda_balanced=5.956991e-01
          flow_loss=3.033538e-02 g_cos=-0.262960 flow_loss_zero=2.829725e-02
SMOKE_FLOW_OK g_flow=3.1822e-04 reaches the latent
```
This is the check no unit test can make: on MimicGen the flow columns were silently dropped
between the dataloader and the policy by lerobot's `batch_to_transition` allowlist. `g_flow > 0`
means the column arrived AND its gradient reaches `z`. flow_loss sits just above its
predict-no-motion floor, which is exactly right for a ~random head at 60 steps.

⚠ `g_cos = -0.263` at step 50. run10b's smoke showed **-0.278** and its real run came back
**positive throughout** (+0.033 @2k → +0.156 @36k). Same signature; read it at 2k/10k/30k/70k in
the real run rather than treating the smoke value as the arm's sign.

⭐ **2. It measured the thing that killed attempt 1.**
```
01:07:50  Creating dataset
01:19:40  Output dir: ...            => 710 s
```
**710 s > torch's 600 s NCCL default**, so the barrier diagnosis is measured, not inferred, and
`DIST_TIMEOUT=5400` is sized with ~7.6x headroom. The single-process smoke has no barrier, which
is why it completed where the 4-GPU calibration could not — *the smoke was diagnostic precisely
because it does not do the thing that was failing.*

⚠ Budget note: the real teacher will spend ~12 min of its wall clock in this build before step 1.

## Stage 4 attempt 2 — lambda calibrated, job 45467501 (2026-09-06, 24:04)

```
FLOW_DIAG step=50   g_recon=1.111719e-04 g_flow=2.666197e-04 lambda_balanced=4.169680e-01 g_cos=+0.2188
FLOW_DIAG step=500  g_recon=5.591842e-05 g_flow=1.399792e-04 lambda_balanced=3.994767e-01 g_cos=+0.0037
FLOW_DIAG step=1000 g_recon=1.565159e-04 g_flow=8.424360e-04 lambda_balanced=1.857897e-01 g_cos=+0.1585
FLOW_DIAG step=1500 g_recon=2.680956e-04 g_flow=4.294523e-03 lambda_balanced=6.242732e-02 g_cos=+0.1580
FLOW_DIAG step=2000 g_recon=3.171982e-04 g_flow=4.136713e-03 lambda_balanced=7.667881e-02 g_cos=+0.1051
CALIB_REPORT last 10 samples (1550..2000): median 7.9219e-02, p25 6.6212e-02, p75 8.8569e-02
CALIB_LAMBDA_SUGGESTED 7.9219e-02   ->   CALIB_LAMBDA_COMMIT 7.921905e-03
```

- ⭐ **λ lands within 1.1% of the LIBERO-plus sibling** (7.921905e-03 vs run13's 8.007606e-03),
  while MimicGen's is **9.3x larger** (7.382417e-02). That is more than the recorded rule
  predicted: the two LIBERO-family renderings agree to ~1% *despite* a different camera
  (sideview vs frontview), a different pool, a different episode budget and a different flow
  distribution — so on this evidence lambda tracks the **benchmark family / pixel statistics**,
  not the narrower (benchmark, target, architecture) triple. ⚠ Re-calibrating was still correct,
  and the agreement is a post-hoc observation on n=2, not a licence to inherit next time. It does
  suggest the MimicGen-vs-LIBERO gap is about the RENDERER, which is a cheap thing to check.
- ⚠ `lambda_balanced` fell **5.4x across the window** (4.17e-01 @50 -> 7.67e-02 @2000) and was
  still moving at the end — the recorded lesson holds: *a calibrated constant is a snapshot, and
  this one is taken while the thing being measured is still moving.* Expect the realised flow
  share to drift above the nominal 0.10, as it did on run10-mg (0.15-0.25).
- ⭐ **`g_cos` is POSITIVE at every sample** (+0.219, +0.004, +0.159, +0.158, +0.105), reversing
  the smoke's -0.263. Identical to run10b, whose smoke read -0.278 and whose real run ran positive
  throughout. **A smoke's g_cos sign does not predict the run's.**
- By step 2000 `flow_loss` is **0.0077 against a 0.0232 floor (-67%)**, so the objective is
  already biting well before the real run starts.

## Chain submitted (2026-09-06)

`LAMBDA=7.921905e-03 FLOW_NORM_SCALE=1.923420 MANIFEST_MD5=a2f99e747653c4120677abb5f6541530
SKIP_SMOKE=1 bash submit_chain_flowbmse.sh` -> `PRECHECK_OK lambda 1.00x calibrated`.

⚠ **`SKIP_SMOKE=1`, and why that is not a hole.** A smoke passed on this exact config 20 minutes
earlier (45466761); the only difference was the nominal lambda. Nothing is left unguarded,
because the smoke is a MODE OF STAGE 5 rather than a separate script — job 45468967 re-executes
the identical guard block, now with the real lambda through `LAMBDA_CHECK`, before it trains a
single step. What was skipped is the 60-step rehearsal, not the checks. (Also forced: `acc_debug`
is capped at 1 job/user and a sibling arm was holding it.)

Mix: `rlfv_libero_xemb_v1__policy5__lam1o5_flowbmse.pooled.yaml`, 4 sources repointed at the
flowbmse export, sha256 `e1f545717b0075fc`, `MIX_OK`.

## Stage 5 — teacher, job 45468967 (2026-09-06, 05:18:46)

All **12 guards OK** on the real run, including `SCHEDULE_CHECK_OK steps=70000` (the genuine
assert this time, not the smoke bypass), `LAMBDA_CHECK_OK lambda=0.007921905 (1.00x calibrated)`,
`SEED_CHECK_OK effective_seed=1003`, `FORK_CHECK_OK` (Felix's fork) and `EQUIVALENCE_OK`.

Cost **1.27x** the reference teacher (5:18:46 vs 45408556's 4:11:05). Siblings measured 1.20x
(run10b) and 1.22x (run13), so the flow decoder's overhead is a little higher here — plausibly
the ~12 min dataset build plus GPFS contention from four sibling arms, not the head itself.
Final loss **0.002 @70k**, identical to the reference's.

### ⭐ The auxiliary objective reached the 8-d latent

`flow_loss` vs `flow_loss_zero` (its predict-no-motion floor):

| step | 50 | 2,000 | 10,000 | 20,000 | 30,000 | 40,000 | 50,000 | 60,000 | 70,000 |
|---|---|---|---|---|---|---|---|---|---|
| flow_loss | 3.09e-02 | 1.14e-02 | 6.32e-03 | 5.88e-03 | 4.39e-03 | 2.78e-03 | 3.42e-03 | 4.06e-03 | 3.39e-03 |
| floor | 2.77e-02 | 2.32e-02 | 2.39e-02 | 3.17e-02 | 2.16e-02 | 2.54e-02 | 2.45e-02 | 2.72e-02 | 2.78e-02 |
| **vs floor** | **+11.6%** | −50.7% | −73.5% | −81.4% | −79.7% | −89.1% | −86.1% | −85.1% | **−87.8%** |

The head is `latent_only` and has no frame to read, so beating the floor is possible ONLY if `z`
carries the motion. It also doubles as the live collapse detector this trainer otherwise lacks
(it never emits `latent_std`), and it never degraded.

⚠ **−87.8% is below both bmse siblings** (run13 −94.5%, run10b −95.6%) and only modestly above
the refuted smooth_l1 arm (run10-mg −84.5%). The objective bit, but less hard than on either
frontview benchmark. Candidate explanation, untested: the sideview flow is SPARSER (stage 1a
p90 0.231 px vs LIBERO-plus 0.829) and anisotropic (stage 3: v-std 2.29 vs u-std 1.38), so more
of the target is near-still and the achievable reduction is smaller. Record it as an observation;
do not report it as a cause.

### ⚠ g_cos goes NEGATIVE late — a first for this family

−0.192 @50 → **+0.141 @2k → +0.060 @10k → +0.112 @20k → +0.022 @30k → +0.039 @40k → +0.005 @50k
→ −0.035 @60k → −0.040 @70k**.

run13's ran positive throughout, decaying to ~0. Ours crosses back below zero for the last ~15%
of training, i.e. the flow gradient ends up very slightly OPPOSED to reconstruction at the shared
latent. The magnitudes are tiny (|g_cos| < 0.04, essentially orthogonal), so this is a curiosity
rather than a finding — but it is exactly the kind of in-run signal that cannot be recovered
after the fact, and on run10b the in-run signal was the ONLY one that tracked SR. Noted before
any SR exists.

### ⚠ lambda drifted, as the rule predicts

`lambda_balanced` ended at **4.62e-02** against the **7.92e-02** it was calibrated at, so the
realised flow share ran ≈**0.17** rather than the nominal 0.10 — squarely inside the 0.15-0.25
band run10-mg recorded. *A calibrated constant is a snapshot taken while the thing being measured
is still moving.*

## Stage 6 — export, job 45468968 (2026-09-06, 02:48:57)

`LABELER_MD5_CHECK_OK` · `VIEW_KEYS_OK [sideview]` · `FLOW_CKPT_CHECK_OK` (use_flow_decoder=True,
bounded_mse, clip 3.62, norm_scale 1.92342, **lambda 0.007921905 committed into the checkpoint**,
latent [1, 8]) · `LATENT_SHAPE_OK [8] episodes 31658` · **no flow columns** in the labeled root ·
all four cameras preserved · `HF_STUB_OK`.

**02:48:57 against the reference export's 02:50:59 — 1.4% FASTER.** Expected and worth stating:
the export runs the IDM encoder only, never invokes the flow decoder, and reads the ORIGINAL
(non-flow) pool. The flow head's decoder-side parameters are discarded here, which is precisely
why everything downstream of this stage stays byte-comparable to the reference arm.

## Stage 7 — probe gate, job 45468969 (2026-09-06, 02:23) — **GATE_OK**

| probe / target | run14-lib flow | reference `lam1o5_side` | Δ |
|---|---|---|---|
| mlp / current_action | **0.612958** | 0.525931 | **+0.087027** |
| mlp / future_action_mean | **0.600210** | 0.505585 | **+0.094625** |
| ridge / current_action | **0.363387** | 0.333830 | **+0.029557** |
| ridge / future_action_mean | **0.336941** | 0.310918 | **+0.026023** |
| latent std | 0.9868 | 1.6971 | −0.7103 |
| valid rows | 4,707,223 | 4,707,223 | **exact** |

- ⭐ **Both probes move in the SAME direction (up), on all four targets.** That is the opposite of
  the run10-mg / DINO signature (MLP up, ridge down) which twice preceded an SR drop, and it is
  also unlike run10b (MLP +0.0759, ridge −0.0612 — and SR still went UP). So the two-probe
  disagreement rule simply does not fire here; it says nothing either way.
- ⚠ **This is NOT an SR forecast and must not be reported as one.** Probe R² has misranked SR
  seven times on this project, and on LIBERO-plus it has been *anti*-correlated with SR among
  working teachers (run3 0.5941 → 62.10 beat run4 0.6406 → 60.14 and run7 0.6212 → 60.87). The
  gate is a collapse detector; it passed, so the policy proceeds. Pre-registering that here,
  before any SR exists.
- ⚠ **Latent std FELL to 0.9868 from the reference's 1.6971 (−42%)**, the opposite of run10b where
  it rose (1.8727 vs arm A's 1.3545). Still **4.9x the 0.2 gate**, so this is compaction, not
  collapse — but it is a real difference from the MimicGen sibling and it is on record before SR.
- The MLP needed **66 epochs** to converge vs the reference's **56**: the flow-supervised latent is
  slightly harder to read, consistent with run10-mg's "richer but more entangled" reading (82 vs
  39 there), though far less pronounced.

## Stage 8 — policy, jobs 45468970 (smoke) + 45468971 (full), 2026-09-06/07

`MIX_LINT_OK 4 sources` -> the flowbmse labeled root. `steps=70000`,
`scheduler_decay_steps=69900`, `optimizer_lr=0.0002`, batch 64 / effective 64 — the reference
recipe field for field. Run name follows the naming contract the untouched register / rollout /
aggregate stages glob on:
`45468971_rlfvxemb_lam1o5_flowbmse_policy5_latent_smolvla_state_never_full_1gpu_withvideo_lam1o5_flowbmse_h5_legacy_lr2e4_70k_lamseed1003`.

- ⭐ **12:35:47 against the reference policy 45408565's 12:34:37 — 70 seconds apart**, and
  **`Auto-scaling` count = 0**. The two policies are step-comparable, which is the property the
  SR comparison rests on.
- Final train loss **0.229 @70k** vs the reference's 0.34. ⚠ Lower policy training loss is NOT
  evidence of better SR and must not be reported as such — it says the latent stream is easier to
  fit, which is the same thing the probe said. Both are upstream proxies; the 40-task rollout is
  the measurement.
- Checkpoints 020000 / 040000 / 060000 / 070000; the rollout protocol reads **070000**, matching
  the reference.

## RESULT — run14-lib complete, 2026-09-07

| arm | total | non-holdout | holdout | 10 | goal | object | spatial |
|---|---|---|---|---|---|---|---|
| **FLOW** (LAOF bounded-MSE, sideview) `45468971` | **58.98** | 62.03 | 46.75 | 27.8 | 69.9 | 69.6 | 68.6 |
| **SIDE** reference (no flow, sideview) `45408565` | **53.52** | 58.06 | 35.38 | 31.7 | 64.2 | 53.9 | 64.3 |
| **Δ FLOW − SIDE** | **+5.45** | +3.97 | **+11.37** | −3.9 | +5.7 | **+15.7** | +4.3 |

Paired per task, n=40: **Δ = +5.45, paired SE 3.16, z = +1.73**.
For context in the same table: SV frontview 62.65, DV dual-view 62.38, DINO sideview 59.35.
FLOW − SV = −3.67 (SE 2.86), FLOW − DV = −3.40 (SE 2.94).

### ⚠⚠ How to report this: a positive lean that the per-task data does NOT corroborate

**Sign test over the 40 paired tasks: 22W / 17L / 1T, exact two-sided p = 0.52.**

That is the number that decides the wording. The +5.45 aggregate is **not** a consistent
per-task effect — it is a few large swings in both directions:

| biggest gains | | biggest losses | |
|---|---|---|---|
| libero_object:t5 | **+56** | libero_10:t2 | **−31** |
| libero_spatial:t3 | +46 | libero_10:t5 | −30 |
| libero_object:t2 | +39 | libero_object:t4 | −26 |
| libero_goal:t9 | +39 | libero_10:t7 | −18 |

Compare the shape of a result that WAS consistent: MimicGen DINO's negative was 1W/8L/1T
(p=0.039) on a smaller mean. Ours is the opposite shape — a larger mean with no reliable sign.

**So: "LAOF's flow supervision scores +5.45 pp over its matched no-flow teacher on LIBERO
(z = +1.73), but the per-task sign test is 22/17/1 (p = 0.52), so the effect is not distinguishable
from a favourable draw at this power."** Do **not** write "flow wins on LIBERO". The pre-registered
power note stands: paired SE ≈ 3.16 pp means only |Δ| ≳ 6.4 pp is a two-sigma effect, and LAOF's
own claimed +4.2 pp would have landed at ~1.3σ here.

⚠ **Single seed on both sides.** SIDE and FLOW are one teacher seed and one eval seed each. The
SV/DV rows carry two eval seeds and spread only ±0.37 / ±0.05 on total, so *eval*-seed noise is
small — but that says nothing about *teacher*-seed noise, which is the axis that produced a
total collapse at seed 1000 on this very benchmark. A second teacher seed is the cheapest
discriminator if this number needs to be load-bearing in the paper.

⚠ **libero_10 is the one suite that regressed** (−3.9), and it supplies three of the four biggest
per-task losses. The gain is concentrated in **object (+15.7)** and, strikingly, in **holdout
(+11.37 vs +3.97 non-holdout)** — flow supervision helped most on the held-out tasks. Neither
pattern was pre-registered; treat both as observations to check on another arm, not findings.

### What the upstream signals said, and whether they were right

| signal | said | outcome |
|---|---|---|
| in-run `flow_loss` vs floor | −87.8% (weaker than both siblings' −94.5/−95.6) | SR still went up |
| probe MLP R² | **+0.087** (0.6130 vs 0.5259) | direction correct |
| probe ridge R² | **+0.030** (0.3634 vs 0.3338) | direction correct |
| latent std | **0.987, DOWN 42%** from 1.697 | did not predict a loss |
| policy train loss | 0.229 vs 0.34 | direction correct |

⭐ **First arm in this family where both probes agreed AND the SR moved the same way.** That is
one datapoint, not a rehabilitation of the probe: it has misranked SR seven times here, and on
LIBERO-plus it is anti-correlated with SR among working teachers. Worth noting that the *only*
signal that pointed the wrong way was **latent std**, which fell 42% — on run10b it rose. So
"compaction is bad" is refuted as a rule by this arm.

## Closing checks (2026-09-07)

- **Export**: `total_episodes 31658`, latent shape `[8]`, **no flow columns**, 55 GB, at
  `/gpfs/scratch/ehpc637/oliver_hausdorfer/runs_lerobot/latent_labels/libero_allemb_fourcam_fullfail_lam1o5_flowbmse_45468967_ckpt070000_idx0_labeled`.
- **Reference arm untouched**: no `.sh` / `.py` under `rlfv_libero_xemb_v1_tv` modified. (Its
  `tv_rollout_*.{csv,json}` outputs carry a 2026-09-05 23:09 mtime — written by another session's
  aggregate, before this arm's rollouts existed. This arm's `aggregate_tv.py` writes to its OWN
  directory.)
- **`derive_tv_downstream.py --check` → `DOWNSTREAM_CHECK_OK`**, with
  `rollout_worker_tv.sh = reference + 1 registry block ['45468971']`.
- **All 12 jobs charged `ehpc637`.** Chain cost **45.2 GPU-h** excluding the 40 rollouts
  (≈13 GPU-h more) ⇒ **≈58 GPU-h ≈ 2.3 khours**, matching the plan's ≈57 GPU-h estimate.
- Results copied off-cluster to `~/libflow_watch/results/` on st-07 (durable, outside any git
  worktree). The hourly cron watcher has been retired now that every job is terminal.

### ⚠ Two bugs found in this bundle's OWN `--check`, both fixed

Worth recording because both are the "a gate that cries wolf gets ignored" failure mode:

1. **The worker was reported as DRIFTED after a normal registration.** `register_tv_policy.py`
   appends a POLICY_ID block when the policy completes, so byte-identity is the right test only
   BEFORE registration. The check now accepts "reference + N complete registry blocks".
2. **The first fix was itself wrong**: it validated the inserted block at fixed 4-line offsets,
   but `difflib` is free to align the insert **rotated by one** — it reuses the preceding block's
   `;;` as the anchor, so the extra lines came back as `[";;", "45468971)", "POLICY_SHORT=",
   "RUN_DIR="]`. The check now classifies inserted lines by KIND and counts them, which is
   alignment-proof. *A structural check that assumes a diff tool's alignment is checking the
   diff tool, not the file.*
   (Also: the worker was being checked twice — once by the generic exact-compare loop and once by
   the dedicated block — so it double-reported. The generic pass now skips it.)
