# run13 (LIBERO-plus flow bounded-MSE) — run registry

One row per submitted job, in order. Fill realised wall clock and the terminal marker as each
lands. Constants derived by a stage go in **Derived constants** below, because the next stage
asserts them.

## Jobs

| stage | job | state | wall | result |
|---|---|---|---|---|
| 1 sample (`SAMPLE=1`) | `45408363` | **COMPLETED** | 0:01:43 | `SAMPLE_OK`, `CLIP_VERDICT_OK`; p50 0.0371 / p90 0.8290 / p99 16.6548 / max 31.42 px; sample RMS 2.196179; iters 12-vs-20 mean\|Δ\| 0.0167 px, worst p99 0.3541 px. All 4 guards passed first submission. |
| 1 full precompute | `45408594` | **COMPLETED** | 1:55:24 | `PRECOMPUTE_ALL_OK` — 48,103/48,103 shards, no stray `.tmp.npy`, **29 GB**. 8 procs / 4 H100 ⇒ ≈7.7 GPU-h. Aggregate ≈1,057 pairs/s (≈132/s per process: this stage is CPU-decode-bound, and st-07's 4090 managed 322/s on faster cores — parallelism, not per-process speed, is what wins here). |
| 2 verify shards | `45408836` | **COMPLETED** | 0:25:04 | `VERIFY_SHARDS_OK`. rows **7,470,370** and valid **7,229,855** hit the pre-registered identities exactly; `DECODE_ALIGNMENT_OK` (5 eps bit-identical to the dataloader); `DETERMINISM_OK` (20 eps bit-exact — the check that matters most, since 8 concurrent processes wrote these shards). flow_rms **2.187028**, p50 0.0369, p99 **16.7254** px. |
| 3 assemble twin | `45408837` | **COMPLETED** | 0:49:31 | `ASSEMBLE_OK` + `CHECK_POOL_OK`. 7,470,370 rows / 15 data files in 2,289 s; **169,840 videos hardlinked, 0 copied**; `VIDEOS_IDENTICAL` with **all 169,840 shared inodes** (0 needing md5); valid rows 7,229,855 exactly; 200 random rows equal the shards and `is_pad` agrees with `is_valid`; manifest copied into the pool at the matching md5. |
| 4 calibrate λ | `45412533` | **COMPLETED** | 0:17:24 | `CALIB_DONE_OK`, all 7 guards OK. 40 FLOW_DIAG samples over steps 50–2000; λ_balanced median over the last quarter **8.0076e-02** (p25 7.79e-02, p75 1.10e-01 — a **1.4× spread**, far tighter than the ~159× the CLAM arms saw on the analogous ratio). `flow_loss` 0.0450 → 0.0073, so the head is learning. Committed **8.007606e-03**. |
| 5 teacher | `45415659` | **COMPLETED** | 7:28:16 | `LAM_DONE_OK`, ckpt 70/80/90/100k, MaxRSS **158 GiB** (cap 488; run3 measured 105 GiB — the flow column in the dataloader costs ~50% more host RAM). **1.22× run3's 6:07:33**, matching the +20% the flow decoder cost on MimicGen. | **all 10 guards OK**, incl. `EQUIVALENCE_OK` (identical to run3 except the 7 flow fields and the pool path, **episode list byte-identical**) and `LAMBDA_CHECK_OK` (1.00× the calibrated value). Submitted alone so the guards could be read before 6–8 were chained. `-t 14 h`. |
| 6 label export | `45418138` | **COMPLETED** | 5:13:58 | `LABEL_DONE_OK`; `FLOW_CKPT_CHECK_OK` (bounded_mse, clip 3.62, λ 0.008007606 recorded in the checkpoint), `SHAPE_CHECK_OK [1,8], 48,103 episodes, all 4 cameras, **no flow columns carried across**` — the labeled root is structurally identical to run3's and run7's. run3's export took 5:21:14, so the flow decoder costs nothing here (it is not in the export loop). | `LAM_JOB=45415659 CKPT=100000 GATE=0`, `-t 12 h` |
| 7 probe gate | `45418139` | **COMPLETED** | 0:02:59 | **`GATE_OK`. best MLP R² 0.6836** (current_action; future_action_mean 0.6618), latent std 1.0642, **valid_rows 7,228,830 — the hard assertion hit exactly**. |
| 8 policy run13 | `45418140` | **COMPLETED** | 20:55:26 | `POLICY_DONE_OK`, ckpt 20/40/60/80k, MaxRSS 190 GiB (run3 185 GiB). `MIX_LINT_OK` (400 n-shot + 3,793 play action-supervised, 31,188 latent-supervised — run3's budget exactly), `SCHED_CHECK_OK` (80k, decay 79,900, 2×80 = eff 160). Between run3's 18:36:12 and run7's 20:35:25. |
| 9 eval sweep @60k | (st-07) | **DONE** | ~2 h | **60.45%** over the full 1,942, `missing_shards: []` |
| 9 eval sweep @80k | (st-07) | **DONE** | ~2 h | **61.53%** over the full 1,942, `missing_shards: []` |

**Why stages 1-4 are not one chain.** Each produces a constant the next stage *pins*
(`FLOW_NORM_SCALE`/`MANIFEST_MD5` from 2, `CALIB_LAMBDA_COMMIT` from 4). Pinning rather than
reading live is what detects a rebuilt artifact silently replacing a calibrated one, and the
0.33x–3x lambda band is what catches a slipped digit — neither check survives being automated
away. 5→8 derives nothing new, so it chains unattended via `submit_rest.sh`.

**Pre-flight done before any of the long stages** (`preflight_config.py`, against the deployed
`lerobot_policy_lam_plain_flow_3da8dc0_20260902`): config constructs — `bounded_mse`, clip 3.62,
`latent_only`, diagnostics on, odi `[0, 5]`, `frontview_image`, latent `[1, 8]`, aug off — and
**6/6 negative controls raise**. It caught a real bug: stages 4 and 5 built `LAMConfig` straight
from the JSON, but `__post_init__` requires `flow_decoder_weight > 0` whenever the flow gate is on
and λ is deliberately *absent* from the JSON, so both guard blocks would have raised before
checking anything — after the 2.4 h artifact build, inside a queued job.

## Derived constants

| constant | value | source |
|---|---|---|
| `flow_clip_px` | **3.62** | LAOF PROCGEN σ=0.01 × 256-px diagonal; identical to run10b's. Validated against this pool: p99 16.65 px ⇒ load-bearing. |
| `EXPECT_EPISODES` (teacher) | 31,188 | run3's list, byte-identical (asserted) |
| pool episodes / frames | 48,103 / 7,470,370 | `libero_plus_xemb_v1/meta/info.json`, read 2026-09-04 |
| flow valid pairs | 7,229,855 | frames − 5 × episodes |
| probe valid rows | **7,228,830** | **Derived and verified 2026-09-05, not inherited.** The labeled root keeps all 48,103 episodes' rows (`total_frames` 7,470,370) but only 48,099 carry latents — the 4 corrupt kinova3 episodes (36094–36097) are excluded from the export list and measure **263 + 242 + 278 + 262 = 1,045** frames. So 7,470,370 − 1,045 = **7,469,325** rows with latents, − 5 × 48,099 (no `t+5` target) = **7,228,830**. **Hard-asserted in stage 7** — run7's README calls the count mandatory but no run7 script checks it. ⚠ Do **not** compute this from `info.json`'s `total_frames` alone: that includes the 1,045 latent-less rows and gives 7,229,875. |
| RAFT weights md5 | `bc70622e4fb0fd2ccd1e23163318902f` | staged 2026-09-04 from st-07 |
| driver md5 | `ed0319db9f7ef19b57b47b22663803f3` | byte-identical to the MimicGen source |
| `flow_norm_scale` | **2.187028** | stage 2's full pass over all 48,103 shards. ⚠ The 22-episode sample predicted 2.196179 — **0.42% off**, far better than MimicGen's 7.5% miss on the equivalent spot check. Not relying on it was still right; the sample happened to be honest here. |
| `EXPECT_MANIFEST_MD5` | **a06063be8ea74d0c963a5077e66289a0** | md5 of stage 2's `manifest.json`; pinned by stages 4 and 5 |
| flow p99 (full artifact) | **16.7254 px** | 4.6× `flow_clip_px`, so the clip is load-bearing (sample said 16.65 — 0.4% off) |
| generated config md5 | `2a9b388c988296a06c2f585e8e276405` | byte-identical local and on-cluster, both generated from run3's reference |
| generated mix md5 | `c98885f5f15e07e63968351a7fd5492a` | same |
| flow min / max (full artifact) | **−297.5 / +280.25 px** | stage 3's `STATS_OK`, per channel. ⚠ **An order of magnitude beyond p99 (16.7 px) and ~4× MimicGen's largest observed value (70.4 px).** This is the strongest available argument for the clipped shape on this benchmark: unclipped MSE against a 297-px target puts ~88,000 of squared error on single cells against a global grad-norm clip of 1.0, silently discarding any batch containing one. |
| twin real cost | **31 GB** | `data/` 31 GB (source 1.3 GB) + `videos/` 87 GB of *shared inodes* = zero new blocks. `du` reports 118 GB because it counts those inodes; the byte-copy route would have cost that for real. |
| λ (`flow_decoder_weight`) | **8.007606e-03** | balanced/10 from stage 4. ⚠ **run10b committed 7.382417e-02 by the identical rule — a 9.2× difference.** That is the pre-registered non-transferability confirmed on this arm: a calibrated λ belongs to a (benchmark, target, architecture) triple, and the CLAM arms' 14× gap between the same two benchmarks was the prior that said so. Inheriting run10b's value would have trained this arm at ~9× the intended weight with every guard printing OK. |

## Health watching

**Hourly cron, installed 2026-09-04:**

```
23 * * * * /home/admin_07/run13_watch/run13_watch.sh >> /home/admin_07/run13_watch/run13_watch.log 2>&1
```

`:23` because the two pre-existing entries are at `:07` (cost_of_generality watchdog) and `:41`
(`~/sv_watch/tv_chain_watch.sh`); both were preserved and the crontab was backed up first to
`run13_watch/crontab.backup.before-run13.20260904-132827`.

⚠ **The script exists in two places and they must stay identical.** `/home/admin_07/run13_watch/`
is the copy cron runs (durable — outside any git worktree, which can be deleted with its session);
`sbatch/libero_plus_xemb_v1_n2_flowbmse/run13_watch.sh` is the version-controlled copy. Both at
md5 `bd21843a9d4c9127bfb74d3b094a30a7` as committed. `diff` them before trusting either.

It is **read-only** — it never submits and never cancels. Stages 2 and 4 each produce a constant
the next stage pins, and pinning is what catches a rebuilt artifact or a slipped digit, so the
handoffs stay manual; the watcher instead prints the exact next command and the numbers to run it
with. Its own traps are documented in its header, including two found by running it:

- `ssh` reads stdin, so an `ssh` inside a `... | while read id` loop **swallows the remaining
  ids** — the stage-marker section reported 1 of 4 jobs until `ssh -n` was added. A check that
  silently under-reports, not one that fails.
- "no jobs found" is ambiguous (finished / never started / died), so the report says *which*, from
  terminal markers rather than from emptiness.
- **its own `NAMES` list carried the `lpxemb_` prefix** — but every stage is named `lpn2_*` while
  PENDING and only renamed to `lpxemb_*` at runtime by `scontrol update JobName`. It would have
  silently missed the teacher and policy jobs for their whole queue wait. Fixed to match the
  distinctive middle substring (`lam_flowbmse`, `run13_flowbmse`, …), which covers both halves of
  each job's life. **Fifth instance of the job-name class on this project**, and the first where
  the watcher itself was the victim.

## Log

**2026-09-04** — Bundle created. No model code written or changed: the deployed
`lerobot_policy_lam_plain_flow_3da8dc0_20260902` snapshot (run10b's) already supports
`flow_loss_shape=bounded_mse`, so this arm is configuration plus a data artifact.

Prerequisites verified before writing anything: cluster up (`scontrol ping`, both controllers),
queue empty, torchvision 0.25.0 has `raft_large`, torchcodec 0.10.0 decodes a real libero_plus
frontview mp4 (131 frames, 20 fps, 256×256) **with `ffmpeg/7.0.1-gcc` loaded**, RAFT weights
staged and loading offline (5,257,536 params), group scratch 8.58/9.77 TB — ~1.19 TB headroom
against a ~65 GB artifact.

`test_flow_encoding.py` passes against the deployed MimicGen flow twin: 4,096 real rows decoded
and re-encoded **arrow-equal** to what lerobot's own writer produced, with a transposed grid
confirmed detectably different (so the test is not vacuous). This runs inside stage 3 before it
writes 32 GB.

**Numbering:** this is run**13**. run12 is taken (`lp_run12_lapaft_45354862`); a naive "next
number" would have collided with its result directories under `rlfv_libero_plus/results/`.

**The frame-balanced split was worth writing.** It handed out deliberately uneven *episode*
counts to equalise *frames* — shard 0 got 3,711 episodes, shard 1 got 6,953 — and the eight
processes finished within a 5% spread (6,465–6,843 s). An equal-episode split would have left
GPUs idle waiting on the long-episode shard.

| shard | episodes | | shard | episodes |
|---|---|---|---|---|
| 0 | 0–3710 | | 4 | 22691–29155 |
| 1 | 3711–10663 | | 5 | 29156–35756 |
| 2 | 10664–17502 | | 6 | 35757–41396 |
| 3 | 17503–22690 | | 7 | 41397–48102 |


## The teacher's FLOW_DIAG trajectory — the arm is interpretable

Sampled every 200th diagnostic line across the 100k run. Two things had to be true for a null SR
result to *mean* anything, and both are:

**1. The objective reached the shared latent, for the whole run.** `g_flow = |∂L_flow/∂z|` never
collapsed: 1.87e-03 at step 50, rising to ~1.0e-02 by 10k, still 5.9e-03 at 90k. This is exactly
the ambiguity that dogged run10-mg — "bought nothing" vs "never arrived" — and it is closed here.

**2. The head is INFORMATIVE, not merely audible.** Against `flow_loss_zero` (predict-no-motion,
the real floor — `flow_loss_baseline` is the in-sample batch mean and is *not* a floor):

| step | flow_loss | zero-floor | ratio |
|---:|---:|---:|---:|
| 50 | 4.77e-02 | 4.51e-02 | **worse than zero** (head still random) |
| 10,050 | 8.44e-03 | 4.55e-02 | 5.4× better |
| 30,050 | 3.11e-03 | 3.76e-02 | 12.1× better |
| 90,050 | 2.26e-03 | 3.79e-02 | **16.8× better** |

An 8-d latent with **no frame context** (`latent_only`) predicts stride-5 optical flow ~17× better
than predicting no motion.

**3. The two objectives are near-ORTHOGONAL at the latent.** `g_cos` runs +0.138 at step 50 then
oscillates in ±0.02–0.07 for the rest of training. Flow supervision is adding a largely independent
signal rather than reinforcing or fighting reconstruction — worth carrying into the write-up
whichever way SR lands.

⚠ **None of this is success rate.** Probe R² and intrinsic fit have misranked working teachers on
this benchmark four times (dual-view, CLAM, DINO, both flow arms), and run10b's ridge probe pointed
the wrong way while its SR went the other. The policy eval settles this arm; nothing before it does.


## The probe — highest on this benchmark, and that is not good news

| teacher | MLP probe R² | SR @60k sweep |
|---|---:|---:|
| **run13 flow-bmse** | **0.6836** | *pending* |
| run4 ours-dual (aug on) | 0.6406 | 60.14 |
| run7 DINO | 0.6212 | 60.87 |
| run3 ours-single — the matched comparator | 0.5941 | **62.10** |

run13's teacher is **the most action-decodable latent yet measured on LIBERO-plus**: +0.0895 over
run3, ~8× the ±0.011 probe noise floor, and consistent with the teacher's flow head fitting ~17×
below the predict-no-motion floor.

⚠ **Read the third column before treating that as encouraging.** Among *working* teachers on this
benchmark, probe R² has been **anti-correlated** with SR: run4 probed +0.047 over run3 and scored
1.98 points lower; run7 probed +0.027 over and scored 1.23 lower. And run13's own MimicGen sibling
run10-mg posted the largest intrinsic probe gain of any arm there (+0.0578) and bought **no**
success.

So the defensible claim is narrow: **the flow objective made the latent measurably more
action-decodable.** Whether the policy can exploit that is the open question, and this number has
no track record of answering it. Pre-registering that now, before the eval, so the result cannot be
narrated either way after the fact.


## Stage 9 — the first 60k eval attempt was VOID (GPU contention), re-running

**Do not use `summary.json` from the 02:24 run.** It reports `total {n: 393, success_pct: 66.41}`
over **393 of 1,942 episodes**, with **16 of 20 shards missing**. The 66.41% is a fifth of the
protocol and is not comparable to any other arm's sweep. The stage-9 result parser flagged it
(`⚠ MISSING SHARDS`) and the aggregator wrote `INCOMPLETE` — the guard worked; the run did not.

**Cause: `torch.AcceleratorError: CUDA error: out of memory`,** from GPU contention with a
**concurrent peer session's eval on the same 4090** — `lp_run13_scratchcpb_45411220_080000`, not
this arm. Each shard process holds ~2.1 GB, so 8 of mine (~17 GB) plus theirs exceeded 24 GB.
Previous arms ran `JOBS=8` successfully because they had the GPU to themselves. **`JOBS=8` is not
a safe default on a shared workstation** — size it against what else is resident, not against the
card.

Re-running at `JOBS=4`. The runner skips any shard that already has `eval_info.json`
(`run_libero_plus_eval.sh:120`), so only the 16 missing shards are redone.

⚠ **RUN-NUMBER COLLISION.** A peer session is evaluating `lp_run13_scratchcpb_45411220` — it has
also claimed **run13**, for a scratch-CPB arm. This arm is `lp_run13_flowbmse_45418140`. The result
directories differ so nothing is overwritten, but "run13" is now ambiguous on this benchmark and
needs arbitrating before either goes into a paper table. Not resolved here: renaming another
session's results is not this arm's call.


# ⭐ RESULT @60k — a NULL with a negative lean, and the probe pointed the wrong way

**run13 = 60.45%** vs **run3 = 62.10%** on the identical 1,942-episode sweep, `missing_shards: []`
on both, staged with `MD5_OK` / `ARM_CHECK_OK` / `DISTINCT_OK`.

| test | result |
|---|---|
| unpaired two-proportion (the house metric) | **Δ −1.65 pp**, SE 1.56, z −1.05, **p 0.29**, 95% CI **[−4.71, +1.42]** |
| paired McNemar exact (both arms roll the same variants) | 293 arm-only wins vs 325 ref-only, 618 discordant (31.8%), **p 0.21** |

Both tests agree: **not significant, leaning negative.** On LIBERO-plus, LAOF-style motion
supervision with the corrected bounded-MSE objective **does not buy success rate**.

## The proxy failed again, harder than before

This is the sharpest instance yet of a pattern this benchmark keeps producing:

| | run13 | run3 |
|---|---:|---:|
| teacher MLP probe R² | **0.6836** — highest ever measured here | 0.5941 |
| flow head vs predict-no-motion floor | **16.8× better** | n/a |
| `g_flow` at the latent | never collapsed, whole run | n/a |
| **SR @60k** | **60.45** | **62.10** |

The mechanism verifiably worked — the objective reached the shared latent for 100k steps, and an
8-d code with no frame context predicted stride-5 flow ~17× better than predicting nothing — and
the policy still came out **1.65 points lower**. Probe R² has now misranked a working teacher on
this benchmark **five times** (dual-view, CLAM, DINO, and now both flow arms), and this is the
largest intrinsic gain with a negative SR delta yet recorded.

**This was pre-registered.** The probe reading above was written into this file *before* the eval
ran, stating that the number had no track record of predicting SR here and should not be read as
encouraging. It didn't.

## Per-dim — the deficit is almost entirely `lighting`

| dim | run13 | run3 | Δ | n |
|---|---:|---:|---:|---:|
| `lighting` | 65.43 | 74.20 | **−8.78** | 376 |
| `texture` | 66.23 | 68.57 | −2.34 | 385 |
| `camera` | 52.27 | 53.28 | −1.01 | 396 |
| `add_object` | 65.19 | 65.71 | −0.52 | 385 |
| `noise` | **53.75** | 49.75 | **+4.00** | 400 |

Four dims are within noise of run3; `lighting` alone accounts for more than the entire aggregate
deficit, and `noise` is the one real gain. A photometric-perturbation dim collapsing while a
sensor-noise dim improves is a shape worth explaining rather than averaging away — RAFT flow is
computed from brightness constancy, so a teacher trained to predict it may have become more
sensitive to exactly the perturbation that violates that assumption. **Hypothesis, not a finding**:
it rests on one dim of one seed at one checkpoint.

## Cross-benchmark

| | MimicGen (run10b) | LIBERO-plus (run13) |
|---|---|---|
| vs no-flow comparator | +0.014 / +0.020 (~1σ) | **−1.65 pp (p 0.29)** |
| vs `smooth_l1` flow arm | +0.0400 (z ~1.95) | *no such arm* |
| λ committed | 7.382417e-02 | 8.007606e-03 (**9.2× apart**) |
| teacher probe | — | highest on the benchmark, SR still down |

run10b's ~1σ positive on MimicGen does **not** replicate here. Taken together the two arms say the
loss *shape* matters a great deal for what the latent learns (run10b vs run10-mg, +0.0400) while
motion supervision itself buys **no measurable success** on either benchmark.


# @80k — 61.53%, and the conclusion does not move

Full 1,942 sweep, `missing_shards: []`. Within-arm against its own 60k: **+1.08 pp**, SE 1.57,
z +0.69, p 0.49 unpaired; 262 vs 241 wins over 503 discordant, McNemar **p 0.37**. **Not
significant** — run13's best checkpoint is 80k, but only nominally.

⚠ **There is NO matched 80k comparator.** run3 was swept at 60k only (`_060000_sweep`,
`_060000_full`, `_060000_sweep_seed7` — no 80k exists). Comparing run13@80k against run3@60k pits
different training budgets, which is precisely the error the DINO page documents at length. It is
therefore **not** quoted as a cross-arm result here.

What can be said without that error, and it is the conservative reading:

| | run13 | run3 |
|---|---:|---:|
| @60k — the matched comparison | 60.45 | **62.10** |
| @80k — run13's *best* checkpoint | 61.53 | *not run* |

**Even at its best checkpoint, run13 does not reach run3's only checkpoint.** Cherry-picking in
run13's favour still yields no gain, which makes the null robust rather than checkpoint-dependent.

### Incidental: the 60k→80k decline is arm-specific, not universal

[[libero-plus-dino-baseline]] left this open — "does every arm decline from 60k→80k, or is DINO
unusually prone to it?" run13 is a counter-example: DINO fell **−2.43 pp** over that interval while
run13 **rose +1.08**. So the direction is a property of the arm, not of the schedule, and the DINO
decline should not be generalised into a house rule. (Both moves are individually n.s.; the useful
content is the sign disagreement, not either magnitude.)

Per-dim 60k→80k: `texture` +3.12, `add_object` +2.34, `lighting` +1.33, `camera` +0.51,
`noise` −1.75 — i.e. the `lighting` hole partially refills with more training but does not close
(66.76 at 80k against run3's 74.20 at 60k).
