# run10b (bmse) — run registry

## Deployment, 2026-09-02 — DEPLOYED AND GREEN, NOT YET SUBMITTED

| what | where |
|---|---|
| code snapshot | `$WD/code/lerobot_policy_lam_plain_flow_3da8dc0_20260902` |
| sbatch bundle | `$WD/sbatch/mimicgen_xemb_v1_2frame_flow_bmse` |
| flow pool | `$SCRATCH/cache/huggingface/lerobot/mimicgen_allemb_frontside_flowraft32` — **run10-mg's, reused unchanged** (25 GB + `flow_manifest.json`); same target artifact, only the loss shape differs, so no transfer |

Additive only: two NEW paths, `_zo` byte-untouched. Verified post-rsync that the **deployed**
package really contains the lever (`flow_loss_shape` ×9 in `configuration_lam.py`, `bounded_mse`
×3 in `core_model.py`) — because the failure this arm most needed to avoid is an older snapshot
silently ignoring the key.

⚠ **Deployed from the WORKTREE, not `~/project_repos/lerobot_policy_lam_plain_flow/`.** That
checkout sits on stale `main` (the frame-conditioned generation) and contains no `bounded_mse` at
all. The README's route named the shared checkout *and* `_zo`'s cluster directory; both corrected
in the same commit as the deployment. ***That is the third time this bundle's written route
pointed at the wrong artifact — cloning a bundle clones its documentation.***

**`LOCAL=0 dryrun_guards.sh` on `alogin2`: `DRYRUN_ALL_GUARDS_PASSED` — 24 OK / 0 FAIL / 3 SKIP.**
The 3 skips are the documented st-07-only checks (arm A's source dir, arm A's mix,
`forward_fingerprint.py`) — the ones deliberately converted from permanent-FAIL to SKIP on
2026-08-25, since *a gate that can never be green is not a gate*. 11 negative controls rejected,
including both new shape ones. **`LABELER_MD5` matches the deployed labeler
(`f3a4d7d7171dc701047e48b8cddb2afa`)** — the constant that was wrong on run10-mg and would have
killed stage 3 *after* the 5h30m teacher.

**NOT SUBMITTED: the MN5 slurm controller is down** (`slurm_load_partitions: Unable to contact
slurm controller (connect failure)`; the login node answers). Armed instead:
`laof-sr-regression-20260902-evidence/run10b_watch.sh` — a durable health/submit gate that
auto-submits stage-1 calibration when the controller returns, reports per-job log staleness and
error signatures, and stops at the λ receipt rather than spending the 22 GPU-h teacher unasked.
Two traps it hard-codes around, both hit for real today: **`$SCRATCH` is EMPTY over
non-interactive ssh** (made a present 25 GB pool look missing) and **`squeue`'s `%.8u` truncates
the username** (made our own queued jobs look like a colleague's).

## Local receipts (st-07, before any cluster submission)

**Production-width smoke, 2026-09-02.** dim 1024 / depth 8 / 256², real flow pool, bf16, 60 steps,
single 4090, `batch_size=4` (reduced only to fit one 24 GB card; width, depth, resolution,
objective and target are all production). Runner:
`/home/admin_07/.claude/jobs/cc5612ba/tmp/bmse_smoke.sh`, mirroring
`calibrate_lambda_flow.sh`'s own launcher. **Exit 0, no OOM, no traceback**, config honoured
end to end:

```
FLOW_DECODER ON: norm_scale=1.650974e+00 weight=1.000000e-03 diagnostics=True
                 conditioning=latent_only loss_shape=bounded_mse clip_px=3.6200
FLOW_DIAG step=50 g_recon=1.680479e-05 g_flow=4.065150e-04 lambda_balanced=4.133866e-02
                  flow_loss=8.078618e-02 g_cos=-0.277648
                  flow_loss_zero=4.572918e-02 flow_loss_baseline=3.856735e-02
```

First execution of the tanh-bounded head and the learned query stream at production width under
this objective — the unit tests run a dim-32 toy.

**λ lands in the same range as run10-mg's, which was not obvious.** Smoke-to-smoke at the same
step: `lambda_balanced` **4.13e-02** (bmse) vs **4.57e-02** (run10-mg's own full-size smoke). So
although λ is *formally* not transferable across shapes, the balanced value happens to sit within
~10%, and the committed value should land near run10-mg's 1.5085e-03 order. ⚠ **This does not
license skipping calibration:** one batch-4 reading at step 50, and run10-mg's own λ drifted ~24×
across its calibration window.

⚠⚠ **`g_cos = −0.278` is the number to watch.** run10-mg's full-size smoke read **−0.035** at the
same step, and its real 70k run then ran `g_cos` **positive throughout** — the smooth_l1 auxiliary
ended up pulling the latent *with* reconstruction, i.e. this project's "reinforces what pixel
recon already learns, so it adds little" case. bounded_mse starts **~8× more negative**: asking
the latent for something reconstruction does not want. On this project's own reading of `g_cos`
that is the *interesting* regime (a genuinely independent direction) rather than the inert one —
and it is also the destructive-interference regime. **Read `g_cos` at 2k/9k/22k/36k in the real
teacher run, not only at the end.** One early batch-4 reading is a flag, not a finding.

Also as predicted in the package comment: under MSE the *mean field* beats predict-zero
(`baseline` 3.86e-02 < `zero` 4.57e-02), where under smooth_l1 the two sat within 0.1%. At batch 4
that gap is inflated (the baseline is fitted in-sample on 4 samples), so `flow_loss_zero` remains
the honest gate — but expect a wider gap under this shape than run10-mg saw.

**Other local receipts:** dryrun 25 OK / 0 FAIL / 1 EXPECTED (rc=0), 11 negative controls;
`bash -n` clean on all 8 scripts; gate-off fingerprint bit-identical to the frozen `0da75e5e`
tree; and the gate-ON `smooth_l1` path proven bit-identical to the deployed run10-mg tree at hex
precision (4 per-sample losses, `flow_loss`, both floors, and the gradient at the latent).

---

> ⚠ **EMPTY BY DESIGN — nothing has been submitted for run10b.** The table below this banner is
> **run10-mg's** registry, inherited with the bundle copy and kept for the comparator's job ids,
> wall clocks and receipts. **No row below describes run10b.**
>
> run10b's own chain, when it runs, gets its own rows here — and its job names carry `bmse`, not
> `flow`, so the two can never be confused in `squeue` or in the slurm log directory.

---

# run10-mg — MimicGen flow baseline (LAOF-style auxiliary optical-flow decoder)

Registry for this arm. One section per stage; fill job ids, wall-clock and MaxRSS as they land.
Comparator throughout: arm A `43611696` (teacher, probe 0.4999) → `43630801` (policy,
PANDA10 0.182 / 0.190 / 0.200 @40/60/80k, Table-I 6-task@60k 31.0).

⚠ **Nothing in this arm has been submitted.** As of 2026-08-26 the code, guards, sbatch scripts
and the data artifact exist, are verified, and are **deployed** to the cluster; the `FILL_ME_`
sentinels are all filled and `dryrun_guards.sh` passes in cluster mode with 9/9 negative controls.
The arm is submission-ready and waiting on a human go.

⚠ **Launch only from `mimicgen_xemb_v1_2frame_flow_zo`.** The frame-conditioned build was
renamed to `SUPERSEDED_frame_cond_DO_NOT_RUN_2frame_flow` on 2026-08-26 and now dies on a missing
`CONFIG_PATH` if launched; see its `DO_NOT_RUN.md`.

---

## Receipts already in hand (st-07, 2026-08-24)

**Control receipt — the arm's control half is arm A's code, bit-for-bit.**
`tests/forward_fingerprint.py`, env `mg-latent`, flow gate OFF:

```
FINGERPRINT loss=6.261017322540e-01
FINGERPRINT n_params=99306
FINGERPRINT n_optim_groups=2
FINGERPRINT use_flow_decoder=False
FINGERPRINT has_flow_decoder=False
```

Identical to the frozen `0da75e5e` tree and to the DINO/CLAM arms' receipts on the same constant.
⚠ Still to run on MN5 (`rlfv2`) after deployment — the DINO and CLAM arms both verified on both
machines, and that is the standard this arm should meet.

**Unit tests** — `tests/test_flow_decoder.py`, 9/9:
1. gate-off builds no flow modules and leaves no flow keys in the `state_dict`
2. validation fails closed on missing scale / missing λ / >1 offset / dual-view aug / two cameras
3. gate-on shapes + `flow_loss`, `flow_loss_zero`, `flow_loss_baseline`, `pixel_loss` metrics present
4. **exact loss identity** `loss(λ) − loss(0) == λ · flow_loss` (0.12653339 both sides at λ=0.125)
5. grad coverage of the flow decoder **mirrors `pixel_decoder` exactly** (the frozen baseline
   itself leaves `layers.0.1.context_norm.gamma` ungradded — production DDP already tolerates
   that set; the invariant is *no new class of unused parameter*)
6. context detached at source **and** flow-loss gradient at the shared latent is non-zero
7. the `is_valid` ↔ `<cam>_is_pad` tripwire passes aligned and **fires** on misaligned
8. checkpoint round-trip (30 flow keys) reproduces the forward
9. forward rejects target-without-gate and gate-without-target

**Parameter accounting (production geometry, dim 1024 / depth 8 / 256²):**
`478,278,792 = 343,730,280 (frozen baseline) + 134,548,512 (flow decoder + head)` — decoder-side
only, discarded at export like the pixel decoder. "Additive and nothing else" measured to the
parameter, not asserted.

**Calibration path exercised locally** (`flow_diagnostics=true`):
`FLOW_DIAG step=50 g_recon=6.676903e-04 g_flow=3.206575e-03 lambda_balanced=2.082254e-01 …`
⚠ That is a *toy* geometry — it proves the diagnostic fires and parses, it is **not** the value to
commit. The real number comes from `calibrate_lambda_flow.sh` on the real recipe.

---

## Data artifact — `mimicgen_allemb_frontside_flowraft32`

Built by `vpro conversion/builds/build_mimicgen_allemb_frontside_flowraft32.sh` (committed).

| decision | value | evidence |
|---|---|---|
| extractor | torchvision `raft_large`, weights `C_T_SKHT_V2` (5,257,536 params) | already in the cluster env `rlfv2` (torchvision 0.25.0+cu128) — but **not needed there**: flow is data, not a model |
| iters | **12** | 12-vs-20 measured on 22 spread episodes: mean\|Δ\| 0.010–0.048 px against a p99 signal of 11.7 px |
| pairs | `(t, t+5)`, 3,119,561 = 3,173,061 − 5 × 10,700 | deterministic identity, asserted |
| stored | `[32,32,2]` fp16, raw (u,v) in 256-scale px, last 5 rows/episode zero | 32×32 = one 4×4×2 patch per 8×8 decoder token |
| throughput | 386.6 pairs/s (bs32, fp16, 4090) pure-GPU → **~2.2 GPU-h**; end-to-end with serial decode ≈ 5–6 h | benchmarked before committing |
| size | ~13 GB shards; pool adds ≈0.6 GB parquet on top of the byte-copied 13 GB | measured on a real 15,043-row sub-dataset: **182 B/row** |

**Stride-5 magnitude distribution** (22 episodes spread over the pool): p50 **0.057**, p90 **0.49**,
p99 **11.73**, max sampled 32.6 px. No RAFT saturation at 0.25 s gaps — the question that had to be
answered before committing to stride 5.

**Frame-alignment receipt**: the driver's decode is **bit-identical** to what the LeRobot
dataloader returns for the same `(episode, t)` and `(episode, t+5)` — `max|diff| = 0.000e+00` at
t = 0 / 100 / 347 / L−6. Frame misalignment is the one failure that produces plausible garbage;
it is measured, not assumed.

**Visual check**: `results/flow_arm/panels_sanity/` (12 panels, `frame_t | frame_t+5 | HSV flow`).
The flow is crisp and **arm-localized**, with the table and background at zero — i.e. the
pre-registered *arm-dominated flow* hypothesis is visually confirmed at the data level, before any
training. Recorded here because it is the arm's central scientific caveat, not a nice picture.

**FULL RUN COMPLETE 2026-08-24** — `PRECOMPUTE_DONE done=10700 skipped=0`, 9,688 s wall
(2 h 41 m) at **322 pairs/s** effective (decode is serial with RAFT; pure-GPU was 386.6), 13 GB.

| field | value |
|---|---|
| `flow_norm_scale` | **1.650974** (RMS over all valid components; the 22-episode sample had given 1.777 — the sample was NOT representative enough to commit, which is why the constant comes from the full manifest) |
| manifest md5 | **`ef7609764363541adc7fddb16fc35c79`** (pinned by `FLOW_ARTIFACT_CHECK`) |
| shards | **10,700** files, rows **3,173,061**, valid **3,119,561** — both identities EXACT |
| magnitudes | p50 0.0577 / p99 12.11 px (full pool) |
| determinism | **20 episodes re-run bit-exact** |

---

## Stage log

### 1. λ calibration — `calibrate_lambda_flow.sh`
job: **45067387** · wall: **0:18:20** · `CALIB_LAMBDA_SUGGESTED`: **1.5085e-02** ·
**`CALIB_LAMBDA_COMMIT`**: **1.508505e-03** (= suggested/10)
⚠ `lambda_balanced` fell ~24× across the window (0.254 @50 → 0.0104 @2000) and kept drifting
through training (≈7–10e-3): `g_flow` grows as the head learns while `g_recon` is flat. The
realised flow share of the gradient ran **≈0.15–0.25**, not the nominal 0.10. *A calibrated
constant is a snapshot, and this one was taken while the thing measured was still moving.*

### 2. Teacher — `train_lam_flow.sh`  (4 GPU × bs32 = eff 128, seed 1000, **70k** = arm A, `-t 12:00:00`)
job: **45069925** · wall: **5:21:45** (arm A 4:28:35 ⇒ **1.20×**, as predicted) · all 10 guards OK ·
`flow_loss` vs **`flow_loss_zero`**: −61.3% @9k, **−70.3% @22k**, −78.7% @36k, **−84.5% @70k** —
monotone. Head is `latent_only`, so beating the floor proves `z` carries the motion; this is also
the only live collapse detector here, since the trainer never emits `latent_std`. Old placeholder: —
(the predict-no-motion floor; `flow_loss_baseline` is the in-sample batch mean, NOT a floor)
`FLOW_DIAG` `g_flow`=|∂L_flow/∂z| @20k: — · @70k: — · `g_cos` @20k: — · @70k: — (if it decays toward 0 the flow head is
solving the target from the detached context and the latent is NOT being supervised — that
reading, not the SR, is what makes a null interpretable)

### 3. Export — `label_export_2f_flow.sh` (1 GPU, **ckpt 070000** = arm A, reads the **original** frontside pool)
job: **45097205** · wall: **1:50:40** · `SHAPE_CHECK` **[1,8] valid=[1]** ·
rows **3,173,061 / valid 3,119,561 EXACT** (= arm A) · `LABELER_MD5_CHECK_OK` · `FLOW_CKPT_CHECK_OK`

### 4. Probe — `probe_2f_flow.sh` (gate 0.30, `VALID_ROW_CHECK` 3,119,561)
job: **45101211** · wall 0:02:00 · MLP current_action R² **0.5577** (arm A 0.4999, **+0.0578**) ·
ridge **0.3349** (arm A 0.3536, **−0.0187**) · latent std **2.1262** (arm A 1.3545) · rows exact ·
**`GATE_PASS`**
⚠⚠ **MLP and ridge disagreed in DIRECTION** — the DINO advance-warning signature. Pre-registered
2026-08-27 before any SR: ridge says at-or-below. **SR confirmed the ridge.** Probe R² has now
misranked SR seven times; collapse gate + datapoint only, never a teacher-selection criterion.

### 5. Graft — `graft_2f_flow.sh` (CPU)
job: **45114085** · wall: **0:19:03** · `STEM_GUARD` protected **11** non-flow pools ·
`GRAFT_CHECK_OK` [1,8], min std 1.1838, **no flow columns** (RAFT columns did not ride into the
policy pool)

### 6. Policy — `train_policy_2f_flow.sh` (2 GPU × bs40, 100k config, cancelled at 80k)
job: **45114086** · wall: **15:05:09** (arm A 14:43:25 ⇒ 1.02×) · `Auto-scaling` lines: **0** ✓ ·
final `epch`: **2.16** ✓ (identical to arm A ⇒ step-comparable) · state **CANCELLED** = success,
watcher fired `CKPT_COMPLETE 06:46:16Z` → `SCANCEL_SENT 06:47:17Z`
⚠ `CANCELLED` is SUCCESS. Watcher on **two** login nodes.

### 7. Eval — `vpro eval/runners/run_flow_2f_autoeval.sh` (PANDA10, 50 ep, seed 0, chunk 10)

| ckpt | mean(10) | mean(8, ∩ts2) | arm A | Δ |
|---|---|---|---|---|
| 40k | not evaluated | — | 0.182 / 0.223 | — |
| 60k | **0.164** | **0.205** | 0.190 / 0.237 | **−0.026 / −0.032** (z −1.08) |
| 80k | **0.180** | **0.225** | 0.200 / 0.247 | **−0.020 / −0.022** (z −0.81) |

Eval job: local st-07 driver, `JOBID=45114086 STEPS="060000 080000"` (Oliver: sweep, last two only).
Paired sign test over the 10 combos: **1W/5L/4T p=0.219** @60k, **2W/6L/2T p=0.289** @80k — not
significant, unlike DINO's 1/8/1 (p=0.039). Both arms **monotone**, so no cherry-picking story.

Table-I 6-task cut: **27.33 @60k / 30.00 @80k** (arm A **31.00 / 32.00**) ⇒ −3.67 / −2.00 pp.

**VERDICT: an underpowered null with a consistent negative lean. LAOF's +4.2 pp does not
reproduce.** The keeper is the dissociation — the latent provably absorbed the motion (84.5%
below floor), became the most action-decodable of any arm (0.5577, tying multi-view's 0.5585),
and the policy still got worse.
⚠ se of a *difference* ≈ 0.025 → only |Δ| ≥ 0.05 registers. Report an underpowered null as
underpowered; read the trend across all three checkpoints.
