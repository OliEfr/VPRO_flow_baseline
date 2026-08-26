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
job: — · wall: — · `CALIB_LAMBDA_SUGGESTED`: — · **`CALIB_LAMBDA_COMMIT`**: — (= suggested/10)

### 2. Teacher — `train_lam_flow.sh`  (4 GPU × bs32 = eff 128, seed 1000, **70k** = arm A, `-t 12:00:00`)
job: — · wall: — (arm A 4:28:35; +22% decoder measured locally ⇒ ~5h30m) · MaxRSS: — (CLAM teacher
measured 113.8 GiB of 488) · final `latent_std`: — · `flow_loss` vs **`flow_loss_zero`** @20k: —
(the predict-no-motion floor; `flow_loss_baseline` is the in-sample batch mean, NOT a floor)
`FLOW_DIAG` `g_flow`=|∂L_flow/∂z| @20k: — · @70k: — · `g_cos` @20k: — · @70k: — (if it decays toward 0 the flow head is
solving the target from the detached context and the latent is NOT being supervised — that
reading, not the SR, is what makes a null interpretable)

### 3. Export — `label_export_2f_flow.sh` (1 GPU, **ckpt 070000** = arm A, reads the **original** frontside pool)
job: — · wall: — (arm A 1:55:44) · `SHAPE_CHECK` `[1,8]`: — · pool 10,700/3,173,061: —

### 4. Probe — `probe_2f_flow.sh` (gate 0.30, `VALID_ROW_CHECK` 3,119,561)
job: — · MLP current_action R²: — (arm A 0.4999) · ridge: — · latent std: —
⚠ Read before stage 5. Probe R² has misranked SR four times; collapse gate + datapoint only.

### 5. Graft — `graft_2f_flow.sh` (CPU)
job: — · wall: — (arm A 0:19:21) · `STEM_GUARD` protected pools: —

### 6. Policy — `train_policy_2f_flow.sh` (2 GPU × bs40, 100k config, cancelled at 80k)
job: — · wall: — (arm A 14:43:25) · `Auto-scaling` lines: — (must be 0) · final `epch`: — (2.16)
⚠ `CANCELLED` is SUCCESS. Watcher on **two** login nodes.

### 7. Eval — `vpro eval/runners/run_flow_2f_autoeval.sh` (PANDA10, 50 ep, seed 0, chunk 10)

| ckpt | mean(10) | mean(8, ∩ts2) | arm A | Δ |
|---|---|---|---|---|
| 40k | — | — | 0.182 / 0.223 | — |
| 60k | — | — | 0.190 / 0.237 | — |
| 80k | — | — | 0.200 / 0.247 | — |

Table-I 6-task@60k: — (arm A **31.0**).
⚠ se of a *difference* ≈ 0.025 → only |Δ| ≥ 0.05 registers. Report an underpowered null as
underpowered; read the trend across all three checkpoints.
