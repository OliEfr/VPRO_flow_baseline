# run10b (bmse) — the CORRECTED LAOF flow arm

> ⚠⚠ **THIS IS NOT run10-mg.** This bundle is a byte-copy of
> `mimicgen_xemb_v1_2frame_flow_zo` with **one lever moved: the flow objective's SHAPE**
> (`flow_loss_shape=bounded_mse`, `flow_clip_px=3.62`). `_zo` is NOT edited and run10-mg stays
> exactly reproducible. Everything below this banner is inherited run10-mg documentation and is
> retained as history — where it disagrees with this banner, the banner wins.
>
> **Why:** the 2026-09-02 adversarial investigation found run10-mg never priced LAOF's mechanism.
> `smooth_l1(β=0.1)` on an unbounded target puts **68.5%** of its gradient on sub-pixel
> static-scene noise (LAOF's shape: 24%) and the static region cancels **88.7%** of what an 8-d
> code gains on the arm (theirs: 15.0%). Swapping to bounded MSE lifts the achievable nonlinear
> 8-d fit **46.8% → 77.0%** against LAOF's own 80.3%.
> Report: `/home/admin_07/project_repos/laof-sr-regression-investigation-20260902.md`
>
> **This arm is DISTINCT from run10-mg in every output path**, deliberately:
> | | run10-mg | run10b |
> |---|---|---|
> | bundle dir | `..._2frame_flow_zo` | `..._2frame_flow_bmse` |
> | labeled pool stem | `..._lamflow_2f_labeled` | `..._lamfbmse_2f_labeled` |
> | policy run name | `..._flow_2f_fullft_...` | `..._bmse_2f_fullft_...` |
> | slurm job names | `mgxemb_*flow*` | `mgxemb_*bmse*` |
> | code snapshot | `..._flow_1a4978e_20260825` | **must be NEW** (unfilled sentinel) |
>
> ⚠ The stem split is not cosmetic: `graft_2f_flow.sh` **`rm -rf`s its `OUT_STEM`**, so sharing
> run10-mg's stem would have deleted run10-mg's grafted pool.
>
> **λ IS NOT INHERITED.** bounded_mse's gradient scale is unrelated to smooth_l1's, so
> run10-mg's `1.5085e-03` is meaningless here. There is deliberately **no
> `CALIB_LAMBDA_COMMIT.txt`** in this bundle: `LAMBDA_CHECK` fails closed until this arm's own
> `calibrate_lambda_flow.sh` writes one.
>
> **STATE: local dryrun 25 OK / 0 FAIL (11 negative controls). NOT DEPLOYED, NOT SUBMITTED.**
> Owed before submission: (1) deploy a new code snapshot containing `flow_loss_shape` and fill
> `FLOW_CODE_STEM`; (2) `LOCAL=0 bash dryrun_guards.sh`; (3) a production-width local smoke —
> the unit tests exercise a dim-32 toy, so the bounded path has never run at dim 1024;
> (4) `sbatch calibrate_lambda_flow.sh`, then fill `LAMBDA`.
>
> **PRE-REGISTERED GATE:** run10-mg produced MLP **+0.0578** / ridge **−0.0187**. A well-shaped
> objective should make the latent *more linearly* readable, so **if the ridge probe moves UP the
> diagnosis is confirmed; if it moves down again, STOP before the policy stage** and do not spend
> the remaining ~45 GPU-h.

---

# MimicGen flow baseline (run10-mg) — LAOF-style auxiliary optical-flow decoder

The paper's Table I ablates only **free** information (pixels). Competitors argue that **motion
supervision** — optical flow or point tracks — is what makes a latent action-relevant. This arm
buys that supervision on our own pipeline and measures what it is worth.

```
L = L_recon + λ · smooth_l1( d_flow(z),  flow_{t→t+5} / flow_norm_scale )
```

Everything else is arm A of `mimicgen_xemb_v1_2frame`: same IDM, same 8-d continuous difference
latent, same pixel FDM, same 9,750 episodes, same schedule, same seed 1000. The flow decoder is
discarded after training exactly like the pixel decoder, so **the exported latent is `[1, 8]`
float32 and every stage after the teacher is byte-comparable to arm A.**

Comparator: teacher `43611696` (probe MLP R² 0.4999) → policy `43630801`
(PANDA10 0.182 / 0.190 / 0.200 @40/60/80k; Table-I 6-task@60k **31.0**).

## Provenance and divergences from LAOF

Reference: **LAOF**, arXiv 2511.16407 (CVPR 2026), code `github.com/XizoB/LAOF` @ `29c8d97`.
**That repo carries no LICENSE file** (a README badge only), so *nothing was copied*: the
mechanism was reimplemented against our own `pixel_decoder`. Four deliberate divergences, each
recorded because a reader will otherwise assume fidelity we did not claim:

| | LAOF | here | why |
|---|---|---|---|
| flow decoder input | `z` only (`FlowDecoder_WOX1`, `models.py:673` — the observation is passed but used only for its shape) | **`z` only** (`flow_decoder_conditioning="latent_only"`: learned constant queries + `z` via cross-attention) | **matched.** The earlier port also fed the head our `pixel_decoder`'s detached first-frame context; measured on this artifact, the frame alone explains 67–81% of the flow target, so the head could satisfy the objective without consulting `z`. `"frame_plus_latent"` is kept as the calibration control only, and `FLOW_CHECK` rejects it for the run |
| target | SAM-masked flow rendered HSV→RGB, uint8, 64×64, magnitude clipped at a per-env `sigma·√(H²+W²)` | raw `(u, v)`, fp16, 32×32, `/flow_norm_scale` | no hue wrap, no saturation clip, no LangSAM dependency. Their masking exists for dynamic distractors; MimicGen's agentview is static and distractor-free |
| loss | `F.mse_loss` on `[-0.5, 0.5]` images | `smooth_l1(beta=0.1)`, our reconstruction family | commensurate with the term it is added to |
| weight | **none — `loss = wm_loss + vq_loss + fm_loss`, 1.0/1.0** (`stage1_idm_flowdecoder.py:69-72`) | explicit **calibrated λ** | their balance is hidden in the data (shared image normalization, a mostly-black masked target, a hand-tuned per-env `sigma`); we kept none of those knobs, so calibrating is the faithful translation, not a departure. See `calibrate_lambda_flow.sh` |
| stride / resolution | 1 frame, 64×64 | **5 frames** (0.25 s @ 20 fps), 256²→32×32 | matches our teacher's window |

Also worth knowing, read from their source: their reported LAOF result uses the **SAM-masked**
flow for *every* environment (`models.py:280-281` — the unmasked `obs_of` line is commented out),
their latent is discrete/VQ by default, and their headline latent-probe metric trains and
evaluates on the same split (`utils/utils.py:1095-1168`).

## Stage chain

```
1. calibrate_lambda_flow.sh      4 GPU, 2k steps, ~40 min   -> CALIB_LAMBDA_COMMIT
2. train_lam_flow.sh             4 GPU x bs32, 70k, ~5h30m  -> teacher            [needs LAMBDA]
3. label_export_2f_flow.sh       1 GPU, ~2 h  (ckpt 070000) -> frontside labels   [needs LAM_JOB]
4. probe_2f_flow.sh              1 GPU, ~2 min              -> gate R² + datapoint
   *** A HUMAN READS THE PROBE BEFORE STAGE 5. ***
5. graft_2f_flow.sh              CPU -c 20, ~20 min         -> default-pool labels
6. train_policy_2f_flow.sh       2 GPU x bs40, stop @80k, ~15 h
   + on TWO login nodes: setsid nohup bash cancel_at_80k.sh <jobid> &
7. (st-07) eval/runners/run_flow_2f_autoeval.sh  — PANDA10 40k/60k/80k, ~5 h
```

**Step count.** The teacher is **70k**, matching the comparator (arm A's `43611696`, exported
@070000), *not* the 100k this bundle's LIBERO-plus donor uses. `steps` is a CLI argument and is
absent from `train_config.json`, so the EQUIVALENCE guard cannot see it; `SCHEDULE_CHECK` asserts
it separately. It is two levers, not one — more gradient steps, and (because lerobot rescales the
cosine to `num_training_steps`) a different LR at every step: at 70k a 70k run is on the 1e-6
floor, a 100k run is at 2.14e-5.

**Dependency policy.** 4→5→6 may be chained with `--dependency=afterok:<jobid>`. **3→4 must not
be**: the probe number is read by a human before ~30 GPU-h of policy is committed. Stage 5 also
self-gates by reading stage 4's CSV, so the chain fails closed even without Slurm deps.

Total ≈ 23 h cluster (~53 GPU-h) + ~5 h st-07 eval, plus the one-off data artifact
(~2.5 h on the st-07 4090, see `vpro conversion/builds/build_mimicgen_allemb_frontside_flowraft32.sh`).

## The FILL_ME procedure — this arm is deliberately not submittable as committed

`dryrun_guards.sh` **refuses** while any `FILL_ME_` sentinel remains. Fill in this order:

1. **Build the flow artifact** (st-07):
   `bash conversion/builds/build_mimicgen_allemb_frontside_flowraft32.sh`
   → gives `flow_norm_scale` and the manifest md5 (both printed; also in
   `datasets/flow_raft/mimicgen_allemb_frontside/manifest.json`).
2. **Generate the bundle**: `python make_flow_bundle.py --flow-norm-scale <value>`
   → writes `mimicgen_lam_flow_train_config.json` (asserting it differs from arm A's in exactly
   6 keys) and `mix_run_flow.yaml` (asserting weights/episodes byte-identical to arm A's).
   Also copy arm A's config here as `arm_a_reference_train_config.json` — the teacher's
   EQUIVALENCE guard reads it and **refuses to run if it is missing**.
3. **Substitute the constants** in `train_lam_flow.sh` (and `calibrate_lambda_flow.sh`,
   `label_export_2f_flow.sh`): `FILL_ME_FLOW_NORM_SCALE`, `FILL_ME_MANIFEST_MD5`,
   and `FLOW_CODE_STEM` / `FILL_ME_SNAPSHOT` = the deployed snapshot dir name.
4. **Calibrate** → `LAMBDA` for stage 2.

## Deployment (deployed 2026-08-25 to the `_zo` paths below; NOT submitted)

```bash
# 1. code snapshot  (<sha> = last commit touching src/;  git diff <sha> -- src/  must be empty)
rsync -a ~/project_repos/lerobot_policy_lam_plain_flow/ \
  alogin2.bsc.es:/gpfs/projects/ehpc637/oliver_hausdoerfer/code/lerobot_policy_lam_plain_flow_3da8dc0_20260902/
# 2. this sbatch dir
rsync -a <this dir>/ alogin2.bsc.es:/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/mimicgen_xemb_v1_2frame_flow_bmse/   # <-- run10b, NOT _zo
# 3. the flow pool -- ALREADY ON MN5 from run10-mg and REUSED UNCHANGED (same target
#    artifact; only the loss shape differs), so this step is a NO-OP for run10b:
bash conversion/builds/transfer_pools_to_mn5.sh mimicgen_allemb_frontside_flowraft32
#    + put manifest.json in the pool root as flow_manifest.json (FLOW_ARTIFACT_CHECK reads it there)
# 4. verify on a login node
LOCAL=0 bash dryrun_guards.sh
```

**No pretrained weights are staged and no RAFT is needed on the cluster** — the model never
contains a flow network; the targets are data. This is the one external-artifact burden the DINO
and villa-X arms carried that this arm does not.

## Reporting

Report **both** numbers, as every arm on this benchmark must: the PANDA10 `mean(10)` /
`mean(8, ∩ts2)` sweep, **and** the Table-I-comparable 6-task@60k cut (Coffee/Square/Stack × D0/D1),
so the result can enter Table I without silently changing protocol mid-row.

**Pre-registered, before any result:**
- *Power.* At 50 rollouts × 10 combos the se of a **difference** between two measured arms is
  ≈ 0.025, so only |Δ| ≥ 0.05 registers clearly. LAOF's own +4.2 pp would sit at ≈1.7σ; the
  closest published prior on this simulator family (Latent Policy Steering, arXiv 2507.13340,
  cross-embodiment robosuite) measured +1.5 to +3.3 pp. **An underpowered null is UNDERPOWERED,
  not "no effect."** Read the 3-checkpoint trend and the paired combos, not one cell.
- *The arm-dominated-flow hypothesis.* The frontside cameras are robot-dominated and object-poor,
  and the sanity panels show the flow is crisply **arm**-localized. So this arm supervises mostly
  **embodiment-specific** motion in a latent that must transfer across 5 robots. It could help
  (denser motion signal) or hurt (amplified embodiment identity — the mechanism that sank LIBERO
  run6). Either sign is the finding.
- *The probe is not circular here* (no action ever touches the teacher) but it has misranked SR
  four times on this project. Collapse gate and datapoint only.
