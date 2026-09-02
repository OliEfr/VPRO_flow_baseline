"""Generate this arm's teacher config and policy mix FROM arm A's, so they cannot drift.

⚠ THIS IS THE run10b / bounded_mse BUNDLE. It is a byte-copy of
mimicgen_xemb_v1_2frame_flow_zo (run10-mg, the smooth_l1 arm) with the loss SHAPE changed and
nothing else. The `_zo` bundle is NOT edited: run10-mg stays exactly reproducible, and this arm
supersedes by ADDING -- the rule that directory learned the hard way in 2026-08-26.

Derived files get a generator, not a hand edit (the bundle-generation precedent:
vpro conversion/build_splits.py). Two outputs, both written next to this script:

  mimicgen_lam_flow_train_config.json   arm A's 2-frame single-view teacher config with
                                        EXACTLY the ALLOWED_POLICY_KEYS below changed, plus
                                        dataset.repo_id / dataset.root -> the flow pool.
                                        flow_decoder_weight is NOT written here: it is
                                        CLI-injected from the calibration (CLAM-arm BETA
                                        pattern), so a dropped flag fails closed.
  mix_run_flow.yaml                     arm A's mix_run3_single.yaml with ONLY the labeled-pool
                                        stem substituted (lamsingle -> lamflow). Weights and
                                        episode lists stay byte-identical.

⚠ flow_decoder_weight (lambda) is NOT transferable from run10-mg. The gradient scale of
bounded_mse is unrelated to smooth_l1's, so run10-mg's committed 1.5085e-03 is meaningless here
and stage 1 must re-calibrate from scratch.

Usage (on st-07, env mg-latent):
    python make_flow_bundle.py --flow-norm-scale <from manifest.json> \
        --flow-loss-shape bounded_mse --flow-clip-px 3.62
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARM_A_DIR_DEFAULT = Path("/home/admin_07/project_repos/vpro_mimicgen_eval/mimicgen_xemb_v1_2frame")
FLOW_POOL_STEM = "mimicgen_allemb_frontside_flowraft32"
SCRATCH_LEROBOT = "/gpfs/scratch/ehpc637/oliver_hausdorfer/cache/huggingface/lerobot"
# This arm's labeled-pool marker. DISTINCT from run10-mg's "lamflow" on purpose -- see the note
# at the mix substitution. Every guard in this bundle greps for THIS marker, not "lamflow".
LABELED_MARKER = "lamfbmse"

# The complete set of keys this arm is allowed to change. The teacher's EQUIVALENCE_CHECK
# asserts exactly this set at run time; keep the two in sync.
ALLOWED_POLICY_KEYS = {
    "use_flow_decoder",
    "flow_label_key",
    "flow_norm_scale",
    "flow_diagnostics",
    "flow_decoder_conditioning",
    # --- run10b (bounded_mse) adds exactly these two, and nothing else ---
    "flow_loss_shape",
    "flow_clip_px",
}
ALLOWED_DATASET_KEYS = {"repo_id", "root"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flow-norm-scale", type=float, required=True,
                   help="global RMS of the valid flow components, from the artifact manifest")
    p.add_argument("--flow-loss-shape", choices=("smooth_l1", "bounded_mse"), required=True,
                   help="objective shape; bounded_mse is LAOF's (see the package's config comment)")
    p.add_argument("--flow-clip-px", type=float, default=0.0,
                   help="magnitude clip in px, REQUIRED (>0) for bounded_mse, must be 0 otherwise")
    p.add_argument("--arm-a-dir", type=Path, default=ARM_A_DIR_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = p.parse_args()

    if not args.flow_norm_scale > 0:
        raise SystemExit("--flow-norm-scale must be > 0 (take it from manifest.json)")
    # Fail closed here as well as in the package: a bundle whose config says bounded_mse with no
    # clip IS the unclipped variant, and it would look identical in every log downstream.
    if args.flow_loss_shape == "bounded_mse" and not args.flow_clip_px > 0:
        raise SystemExit("--flow-clip-px must be > 0 for bounded_mse (3.62 px is the measured value)")
    if args.flow_loss_shape == "smooth_l1" and args.flow_clip_px != 0.0:
        raise SystemExit("--flow-clip-px is only meaningful for bounded_mse; leave it at 0")

    # --- teacher config ---
    ref_path = args.arm_a_dir / "mimicgen_lam_single_train_config.json"
    cfg = json.loads(ref_path.read_text())
    cfg["dataset"]["repo_id"] = f"oliver/{FLOW_POOL_STEM}"
    cfg["dataset"]["root"] = f"{SCRATCH_LEROBOT}/{FLOW_POOL_STEM}"
    cfg["policy"]["use_flow_decoder"] = True
    cfg["policy"]["flow_label_key"] = "flow_labels.raft_dt5"
    cfg["policy"]["flow_norm_scale"] = args.flow_norm_scale
    # ON for the real run, not just calibration. Our d_flow also reads the detached first-frame
    # context, so it can fit flow from context alone and leave the 8-d latent untouched; FLOW_DIAG's
    # g_flow = |dL_flow/dz| is the only thing that distinguishes "flow supervision did not help"
    # from "flow supervision never reached the latent". Comparability-neutral: the key is inside
    # ALLOWED_POLICY_KEYS, and the diagnostic never writes into .grad.
    cfg["policy"]["flow_diagnostics"] = True
    # LAOF-faithful conditioning: their released d_flow (FlowDecoder_WOX1) reads the latent
    # and NOTHING else. With "frame_plus_latent" the head can solve most of the flow task
    # straight off the image (measured: 67-81% of the target), which drains the very gradient
    # this arm exists to measure. Inside ALLOWED_POLICY_KEYS, so comparability is unaffected.
    cfg["policy"]["flow_decoder_conditioning"] = "latent_only"
    # THE moved lever for run10b. run10-mg used smooth_l1(beta=0.1) on an UNBOUNDED target;
    # measured 2026-09-02, that puts 68.5% of the gradient on the 89.6% of cells carrying
    # <0.5 px (the sign of sub-pixel RAFT/AV1 noise in a static scene, vs 24% for LAOF's shape)
    # and the static region's L1 penalty cancels 88.7% of what an 8-d code gains on the arm
    # (theirs: 15.0%). Achievable nonlinear-8 fit of the target: 46.8% ours vs 80.3% theirs, and
    # a pure metric swap recovers essentially all of it.
    cfg["policy"]["flow_loss_shape"] = args.flow_loss_shape
    cfg["policy"]["flow_clip_px"] = args.flow_clip_px
    out_cfg = args.out_dir / "mimicgen_lam_flow_train_config.json"
    out_cfg.write_text(json.dumps(cfg, indent=4) + "\n")

    ref = json.loads(ref_path.read_text())
    pol_diff = {k for k in set(cfg["policy"]) | set(ref["policy"])
                if cfg["policy"].get(k) != ref["policy"].get(k)}
    ds_diff = {k for k in set(cfg["dataset"]) | set(ref["dataset"])
               if cfg["dataset"].get(k) != ref["dataset"].get(k)}
    assert pol_diff == ALLOWED_POLICY_KEYS, f"policy diff {sorted(pol_diff)}"
    assert ds_diff == ALLOWED_DATASET_KEYS, f"dataset diff {sorted(ds_diff)}"
    assert cfg["dataset"]["episodes"] == ref["dataset"]["episodes"], "episode lists differ"
    assert cfg.get("seed") == ref.get("seed"), "top-level seed differs"
    print(f"CONFIG_OK {out_cfg}")
    print(f"  policy diff:  {sorted(pol_diff)}")
    print(f"  dataset diff: {sorted(ds_diff)}  (episodes byte-identical: {len(cfg['dataset']['episodes'])})")

    # The teacher's EQUIVALENCE guard diffs against this copy and REFUSES TO RUN without it.
    # Shipped inside the bundle on purpose: the guard must not depend on another arm's directory
    # being present (or unmodified) on the cluster at submit time.
    out_ref = args.out_dir / "arm_a_reference_train_config.json"
    out_ref.write_text(ref_path.read_text())
    print(f"REFERENCE_OK {out_ref} (verbatim copy of {ref_path.name}; the EQUIVALENCE guard reads it)")

    # --- policy mix: pure stem substitution, verified by masking the stem and diffing ---
    ref_mix_path = args.arm_a_dir / "mix_run3_single.yaml"
    ref_mix = ref_mix_path.read_text()
    # ⚠ run10b writes to its OWN labeled-pool stem. run10-mg's `_lamflow_2f_labeled` must not be
    # reused: graft_2f_flow.sh `rm -rf`s its OUT_STEM, so sharing the stem would DELETE run10-mg's
    # grafted pool the first time this arm's graft ran. This is the same class of hazard as the
    # 2026-08-26 RUN_SET incident -- two arms differing by a suffix, one destructive step.
    new_mix = ref_mix.replace("_lamsingle_2f_labeled", f"_{LABELED_MARKER}_2f_labeled")
    new_mix = new_mix.replace(
        "run3 ours single-view:",
        "flow arm run10b (LAOF-style aux flow decoder, bounded_mse), single-view:",
    )
    out_mix = args.out_dir / "mix_run_flow.yaml"
    out_mix.write_text(new_mix)
    mask_a = ref_mix.replace("_lamsingle_2f_labeled", "_STEM_")
    mask_b = new_mix.replace(f"_{LABELED_MARKER}_2f_labeled", "_STEM_")
    n_sub = ref_mix.count("_lamsingle_2f_labeled")
    # only the _note line may differ once stems are masked
    diff_lines = [
        (a, b) for a, b in zip(mask_a.splitlines(), mask_b.splitlines(), strict=True) if a != b
    ]
    assert all("_note" in a or a.startswith(" ") and "single-view" in a for a, _ in diff_lines), (
        f"mix differs beyond the stem and the note: {diff_lines[:3]}"
    )
    print(f"MIX_OK {out_mix}  ({n_sub} stem substitutions; weights/episodes byte-identical)")
    print("BUNDLE_OK")


if __name__ == "__main__":
    main()
