"""Generate this arm's teacher config and policy mix FROM arm A's, so they cannot drift.

Derived files get a generator, not a hand edit (the bundle-generation precedent:
vpro conversion/build_splits.py). Two outputs, both written next to this script:

  mimicgen_lam_flow_train_config.json   arm A's 2-frame single-view teacher config with
                                        EXACTLY six keys changed (dataset.repo_id,
                                        dataset.root -> the flow pool; policy
                                        use_flow_decoder / flow_label_key / flow_norm_scale /
                                        flow_diagnostics). flow_decoder_weight is NOT written
                                        here: it is CLI-injected from the calibration, the
                                        CLAM-arm BETA pattern.
  mix_run_flow.yaml                     arm A's mix_run3_single.yaml with ONLY the labeled-pool
                                        stem substituted (lamsingle -> lamflow). Weights and
                                        episode lists stay byte-identical.

Usage (on st-07, env mg-latent, after the flow artifact's manifest exists):
    python make_flow_bundle.py --flow-norm-scale <from manifest.json> [--arm-a-dir <path>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ARM_A_DIR_DEFAULT = Path("/home/admin_07/project_repos/vpro_mimicgen_eval/mimicgen_xemb_v1_2frame")
FLOW_POOL_STEM = "mimicgen_allemb_frontside_flowraft32"
SCRATCH_LEROBOT = "/gpfs/scratch/ehpc637/oliver_hausdorfer/cache/huggingface/lerobot"

# The complete set of keys this arm is allowed to change. The teacher's EQUIVALENCE_CHECK
# asserts exactly this set at run time; keep the two in sync.
ALLOWED_POLICY_KEYS = {
    "use_flow_decoder",
    "flow_label_key",
    "flow_norm_scale",
    "flow_diagnostics",
    "flow_decoder_conditioning",
}
ALLOWED_DATASET_KEYS = {"repo_id", "root"}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--flow-norm-scale", type=float, required=True,
                   help="global RMS of the valid flow components, from the artifact manifest")
    p.add_argument("--arm-a-dir", type=Path, default=ARM_A_DIR_DEFAULT)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).parent)
    args = p.parse_args()

    if not args.flow_norm_scale > 0:
        raise SystemExit("--flow-norm-scale must be > 0 (take it from manifest.json)")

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
    new_mix = ref_mix.replace("_lamsingle_2f_labeled", "_lamflow_2f_labeled")
    new_mix = new_mix.replace(
        "run3 ours single-view:", "flow arm (LAOF-style aux flow decoder), single-view:"
    )
    out_mix = args.out_dir / "mix_run_flow.yaml"
    out_mix.write_text(new_mix)
    mask_a = ref_mix.replace("_lamsingle_2f_labeled", "_STEM_")
    mask_b = new_mix.replace("_lamflow_2f_labeled", "_STEM_")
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
