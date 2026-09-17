"""Generate run14-lib's LAM config from the reference arm's, with asserted minimal deltas.

run14-lib (plain-LIBERO flow bounded-MSE) must differ from the reference arm lam1o5_side
(LAM 45408556 -> policy 45408565 -> 53.52 / 58.06 / 35.38) in the flow objective and NOTHING
ELSE -- same 16,825 teacher episodes, same sideview-only camera, same 70k schedule, same seed
1003, same 8-d latent. This script is what makes that a checked fact instead of an intention,
and stage 5's EQUIVALENCE guard re-checks it on the cluster at submit time.

    python make_flowbmse_bundle_lib.py --flow-norm-scale <value from the artifact manifest>

Runs on the MN5 LOGIN NODE (json + stdlib only, no pyarrow), because the reference config lives
in the cluster sbatch tree and that tree is authoritative for this arm family. Reading it in
place is what makes the EQUIVALENCE assert meaningful; a local copy could be stale.

WHY IT TAKES flow_norm_scale AS AN ARGUMENT. That constant is the flow RMS of THIS artifact,
printed by verify_flow_artifact_lib.py (stage 2) as FLOW_NORM_SCALE. It cannot be inherited
(MimicGen 1.650974, LIBERO-plus 2.187028) and it cannot be taken from stage 1's sample: the
MimicGen build's 22-episode spot check was 7.5% off the full-artifact value.

  Under bounded_mse the loss does not USE flow_norm_scale -- the clip is the normalizer -- but
  the config field is still required non-zero by LAMConfig.__post_init__ and is still asserted
  against the manifest, because it is the cheapest available proof that the config and the
  artifact on disk came from the same build.

NO POLICY MIX IS GENERATED HERE, unlike the LIBERO-plus sibling. The downstream policy stage of
this arm is the reference arm's own make_tv_mixes.py, run unmodified: it repoints the same
4-source t71 mix at whatever labeled export it is given, and the flow teacher's export is the
same shape ([8] latents over all 31,658 episodes). Nothing about the mix is view- or
teacher-dependent, which is exactly why "replace only the teacher and the export" is a complete
description of this arm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
# The reference arm's dir in the cluster sbatch tree. Overridable for a dry run elsewhere.
REF_DIR_DEFAULT = Path("/gpfs/projects/ehpc637/oliver_hausdoerfer/sbatch/rlfv_libero_xemb_v1_tv")
REF_CFG_NAME = "lam_plain_rlfv_xemb_v1_lam1o5_side_learned_train_config_v052.json"

TEACHER = "lam1o5_flowbmse"
SCRATCH = "/gpfs/scratch/ehpc637/oliver_hausdorfer"
FLOW_POOL_STEM = "libero_allemb_fourcam_fullfail_flowraft32"
EXPECT_TEACHER_EPISODES = 16825
CAMERA = "observation.images.sideview_image"

# The 7 flow keys, and the whole of this arm. flow_decoder_weight (lambda) is DELIBERATELY not
# among them: it is CLI-injected by stages 4 and 5 so that a dropped flag fails closed instead
# of silently training with a stale weight.
FLOW_KEYS = {
    "use_flow_decoder": True,
    "flow_label_key": "flow_labels.raft_dt5",
    "flow_norm_scale": None,  # filled from --flow-norm-scale
    "flow_diagnostics": True,
    "flow_decoder_conditioning": "latent_only",
    "flow_loss_shape": "bounded_mse",
    # LAOF's PROCGEN sigma=0.01 x our 256-px diagonal. Kept identical to run10b's and run13's so
    # that a cross-benchmark comparison moves the benchmark, not the objective. Stage 1's
    # CLIP_VERDICT confirms it is load-bearing on THIS pool before this value is committed.
    "flow_clip_px": 3.62,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-norm-scale", type=float, required=True)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    assert args.flow_norm_scale > 0, "flow_norm_scale must be > 0"

    ref_cfg_p = args.ref_dir / REF_CFG_NAME
    assert ref_cfg_p.exists(), f"REF_MISSING {ref_cfg_p}"

    ref = json.loads(ref_cfg_p.read_text())
    out = json.loads(ref_cfg_p.read_text())
    flow = dict(FLOW_KEYS)
    flow["flow_norm_scale"] = round(args.flow_norm_scale, 6)
    for k in flow:
        assert k not in ref["policy"], f"REF_ALREADY_HAS {k} -- reference is not the plain arm"
    out["policy"].update(flow)
    out["dataset"]["repo_id"] = FLOW_POOL_STEM
    out["dataset"]["root"] = f"{SCRATCH}/cache/huggingface/lerobot/{FLOW_POOL_STEM}"

    # --- asserted minimal delta ---------------------------------------------------------------
    pol_diff = {k for k in set(out["policy"]) | set(ref["policy"])
                if out["policy"].get(k, "<absent>") != ref["policy"].get(k, "<absent>")}
    assert pol_diff == set(flow), f"POLICY_DIFF_FAIL {sorted(pol_diff)} != {sorted(flow)}"
    ds_diff = {k for k in set(out["dataset"]) | set(ref["dataset"])
               if out["dataset"].get(k, "<absent>") != ref["dataset"].get(k, "<absent>")}
    assert ds_diff == {"repo_id", "root"}, f"DATASET_DIFF_FAIL {sorted(ds_diff)}"
    assert out["dataset"]["episodes"] == ref["dataset"]["episodes"], "EPISODES_FAIL"
    assert len(out["dataset"]["episodes"]) == EXPECT_TEACHER_EPISODES, \
        f"EPISODE_COUNT_FAIL {len(out['dataset']['episodes'])}"
    assert out["dataset"]["video_keys_to_load"] == [CAMERA], "VIDEO_KEYS_FAIL"
    assert out["policy"]["future_frame_offsets"] == [5], "OFFSET_FAIL"
    assert out["policy"]["camera_keys"] == [CAMERA], "CAMERA_FAIL"
    assert out["policy"]["camera_key"] == CAMERA, "CAMERA_KEY_FAIL"
    assert out["policy"]["dual_view_augmentation"] is False, \
        "AUG_FAIL the flow arm forbids dual-view aug (the precomputed flow came from raw frames)"
    assert out["policy"]["quant_dim"] == 8 and out["policy"]["code_seq_len"] == 1, "LATENT_FAIL"
    assert out["policy"]["image_size"] == [256, 256], "IMAGE_SIZE_FAIL"
    assert "flow_decoder_weight" not in out["policy"], "LAMBDA_IN_CONFIG_FAIL lambda must be CLI-only"
    # The reference config's own seed field is 1000 and is OVERRIDDEN to 1003 on the CLI by both
    # the reference chain and this arm's. Asserting it here keeps the two configs comparable and
    # documents that the seed does not live in this file.
    assert out["seed"] == ref["seed"] == 1000, f"SEED_FIELD_FAIL {out['seed']}"

    cfg_p = args.out_dir / f"lam_plain_rlfv_xemb_v1_{TEACHER}_learned_train_config_v052.json"
    cfg_p.write_text(json.dumps(out, indent=4))
    print(f"WROTE {cfg_p.name}")
    print(f"  policy keys {len(ref['policy'])} -> {len(out['policy'])}  (+{len(flow)} flow keys)")
    print(f"  flow_norm_scale={flow['flow_norm_scale']}  clip={flow['flow_clip_px']} px  "
          f"shape={flow['flow_loss_shape']}  conditioning={flow['flow_decoder_conditioning']}")
    print(f"  dataset -> {out['dataset']['root']}")
    print(f"  teacher episodes {len(out['dataset']['episodes'])}, camera {CAMERA}, "
          f"offsets {out['policy']['future_frame_offsets']}, latent "
          f"[{out['policy']['code_seq_len']}, {out['policy']['quant_dim']}]")
    print("  seed field 1000 (overridden to 1003 on the CLI, as in the reference chain)")
    print("BUNDLE_GEN_OK")


if __name__ == "__main__":
    main()
