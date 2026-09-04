"""Generate run13's LAM config + policy mix from run3's, with asserted minimal deltas.

run13 (LIBERO-plus flow bounded-MSE) must differ from run3 (ours, single-view) in the flow
objective and NOTHING ELSE -- same 31,188 teacher episodes, same camera, same schedule, same
seed, same 8-d latent, same policy recipe and the same 400-demo budget. This script is what
makes that a checked fact instead of an intention, and stage 5's EQUIVALENCE guard re-checks it
on the cluster at submit time.

    python make_flowbmse_bundle_lp.py --flow-norm-scale <value from the artifact manifest>

WHY IT TAKES flow_norm_scale AS AN ARGUMENT. That constant is the flow RMS of THIS artifact,
printed by verify_flow_artifact_lp.py (stage 2) as FLOW_NORM_SCALE. It cannot be inherited from
MimicGen (1.650974) and it cannot be guessed from a sample: the MimicGen build's 22-episode
spot check was 7.5% off the full-artifact value. Run this AFTER stage 2, and the value it
writes is re-asserted against the manifest by stage 5.

  Under bounded_mse the loss does not USE flow_norm_scale -- the clip is the normalizer -- but
  the config field is still required non-zero by LAMConfig.__post_init__ and is still asserted
  against the manifest, because it is the cheapest available proof that the config and the
  artifact on disk came from the same build.

DELIBERATE DIFFERENCE FROM THE DINO CLONE, which is otherwise the template here: dino's
EQUIVALENCE allows dataset.episodes to differ from the reference. run13's must not -- the arms
are only comparable if the teacher sees the same episodes -- so `episodes` is asserted equal and
only {repo_id, root} may move (they point at the flow twin).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).parent
REF_DIR_DEFAULT = HERE.parent / "libero_plus_xemb_v1_n2"

RUN_SET = "libero_plus_xemb_v1_n2_flowbmse"
LABELED_STEM = f"{RUN_SET}_labeled"
SCRATCH = "/gpfs/scratch/ehpc637/oliver_hausdorfer"
FLOW_POOL_STEM = "libero_plus_xemb_v1_flowraft32"

# The 7 flow keys, and the whole of this arm. flow_decoder_weight (lambda) is DELIBERATELY not
# among them: it is CLI-injected by stage 5 so that a dropped flag fails closed instead of
# silently training with a stale weight.
FLOW_KEYS = {
    "use_flow_decoder": True,
    "flow_label_key": "flow_labels.raft_dt5",
    "flow_norm_scale": None,  # filled from --flow-norm-scale
    "flow_diagnostics": True,
    "flow_decoder_conditioning": "latent_only",
    "flow_loss_shape": "bounded_mse",
    # LAOF's PROCGEN sigma=0.01 x our 256-px diagonal. Measured against THIS pool (job 45408363,
    # 22 episodes): p99 = 16.65 px, so the clip is load-bearing. Kept identical to run10b's so
    # that run13 vs run10b moves the benchmark, not the objective.
    "flow_clip_px": 3.62,
}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow-norm-scale", type=float, required=True)
    ap.add_argument("--ref-dir", type=Path, default=REF_DIR_DEFAULT)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()
    assert args.flow_norm_scale > 0, "flow_norm_scale must be > 0"

    ref_cfg_p = args.ref_dir / "libero_plus_lam_single_train_config.json"
    ref_mix_p = args.ref_dir / "mix_run3_single.yaml"
    ref_pol_p = args.ref_dir / "latent_smolvla_libero_plus_policy_config.json"
    ref_eps_p = args.ref_dir / "label_episodes.json"
    for p in (ref_cfg_p, ref_mix_p, ref_pol_p, ref_eps_p):
        assert p.exists(), f"REF_MISSING {p}"

    # --- 1. the LAM teacher config ------------------------------------------------------------
    ref = json.loads(ref_cfg_p.read_text())
    out = json.loads(ref_cfg_p.read_text())
    flow = dict(FLOW_KEYS)
    flow["flow_norm_scale"] = round(args.flow_norm_scale, 6)
    for k in flow:
        assert k not in ref["policy"], f"REF_ALREADY_HAS {k} -- reference is not the plain arm"
    out["policy"].update(flow)
    out["dataset"]["repo_id"] = f"oliver/{FLOW_POOL_STEM}"
    out["dataset"]["root"] = f"{SCRATCH}/cache/huggingface/lerobot/{FLOW_POOL_STEM}"

    # asserted minimal delta
    pol_diff = {k for k in set(out["policy"]) | set(ref["policy"])
                if out["policy"].get(k, "<absent>") != ref["policy"].get(k, "<absent>")}
    assert pol_diff == set(flow), f"POLICY_DIFF_FAIL {sorted(pol_diff)} != {sorted(flow)}"
    ds_diff = {k for k in set(out["dataset"]) | set(ref["dataset"])
               if out["dataset"].get(k, "<absent>") != ref["dataset"].get(k, "<absent>")}
    assert ds_diff == {"repo_id", "root"}, f"DATASET_DIFF_FAIL {sorted(ds_diff)}"
    assert out["dataset"]["episodes"] == ref["dataset"]["episodes"], "EPISODES_FAIL"
    assert len(out["dataset"]["episodes"]) == 31188, "EPISODE_COUNT_FAIL"
    assert out["seed"] == ref["seed"] == 1000
    assert out["policy"]["future_frame_offsets"] == [5], "OFFSET_FAIL"
    assert out["policy"]["camera_keys"] == ["observation.images.frontview_image"], "CAMERA_FAIL"
    assert out["policy"]["dual_view_augmentation"] is False, "AUG_FAIL flow arm forbids dual-view aug"
    assert out["policy"]["quant_dim"] == 8 and out["policy"]["code_seq_len"] == 1, "LATENT_FAIL"
    assert "flow_decoder_weight" not in out["policy"], "LAMBDA_IN_CONFIG_FAIL lambda must be CLI-only"

    cfg_p = args.out_dir / "libero_plus_lam_flowbmse_train_config.json"
    cfg_p.write_text(json.dumps(out, indent=4))
    print(f"WROTE {cfg_p.name}  policy keys {len(ref['policy'])} -> {len(out['policy'])}, "
          f"flow_norm_scale={flow['flow_norm_scale']}, clip={flow['flow_clip_px']} px")

    # --- 2. the policy mix --------------------------------------------------------------------
    mix = ref_mix_p.read_text()
    old_repo = "oliver/libero_plus_xemb_v1_n2_lamsingle_labeled"
    old_root = f"{SCRATCH}/runs_lerobot/latent_labels/libero_plus_xemb_v1_n2_lamsingle_labeled"
    n_repo, n_root = mix.count(old_repo), mix.count(old_root)
    assert n_repo == 4 and n_root == 4, f"MIX_SOURCE_FAIL repo x{n_repo} root x{n_root}, expected 4 each"
    mix = mix.replace(old_root, f"{SCRATCH}/runs_lerobot/latent_labels/{LABELED_STEM}")
    mix = mix.replace(old_repo, f"oliver/{LABELED_STEM}")
    # The dino clone shipped run3's _note verbatim and it still reads "single-view"; a stale note
    # is how a mix ends up misattributed in a results table. Rewrite it, and prove it changed.
    old_note_start = "_note: 'run3 ours single-view"
    assert mix.startswith(old_note_start), "MIX_NOTE_FAIL unexpected note shape"
    end = mix.index("\nmixed_source_block_size:")
    new_note = (
        "_note: 'run13 LAOF-style flow bounded-MSE: identical to run3 (panda N-budget + play\n"
        "  action+latent; iiwa/kinova3 latent-only) except the latent comes from the flow-supervised\n"
        "  teacher. Reads the run13 flowbmse labeled root.'"
    )
    mix = new_note + mix[end:]
    assert "single-view" not in mix.split("mixed_source_block_size")[0], "MIX_NOTE_FAIL note not rewritten"
    assert old_repo not in mix and old_root not in mix, "MIX_REPOINT_FAIL a reference root survived"
    mix_p = args.out_dir / "mix_run13_flowbmse.yaml"
    mix_p.write_text(mix)
    print(f"WROTE {mix_p.name}  4 sources repointed at {LABELED_STEM}, _note rewritten")

    # --- 3. verbatim carries ------------------------------------------------------------------
    for src in (ref_pol_p, ref_eps_p):
        dst = args.out_dir / src.name
        shutil.copy(src, dst)
        assert md5(dst) == md5(src), f"COPY_FAIL {src.name}"
        print(f"COPIED {src.name} verbatim  md5={md5(dst)}")

    eps = json.loads(ref_eps_p.read_text())
    n = len(eps) if isinstance(eps, list) else len(eps.get("episodes", []))
    print(f"label_episodes.json holds {n} episodes (48,103 pool minus the 4 corrupt kinova3)")
    print("BUNDLE_GEN_OK")


if __name__ == "__main__":
    main()
