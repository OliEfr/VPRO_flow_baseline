"""Derive run13's export / probe / policy stages from run7 (dino)'s, by asserted patches.

Those three stages are LIBERO-plus pipeline plumbing, not flow-specific: the export runs the
LAM's encoder over the original pool, the probe reads the labeled root, the policy trains
SmolVLA on the mix. run7 is the most recently cloned arm here, so it is the template -- and
copying it mechanically, with every replacement asserted to apply exactly once, is safer than
retyping 580 lines and hoping the differences are the intended ones.

Run with the reference bundle available:
    python derive_downstream_stages.py --ref-dir <dir holding the run7 scripts>

Deltas beyond renaming, each argued at the site:
  * the DINO_PREFLIGHT block becomes a FLOW_CKPT_CHECK (same purpose: refuse a checkpoint from
    the wrong arm before spending the export)
  * the export gains an assertion that the flow columns did NOT travel into the labeled root
  * the probe gains a hard VALID_ROW_CHECK on 7,228,830 -- run7's README calls that count
    mandatory but no run7 script actually asserts it
  * walltimes are cut from 36 h to measured-plus-headroom (see WALLTIME notes below)
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).parent

SNAP_OLD = "lerobot_policy_lam_plain_dino_525dc02_20260808"
SNAP_NEW = "lerobot_policy_lam_plain_flow_3da8dc0_20260902"

FLOW_CKPT_BLOCK = '''# --- FLOW_CKPT_CHECK: refuse a checkpoint from the wrong arm, before spending the export ---
# The export runs the IDM encoder only -- the flow decoder is never invoked and the ORIGINAL pool
# (no flow columns) is what gets read, exactly as run10b does on MimicGen. So this check is not
# about flow data being present; it is about identity. A LAM with use_flow_decoder=false is
# run3's teacher, and exporting it under the run13 stem would silently produce a duplicate of
# run3's labels that every downstream guard would wave through.
python - "$CHECKPOINT_PATH" <<'PYEOF'
import json, pathlib, sys
cfg = json.loads((pathlib.Path(sys.argv[1]) / "config.json").read_text())
assert cfg["type"] == "lam_plain", f"FLOW_CKPT_CHECK_FAIL policy type {cfg['type']!r}"
assert cfg.get("use_flow_decoder") is True, (
    "FLOW_CKPT_CHECK_FAIL this checkpoint has use_flow_decoder=false -- it is run3's teacher (or "
    "a gate-off run), not run13's. Exporting it under the flowbmse stem would produce a duplicate "
    "of run3's labels.")
assert cfg.get("flow_loss_shape") == "bounded_mse", (
    f"FLOW_CKPT_CHECK_FAIL flow_loss_shape={cfg.get('flow_loss_shape')!r} -- expected bounded_mse. "
    "A smooth_l1 checkpoint is the objective the 2026-09-02 investigation refuted; there is no "
    "LIBERO-plus arm for it.")
assert abs(float(cfg.get("flow_clip_px", 0)) - 3.62) < 1e-9, (
    f"FLOW_CKPT_CHECK_FAIL flow_clip_px={cfg.get('flow_clip_px')!r}, expected 3.62")
assert cfg.get("camera_key") == "observation.images.frontview_image", (
    f"FLOW_CKPT_CHECK_FAIL camera_key={cfg.get('camera_key')!r}")
assert cfg.get("future_frame_offsets") in ([5], (5,)), (
    f"FLOW_CKPT_CHECK_FAIL offsets {cfg.get('future_frame_offsets')}")
assert cfg.get("quant_dim") == 8 and cfg.get("code_seq_len") == 1, "FLOW_CKPT_CHECK_FAIL latent geometry"
print(f"FLOW_CKPT_CHECK_OK use_flow_decoder=True shape={cfg.get('flow_loss_shape')} "
      f"clip={cfg.get('flow_clip_px')} norm_scale={cfg.get('flow_norm_scale')} "
      f"lambda={cfg.get('flow_decoder_weight')} camera={cfg.get('camera_key')} "
      f"latent=[{cfg.get('code_seq_len')}, {cfg.get('quant_dim')}]")
PYEOF
'''

VALID_ROW_BLOCK = '''# --- VALID_ROW_CHECK: the arms must be scoring the SAME frames, or the comparison is void ---
# 7,469,325 rows exported (48,099 episodes; the pool's 7,470,370 minus the 1,045 frames of the 4
# corrupt kinova3 episodes) minus 5 per episode with no t+5 target = 7,228,830. Every arm on this
# dataset with future_frame_offsets [5] must land on exactly this number; run3 and run7 both did.
# run7's README calls the count mandatory but no run7 script asserts it -- a documented invariant
# that nothing enforces is a comment, so run13 enforces it.
EXPECT_VALID_ROWS = 7_228_830
if valid is not None and int(valid) != EXPECT_VALID_ROWS:
    fail.append(f"valid rows {int(valid):,} != {EXPECT_VALID_ROWS:,} exactly -- these are not the "
                f"same frames run3/run7 were scored on, so the probe comparison is void "
                f"(expected 7,469,325 exported rows - 5 x 48,099 episodes)")
'''


def patch(text: str, pairs: list[tuple[str, str]], name: str) -> str:
    for old, new in pairs:
        n = text.count(old)
        assert n == 1, f"PATCH_FAIL[{name}] {n} occurrences of: {old[:110]!r}"
        text = text.replace(old, new)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    # ---------------- 06: label export ----------------
    src = (args.ref_dir / "label_export_dino.sh").read_text()
    # the DINO preflight block, replaced wholesale
    a = src.index("# --- DINO PREFLIGHT")
    b = src.index("# --- derive --latent_sequence_index")
    src = src[:a] + FLOW_CKPT_BLOCK + "\n" + src[b:]
    out = patch(src, [
        ("# === LIBERO-plus xemb_v1_n2 — LATENT LABEL EXPORT, DINO teacher (frozen DINOv3-S/16 tokenizer) ===",
         "# === LIBERO-plus run13 — STAGE 6: LATENT LABEL EXPORT, bounded-MSE flow teacher ===\n"
         "#\n"
         "# Derived from the run7 (DINO) export by derive_downstream_stages.py. Reads the ORIGINAL\n"
         "# pool, not the flow twin: the export runs the encoder only, and reading the twin would\n"
         "# drag its 32 GB flow column into the labeled root for no benefit."),
        ("#SBATCH -J lpn2_label_dino", "#SBATCH -J lpn2_label_flowbmse"),
        ("RUN_SET=libero_plus_xemb_v1_n2_dino", "RUN_SET=libero_plus_xemb_v1_n2_flowbmse"),
        ("VIEW=dino", "VIEW=flowbmse"),
        (f"POLICY_CODE_DIR=$CODE_DIR/{SNAP_OLD}", f"POLICY_CODE_DIR=$CODE_DIR/{SNAP_NEW}"),
        # WALLTIME: run3's export took 5:21:14 and run7's 7:11:54, both 1 GPU. This arm's export
        # is the same work as run3's (the flow decoder is not in the loop), so 12 h is >2x
        # headroom -- and a 36 h request invites Slurm to defer the job behind a reservation.
        ("#SBATCH -t 36:00:00", "#SBATCH -t 12:00:00"),
        # the labeled root must not inherit flow columns
        ('print("SHAPE_CHECK_OK [1,8], 48,103 episodes, all 4 cameras carried across")',
         'for k in info["features"]:\n'
         '    assert not k.startswith("flow_labels."), (\n'
         '        f"SHAPE_CHECK_FAIL {k} travelled into the labeled root -- the export must read the\\n"\n'
         '        "ORIGINAL pool, not the flow twin; a labeled root carrying the flow column is 32 GB\\n"\n'
         '        "larger than every other arm\'s and no longer structurally comparable.")\n'
         'print("SHAPE_CHECK_OK [1,8], 48,103 episodes, all 4 cameras, no flow columns carried across")'),
    ], "06")
    (args.out_dir / "06_label_export_flowbmse.sh").write_text(out)
    assert "dino" not in out.lower().replace("derived from the run7 (dino) export", ""), \
        "RESIDUE_FAIL dino survives in 06"
    print(f"WROTE 06_label_export_flowbmse.sh  ({len(out.splitlines())} lines)")

    # ---------------- 07: probe gate ----------------
    src = (args.ref_dir / "probe_dino.sh").read_text()
    out = patch(src, [
        ("# === LIBERO-plus xemb_v1_n2 — LATENT PROBE GATE, DINO teacher (frozen DINOv3-S/16 tokenizer) ===",
         "# === LIBERO-plus run13 — STAGE 7: LATENT PROBE GATE, bounded-MSE flow teacher ===\n"
         "#\n"
         "# Derived from the run7 (DINO) probe by derive_downstream_stages.py.\n"
         "#\n"
         "# ⚠ THIS IS A COLLAPSE DETECTOR, NOT A QUALITY GATE, and run13 is the arm that proves why.\n"
         "# On MimicGen, run10b's ridge probe came in BELOW its comparator (0.2924 vs 0.3842) and its\n"
         "# SR came in ABOVE it (+0.014/+0.020); run10-mg probed the HIGHEST MLP R2 of any arm and\n"
         "# scored below the no-flow baseline. Probe R2 has now misranked working teachers on this\n"
         "# benchmark four times (dual-view, CLAM, DINO, and both flow arms). So: R2 >= 0.30 and\n"
         "# std >= 0.2 mean 'the latent did not collapse' and nothing more. Do NOT cancel the policy\n"
         "# because this number is lower than run3's 0.5941 -- that comparator is printed below for\n"
         "# the record, not as a threshold."),
        ("RUN_SET=libero_plus_xemb_v1_n2_dino", "RUN_SET=libero_plus_xemb_v1_n2_flowbmse"),
        ("VIEW=dino", "VIEW=flowbmse"),
        ("#SBATCH -J lpn2_probe_dino", "#SBATCH -J lpn2_probe_flowbmse"),
        # the hard row-count invariant, inserted before the failure verdict
        ('if fail:\n    raise SystemExit("GATE_FAIL: "', VALID_ROW_BLOCK + 'if fail:\n    raise SystemExit("GATE_FAIL: "'),
        ('print("GATE_OK teacher is healthy")',
         'print(f"GATE_OK teacher is healthy (run3 single-view teacher probed 0.5941 MLP for\\n'
         '  reference; this is a comparator, NOT a threshold -- see the header)")'),
    ], "07")
    (args.out_dir / "07_probe_flowbmse.sh").write_text(out)
    print(f"WROTE 07_probe_flowbmse.sh  ({len(out.splitlines())} lines)")

    # ---------------- 08: policy ----------------
    src = (args.ref_dir / "train_policy_run7_dino.sh").read_text()
    out = patch(src, [
        ("#SBATCH -J lpn2_run7_dino", "#SBATCH -J lpn2_run13_flowbmse"),
        ("RUN_SET=libero_plus_xemb_v1_n2_dino", "RUN_SET=libero_plus_xemb_v1_n2_flowbmse"),
        ("ARM=run7_dino", "ARM=run13_flowbmse"),
        ("MIX_PATH=$SCRIPT_DIR/mix_run7_dino.yaml", "MIX_PATH=$SCRIPT_DIR/mix_run13_flowbmse.yaml"),
        ("DS_REPO=oliver/libero_plus_xemb_v1_n2_dino_labeled",
         "DS_REPO=oliver/libero_plus_xemb_v1_n2_flowbmse_labeled"),
        ("DS_ROOT=$SCRATCH/runs_lerobot/latent_labels/libero_plus_xemb_v1_n2_dino_labeled",
         "DS_ROOT=$SCRATCH/runs_lerobot/latent_labels/libero_plus_xemb_v1_n2_flowbmse_labeled"),
        # WALLTIME: run3's policy took 18:36:12 and run7's 20:35:25, both 2 GPUs, for identical
        # work -- the dino page's own lesson is that "same work => same wall-clock" does not hold
        # on this cluster. 30 h is ~1.45x the slower of the two.
        ("#SBATCH -t 36:00:00", "#SBATCH -t 30:00:00"),
    ], "08")
    (args.out_dir / "08_train_policy_run13.sh").write_text(out)
    print(f"WROTE 08_train_policy_run13.sh  ({len(out.splitlines())} lines)")

    # ---------------- residue sweep ----------------
    for f in ("06_label_export_flowbmse.sh", "07_probe_flowbmse.sh", "08_train_policy_run13.sh"):
        t = (args.out_dir / f).read_text()
        for banned in (SNAP_OLD, "_n2_dino", "run7_dino", "dino_model_name", "DINO_PREFLIGHT"):
            assert banned not in t, f"RESIDUE_FAIL {banned!r} still in {f}"
        (args.out_dir / f).chmod(0o755)
        print(f"  {f}  md5={hashlib.md5(t.encode()).hexdigest()}  residue-clean")
    print("DERIVE_OK")


if __name__ == "__main__":
    main()
