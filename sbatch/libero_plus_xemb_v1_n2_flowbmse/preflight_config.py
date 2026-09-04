"""Pre-flight: does the DEPLOYED package accept run13's generated config?

Runs on a login node in seconds, and answers the questions that would otherwise only surface
inside a queued job:

  1. Does LAMConfig construct from this config at all? `__post_init__` fail-closes on several
     flow fields, and one of them -- flow_decoder_weight -- is deliberately ABSENT from the JSON
     (the CLI is its only source), so it must be injected. Getting that wrong makes every guard
     block die on construction; that is exactly the bug this script was written to catch.
  2. Does the deployed snapshot actually HONOUR flow_loss_shape? Construction is
     getattr-tolerant, so a snapshot predating bounded_mse accepts the key, ignores it, and
     trains smooth_l1 while every log line says otherwise.
  3. Do the negative controls fail? A config check that cannot fail is not a check.

    PYTHONPATH=<snapshot>/src python preflight_config.py <config.json> [--lambda 0.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--lambda", dest="lam", type=float, default=0.5)
    args = ap.parse_args()

    import lerobot_policy_lam_plain as pkg
    from lerobot_policy_lam_plain.configuration_lam import LAMConfig
    import lerobot_policy_lam_plain.core_model as cm

    print(f"package   {Path(pkg.__file__).resolve().parent}")
    raw = json.loads(Path(args.config).read_text())
    fields = LAMConfig.__dataclass_fields__

    # --- 2. the deployed tree must honour the two run10b fields ------------------------------
    for k in ("flow_loss_shape", "flow_clip_px"):
        assert k in fields, (
            f"PREFLIGHT_FAIL the deployed package has no {k} field -- it predates bounded_mse and "
            f"would silently train smooth_l1. Point PYTHONPATH at the run10b snapshot.")
    assert tuple(cm.FLOW_TARGET_HW) == (32, 32) and cm.FLOW_CHANNELS == 2, "PREFLIGHT_FAIL flow grid"
    print(f"honours   flow_loss_shape + flow_clip_px; grid {tuple(cm.FLOW_TARGET_HW)} x {cm.FLOW_CHANNELS}")

    # --- 1. construction ----------------------------------------------------------------------
    kw = {k: v for k, v in raw["policy"].items() if k in fields}
    assert "flow_decoder_weight" not in raw["policy"], "PREFLIGHT_FAIL lambda is in the JSON"
    kw["flow_decoder_weight"] = args.lam
    cfg = LAMConfig(**kw)
    print(f"CONSTRUCT_OK use_flow_decoder={cfg.use_flow_decoder} shape={cfg.flow_loss_shape} "
          f"clip={cfg.flow_clip_px} norm_scale={cfg.flow_norm_scale} "
          f"conditioning={cfg.flow_decoder_conditioning} diagnostics={cfg.flow_diagnostics}")
    print(f"           odi={cfg.observation_delta_indices} camera={cfg.camera_keys} "
          f"latent=[{cfg.code_seq_len}, {cfg.quant_dim}] aug={cfg.dual_view_augmentation}")

    # --- 3. negative controls: each of these MUST raise ---------------------------------------
    def must_raise(label: str, **over) -> None:
        bad = dict(kw)
        bad.update(over)
        try:
            LAMConfig(**bad)
        except Exception as exc:  # noqa: BLE001
            print(f"NEGATIVE_OK  {label:34s} -> {type(exc).__name__}: {str(exc).splitlines()[0][:78]}")
            return
        raise SystemExit(f"NEGATIVE_FAIL {label} was ACCEPTED -- that guard cannot fail, so it is "
                         f"not a guard")

    must_raise("lambda omitted (0.0)", flow_decoder_weight=0.0)
    must_raise("bounded_mse with clip 0", flow_clip_px=0.0)
    must_raise("smooth_l1 with a live clip", flow_loss_shape="smooth_l1")
    must_raise("unknown loss shape", flow_loss_shape="huber")
    must_raise("flow_norm_scale 0", flow_norm_scale=0.0)
    must_raise("frame-conditioned + bad name", flow_decoder_conditioning="latent")
    print("PREFLIGHT_OK")


if __name__ == "__main__":
    main()
