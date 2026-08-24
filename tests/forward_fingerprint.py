"""Deterministic forward fingerprint of the LAM, with the flow decoder OFF.

Prints a handful of numbers. Run it against the pristine base tree and against this tree; if
the two outputs are bit-identical, the flow port changed nothing on the existing code path.
That is what makes "additive" a checked claim rather than an assertion.

This matters more than usual here. Every LIBERO-plus / MimicGen result in the paper was
produced by the 0da75e5e tree, and the flow arm is only interpretable if its control half is
that same tree. A silent change to the default path would invalidate the comparison without
changing anything visible in a loss curve.

Expected (must match the frozen tree and the dino/clam receipts):
    FINGERPRINT loss=6.261017322540e-01
    FINGERPRINT n_params=99306
    FINGERPRINT n_optim_groups=2

Usage:
    PYTHONPATH=<tree>/src python tests/forward_fingerprint.py

Adapted from the identically-purposed scripts in lerobot_policy_lam_plain_{dino,clam}.
"""

import sys
from types import SimpleNamespace

import torch

import lerobot_policy_lam_plain  # noqa: F401  -- registers the "lam_plain" choice
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy

print(f"FINGERPRINT tree={lerobot_policy_lam_plain.__file__}")
LAMConfig = PreTrainedConfig.get_choice_class("lam_plain")

torch.manual_seed(1000)
config = LAMConfig(
    device="cpu",
    future_frame_offsets=[5],
    image_size=(128, 128),
    patch_size=(16, 16),
    dim=32,
    quant_dim=8,
    code_seq_len=1,
    spatial_depth=1,
    temporal_depth=1,
    dim_head=16,
    heads=2,
    channels=3,
)
dataset_meta = SimpleNamespace(
    features={
        "observation.images.frontview_image": {
            "dtype": "video",
            "shape": [128, 128, 3],
            "names": ["height", "width", "channel"],
        },
        "action": {"dtype": "float32", "shape": [7], "names": ["action"]},
    },
    stats={},
)

torch.manual_seed(1000)
policy = make_policy(config, ds_meta=dataset_meta)
policy.eval()

torch.manual_seed(2000)
batch = {
    "observation.images.frontview_image": torch.rand(4, 2, 3, 128, 128),
    "observation.images.frontview_image_is_pad": torch.zeros(4, 2, dtype=torch.bool),
    "episode_index": torch.tensor([0, 1, 2, 3]),
}

torch.manual_seed(3000)
loss, out = policy.forward(batch)
print(f"FINGERPRINT loss={loss.item():.12e}")
print(f"FINGERPRINT delta_indices={config.action_delta_indices}")
print(f"FINGERPRINT use_flow_decoder={getattr(config, 'use_flow_decoder', '<absent>')}")
print(f"FINGERPRINT has_flow_decoder={getattr(policy.lam, 'flow_decoder', None) is not None}")
print(f"FINGERPRINT n_params={sum(p.numel() for p in policy.parameters())}")
print(f"FINGERPRINT n_optim_groups={len(policy.get_optim_params())}")
sys.exit(0)
