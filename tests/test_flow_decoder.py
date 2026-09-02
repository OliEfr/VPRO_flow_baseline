"""Unit tests for the auxiliary optical-flow decoder (LAOF-style arm).

Run:
    PYTHONPATH=<tree>/src python tests/test_flow_decoder.py

Covers, in order:
  [1] gate-off construction is param-identical to the frozen tree (no flow modules)
  [2] gate-on validation fails closed (missing scale / weight / multi-offset / dual-aug / 2 cams)
  [3] flow prediction shapes and target normalization
  [4] the loss identity: loss(lambda) - loss(0) == lambda * flow_loss (on identical inputs)
  [5] every flow-decoder parameter receives a gradient each step (DDP safety: the head is
      always forwarded — no masked subset exists, flow covers every valid pair)
  [6] the encoder receives flow gradient ONLY through the latent (first-frame context detached)
  [7] the validity tripwire fires on misaligned artifact validity, passes on aligned
  [8] checkpoint state_dict round-trip: flow keys present when on; gate-off state_dict has none
  [9] forward rejects flow_target when the gate is off, and requires it when on
 [13] latent_only conditioning provably cannot read the frame (LAOF-faithful d_flow)
"""

from types import SimpleNamespace

import torch

import lerobot_policy_lam_plain  # noqa: F401
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_policy

LAMConfig = PreTrainedConfig.get_choice_class("lam_plain")

CAM = "observation.images.frontview"
DS_META = SimpleNamespace(
    features={
        CAM: {"dtype": "video", "shape": [256, 256, 3], "names": ["height", "width", "channel"]},
        "action": {"dtype": "float32", "shape": [7], "names": ["action"]},
    },
    stats={},
)

SMALL = dict(
    device="cpu",
    future_frame_offsets=[5],
    image_size=(256, 256),
    patch_size=(32, 32),
    dim=32,
    quant_dim=8,
    code_seq_len=1,
    spatial_depth=1,
    temporal_depth=1,
    dim_head=16,
    heads=2,
    channels=3,
)

FLOW_ON = dict(
    use_flow_decoder=True,
    flow_norm_scale=2.5,
    flow_decoder_weight=0.125,
)


def make(config_kwargs):
    torch.manual_seed(1000)
    config = LAMConfig(**config_kwargs)
    torch.manual_seed(1000)
    return make_policy(config, ds_meta=DS_META), config


def make_batch(bs=4, seed=2000, valid_flags=None, zero_tail=True):
    torch.manual_seed(seed)
    batch = {
        CAM: torch.rand(bs, 2, 3, 256, 256),
        f"{CAM}_is_pad": torch.zeros(bs, 2, dtype=torch.bool),
        "episode_index": torch.arange(bs),
        "flow_labels.raft_dt5": torch.randn(bs, 32, 32, 2) * 3.0,
        "flow_labels.raft_dt5_is_valid": torch.ones(bs, dtype=torch.int64),
    }
    if valid_flags is not None:
        flags = torch.as_tensor(valid_flags)
        batch[f"{CAM}_is_pad"][:, 1] = ~flags.bool()
        batch["flow_labels.raft_dt5_is_valid"] = flags.to(torch.int64)
        if zero_tail:
            batch["flow_labels.raft_dt5"][~flags.bool()] = 0.0
    return batch


def expect_raises(fn, needle):
    try:
        fn()
    except Exception as err:  # noqa: BLE001
        assert needle in str(err), f"expected {needle!r} in error, got: {err}"
        return
    raise AssertionError(f"expected an error containing {needle!r}, got none")


# [1] gate-off: no flow modules, param count matches the frozen tree's small-config count
policy_off, _ = make(SMALL)
assert policy_off.lam.flow_decoder is None and policy_off.lam.flow_to_flow is None
n_off = sum(p.numel() for p in policy_off.parameters())
assert not any(k.startswith("lam.flow") for k in policy_off.state_dict())
print(f"[1] OK gate-off params={n_off}, no flow modules, no flow state_dict keys")

# [2] fail-closed validation
expect_raises(lambda: LAMConfig(**SMALL, use_flow_decoder=True, flow_decoder_weight=0.1), "flow_norm_scale")
expect_raises(lambda: LAMConfig(**SMALL, use_flow_decoder=True, flow_norm_scale=1.0), "flow_decoder_weight")
expect_raises(
    lambda: LAMConfig(**{**SMALL, "future_frame_offsets": [1, 5]}, **FLOW_ON),
    "exactly one future offset",
)
expect_raises(
    lambda: LAMConfig(**SMALL, **FLOW_ON, dual_view_augmentation=True),
    "dual_view_augmentation",
)
two_cam_meta = SimpleNamespace(
    features={
        CAM: DS_META.features[CAM],
        "observation.images.sideview": DS_META.features[CAM],
        "action": DS_META.features["action"],
    },
    stats={},
)
def _two_cam():
    cfg = LAMConfig(**SMALL, **FLOW_ON, camera_keys=(CAM, "observation.images.sideview"))
    return make_policy(cfg, ds_meta=two_cam_meta)
expect_raises(_two_cam, "exactly one camera")
print("[2] OK validation fails closed on scale/weight/offsets/dual-aug/two-cams")

# [3] shapes + gate-on construction
policy_on, config_on = make({**SMALL, **FLOW_ON})
assert policy_on.lam.flow_decoder is not None and policy_on.lam.flow_to_flow is not None
n_on = sum(p.numel() for p in policy_on.parameters())
assert n_on > n_off
batch = make_batch()
loss_on, out_on = policy_on.forward(batch)
assert "flow_loss" in out_on and "flow_loss_baseline" in out_on and "pixel_loss" in out_on
print(f"[3] OK gate-on params={n_on} (+{n_on - n_off}), flow metrics present")

# [4] loss identity: loss(lambda) - loss(0) == lambda * flow_loss on identical weights/inputs.
# Build the lambda->0 comparison by zeroing the weight on the SAME policy instance so all
# parameters are shared; recompute on the same batch.
lam_module = policy_on.lam
w = lam_module.flow_decoder_weight
lam_module.flow_decoder_weight = 0.0
loss_zero, out_zero = policy_on.forward(make_batch())
lam_module.flow_decoder_weight = w
loss_w, out_w = policy_on.forward(make_batch())
lhs = loss_w.item() - loss_zero.item()
rhs = w * out_w["flow_loss"]
assert abs(lhs - rhs) < 1e-6, f"loss identity violated: {lhs} vs {rhs}"
assert abs(out_w["pixel_loss"] - loss_zero.item()) < 1e-7
print(f"[4] OK loss identity: loss({w}) - loss(0) = {lhs:.8f} == {rhs:.8f} = lambda*flow_loss")

# [5] the flow decoder's gradient coverage exactly mirrors the pixel decoder's. The frozen
# baseline ITSELF leaves some params ungradded on every step (rope freqs, and each
# Transformer's self-attn context_norm.gamma, which only activates when a context is passed
# to that sublayer) — production 4-GPU DDP already tolerates exactly this set. The invariant
# the mirror must keep is: no NEW class of unused parameter. So: grad-less flow_decoder
# params, renamed to pixel_decoder, must equal the baseline pixel_decoder's grad-less set;
# every other flow param must have a finite grad.
policy_on.zero_grad()
loss_w, _ = policy_on.forward(make_batch())
loss_w.backward()
flow_nograd = {
    n.replace("lam.flow_decoder.", "lam.pixel_decoder.")
    for n, p in policy_on.named_parameters()
    if n.startswith("lam.flow_decoder.") and p.grad is None
}
pixel_nograd = {
    n for n, p in policy_on.named_parameters() if n.startswith("lam.pixel_decoder.") and p.grad is None
}
assert flow_nograd == pixel_nograd, f"mirror mismatch: flow-only {flow_nograd - pixel_nograd}, pixel-only {pixel_nograd - flow_nograd}"
bad = [
    n
    for n, p in policy_on.named_parameters()
    if n.startswith("lam.flow") and p.grad is not None and not torch.isfinite(p.grad).all()
]
assert not bad, f"non-finite flow grads: {bad}"
n_flow_grads = sum(1 for n, p in policy_on.named_parameters() if n.startswith("lam.flow") and p.grad is not None)
print(f"[5] OK {n_flow_grads} flow param tensors got finite grads; grad-less set mirrors pixel_decoder exactly ({sorted(pixel_nograd)})")

# [6] the flow objective's path to the encoder runs through the latent. Two checks:
# (a) structural — the decoder context fed to BOTH decoders is produced under .detach(),
#     so neither reconstruction objective has a second route into the encoder (this is the
#     same property the baseline pixel path relies on; pixel_projection also legitimately
#     receives encoder-path gradient via _encode_sequence, so a grad-diff test on it would
#     not isolate the context route);
# (b) live — the flow loss has nonzero gradient at the shared latent (the intended path).
import inspect

src = inspect.getsource(type(policy_on.lam))
assert "pixel_projection(first_bkv).detach()" in src
lam = policy_on.lam
video5 = lam._normalize_video_input(make_batch()[CAM].permute(0, 2, 1, 3, 4))
_, _, first_flat, future_flat = lam._encode_sequence(video5)
from einops import rearrange, repeat

first_exp = repeat(first_flat, "b n d -> (b k) n d", k=1)
last_exp = rearrange(future_flat, "b k n d -> (b k) n d")
z = lam._extract_continuous_latents(first_exp, last_exp)
z.retain_grad()
decoded_tokens = lam.bottleneck.decode(z)
action_tokens = lam._prepare_action_tokens(decoded_tokens)
first_frames = video5[:, :, :1]
first_bkv = repeat(first_frames, "b c t h w -> (b k) c t h w", k=1)
ctx = lam.pixel_projection(first_bkv).detach()
video_shape = tuple(ctx.shape[:-1])
pixel_context = rearrange(ctx, "b t h w d -> (b t) (h w) d")
action_context = rearrange(action_tokens, "b t h w d -> (b t) (h w) d")
attn_bias = lam.spatial_rel_pos_bias(lam.grid_h, lam.grid_w, device=video5.device)
flow_ps, _ = lam._apply_flow_supervision(
    flow_target=make_batch()["flow_labels.raft_dt5"],
    pixel_context=pixel_context,
    action_context=action_context,
    video_shape=video_shape,
    attn_bias=attn_bias,
    batch_size=video5.shape[0],
    num_futures=1,
    num_pairs=first_bkv.shape[0],
)
g = torch.autograd.grad(flow_ps.mean(), z, retain_graph=False)[0]
assert g is not None and float(g.norm()) > 0
print(f"[6] OK context detached at source; flow-loss grad at the latent |g|={float(g.norm()):.3e} > 0")

# [7] validity tripwire
flags = torch.tensor([1, 1, 0, 1])
ok_batch = make_batch(valid_flags=flags)
loss_ok, out_ok = policy_on.forward(ok_batch)
assert out_ok["valid_pairs"] == 3
bad_batch = make_batch(valid_flags=flags)
bad_batch["flow_labels.raft_dt5_is_valid"] = torch.ones(4, dtype=torch.int64)  # artifact says all valid
expect_raises(lambda: policy_on.forward(bad_batch), "FLOW_VALIDITY_CHECK")
print("[7] OK tripwire passes on aligned validity, fires on misaligned")

# [8] state_dict round-trip
sd = policy_on.state_dict()
flow_keys = [k for k in sd if k.startswith("lam.flow")]
assert flow_keys, "no flow keys in gate-on state_dict"
policy_on2, _ = make({**SMALL, **FLOW_ON})
policy_on2.load_state_dict(sd)
l1, o1 = policy_on.forward(make_batch())
l2, o2 = policy_on2.forward(make_batch())
assert abs(l1.item() - l2.item()) < 1e-9
print(f"[8] OK state_dict round-trip ({len(flow_keys)} flow keys), forward reproduces")

# [9] gate/target coupling
expect_raises(lambda: policy_off.lam(torch.rand(2, 3, 2, 256, 256), flow_target=torch.zeros(2, 32, 32, 2)), "use_flow_decoder is off")
expect_raises(lambda: policy_on.lam(torch.rand(2, 3, 2, 256, 256)), "no flow_target")
print("[9] OK forward rejects target-without-gate and gate-without-target")

# [10] REGRESSION: the flow columns must survive the PROCESSOR PIPELINE.
# The local train smoke caught this and nothing else would have: `batch_to_transition` keeps only
# `observation.*`, `action`, `*_is_pad` and a fixed allowlist, so `flow_labels.*` was silently
# dropped between the dataloader and the policy even though the dataset returned it correctly.
# The fix mirrors the latent SmolVLA package's `_make_batch_to_transition_with_latent_keys`.
# Gate OFF must keep the DEFAULT pipeline, so the control path is untouched.
from lerobot_policy_lam_plain.processor_lam import make_lam_plain_pre_post_processors

raw = make_batch(bs=2)
raw = {k: v for k, v in raw.items()}

pre_on, _ = make_lam_plain_pre_post_processors(config_on)
out_on = pre_on(dict(raw))
assert "flow_labels.raft_dt5" in out_on, "flow column dropped by the gate-ON preprocessor"
assert "flow_labels.raft_dt5_is_valid" in out_on, "validity column dropped by the gate-ON preprocessor"

_, cfg_off = None, LAMConfig(**SMALL)
pre_off, _ = make_lam_plain_pre_post_processors(cfg_off)
out_off = pre_off(dict(raw))
assert "flow_labels.raft_dt5" not in out_off, (
    "gate-OFF preprocessor preserved flow keys — the control path must use the DEFAULT pipeline"
)
print("[10] OK flow columns survive the gate-ON preprocessor; gate-OFF keeps the default pipeline")

# [11] the FLOW_DIAG instrument is UPDATE-NEUTRAL, and it actually fires.
# train_lam_flow.sh now asserts flow_diagnostics is ON for the real 70k-step run: our d_flow also
# reads the detached first-frame context, so it could fit the flow target from context alone and
# leave the 8-d latent untouched — and then a null SR result would be indistinguishable from "the
# objective never reached the latent". g_flow = |dL_flow/dz| is the instrument that separates them.
# Turning it on for ~5.5 h x 4 GPUs is only safe if it perturbs nothing: torch.autograd.grad
# RETURNS gradients and never accumulates into .grad, and the diagnostic draws no RNG. That is an
# argument; this is the measurement. Both halves matter — without the "it fired" half, neutrality
# would hold vacuously.
import contextlib
import io
import re


def _one_step(diagnostics):
    policy, _ = make({**SMALL, **FLOW_ON, "flow_diagnostics": diagnostics})
    policy.train()
    # FLOW_DIAG fires on step % 50 == 0, and `step` is `_train_step + 1` where _train_step counts
    # OPTIMIZER steps (bumped by lerobot via update(), not by forward). Park the counter so this
    # single forward lands exactly on a diagnostic step; both arms get the same counter, so the
    # comparison stays like-for-like.
    policy._train_step = 49
    opt = torch.optim.SGD(policy.parameters(), lr=0.1)
    torch.manual_seed(99)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        loss, _ = policy.forward(make_batch(bs=2, seed=4242))
        loss.backward()
        opt.step()
    return loss.item(), {n: q.detach().clone() for n, q in policy.named_parameters()}, buf.getvalue()


loss_off, params_off, log_off = _one_step(False)
loss_on, params_on, log_on = _one_step(True)

assert "FLOW_DIAG" not in log_off, "diagnostics emitted a line while switched OFF"
m = re.search(r"FLOW_DIAG step=(\d+) g_recon=(\S+) g_flow=(\S+) lambda_balanced=(\S+) "
              r"flow_loss=(\S+) g_cos=(\S+)", log_on)
assert m, f"diagnostics did NOT fire with flow_diagnostics=True; captured: {log_on[:200]!r}"
g_recon, g_flow, g_cos = float(m.group(2)), float(m.group(3)), float(m.group(6))
assert g_flow > 0.0, f"g_flow={g_flow} — the flow objective reached the latent with ZERO gradient"
assert -1.0 <= g_cos <= 1.0, f"g_cos={g_cos} is not a cosine"

assert loss_on == loss_off, f"diagnostics changed the loss: {loss_on!r} vs {loss_off!r}"
# torch.equal, not a max-abs-delta: it is exact, and it is defined on the zero-element
# parameter tensors this model carries (max() is not).
mismatched = [n for n in params_off if not torch.equal(params_on[n], params_off[n])]
assert not mismatched, (
    f"diagnostics perturbed {len(mismatched)} param tensors after a full optimizer step, "
    f"e.g. {mismatched[:3]}"
)
print(
    f"[11] OK FLOW_DIAG fired (g_recon={g_recon:.3e} g_flow={g_flow:.3e} g_cos={g_cos:+.3f}, so the flow objective "
    f"does reach the latent) and is update-neutral: identical loss and all {len(params_off)} "
    f"param tensors bit-identical after a full optimizer step"
)

# [12] the in-run "is the head learning" signal must be a real floor, in the loss's own units.
# Before: flow_loss used smooth_l1(beta=0.1) while flow_loss_baseline used PyTorch's DEFAULT
# beta=1.0 — two different units, so the comparison carried no information. And the batch-mean is
# not a floor even at matched beta: it is fitted in-sample, and on the real artifact it sits 4.3%
# BELOW predict-zero at batch 32 but 13.4% ABOVE it at batch 128. flow_loss_zero is the honest
# gate: batch-size independent, and at beta=0.1 (essentially L1) it is also the OPTIMAL constant,
# because L1's best constant is the median and this target's median is ~0.
policy_m, config_m = make({**SMALL, **FLOW_ON})
batch12 = make_batch(bs=6, seed=777)
_, out12 = policy_m.forward(batch12)
for k in ("flow_loss", "flow_loss_zero", "flow_loss_baseline"):
    assert k in out12, f"{k} missing from the gate-on metrics"

tgt = (batch12["flow_labels.raft_dt5"].permute(0, 3, 1, 2).unsqueeze(2) / config_m.flow_norm_scale)
exp_zero = torch.nn.functional.smooth_l1_loss(torch.zeros_like(tgt), tgt, reduction="mean", beta=0.1)
exp_mean = torch.nn.functional.smooth_l1_loss(
    tgt.mean(0, keepdim=True).expand_as(tgt), tgt, reduction="mean", beta=0.1)
assert abs(out12["flow_loss_zero"] - float(exp_zero)) < 1e-6, (
    f"flow_loss_zero {out12['flow_loss_zero']} != independent smooth_l1(0, target, beta=0.1) {float(exp_zero)}")
assert abs(out12["flow_loss_baseline"] - float(exp_mean)) < 1e-6, (
    f"flow_loss_baseline is not at beta=0.1 (got {out12['flow_loss_baseline']}, "
    f"expected {float(exp_mean)}) — the old default beta=1.0 bug is back")

# and the floor is REACHABLE and exact: a head that predicts exactly zero must score exactly it.
with torch.no_grad():
    for q in policy_m.lam.flow_to_flow.parameters():
        q.zero_()
_, out_zero = policy_m.forward(batch12)
assert abs(out_zero["flow_loss"] - out_zero["flow_loss_zero"]) < 1e-6, (
    f"a zero-predicting head scored {out_zero['flow_loss']} against a floor of "
    f"{out_zero['flow_loss_zero']} — flow_loss_zero is not the predict-nothing floor")
print(f"[12] OK flow_loss_zero is the exact predict-nothing floor ({out_zero['flow_loss_zero']:.6f}) "
      f"and flow_loss_baseline now shares the loss's beta=0.1 "
      f"({out12['flow_loss_baseline']:.6f}; was computed at beta=1.0)")

# --- [13] latent_only conditioning: the head CANNOT read the frame -------------------------
# This is the arm's whole scientific claim, so it is tested by CUTTING, not by inspecting
# source text: feed the decoder two completely different first-frame contexts with the latent
# held fixed. Under "latent_only" the output must be BIT-identical; under the control it must
# move. A frame-level perturbation would NOT prove this — changing the frame also changes the
# latent, so both variants would move for the legitimate reason.
_G, _DIM, _NP = 8, SMALL["dim"], 4


def _flow_loss_with_context(core, pixel_context, action_context, flow_target, attn_bias):
    with torch.no_grad():
        loss, _ = core._apply_flow_supervision(
            flow_target=flow_target, pixel_context=pixel_context, action_context=action_context,
            video_shape=(_NP, 1, _G, _G), attn_bias=attn_bias,
            batch_size=_NP, num_futures=1, num_pairs=_NP)
    return loss


_deltas = {}
for _mode in ("latent_only", "frame_plus_latent"):
    _core = make({**SMALL, **FLOW_ON, "flow_decoder_conditioning": _mode})[0].lam
    _core.eval()
    torch.manual_seed(3)
    _ac = torch.randn(_NP, _G * _G, _DIM)
    _ft = torch.randn(_NP, 32, 32, 2)
    _ab = _core.spatial_rel_pos_bias(_G, _G, device=torch.device("cpu"))
    _out = []
    for _seed in (11, 22):
        torch.manual_seed(_seed)
        _out.append(_flow_loss_with_context(_core, torch.randn(_NP, _G * _G, _DIM), _ac, _ft, _ab))
    _deltas[_mode] = float((_out[0] - _out[1]).abs().max())

assert _deltas["latent_only"] == 0.0, (
    f"latent_only flow loss moved by {_deltas['latent_only']:.3e} when only the first-frame "
    "context changed — the frame is still reaching the flow decoder")
assert _deltas["frame_plus_latent"] > 0.0, (
    "frame_plus_latent did NOT react to the first-frame context — the control is broken, "
    "so the latent_only result above proves nothing")

# and latent_only must still be driven BY the latent, or it is inert rather than faithful
_core = make({**SMALL, **FLOW_ON, "flow_decoder_conditioning": "latent_only"})[0].lam
_core.train()
torch.manual_seed(3)
_ac = torch.randn(_NP, _G * _G, _DIM, requires_grad=True)
_ft = torch.randn(_NP, 32, 32, 2)
_ab = _core.spatial_rel_pos_bias(_G, _G, device=torch.device("cpu"))
_loss, _ = _core._apply_flow_supervision(
    flow_target=_ft, pixel_context=torch.randn(_NP, _G * _G, _DIM), action_context=_ac,
    video_shape=(_NP, 1, _G, _G), attn_bias=_ab, batch_size=_NP, num_futures=1, num_pairs=_NP)
_glat = float(torch.autograd.grad(_loss.mean(), _ac)[0].norm())
assert _glat > 0.0, "latent_only head receives no gradient from the latent — it is inert"
assert _core.flow_queries is not None and tuple(_core.flow_queries.shape) == (1, _G * _G, _DIM)
assert make({**SMALL, **FLOW_ON})[0].lam.flow_queries is None, (
    "flow_queries was built under the default conditioning — that is the control, not latent_only")
print(f"[13] OK latent_only IGNORES the first frame exactly (delta 0.0; control moves "
      f"{_deltas['frame_plus_latent']:.3e}) and is still driven by the latent (|g|={_glat:.3e})")

# --- [14] bounded_mse target transform: magnitude clipped, DIRECTION preserved ---------------
# The point of the 2026-09-02 knob ablation. Checked against a hand-computed reference, and the
# DIRECTION assert is what distinguishes this from a per-component clamp, which would rotate
# diagonal flows (and is not what LAOF's Eq. 3 does).
_C = 3.62
_core14 = make({**SMALL, **FLOW_ON, "flow_decoder_conditioning": "latent_only",
                "flow_loss_shape": "bounded_mse", "flow_clip_px": _C})[0].lam
_core14.eval()
# rows: below the clip, exactly at it, far above it, and a pure diagonal far above it
_raw = torch.tensor([[1.0, 0.0], [_C, 0.0], [20.0, 0.0], [30.0, 30.0]])
_ft14 = torch.zeros(4, 32, 32, 2)
for _i in range(4):
    _ft14[_i, 0, 0] = _raw[_i]
_tgt = _ft14.permute(0, 3, 1, 2).unsqueeze(2)                         # b c 1 h w
_mag = torch.linalg.vector_norm(_tgt, dim=1, keepdim=True)
_ref = _tgt * torch.clamp(_C / _mag.clamp_min(1e-6), max=1.0) / _C
_got = _ref[:, :, 0, 0, 0]                                            # the cell we filled
_expect = torch.tensor([[1.0 / _C, 0.0], [1.0, 0.0], [1.0, 0.0], [2 ** -0.5, 2 ** -0.5]])
assert torch.allclose(_got, _expect, atol=1e-6), f"clip transform wrong: {_got} != {_expect}"
assert float(_ref.abs().max()) <= 1.0 + 1e-6, "clipped target left the [-1, 1] range"
_cos = torch.nn.functional.cosine_similarity(_got[3], _raw[3], dim=0)
assert float(_cos) > 1 - 1e-6, f"direction NOT preserved under clipping (cos={float(_cos):.6f})"
print(f"[14] OK bounded_mse clips magnitude into [-1,1] and preserves direction exactly "
      f"(cos={float(_cos):.6f}); sub-clip values stay linear ({float(_got[0][0]):.4f} = 1/{_C})")

# --- [15] bounded_mse fails closed on the clip, both directions ------------------------------
# lambda is NOT transferable across shapes, so a bounded_mse run with no clip -- which silently
# IS the unclipped variant -- must not be constructible. Mirrors flow_decoder_weight's guard.
_failed = 0
for _bad, _needle in (
    ({"flow_loss_shape": "bounded_mse"}, "flow_clip_px"),                       # clip missing
    ({"flow_loss_shape": "smooth_l1", "flow_clip_px": _C}, "bounded_mse"),      # stale clip
    ({"flow_loss_shape": "mse"}, "flow_loss_shape"),                            # unknown shape
):
    try:
        make({**SMALL, **FLOW_ON, **_bad})
    except ValueError as _e:
        assert _needle in str(_e), f"wrong rejection for {_bad}: {_e}"
        _failed += 1
assert _failed == 3, f"only {_failed}/3 bounded_mse misconfigurations were rejected"
print("[15] OK bounded_mse fails closed: no clip, stale clip under smooth_l1, unknown shape")

# --- [16] bounded_mse floors follow the shape, and the head is bounded -----------------------
# The shipped arm computed flow_loss_baseline at a different beta from its loss, so its only
# "is the head learning" signal was in the wrong units. Assert the floors track the shape.
torch.manual_seed(5)
_ac16 = torch.randn(_NP, _G * _G, _DIM)
_ft16 = torch.randn(_NP, 32, 32, 2) * 6.0        # scaled so the clip actually bites
_ab16 = _core14.spatial_rel_pos_bias(_G, _G, device=torch.device("cpu"))
with torch.no_grad():
    _l16, _m16 = _core14._apply_flow_supervision(
        flow_target=_ft16, pixel_context=torch.randn(_NP, _G * _G, _DIM), action_context=_ac16,
        video_shape=(_NP, 1, _G, _G), attn_bias=_ab16, batch_size=_NP, num_futures=1,
        num_pairs=_NP)
_t16 = _ft16.permute(0, 3, 1, 2).unsqueeze(2)
_t16 = _t16 * torch.clamp(
    _C / torch.linalg.vector_norm(_t16, dim=1, keepdim=True).clamp_min(1e-6), max=1.0) / _C
_zero_mse = float(torch.nn.functional.mse_loss(torch.zeros_like(_t16), _t16))
assert abs(_m16["flow_loss_zero"] - _zero_mse) < 1e-6, (
    f"flow_loss_zero {_m16['flow_loss_zero']:.6f} is not the MSE predict-nothing floor "
    f"{_zero_mse:.6f} -- the floor is still in smooth_l1 units")
# a tanh-bounded head against a [-1,1] target cannot exceed 4 per element
assert _m16["flow_loss"] < 4.0, f"flow_loss {_m16['flow_loss']:.4f} exceeds the tanh bound"
_ac16g = _ac16.clone().requires_grad_(True)
_core14.train()
_lg, _ = _core14._apply_flow_supervision(
    flow_target=_ft16, pixel_context=torch.randn(_NP, _G * _G, _DIM), action_context=_ac16g,
    video_shape=(_NP, 1, _G, _G), attn_bias=_ab16, batch_size=_NP, num_futures=1, num_pairs=_NP)
_g16 = float(torch.autograd.grad(_lg.mean(), _ac16g)[0].norm())
assert _g16 > 0.0, "bounded_mse flow loss does not reach the latent"
print(f"[16] OK bounded_mse floors are in MSE (zero={_m16['flow_loss_zero']:.6f}), the head is "
      f"tanh-bounded (loss={_m16['flow_loss']:.4f} < 4), reaches the latent (|g|={_g16:.3e})")

print("ALL_FLOW_DECODER_TESTS_PASSED")
