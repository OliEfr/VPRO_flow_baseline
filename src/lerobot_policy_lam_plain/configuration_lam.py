from dataclasses import dataclass, field
from typing import Any

from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import NormalizationMode
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

# Accepted values for LAMConfig.flow_decoder_conditioning (see the field's comment).
_FLOW_CONDITIONING_CHOICES = frozenset({"latent_only", "frame_plus_latent"})
# Accepted values for LAMConfig.flow_loss_shape (see the field's comment).
_FLOW_LOSS_SHAPE_CHOICES = frozenset({"smooth_l1", "bounded_mse"})


@PreTrainedConfig.register_subclass("lam_plain")
@dataclass
class LAMConfig(PreTrainedConfig):
    """Continuous LAM policy with the same LAPA-style pairwise reconstruction setup.

    This keeps the pairwise `(t, t + delta)` training flow, decoder, and bottleneck
    geometry from `lam_lapa`, but removes vector quantization. The latent stays
    continuous in the bottleneck space.
    """

    n_obs_steps: int = 1
    future_frames: int = 10
    future_frame_offsets: tuple[int, ...] | list[int] | str | None = None
    future_seconds: float | None = None
    camera_key: str | None = None
    camera_keys: tuple[str, ...] | list[str] | str | None = None

    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.IDENTITY,
            "ACTION": NormalizationMode.IDENTITY,
            "ENV": NormalizationMode.IDENTITY,
        }
    )

    dim: int = 1024
    quant_dim: int = 32
    code_seq_len: int = 4
    image_size: tuple[int, int] = (256, 256)
    patch_size: tuple[int, int] = (32, 32)
    spatial_depth: int = 8
    temporal_depth: int = 8
    dim_head: int = 64
    heads: int = 16
    channels: int = 3
    attention_backend: str = "sdpa"
    compile_model: bool = False
    compile_mode: str = "reduce-overhead"
    attn_dropout: float = 0.0
    ff_dropout: float = 0.0
    latent_ablation: str = "none"

    dual_view_augmentation: bool = False
    dual_view_aug_probability: float = 1.0
    dual_view_aug_brightness: tuple[float, float] = (0.9, 1.1)
    dual_view_aug_contrast: tuple[float, float] = (0.9, 1.1)
    dual_view_aug_saturation: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_gamma: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_hue: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_sharpness: tuple[float, float] = (1.0, 1.0)
    dual_view_aug_noise_std: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_blur_sigma: tuple[float, float] = (0.0, 0.0)
    dual_view_aug_max_translate_px: int = 0
    dual_view_aug_debug_prints: int = 0

    # Auxiliary optical-flow decoder (LAOF-style, arXiv 2511.16407). All keys are inert
    # unless use_flow_decoder is True; with the gate off this package must stay bit-identical
    # to the frozen 0da75e5e tree (checked by tests/forward_fingerprint.py).
    # The flow target is a PRECOMPUTED per-frame parquet feature (raw 2-channel RAFT flow,
    # [32, 32, 2] float16, in 256-scale pixel units) delivered by the dataloader; the model
    # never runs a flow network.
    use_flow_decoder: bool = False
    flow_label_key: str = "flow_labels.raft_dt5"
    # Fixed normalizer for the flow target (global RMS over valid rows, from the precompute
    # manifest). A config constant rather than a stats.json lookup so reruns are bit-identical.
    flow_norm_scale: float = 0.0
    # λ on the flow loss. No default on purpose: calibrated per setup (gradient-norm balance
    # at the shared latent, committed at balanced/10 — the CLAM-arm discipline).
    flow_decoder_weight: float = 0.0
    # Print FLOW_DIAG gradient-ratio lines (calibration runs only).
    flow_diagnostics: bool = False
    # What the flow decoder is allowed to look at. LAOF's released d_flow is LATENT-ONLY:
    # agent/models.py FlowDecoder_WOX1 ("without x1" = without the frame) reads the state only
    # to take its H/W, and its UNet input is torch.cat([action.repeat(1, 1, h, w)]) -- a
    # one-element cat of the broadcast latent, with the state skip dropped from final_conv too.
    # Their main stage-1 script (stage1_idm_flowdecoder.py) trains exactly our shape --
    # pixel reconstruction PLUS a separate auxiliary flow head -- with that latent-only head.
    #   "latent_only"       -- LAOF-faithful. The head sees learned queries + the latent and
    #                          nothing else, so the flow objective can only be solved through z.
    #   "frame_plus_latent" -- the head also reads pixel_decoder's detached first-frame context.
    #                          Measured on this artifact: the frame alone explains 67-81% of the
    #                          target, so the latent is largely bypassed. Kept as the control
    #                          for the calibration A/B, NOT as the arm's configuration.
    flow_decoder_conditioning: str = "frame_plus_latent"
    # SHAPE of the flow objective. Measured 2026-09-02 to be the divergence from LAOF that
    # actually matters -- see the knob ablation in wiki/mimicgen-flow-baseline.md. Held as a
    # config choice (not a rewrite) so run10-mg stays exactly reproducible.
    #   "smooth_l1"   -- run10-mg as shipped. smooth_l1(beta=0.1) on target/flow_norm_scale,
    #                    UNBOUNDED. Saturates at +-1 above beta, so 68.5% of the gradient mass
    #                    lands on the 89.6% of cells carrying <0.5 px -- the SIGN of sub-pixel
    #                    RAFT/AV1 noise in a static scene -- and the static region's penalty
    #                    cancels 88.7% of what an 8-d code gains on the arm. Achievable
    #                    nonlinear-8 fit of the target: 46.8% below the mean-field floor.
    #   "bounded_mse" -- LAOF's shape. The target's MAGNITUDE is clipped at flow_clip_px with
    #                    DIRECTION preserved (their Eq. 3 m_norm = min(1, m / (sigma*sqrt(H^2+W^2))))
    #                    and rescaled into [-1, 1]; the head is tanh-bounded to match (theirs is
    #                    tanh(.)/2 against a [-0.5, 0.5] target); loss is MSE. Achievable
    #                    nonlinear-8 fit: 77.0%, vs 80.3% for their full HSV encoding -- i.e. this
    #                    recovers essentially all of the gap, and the HSV/hue rendering itself
    #                    contributes nothing measurable on a static-camera robot pool.
    # NOTE unclipped MSE scores marginally HIGHER on that ceiling (79.2%) and is rejected on
    # optimization grounds, not fit: this target reaches 70.4 px, so unclipped squared error puts
    # ~1800 on single cells against a global grad-clip of 1.0, silently discarding any batch that
    # contains an outlier. Bounded is also the faithful port.
    # ⚠ flow_decoder_weight is NOT transferable across shapes -- the gradient scale changes
    # completely, so lambda must be re-calibrated for bounded_mse.
    flow_loss_shape: str = "smooth_l1"
    # Magnitude clip for "bounded_mse", in PIXELS at the flow target's native scale, before
    # flow_norm_scale (which bounded_mse does not use -- the clip is the normalizer).
    # 3.62 px = LAOF's PROCGEN sigma=0.01 at our 256-px diagonal (sigma*sqrt(256^2+256^2)), and the
    # value the knob ablation actually measured. ⚠ Deliberately NOT their LIBERO sigma=0.05
    # (18.1 px): our flow is stride-5 and several times larger in magnitude than their stride-1
    # flow, and at 18.1 px nothing in this artifact clips at all (p99 = 11.8 px), which collapses
    # bounded_mse back into the unclipped variant this field exists to avoid.
    flow_clip_px: float = 0.0

    optimizer_lr: float = 1e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.999)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 200_000
    scheduler_decay_lr: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.future_frames < 1:
            raise ValueError(f"future_frames must be >= 1, got {self.future_frames}.")
        if self.future_seconds is not None and self.future_seconds <= 0:
            raise ValueError(
                f"future_seconds must be > 0 when set, got {self.future_seconds}."
            )
        self._selected_future_offsets()
        if self.quant_dim < 1:
            raise ValueError(f"quant_dim must be >= 1, got {self.quant_dim}.")
        if self.code_seq_len < 1:
            raise ValueError(f"code_seq_len must be >= 1, got {self.code_seq_len}.")
        if self.attention_backend not in {"eager", "sdpa"}:
            raise ValueError(
                f"attention_backend must be 'eager' or 'sdpa', got {self.attention_backend!r}."
            )
        if not 0.0 <= self.dual_view_aug_probability <= 1.0:
            raise ValueError(
                "dual_view_aug_probability must be in [0, 1], "
                f"got {self.dual_view_aug_probability}."
            )
        self._validate_range("dual_view_aug_brightness", self.dual_view_aug_brightness)
        self._validate_range("dual_view_aug_contrast", self.dual_view_aug_contrast)
        self._validate_range("dual_view_aug_saturation", self.dual_view_aug_saturation)
        self._validate_range("dual_view_aug_gamma", self.dual_view_aug_gamma)
        self._validate_hue_range("dual_view_aug_hue", self.dual_view_aug_hue)
        self._validate_range("dual_view_aug_sharpness", self.dual_view_aug_sharpness)
        self._validate_range("dual_view_aug_noise_std", self.dual_view_aug_noise_std)
        self._validate_range("dual_view_aug_blur_sigma", self.dual_view_aug_blur_sigma)
        if self.dual_view_aug_max_translate_px < 0:
            raise ValueError(
                "dual_view_aug_max_translate_px must be >= 0, "
                f"got {self.dual_view_aug_max_translate_px}."
            )
        if self.dual_view_aug_debug_prints < 0:
            raise ValueError(
                "dual_view_aug_debug_prints must be >= 0, "
                f"got {self.dual_view_aug_debug_prints}."
            )
        self._validate_flow_decoder()

    def _validate_flow_decoder(self) -> None:
        if not self.use_flow_decoder:
            return
        if not isinstance(self.flow_label_key, str) or not self.flow_label_key.strip():
            raise ValueError("flow_label_key must be a non-empty string when use_flow_decoder is on.")
        if not self.flow_norm_scale > 0.0:
            raise ValueError(
                f"flow_norm_scale must be > 0 when use_flow_decoder is on, got {self.flow_norm_scale}. "
                "Take it from the flow artifact's manifest (global RMS over valid rows)."
            )
        if not self.flow_decoder_weight > 0.0:
            raise ValueError(
                f"flow_decoder_weight must be > 0 when use_flow_decoder is on, got {self.flow_decoder_weight}. "
                "Calibrate it (gradient-norm balance at the latent, committed at balanced/10)."
            )
        if self.flow_decoder_conditioning not in _FLOW_CONDITIONING_CHOICES:
            raise ValueError(
                f"flow_decoder_conditioning must be one of {sorted(_FLOW_CONDITIONING_CHOICES)}, "
                f"got {self.flow_decoder_conditioning!r}. 'latent_only' is the LAOF-faithful "
                "setting; 'frame_plus_latent' lets the head read the first frame and is a control."
            )
        if self.flow_loss_shape not in _FLOW_LOSS_SHAPE_CHOICES:
            raise ValueError(
                f"flow_loss_shape must be one of {sorted(_FLOW_LOSS_SHAPE_CHOICES)}, "
                f"got {self.flow_loss_shape!r}."
            )
        # Fail closed, exactly like flow_decoder_weight: bounded_mse without a clip is the
        # unclipped variant the field exists to avoid, and it would look identical in every log.
        if self.flow_loss_shape == "bounded_mse" and not self.flow_clip_px > 0.0:
            raise ValueError(
                f"flow_clip_px must be > 0 when flow_loss_shape is 'bounded_mse', got "
                f"{self.flow_clip_px}. 3.62 px is the measured value for this artifact; see the "
                "field comment before choosing anything else."
            )
        if self.flow_loss_shape == "smooth_l1" and self.flow_clip_px != 0.0:
            raise ValueError(
                f"flow_clip_px is only meaningful for flow_loss_shape='bounded_mse'; got "
                f"{self.flow_clip_px} with shape 'smooth_l1'. Leave it at 0.0 so a stale clip "
                "cannot sit unused in a config and be mistaken for an active one."
            )
        if len(self._selected_future_offsets()) != 1:
            raise ValueError(
                "use_flow_decoder supports exactly one future offset (the precomputed flow is "
                f"per (t, t+offset) pair), got future_frame_offsets={self.future_frame_offsets!r}."
            )
        if self.dual_view_augmentation:
            raise ValueError(
                "use_flow_decoder requires dual_view_augmentation=false: the precomputed flow "
                "was extracted from the raw frames and would mismatch augmented views."
            )

    @staticmethod
    def _validate_range(name: str, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {value}.")
        low, high = float(value[0]), float(value[1])
        if low < 0.0 or high < low:
            raise ValueError(f"{name} must satisfy 0 <= low <= high, got {value}.")

    @staticmethod
    def _validate_hue_range(name: str, value: tuple[float, float]) -> None:
        if len(value) != 2:
            raise ValueError(f"{name} must contain exactly two values, got {value}.")
        low, high = float(value[0]), float(value[1])
        if low < -0.5 or high > 0.5 or high < low:
            raise ValueError(f"{name} must satisfy -0.5 <= low <= high <= 0.5, got {value}.")

    def selected_camera_keys(self) -> tuple[str, ...]:
        if self.camera_keys is None:
            if self.camera_key is None:
                return (next(iter(self.image_features)),)
            return (self.camera_key,)

        if isinstance(self.camera_keys, str):
            if self.camera_keys == "all":
                return tuple(self.image_features)
            keys = tuple(key.strip() for key in self.camera_keys.split(",") if key.strip())
        else:
            keys = tuple(self.camera_keys)

        if len(keys) == 0:
            raise ValueError("camera_keys must contain at least one camera key when set.")
        return keys

    def validate_features(self) -> None:
        if len(self.image_features) == 0:
            raise ValueError("LAM requires at least one visual input feature.")

        camera_keys = self.selected_camera_keys()
        missing = [key for key in camera_keys if key not in self.image_features]
        if missing:
            raise ValueError(
                f"camera_keys contains unavailable image features {tuple(missing)}. "
                f"Available image features: {tuple(self.image_features.keys())}."
            )

        if self.use_flow_decoder and len(camera_keys) != 1:
            raise ValueError(
                "use_flow_decoder supports exactly one camera (the precomputed flow is "
                f"per-view), got camera_keys={tuple(camera_keys)}."
            )

        self.camera_keys = camera_keys
        self.camera_key = camera_keys[0]

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    def _selected_future_offsets(self) -> tuple[int, ...]:
        offsets: Any = self.future_frame_offsets
        if offsets is None:
            offsets = (self.future_frames,)
        elif isinstance(offsets, str):
            stripped = offsets.strip()
            if stripped.startswith("[") or stripped.startswith("("):
                stripped = stripped[1:-1]
            offsets = tuple(int(part.strip()) for part in stripped.split(",") if part.strip())
        else:
            offsets = tuple(int(offset) for offset in offsets)

        if len(offsets) == 0:
            raise ValueError("future_frame_offsets must contain at least one offset when set.")
        if any(offset < 1 for offset in offsets):
            raise ValueError(f"future frame offsets must be >= 1, got {offsets}.")
        return tuple(offsets)

    @property
    def observation_delta_indices(self) -> list[int]:
        return [0, *self._selected_future_offsets()]

    def get_observation_delta_indices_for_fps(self, fps: float | int) -> list[int]:
        if self.future_frame_offsets is not None:
            return self.observation_delta_indices
        if self.future_seconds is None:
            return [0, self.future_frames]
        return [0, max(1, round(float(fps) * float(self.future_seconds)))]

    def num_future_offsets(self, fps: float | int | None = None) -> int:
        if fps is not None and self.future_frame_offsets is None and self.future_seconds is not None:
            return 1
        return len(self._selected_future_offsets())

    @property
    def action_delta_indices(self) -> None:
        return None

    @property
    def reward_delta_indices(self) -> None:
        return None
