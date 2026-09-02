from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot_policy_lam_plain.configuration_lam import LAMConfig
from lerobot_policy_lam_plain.core_model import PlainLAMModel

LATENT_FORMAT_CONTINUOUS = "continuous"
REPRESENTATION_CONTINUOUS_VECTORS = "continuous_vector_latents"


def _separate_weight_decayable_params(
    params: list[torch.nn.Parameter],
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    wd_params = []
    no_wd_params = []
    for param in params:
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            wd_params.append(param)
        else:
            no_wd_params.append(param)
    return wd_params, no_wd_params


class LAMPolicy(PreTrainedPolicy):
    config_class = LAMConfig
    name = "LAM Plain"

    def __init__(self, config: LAMConfig, **_: Any):
        super().__init__(config)
        config.validate_features()
        self.config = config
        self.lam = PlainLAMModel(
            dim=config.dim,
            quant_dim=config.quant_dim,
            image_size=config.image_size,
            patch_size=config.patch_size,
            spatial_depth=config.spatial_depth,
            temporal_depth=config.temporal_depth,
            dim_head=config.dim_head,
            heads=config.heads,
            channels=config.channels,
            attn_dropout=config.attn_dropout,
            ff_dropout=config.ff_dropout,
            attention_backend=config.attention_backend,
            code_seq_len=config.code_seq_len,
            latent_ablation=config.latent_ablation,
            num_cameras=len(config.selected_camera_keys()),
            dual_view_augmentation=config.dual_view_augmentation,
            dual_view_aug_probability=config.dual_view_aug_probability,
            dual_view_aug_brightness=config.dual_view_aug_brightness,
            dual_view_aug_contrast=config.dual_view_aug_contrast,
            dual_view_aug_saturation=config.dual_view_aug_saturation,
            dual_view_aug_gamma=config.dual_view_aug_gamma,
            dual_view_aug_hue=config.dual_view_aug_hue,
            dual_view_aug_sharpness=config.dual_view_aug_sharpness,
            dual_view_aug_noise_std=config.dual_view_aug_noise_std,
            dual_view_aug_blur_sigma=config.dual_view_aug_blur_sigma,
            dual_view_aug_max_translate_px=config.dual_view_aug_max_translate_px,
            dual_view_aug_debug_prints=config.dual_view_aug_debug_prints,
            # getattr-tolerant so checkpoints whose config predates the flow keys still load.
            use_flow_decoder=getattr(config, "use_flow_decoder", False),
            flow_norm_scale=getattr(config, "flow_norm_scale", 0.0),
            flow_decoder_weight=getattr(config, "flow_decoder_weight", 0.0),
            flow_diagnostics=getattr(config, "flow_diagnostics", False),
            flow_decoder_conditioning=getattr(
                config, "flow_decoder_conditioning", "frame_plus_latent"
            ),
            flow_loss_shape=getattr(config, "flow_loss_shape", "smooth_l1"),
            flow_clip_px=getattr(config, "flow_clip_px", 0.0),
        )
        if getattr(config, "use_flow_decoder", False):
            # The shape and clip are printed because lambda is NOT transferable across shapes:
            # a run whose log does not name its objective cannot be compared to one that does.
            print(
                "FLOW_DECODER ON: "
                f"label_key={config.flow_label_key} "
                f"norm_scale={config.flow_norm_scale:.6e} "
                f"weight={config.flow_decoder_weight:.6e} "
                f"diagnostics={config.flow_diagnostics} "
                f"conditioning={getattr(config, 'flow_decoder_conditioning', 'frame_plus_latent')} "
                f"loss_shape={getattr(config, 'flow_loss_shape', 'smooth_l1')} "
                f"clip_px={getattr(config, 'flow_clip_px', 0.0):.4f}",
                flush=True,
            )
        if getattr(config, "compile_model", False):
            # torch.compile for speed (user directive): first-step latency spike, then faster steps.
            self.lam = torch.compile(self.lam, mode=config.compile_mode)
        self._train_step = 0
        self.reset()

    def get_optim_params(self) -> list[dict[str, Any]]:
        params = [param for param in self.parameters() if param.requires_grad]
        wd_params, no_wd_params = _separate_weight_decayable_params(params)
        param_groups: list[dict[str, Any]] = []
        if wd_params:
            param_groups.append({"params": wd_params})
        if no_wd_params:
            param_groups.append({"params": no_wd_params, "weight_decay": 0.0})
        return param_groups

    def reset(self) -> None:
        pass

    def update(self) -> None:
        self._train_step += 1

    def _resolve_representation(self, representation: str) -> tuple[str, tuple[int, ...], str, float]:
        if representation == REPRESENTATION_CONTINUOUS_VECTORS:
            num_futures = len(self.config._selected_future_offsets())
            shape: tuple[int, ...] = (self.config.code_seq_len, self.config.quant_dim)
            if num_futures > 1:
                shape = (num_futures, *shape)
            return (LATENT_FORMAT_CONTINUOUS, shape, "float32", 0.0)
        raise ValueError(f"Unsupported representation={representation!r}.")

    def _representation_specs(self) -> dict[str, dict[str, Any]]:
        latent_format, shape, dtype, invalid_fill_value = self._resolve_representation(
            REPRESENTATION_CONTINUOUS_VECTORS
        )
        del latent_format
        return {
            REPRESENTATION_CONTINUOUS_VECTORS: {
                "shape": shape,
                "dtype": dtype,
                "invalid_fill_value": invalid_fill_value,
            }
        }

    def prepare_latent_export(self, dataset_meta: Any) -> dict[str, Any]:
        camera_keys = self.config.selected_camera_keys()
        delta_indices = self.config.get_observation_delta_indices_for_fps(dataset_meta.fps)
        delta_timestamps = {
            camera_key: [delta_idx / dataset_meta.fps for delta_idx in delta_indices]
            for camera_key in camera_keys
        }
        return {
            "delta_timestamps": delta_timestamps,
            "representations": self._representation_specs(),
        }

    def _extract_continuous_latents_from_video(self, video: Tensor) -> Tensor:
        model = self.lam
        video = model._normalize_video_input(video)
        _, _, first_tokens_flat, future_tokens_flat = model._encode_sequence(video)
        num_futures = future_tokens_flat.shape[1]
        first_exp = first_tokens_flat[:, None].expand(-1, num_futures, -1, -1)
        first_flat = first_exp.reshape(-1, first_exp.shape[-2], first_exp.shape[-1])
        last_flat = future_tokens_flat.reshape(-1, future_tokens_flat.shape[-2], future_tokens_flat.shape[-1])
        continuous = model._extract_continuous_latents(first_flat, last_flat)
        if num_futures > 1:
            continuous = continuous.reshape(video.shape[0], num_futures, self.config.code_seq_len, self.config.quant_dim)
        return continuous

    @torch.inference_mode()
    def export_latent_labels(self, batch: dict[str, Tensor]) -> dict[str, Tensor]:
        video, valid_mask, _ = self._extract_frame_pair(batch)
        if not bool(valid_mask.any().item()):
            return {
                "labels_by_name": {
                    REPRESENTATION_CONTINUOUS_VECTORS: torch.empty(
                        (0, *self._resolve_representation(REPRESENTATION_CONTINUOUS_VECTORS)[1]),
                        device=video.device,
                        dtype=torch.float32,
                    )
                },
                "valid_mask": valid_mask,
            }

        valid_video = video[valid_mask]
        return {
            "labels_by_name": {
                REPRESENTATION_CONTINUOUS_VECTORS: self._extract_continuous_latents_from_video(valid_video),
            },
            "valid_mask": valid_mask,
        }

    def extract_latents_from_video(self, video: Tensor, *, latent_format: str = LATENT_FORMAT_CONTINUOUS) -> Tensor:
        if latent_format != LATENT_FORMAT_CONTINUOUS:
            raise ValueError(f"Unsupported latent_format={latent_format!r}.")
        return self._extract_continuous_latents_from_video(video)

    @torch.inference_mode()
    def extract_latents(
        self,
        batch: dict[str, Tensor],
        *,
        latent_format: str = LATENT_FORMAT_CONTINUOUS,
    ) -> tuple[Tensor, Tensor, str]:
        video, valid_pair, camera_key = self._extract_frame_pair(batch)
        if not bool(valid_pair.any().item()):
            empty = torch.empty(
                (0, *self._resolve_representation(REPRESENTATION_CONTINUOUS_VECTORS)[1]),
                device=video.device,
                dtype=torch.float32,
            )
            return empty, valid_pair, camera_key
        latents = self.extract_latents_from_video(video[valid_pair], latent_format=latent_format)
        return latents, valid_pair, camera_key

    def _extract_single_camera_sequence(self, batch: dict[str, Tensor], camera_key: str) -> tuple[Tensor, Tensor]:
        frames = batch[camera_key]
        if not torch.is_tensor(frames):
            frames = torch.as_tensor(frames)

        num_frames = len(self.config.observation_delta_indices)

        if frames.ndim != 5:
            raise ValueError(f"Expected batched frame sequences for {camera_key!r}, got shape {tuple(frames.shape)}.")

        if frames.shape[1] == num_frames and frames.shape[2] == 3:
            sequence = frames
        elif frames.shape[1] == num_frames and frames.shape[-1] == 3:
            sequence = frames.permute(0, 1, 4, 2, 3)
        elif frames.shape[2] == num_frames and frames.shape[1] == 3:
            sequence = frames.permute(0, 2, 1, 3, 4)
        else:
            raise ValueError(
                f"Unsupported frame sequence layout for {camera_key!r}: expected [B,{num_frames},C,H,W], "
                f"[B,{num_frames},H,W,C], or [B,C,{num_frames},H,W], got {tuple(frames.shape)}."
            )

        sequence = sequence.to(device=self.config.device)
        if sequence.dtype == torch.uint8:
            sequence = sequence.to(torch.float32) / 255.0
        else:
            sequence = sequence.to(torch.float32)
            if sequence.max().item() > 1.5:
                sequence = sequence / 255.0

        if tuple(sequence.shape[-2:]) != tuple(self.config.image_size):
            b, t, c, h, w = sequence.shape
            sequence = F.interpolate(
                sequence.reshape(b * t, c, h, w),
                size=self.config.image_size,
                mode="bilinear",
                align_corners=False,
            ).reshape(b, t, c, self.config.image_size[0], self.config.image_size[1])

        is_pad_key = f"{camera_key}_is_pad"
        if is_pad_key in batch:
            is_pad = batch[is_pad_key]
            if not torch.is_tensor(is_pad):
                is_pad = torch.as_tensor(is_pad)
            is_pad = is_pad.to(device=sequence.device, dtype=torch.bool)
            if is_pad.ndim != 2 or is_pad.shape[1] != num_frames:
                raise ValueError(
                    f"Expected {is_pad_key!r} to have shape [B,{num_frames}], got {tuple(is_pad.shape)}."
                )
            valid_pair = ~is_pad.any(dim=1)
        else:
            valid_pair = torch.ones(sequence.shape[0], device=sequence.device, dtype=torch.bool)

        return sequence.permute(0, 2, 1, 3, 4), valid_pair

    def _extract_frame_pair(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, str]:
        camera_keys = self.config.selected_camera_keys()
        videos = []
        valid_pairs = []
        for camera_key in camera_keys:
            video, valid_pair = self._extract_single_camera_sequence(batch, camera_key)
            videos.append(video)
            valid_pairs.append(valid_pair)

        if len(videos) == 1:
            return videos[0], valid_pairs[0], camera_keys[0]

        video = torch.stack(videos, dim=1)
        valid_pair = torch.stack(valid_pairs, dim=0).all(dim=0)
        return video, valid_pair, ",".join(camera_keys)

    def _zero_loss(self) -> torch.Tensor:
        return next(self.parameters()).sum() * 0.0

    def _extract_flow_target(self, batch: dict[str, Tensor], valid_pair: Tensor) -> Tensor:
        """Pull the precomputed flow rows for this batch and tripwire them against validity.

        The artifact stores `<flow_label_key>` per frame (zero-filled on the last `offset`
        rows of each episode) and `<flow_label_key>_is_valid` (1 iff a (t, t+offset) pair
        exists). Pair validity as computed from `<cam>_is_pad` must agree row-for-row with
        the artifact's validity — a guard that actually fires on misalignment.
        """
        key = self.config.flow_label_key
        if key not in batch:
            raise ValueError(
                f"use_flow_decoder is on but {key!r} is not in the batch — is the policy "
                "training on the flow pool?"
            )
        flow = batch[key]
        if not torch.is_tensor(flow):
            flow = torch.as_tensor(flow)
        flow = flow.to(device=valid_pair.device, dtype=torch.float32)

        valid_key = f"{key}_is_valid"
        if valid_key not in batch:
            raise ValueError(f"use_flow_decoder is on but {valid_key!r} is not in the batch.")
        artifact_valid = batch[valid_key]
        if not torch.is_tensor(artifact_valid):
            artifact_valid = torch.as_tensor(artifact_valid)
        artifact_valid = artifact_valid.to(device=valid_pair.device).reshape(-1).to(torch.bool)
        if artifact_valid.shape != valid_pair.shape:
            raise ValueError(
                f"FLOW_VALIDITY_CHECK: {valid_key!r} shape {tuple(artifact_valid.shape)} vs "
                f"pair validity {tuple(valid_pair.shape)}."
            )
        if not torch.equal(artifact_valid, valid_pair):
            raise ValueError(
                "FLOW_VALIDITY_CHECK: the artifact's validity disagrees with the pair validity "
                f"({int((artifact_valid != valid_pair).sum().item())} of {valid_pair.numel()} rows) "
                "— the flow rows are misaligned with the sampled windows."
            )
        return flow[valid_pair]

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict[str, Any]]:
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported reduction={reduction!r}.")

        video, valid_pair, camera_key = self._extract_frame_pair(batch)
        batch_size = video.shape[0]
        if not bool(valid_pair.any().item()):
            zero = self._zero_loss()
            output_dict = {"loss": 0.0, "valid_pairs": 0, "camera_key": camera_key}
            if reduction == "none":
                return torch.zeros(batch_size, device=video.device, dtype=zero.dtype), output_dict
            return zero, output_dict

        valid_video = video[valid_pair]
        if getattr(self.config, "use_flow_decoder", False):
            flow_target = self._extract_flow_target(batch, valid_pair)
            loss_or_losses, metrics = self.lam(
                valid_video, step=self._train_step + 1, reduction=reduction, flow_target=flow_target
            )
        else:
            loss_or_losses, metrics = self.lam(valid_video, step=self._train_step + 1, reduction=reduction)
        output_dict = dict(metrics)
        output_dict["valid_pairs"] = int(valid_pair.sum().item())
        output_dict["camera_key"] = camera_key

        if reduction == "none":
            per_sample = torch.zeros(batch_size, device=video.device, dtype=loss_or_losses.dtype)
            per_sample[valid_pair] = loss_or_losses
            output_dict["loss"] = float(loss_or_losses.mean().detach().item())
            return per_sample, output_dict

        output_dict["loss"] = float(loss_or_losses.detach().item())
        return loss_or_losses, output_dict

    def predict_action_chunk(self, batch: dict[str, Tensor], **_: Any) -> Tensor:
        raise NotImplementedError("LAM is a training-only policy and does not produce environment actions.")

    def select_action(self, batch: dict[str, Tensor], **_: Any) -> Tensor:
        raise NotImplementedError("LAM is a training-only policy and cannot be rolled out in an environment.")
