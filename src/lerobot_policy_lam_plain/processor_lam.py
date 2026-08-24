from typing import Any

from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    RenameObservationsProcessorStep,
)
from lerobot.processor.converters import (
    batch_to_transition,
    policy_action_to_transition,
    transition_to_policy_action,
)
from lerobot.processor.pipeline import TransitionKey
from lerobot.utils.constants import POLICY_POSTPROCESSOR_DEFAULT_NAME, POLICY_PREPROCESSOR_DEFAULT_NAME
from lerobot_policy_lam_plain.configuration_lam import LAMConfig


def _make_batch_to_transition_with_flow_keys(config: LAMConfig):
    """Preserve the precomputed-flow columns across the processor pipeline.

    `batch_to_transition` keeps only `observation.*`, `action`, `*_is_pad` and a fixed
    allowlist (`episode_index`, `index`, `task`, `timestamp`, ...). Anything else — including
    `flow_labels.raft_dt5` — is DROPPED silently between the dataloader and the policy, even
    though the dataset returns it. Same wrapper the latent SmolVLA package uses to get its
    `latent_labels.*` columns through (`_make_batch_to_transition_with_latent_keys`).

    Only installed when the flow gate is on, so the default pipeline is untouched.
    """
    preserved_keys = {config.flow_label_key, f"{config.flow_label_key}_is_valid"}

    def _to_transition(batch: dict[str, Any]):
        transition = batch_to_transition(batch)
        complementary_data = dict(transition.get(TransitionKey.COMPLEMENTARY_DATA, {}))
        for key in preserved_keys:
            if key in batch:
                complementary_data[key] = batch[key]
        transition[TransitionKey.COMPLEMENTARY_DATA] = complementary_data
        return transition

    return _to_transition


def make_lam_plain_pre_post_processors(
    config: LAMConfig,
    dataset_stats=None,  # noqa: ARG001
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    input_steps = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        DeviceProcessorStep(device=config.device),
    ]
    output_steps = [
        DeviceProcessorStep(device="cpu"),
    ]
    preprocessor_kwargs: dict[str, Any] = {}
    if getattr(config, "use_flow_decoder", False):
        preprocessor_kwargs["to_transition"] = _make_batch_to_transition_with_flow_keys(config)
    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
            **preprocessor_kwargs,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )
