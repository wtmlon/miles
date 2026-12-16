"""Stage-local ERNIE adaptations for the CUDA Megatron backend, without wrappers."""

from functools import wraps

import torch

from miles.backends.megatron_utils.fp32_param_utils import mark_param_dtype
from miles.utils.replay_base import routing_replay_manager
from miles_plugins.models.ernie55.replay import register_ernie55_router_streams


def prepare_ernie55_model(models: list[torch.nn.Module]) -> list[torch.nn.Module]:
    """Preserve native precision marks, freeze the no-aux indexer, adapt forward.

    This is a builder pre-wrap hook, not a Module wrapper. Parameter identities,
    module paths and state-dict keys are unchanged. The external Float16Module
    must honor its native ``keep_in_fp32`` marker before DDP builds grad buffers.
    """
    # Optional CUDA runtime; import only after the Bridge builder constructed it.
    from megatron.bridge.models.ernie.modeling_ernie55.latent_mqa_core import Ernie55LatentMQACoreAttention
    from megatron.bridge.models.ernie.modeling_ernie55.model import Ernie55HybridModel

    if len(models) != 1 or not isinstance(models[0], Ernie55HybridModel):
        raise ValueError("ERNIE55 pre-wrap hook requires one stage-local Ernie55HybridModel.")
    model = models[0]
    if model.config.dsa_indexer_loss_coeff:
        raise ValueError("ERNIE55 first version requires dsa_indexer_loss_coeff=0 before freezing the indexer.")
    for parameter in model.parameters():
        if getattr(parameter, "keep_in_fp32", False):  # config-access-exempt: external Megatron parameter protocol
            # Keep the native marker too: casting after DDP construction is too
            # late to establish the correct gradient-buffer precision.
            mark_param_dtype(parameter, torch.float32)
    for module in model.modules():
        if isinstance(module, Ernie55LatentMQACoreAttention):
            # The indexer consumes detached activations and top-k is discrete.
            # Without its KL objective these parameters have no gradients; leave
            # them loadable/exportable but out of DDP and the optimizer.
            module.indexer.requires_grad_(False)
    if routing_replay_manager.enabled:
        from megatron.bridge.models.ernie.modeling_ernie55.moe import Ernie55SplitFeatureRouter

        if not callable(
            getattr(Ernie55SplitFeatureRouter, "routing", None)
        ):  # config-access-exempt: optional plugin marker and routing hook vary by version
            raise ValueError("ERNIE55 R3 requires the Bridge split-feature routing method.")
        expected_streams = None
        if model.config.moe_megakernel_backend == "mok" and model.config.num_layers == 86:
            pp = model.pg_collection.pp
            if pp.size() != 2 or pp.rank() not in (0, 1):
                raise ValueError("Full-60 R3 requires two pipeline stages")
            # 44/42 hybrid slots; physical layer zero is dense, only odd MLP slots route.
            expected_streams = range(3, 45, 2) if pp.rank() == 0 else range(45, 86, 2)
        register_ernie55_router_streams(
            model.decoder, Ernie55SplitFeatureRouter, manager=routing_replay_manager, expected_streams=expected_streams
        )
    _install_forward_adapter(model)
    return models


def _install_forward_adapter(model: torch.nn.Module) -> None:
    original_forward = model.forward
    if getattr(
        original_forward, "_miles_ernie55_forward", False
    ):  # config-access-exempt: optional plugin marker and routing hook vary by version
        return

    @wraps(original_forward)
    def forward(*args, fp32_output: bool = True, **kwargs):
        # HybridModel.forward has no fp32_output parameter. Preserve every other
        # argument, including labels, packed metadata and output-processor kwargs.
        output = original_forward(*args, **kwargs)
        # Non-final stages return pipeline activations, not logits. Keep their
        # dtype consistent with the receiving stage's pipeline buffer.
        if not model.post_process or not fp32_output:
            return output
        if isinstance(output, torch.Tensor):
            return output.float()
        if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
            # The common Miles Bridge path, not this adapter, normalizes tuples.
            return (output[0].float(), *output[1:])
        return output

    forward._miles_ernie55_forward = True
    model.forward = forward
