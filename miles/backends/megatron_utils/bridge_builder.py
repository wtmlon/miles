"""Single-stage Bridge construction for Miles' CUDA-only Megatron backend.

Bridge owns architecture/configuration; Miles owns mixed precision and distributed
wrapping. This module deliberately never calls AutoBridge.get_model(), which builds
and wraps a list of stages. SDK imports stay in the caller so contracts are CPU-testable.
"""

from collections.abc import Callable
from dataclasses import fields, is_dataclass
from typing import Any

import torch


def validate_bridge_builder_options(args: Any) -> None:
    """Reject construction options that would otherwise be ignored or bypassed."""
    builder = args.megatron_bridge_model_api == "builder"
    if args.custom_megatron_model_config_path is not None and not builder:
        raise ValueError("--custom-megatron-model-config-path requires --megatron-bridge-model-api builder")
    if not builder:
        return
    if args.train_backend != "megatron" or args.megatron_to_hf_mode != "bridge":
        raise ValueError("Bridge builder requires --train-backend megatron --megatron-to-hf-mode bridge")
    if args.custom_model_provider_path is not None:
        raise ValueError("Bridge builder cannot be combined with --custom-model-provider-path")
    if args.lora_rank or args.lora_adapter_path or args.multi_lora:
        raise ValueError("Bridge builder does not yet support LoRA; use the provider API")
    if args.enable_witness:
        raise ValueError("Witness is not supported by the Bridge builder API")


class _RuntimeConfigView:
    """Route the existing runtime mapping to declared outer/nested config owners."""

    def __init__(self, model_config: Any) -> None:
        owners = {}
        for config in (model_config.transformer, model_config):
            if not is_dataclass(config):
                raise TypeError("Bridge builder requires dataclass model/transformer configs")
            owners.update({field.name: config for field in fields(config)})
        object.__setattr__(self, "_owners", owners)

    def __getattr__(self, name: str) -> Any:
        if name not in self._owners:
            raise AttributeError(name)
        return getattr(
            self._owners[name], name
        )  # config-access-exempt: Bridge runtime config fields are resolved dynamically

    def __setattr__(self, name: str, value: Any) -> None:
        if name not in self._owners:
            # None represents an unconfigured optional feature (e.g. Miles QAT on
            # an upstream config without that extension). Never create phantom fields.
            if value is None:
                return
            raise ValueError(f"Bridge builder config does not declare runtime field {name!r}")
        setattr(self._owners[name], name, value)


def validate_bridge_builder_model_shape(args: Any, model_config: Any) -> None:
    """Compare CLI sizing against converted builder shape, not raw HF layer counts."""
    view = _RuntimeConfigView(model_config)
    errors = []
    for name in ("num_layers", "hidden_size", "num_attention_heads", "ffn_hidden_size"):
        expected = getattr(view, name)  # config-access-exempt: Bridge runtime config fields are resolved dynamically
        actual = getattr(args, name)  # config-access-exempt: Bridge runtime config fields are resolved dynamically
        if actual != expected:
            errors.append(f"{name}={actual} disagrees with Bridge model config {expected}")
    for cli_name, config_name in (
        ("moe_ffn_hidden_size", "moe_ffn_hidden_size"),
        ("num_experts", "num_moe_experts"),
        ("moe_router_topk", "moe_router_topk"),
        ("vocab_size", "vocab_size"),
        ("rotary_base", "rotary_base"),
        ("layernorm_epsilon", "layernorm_epsilon"),
    ):
        # Some Megatron parser versions derive optional sizing flags later.
        actual = getattr(
            args, cli_name, None
        )  # config-access-exempt: Bridge runtime config fields are resolved dynamically
        if (
            actual is not None and hasattr(view, config_name) and actual != getattr(view, config_name)
        ):  # config-access-exempt: Bridge runtime config fields are resolved dynamically
            errors.append(
                f"{cli_name}={actual} disagrees with Bridge model config {getattr(view, config_name)}"
            )  # config-access-exempt: Bridge runtime config fields are resolved dynamically
    if args.untie_embeddings_and_output_weights == view.share_embeddings_and_output_weights:
        errors.append("untie_embeddings_and_output_weights disagrees with Bridge model config")
    if errors:
        raise ValueError("Bridge builder shape validation failed: " + "; ".join(errors))


class BridgeStageBuilder:
    """Own one finalized config and build bare stages for the Miles provider callback."""

    def __init__(
        self,
        *,
        bridge: Any,
        args: Any,
        apply_runtime_config: Callable,
        model_config_hook: Callable | None = None,
    ) -> None:
        model_config = bridge.get_model_config()
        runtime_view = _RuntimeConfigView(model_config)
        # Training context length belongs to the run, not HF's positional limit.
        runtime_view.seq_length = args.backend.seq_length
        apply_runtime_config(runtime_view, args)
        if model_config_hook is not None and model_config_hook(model_config) is not None:
            raise TypeError("The model-config hook must mutate its config in place and return None")
        model_config.finalize()
        if model_config.post_wrap_hooks:
            raise ValueError("Bridge builder post_wrap_hooks are not supported by Miles")
        transformer = model_config.transformer
        if transformer.fp8_param or transformer.fp4_param:
            raise ValueError("Bridge builder low-precision parameter initialization is not yet supported")
        self.model_config = model_config
        self._builder = model_config.get_builder_cls()(model_config)

    def build(
        self, *, pg_collection: Any, pre_process: bool, post_process: bool, vp_stage: int | None
    ) -> torch.nn.Module:
        """Build one stage and run stage-local hooks before Miles wraps it."""
        if pg_collection is None:
            raise ValueError("Bridge builder requires the caller's ProcessGroupCollection")
        model = self._builder.build_model(
            pg_collection=pg_collection,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
        )
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Bridge builder build_model() must return one bare torch.nn.Module, not a stage list")
        models = [model]
        for hook in self.model_config.pre_wrap_hooks:
            models = hook(models)
            if not isinstance(models, list) or len(models) != 1 or not isinstance(models[0], torch.nn.Module):
                raise TypeError("Miles Bridge builder pre_wrap_hooks must return a one-module list")
        model = models[0]
        model.model_config = self.model_config
        return model
