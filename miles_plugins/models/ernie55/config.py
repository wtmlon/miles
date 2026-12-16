"""First-version ERNIE 5.5 config hook for Miles' CUDA Megatron builder path.

Bridge owns the architecture, layer specs, router and weight mappings. This hook
only constrains the training envelope and installs stage-local API adaptations.
The D-layer indexer still selects attention keys, but is frozen: its auxiliary
training objective and indexer replay are outside this version. R3 requires
inline physical layer routes. Miles adapts the native Bridge router per instance;
no Bridge source patch or custom selector interface is required.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from miles_plugins.models.ernie55.model import prepare_ernie55_model

if TYPE_CHECKING:
    from megatron.bridge.models.ernie.ernie55_config import Ernie55ModelConfig

    from miles.utils.args.custom_view import ImmutableNamespace


def configure_ernie55_model_config(model_config: Ernie55ModelConfig, *, args: ImmutableNamespace) -> None:
    """Constrain a Bridge-owned ERNIE config in place, before its finalization.

    ``args`` is Miles' flattened immutable trainer/backend/hook view. No custom
    config class is attached: the normal trainer configuration supplies the flags.
    """
    # ERNIE is an optional external runtime; do not load it during plugin discovery.
    from megatron.bridge.models.ernie.ernie55_config import Ernie55ModelConfig, ernie55_csa_compress_ratios

    if not isinstance(model_config, Ernie55ModelConfig):
        raise TypeError("ERNIE55 requires Bridge's Ernie55ModelConfig and its existing model builder.")
    _validate_runtime_args(args)
    transformer = model_config.transformer
    _configure_mok(transformer, args)
    _validate_model_config(model_config)

    # Runtime no-MTP overrides the HF checkpoint's optional prediction depths.
    # Its main decoder pattern remains exactly Bridge's HF-derived pattern.
    model_config.hybrid_layer_pattern = model_config.hybrid_layer_pattern.split("/", 1)[0]
    transformer.mtp_num_layers = None
    transformer.ernie_mtp_shared_last_layer = False
    transformer.csa_compress_ratios = ernie55_csa_compress_ratios(model_config.hybrid_layer_pattern)

    if transformer.context_parallel_size > 1:
        # Miles packs THD per sample in zigzag order. Use the same layout in
        # Bridge's attention kernels rather than accepting a checkpoint default.
        _require(
            hasattr(transformer, "dsv4_cp_zigzag"), "CP requires a Megatron SDK with DSv4 zigzag support"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
        transformer.cp_partition_mode = "zigzag"
        transformer.attention_cp_layout = "zigzag"
        transformer.linear_cp_layout = "zigzag"
        transformer.dsv4_cp_zigzag = True

    # Training precision is a runtime policy, not an HF shape override. Keep
    # output logits in BF16; the instance forward honors Miles' fp32_output.
    transformer.bf16 = True
    transformer.fp16 = False
    transformer.params_dtype = torch.bfloat16
    if transformer.pipeline_model_parallel_size > 1 and transformer.enable_mhc_connections:
        # ERNIE's mHC residual streams remain FP32 even with BF16 parameters.
        # Bridge otherwise defaults the P2P receive dtype to params_dtype.
        transformer.pipeline_dtype = torch.float32
    model_config.logit_dtype = torch.bfloat16
    transformer.dsa_indexer_loss_coeff = 0.0
    if prepare_ernie55_model not in model_config.pre_wrap_hooks:
        model_config.pre_wrap_hooks.append(prepare_ernie55_model)


def _validate_runtime_args(args: ImmutableNamespace) -> None:
    _require(args.megatron_to_hf_mode == "bridge", "requires --megatron-to-hf-mode bridge")
    _require(args.megatron_bridge_model_api == "builder", "requires --megatron-bridge-model-api builder")
    _require(args.bf16 and not args.fp16, "requires --bf16, without --fp16")
    _require(args.tensor_model_parallel_size == 1, "the external D attention implementation requires TP=1")
    _require(args.qkv_format == "thd", "requires --qkv-format thd")
    _require(
        args.context_parallel_size <= 1 or not args.allgather_cp,
        "CP requires Miles' per-sample zigzag packing; --allgather-cp is unsupported",
    )
    _require(args.log_probs_backend == "torch", "requires --log-probs-backend torch")
    _require(not args.mtp_num_layers, "first version does not support runtime MTP")
    _require(args.custom_model_provider_path is None, "cannot combine the config hook with a custom model provider")
    _require(args.routed_expert_qat is None, "routed-expert QAT is outside BF16-only training")
    _require(not args.lora_rank, "LoRA is outside the first-version training envelope")
    _require(not args.enable_witness, "Miles' Bridge path does not support witness installation")
    if args.use_routing_replay or args.use_rollout_routing_replay or args.ernie55_physical_routing_payload:
        _require(
            args.use_routing_replay and args.use_rollout_routing_replay and args.ernie55_physical_routing_payload,
            "R3 requires --use-routing-replay, --use-rollout-routing-replay and --ernie55-physical-routing-payload",
        )
        _require(not args.use_output_store, "R3 requires inline routes; --use-output-store is unsupported")
    for name in ("use_indexer_replay", "use_rollout_indexer_replay"):
        _require(
            not getattr(args, name), f"--{name.replace('_', '-')} is not supported"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _validate_mok_runtime(args)
    # These are optional fields on external Megatron parsers, not hook defaults.
    for name in (
        "virtual_pipeline_model_parallel_size",
        "num_layers_per_virtual_pipeline_stage",
        "fp8",
        "fp4",
        "fp8_param_gather",
        "fp4_param_gather",
        "te_precision_config_file",
        "dsa_indexer_loss_coeff",
        "mtp_hybrid_override_pattern",
        "mtp_use_repeated_layer",
        "spec",
        "moe_router_fusion",
        "moe_enable_routing_replay",
        "moe_router_force_load_balancing",
        "moe_router_force_biased",
        "moe_expert_capacity_factor",
        "moe_shared_expert_gate",
        "moe_enable_deepep",
        "delay_wgrad_compute",
        "fp32_residual_connection",
        "fine_grained_activation_offloading",
        "moe_paged_stash",
        "use_megatron_fsdp",
        "use_torch_fsdp2",
        "enable_cuda_graph",
        "external_cuda_graph",
    ):
        value = getattr(args, name, None)  # config-access-exempt: optional external Megatron CLI fields
        _require(not value, f"--{name.replace('_', '-')} is not supported in the first version")
    graph_impl = getattr(args, "cuda_graph_impl", "none")  # config-access-exempt: optional Megatron CLI field
    _require(graph_impl == "none", "CUDA graphs need the ERNIE-specific Bridge training helper, not Miles' loop")


_FULL60_MOK_OPTIONS = {
    "macrobatch_size": 16384,
    "schedule_capacity_multiplier": 0.5,
    "max_local_tokens": 16384,
}
_FULL60_MOK_SETTINGS = {
    "pipeline_model_parallel_size": 2,
    "context_parallel_size": 16,
    "expert_model_parallel_size": 32,
    "expert_tensor_parallel_size": 1,
    "gradient_accumulation_fusion": True,
    "recompute_granularity": "full",
    "recompute_method": "uniform",
    "recompute_num_layers": 2,
}


def _validate_mok_runtime(args: ImmutableNamespace) -> None:
    # config-access-exempt: optional fields owned by the external Megatron parser.
    backend = getattr(
        args, "moe_megakernel_backend", None
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    options = getattr(
        args, "moe_megakernel_backend_config", None
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    if backend is None:
        _require(options is None, "MoK options require --moe-megakernel-backend mok")
        _require(
            not getattr(args, "moe_virtual_expert_load_balance", False), "MoonEP requires MoK"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
        return
    _require(backend == "mok", "only the MoK megakernel backend is supported")
    _require(
        isinstance(options, Mapping) and options == _FULL60_MOK_OPTIONS, "MoK needs explicit Full-60 scheduler options"
    )
    for name, expected in _FULL60_MOK_SETTINGS.items():
        _require(
            getattr(args, name, None) == expected, f"MoK requires {name}={expected!r}"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _require(
        not getattr(args, "recompute_modules", None), "MoK full recompute must not set selective modules"
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _require(
        not getattr(args, "moe_layer_recompute", False), "Full-60 forbids extra moe_layer_recompute"
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _require(
        getattr(args, "moe_virtual_expert_load_balance", False), "MoK requires MoonEP virtual experts"
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _require(args.use_rollout_routing_replay, "MoK requires inline R3")
    _require(args.moe_token_dispatcher_type == "flex", "this MoK envelope requires Flex selection")
    _require(
        getattr(args, "moe_flex_dispatcher_backend", None) == "hybridep", "MoK Flex config requires hybridep"
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    for name in ("moe_mlp_glu_interleave_size", "moe_shared_expert_glu_interleave_size"):
        _require(
            getattr(args, name, None) is None, f"MoK requires unset {name}"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    _require(
        not getattr(args, "moe_pad_expert_input_to_capacity", False), "MoK forbids input padding to capacity"
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI


def _configure_mok(config, args: ImmutableNamespace) -> None:
    backend = getattr(
        args, "moe_megakernel_backend", None
    )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    if backend is None:
        _require(config.moe_megakernel_backend is None, "MoK must be explicitly selected at runtime")
        return
    # BridgeStageBuilder already applies general training/parallelism overrides.
    # Copy only the MoK opt-ins missing from that runtime map, never HF shape.
    for name in (
        "moe_megakernel_backend",
        "moe_megakernel_backend_config",
        "moe_virtual_expert_load_balance",
        "moe_flex_dispatcher_backend",
    ):
        _require(
            hasattr(config, name), f"the Bridge transformer must declare {name}"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    config.moe_megakernel_backend = backend
    config.moe_megakernel_backend_config = dict(args.moe_megakernel_backend_config)
    config.moe_virtual_expert_load_balance = True
    config.moe_flex_dispatcher_backend = args.moe_flex_dispatcher_backend
    # Match the Full-60 recipe. This is MCore's D-attention checkpoint context,
    # not MoE R3. With zero indexer loss Bridge still reselects attention keys.
    config.ernie_reuse_checkpoint_topk = config.dsa_kernel_backend == "cudnn"


def _validate_model_config(model_config: Ernie55ModelConfig) -> None:
    config = model_config.transformer
    _require(config.tensor_model_parallel_size == 1, "the external D attention implementation requires TP=1")
    _require(not config.virtual_pipeline_model_parallel_size, "virtual pipeline stages are not supported")
    _require(not model_config.post_wrap_hooks, "post-wrap hooks are not supported by the stage-local Miles builder")
    _require(not config.fp8 and not config.fp4 and not config.fp8_param and not config.fp4_param, "BF16 only")
    _require(config.quant_recipe is None and not config.use_kitchen and not config.use_kitchen_attention, "BF16 only")
    if config.moe_megakernel_backend is None:
        _require(config.moe_megakernel_backend_config is None, "MoK backend configuration requires MoK")
        _require(not config.ernie_reuse_checkpoint_topk, "checkpoint top-k replay requires Full-60 MoK")
        _require(
            not getattr(config, "moe_virtual_expert_load_balance", False), "MoonEP requires MoK"
        )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
    else:
        _require(config.moe_megakernel_backend == "mok", "only the MoK megakernel backend is supported")
        for name, expected in _FULL60_MOK_SETTINGS.items():
            _require(
                getattr(config, name, None) == expected, f"Bridge must preserve MoK setting {name}={expected!r}"
            )  # config-access-exempt: optional Megatron and MoK fields vary by SDK and CLI
        _require(not config.recompute_modules, "MoK full recompute must not set selective modules")
        _require(not config.moe_layer_recompute, "Full-60 forbids extra moe_layer_recompute")
        _require(config.dsa_kernel_backend in ("none", "cudnn"), "Full-60 requires cudnn or the unfused fallback")
        _require(config.moe_token_dispatcher_type == "flex", "Bridge must preserve MoK Flex selection")
        _require(config.moe_grouped_gemm, "MoK requires grouped routed FC1/FC2 weights")
        _require(config.moe_router_dtype == "fp32", "MoK MoonEP requires FP32 router scores")
        # Full-60 uses the checkpoint bias for selection, but never updates it
        # from replayed or padded rows. Validate the effective Bridge settings.
        _require(config.moe_router_enable_expert_bias, "Full-60 requires the checkpoint expert bias")
        _require(
            config.moe_router_bias_update_rate == 0.0,
            "Full-60 requires moe_router_bias_update_rate=0.0; pass --moe-router-bias-update-rate 0, "
            "since Bridge otherwise keeps a nonzero default",
        )
        _require(config.moe_mlp_glu_interleave_size is None, "MoK requires non-interleaved routed FC1")
        _require(config.moe_shared_expert_glu_interleave_size is None, "MoK requires non-interleaved shared FC1")
        _require(not config.moe_pad_expert_input_to_capacity, "MoK forbids input padding to capacity")
        shared_size = config.moe_shared_expert_intermediate_size
        _require(shared_size in (None, config.moe_ffn_hidden_size), "MoK requires matching expert intermediate sizes")
    _require(not config.dsa_indexer_loss_coeff, "indexer auxiliary training is not supported")
    _require(not config.moe_enable_routing_replay, "routing replay is not supported")
    _require(config.cuda_graph_impl == "none", "CUDA graphs require the ERNIE-specific Bridge training helper")
    _require(not config.ernie_graph_d_layers and not config.ernie_graph_mtp_layers, "CUDA graphs are not supported")
    _require(not config.ernie_router_force_balance, "benchmark-only forced routing changes the training math")
    _require(not config.ernie_per_row_loss, "the Bridge per-row LM objective is not Miles' RL loss")
    _require(not config.ernie_chunked_head_rows, "the chunked CE head does not implement Miles' log-probs loss")
    _require(
        not config.fine_grained_activation_offloading and not config.moe_paged_stash,
        "offloading requires Bridge's step helpers",
    )
    # Bridge/Megatron finalize() owns PP/CP/EP topology and layout validation.


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"ERNIE55: {message}.")
