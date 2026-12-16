import json
import sys
from dataclasses import make_dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from miles.utils.external_utils.model_args_utils import _import_module_from_path, load_model_args
from miles_plugins.models.ernie55.config import _validate_runtime_args, configure_ernie55_model_config
from miles_plugins.models.ernie55.model import prepare_ernie55_model


def _args(**overrides):
    values = dict(
        megatron_to_hf_mode="bridge",
        megatron_bridge_model_api="builder",
        bf16=True,
        fp16=False,
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        qkv_format="thd",
        allgather_cp=False,
        log_probs_backend="torch",
        mtp_num_layers=None,
        custom_model_provider_path=None,
        routed_expert_qat=None,
        lora_rank=0,
        enable_witness=False,
        use_routing_replay=False,
        use_rollout_routing_replay=False,
        use_indexer_replay=False,
        use_rollout_indexer_replay=False,
        ernie55_physical_routing_payload=False,
        use_output_store=False,
    )
    return SimpleNamespace(**(values | overrides))


@pytest.mark.parametrize(
    "overrides",
    [
        {"bf16": False},
        {"fp16": True},
        {"tensor_model_parallel_size": 2},
        {"qkv_format": "bshd"},
        {"log_probs_backend": "fused_lm_head"},
        {"mtp_num_layers": 1},
        {"use_routing_replay": True},
        {"use_rollout_routing_replay": True},
        {"use_indexer_replay": True},
        {"use_rollout_indexer_replay": True},
        {"fp8": "e4m3"},
        {"fp4": "e2m1"},
        {"moe_megakernel_backend": "mok"},
        {"virtual_pipeline_model_parallel_size": 2},
        {"dsa_indexer_loss_coeff": 0.01},
        {"cuda_graph_impl": "local"},
        {"spec": "custom.spec"},
        {"lora_rank": 8},
    ],
)
def test_unsupported_training_envelopes_fail_early(overrides):
    with pytest.raises(ValueError, match="ERNIE55"):
        _validate_runtime_args(_args(**overrides))


def test_r3_requires_inline_physical_routes():
    r3 = dict(use_routing_replay=True, use_rollout_routing_replay=True, ernie55_physical_routing_payload=True)
    _validate_runtime_args(_args(**r3))
    with pytest.raises(ValueError, match="requires inline routes"):
        _validate_runtime_args(_args(**r3, use_output_store=True))


def test_bf16_alltoall_envelope_does_not_restrict_ep():
    _validate_runtime_args(_args(expert_model_parallel_size=8, moe_token_dispatcher_type="alltoall"))


def _mok_args(**overrides):
    values = dict(
        moe_megakernel_backend="mok",
        moe_megakernel_backend_config={
            "max_local_tokens": 16384,
            "macrobatch_size": 16384,
            "schedule_capacity_multiplier": 0.5,
        },
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="hybridep",
        moe_virtual_expert_load_balance=True,
        gradient_accumulation_fusion=True,
        pipeline_model_parallel_size=2,
        context_parallel_size=16,
        expert_model_parallel_size=32,
        expert_tensor_parallel_size=1,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=2,
        use_routing_replay=True,
        use_rollout_routing_replay=True,
        ernie55_physical_routing_payload=True,
    )
    return _args(**(values | overrides))


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"moe_megakernel_backend": None}, "options require"),
        ({"moe_megakernel_backend": "other"}, "only the MoK"),
        ({"moe_megakernel_backend_config": {"macrobatch_size": 16384}}, "scheduler options"),
        ({"gradient_accumulation_fusion": False}, "gradient_accumulation_fusion"),
        ({"expert_model_parallel_size": 8}, "expert_model_parallel_size"),
        ({"moe_virtual_expert_load_balance": False}, "MoonEP"),
        ({"moe_token_dispatcher_type": "alltoall"}, "Flex"),
        ({"recompute_modules": ["moe"]}, "selective modules"),
        ({"moe_layer_recompute": True}, "moe_layer_recompute"),
        (
            {
                "use_routing_replay": False,
                "use_rollout_routing_replay": False,
                "ernie55_physical_routing_payload": False,
            },
            "inline R3",
        ),
        ({"moe_mlp_glu_interleave_size": 128}, "unset moe_mlp"),
        ({"moe_pad_expert_input_to_capacity": True}, "padding to capacity"),
    ],
)
def test_reject_incomplete_full60_mok_runtime(overrides, reason):
    with pytest.raises(ValueError, match=reason):
        _validate_runtime_args(_mok_args(**overrides))


@pytest.fixture
def ernie_sdk(monkeypatch):
    # CPU-only substitutes for the optional model SDK. No real attention,
    # distributed groups, GPU allocation or fused-op installation occurs here.
    values = dict(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        context_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        fp8=None,
        fp4=None,
        fp8_param=False,
        fp4_param=False,
        quant_recipe=None,
        use_kitchen=False,
        use_kitchen_attention=False,
        moe_megakernel_backend=None,
        moe_megakernel_backend_config=None,
        dsa_indexer_loss_coeff=0.0,
        moe_virtual_expert_load_balance=False,
        moe_token_dispatcher_type="alltoall",
        moe_flex_dispatcher_backend="deepep",
        moe_grouped_gemm=True,
        moe_router_dtype="fp32",
        moe_router_enable_expert_bias=True,
        moe_router_bias_update_rate=0.0,
        moe_mlp_glu_interleave_size=None,
        moe_shared_expert_glu_interleave_size=None,
        moe_pad_expert_input_to_capacity=False,
        moe_shared_expert_intermediate_size=2048,
        moe_ffn_hidden_size=2048,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        gradient_accumulation_fusion=False,
        recompute_granularity=None,
        recompute_method=None,
        recompute_num_layers=None,
        recompute_modules=None,
        moe_layer_recompute=False,
        dsa_kernel_backend="cudnn",
        ernie_head_save_projection=True,
        moe_enable_routing_replay=False,
        cuda_graph_impl="none",
        ernie_graph_d_layers=False,
        ernie_graph_mtp_layers=False,
        ernie_reuse_checkpoint_topk=False,
        ernie_router_force_balance=False,
        ernie_per_row_loss=False,
        ernie_chunked_head_rows=0,
        fine_grained_activation_offloading=False,
        moe_paged_stash=False,
        mtp_num_layers=2,
        ernie_mtp_shared_last_layer=True,
        csa_compress_ratios=None,
        bf16=False,
        fp16=False,
        params_dtype=torch.float32,
        enable_mhc_connections=True,
        pipeline_dtype=None,
        cp_partition_mode="contiguous",
        attention_cp_layout="contiguous",
        linear_cp_layout=None,
        dsv4_cp_zigzag=False,
    )
    transformer_cls = make_dataclass("Transformer", [(name, object, value) for name, value in values.items()])
    config_cls = make_dataclass(
        "Ernie55ModelConfig",
        [
            ("transformer", object),
            ("pre_wrap_hooks", list),
            ("post_wrap_hooks", list),
            ("hybrid_layer_pattern", str),
            ("logit_dtype", object),
        ],
    )
    config_module = ModuleType("megatron.bridge.models.ernie.ernie55_config")
    config_module.Ernie55ModelConfig = config_cls
    config_module.ernie55_csa_compress_ratios = lambda pattern: [1] * len(pattern)
    monkeypatch.setitem(sys.modules, config_module.__name__, config_module)

    class LatentAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.indexer = torch.nn.Linear(2, 2)

    class ErnieModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(dsa_indexer_loss_coeff=0)
            self.post_process = True
            self.attention = LatentAttention()
            self.hyper = torch.nn.Parameter(torch.ones(2))
            self.hyper.keep_in_fp32 = True
            self.received = None

        def forward(self, tokens, **kwargs):
            self.received = kwargs
            return tokens.to(torch.bfloat16)

    for name, attribute, cls in (
        ("latent_mqa_core", "Ernie55LatentMQACoreAttention", LatentAttention),
        ("model", "Ernie55HybridModel", ErnieModel),
    ):
        module = ModuleType(f"megatron.bridge.models.ernie.modeling_ernie55.{name}")
        setattr(module, attribute, cls)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return config_cls, transformer_cls, ErnieModel


def _mok_transformer(transformer_cls, **overrides):
    values = dict(
        pipeline_model_parallel_size=2,
        context_parallel_size=16,
        expert_model_parallel_size=32,
        expert_tensor_parallel_size=1,
        gradient_accumulation_fusion=True,
        moe_token_dispatcher_type="flex",
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=2,
    )
    return transformer_cls(**(values | overrides))


def test_full60_mok_hook_preserves_weight_shapes_and_cp_pp_contract(ernie_sdk):
    config_cls, transformer_cls, _ = ernie_sdk
    transformer = _mok_transformer(transformer_cls)
    config = config_cls(transformer, [], [], "HEDE/HE", None)
    args = _mok_args()
    configure_ernie55_model_config(config, args=args)
    assert transformer.moe_megakernel_backend == "mok"
    assert transformer.ernie_reuse_checkpoint_topk and transformer.ernie_head_save_projection
    assert not transformer.dsa_indexer_loss_coeff and not transformer.moe_layer_recompute
    assert transformer.moe_megakernel_backend_config == args.moe_megakernel_backend_config
    assert transformer.moe_megakernel_backend_config is not args.moe_megakernel_backend_config
    assert transformer.moe_virtual_expert_load_balance and transformer.moe_flex_dispatcher_backend == "hybridep"
    assert transformer.moe_shared_expert_intermediate_size == transformer.moe_ffn_hidden_size == 2048
    assert transformer.dsv4_cp_zigzag and transformer.cp_partition_mode == "zigzag"
    assert transformer.params_dtype == torch.bfloat16 and transformer.pipeline_dtype == torch.float32
    assert config.hybrid_layer_pattern == "HEDE"


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"gradient_accumulation_fusion": False}, "Bridge must preserve"),
        ({"moe_grouped_gemm": False}, "grouped routed"),
        ({"moe_layer_recompute": True}, "moe_layer_recompute"),
        ({"dsa_kernel_backend": "tilelang"}, "cudnn"),
        ({"moe_router_enable_expert_bias": False}, "expert bias"),
        ({"moe_router_bias_update_rate": 1e-3}, "moe_router_bias_update_rate"),
        ({"moe_router_bias_update_rate": None}, "moe_router_bias_update_rate"),
        ({"moe_shared_expert_glu_interleave_size": 128}, "non-interleaved shared"),
        ({"moe_shared_expert_intermediate_size": 4096}, "matching expert"),
    ],
)
def test_full60_mok_rejects_incompatible_effective_bridge_config(ernie_sdk, overrides, reason):
    config_cls, transformer_cls, _ = ernie_sdk
    config = config_cls(_mok_transformer(transformer_cls, **overrides), [], [], "HEDE", None)
    with pytest.raises(ValueError, match=reason):
        configure_ernie55_model_config(config, args=_mok_args())


@pytest.mark.parametrize("rate", [1e-3, None])
def test_full60_bias_rate_error_names_the_flag(ernie_sdk, rate):
    # Bridge keeps a nonzero default rate unless the flag is passed, so the error has to say which flag.
    config_cls, transformer_cls, _ = ernie_sdk
    config = config_cls(_mok_transformer(transformer_cls, moe_router_bias_update_rate=rate), [], [], "HEDE", None)
    with pytest.raises(ValueError, match="--moe-router-bias-update-rate 0"):
        configure_ernie55_model_config(config, args=_mok_args())


def test_config_hook_keeps_decoder_shape_and_configures_no_mtp(ernie_sdk):
    config_cls, transformer_cls, _ = ernie_sdk
    config = config_cls(transformer_cls(), [], [], "HEDE/HE", None)
    assert configure_ernie55_model_config(config, args=_args()) is None
    assert config.hybrid_layer_pattern == "HEDE"
    assert config.transformer.mtp_num_layers is None
    assert config.transformer.ernie_mtp_shared_last_layer is False
    assert config.transformer.bf16
    assert config.transformer.params_dtype == torch.bfloat16
    assert config.logit_dtype == torch.bfloat16
    assert config.pre_wrap_hooks == [prepare_ernie55_model]
    configure_ernie55_model_config(config, args=_args())
    assert len(config.pre_wrap_hooks) == 1


def test_config_hook_preserves_pipeline_and_context_parallel_sizes(ernie_sdk):
    config_cls, transformer_cls, _ = ernie_sdk
    topology = dict(pipeline_model_parallel_size=2, context_parallel_size=16)
    config = config_cls(transformer_cls(**topology), [], [], "HEDE/HE", None)

    configure_ernie55_model_config(config, args=_args(**topology))

    assert config.transformer.pipeline_model_parallel_size == 2
    assert config.transformer.context_parallel_size == 16
    assert config.transformer.params_dtype == torch.bfloat16
    assert config.transformer.pipeline_dtype == torch.float32
    assert config.transformer.dsv4_cp_zigzag
    assert config.transformer.cp_partition_mode == "zigzag"
    assert config.transformer.attention_cp_layout == "zigzag"
    assert config.transformer.linear_cp_layout == "zigzag"


def test_cp_rejects_allgather_packing():
    with pytest.raises(ValueError, match="per-sample zigzag packing"):
        _validate_runtime_args(_args(context_parallel_size=16, allgather_cp=True))


def test_pre_wrap_preserves_keys_identity_fp32_and_forward_kwargs(ernie_sdk):
    _, _, model_cls = ernie_sdk
    model = model_cls()
    keys = set(model.state_dict())
    ids = {name: id(param) for name, param in model.named_parameters()}
    assert prepare_ernie55_model([model]) == [model]
    assert set(model.state_dict()) == keys
    assert {name: id(param) for name, param in model.named_parameters()} == ids
    assert model.hyper.keep_in_fp32
    assert model.hyper._miles_forced_param_dtype == torch.float32
    assert all(not param.requires_grad for param in model.attention.indexer.parameters())
    assert model.hyper.requires_grad
    packed = object()
    tokens = torch.ones(2)
    assert model(tokens, fp32_output=False, packed_seq_params=packed).dtype == torch.bfloat16
    assert model.received == dict(packed_seq_params=packed)
    assert model(tokens, fp32_output=True).dtype == torch.float32
    forward = model.forward
    prepare_ernie55_model([model])
    assert model.forward is forward


def test_pre_wrap_keeps_pipeline_activation_dtype(ernie_sdk):
    _, _, model_cls = ernie_sdk
    first_stage, last_stage = model_cls(), model_cls()
    first_stage.post_process = False
    prepare_ernie55_model([first_stage])
    prepare_ernie55_model([last_stage])

    activations = first_stage(torch.ones(2))
    assert activations.dtype == torch.bfloat16
    assert last_stage(activations).dtype == torch.float32


def test_model_args_uses_standard_loader_and_hybrid_schedule():
    tokens = load_model_args("ernie55").split()
    assert tokens[tokens.index("--num-layers") + 1] == "86"
    schedule = json.loads(tokens[tokens.index("--moe-layer-freq") + 1])
    assert len(schedule) == 86
    assert schedule[0:4] == [0, 0, 0, 1]
    assert schedule[0::2] == [0] * 43
    assert tokens[tokens.index("--vocab-size") + 1] == "201216"
    assert "--moe-router-enable-expert-bias" in tokens
    assert float(tokens[tokens.index("--moe-router-bias-update-rate") + 1]) == 0.0
    assert tokens[tokens.index("--megatron-bridge-model-api") + 1] == "builder"


def test_model_args_can_derive_local_shapes_and_reject_bad_config(tmp_path):
    path = Path(__file__).resolve().parents[3] / "scripts/models/ernie55.py"
    module = _import_module_from_path(path, "ernie55_args_cpu_test")
    config = dict(module._BASELINE_SHAPE) | {"model_type": "ernie5_5_moe", "num_hidden_layers": 3}
    (tmp_path / "config.json").write_text(json.dumps(config))
    tokens = load_model_args("ernie55", hf_checkpoint=str(tmp_path)).split()
    assert tokens[tokens.index("--num-layers") + 1] == "6"
    config["num_experts_per_tok"] = 513
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="exceeds"):
        load_model_args("ernie55", hf_checkpoint=str(tmp_path))
